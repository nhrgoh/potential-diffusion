import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import List, Optional, Tuple, Dict, Any
from potential_config import cfg

class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal position embeddings for time steps."""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        
    def forward(self, time: torch.Tensor):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class MLPBlock(nn.Module):
    """MLP block with residual connection."""
    
    def __init__(self, dim: int, hidden_dim: Optional[int] = None, dropout: float = 0.1):
        super().__init__()
        hidden_dim = hidden_dim or 4 * dim
        
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x):
        return x + self.net(x)

class PotentialNetwork(nn.Module):
    """
    Potential network that learns energy landscapes over trajectories.
    Based on "Potential Based Diffusion Motion Planning" by Luo et al.
    """
    
    def __init__(self, 
                 trajectory_length: int = cfg.trajectory_length,
                 state_dim: int = cfg.state_dim,
                 hidden_dim: int = cfg.hidden_dim,
                 num_layers: int = cfg.num_layers,
                 time_embed_dim: int = cfg.time_embed_dim,
                 dropout: float = cfg.dropout):
        super().__init__()
        
        self.trajectory_length = trajectory_length
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        
        # Time embedding
        self.time_embed = SinusoidalPositionEmbeddings(time_embed_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Trajectory embedding - treat trajectory as sequence
        self.traj_embed = nn.Linear(state_dim, hidden_dim)
        
        # Position embedding for sequence positions
        self.pos_embed = nn.Parameter(torch.randn(trajectory_length, hidden_dim) * 0.02)
        
        # Transformer-style backbone
        self.blocks = nn.ModuleList([
            MLPBlock(hidden_dim, dropout=dropout) 
            for _ in range(num_layers)
        ])
        
        # Output head - predicts energy
        self.energy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
    
    def forward(self, trajectories: torch.Tensor, t: torch.Tensor, 
                context: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        """
        Forward pass of potential network.
        
        Args:
            trajectories: [B, T, state_dim] - batch of trajectories
            t: [B] - diffusion time steps  
            context: Dict containing obstacle and boundary information
            
        Returns:
            energy: [B] - energy values for each trajectory
        """
        B, T, D = trajectories.shape
        
        # Time embedding
        t_embed = self.time_embed(t)  # [B, time_embed_dim]
        t_embed = self.time_mlp(t_embed)  # [B, hidden_dim]
        
        # Trajectory embedding
        x = self.traj_embed(trajectories)  # [B, T, hidden_dim]
        
        # Add positional encoding
        x = x + self.pos_embed[None, :T, :]  # [B, T, hidden_dim]
        
        # Add time embedding to each position
        x = x + t_embed[:, None, :]  # [B, T, hidden_dim]
        
        # Apply transformer blocks
        for block in self.blocks:
            # Apply to each position independently (like MLP mixer)
            x_flat = x.reshape(B * T, -1)  # [B*T, hidden_dim]
            x_flat = block(x_flat)
            x = x_flat.reshape(B, T, -1)  # [B, T, hidden_dim]
        
        # Global average pooling over trajectory
        x_pooled = x.mean(dim=1)  # [B, hidden_dim]
        
        # Predict energy
        energy = self.energy_head(x_pooled).squeeze(-1)  # [B]
        
        return energy

class ObstacleAwarePotentialNetwork(PotentialNetwork):
    """
    Extended potential network that incorporates obstacle information.
    Implements compositional potentials as described in the paper.
    """
    
    def __init__(self, max_obstacles: int = 10, **kwargs):
        super().__init__(**kwargs)
        
        self.max_obstacles = max_obstacles
        
        # Obstacle encoding network
        self.obstacle_embed = nn.Sequential(
            nn.Linear(3, self.hidden_dim),  # (x, y, radius)
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim)
        )
        
        # Cross-attention between trajectory and obstacles
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=self.hidden_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
        # Separate energy heads for different potential components
        self.obstacle_energy_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.SiLU(), 
            nn.Linear(self.hidden_dim // 2, 1)
        )
        
        self.boundary_energy_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(self.hidden_dim // 2, 1)
        )
        
    def forward(self, trajectories: torch.Tensor, t: torch.Tensor,
                context: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        """
        Forward pass with obstacle awareness and compositional potentials.
        
        Args:
            trajectories: [B, T, state_dim]
            t: [B] 
            context: Dict with keys:
                - 'obstacles': [B, max_obstacles, 3] (x, y, radius), padded with zeros
                - 'obstacle_mask': [B, max_obstacles] boolean mask
                - 'boundaries': track boundary information
                
        Returns:
            energy: [B] - total energy combining all potential components
        """
        B, T, D = trajectories.shape
        
        # Get base trajectory features  
        t_embed = self.time_embed(t)
        t_embed = self.time_mlp(t_embed)
        
        x = self.traj_embed(trajectories)  # [B, T, hidden_dim]
        x = x + self.pos_embed[None, :T, :]
        x = x + t_embed[:, None, :]
        
        # Apply base blocks
        for block in self.blocks:
            x_flat = x.reshape(B * T, -1)
            x_flat = block(x_flat)
            x = x_flat.reshape(B, T, -1)
        
        # Base energy (smoothness and goal-reaching)
        x_pooled = x.mean(dim=1)  # [B, hidden_dim]
        base_energy = self.energy_head(x_pooled).squeeze(-1)  # [B]
        
        total_energy = base_energy
        
        # Add obstacle potential if obstacles are provided
        if context is not None and 'obstacles' in context:
            obstacles = context['obstacles']  # [B, max_obstacles, 3]
            obstacle_mask = context.get('obstacle_mask', 
                torch.ones(B, self.max_obstacles, device=obstacles.device).bool())
            
            # Encode obstacles
            obs_features = self.obstacle_embed(obstacles)  # [B, max_obstacles, hidden_dim]
            
            # Cross-attention between trajectory and obstacles
            # Query: trajectory features, Key/Value: obstacle features
            x_attended, _ = self.cross_attention(
                query=x,  # [B, T, hidden_dim]  
                key=obs_features,  # [B, max_obstacles, hidden_dim]
                value=obs_features,  # [B, max_obstacles, hidden_dim]
                key_padding_mask=~obstacle_mask  # [B, max_obstacles]
            )
            
            # Compute obstacle avoidance energy
            x_obs_pooled = x_attended.mean(dim=1)  # [B, hidden_dim]
            obstacle_energy = self.obstacle_energy_head(x_obs_pooled).squeeze(-1)  # [B]
            
            total_energy = total_energy + cfg.obstacle_potential_weight * obstacle_energy
        
        # Add boundary potential (track boundaries)
        if context is not None and 'boundaries' in context:
            # Simplified boundary potential based on trajectory positions
            # This could be made more sophisticated
            boundary_energy = self.boundary_energy_head(x_pooled).squeeze(-1)
            total_energy = total_energy + cfg.track_potential_weight * boundary_energy
        
        return total_energy
    
    def predict_noise(self, trajectories: torch.Tensor, timesteps: torch.Tensor, 
                     context: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Direct noise prediction as fallback when energy gradients fail."""
        # Use the same finite difference approach as in sampling for consistency
        eps = 0.01
        energy_grad = torch.zeros_like(trajectories)
        
        with torch.no_grad():
            for dim in range(trajectories.shape[-1]):  # x and y dimensions
                traj_plus = trajectories.clone()
                traj_minus = trajectories.clone()
                
                traj_plus[..., dim] += eps
                traj_minus[..., dim] -= eps
                
                energy_plus = self.forward(traj_plus, timesteps, context)
                energy_minus = self.forward(traj_minus, timesteps, context)
                
                # Gradient for each batch item and timestep
                grad_dim = (energy_plus - energy_minus) / (2 * eps)
                energy_grad[..., dim] = grad_dim.unsqueeze(-1).expand(-1, trajectories.shape[1])
        
        # Return the negative gradient (move away from high energy)
        return -energy_grad

class DiffusionScheduler:
    """
    Implements diffusion noise scheduling and sampling procedures.
    """
    
    def __init__(self, 
                 num_train_timesteps: int = cfg.num_diffusion_steps,
                 beta_start: float = cfg.beta_start,
                 beta_end: float = cfg.beta_end,
                 beta_schedule: str = cfg.noise_schedule):
        
        self.num_train_timesteps = num_train_timesteps
        
        if beta_schedule == "linear":
            self.betas = torch.linspace(beta_start, beta_end, num_train_timesteps)
        elif beta_schedule == "cosine":
            self.betas = self._cosine_beta_schedule(num_train_timesteps)
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")
            
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        
        # Calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        
        # Calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (self.betas * (1.0 - self.alphas_cumprod_prev) / 
                                 (1.0 - self.alphas_cumprod))
    
    def to(self, device):
        """Move all scheduler tensors to the specified device."""
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device) 
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        self.alphas_cumprod_prev = self.alphas_cumprod_prev.to(device)
        self.sqrt_alphas_cumprod = self.sqrt_alphas_cumprod.to(device)
        self.sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod.to(device)
        self.posterior_variance = self.posterior_variance.to(device)
        return self
        
    def _cosine_beta_schedule(self, timesteps: int, s: float = 0.008):
        """Cosine schedule as proposed in https://arxiv.org/abs/2102.09672"""
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0, 0.999)
    
    def add_noise(self, original_samples: torch.Tensor, noise: torch.Tensor, 
                  timesteps: torch.Tensor) -> torch.Tensor:
        """Add noise to the original samples."""
        # Ensure timesteps is on the same device as the scheduler tensors
        device = self.sqrt_alphas_cumprod.device
        timesteps = timesteps.to(device)
        
        sqrt_alpha_prod = self.sqrt_alphas_cumprod[timesteps]
        sqrt_one_minus_alpha_prod = self.sqrt_one_minus_alphas_cumprod[timesteps]
        
        # Reshape for broadcasting
        while len(sqrt_alpha_prod.shape) < len(original_samples.shape):
            sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)
            sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)
        
        noisy_samples = (sqrt_alpha_prod * original_samples + 
                        sqrt_one_minus_alpha_prod * noise)
        return noisy_samples
    
    def step(self, model_output: torch.Tensor, timestep: int, 
             sample: torch.Tensor) -> torch.Tensor:
        """
        Predict the sample at the previous timestep by reversing the SDE.
        """
        prev_timestep = timestep - 1
        
        # Compute x_0 prediction
        alpha_prod_t = self.alphas_cumprod[timestep]
        # Ensure alpha_prod_t_prev is always a tensor
        if prev_timestep >= 0:
            alpha_prod_t_prev = self.alphas_cumprod[prev_timestep]
        else:
            alpha_prod_t_prev = torch.tensor(1.0, device=self.alphas_cumprod.device, dtype=self.alphas_cumprod.dtype)
        
        beta_prod_t = 1 - alpha_prod_t
        
        # Predicted x_0 (corresponds to predicted trajectory)
        pred_original_sample = (sample - torch.sqrt(beta_prod_t) * model_output) / torch.sqrt(alpha_prod_t)
        
        # Compute variance
        variance = self.posterior_variance[timestep]
        
        # Compute mean of posterior
        pred_sample_direction = torch.sqrt(1 - alpha_prod_t_prev) * model_output
        pred_prev_sample = torch.sqrt(alpha_prod_t_prev) * pred_original_sample + pred_sample_direction
        
        if timestep > 0:
            noise = torch.randn_like(sample)
            pred_prev_sample = pred_prev_sample + torch.sqrt(variance) * noise
            
        return pred_prev_sample

class EnergyGuidedDiffusion(nn.Module):
    """
    Energy-guided diffusion model for trajectory generation.
    Implements the potential-based approach from Luo et al.
    """
    
    def __init__(self, potential_net: PotentialNetwork, scheduler: DiffusionScheduler):
        super().__init__()
        self.potential_net = potential_net
        self.scheduler = scheduler
        
    def training_step(self, clean_trajectories: torch.Tensor, 
                     context: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        """
        Training step implementing energy-based diffusion loss.
        """
        batch_size = clean_trajectories.shape[0]
        device = clean_trajectories.device
        
        # Sample random timesteps
        timesteps = torch.randint(0, self.scheduler.num_train_timesteps, 
                                (batch_size,), device=device).long()
        
        # Add noise to trajectories
        noise = torch.randn_like(clean_trajectories)
        noisy_trajectories = self.scheduler.add_noise(clean_trajectories, noise, timesteps)
        
        # Predict energy for noisy trajectories
        predicted_energy = self.potential_net(noisy_trajectories, timesteps, context)
        
        # Compute score (gradient of log probability)
        # This requires computing gradients w.r.t. the trajectory
        noisy_trajectories = noisy_trajectories.detach().requires_grad_(True)
        
        # Compute energy through the potential network
        energy = self.potential_net(noisy_trajectories, timesteps, context)
        
        # Check if energy requires grad and has proper connection
        if not energy.requires_grad:
            # Fallback: use direct noise prediction instead of energy gradients
            predicted_noise = self.potential_net.predict_noise(noisy_trajectories, timesteps, context)
            loss = F.mse_loss(predicted_noise, noise)
        else:
            try:
                # Try to compute score via energy gradients
                score = torch.autograd.grad(
                    outputs=energy.sum(),
                    inputs=noisy_trajectories,
                    create_graph=True,
                    retain_graph=True,
                    only_inputs=True
                )[0]
                
                # Energy-based diffusion loss (Equation from Du et al. 2023)
                # The score should match the noise direction scaled by noise level
                noise_scale = self.scheduler.sqrt_one_minus_alphas_cumprod[timesteps].view(-1, 1, 1)
                # Avoid division by zero
                noise_scale = torch.clamp(noise_scale, min=1e-8)
                target = -noise / noise_scale
                
                loss = F.mse_loss(score, target)
                
            except RuntimeError as e:
                # If gradient computation fails, fall back to direct noise prediction
                print(f"Gradient computation failed: {e}, using direct noise prediction")
                predicted_noise = self.potential_net.predict_noise(noisy_trajectories, timesteps, context)
                loss = F.mse_loss(predicted_noise, noise)
        
        return loss
    
    @torch.no_grad()
    def sample(self, batch_size: int, device: torch.device,
               context: Optional[Dict[str, torch.Tensor]] = None,
               num_inference_steps: int = cfg.num_sampling_steps,
               guidance_scale: float = cfg.energy_guidance_scale) -> torch.Tensor:
        """
        Sample trajectories using proper energy-guided diffusion.
        """
        shape = (batch_size, cfg.trajectory_length, cfg.state_dim)
        
        # Initialize from pure noise (proper diffusion)
        sample = torch.randn(shape, device=device)
        
        # Set timesteps for reverse diffusion
        timesteps = torch.linspace(self.scheduler.num_train_timesteps - 1, 0, 
                                 num_inference_steps, dtype=torch.long, device=device)
        
        print(f"Starting diffusion sampling with {num_inference_steps} steps, guidance_scale={guidance_scale}")
        
        for i, timestep in enumerate(timesteps):
            # Enable gradients for energy computation
            sample_grad = sample.clone().detach().requires_grad_(True)
            
            # Compute energy with numerical stability
            try:
                energy = self.potential_net(sample_grad, timestep.expand(batch_size), context)
                
                # Check for NaN/Inf in energy
                if torch.any(torch.isnan(energy)) or torch.any(torch.isinf(energy)):
                    print(f"Warning: Invalid energy at step {i}, using fallback")
                    # Use direct noise prediction as fallback
                    with torch.no_grad():
                        noise_pred = torch.randn_like(sample) * 0.1
                else:
                    # Compute energy gradient (score)
                    energy_grad = torch.autograd.grad(
                        outputs=energy.sum(), 
                        inputs=sample_grad,
                        create_graph=False,
                        retain_graph=False
                    )[0]
                    
                    # The score (negative energy gradient) guides the diffusion
                    noise_pred = -energy_grad * guidance_scale
                    
                    # Apply numerical stability
                    noise_pred = torch.clamp(noise_pred, -10.0, 10.0)
                    
            except Exception as e:
                print(f"Energy computation failed at step {i}: {e}")
                # Fallback: predict noise without energy guidance
                with torch.no_grad():
                    noise_pred = torch.randn_like(sample) * 0.1
            
            # Apply reverse diffusion step
            try:
                sample = self.scheduler.step(noise_pred, timestep.item(), sample.detach())
                
                # Ensure numerical stability
                sample = torch.clamp(sample, -100.0, 100.0)
                
                # Check for NaN in output
                if torch.any(torch.isnan(sample)):
                    print(f"NaN detected after step {i}, reinitializing")
                    sample = torch.randn_like(sample) * min(1.0, 10.0 / (i + 1))
                    
            except Exception as e:
                print(f"Scheduler step failed at step {i}: {e}")
                # Gentle noise reduction
                sample = sample + torch.randn_like(sample) * 0.01
            
            if i % 10 == 0:
                print(f"Step {i}/{len(timesteps)}: range x=[{sample[..., 0].min():.1f}, {sample[..., 0].max():.1f}], y=[{sample[..., 1].min():.1f}, {sample[..., 1].max():.1f}]")
        
        print(f"Diffusion sampling complete! Final range: x=[{sample[..., 0].min():.1f}, {sample[..., 0].max():.1f}], y=[{sample[..., 1].min():.1f}, {sample[..., 1].max():.1f}]")
        
        return sample

    def compose_potentials(self, trajectories: torch.Tensor, timesteps: torch.Tensor,
                          contexts: List[Dict[str, torch.Tensor]]) -> torch.Tensor:
        """
        Compose multiple potential functions additively.
        Key innovation from the paper - enables generalization.
        """
        total_energy = torch.zeros(trajectories.shape[0], device=trajectories.device)
        
        for context in contexts:
            energy = self.potential_net(trajectories, timesteps, context)
            total_energy = total_energy + energy
            
        return total_energy