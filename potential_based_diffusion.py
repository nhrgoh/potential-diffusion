import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional
import math

from potential_config import cfg

class PotentialBasedDiffusionModel(nn.Module):
    """
    Potential Based Diffusion Motion Planning model.
    Based on the actual paper: learns energy functions that can be optimized via gradients.
    """
    
    def __init__(self, trajectory_length=50, state_dim=2, hidden_dim=128, num_layers=4):
        super().__init__()
        
        self.trajectory_length = trajectory_length
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        
        # Time embedding
        self.time_embed = nn.Sequential(
            nn.Linear(1, hidden_dim//4),
            nn.SiLU(),
            nn.Linear(hidden_dim//4, hidden_dim),
        )
        
        # Input projection for trajectories
        self.input_proj = nn.Linear(state_dim, hidden_dim)
        
        # Position embedding
        self.pos_embed = nn.Parameter(torch.randn(trajectory_length, hidden_dim) * 0.02)
        
        # Context embeddings
        self.start_embed = nn.Linear(state_dim, hidden_dim)
        self.goal_embed = nn.Linear(state_dim, hidden_dim)
        
        # Simple MLP layers instead of transformer (avoids attention gradient issues)
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.SiLU(),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Dropout(0.1)
            )
            for _ in range(num_layers)
        ])
        
        # Energy output (following paper's L2 parameterization)
        self.energy_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1)  # Single energy value
        )
        
    def forward(self, trajectories, timesteps, context=None):
        """
        Forward pass to compute energy E(q_{1:T}, s, q_st, q_e, C)
        Returns energy gradients for denoising (as in Equation 4 of paper).
        """
        B, T, D = trajectories.shape
        
        # Time embedding
        t_emb = self.time_embed(timesteps.float().unsqueeze(-1))
        
        # Trajectory embedding
        h = self.input_proj(trajectories)
        h = h + self.pos_embed[:T].unsqueeze(0)
        h = h + t_emb.unsqueeze(1)
        
        # Add context
        if context is not None:
            if 'start_states' in context:
                start_feat = self.start_embed(context['start_states'])
                h[:, 0] = h[:, 0] + start_feat  # Add to first position
                
            if 'goal_states' in context:
                goal_feat = self.goal_embed(context['goal_states'])
                h[:, -1] = h[:, -1] + goal_feat  # Add to last position
        
        # Apply MLP layers with residual connections
        for layer in self.layers:
            h = h + layer(h)  # Residual connection
        
        # Compute energy for each point and sum (trajectory-level energy)
        energies = self.energy_head(h)  # [B, T, 1]
        total_energy = energies.sum(dim=1).squeeze(-1)  # [B] - sum over trajectory
        
        # Return energy (will compute gradients externally for optimization)
        return total_energy

class PotentialScheduler:
    """Simple diffusion scheduler for potential-based optimization."""
    
    def __init__(self, num_timesteps=100, beta_start=0.0001, beta_end=0.02):
        self.num_timesteps = num_timesteps
        
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        
    def add_noise(self, x0, noise, timesteps):
        sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod[timesteps])
        sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod[timesteps])
        
        return (sqrt_alphas_cumprod.view(-1, 1, 1) * x0 + 
                sqrt_one_minus_alphas_cumprod.view(-1, 1, 1) * noise)

class PotentialBasedTrainer:
    """
    Trainer implementing the actual Potential Based Diffusion approach.
    Key: trains energy function, then optimizes via energy gradients.
    """
    
    def __init__(self, model, scheduler, device):
        self.model = model
        self.scheduler = scheduler
        self.device = device
        
        # Move scheduler to device
        for attr in ['betas', 'alphas', 'alphas_cumprod']:
            setattr(self.scheduler, attr, getattr(self.scheduler, attr).to(device))
    
    def train_step(self, clean_trajectories, context=None):
        """
        Training step following paper's Equation 4.
        Train energy function to have gradients that denoise trajectories.
        """
        batch_size = clean_trajectories.shape[0]
        
        # Sample timesteps and noise
        timesteps = torch.randint(0, self.scheduler.num_timesteps, (batch_size,), device=self.device)
        noise = torch.randn_like(clean_trajectories)
        
        # Add noise to clean trajectories
        noisy_trajectories = self.scheduler.add_noise(clean_trajectories, noise, timesteps)
        
        # Enable gradients for energy computation
        noisy_trajectories.requires_grad_(True)
        
        # Compute energy
        energy = self.model(noisy_trajectories, timesteps, context)
        
        # Compute energy gradients (this should equal the noise)
        energy_grad = torch.autograd.grad(
            outputs=energy.sum(),
            inputs=noisy_trajectories,
            create_graph=True,
            retain_graph=True
        )[0]
        
        # Loss: energy gradients should equal noise (Equation 4 in paper)
        loss = F.mse_loss(energy_grad, noise)
        
        return loss
    
    def sample_with_potential_optimization(self, batch_size, context, num_steps=100):
        """
        Sample using potential optimization as in Equation 5 of paper:
        q^{s-1}_{1:T} = q^s_{1:T} - γε + ξ, where ε = ∇E_θ(q_{1:T}, s, q_st, q_e, C)
        """
        shape = (batch_size, cfg.trajectory_length, cfg.state_dim)
        
        # Initialize from Gaussian noise
        q = torch.randn(shape, device=self.device)
        
        # Better initialization with racing line if we have start/goal
        if context and 'start_states' in context and 'goal_states' in context:
            q = self._initialize_racing_paths(batch_size, context)
        
        # Diffusion timesteps (from S to 0)
        timesteps = torch.linspace(self.scheduler.num_timesteps - 1, 0, 
                                 num_steps, dtype=torch.long, device=self.device)
        
        # Potential optimization loop (core of the paper!)
        for i, s in enumerate(timesteps):
            # Gradient descent step as in Equation 5
            q.requires_grad_(True)
            
            # Compute model energy
            model_energy = self.model(q, s.expand(batch_size), context)
            
            # Add obstacle avoidance energy (key for proper avoidance!)
            obstacle_energy = self._compute_obstacle_energy(q, context)
            
            # Add track boundary energy
            track_energy = self._compute_track_energy(q)
            
            # Add smoothness energy
            smoothness_energy = self._compute_smoothness_energy(q)
            
            # Total energy with REDUCED obstacle avoidance
            total_energy = (model_energy + 
                          obstacle_energy * 8.0 +   # Reduced from 15.0 to 8.0
                          track_energy * 2.0 + 
                          smoothness_energy * 1.0)
            
            # Compute energy gradient ε = ∇E_θ(q_{1:T}, s, q_st, q_e, C)
            energy_grad = torch.autograd.grad(
                outputs=total_energy.sum(),
                inputs=q,
                retain_graph=False
            )[0]
            
            # Update step: q^{s-1} = q^s - γε + ξ
            with torch.no_grad():
                gamma = 0.02  # Larger step size for better convergence
                sigma_s = 0.005  # Less noise for smoother paths
                
                xi = torch.randn_like(q) * sigma_s  # Gaussian noise
                q = q - gamma * energy_grad + xi
                
                # Hard constraints (critical for racing!)
                if context:
                    if 'start_states' in context:
                        q[:, 0] = context['start_states']
                    if 'goal_states' in context:
                        q[:, -1] = context['goal_states']
        
        return q
    
    def _compute_obstacle_energy(self, q, context):
        """Compute obstacle avoidance energy."""
        if not context or 'obstacles' not in context:
            return torch.zeros(q.shape[0], device=self.device)
        
        obstacles = context['obstacles']
        mask = context['obstacle_mask']
        
        energy = torch.zeros(q.shape[0], device=self.device)
        
        for b in range(q.shape[0]):
            batch_energy = 0.0
            for obs_idx in range(obstacles.shape[1]):
                if mask[b, obs_idx]:
                    obs_pos = obstacles[b, obs_idx, :2]
                    obs_radius = obstacles[b, obs_idx, 2]
                    
                    # Distance from trajectory to obstacle
                    diff = q[b] - obs_pos.unsqueeze(0)  # [T, 2]
                    dist = torch.norm(diff, dim=-1)  # [T]
                    
                    # Strong exponential repulsion when close - REDUCED safety margin
                    safety_margin = 2.5  # Reduced from 3.5 to make closer passes
                    repulsion = torch.exp(-(dist - obs_radius) / safety_margin)
                    obs_energy = repulsion.sum()
                    batch_energy += obs_energy
            
            energy[b] = batch_energy
        
        return energy
    
    def _compute_track_energy(self, q):
        """Compute track boundary energy."""
        track_outer_x = cfg.track_scale_x
        track_outer_y = cfg.track_scale_y
        track_inner_x = cfg.track_scale_x * cfg.wall_inner_ratio
        track_inner_y = cfg.track_scale_y * cfg.wall_inner_ratio
        
        energy = torch.zeros(q.shape[0], device=self.device)
        
        for b in range(q.shape[0]):
            x, y = q[b, :, 0], q[b, :, 1]
            
            # Outer boundary violation
            outer_dist = (x / track_outer_x)**2 + (y / track_outer_y)**2
            outer_penalty = torch.clamp(outer_dist - 0.95, min=0.0)**2
            
            # Inner boundary violation  
            inner_dist = (x / track_inner_x)**2 + (y / track_inner_y)**2
            inner_penalty = torch.clamp(1.05 - inner_dist, min=0.0)**2
            
            energy[b] = (outer_penalty + inner_penalty).sum()
        
        return energy
    
    def _compute_smoothness_energy(self, q):
        """Compute smoothness energy (reduce jitter)."""
        if q.shape[1] < 3:
            return torch.zeros(q.shape[0], device=q.device)
        
        # Penalize large accelerations (second derivative)
        vel = q[:, 1:] - q[:, :-1]
        acc = vel[:, 1:] - vel[:, :-1]
        
        # L2 norm of acceleration
        acc_magnitude = torch.norm(acc, dim=-1)
        smoothness_energy = (acc_magnitude**2).sum(dim=1)
        
        return smoothness_energy
    
    def _initialize_racing_paths(self, batch_size, context):
        """Initialize with racing line approximation for consistent directional flow."""
        shape = (batch_size, cfg.trajectory_length, cfg.state_dim)
        q = torch.zeros(shape, device=self.device)
        
        racing_radius_x = 21.875
        racing_radius_y = 14.0
        
        for b in range(batch_size):
            start = context['start_states'][b]
            goal = context['goal_states'][b]
            
            # Check if it's a full loop (start == goal)
            is_full_loop = torch.norm(start - goal) < 1.0
            
            if is_full_loop:
                # SINGLE clean counterclockwise loop 
                start_angle = torch.atan2(start[1], start[0])
                
                # Clean full loop: exactly 360 degrees counterclockwise
                angle_span = 2.05 * math.pi  # 369 degrees - just over full circle for closure
                
                print(f"Sample {b+1}: start_angle={start_angle*180/math.pi:.0f}°, spanning {angle_span*180/math.pi:.0f}° counterclockwise")
                
                # Create smooth counterclockwise path
                for t in range(cfg.trajectory_length):
                    alpha = t / (cfg.trajectory_length - 1)
                    current_angle = start_angle + alpha * angle_span  # Clean progression
                    
                    # Very small variations to avoid perfect circles
                    radius_var = 0.3 * torch.sin(current_angle * 3)
                    radius_x = racing_radius_x + radius_var
                    radius_y = racing_radius_y + radius_var * 0.8
                    
                    q[b, t, 0] = radius_x * torch.cos(current_angle)
                    q[b, t, 1] = radius_y * torch.sin(current_angle)
                
                # Force exact endpoints
                q[b, 0] = start
                q[b, -1] = start  # Close the loop
                
            else:
                # Partial path (original code for non-loops)
                start_angle = torch.atan2(start[1], start[0])
                goal_angle = torch.atan2(goal[1], goal[0])
                
                # Always go the shorter way for partial paths
                angle_diff = goal_angle - start_angle
                if angle_diff > math.pi:
                    angle_diff -= 2 * math.pi
                elif angle_diff < -math.pi:
                    angle_diff += 2 * math.pi
                
                for t in range(cfg.trajectory_length):
                    alpha = t / (cfg.trajectory_length - 1)
                    current_angle = start_angle + alpha * angle_diff
                    
                    radius_var = 0.5 * torch.sin(current_angle * 2)
                    radius_x = racing_radius_x + radius_var
                    radius_y = racing_radius_y + radius_var * 0.8
                    
                    q[b, t, 0] = radius_x * torch.cos(current_angle)
                    q[b, t, 1] = radius_y * torch.sin(current_angle)
                
                q[b, 0] = start
                q[b, -1] = goal
        
        # Add noise for diffusion initialization
        q += torch.randn_like(q) * 0.3
        
        return q

def create_potential_training_data(batch_size=16, device='cuda'):
    """Create training data for potential-based diffusion."""
    trajectories = []
    starts = []
    goals = []
    obstacles_list = []
    obstacle_masks = []
    
    racing_radius_x = 21.875
    racing_radius_y = 14.0
    
    for i in range(batch_size):
        start_angle = np.random.uniform(0, 2*np.pi)
        angle_span = np.random.uniform(1.8*np.pi, 2.8*np.pi)  # 324-504 degrees
        
        # Create trajectory points
        angles = np.linspace(start_angle, start_angle + angle_span, cfg.trajectory_length)
        points = []
        
        for angle in angles:
            # Racing line with small realistic variations
            radius_var = 0.7 * np.sin(angle * 2.5) + 0.3 * np.cos(angle * 4)
            radius_x = racing_radius_x + radius_var
            radius_y = racing_radius_y + radius_var * 0.8
            
            point = [radius_x * np.cos(angle), radius_y * np.sin(angle)]
            points.append(point)
        
        # Apply smoothing (key for potential-based approach!)
        points = np.array(points)
        for _ in range(3):  # Multiple smoothing passes
            points[1:-1] = 0.25 * points[:-2] + 0.5 * points[1:-1] + 0.25 * points[2:]
        
        trajectories.append(points)
        starts.append(points[0])
        goals.append(points[-1])
        
        # Add obstacles within track (25-50% of track width)
        obs_positions = []
        obs_mask = []
        
        # Random number of obstacles (1-3)
        num_obs = np.random.randint(1, 4)  # 1, 2, or 3 obstacles
        track_width = racing_radius_x - (racing_radius_x * 0.6)  # Approximate track width
        
        for k in range(3):
            if k < num_obs:
                # Place obstacles along the racing path but within track bounds
                obs_angle = start_angle + (k + 0.3 + np.random.uniform(-0.2, 0.2)) * angle_span / num_obs
                
                # Position on racing line with some variation
                radius_offset = np.random.uniform(-3.0, 3.0)  # Small offset from racing line
                obs_radius_x = racing_radius_x + radius_offset
                obs_radius_y = racing_radius_y + radius_offset * 0.8
                
                obs_x = obs_radius_x * np.cos(obs_angle)
                obs_y = obs_radius_y * np.sin(obs_angle)
                
                # Obstacle size: 25-50% of track width
                obs_size = np.random.uniform(0.25 * track_width, 0.5 * track_width)
                obs_size = np.clip(obs_size, 2.5, 4.5)  # Reasonable size limits
                
                obs_positions.append([obs_x, obs_y, obs_size])
                obs_mask.append(True)
            else:
                obs_positions.append([0.0, 0.0, 0.0])
                obs_mask.append(False)
        
        obstacles_list.append(obs_positions)
        obstacle_masks.append(obs_mask)
    
    # Convert to tensors
    trajectories = np.array(trajectories)
    starts = np.array(starts)
    goals = np.array(goals)
    obstacles_list = np.array(obstacles_list)
    obstacle_masks = np.array(obstacle_masks)
    
    return (torch.tensor(trajectories, dtype=torch.float32, device=device),
            torch.tensor(starts, dtype=torch.float32, device=device),
            torch.tensor(goals, dtype=torch.float32, device=device),
            torch.tensor(obstacles_list, dtype=torch.float32, device=device),
            torch.tensor(obstacle_masks, dtype=torch.bool, device=device))