import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple
import math

from potential_config import cfg

class TrajectoryDiffusionModel(nn.Module):
    """
    Standard diffusion model for trajectory prediction.
    Instead of energy-based training, this uses standard DDPM noise prediction.
    """
    
    def __init__(self, 
                 trajectory_length: int = cfg.trajectory_length,
                 state_dim: int = cfg.state_dim,
                 hidden_dim: int = cfg.hidden_dim,
                 num_layers: int = cfg.num_layers,
                 time_embed_dim: int = cfg.time_embed_dim,
                 dropout: float = cfg.dropout,
                 max_obstacles: int = 10):
        super().__init__()
        
        self.trajectory_length = trajectory_length
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.max_obstacles = max_obstacles
        
        # Time embedding (sinusoidal)
        self.time_embed = nn.Sequential(
            nn.Linear(time_embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Trajectory embedding
        self.traj_embed = nn.Linear(state_dim, hidden_dim)
        
        # Position embedding
        self.pos_embed = nn.Parameter(torch.randn(trajectory_length, hidden_dim) * 0.02)
        
        # Context embedding for start/goal/obstacles
        self.start_embed = nn.Linear(state_dim, hidden_dim)
        self.goal_embed = nn.Linear(state_dim, hidden_dim)
        self.obstacle_embed = nn.Sequential(
            nn.Linear(3, hidden_dim),  # (x, y, radius)
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Main processing layers
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=8,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                activation='gelu',
                batch_first=True
            )
            for _ in range(num_layers)
        ])
        
        # Output layer - predicts noise
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, state_dim)
        )
        
    def _timestep_embedding(self, timesteps: torch.Tensor, dim: int):
        """Create sinusoidal timestep embeddings."""
        device = timesteps.device
        half_dim = dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = timesteps[:, None] * embeddings[None, :]
        embeddings = torch.cat([torch.sin(embeddings), torch.cos(embeddings)], dim=-1)
        return embeddings
        
    def forward(self, noisy_trajectories: torch.Tensor, timesteps: torch.Tensor, 
                context: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        """
        Forward pass - predicts noise to be removed.
        
        Args:
            noisy_trajectories: [B, T, state_dim] - trajectories with noise added
            timesteps: [B] - diffusion timesteps
            context: Dict with start_states, goal_states, obstacles, etc.
        
        Returns:
            predicted_noise: [B, T, state_dim] - predicted noise to remove
        """
        B, T, D = noisy_trajectories.shape
        
        # Time embedding
        t_embed = self._timestep_embedding(timesteps, cfg.time_embed_dim)
        t_embed = self.time_embed(t_embed)  # [B, hidden_dim]
        
        # Trajectory embedding
        x = self.traj_embed(noisy_trajectories)  # [B, T, hidden_dim]
        x = x + self.pos_embed[None, :T, :]  # Add positional encoding
        x = x + t_embed[:, None, :]  # Add time embedding to each point
        
        # Context conditioning
        if context is not None:
            context_features = []
            
            # Start state conditioning
            if 'start_states' in context:
                start_feat = self.start_embed(context['start_states'])  # [B, hidden_dim]
                context_features.append(start_feat)
            
            # Goal state conditioning  
            if 'goal_states' in context:
                goal_feat = self.goal_embed(context['goal_states'])  # [B, hidden_dim]
                context_features.append(goal_feat)
            
            # Obstacle conditioning
            if 'obstacles' in context and 'obstacle_mask' in context:
                obstacles = context['obstacles']  # [B, max_obstacles, 3]
                mask = context['obstacle_mask']  # [B, max_obstacles]
                
                # Only process valid obstacles
                if mask.any():
                    obs_feat = self.obstacle_embed(obstacles)  # [B, max_obstacles, hidden_dim]
                    # Mask invalid obstacles
                    obs_feat = obs_feat * mask.unsqueeze(-1).float()
                    # Pool obstacle features
                    obs_pooled = obs_feat.sum(dim=1) / (mask.sum(dim=1, keepdim=True).float() + 1e-6)
                    context_features.append(obs_pooled)
            
            # Add context features to trajectory
            if context_features:
                context_concat = torch.stack(context_features, dim=1)  # [B, num_context, hidden_dim]
                # Concatenate context with trajectory
                x = torch.cat([context_concat, x], dim=1)  # [B, num_context + T, hidden_dim]
        
        # Apply transformer layers
        for layer in self.layers:
            x = layer(x)
        
        # Extract trajectory features (remove context features if added)
        if context is not None and context_features:
            x = x[:, len(context_features):, :]  # [B, T, hidden_dim]
        
        # Predict noise
        predicted_noise = self.output_layer(x)  # [B, T, state_dim]
        
        return predicted_noise

class StandardDiffusionTrainer:
    """Standard diffusion training that actually works."""
    
    def __init__(self, model, scheduler, device):
        self.model = model
        self.scheduler = scheduler  
        self.device = device
        
    def training_step(self, clean_trajectories: torch.Tensor, 
                     context: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Diffusion training with strong smoothness for racing trajectories."""
        
        batch_size = clean_trajectories.shape[0]
        
        # Sample random timesteps
        timesteps = torch.randint(0, self.scheduler.num_train_timesteps, 
                                (batch_size,), device=self.device)
        
        # Add noise
        noise = torch.randn_like(clean_trajectories)
        noisy_trajectories = self.scheduler.add_noise(clean_trajectories, noise, timesteps)
        
        # Predict noise
        predicted_noise = self.model(noisy_trajectories, timesteps, context)
        
        # Primary noise prediction loss
        loss = F.mse_loss(predicted_noise, noise)
        
        if context is not None:
            denoised_traj = noisy_trajectories - predicted_noise
            
            # Start/goal constraints
            if 'start_states' in context and 'goal_states' in context:
                start_loss = F.mse_loss(denoised_traj[:, 0], context['start_states'])
                goal_loss = F.mse_loss(denoised_traj[:, -1], context['goal_states'])
                loss = loss + (start_loss + goal_loss) * 2.0
            
            # STRONG SMOOTHNESS CONSTRAINT - Key for racing trajectories!
            # First derivative (velocity) should be consistent
            velocity = denoised_traj[:, 1:] - denoised_traj[:, :-1]
            
            # Second derivative (acceleration) should be small
            acceleration = velocity[:, 1:] - velocity[:, :-1]
            
            # Minimize acceleration (creates smooth curves)
            smoothness_loss = torch.mean(acceleration**2)
            loss = loss + smoothness_loss * 5.0  # Strong smoothness weight
            
            # Consistent speed (velocity magnitude should be roughly constant)
            velocity_magnitude = torch.norm(velocity, dim=-1)
            speed_consistency = torch.var(velocity_magnitude, dim=1).mean()
            loss = loss + speed_consistency * 2.0
        
        return loss
    
    def sample(self, batch_size: int, context: Dict[str, torch.Tensor], 
              num_steps: int = 50) -> torch.Tensor:
        """Sample trajectories with proper directional flow around track."""
        
        shape = (batch_size, cfg.trajectory_length, cfg.state_dim)
        
        # Initialize with proper racing line path
        sample = torch.zeros(shape, device=self.device)
        
        if context is not None and 'start_states' in context and 'goal_states' in context:
            starts = context['start_states']
            goals = context['goal_states']
            
            # Use correct racing line radius
            racing_radius_x = 21.875
            racing_radius_y = 14.0
            
            for b in range(batch_size):
                start = starts[b]
                goal = goals[b]
                
                # Compute angles for start and goal
                start_angle = torch.atan2(start[1], start[0])
                goal_angle = torch.atan2(goal[1], goal[0])
                
                # Calculate angle difference - ALWAYS go the longer way for full laps
                angle_diff = goal_angle - start_angle
                
                # Force going around the track (not taking shortcuts)
                if torch.abs(angle_diff) < torch.pi:
                    # If difference is small, go the long way around
                    if angle_diff >= 0:
                        angle_diff = angle_diff - 2 * torch.pi  # Go around the other way
                    else:
                        angle_diff = angle_diff + 2 * torch.pi  # Go around the other way
                
                # Create trajectory from start to goal around track
                for t in range(cfg.trajectory_length):
                    alpha = t / (cfg.trajectory_length - 1)
                    current_angle = start_angle + alpha * angle_diff
                    
                    # Use correct racing line radius with small variations
                    radius_var = 1.0 * torch.sin(current_angle * 2)
                    radius_x = racing_radius_x + radius_var
                    radius_y = racing_radius_y + radius_var * 0.8
                    
                    sample[b, t, 0] = radius_x * torch.cos(current_angle)
                    sample[b, t, 1] = radius_y * torch.sin(current_angle)
                
                # Force exact start/end points
                sample[b, 0] = start
                sample[b, -1] = goal
            
            # Add noise for diffusion
            sample = sample + torch.randn_like(sample) * 1.5
            
        else:
            # Fallback
            for b in range(batch_size):
                angles = torch.linspace(0, 2*np.pi, cfg.trajectory_length, device=self.device)
                radius = 21.875 + b * 1.0
                sample[b, :, 0] = radius * torch.cos(angles)
                sample[b, :, 1] = radius * torch.sin(angles)
        
        timesteps = torch.linspace(self.scheduler.num_train_timesteps - 1, 0, 
                                 num_steps, dtype=torch.long, device=self.device)
        
        for i, t in enumerate(timesteps):
            with torch.no_grad():
                # Predict noise
                predicted_noise = self.model(sample, t.expand(batch_size), context)
                
                # Apply denoising step
                sample = self.scheduler.step(predicted_noise, t.item(), sample)
                
                # Force start/goal constraints
                if context is not None:
                    if 'start_states' in context:
                        sample[:, 0] = context['start_states']
                    if 'goal_states' in context:
                        sample[:, -1] = context['goal_states']
        
        return sample
        
        timesteps = torch.linspace(self.scheduler.num_train_timesteps - 1, 0, 
                                 num_steps, dtype=torch.long, device=self.device)
        
        for i, t in enumerate(timesteps):
            with torch.no_grad():
                # Predict noise
                predicted_noise = self.model(sample, t.expand(batch_size), context)
                
                # Apply denoising step
                sample = self.scheduler.step(predicted_noise, t.item(), sample)
                
                # APPLY TRACK GEOMETRY CONSTRAINTS
                for b in range(batch_size):
                    for t_idx in range(cfg.trajectory_length):
                        point = sample[b, t_idx]
                        x, y = point[0], point[1]
                        radius = torch.sqrt(x**2 + y**2)
                        
                        # Keep points on track (between inner and outer boundaries)
                        outer_limit = cfg.track_scale_x * 0.9
                        inner_limit = cfg.track_scale_x * cfg.wall_inner_ratio * 1.1
                        
                        if radius > outer_limit:
                            # Scale back to outer boundary
                            scale = outer_limit / radius
                            sample[b, t_idx] = point * scale
                        elif radius < inner_limit:
                            # Scale out to inner boundary
                            scale = inner_limit / radius
                            sample[b, t_idx] = point * scale
                
                # CONSTRAINT ENFORCEMENT
                if context is not None:
                    # Force start point
                    if 'start_states' in context:
                        sample[:, 0] = context['start_states']
                    
                    # Force goal point  
                    if 'goal_states' in context:
                        sample[:, -1] = context['goal_states']
                    
                    # Enhanced obstacle avoidance with racing line preservation
                    if 'obstacles' in context and 'obstacle_mask' in context:
                        obstacles = context['obstacles']
                        mask = context['obstacle_mask']
                        
                        for b in range(batch_size):
                            for obs_idx in range(obstacles.shape[1]):
                                if mask[b, obs_idx]:
                                    obs_pos = obstacles[b, obs_idx, :2]
                                    obs_radius = obstacles[b, obs_idx, 2]
                                    
                                    # Check each trajectory point
                                    for t_idx in range(cfg.trajectory_length):
                                        point = sample[b, t_idx]
                                        diff = point - obs_pos
                                        dist = torch.norm(diff)
                                        
                                        # Push away if too close, but maintain track geometry
                                        if dist < obs_radius + 4.0:
                                            if dist > 0.1:
                                                # Push direction
                                                push_dir = diff / dist
                                                push_dist = (obs_radius + 4.0) - dist + 0.5
                                                new_point = point + push_dir * push_dist
                                                
                                                # Project back to track if pushed outside
                                                new_x, new_y = new_point[0], new_point[1]
                                                new_radius = torch.sqrt(new_x**2 + new_y**2)
                                                
                                                if new_radius > outer_limit or new_radius < inner_limit:
                                                    # Find alternative track position
                                                    target_radius = 10.0  # Racing line radius
                                                    angle = torch.atan2(new_y, new_x)
                                                    sample[b, t_idx, 0] = target_radius * torch.cos(angle)
                                                    sample[b, t_idx, 1] = target_radius * torch.sin(angle)
                                                else:
                                                    sample[b, t_idx] = new_point
        
        return sample