import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional
import math

from config import cfg

class PotentialBasedDiffusionModel(nn.Module):
    """
    Potential Based Diffusion Motion Planning model.
    Based on the actual paper: learns energy functions that can be optimized via gradients.
    """
    
    def __init__(self, trajectory_length=500, state_dim=2, hidden_dim=128, num_layers=4):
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
        timesteps expected in normalized [0,1] range (float tensor shape [B])
        """
        B, T, D = trajectories.shape
        
        # Time embedding: timesteps is [B]
        t_emb = self.time_embed(timesteps.float().unsqueeze(-1))  # [B, hidden_dim]
        
        # Trajectory embedding
        h = self.input_proj(trajectories)  # [B, T, hidden_dim]
        h = h + self.pos_embed[:T].unsqueeze(0)
        h = h + t_emb.unsqueeze(1)  # broadcast time embedding to every waypoint
        
        # Add context
        if context is not None:
            if 'start_states' in context:
                start_feat = self.start_embed(context['start_states'])
                # start_feat shape: [B, hidden_dim] -> apply to first position
                h[:, 0] = h[:, 0] + start_feat.squeeze(1) if start_feat.ndim == 3 else h[:,0] + start_feat
                                
            if 'goal_states' in context:
                goal_feat = self.goal_embed(context['goal_states'])
                h[:, -1] = h[:, -1] + goal_feat.squeeze(1) if goal_feat.ndim == 3 else h[:, -1] + goal_feat
        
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
        
        # normalize time to [0, 1]
        t_norm = timesteps.float() / max(self.scheduler.num_timesteps - 1, 1)

        # Compute energy
        energy = self.model(noisy_trajectories, t_norm, context)
        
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
    
    def sample_with_potential_optimization(self, num_samples, context, num_steps=50):
        """Proper diffusion sampling with gradient computation."""

        self.model.eval()

        with torch.enable_grad():
            # Initialize trajectory near racing line
            q = self._initialize_racing_paths(num_samples, context)
            q = q.detach().requires_grad_(True)

            print(f"[INFO] Running diffusion sampler ({num_steps} steps)...")

            for step in range(num_steps):

                # Compute energies
                (
                    total_energy,
                    model_energy,
                    obstacle_energy,
                    track_energy,
                    smoothness_energy
                ) = self._compute_composed_energy_fixed(q, step, num_steps, context)

                # Compute gradient wrt trajectory
                energy_grad = torch.autograd.grad(
                    outputs=total_energy.sum(),
                    inputs=q,
                    create_graph=False,
                    retain_graph=False,
                    only_inputs=True
                )[0]

                # Debug prints (only a few steps) - show energy_grad norm (not q.grad)
                if step in (0, num_steps//2, num_steps-1):
                    try:
                        print(
                            f"[STEP {step}] "
                            f"E_model={model_energy.mean().item():.3f} | "
                            f"E_obs={obstacle_energy.mean().item():.3f} | "
                            f"E_track={track_energy.mean().item():.3f} | "
                            f"E_smooth={smoothness_energy.mean().item():.3f} | "
                            f"|grad|={energy_grad.norm().item():.3f}"
                        )
                    except Exception:
                        # in rare cases shapes/NaNs might break printing; continue silently
                        pass

                # Step-size and noise
                # Use denom (num_steps-1) so last step has small but non-zero multiplier
                denom = max(num_steps - 1, 1)
                step_size = 0.02 * (1.0 - (step / denom))
                noise_scale = 0.01 * (1.0 - (step / denom))
                noise = torch.randn_like(q) * noise_scale

                # Update trajectory
                with torch.no_grad():
                    q_new = q - step_size * energy_grad + noise

                    # Enforce boundary constraints
                    q_new[:, 0] = context['start_states']
                    q_new[:, -1] = context['goal_states']

                    # Enable gradient for next iteration
                    q = q_new.detach().requires_grad_(True)

            print("[INFO] Diffusion sampling complete.")
            return q.detach()


    def _compute_composed_energy_fixed(self, trajectories, step, num_steps, context):
        """
        Compute composed energy with correct normalized time and full gradient support.
        This version is used during sampling.
        """
        batch_size = trajectories.shape[0]

        # --- 1. Normalized timestep in [0, 1] ---
        denom = max(num_steps - 1, 1)
        t_norm = torch.full(
            (batch_size,),
            float(step) / denom,
            device=trajectories.device
        )

        # --- 2. Learned model energy ---
        model_energy = self.model(trajectories, t_norm, context)

        # --- 3. Analytic energies ---
        obstacle_energy   = self._compute_obstacle_energy_differentiable(trajectories, context)
        track_energy      = self._compute_track_energy_differentiable(trajectories)
        smoothness_energy = self._compute_smoothness_energy_differentiable(trajectories)

        # --- 4. Compose weights (same as paper & README) ---
        total_energy = (
            model_energy
            + 8.0 * obstacle_energy
            + 2.0 * track_energy
            + 1.0 * smoothness_energy
        )

        # Return ALL pieces so sampler can log them
        return total_energy, model_energy, obstacle_energy, track_energy, smoothness_energy


    def _compute_obstacle_energy_differentiable(self, trajectories, context):
        """Differentiable obstacle avoidance energy (stable squared hinge penalty)."""
        
        batch_size = trajectories.shape[0]
        device = trajectories.device
        
        obstacle_energy = torch.zeros(batch_size, device=device)
        
        obstacles = context['obstacles']
        obstacle_mask = context['obstacle_mask']
        
        for i in range(batch_size):
            traj = trajectories[i]  # [seq_len, 2]
            obs = obstacles[i]      # [max_obstacles, 3]
            mask = obstacle_mask[i] # [max_obstacles]
            
            for j in range(obs.shape[0]):
                if mask[j]:
                    obs_pos = obs[j, :2]  # [2]
                    obs_radius = obs[j, 2]
                    safety_margin = 1
                    
                    # Distance from each trajectory point to obstacle center
                    dists = torch.norm(traj - obs_pos, dim=1)  # [seq_len]
                    
                    # Barrier distance: positive when inside safety zone
                    barrier_dist = obs_radius + safety_margin
                    violations = barrier_dist - dists  # positive if inside
                    
                    # Use stable squared hinge: relu(violations)^2 (avoids exp explosion)
                    inside = F.relu(violations)
                    if inside.numel() > 0:
                        energy = torch.sum(inside**2)
                        obstacle_energy[i] += energy
        
        return obstacle_energy


    def _compute_track_energy_differentiable(self, trajectories):
        """Differentiable track boundary energy (squared hinge penalties)."""
        
        batch_size = trajectories.shape[0]
        device = trajectories.device
        
        track_energy = torch.zeros(batch_size, device=device)
        
        # Track parameters
        track_outer_x = 25.0
        track_outer_y = 16.0
        track_inner_x = 18.75
        track_inner_y = 12.0
        
        for i in range(batch_size):
            traj = trajectories[i]  # [seq_len, 2]
            x, y = traj[:, 0], traj[:, 1]
            
            # Outer boundary violations (ellipse equation): positive means outside
            outer_violation = (x / track_outer_x)**2 + (y / track_outer_y)**2 - 1.0
            outer_pen = F.relu(outer_violation)
            if outer_pen.numel() > 0:
                track_energy[i] += torch.sum(outer_pen**2)
            
            # Inner boundary violations: positive means inside forbidden inner ellipse
            inner_violation = 1.0 - ((x / track_inner_x)**2 + (y / track_inner_y)**2)
            inner_pen = F.relu(inner_violation)
            if inner_pen.numel() > 0:
                track_energy[i] += torch.sum(inner_pen**2)
        
        return track_energy


    def _compute_smoothness_energy_differentiable(self, trajectories):
        """Differentiable smoothness energy."""
        
        batch_size = trajectories.shape[0]
        device = trajectories.device
        
        smoothness_energy = torch.zeros(batch_size, device=device)
        
        for i in range(batch_size):
            traj = trajectories[i]  # [seq_len, 2]
            
            # Velocity and acceleration
            velocities = traj[1:] - traj[:-1]  # [seq_len-1, 2]
            if velocities.shape[0] < 2:
                smoothness_energy[i] = 0.0
                continue
            
            accelerations = velocities[1:] - velocities[:-1]  # [seq_len-2, 2]
            
            # L2 norm of accelerations (curvature penalty)
            if accelerations.shape[0] == 0:
                smoothness_energy[i] = 0.0
            else:
                acc_norms = torch.norm(accelerations, dim=1)  # [seq_len-2]
                smoothness_energy[i] = torch.mean(acc_norms**2)
        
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
                # Clean counterclockwise loop 
                start_angle = torch.atan2(start[1], start[0])
                
                # Clean full loop: just over 360 degrees
                angle_span = 2.05 * math.pi
                
                # Create smooth counterclockwise path
                for t in range(cfg.trajectory_length):
                    alpha = t / (cfg.trajectory_length - 1)
                    current_angle = start_angle + alpha * angle_span
                    
                    # Small variations to avoid perfect circles
                    radius_var = 0.3 * torch.sin(current_angle * 3)
                    radius_x = racing_radius_x + radius_var
                    radius_y = racing_radius_y + radius_var * 0.8
                    
                    q[b, t, 0] = radius_x * torch.cos(current_angle)
                    q[b, t, 1] = radius_y * torch.sin(current_angle)
                
                # Force exact endpoints
                q[b, 0] = start
                q[b, -1] = start  # Close the loop
                
            else:
                # Partial path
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
    """Create training data that matches quick demo obstacle placement."""
    trajectories = []
    starts = []
    goals = []
    obstacles_list = []
    obstacle_masks = []
    
    racing_radius_x = 21.875
    racing_radius_y = 14.0
    track_width = racing_radius_x - (racing_radius_x * 0.75)
    obs_small = track_width * 0.30  # 0.9375m
    obs_large = track_width * 0.45  # 1.40625m
    
    for i in range(batch_size):
        start_angle = np.random.uniform(0, 2*np.pi)
        angle_span = np.random.uniform(1.8*np.pi, 2.8*np.pi)
        
        # Create base racing trajectory
        angles = np.linspace(start_angle, start_angle + angle_span, cfg.trajectory_length)
        points = []
        
        for angle in angles:
            radius_var = 0.7 * np.sin(angle * 2.5) + 0.3 * np.cos(angle * 4)
            radius_x = racing_radius_x + radius_var
            radius_y = racing_radius_y + radius_var * 0.8
            
            point = [radius_x * np.cos(angle), radius_y * np.sin(angle)]
            points.append(point)
        
        # Apply smoothing
        points = np.array(points)
        for _ in range(3):
            points[1:-1] = 0.25 * points[:-2] + 0.5 * points[1:-1] + 0.25 * points[2:]
        
        # FIXED: Use the EXACT same obstacle placement as quick demo
        obs_positions = []
        obs_mask = []
        
        # Use quick demo style obstacle placement
        quick_demo_obstacles = [
            [racing_radius_x*0.6, racing_radius_y*0.75, obs_small],     # Same as quick demo
            [-racing_radius_x*0.85, racing_radius_y*0.4, obs_large],   # Same as quick demo
            [0.0, 0.0, 0.0]                                            # Empty slot
        ]
        
        quick_demo_mask = [True, True, False]
        
        # Add some variation while keeping the same general positions
        for k in range(3):
            if k < 2:  # Only use first 2 obstacles like quick demo
                base_obs = quick_demo_obstacles[k]
                # Add small random variations to obstacle positions
                var_x = np.random.uniform(-2.0, 2.0)
                var_y = np.random.uniform(-1.5, 1.5)
                obs_x = base_obs[0] + var_x
                obs_y = base_obs[1] + var_y  
                obs_size = base_obs[2] + np.random.uniform(-0.2, 0.2)  # Small size variation
                
                obs_positions.append([obs_x, obs_y, obs_size])
                obs_mask.append(True)
            else:
                obs_positions.append([0.0, 0.0, 0.0])
                obs_mask.append(False)
        
        obstacles_list.append(obs_positions)
        obstacle_masks.append(obs_mask)
        
        # Apply the SAME obstacle avoidance as quick demo working method
        points_modified = points.copy()
        for obs_pos, is_valid in zip(obs_positions, obs_mask):
            if is_valid and obs_pos[2] > 0:
                obs_x, obs_y, obs_radius = obs_pos
                safety_radius = obs_radius + 1.0  # Same 1m safety as quick demo
                
                for j in range(len(points_modified)):
                    point = points_modified[j]
                    dist = np.sqrt((point[0] - obs_x)**2 + (point[1] - obs_y)**2)
                    
                    if dist < safety_radius:
                        if dist > 0.1:
                            push_factor = safety_radius / dist
                            direction_x = (point[0] - obs_x) / dist
                            direction_y = (point[1] - obs_y) / dist
                            
                            new_x = obs_x + direction_x * safety_radius
                            new_y = obs_y + direction_y * safety_radius
                            
                            # Same blending as quick demo
                            blend_factor = 0.7
                            points_modified[j][0] = blend_factor * new_x + (1 - blend_factor) * point[0]
                            points_modified[j][1] = blend_factor * new_y + (1 - blend_factor) * point[1]
        
        # Final smoothing
        for _ in range(2):
            points_modified[1:-1] = 0.3 * points_modified[:-2] + 0.4 * points_modified[1:-1] + 0.3 * points_modified[2:]
        
        trajectories.append(points_modified)
        starts.append(points_modified[0])
        goals.append(points_modified[-1])
    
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
