import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional, List, Tuple
import math
import random

from config import cfg


# =============================================================================
# Shared Obstacle Generation Utilities (used by both training and inference)
# =============================================================================

def get_track_tangent_angle(obs_x: float, obs_y: float) -> float:
    """
    Compute the tangent angle to the elliptical track centerline at the obstacle position.
    The tangent is perpendicular to the radial direction for an ellipse.
    For an ellipse x²/a² + y²/b² = 1, the tangent at (x,y) has slope -b²x/(a²y).
    """
    # Use the racing line ellipse parameters
    a = cfg.racing_radius_x
    b = cfg.racing_radius_y

    # Project obstacle to racing line to find tangent
    angle = math.atan2(obs_y, obs_x)

    # Point on racing line at same angle
    racing_x = a * math.cos(angle)
    racing_y = b * math.sin(angle)

    # Tangent vector to ellipse at (racing_x, racing_y)
    # Derivative: dx/dt = -a*sin(t), dy/dt = b*cos(t) where t is parametric angle
    tangent_x = -a * math.sin(angle)
    tangent_y = b * math.cos(angle)

    # Normalize and get angle
    tangent_angle = math.atan2(tangent_y, tangent_x)

    return tangent_angle


def obstacle_blocks_track(obs_x: float, obs_y: float, obs_major: float, obs_minor: float,
                          safety_margin: float) -> bool:
    """
    Check if obstacle + safety zone blocks the entire track width.
    Uses the max of major/minor axis plus safety margin as effective radius for blocking check.
    """
    # Use larger axis for conservative blocking check
    effective_radius = max(obs_major, obs_minor) + safety_margin

    angle = math.atan2(obs_y, obs_x)

    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    if abs(cos_a) < 1e-6:
        cos_a = 1e-6
    if abs(sin_a) < 1e-6:
        sin_a = 1e-6

    outer_x = cfg.track_scale_x
    outer_y = cfg.track_scale_y
    outer_r = 1.0 / math.sqrt((cos_a/outer_x)**2 + (sin_a/outer_y)**2)

    inner_x = cfg.track_scale_x * cfg.wall_inner_ratio
    inner_y = cfg.track_scale_y * cfg.wall_inner_ratio
    inner_r = 1.0 / math.sqrt((cos_a/inner_x)**2 + (sin_a/inner_y)**2)

    obs_dist = math.sqrt(obs_x**2 + obs_y**2)

    room_outside = outer_r - (obs_dist + effective_radius)
    room_inside = (obs_dist - effective_radius) - inner_r

    min_clearance = cfg.min_track_clearance
    return not (room_outside >= min_clearance or room_inside >= min_clearance)


def get_track_position(angle_deg: float, radial_offset: float = 0.0) -> List[float]:
    """Get position on track at given angle with radial offset from racing line."""
    angle = math.radians(angle_deg)
    base_x = cfg.racing_radius_x * math.cos(angle)
    base_y = cfg.racing_radius_y * math.sin(angle)
    
    dist = math.sqrt(base_x**2 + base_y**2)
    if dist > 0.1:
        dir_x = base_x / dist
        dir_y = base_y / dist
    else:
        dir_x, dir_y = 1.0, 0.0
    
    return [base_x + dir_x * radial_offset, base_y + dir_y * radial_offset]


def generate_valid_obstacle(existing_angles: List[float],
                            safety_margin: float,
                            major_axis: float = None,
                            minor_axis: float = None,
                            max_attempts: int = 50) -> Tuple[Optional[List[float]], Optional[float]]:
    """
    Generate a valid obstacle on/near the racing line.
    Returns ([x, y, major_axis, minor_axis, orientation_angle], track_angle) or (None, None) if failed.

    The obstacle is an ellipse with:
    - major_axis: semi-axis along the track tangent direction
    - minor_axis: semi-axis along the radial direction
    - orientation_angle: angle of major axis (tangent to track centerline)
    """
    if major_axis is None:
        major_axis = cfg.obstacle_major_axis
    if minor_axis is None:
        minor_axis = cfg.obstacle_minor_axis

    for _ in range(max_attempts):
        angle = random.uniform(0, 360)

        # Check angular separation from existing obstacles
        too_close = False
        for existing in existing_angles:
            diff = abs(angle - existing)
            diff = min(diff, 360 - diff)
            if diff < cfg.min_obstacle_angular_separation:
                too_close = True
                break

        if too_close:
            continue

        # Random radial offset from racing line
        radial_offset = random.uniform(-cfg.obstacle_radial_offset_range, cfg.obstacle_radial_offset_range)

        pos = get_track_position(angle, radial_offset)
        obs_x, obs_y = pos[0], pos[1]

        # Compute tangent angle at obstacle position (orientation of major axis)
        orientation_angle = get_track_tangent_angle(obs_x, obs_y)

        if not obstacle_blocks_track(obs_x, obs_y, major_axis, minor_axis, safety_margin):
            return [obs_x, obs_y, major_axis, minor_axis, orientation_angle], angle

    return None, None


def generate_valid_obstacles(num_obstacles: int, safety_margin: float,
                             major_axis: float = None,
                             minor_axis: float = None,
                             max_obstacles: int = None) -> Tuple[List[List[float]], List[bool]]:
    """
    Generate multiple valid obstacles.
    Returns (obstacles_list padded to max_obstacles or num_obstacles, mask_list).
    Each obstacle is [x, y, major_axis, minor_axis, orientation_angle].
    """
    valid_obstacles = []
    obstacle_angles = []

    for _ in range(num_obstacles):
        result, angle = generate_valid_obstacle(
            existing_angles=obstacle_angles,
            safety_margin=safety_margin,
            major_axis=major_axis,
            minor_axis=minor_axis
        )
        if result is not None:
            valid_obstacles.append(result)
            obstacle_angles.append(angle)

    # Determine padding size
    # For backward compatibility with existing models trained on max 3 obstacles,
    # we pad to at least 3. If more obstacles are requested, pad to that number.
    if max_obstacles is None:
        pad_size = max(3, num_obstacles)  # At least 3 for backward compatibility, or num_obstacles if larger
    else:
        pad_size = max(max_obstacles, num_obstacles)  # Use the larger of the two
    
    # Pad to pad_size obstacles (5 values per obstacle: x, y, major, minor, angle)
    obs_positions = []
    obs_mask = []
    for j in range(pad_size):
        if j < len(valid_obstacles):
            obs_positions.append(valid_obstacles[j])
            obs_mask.append(True)
        else:
            obs_positions.append([0.0, 0.0, 0.0, 0.0, 0.0])
            obs_mask.append(False)

    return obs_positions, obs_mask


def compute_ellipse_clearance(traj: np.ndarray, obs_x: float, obs_y: float,
                               major: float, minor: float,
                               orientation: float) -> float:
    """
    Compute minimum clearance from trajectory to ellipse boundary.
    Returns the minimum signed distance (positive = outside, negative = inside).
    """
    min_clearance = float('inf')

    for i in range(len(traj)):
        px, py = traj[i, 0], traj[i, 1]

        # Transform point to ellipse-local coordinates
        dx = px - obs_x
        dy = py - obs_y

        cos_o = math.cos(-orientation)
        sin_o = math.sin(-orientation)

        local_x = dx * cos_o - dy * sin_o
        local_y = dx * sin_o + dy * cos_o

        # Effective radius in the direction of the point
        if major > 0 and minor > 0:
            angle_local = math.atan2(local_y, local_x)
            effective_radius = 1.0 / math.sqrt(
                (math.cos(angle_local) / major)**2 + (math.sin(angle_local) / minor)**2
            )
            point_dist = math.sqrt(local_x**2 + local_y**2)
            signed_distance = point_dist - effective_radius
        else:
            signed_distance = float('inf')

        min_clearance = min(min_clearance, signed_distance)

    return min_clearance


def point_to_ellipse_distance(px: float, py: float,
                               obs_x: float, obs_y: float,
                               major: float, minor: float,
                               orientation: float) -> Tuple[float, float, float]:
    """
    Compute the signed distance from a point to an ellipse boundary.

    Args:
        px, py: point coordinates
        obs_x, obs_y: ellipse center
        major, minor: semi-axes (major along orientation direction)
        orientation: angle of major axis in radians

    Returns:
        (signed_distance, outward_dir_x, outward_dir_y)
        signed_distance > 0 means point is outside ellipse
        signed_distance < 0 means point is inside ellipse
    """
    # Transform point to ellipse-local coordinates
    dx = px - obs_x
    dy = py - obs_y

    cos_o = math.cos(-orientation)
    sin_o = math.sin(-orientation)

    # Rotate to align ellipse with axes
    local_x = dx * cos_o - dy * sin_o
    local_y = dx * sin_o + dy * cos_o

    # Normalized distance (1.0 means on ellipse boundary)
    if major > 0 and minor > 0:
        normalized_dist = math.sqrt((local_x / major)**2 + (local_y / minor)**2)
    else:
        normalized_dist = float('inf')

    # Compute outward direction (gradient of ellipse equation)
    if normalized_dist > 1e-6:
        # Gradient in local coords: (2x/a², 2y/b²)
        grad_local_x = 2 * local_x / (major**2) if major > 0 else 0
        grad_local_y = 2 * local_y / (minor**2) if minor > 0 else 0

        grad_norm = math.sqrt(grad_local_x**2 + grad_local_y**2)
        if grad_norm > 1e-6:
            grad_local_x /= grad_norm
            grad_local_y /= grad_norm

        # Rotate back to global coords
        cos_o_inv = math.cos(orientation)
        sin_o_inv = math.sin(orientation)
        outward_x = grad_local_x * cos_o_inv - grad_local_y * sin_o_inv
        outward_y = grad_local_x * sin_o_inv + grad_local_y * cos_o_inv
    else:
        outward_x, outward_y = 1.0, 0.0

    # Approximate signed distance
    # For an ellipse, use the effective radius at this angle
    if normalized_dist > 1e-6:
        # Effective radius in the direction of the point
        angle_local = math.atan2(local_y, local_x)
        effective_radius = 1.0 / math.sqrt(
            (math.cos(angle_local) / major)**2 + (math.sin(angle_local) / minor)**2
        ) if major > 0 and minor > 0 else 0

        point_dist = math.sqrt(local_x**2 + local_y**2)
        signed_distance = point_dist - effective_radius
    else:
        signed_distance = -min(major, minor)

    return signed_distance, outward_x, outward_y


def apply_obstacle_avoidance(points: np.ndarray,
                              obstacles: List[List[float]],
                              obs_mask: List[bool],
                              safety_margin: float,
                              blend_factor: float) -> np.ndarray:
    """
    Apply obstacle avoidance to trajectory points.
    Supports elliptical obstacles with orientation.

    Each obstacle is [x, y, major_axis, minor_axis, orientation_angle].
    """
    points_modified = points.copy()

    for obs, is_valid in zip(obstacles, obs_mask):
        if not is_valid:
            continue

        obs_x, obs_y = obs[0], obs[1]
        obs_major, obs_minor = obs[2], obs[3]
        obs_orientation = obs[4] if len(obs) > 4 else 0.0

        if obs_major <= 0 and obs_minor <= 0:
            continue

        for j in range(len(points_modified)):
            point = points_modified[j]
            px, py = point[0], point[1]

            signed_dist, outward_x, outward_y = point_to_ellipse_distance(
                px, py, obs_x, obs_y, obs_major, obs_minor, obs_orientation
            )

            # Check if inside safety zone (signed_dist < safety_margin)
            if signed_dist < safety_margin and signed_dist > -max(obs_major, obs_minor):
                # Compute target position on safety boundary
                push_dist = safety_margin - signed_dist

                target_x = px + outward_x * push_dist
                target_y = py + outward_y * push_dist

                # Blend factor based on how deep inside safety zone
                penetration = max(0, safety_margin - signed_dist)
                max_penetration = safety_margin + min(obs_major, obs_minor)
                if max_penetration > 0:
                    proximity = penetration / max_penetration
                else:
                    proximity = 1.0
                effective_blend = blend_factor * (0.5 + 0.5 * proximity)

                points_modified[j][0] = effective_blend * target_x + (1 - effective_blend) * px
                points_modified[j][1] = effective_blend * target_y + (1 - effective_blend) * py

    return points_modified


# =============================================================================
# Model Definition
# =============================================================================

# class PotentialBasedDiffusionModel(nn.Module):
#     """
#     Potential Based Diffusion Motion Planning model.
#     """    
#     def __init__(self, trajectory_length=500, state_dim=2, hidden_dim=128, num_layers=4):
#         super().__init__()
        
#         self.trajectory_length = trajectory_length
#         self.state_dim = state_dim
#         self.hidden_dim = hidden_dim
        
#         self.time_embed = nn.Sequential(
#             nn.Linear(1, hidden_dim//4),
#             nn.SiLU(),
#             nn.Linear(hidden_dim//4, hidden_dim),
#         )
        
#         self.input_proj = nn.Linear(state_dim, hidden_dim)
#         self.pos_embed = nn.Parameter(torch.randn(trajectory_length, hidden_dim) * 0.02)
#         self.start_embed = nn.Linear(state_dim, hidden_dim)
#         self.goal_embed = nn.Linear(state_dim, hidden_dim)
        
#         # Self-attention over trajectory
#         self.transformer_layer = nn.TransformerEncoderLayer(
#             d_model=hidden_dim,
#             nhead=4,          # must divide hidden_dim (128 / 4 = 32 ✓)
#             dropout=0.1,
#             batch_first=True  # keeps [B, T, C] shape
#         )

#         self.layers = nn.ModuleList([
#             nn.Sequential(
#                 nn.LayerNorm(hidden_dim),
#                 nn.Linear(hidden_dim, hidden_dim * 2),
#                 nn.SiLU(),
#                 nn.Linear(hidden_dim * 2, hidden_dim),
#                 nn.Dropout(0.1)
#             )
#             for _ in range(num_layers)
#         ])
        
#         # self.energy_head = nn.Sequential(
#         #     nn.LayerNorm(hidden_dim),
#         #     nn.SiLU(),
#         #     nn.Linear(hidden_dim, 1)
#         # )
#         #new change:
#         self.vector_head = nn.Sequential(
#              nn.LayerNorm(hidden_dim),
#              nn.SiLU(),
#              nn.Linear(hidden_dim, state_dim)  # Vector output: [B, T, D]
#              )
        
#     def forward(self, trajectories, timesteps, context=None):
#         B, T, D = trajectories.shape
        
#         t_emb = self.time_embed(timesteps.float().unsqueeze(-1))
        
#         h = self.input_proj(trajectories)
#         h = h + self.pos_embed[:T].unsqueeze(0)
#         h = h + t_emb.unsqueeze(1)
        
#         if context is not None:
#             if 'start_states' in context:
#                 start_feat = self.start_embed(context['start_states'])
#                 h[:, 0] = h[:, 0] + start_feat.squeeze(1) if start_feat.ndim == 3 else h[:,0] + start_feat
                                
#             if 'goal_states' in context:
#                 goal_feat = self.goal_embed(context['goal_states'])
#                 h[:, -1] = h[:, -1] + goal_feat.squeeze(1) if goal_feat.ndim == 3 else h[:, -1] + goal_feat
        
#         # Self-attention over the whole trajectory
#         h = self.transformer_layer(h)

#         for layer in self.layers:
#             h = h + layer(h)

#         f_theta = self.vector_head(h)      # [B, T, D]
#         return f_theta
        
#         # energies = self.energy_head(h)
#         # total_energy = energies.sum(dim=1).squeeze(-1)        
#         # return total_energy

#         #nithish change:
#         #f_theta = self.vector_head(h)  # [B, T, D]
#         #f_theta = self.vector_head(h)
#         #total_energy = 0.5 * torch.sum(f_theta**2, dim=[1, 2])
#         #return f_theta # [B, T, D]
    
class PotentialBasedDiffusionModel(nn.Module):
    """
    Potential Based Diffusion Motion Planning model.
    Updated to actually encode and attend to obstacles.
    """
    
    def __init__(self, trajectory_length=500, state_dim=2, hidden_dim=128, num_layers=4):
        super().__init__()
        
        self.trajectory_length = trajectory_length
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        
        # 1. Time Embedding
        self.time_embed = nn.Sequential(
            nn.Linear(1, hidden_dim//4),
            nn.SiLU(),
            nn.Linear(hidden_dim//4, hidden_dim),
        )
        
        # 2. Trajectory Input Projection
        self.input_proj = nn.Linear(state_dim, hidden_dim)
        self.pos_embed = nn.Parameter(torch.randn(trajectory_length, hidden_dim) * 0.02)
        
        # 3. Conditioning Encoders
        self.start_embed = nn.Linear(state_dim, hidden_dim)
        self.goal_embed = nn.Linear(state_dim, hidden_dim)
        
        # Obstacle Encoder (x, y, major_axis, minor_axis, orientation) -> hidden_dim
        self.obstacle_embed = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # 4. Transformer Backbone
        # efficient attention is disabled in main, so this is safe
        self.transformer_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim*4,
            dropout=0.1,
            activation='gelu',
            batch_first=True,
            norm_first=True 
        )

        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=4,
                dim_feedforward=hidden_dim*4,
                dropout=0.1,
                activation='gelu',
                batch_first=True,
                norm_first=True
            )
            for _ in range(num_layers)
        ])
        
        # 5. Output Head (predicts gradient/score)
        self.vector_head = nn.Sequential(
             nn.LayerNorm(hidden_dim),
             nn.SiLU(),
             nn.Linear(hidden_dim, state_dim)
        )
        
    def forward(self, trajectories, timesteps, context=None):
        B, T, D = trajectories.shape
        
        # A. Embed Time
        t_emb = self.time_embed(timesteps.float().unsqueeze(-1)) # [B, H]
        
        # B. Embed Trajectory
        h = self.input_proj(trajectories) # [B, T, H]
        h = h + self.pos_embed[:T].unsqueeze(0)
        
        # C. Inject Global Conditioning (Time + Start + Goal)
        # We add time to every token
        h = h + t_emb.unsqueeze(1)
        
        if context is not None:
            # Inject Start/Goal info directly into the trajectory tokens
            if 'start_states' in context:
                start_feat = self.start_embed(context['start_states']) # [B, H]
                # Add to first token strongly
                h[:, 0] = h[:, 0] + start_feat
                                
            if 'goal_states' in context:
                goal_feat = self.goal_embed(context['goal_states']) # [B, H]
                # Add to last token strongly
                h[:, -1] = h[:, -1] + goal_feat

            # NEW: Inject Obstacles via Concatenation (simplest for Transformer)
            # We append obstacles as new tokens at the end of the sequence
            if 'obstacles' in context and 'obstacle_mask' in context:
                obs = context['obstacles'] # [B, N, 3]
                mask = context['obstacle_mask'] # [B, N]
                
                # Encode obstacles
                obs_emb = self.obstacle_embed(obs) # [B, N, H]
                
                # Zero out invalid obstacles
                mask_expanded = mask.unsqueeze(-1).expand_as(obs_emb)
                obs_emb = obs_emb * mask_expanded.float()
                
                # Concatenate to sequence: [B, T + N, H]
                h = torch.cat([h, obs_emb], dim=1)

        # D. Run Transformer
        # Note: We let the trajectory tokens attend to obstacle tokens
        h_full = h
        for layer in self.layers:
            h_full = layer(h_full)

        # E. Slice back to original trajectory length (ignore obstacle tokens in output)
        h_traj = h_full[:, :T, :]

        f_theta = self.vector_head(h_traj) # [B, T, D]
        return f_theta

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
    """Trainer implementing the Potential Based Diffusion approach."""
    
    def __init__(self, model, scheduler, device):
        self.model = model
        self.scheduler = scheduler
        self.device = device
        
        for attr in ['betas', 'alphas', 'alphas_cumprod']:
            setattr(self.scheduler, attr, getattr(self.scheduler, attr).to(device))
    
    def train_step(self, clean_trajectories, context=None):
        batch_size = clean_trajectories.shape[0]
        
        timesteps = torch.randint(0, self.scheduler.num_timesteps, (batch_size,), device=self.device)
        noise = torch.randn_like(clean_trajectories)
        
        noisy_trajectories = self.scheduler.add_noise(clean_trajectories, noise, timesteps)
        #new
        noisy_trajectories.requires_grad_(True)
        t_norm = timesteps.float() / max(self.scheduler.num_timesteps - 1, 1)
        f_theta = self.model(noisy_trajectories, t_norm, context)   # [B, T, D]
        energy = 0.5 * torch.sum(f_theta**2, dim=[1, 2])            # [B]
        energy_grad = torch.autograd.grad(
            outputs=energy.sum(),
            inputs=noisy_trajectories,
            create_graph=True,
            retain_graph=True
        )[0]

        loss = F.mse_loss(energy_grad, noise)
        return loss
        # noisy_trajectories.requires_grad_(True)
        
        # t_norm = timesteps.float() / max(self.scheduler.num_timesteps - 1, 1)

        # energy = self.model(noisy_trajectories, t_norm, context)
        
        # energy_grad = torch.autograd.grad(
        #     outputs=energy.sum(),
        #     inputs=noisy_trajectories,
        #     create_graph=True,
        #     retain_graph=True
        # )[0]
        
        # loss = F.mse_loss(energy_grad, noise)
        
        # return loss
        #f_theta = self.model(noisy_trajectories, timesteps, context) # f_theta is [B, T, D]

# Loss: f_theta (learned gradient) should equal the noise (epsilon)
# L = ||f_theta - epsilon||^2 (Equation 4 in the paper)
        #loss = F.mse_loss(f_theta, noise)

        #return loss
    #newest change-uses a given path and then nudges it using the potential function
    def sample_with_potential_optimization(self, num_samples, context, num_steps=50):
        """
        Gradient-based sampler for the composed potential:
        E_total = w_model * E_model + w_obs * E_obs + w_track * E_track + w_smooth * E_smooth.

        Starts from a raceline-shaped initialization and takes noisy gradient steps.
        This is much more stable for motion planning than starting from pure Gaussian noise.
        """
        self.model.eval()

        # 1. Initialize near the raceline with small noise
        q = self._initialize_racing_paths(num_samples, context)  # [B, T, 2]


        # Step size and noise scale (you already have these in cfg)
        step_size = cfg.diffusion_step_size
        noise_scale = cfg.diffusion_noise_scale

        print(f"[INFO] Running energy-based sampler ({num_steps} steps)...")

        for k in range(num_steps):
            # Always start each step with a fresh grad-tracked tensor
            q = q.detach().requires_grad_(True)

            # 2. Compute composed energy at this step
            total_energy, model_energy, obstacle_energy, track_energy, smoothness_energy = \
                self._compute_composed_energy_fixed(q, k, num_steps, context)

            # 3. Gradient of total energy w.r.t. trajectory
            grad_q = torch.autograd.grad(
                outputs=total_energy.sum(),
                inputs=q,
                create_graph=False,
                retain_graph=False
            )[0]

            # 4. Gradient descent step + small noise
            q_next = q - step_size * grad_q

            if k < num_steps - 1:
                z = torch.randn_like(q)
                q_next = q_next + noise_scale * z

            # 5. Enforce hard constraints on start and goal
            with torch.no_grad():
                q_next[:, 0] = context['start_states']
                q_next[:, -1] = context['goal_states']

            q = q_next

            if k % 10 == 0 or k == num_steps - 1:
                print(
                    f"[Step {k:02d}] "
                    f"E_total={total_energy.mean().item():.4f}, "
                    f"E_model={model_energy.mean().item():.4f}, "
                    f"E_obs={obstacle_energy.mean().item():.4f}, "
                    f"E_track={track_energy.mean().item():.4f}, "
                    f"E_smooth={smoothness_energy.mean().item():.4f}"
                )

        print("[INFO] Energy-based sampling complete.")
        return q.detach()



    def _compute_composed_energy_fixed(self, trajectories, step, num_steps, context):
        batch_size = trajectories.shape[0]

        denom = max(num_steps - 1, 1)
        t_norm = torch.full(
            (batch_size,),
            float(step) / denom,
            device=trajectories.device
        )
        #new change:
        f_theta = self.model(trajectories, t_norm, context)       # [B, T, D]
        model_energy = 0.5 * torch.sum(f_theta**2, dim=[1, 2])    # [B]


        #model_energy = self.model(trajectories, t_norm, context)
        obstacle_energy = self._compute_obstacle_energy_differentiable(trajectories, context)
        track_energy = self._compute_track_energy_differentiable(trajectories)
        smoothness_energy = self._compute_smoothness_energy_differentiable(trajectories)

        total_energy = (
            cfg.weight_model_energy * model_energy
            + cfg.weight_obstacle_energy * obstacle_energy
            + cfg.weight_track_energy * track_energy
            + cfg.weight_smoothness_energy * smoothness_energy
        )

        return total_energy, model_energy, obstacle_energy, track_energy, smoothness_energy


    def _compute_obstacle_energy_differentiable(self, trajectories, context):
        """
        Static obstacle energy for elliptical obstacles.

        trajectories: [B, T, 2]
        context['obstacles']: [B, N, 5]  (x, y, major_axis, minor_axis, orientation)
        context['obstacle_mask']: [B, N]
        """
        batch_size, T, _ = trajectories.shape
        device = trajectories.device

        obstacle_energy = torch.zeros(batch_size, device=device)

        obstacles = context['obstacles']        # [B, N, 5]
        obstacle_mask = context['obstacle_mask']  # [B, N]

        safety_margin = cfg.inference_safety_margin

        for i in range(batch_size):
            traj = trajectories[i]   # [T, 2]
            obs_i = obstacles[i]     # [N, 5]
            mask_i = obstacle_mask[i]  # [N]

            for j in range(obs_i.shape[0]):
                if not mask_i[j]:
                    continue

                obs_x = obs_i[j, 0]
                obs_y = obs_i[j, 1]
                obs_major = obs_i[j, 2]
                obs_minor = obs_i[j, 3]
                obs_orientation = obs_i[j, 4]

                if obs_major <= 0 and obs_minor <= 0:
                    continue

                # Transform trajectory points to ellipse-local coordinates
                dx = traj[:, 0] - obs_x  # [T]
                dy = traj[:, 1] - obs_y  # [T]

                cos_o = torch.cos(-obs_orientation)
                sin_o = torch.sin(-obs_orientation)

                # Rotate to align ellipse with axes
                local_x = dx * cos_o - dy * sin_o
                local_y = dx * sin_o + dy * cos_o

                # Compute normalized ellipse distance
                # For point inside ellipse: (x/a)^2 + (y/b)^2 < 1
                # We use a scaled distance that equals 1 on the boundary
                if obs_major > 0 and obs_minor > 0:
                    # Scaled by safety margin
                    effective_major = obs_major + safety_margin
                    effective_minor = obs_minor + safety_margin

                    # Normalized distance (< 1 means inside safety zone)
                    normalized_dist_sq = (local_x / effective_major)**2 + (local_y / effective_minor)**2

                    # Violation when normalized_dist < 1 (inside safety ellipse)
                    # Use 1 - normalized_dist as violation measure
                    violations = F.relu(1.0 - torch.sqrt(normalized_dist_sq + 1e-8))

                    obstacle_energy[i] += torch.sum(violations ** 2)

        return obstacle_energy

    #static obstacles
    # def _compute_obstacle_energy_differentiable(self, trajectories, context):
    #     batch_size = trajectories.shape[0]
    #     device = trajectories.device
        
    #     obstacle_energy = torch.zeros(batch_size, device=device)
        
    #     obstacles = context['obstacles']
    #     obstacle_mask = context['obstacle_mask']
        
    #     for i in range(batch_size):
    #         traj = trajectories[i]
    #         obs = obstacles[i]
    #         mask = obstacle_mask[i]
            
    #         for j in range(obs.shape[0]):
    #             if mask[j]:
    #                 [j, :2]
    #                 obs_radius = obs[j, 2]
    #                 safety_margin = cfg.inference_safety_margin
                    
    #                 dists = torch.norm(traj - obs_pos, dim=1)
                    
    #                 barrier_dist = obs_radius + safety_margin
    #                 violations = barrier_dist - dists
                    
    #                 inside = F.relu(violations)
    #                 if inside.numel() > 0:
    #                     energy = torch.sum(inside**2)
    #                     obstacle_energy[i] += energy
        
    #     return obstacle_energy

    def _compute_track_energy_differentiable(self, trajectories):
        batch_size = trajectories.shape[0]
        device = trajectories.device
        
        track_energy = torch.zeros(batch_size, device=device)
        
        track_outer_x = cfg.outer_boundary_x
        track_outer_y = cfg.outer_boundary_y
        track_inner_x = cfg.inner_boundary_x
        track_inner_y = cfg.inner_boundary_y
        
        for i in range(batch_size):
            traj = trajectories[i]
            x, y = traj[:, 0], traj[:, 1]
            
            outer_violation = (x / track_outer_x)**2 + (y / track_outer_y)**2 - 1.0
            outer_pen = F.relu(outer_violation)
            if outer_pen.numel() > 0:
                track_energy[i] += torch.sum(outer_pen**2)
            
            inner_violation = 1.0 - ((x / track_inner_x)**2 + (y / track_inner_y)**2)
            inner_pen = F.relu(inner_violation)
            if inner_pen.numel() > 0:
                track_energy[i] += torch.sum(inner_pen**2)
        
        return track_energy

    def _compute_smoothness_energy_differentiable(self, trajectories):
        batch_size = trajectories.shape[0]
        device = trajectories.device
        
        smoothness_energy = torch.zeros(batch_size, device=device)
        
        for i in range(batch_size):
            traj = trajectories[i]
            
            velocities = traj[1:] - traj[:-1]
            if velocities.shape[0] < 2:
                smoothness_energy[i] = 0.0
                continue
            
            accelerations = velocities[1:] - velocities[:-1]
            
            if accelerations.shape[0] == 0:
                smoothness_energy[i] = 0.0
            else:
                acc_norms = torch.norm(accelerations, dim=1)
                smoothness_energy[i] = torch.mean(acc_norms**2)
        
        return smoothness_energy
    
    def _initialize_racing_paths(self, batch_size, context):
        shape = (batch_size, cfg.trajectory_length, cfg.state_dim)
        q = torch.zeros(shape, device=self.device)
        
        racing_radius_x = cfg.racing_radius_x
        racing_radius_y = cfg.racing_radius_y
        
        for b in range(batch_size):
            start = context['start_states'][b]
            goal = context['goal_states'][b]
            
            is_full_loop = torch.norm(start - goal) < 1.0
            
            if is_full_loop:
                start_angle = torch.atan2(start[1], start[0])
                angle_span = 2.05 * math.pi
                
                for t in range(cfg.trajectory_length):
                    alpha = t / (cfg.trajectory_length - 1)
                    current_angle = start_angle + alpha * angle_span
                    
                    radius_var = 0.3 * torch.sin(current_angle * 3)
                    radius_x = racing_radius_x + radius_var
                    radius_y = racing_radius_y + radius_var * 0.8
                    
                    q[b, t, 0] = radius_x * torch.cos(current_angle)
                    q[b, t, 1] = radius_y * torch.sin(current_angle)
                
                q[b, 0] = start
                q[b, -1] = start
                
            else:
                start_angle = torch.atan2(start[1], start[0])
                goal_angle = torch.atan2(goal[1], goal[0])
                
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
        
        q += torch.randn_like(q) * 0.3
        
        return q


# =============================================================================
# Training Data Generation
# =============================================================================

def create_potential_training_data(batch_size: int = 16, device: str = 'cuda',
                                    num_obstacles_range: tuple = (1, 3),
                                    major_axis: float = None,
                                    minor_axis: float = None):
    """
    Create training data with obstacles ON the racing line, matching inference scenarios.
    Supports elliptical obstacles with configurable major/minor axes.
    """
    trajectories = []
    starts = []
    goals = []
    obstacles_list = []
    obstacle_masks = []

    racing_radius_x = cfg.racing_radius_x
    racing_radius_y = cfg.racing_radius_y
    safety_margin = cfg.obstacle_safety_margin
    blend_factor = cfg.obstacle_blend_factor

    # Use config values if not specified
    if major_axis is None:
        major_axis = cfg.obstacle_major_axis
    if minor_axis is None:
        minor_axis = cfg.obstacle_minor_axis

    for i in range(batch_size):
        # Random start angle and trajectory span
        start_angle = random.uniform(0, 360)
        angle_span = random.uniform(324, 504)  # 1.8π to 2.8π in degrees

        # Create base racing trajectory
        num_points = cfg.trajectory_length
        angles_deg = np.linspace(start_angle, start_angle + angle_span, num_points)
        points = []

        for angle_deg in angles_deg:
            angle = math.radians(angle_deg)
            radius_var = 0.7 * math.sin(angle * 2.5) + 0.3 * math.cos(angle * 4)
            radius_x = racing_radius_x + radius_var
            radius_y = racing_radius_y + radius_var * 0.8

            point = [radius_x * math.cos(angle), radius_y * math.sin(angle)]
            points.append(point)

        points = np.array(points)

        # Initial smoothing
        for _ in range(2):
            points[1:-1] = 0.25 * points[:-2] + 0.5 * points[1:-1] + 0.25 * points[2:]

        # Generate valid obstacles with ellipse parameters
        num_obstacles = random.randint(num_obstacles_range[0], num_obstacles_range[1])
        obs_positions, obs_mask = generate_valid_obstacles(
            num_obstacles, safety_margin,
            major_axis=major_axis,
            minor_axis=minor_axis
        )

        # Apply obstacle avoidance
        points_modified = apply_obstacle_avoidance(points, obs_positions, obs_mask, safety_margin, blend_factor)

        # Final smoothing
        for _ in range(3):
            points_modified[1:-1] = 0.25 * points_modified[:-2] + 0.5 * points_modified[1:-1] + 0.25 * points_modified[2:]

        trajectories.append(points_modified)
        starts.append(points_modified[0])
        goals.append(points_modified[-1])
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


def create_scenario_training_data(scenario_type: str, batch_size: int = 16,
                                   device: str = 'cuda',
                                   major_axis: float = None,
                                   minor_axis: float = None):
    """
    Create training data for specific scenario types.
    Supports elliptical obstacles with configurable major/minor axes.
    """
    if scenario_type == 'single':
        return create_potential_training_data(batch_size, device, num_obstacles_range=(1, 1),
                                              major_axis=major_axis, minor_axis=minor_axis)
    elif scenario_type == 'double':
        return create_potential_training_data(batch_size, device, num_obstacles_range=(2, 2),
                                              major_axis=major_axis, minor_axis=minor_axis)
    elif scenario_type == 'multi':
        return create_potential_training_data(batch_size, device, num_obstacles_range=(2, 3),
                                              major_axis=major_axis, minor_axis=minor_axis)
    else:  # mixed
        return create_potential_training_data(batch_size, device, num_obstacles_range=(1, 3),
                                              major_axis=major_axis, minor_axis=minor_axis)