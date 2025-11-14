import math
import torch
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

@dataclass 
class DiffusionConfig:
    # Environment parameters (inherit from existing config)
    wheelbase: float = 0.33
    max_steer: float = math.radians(25.0)
    dt: float = 0.02
    target_speed: float = 4.0
    
    # Track parameters
    track_points: int = 800
    track_scale_x: float = 25.0
    track_scale_y: float = 16.0
    wall_outer_ratio: float = 1.0
    wall_inner_ratio: float = 0.75
    mid_track_ratio: float = 0.88
    
    # Trajectory parameters
    trajectory_length: int = 100  # Number of waypoints in trajectory
    trajectory_dt: float = 0.1    # Time between waypoints
    horizon: float = 10.0         # Planning horizon in seconds
    
    # Obstacle parameters
    num_obstacles_range: Tuple[int, int] = (3, 8)  # Range of obstacles per scenario
    obstacle_radius_range: Tuple[float, float] = (1.0, 3.0)  # Obstacle size range
    min_obstacle_distance: float = 2.0  # Min distance between obstacles
    obstacle_margin: float = 1.5  # Safety margin around obstacles
    
    # Diffusion model parameters
    model_dim: int = 128         # Hidden dimension
    num_layers: int = 4          # Number of transformer layers
    num_heads: int = 8           # Number of attention heads
    dropout: float = 0.1         # Dropout rate
    
    # Diffusion process parameters
    num_diffusion_steps: int = 100
    beta_start: float = 1e-4
    beta_end: float = 0.02
    noise_schedule: str = "linear"  # or "cosine"
    
    # Training parameters
    batch_size: int = 32
    num_epochs: int = 200
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    grad_clip_norm: float = 1.0
    
    # Data generation parameters
    num_train_scenarios: int = 10000
    num_val_scenarios: int = 1000
    num_test_scenarios: int = 500
    
    # Constraint parameters (for CoDiG)
    barrier_weight: float = 1.0
    barrier_alpha: float = 0.1   # Barrier function steepness
    guidance_scale: float = 1.0  # Scale for constraint guidance
    
    # Sampling parameters
    num_sampling_steps: int = 20  # Fewer steps for inference
    eta: float = 0.0             # DDIM parameter
    
    # File paths
    data_dir: str = "./data"
    model_dir: str = "./models"
    log_dir: str = "./logs"
    
    # Device settings
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers: int = 4
    
    # Visualization parameters
    plot_freq: int = 10          # Plot every N epochs
    save_freq: int = 50          # Save model every N epochs

cfg_diffusion = DiffusionConfig()
