import math
import torch
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

@dataclass 
class PotentialDiffusionConfig:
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
    trajectory_length: int = 500   # Number of waypoints in trajectory
    trajectory_dt: float = 0.2    # Time between waypoints (10 seconds total)
    horizon: float = 10.0         # Planning horizon in seconds
    state_dim: int = 2            # (x, y) positions
    
    # Obstacle parameters
    num_obstacles_range: Tuple[int, int] = (2, 6)  # Range of obstacles per scenario
    obstacle_radius_range: Tuple[float, float] = (1.0, 2.5)  # Obstacle size range
    min_obstacle_distance: float = 3.0  # Min distance between obstacles
    obstacle_margin: float = 1.5  # Safety margin around obstacles for trajectories
    
    # Potential function network parameters
    hidden_dim: int = 256         # Hidden dimension for potential network
    num_layers: int = 6           # Number of layers in potential network
    activation: str = "swish"     # Activation function
    time_embed_dim: int = 128     # Time embedding dimension
    dropout: float = 0.1          # Dropout rate
    
    # Diffusion process parameters
    num_diffusion_steps: int = 100      # Training diffusion steps
    beta_start: float = 1e-4
    beta_end: float = 0.02
    noise_schedule: str = "linear"       # or "cosine"
    
    # Sampling parameters for inference
    num_sampling_steps: int = 50         # Inference diffusion steps
    eta: float = 0.0                     # DDIM parameter (0 for deterministic)
    
    # Training parameters
    batch_size: int = 64
    num_epochs: int = 300
    learning_rate: float = 2e-4
    weight_decay: float = 1e-5
    grad_clip_norm: float = 1.0
    warmup_epochs: int = 10
    
    # Data generation parameters
    num_train_scenarios: int = 8000
    num_val_scenarios: int = 1000
    num_test_scenarios: int = 500
    
    # Obstacle generation parameters (MISSING - ADDING NOW!)
    num_obstacles_range: tuple = (2, 5)           # Range of number of obstacles per scenario
    obstacle_radius_range: tuple = (1.5, 2.5)    # Range of obstacle radii (meters)
    min_obstacle_distance: float = 6.0           # Minimum distance between obstacles
    obstacle_margin: float = 2.0                 # Safety margin around obstacles
    
    # Potential composition parameters (key innovation from paper)
    obstacle_potential_weight: float = 10.0    # Weight for obstacle avoidance potential
    track_potential_weight: float = 1.0        # Weight for staying on track
    goal_potential_weight: float = 5.0         # Weight for reaching goal
    speed_potential_weight: float = 1.0        # Weight for maintaining speed
    
    # Energy-based diffusion parameters (from Du et al. 2023)
    energy_guidance_scale: float = 1.0         # Scale for energy guidance
    langevin_step_size: float = 1e-4           # Step size for Langevin dynamics
    num_langevin_steps: int = 10               # Number of Langevin steps
    
    # Compositionality parameters
    enable_compositionality: bool = True       # Enable potential composition
    max_compose_obstacles: int = 10            # Max obstacles to compose
    
    # File paths
    data_dir: str = "./data/potential_diffusion"
    model_dir: str = "./models/potential_diffusion"
    log_dir: str = "./logs/potential_diffusion"
    
    # Device settings
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers: int = 4
    pin_memory: bool = True
    
    # Logging and visualization
    log_freq: int = 100          # Log every N training steps
    plot_freq: int = 10          # Plot every N epochs
    save_freq: int = 50          # Save model every N epochs
    num_vis_samples: int = 4     # Number of samples to visualize
    
    # Evaluation parameters
    success_threshold: float = 2.0        # Distance threshold for reaching goal
    collision_threshold: float = 0.5      # Distance threshold for collision detection
    smoothness_weight: float = 0.1        # Weight for trajectory smoothness metric

cfg = PotentialDiffusionConfig()