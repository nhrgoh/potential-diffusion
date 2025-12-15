import math
from dataclasses import dataclass

@dataclass
class SimConfig:
    wheelbase: float = 0.33
    max_steer: float = math.radians(25.0)
    dt: float = 0.02
    target_speed: float = 4.0
    kp_v: float = 0.6
    ki_v: float = 0.03
    track_points: int = 800
    track_scale_x: float = 25.0
    track_scale_y: float = 16.0
    wall_outer_ratio: float = 1.0
    wall_inner_ratio: float = 0.75
    mid_track_ratio: float = 0.88
    wall_collision_margin: float = 0.35
    rep_radius: float = 3.0
    k_rep: float = 300.0
    k_att: float = 1.0
    tangential_strength: float = 1.0
    clockwise: bool = True
    camera_follow: bool = True
    camera_margin: float = 8.0
    
    # Essential for potential diffusion
    trajectory_length: int = 500
    state_dim: int = 2
    
    # Training data generation parameters
    obstacle_safety_margin: float = 0.8
    obstacle_blend_factor: float = 0.5
    obstacle_size_min_ratio: float = 0.20
    obstacle_size_max_ratio: float = 0.40
    min_track_clearance: float = 1.5
    min_obstacle_angular_separation: float = 40.0  # degrees
    
    # Inference parameters
    inference_safety_margin: float = 0.8
    inference_blend_factor: float = 0.5
    
    # Energy composition weights
    weight_model_energy: float = 1.0
    weight_obstacle_energy: float = 100.0
    weight_track_energy: float = 20.0
    weight_smoothness_energy: float = 1.0
    
    # Diffusion sampling parameters
    diffusion_step_size: float = 0.02
    diffusion_noise_scale: float = 0.01
    
    # Obstacle generation parameters
    obstacle_min_radius: float = 0.8
    obstacle_max_radius: float = 1.3
    obstacle_radial_offset_range: float = 1.5

    # Obstacle shape parameters (ellipse support)
    # When major_axis == minor_axis, obstacle is a circle
    # major_axis is oriented tangent to track centerline
    obstacle_shape: str = "circle"  # "circle" or "ellipse"
    obstacle_major_axis: float = 1.0  # along tangent direction
    obstacle_minor_axis: float = 1.0  # along radial direction

    #moving obstacles
    moving_obstacle_omega = 0.01
    
    # Derived properties
    @property
    def racing_radius_x(self) -> float:
        return self.track_scale_x * self.mid_track_ratio
    
    @property
    def racing_radius_y(self) -> float:
        return self.track_scale_y * self.mid_track_ratio
    
    @property
    def outer_boundary_x(self) -> float:
        return self.track_scale_x * self.wall_outer_ratio
    
    @property
    def outer_boundary_y(self) -> float:
        return self.track_scale_y * self.wall_outer_ratio
    
    @property
    def inner_boundary_x(self) -> float:
        return self.track_scale_x * self.wall_inner_ratio
    
    @property
    def inner_boundary_y(self) -> float:
        return self.track_scale_y * self.wall_inner_ratio
    
    @property
    def track_width(self) -> float:
        return self.outer_boundary_x - self.inner_boundary_x

cfg = SimConfig()