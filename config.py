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

cfg = SimConfig()