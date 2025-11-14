import numpy as np
import sys
from typing import List, Tuple, Optional
from pathlib import Path

# Add project root to path
import sys
from pathlib import Path

# Try to find simulator in multiple locations
simulator_paths = ['./simulator', '../simulator', '.', '..', './potential_diffusion/simulator', '../potential_diffusion/simulator']
simulator_path = None

for path in simulator_paths:
    if Path(path).joinpath('core/geometry.py').exists():
        simulator_path = path
        break

if simulator_path is None:
    raise ImportError("Cannot find simulator files. Please ensure core/geometry.py exists in one of: " + str(simulator_paths))

# Ensure core module is importable
core_path = Path(simulator_path) / "core"
if not (core_path / "__init__.py").exists():
    print(f"Creating missing __init__.py in {core_path}")
    (core_path / "__init__.py").touch()

sys.path.append(simulator_path)

from potential_config import cfg
from potential_diffusion_model import ObstacleAwarePotentialNetwork, DiffusionScheduler, EnergyGuidedDiffusion
from generate_potential_data import Obstacle
from evaluate_potential_diffusion import PotentialDiffusionInference

# Import existing simulator components
from core.geometry import create_ellipse_walls
from core.dynamics import VehicleState, BicycleModel
from utils.visualization import RaceVisualizer

class DiffusionPlanner:
    """
    Integration of potential-based diffusion planning with your existing racing simulator.
    Replaces the PotentialFieldPlanner with learned diffusion-based planning.
    """
    
    def __init__(self, model_path: str, outer_wall: np.ndarray, inner_wall: np.ndarray, mid_track: np.ndarray):
        self.outer_wall = outer_wall
        self.inner_wall = inner_wall
        self.mid_track = mid_track
        
        # Load the trained diffusion model
        self.inference_engine = PotentialDiffusionInference(model_path)
        
        # Planning parameters
        self.planning_horizon = cfg.trajectory_length
        self.planning_dt = cfg.trajectory_dt
        self.replan_frequency = 5  # Replan every N steps
        self.step_counter = 0
        
        # Current planned trajectory
        self.current_trajectory = None
        self.trajectory_index = 0
        
        # Obstacle tracking
        self.obstacles = []
        self.last_obstacle_update = 0
        
    def add_obstacle(self, x: float, y: float, radius: float, obstacle_type: str = "static"):
        """Add an obstacle to the planning scene."""
        obstacle = Obstacle(x, y, radius, obstacle_type)
        self.obstacles.append(obstacle)
        print(f"Added {obstacle_type} obstacle at ({x:.1f}, {y:.1f}) with radius {radius:.1f}")
    
    def remove_obstacles(self):
        """Clear all obstacles."""
        self.obstacles.clear()
    
    def update_dynamic_obstacles(self, dynamic_obstacle_positions: List[Tuple[float, float, float]]):
        """Update positions of dynamic obstacles (e.g., other cars)."""
        # Remove old dynamic obstacles
        self.obstacles = [obs for obs in self.obstacles if obs.type != "dynamic"]
        
        # Add new dynamic obstacle positions
        for x, y, radius in dynamic_obstacle_positions:
            self.add_obstacle(x, y, radius, "dynamic")
    
    def _find_goal_position(self, current_pos: np.ndarray, lookahead_distance: float = 20.0) -> np.ndarray:
        """Find goal position along the racing line ahead of current position."""
        # Find closest point on racing line
        distances = np.linalg.norm(self.mid_track - current_pos[None, :], axis=1)
        closest_idx = np.argmin(distances)
        
        # Calculate arc length to find position ahead
        cumulative_distance = 0.0
        for i in range(len(self.mid_track)):
            next_idx = (closest_idx + i + 1) % len(self.mid_track)
            segment_length = np.linalg.norm(self.mid_track[next_idx] - self.mid_track[closest_idx + i])
            cumulative_distance += segment_length
            
            if cumulative_distance >= lookahead_distance:
                return self.mid_track[next_idx]
        
        # If we don't reach lookahead distance, return a point far ahead
        return self.mid_track[(closest_idx + len(self.mid_track) // 4) % len(self.mid_track)]
    
    def _should_replan(self, current_pos: np.ndarray) -> bool:
        """Determine if we should replan the trajectory."""
        # Replan if no current trajectory
        if self.current_trajectory is None:
            return True
        
        # Replan at regular intervals
        if self.step_counter % self.replan_frequency == 0:
            return True
        
        # Replan if we've consumed most of the trajectory
        if self.trajectory_index >= len(self.current_trajectory) - 5:
            return True
        
        # Replan if obstacles have been updated recently
        if self.last_obstacle_update > self.step_counter - 2:
            return True
        
        return False
    
    def plan_trajectory(self, start_pos: np.ndarray, goal_pos: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """Plan a new trajectory using the diffusion model."""
        if goal_pos is None:
            goal_pos = self._find_goal_position(start_pos)
        
        try:
            # Generate multiple trajectory samples and select best one
            trajectories = self.inference_engine.plan_trajectory(
                start=start_pos,
                goal=goal_pos,
                obstacles=self.obstacles,
                num_samples=3,  # Generate multiple options
                guidance_scale=cfg.energy_guidance_scale
            )
            
            # Evaluate each trajectory and select the best one
            best_trajectory = None
            best_score = -float('inf')
            
            for traj in trajectories:
                score = self._evaluate_trajectory(traj, start_pos, goal_pos)
                if score > best_score:
                    best_score = score
                    best_trajectory = traj
            
            return best_trajectory
            
        except Exception as e:
            print(f"Diffusion planning failed: {e}")
            return None
    
    def _evaluate_trajectory(self, trajectory: np.ndarray, start_pos: np.ndarray, goal_pos: np.ndarray) -> float:
        """Simple trajectory evaluation for selection."""
        # Penalize deviation from start/goal
        start_error = np.linalg.norm(trajectory[0] - start_pos)
        goal_error = np.linalg.norm(trajectory[-1] - goal_pos)
        
        # Penalize path length
        path_length = np.sum(np.linalg.norm(np.diff(trajectory, axis=0), axis=1))
        
        # Reward collision avoidance
        collision_penalty = 0.0
        for point in trajectory:
            for obs in self.obstacles:
                obs_pos = np.array([obs.x, obs.y])
                dist = np.linalg.norm(point - obs_pos)
                if dist < obs.radius + 1.0:  # 1m safety margin
                    collision_penalty += 10.0 * (obs.radius + 1.0 - dist)
        
        # Combined score (lower is better, so negate)
        score = -(start_error + goal_error + path_length * 0.1 + collision_penalty)
        return score
    
    def compute_target(self, current_pos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Main interface method - computes target position for the vehicle.
        This replaces the PotentialFieldPlanner.compute_target method.
        
        Args:
            current_pos: Current vehicle position [x, y]
            
        Returns:
            target: Target position to drive towards [x, y]
            nearest_mid: Nearest point on racing line [x, y]
        """
        self.step_counter += 1
        
        # Check if we need to replan
        if self._should_replan(current_pos):
            print(f"Replanning trajectory at step {self.step_counter}")
            new_trajectory = self.plan_trajectory(current_pos)
            
            if new_trajectory is not None:
                self.current_trajectory = new_trajectory
                self.trajectory_index = 0
            else:
                print("Diffusion planning failed, using fallback")
                return self._fallback_target(current_pos)
        
        # Follow current trajectory
        if self.current_trajectory is not None and self.trajectory_index < len(self.current_trajectory):
            target = self.current_trajectory[self.trajectory_index]
            self.trajectory_index += 1
        else:
            # Fallback if no trajectory available
            target = self._fallback_target(current_pos)
        
        # Find nearest point on racing line for reference
        distances = np.linalg.norm(self.mid_track - current_pos[None, :], axis=1)
        nearest_idx = np.argmin(distances)
        nearest_mid = self.mid_track[nearest_idx]
        
        return target, nearest_mid
    
    def _fallback_target(self, current_pos: np.ndarray) -> np.ndarray:
        """Fallback target computation using simple lookahead on racing line."""
        distances = np.linalg.norm(self.mid_track - current_pos[None, :], axis=1)
        closest_idx = np.argmin(distances)
        
        # Look ahead on racing line
        lookahead_steps = 5
        target_idx = (closest_idx + lookahead_steps) % len(self.mid_track)
        return self.mid_track[target_idx]

class DiffusionRacingEnv:
    """
    Enhanced racing environment with diffusion-based planning.
    Drop-in replacement for EllipticalTrackEnv that uses learned planning.
    """
    
    def __init__(self, model_path: str):
        # Create track geometry (same as original)
        xo, yo, xi, yi, xm, ym = create_ellipse_walls(
            cfg.track_scale_x, cfg.track_scale_y, cfg.track_points,
            cfg.wall_outer_ratio, cfg.wall_inner_ratio, cfg.mid_track_ratio)
        
        self.outer_wall = np.stack([xo, yo], axis=1)
        self.inner_wall = np.stack([xi, yi], axis=1)
        self.mid_track = np.stack([xm, ym], axis=1)
        start = np.array([xm[0], ym[0]])
        
        # Vehicle dynamics (same as original)
        self.state = VehicleState(start[0], start[1], np.pi, 0.0)
        self.model = BicycleModel(cfg.wheelbase)
        
        # Use diffusion planner instead of potential field planner
        self.planner = DiffusionPlanner(model_path, self.outer_wall, self.inner_wall, self.mid_track)
        
        # Visualization
        self.vis = RaceVisualizer(self.outer_wall, self.inner_wall, self.mid_track, start)
        
        # Environment state
        self.done = False
        self.step_count = 0
        
    def add_obstacles(self, obstacle_configs: List[Tuple[float, float, float]]):
        """Add static obstacles to the environment."""
        for x, y, radius in obstacle_configs:
            self.planner.add_obstacle(x, y, radius, "static")
    
    def add_dynamic_obstacle(self, x: float, y: float, radius: float = 2.0):
        """Add a dynamic obstacle (e.g., another car)."""
        self.planner.add_obstacle(x, y, radius, "dynamic")
    
    def reset(self) -> np.ndarray:
        """Reset the environment."""
        self.planner.remove_obstacles()
        self.state.x, self.state.y = self.vis.start_pt[0], self.vis.start_pt[1]
        self.state.v = 0.0
        self.state.yaw = np.pi
        self.done = False
        self.step_count = 0
        return np.array([self.state.x, self.state.y, self.state.v])
    
    def step(self) -> Tuple[np.ndarray, bool]:
        """Step the environment with diffusion-based planning."""
        if self.done:
            return None, True
        
        pos = np.array([self.state.x, self.state.y])
        
        # Use diffusion planner to compute target
        target, _ = self.planner.compute_target(pos)
        
        # Simple controller to follow target (you can replace with your existing controllers)
        target_vec = target - pos
        target_dist = np.linalg.norm(target_vec)
        
        if target_dist > 0.1:
            target_direction = target_vec / target_dist
            
            # Simple steering towards target
            current_heading = np.array([np.cos(self.state.yaw), np.sin(self.state.yaw)])
            cross_track_error = np.cross(current_heading, target_direction)
            steer = np.clip(cross_track_error * 2.0, -cfg.max_steer, cfg.max_steer)
        else:
            steer = 0.0
        
        # Simple speed controller
        target_speed = cfg.target_speed
        speed_error = target_speed - self.state.v
        accel = np.clip(speed_error * 0.5, -2.0, 2.0)
        
        # Apply dynamics
        self.model.step(self.state, steer, accel, cfg.dt)
        
        # Update visualization
        self.vis.update(self.state, None)  # You might need to adapt this
        
        self.step_count += 1
        
        return np.array([self.state.x, self.state.y, self.state.v]), self.done

# Utility function to create environment with obstacles
def create_racing_env_with_obstacles(model_path: str, obstacle_configs: Optional[List[Tuple[float, float, float]]] = None):
    """
    Create a racing environment with diffusion planning and optional obstacles.
    
    Args:
        model_path: Path to trained diffusion model
        obstacle_configs: List of (x, y, radius) tuples for static obstacles
        
    Returns:
        DiffusionRacingEnv instance
    """
    env = DiffusionRacingEnv(model_path)
    
    if obstacle_configs:
        env.add_obstacles(obstacle_configs)
        print(f"Added {len(obstacle_configs)} obstacles to environment")
    
    return env

# Example usage:
def demo_diffusion_racing(model_path: str):
    """Demonstrate diffusion-based racing with obstacles."""
    
    # Create environment with some obstacles
    obstacle_configs = [
        (10.0, 5.0, 2.0),   # Obstacle at (10, 5) with radius 2
        (-8.0, -3.0, 1.5),  # Obstacle at (-8, -3) with radius 1.5
        (0.0, 12.0, 2.5),   # Obstacle at (0, 12) with radius 2.5
    ]
    
    env = create_racing_env_with_obstacles(model_path, obstacle_configs)
    
    # Run simulation
    state = env.reset()
    
    for step in range(2000):  # Run for 2000 steps
        state, done = env.step()
        
        if done:
            break
        
        # Optionally add dynamic obstacles
        if step == 500:
            env.add_dynamic_obstacle(15.0, 0.0, 2.0)
        
        if step % 100 == 0:
            print(f"Step {step}: Position ({state[0]:.1f}, {state[1]:.1f}), Speed {state[2]:.1f}")
    
    print("Simulation completed!")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python diffusion_integration.py <model_path>")
        sys.exit(1)
    
    model_path = sys.argv[1]
    demo_diffusion_racing(model_path)