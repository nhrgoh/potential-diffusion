import numpy as np
import os
import pickle
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
import sys
import random
from pathlib import Path
import tqdm

# Add project root to path to import existing modules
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
from core.geometry import create_ellipse_walls
from core.config import cfg
from potential_config import cfg as cfg_potential

@dataclass
class Obstacle:
    x: float
    y: float 
    radius: float
    type: str = "static"

@dataclass
class TrajectoryScenario:
    """Complete scenario with trajectory and environment"""
    trajectory: np.ndarray          # Shape: (T, 2) - (x, y) positions
    start_state: np.ndarray         # Shape: (2,) - start (x, y)
    goal_state: np.ndarray          # Shape: (2,) - goal (x, y)
    obstacles: List[Obstacle]       # List of obstacles in scene
    track_bounds: Dict[str, np.ndarray]  # Track boundaries
    success: bool                   # Whether trajectory is feasible
    path_length: float              # Total path length
    collision_free: bool            # No collisions with obstacles
    scenario_type: str              # "clean" or "obstacle_avoidance"

class ImprovedPotentialDataGenerator:
    """
    Improved data generation using 70/30 split:
    - 30% clean racing line segments (no obstacles)
    - 70% obstacle avoidance scenarios
    """
    
    def __init__(self):
        # Create track geometry using existing modules
        xo, yo, xi, yi, xm, ym = create_ellipse_walls(
            cfg_potential.track_scale_x, cfg_potential.track_scale_y, 
            cfg_potential.track_points, cfg_potential.wall_outer_ratio,
            cfg_potential.wall_inner_ratio, cfg_potential.mid_track_ratio
        )
        
        self.outer_wall = np.stack([xo, yo], axis=1)
        self.inner_wall = np.stack([xi, yi], axis=1)
        self.mid_track = np.stack([xm, ym], axis=1)
        
        # Compute track properties
        self.track_length = self._compute_track_length()
        print(f"Initialized track with {len(self.mid_track)} points, length: {self.track_length:.1f}m")
        
    def _compute_track_length(self) -> float:
        """Compute approximate track length."""
        diffs = np.diff(self.mid_track, axis=0)
        distances = np.linalg.norm(diffs, axis=1)
        return np.sum(distances)
    
    def _is_position_in_track(self, pos: np.ndarray, margin: float = 1.0) -> bool:
        """Check if position is within track boundaries."""
        # Simple elliptical check
        x, y = pos[0], pos[1]
        
        # Outer boundary (ellipse)
        outer_check = ((x / cfg_potential.track_scale_x)**2 + 
                      (y / cfg_potential.track_scale_y)**2) < (cfg_potential.wall_outer_ratio - margin/cfg_potential.track_scale_x)**2
        
        # Inner boundary (ellipse)
        inner_check = ((x / cfg_potential.track_scale_x)**2 + 
                      (y / cfg_potential.track_scale_y)**2) > (cfg_potential.wall_inner_ratio + margin/cfg_potential.track_scale_x)**2
        
        return outer_check and inner_check
    
    def _find_nearest_track_point(self, pos: np.ndarray) -> int:
        """Find nearest point on racing line."""
        distances = np.linalg.norm(self.mid_track - pos[None, :], axis=1)
        return np.argmin(distances)
    
    def generate_clean_racing_scenarios(self, num_scenarios: int) -> List[TrajectoryScenario]:
        """Generate clean racing line segments (30% of dataset) - FULL SMOOTH LOOPS."""
        print(f"Generating {num_scenarios} clean racing scenarios...")
        scenarios = []
        
        for i in tqdm.tqdm(range(num_scenarios), desc="Clean scenarios"):
            # Random starting point on racing line
            start_idx = np.random.randint(0, len(self.mid_track))
            
            # Generate FULL LOOPS - multiple laps for smooth racing
            num_laps = np.random.choice([1, 2, 3], p=[0.5, 0.3, 0.2])  # 1-3 laps
            total_points_needed = cfg_potential.trajectory_length
            
            # Calculate how many track points to skip for smooth spacing
            points_per_lap = len(self.mid_track)
            total_track_points = num_laps * points_per_lap
            skip_factor = max(1, total_track_points // total_points_needed)
            
            trajectory_points = []
            for j in range(total_points_needed):
                # Create smooth progression through multiple laps
                point_idx = (start_idx + j * skip_factor) % len(self.mid_track)
                trajectory_points.append(self.mid_track[point_idx])
            
            trajectory = np.array(trajectory_points)
            
            # Add realistic noise for smooth racing (much less jittery)
            noise_std = 0.3  # Reduced from 0.5 to 0.3 for smoother trajectories
            noise = np.random.normal(0, noise_std, trajectory.shape)
            
            # Apply smoothing filter to noise to avoid jitter
            from scipy.ndimage import gaussian_filter1d
            if len(trajectory) > 10:
                noise[:, 0] = gaussian_filter1d(noise[:, 0], sigma=2.0)  # Smooth noise
                noise[:, 1] = gaussian_filter1d(noise[:, 1], sigma=2.0)
            
            trajectory = trajectory + noise
            
            # Ensure all points are still in track
            for k, point in enumerate(trajectory):
                if not self._is_position_in_track(point, margin=0.5):
                    # Project back to nearest valid track point
                    nearest_idx = self._find_nearest_track_point(point)
                    trajectory[k] = self.mid_track[nearest_idx]
            
            # Apply final smoothing to entire trajectory
            if len(trajectory) > 10:
                trajectory[:, 0] = gaussian_filter1d(trajectory[:, 0], sigma=1.5)
                trajectory[:, 1] = gaussian_filter1d(trajectory[:, 1], sigma=1.5)
            
            start_state = trajectory[0]
            goal_state = trajectory[-1]
            path_length = np.sum(np.linalg.norm(np.diff(trajectory, axis=0), axis=1))
            
            scenario = TrajectoryScenario(
                trajectory=trajectory,
                start_state=start_state,
                goal_state=goal_state,
                obstacles=[],  # No obstacles in clean scenarios
                track_bounds={
                    'outer': self.outer_wall,
                    'inner': self.inner_wall,
                    'mid': self.mid_track
                },
                success=True,
                path_length=path_length,
                collision_free=True,
                scenario_type="clean"
            )
            scenarios.append(scenario)
        
        return scenarios
    
    def generate_obstacle_avoidance_scenarios(self, num_scenarios: int) -> List[TrajectoryScenario]:
        """Generate obstacle avoidance scenarios (70% of dataset) - COMPLETE FULL LOOPS WITH OBSTACLES."""
        print(f"Generating {num_scenarios} obstacle avoidance scenarios...")
        scenarios = []
        failed_attempts = 0
        
        pbar = tqdm.tqdm(total=num_scenarios, desc="Obstacle scenarios")
        
        while len(scenarios) < num_scenarios:
            if failed_attempts > num_scenarios * 3:
                print(f"Warning: Could only generate {len(scenarios)} obstacle scenarios")
                break
            
            # ALWAYS generate COMPLETE LOOPS (like your examples show)
            start_idx = np.random.randint(0, len(self.mid_track))
            
            # Generate FULL LOOP base trajectory (complete circuit)
            num_laps = 1  # Always 1 full lap for consistency
            total_points_needed = cfg_potential.trajectory_length
            points_per_lap = len(self.mid_track)
            
            # Calculate step size to complete exactly one full lap
            step_size = points_per_lap / total_points_needed
            
            # Generate complete loop trajectory
            base_trajectory = []
            for j in range(total_points_needed):
                # Progress through complete loop
                point_idx = int((start_idx + j * step_size) % len(self.mid_track))
                base_trajectory.append(self.mid_track[point_idx])
            
            base_trajectory = np.array(base_trajectory)
            
            # Ensure we actually complete the loop by making end point close to start
            start_state = base_trajectory[0]
            goal_state = base_trajectory[-1]
            
            # Adjust goal to be close to start for proper loop closure
            goal_state = start_state.copy()  # Perfect loop closure
            base_trajectory[-1] = goal_state
            
            # Generate 1-3 obstacles strategically placed around the loop
            obstacles = self._generate_loop_obstacles(base_trajectory)
            
            # ENSURE we actually have obstacles!
            if len(obstacles) == 0:
                failed_attempts += 1
                continue
            
            # Generate smooth avoidance trajectory that completes the full loop
            trajectory = self._generate_complete_loop_avoidance(base_trajectory, obstacles, start_state, goal_state)
            
            if trajectory is not None and self._verify_trajectory(trajectory, obstacles):
                # Ensure trajectory actually closes the loop
                trajectory[-1] = trajectory[0]  # Force loop closure
                
                path_length = np.sum(np.linalg.norm(np.diff(trajectory, axis=0), axis=1))
                
                scenario = TrajectoryScenario(
                    trajectory=trajectory,
                    start_state=start_state,
                    goal_state=goal_state,  # Same as start for complete loop
                    obstacles=obstacles,
                    track_bounds={
                        'outer': self.outer_wall,
                        'inner': self.inner_wall,
                        'mid': self.mid_track
                    },
                    success=True,
                    path_length=path_length,
                    collision_free=True,
                    scenario_type="obstacle_avoidance"
                )
                scenarios.append(scenario)
                pbar.update(1)
                
                # Debug: Print info about generated scenario
                if len(scenarios) % 100 == 0:
                    print(f"\n  Generated complete loop scenario {len(scenarios)}: {len(obstacles)} obstacles, path length {path_length:.1f}m")
            else:
                failed_attempts += 1
        
        pbar.close()
        return scenarios
    
    def _generate_loop_obstacles(self, base_trajectory: np.ndarray) -> List[Obstacle]:
        """Generate obstacles for complete loop scenarios."""
        obstacles = []
        
        # Generate 1-3 obstacles for full loop scenarios
        num_obstacles = np.random.randint(1, 4)
        traj_len = len(base_trajectory)
        
        for i in range(num_obstacles):
            # Distribute obstacles evenly around the loop
            traj_idx = int((i + 0.5) * traj_len / num_obstacles)
            traj_idx = min(traj_idx, traj_len - 1)
            
            path_point = base_trajectory[traj_idx]
            
            # Place obstacle offset from trajectory point
            offset_distance = np.random.uniform(2.0, 4.0)  # 2-4m from path
            offset_angle = np.random.uniform(0, 2*np.pi)
            
            obstacle_pos = path_point + offset_distance * np.array([
                np.cos(offset_angle), np.sin(offset_angle)
            ])
            
            # Ensure obstacle is in track bounds
            if self._is_position_in_track(obstacle_pos, margin=1.0):
                # Check distance from other obstacles (relaxed for loops)
                too_close = False
                for existing_obs in obstacles:
                    dist = np.linalg.norm(obstacle_pos - np.array([existing_obs.x, existing_obs.y]))
                    if dist < 8.0:  # 8m minimum spacing around the loop
                        too_close = True
                        break
                
                if not too_close:
                    radius = np.random.uniform(1.5, 2.5)
                    obstacles.append(Obstacle(obstacle_pos[0], obstacle_pos[1], radius))
        
        # Guarantee at least one obstacle for the loop
        if len(obstacles) == 0:
            # Place one obstacle at 1/3 around the loop
            traj_idx = traj_len // 3
            path_point = base_trajectory[traj_idx]
            
            # Simple offset placement
            offset = np.array([3.0, 1.0])
            obstacle_pos = path_point + offset
            
            if self._is_position_in_track(obstacle_pos, margin=0.5):
                radius = 2.0
                obstacles.append(Obstacle(obstacle_pos[0], obstacle_pos[1], radius))
        
        return obstacles
    
    def _generate_complete_loop_avoidance(self, base_trajectory: np.ndarray, 
                                        obstacles: List[Obstacle],
                                        start_state: np.ndarray,
                                        goal_state: np.ndarray) -> Optional[np.ndarray]:
        """Generate smooth avoidance trajectory that completes the full loop."""
        
        modified_trajectory = []
        
        for i, point in enumerate(base_trajectory):
            # Check conflicts with obstacles
            total_avoidance = np.zeros(2)
            needs_avoidance = False
            
            for obs in obstacles:
                obs_pos = np.array([obs.x, obs.y])
                diff = point - obs_pos
                dist = np.linalg.norm(diff)
                
                # Moderate influence radius for smooth but not excessive avoidance
                influence_radius = obs.radius + 3.0  # 3m influence radius
                
                if dist < influence_radius:
                    needs_avoidance = True
                    if dist > 0.1:  # Avoid division by zero
                        # Smooth repulsive force
                        force_strength = 1.5 * (influence_radius - dist) / influence_radius
                        force_direction = diff / dist
                        total_avoidance += force_strength * force_direction
            
            if needs_avoidance and np.linalg.norm(total_avoidance) > 0.1:
                # Apply moderate avoidance (not too aggressive)
                avoidance_distance = min(2.5, np.linalg.norm(total_avoidance))
                avoidance_direction = total_avoidance / np.linalg.norm(total_avoidance)
                modified_point = point + avoidance_distance * avoidance_direction
                
                # Ensure in bounds
                if self._is_position_in_track(modified_point, margin=0.5):
                    modified_trajectory.append(modified_point)
                else:
                    # Try perpendicular avoidance
                    perp_dir = np.array([-avoidance_direction[1], avoidance_direction[0]])
                    alt_point = point + 1.5 * perp_dir
                    if self._is_position_in_track(alt_point, margin=0.5):
                        modified_trajectory.append(alt_point)
                    else:
                        modified_trajectory.append(point)  # Keep original
            else:
                modified_trajectory.append(point)
        
        modified_trajectory = np.array(modified_trajectory)
        
        # CRITICAL: Ensure loop closure
        # Force the last point to be close to the first point
        modified_trajectory[-1] = modified_trajectory[0]
        
        # Apply racing-quality smoothing while preserving loop closure
        smoothed = self._apply_loop_preserving_smoothing(modified_trajectory)
        
        return smoothed
    
    def _apply_loop_preserving_smoothing(self, trajectory: np.ndarray) -> np.ndarray:
        """Apply smoothing while preserving loop closure."""
        if len(trajectory) < 10:
            return trajectory
        
        try:
            from scipy.ndimage import gaussian_filter1d
            
            # Store start/end points
            start_point = trajectory[0].copy()
            
            # Apply smoothing
            smoothed = trajectory.copy()
            smoothed[:, 0] = gaussian_filter1d(smoothed[:, 0], sigma=1.5, mode='wrap')  # Wrap mode for loops
            smoothed[:, 1] = gaussian_filter1d(smoothed[:, 1], sigma=1.5, mode='wrap')
            
            # Force loop closure after smoothing
            smoothed[0] = start_point
            smoothed[-1] = start_point
            
            return smoothed
        except ImportError:
            # Fallback: manual smoothing with loop preservation
            smoothed = trajectory.copy()
            window_size = 5
            half_window = window_size // 2
            
            for i in range(half_window, len(trajectory) - half_window):
                smoothed[i] = np.mean(trajectory[i-half_window:i+half_window+1], axis=0)
            
            # Preserve loop closure
            smoothed[-1] = smoothed[0]
            
            return smoothed
    
    def _generate_strategic_obstacles(self, start: np.ndarray, goal: np.ndarray) -> List[Obstacle]:
        """Generate fewer, more strategic obstacles for smoother avoidance."""
        # Fewer obstacles (1-3 instead of many) for smoother trajectories
        num_obstacles = np.random.randint(1, 4)  
        obstacles = []
        
        # Find approximate racing line path between start and goal
        start_idx = self._find_nearest_track_point(start)
        goal_idx = self._find_nearest_track_point(goal)
        
        if goal_idx > start_idx:
            path_segment = self.mid_track[start_idx:goal_idx+1]
        else:  # Wrap around
            path_segment = np.vstack([self.mid_track[start_idx:], self.mid_track[:goal_idx+1]])
        
        # Place obstacles strategically along the path
        for i in range(num_obstacles):
            if len(path_segment) > 20:  # Ensure path is long enough
                # Distribute obstacles evenly along path
                section_start = int(len(path_segment) * (0.2 + i * 0.6 / num_obstacles))
                section_end = int(len(path_segment) * (0.2 + (i + 1) * 0.6 / num_obstacles))
                path_idx = np.random.randint(section_start, min(section_end, len(path_segment)-1))
                
                path_point = path_segment[path_idx]
                
                # Place obstacles closer to racing line but with more predictable placement
                offset_distance = np.random.uniform(3.0, 6.0)  # 3-6m from racing line
                offset_angle = np.random.uniform(0, 2*np.pi)
                
                obstacle_pos = path_point + offset_distance * np.array([
                    np.cos(offset_angle), np.sin(offset_angle)
                ])
                
                # Check if obstacle position is valid
                if self._is_position_in_track(obstacle_pos, margin=1.5):
                    # Check distance from other obstacles
                    too_close = False
                    min_distance = 8.0  # Increased minimum distance between obstacles
                    for existing_obs in obstacles:
                        dist = np.linalg.norm(obstacle_pos - np.array([existing_obs.x, existing_obs.y]))
                        if dist < min_distance:
                            too_close = True
                            break
                    
                    if not too_close:
                        radius = np.random.uniform(1.5, 2.5)  # Slightly larger obstacles
                        obstacles.append(Obstacle(obstacle_pos[0], obstacle_pos[1], radius))
        
        return obstacles
    
    def _generate_smooth_avoidance_trajectory(self, start: np.ndarray, goal: np.ndarray, 
                                            obstacles: List[Obstacle]) -> Optional[np.ndarray]:
        """Generate smooth trajectory that avoids obstacles."""
        
        # Start with racing line as base
        start_idx = self._find_nearest_track_point(start)
        goal_idx = self._find_nearest_track_point(goal)
        
        if goal_idx > start_idx:
            base_path = self.mid_track[start_idx:goal_idx+1]
        else:  # Wrap around
            base_path = np.vstack([self.mid_track[start_idx:], self.mid_track[:goal_idx+1]])
        
        # Generate smooth avoidance path
        modified_path = []
        
        for i, point in enumerate(base_path):
            # Check if point conflicts with obstacles
            needs_avoidance = False
            total_avoidance_force = np.zeros(2)
            
            for obs in obstacles:
                obs_pos = np.array([obs.x, obs.y])
                diff = point - obs_pos
                dist = np.linalg.norm(diff)
                
                # Larger influence radius for smoother avoidance
                influence_radius = obs.radius + 4.0  # 4m influence radius
                
                if dist < influence_radius:
                    needs_avoidance = True
                    # Smooth repulsive force
                    if dist > 1e-6:
                        force_mag = 3.0 * (1.0 / dist - 1.0 / influence_radius)
                        total_avoidance_force += force_mag * diff / dist
            
            if needs_avoidance:
                # Apply smooth avoidance
                avoidance_distance = min(3.0, np.linalg.norm(total_avoidance_force))
                if np.linalg.norm(total_avoidance_force) > 1e-6:
                    avoidance_direction = total_avoidance_force / np.linalg.norm(total_avoidance_force)
                    modified_point = point + avoidance_distance * avoidance_direction
                    
                    # Ensure modified point is in track
                    if self._is_position_in_track(modified_point):
                        modified_path.append(modified_point)
                    else:
                        # Try perpendicular direction for smoother avoidance
                        perpendicular = np.array([-avoidance_direction[1], avoidance_direction[0]])
                        alt_point = point + 2.0 * perpendicular
                        if self._is_position_in_track(alt_point):
                            modified_path.append(alt_point)
                        else:
                            modified_path.append(point)  # Keep original
                else:
                    modified_path.append(point)
            else:
                modified_path.append(point)
        
        if len(modified_path) < 10:
            return None
        
        # Resample to desired length with smooth interpolation
        modified_path = np.array(modified_path)
        indices = np.linspace(0, len(modified_path)-1, cfg_potential.trajectory_length)
        
        resampled_trajectory = np.array([
            np.interp(indices, np.arange(len(modified_path)), modified_path[:, 0]),
            np.interp(indices, np.arange(len(modified_path)), modified_path[:, 1])
        ]).T
        
        # Apply extensive smoothing for racing-quality trajectories
        smoothed_trajectory = self._apply_racing_smoothing(resampled_trajectory)
        
        return smoothed_trajectory
    
    def _apply_racing_smoothing(self, trajectory: np.ndarray) -> np.ndarray:
        """Apply racing-quality smoothing to trajectory."""
        if len(trajectory) < 10:
            return trajectory
        
        # Import scipy for smooth filtering
        try:
            from scipy.ndimage import gaussian_filter1d
            # Apply multiple passes of smoothing
            smoothed = trajectory.copy()
            
            # First pass: gentle smoothing
            smoothed[:, 0] = gaussian_filter1d(smoothed[:, 0], sigma=2.0)
            smoothed[:, 1] = gaussian_filter1d(smoothed[:, 1], sigma=2.0)
            
            # Second pass: very gentle additional smoothing
            smoothed[:, 0] = gaussian_filter1d(smoothed[:, 0], sigma=1.0)
            smoothed[:, 1] = gaussian_filter1d(smoothed[:, 1], sigma=1.0)
            
            return smoothed
        except ImportError:
            # Fallback to simple moving average if scipy not available
            return self._smooth_trajectory(trajectory, window_size=7)
    
    def _generate_obstacles_for_path(self, start: np.ndarray, goal: np.ndarray) -> List[Obstacle]:
        """Generate obstacles that could block the path between start and goal."""
        num_obstacles = np.random.randint(*cfg_potential.num_obstacles_range)
        obstacles = []
        
        # Find approximate racing line path between start and goal
        start_idx = self._find_nearest_track_point(start)
        goal_idx = self._find_nearest_track_point(goal)
        
        if goal_idx > start_idx:
            path_segment = self.mid_track[start_idx:goal_idx+1]
        else:  # Wrap around
            path_segment = np.vstack([self.mid_track[start_idx:], self.mid_track[:goal_idx+1]])
        
        for _ in range(num_obstacles):
            # Place obstacles near the racing line but not too close to start/goal
            if len(path_segment) > 10:  # Ensure path is long enough
                # Sample point along path (avoid first/last 20% for start/goal clearance)
                path_idx = np.random.randint(
                    int(len(path_segment) * 0.2), 
                    int(len(path_segment) * 0.8)
                )
                path_point = path_segment[path_idx]
                
                # Offset from racing line
                offset_distance = np.random.uniform(2.0, 8.0)  # 2-8m from racing line
                offset_angle = np.random.uniform(0, 2*np.pi)
                
                obstacle_pos = path_point + offset_distance * np.array([
                    np.cos(offset_angle), np.sin(offset_angle)
                ])
                
                # Check if obstacle position is valid
                if self._is_position_in_track(obstacle_pos, margin=1.0):
                    # Check distance from other obstacles
                    too_close = False
                    for existing_obs in obstacles:
                        dist = np.linalg.norm(obstacle_pos - np.array([existing_obs.x, existing_obs.y]))
                        if dist < cfg_potential.min_obstacle_distance:
                            too_close = True
                            break
                    
                    if not too_close:
                        radius = np.random.uniform(*cfg_potential.obstacle_radius_range)
                        obstacles.append(Obstacle(obstacle_pos[0], obstacle_pos[1], radius))
        
        return obstacles
    
    def _generate_avoidance_trajectory(self, start: np.ndarray, goal: np.ndarray, 
                                     obstacles: List[Obstacle]) -> Optional[np.ndarray]:
        """Generate trajectory that avoids obstacles using potential field method."""
        
        # Start with racing line as base
        start_idx = self._find_nearest_track_point(start)
        goal_idx = self._find_nearest_track_point(goal)
        
        if goal_idx > start_idx:
            base_path = self.mid_track[start_idx:goal_idx+1]
        else:  # Wrap around
            base_path = np.vstack([self.mid_track[start_idx:], self.mid_track[:goal_idx+1]])
        
        # Modify path to avoid obstacles
        modified_path = []
        
        for point in base_path:
            # Check if point conflicts with obstacles
            needs_avoidance = False
            avoidance_force = np.zeros(2)
            
            for obs in obstacles:
                obs_pos = np.array([obs.x, obs.y])
                diff = point - obs_pos
                dist = np.linalg.norm(diff)
                
                if dist < obs.radius + cfg_potential.obstacle_margin:
                    needs_avoidance = True
                    # Compute repulsive force
                    if dist > 1e-6:
                        force_mag = 5.0 / (dist - obs.radius + 0.1)
                        avoidance_force += force_mag * diff / dist
            
            if needs_avoidance:
                # Move point away from obstacles
                avoidance_distance = 2.0  # 2m avoidance
                if np.linalg.norm(avoidance_force) > 1e-6:
                    avoidance_direction = avoidance_force / np.linalg.norm(avoidance_force)
                    modified_point = point + avoidance_distance * avoidance_direction
                    
                    # Ensure modified point is in track
                    if self._is_position_in_track(modified_point):
                        modified_path.append(modified_point)
                    else:
                        # Try different avoidance direction
                        perpendicular = np.array([-avoidance_direction[1], avoidance_direction[0]])
                        alt_point = point + avoidance_distance * perpendicular
                        if self._is_position_in_track(alt_point):
                            modified_path.append(alt_point)
                        else:
                            modified_path.append(point)  # Keep original if can't avoid
                else:
                    modified_path.append(point)
            else:
                modified_path.append(point)
        
        if len(modified_path) < 5:
            return None
        
        # Resample to desired length
        modified_path = np.array(modified_path)
        indices = np.linspace(0, len(modified_path)-1, cfg_potential.trajectory_length)
        
        resampled_trajectory = np.array([
            np.interp(indices, np.arange(len(modified_path)), modified_path[:, 0]),
            np.interp(indices, np.arange(len(modified_path)), modified_path[:, 1])
        ]).T
        
        # Smooth the trajectory
        smoothed_trajectory = self._smooth_trajectory(resampled_trajectory)
        
        return smoothed_trajectory
    
    def _smooth_trajectory(self, trajectory: np.ndarray, window_size: int = 5) -> np.ndarray:
        """Apply simple smoothing to trajectory."""
        if len(trajectory) < window_size:
            return trajectory
        
        smoothed = trajectory.copy()
        half_window = window_size // 2
        
        for i in range(half_window, len(trajectory) - half_window):
            smoothed[i] = np.mean(trajectory[i-half_window:i+half_window+1], axis=0)
        
        return smoothed
    
    def _verify_trajectory(self, trajectory: np.ndarray, obstacles: List[Obstacle]) -> bool:
        """Verify trajectory is collision-free and within bounds."""
        for point in trajectory:
            # Check track boundaries
            if not self._is_position_in_track(point, margin=0.3):
                return False
            
            # Check obstacle collisions
            for obs in obstacles:
                obs_pos = np.array([obs.x, obs.y])
                dist = np.linalg.norm(point - obs_pos)
                if dist < obs.radius + 0.5:  # 0.5m safety margin
                    return False
        
        return True
    
    def generate_dataset(self, total_scenarios: int, split_name: str) -> List[TrajectoryScenario]:
        """Generate complete dataset with 70/30 split."""
        print(f"Generating {total_scenarios} scenarios for {split_name} with 70/30 split...")
        
        # Calculate split
        num_clean = int(0.3 * total_scenarios)
        num_obstacle = total_scenarios - num_clean
        
        print(f"  - {num_clean} clean racing scenarios (30%)")
        print(f"  - {num_obstacle} obstacle avoidance scenarios (70%)")
        
        # Generate scenarios
        clean_scenarios = self.generate_clean_racing_scenarios(num_clean)
        obstacle_scenarios = self.generate_obstacle_avoidance_scenarios(num_obstacle)
        
        # Combine and shuffle
        all_scenarios = clean_scenarios + obstacle_scenarios
        np.random.shuffle(all_scenarios)
        
        print(f"Successfully generated {len(all_scenarios)} scenarios")
        return all_scenarios
    
    def save_dataset(self, scenarios: List[TrajectoryScenario], 
                    data_dir: str, split_name: str):
        """Save dataset to disk."""
        Path(data_dir).mkdir(parents=True, exist_ok=True)
        
        # Save scenarios
        with open(Path(data_dir) / f"{split_name}.pkl", "wb") as f:
            pickle.dump(scenarios, f)
        
        # Save metadata
        metadata = {
            'num_scenarios': len(scenarios),
            'num_clean': len([s for s in scenarios if s.scenario_type == "clean"]),
            'num_obstacle': len([s for s in scenarios if s.scenario_type == "obstacle_avoidance"]),
            'trajectory_length': cfg_potential.trajectory_length,
            'trajectory_dt': cfg_potential.trajectory_dt,
            'track_scale_x': cfg_potential.track_scale_x,
            'track_scale_y': cfg_potential.track_scale_y,
            'state_dim': cfg_potential.state_dim,
            'config': cfg_potential
        }
        
        with open(Path(data_dir) / f"{split_name}_metadata.pkl", "wb") as f:
            pickle.dump(metadata, f)
        
        print(f"Saved {split_name} dataset: {len(scenarios)} scenarios to {data_dir}")
    
    def visualize_scenario(self, scenario: TrajectoryScenario, save_path: str = None):
        """Visualize a single trajectory scenario."""
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Plot track
        ax.plot(self.outer_wall[:, 0], self.outer_wall[:, 1], 'k-', linewidth=2, label='Outer Wall')
        ax.plot(self.inner_wall[:, 0], self.inner_wall[:, 1], 'k-', linewidth=2, label='Inner Wall')
        ax.plot(self.mid_track[:, 0], self.mid_track[:, 1], 'r--', linewidth=1, alpha=0.7, label='Racing Line')
        
        # Plot obstacles
        for obs in scenario.obstacles:
            circle = plt.Circle((obs.x, obs.y), obs.radius, color='red', alpha=0.7)
            ax.add_patch(circle)
            # Safety margin
            margin_circle = plt.Circle((obs.x, obs.y), obs.radius + 0.5, 
                                     fill=False, color='red', linestyle='--', alpha=0.5)
            ax.add_patch(margin_circle)
        
        # Plot trajectory
        traj = scenario.trajectory
        color = 'blue' if scenario.scenario_type == "clean" else 'green'
        ax.plot(traj[:, 0], traj[:, 1], color=color, linewidth=3, 
               label=f'Trajectory ({scenario.scenario_type})')
        
        # Plot start and goal
        ax.plot(scenario.start_state[0], scenario.start_state[1], 'go', markersize=12, label='Start')
        ax.plot(scenario.goal_state[0], scenario.goal_state[1], 'ro', markersize=12, label='Goal')
        
        ax.set_xlim(-cfg_potential.track_scale_x * 1.1, cfg_potential.track_scale_x * 1.1)
        ax.set_ylim(-cfg_potential.track_scale_y * 1.1, cfg_potential.track_scale_y * 1.1)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_title(f'{scenario.scenario_type.replace("_", " ").title()} Scenario\n'
                    f'Path Length: {scenario.path_length:.1f}m, '
                    f'Obstacles: {len(scenario.obstacles)}, '
                    f'Collision-Free: {scenario.collision_free}')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

def main():
    """Generate improved datasets."""
    
    generator = ImprovedPotentialDataGenerator()
    
    # Generate training set
    train_scenarios = generator.generate_dataset(cfg_potential.num_train_scenarios, "train")
    generator.save_dataset(train_scenarios, cfg_potential.data_dir, "train")
    
    # Generate validation set
    val_scenarios = generator.generate_dataset(cfg_potential.num_val_scenarios, "val")
    generator.save_dataset(val_scenarios, cfg_potential.data_dir, "val")
    
    # Generate test set
    test_scenarios = generator.generate_dataset(cfg_potential.num_test_scenarios, "test")
    generator.save_dataset(test_scenarios, cfg_potential.data_dir, "test")
    
    # Visualize examples
    print("Generating visualization examples...")
    vis_dir = Path(cfg_potential.data_dir) / "visualizations"
    vis_dir.mkdir(exist_ok=True)
    
    # Show both types of scenarios
    clean_examples = [s for s in train_scenarios if s.scenario_type == "clean"][:3]
    obstacle_examples = [s for s in train_scenarios if s.scenario_type == "obstacle_avoidance"][:3]
    
    for i, scenario in enumerate(clean_examples):
        save_path = vis_dir / f"clean_example_{i}.png"
        generator.visualize_scenario(scenario, save_path)
    
    for i, scenario in enumerate(obstacle_examples):
        save_path = vis_dir / f"obstacle_example_{i}.png"
        generator.visualize_scenario(scenario, save_path)
    
    print(f"Dataset generation complete!")
    print(f"Train scenarios: {len(train_scenarios)}")
    print(f"  - Clean: {len([s for s in train_scenarios if s.scenario_type == 'clean'])}")
    print(f"  - Obstacle: {len([s for s in train_scenarios if s.scenario_type == 'obstacle_avoidance'])}")
    print(f"Val scenarios: {len(val_scenarios)}")
    print(f"Test scenarios: {len(test_scenarios)}")

if __name__ == "__main__":
    main()