#!/usr/bin/env python3
"""
Inference Script for Potential Based Diffusion Racing Model
"""

# Fix OpenMP library conflict on Windows (PyTorch + NumPy)
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
import random
import datetime

from potential_based_diffusion import (
    PotentialBasedDiffusionModel,
    PotentialScheduler,
    PotentialBasedTrainer,
    generate_valid_obstacles,
    obstacle_blocks_track,
    compute_ellipse_clearance
)
from config import cfg


def load_model_safe(model_path, device):
    """Load model with PyTorch 2.6 compatibility."""
    
    print(f"📂 Loading model from: {model_path}")
    
    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    except:
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    
    if 'model_config' in checkpoint:
        config = checkpoint['model_config']
    else:
        config = {
            'trajectory_length': cfg.trajectory_length,
            'state_dim': cfg.state_dim,
            'hidden_dim': 128,
            'num_layers': 4
        }
    
    model = PotentialBasedDiffusionModel(
        trajectory_length=config['trajectory_length'],
        state_dim=config['state_dim'],
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers']
    ).to(device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    
    scheduler = PotentialScheduler(num_timesteps=100)
    trainer = PotentialBasedTrainer(model, scheduler, device)
    
    print(f"✅ Model loaded successfully")
    if 'epoch' in checkpoint:
        print(f"   Trained for {checkpoint['epoch']} epochs")
    if 'final_loss' in checkpoint:
        print(f"   Final loss: {checkpoint['final_loss']:.6f}")
    
    return trainer, checkpoint


def generate_trajectory_safe(trainer, start, goal, obstacles, obstacle_mask, device, num_steps=50):
    """Generate a trajectory using the diffusion sampler."""

    context = {
        'start_states': start.unsqueeze(0),
        'goal_states': goal.unsqueeze(0),
        'obstacles': obstacles.unsqueeze(0),
        'obstacle_mask': obstacle_mask.unsqueeze(0)
    }

    print(f"[INFO] Running diffusion sampler (num_steps={num_steps})...")

    samples = trainer.sample_with_potential_optimization(
        num_samples=1,
        context=context,
        num_steps=num_steps
    )

    traj = samples[0]

    with torch.no_grad():
        for _ in range(6):
            traj[1:-1] = (
                0.2 * traj[:-2] +
                0.6 * traj[1:-1] +
                0.2 * traj[2:]
            )
        traj[0] = start
        traj[-1] = goal

    print("[INFO] Diffusion trajectory generated successfully.")
    return traj


def compute_path_length(traj: np.ndarray) -> float:
    """Compute total path length of trajectory."""
    segments = np.diff(traj, axis=0)
    return np.sum(np.linalg.norm(segments, axis=1))


def compute_racing_line_length() -> float:
    """Compute approximate length of the racing line (ideal path)."""
    # Approximate ellipse circumference using Ramanujan's formula
    a = cfg.racing_radius_x
    b = cfg.racing_radius_y
    h = ((a - b) / (a + b)) ** 2
    circumference = np.pi * (a + b) * (1 + 3*h / (10 + np.sqrt(4 - 3*h)))
    return circumference


def analyze_trajectory(trajectory, obstacles, obstacle_mask):
    """
    Analyze trajectory quality with elliptical obstacle support.
    Returns metrics including:
    - min_clearance: minimum distance to any obstacle boundary (key comparison metric)
    - avg_clearance: average clearance across all trajectory points
    - path_length: total path length
    - path_deviation: ratio of actual path length to ideal racing line length
    - smoothness: average acceleration magnitude
    """
    traj = trajectory.cpu().numpy()

    # Path length and deviation
    path_length = compute_path_length(traj)
    racing_line_length = compute_racing_line_length()
    path_deviation = path_length / racing_line_length if racing_line_length > 0 else 1.0

    velocities = traj[1:] - traj[:-1]
    accelerations = velocities[1:] - velocities[:-1] if velocities.shape[0] >= 2 else np.array([])
    smoothness = np.mean(np.linalg.norm(accelerations, axis=1)) if accelerations.size > 0 else 0.0

    min_clearance = float('inf')
    total_clearance = 0.0
    clearance_count = 0

    obs = obstacles.cpu().numpy()
    mask = obstacle_mask.cpu().numpy()

    any_obstacle = False
    for j, (obstacle, is_valid) in enumerate(zip(obs, mask)):
        if is_valid and (obstacle[2] > 0 or obstacle[3] > 0):
            any_obstacle = True
            obs_x, obs_y = obstacle[0], obstacle[1]
            obs_major, obs_minor = obstacle[2], obstacle[3]
            obs_orientation = obstacle[4] if len(obstacle) > 4 else 0.0

            # Compute clearance to ellipse boundary
            clearance = compute_ellipse_clearance(
                traj, obs_x, obs_y, obs_major, obs_minor, obs_orientation
            )
            min_clearance = min(min_clearance, clearance)
            total_clearance += clearance
            clearance_count += 1

    if not any_obstacle:
        min_clearance = 999.0
        avg_clearance = 999.0
    else:
        avg_clearance = total_clearance / clearance_count if clearance_count > 0 else 999.0

    collision_free = min_clearance > 0.0
    safe_clearance = min_clearance > 0.5

    return {
        'smoothness': smoothness,
        'min_clearance': min_clearance,
        'avg_clearance': avg_clearance,
        'path_length': path_length,
        'path_deviation': path_deviation,
        'collision_free': collision_free,
        'safe_clearance': safe_clearance,
        'success': collision_free
    }


def visualize_result(trajectory, start, goal, obstacles, obstacle_mask, save_path=None):
    """Create visualization of the result."""
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    theta = np.linspace(0, 2*np.pi, 200)
    
    # Track
    outer_x = cfg.outer_boundary_x * np.cos(theta)
    outer_y = cfg.outer_boundary_y * np.sin(theta)
    ax.plot(outer_x, outer_y, 'k-', linewidth=2, label='Track Bounds')
    
    inner_x = cfg.inner_boundary_x * np.cos(theta)
    inner_y = cfg.inner_boundary_y * np.sin(theta)
    ax.plot(inner_x, inner_y, 'k-', linewidth=2)
    
    # Racing line
    racing_x = cfg.racing_radius_x * np.cos(theta)
    racing_y = cfg.racing_radius_y * np.sin(theta)
    ax.plot(racing_x, racing_y, 'b--', linewidth=1, alpha=0.5, label='Racing Line')
    
    # Generated trajectory
    traj = trajectory.cpu().numpy()
    analysis = analyze_trajectory(trajectory, obstacles, obstacle_mask)
    color = 'green' if analysis['success'] else 'red'
    
    min_clear = analysis['min_clearance']
    if not np.isfinite(min_clear):
        min_clear = -999.0
    smooth_val = analysis['smoothness']
    if not np.isfinite(smooth_val):
        smooth_val = 0.0
    
    ax.plot(traj[:, 0], traj[:, 1], color=color, linewidth=3, 
            label=f'Generated Path ({"SUCCESS" if analysis["success"] else "FAILED"})', alpha=0.9)
    
    # Direction arrows
    for i in range(0, len(traj)-15, 50):
        dx = traj[i+10, 0] - traj[i, 0]
        dy = traj[i+10, 1] - traj[i, 1]
        ax.arrow(traj[i, 0], traj[i, 1], dx*0.4, dy*0.4, 
                head_width=0.8, head_length=0.6, fc=color, ec=color, alpha=0.7)
    
    # Start/goal
    start_np = start.cpu().numpy()
    goal_np = goal.cpu().numpy()
    ax.plot(start_np[0], start_np[1], 'go', markersize=12, label='Start', zorder=10)
    if not np.allclose(start_np, goal_np):
        ax.plot(goal_np[0], goal_np[1], 'ro', markersize=12, label='Goal', zorder=10)
    
    # Obstacles (ellipses with orientation)
    obs = obstacles.cpu().numpy()
    mask = obstacle_mask.cpu().numpy()

    from matplotlib.patches import Ellipse
    for j, (obstacle, is_valid) in enumerate(zip(obs, mask)):
        if is_valid and (obstacle[2] > 0 or obstacle[3] > 0):
            obs_x, obs_y = obstacle[0], obstacle[1]
            obs_major, obs_minor = obstacle[2], obstacle[3]
            obs_orientation = obstacle[4] if len(obstacle) > 4 else 0.0

            # Convert orientation from radians to degrees for matplotlib
            angle_deg = np.degrees(obs_orientation)

            # Draw ellipse (width=2*major, height=2*minor)
            ellipse = Ellipse((obs_x, obs_y), 2*obs_major, 2*obs_minor, angle=angle_deg,
                              color='red', alpha=0.7, zorder=8,
                              label='Obstacle' if j == 0 else "")
            ax.add_patch(ellipse)

            # Safety ellipse
            safety_major = obs_major + cfg.inference_safety_margin
            safety_minor = obs_minor + cfg.inference_safety_margin
            safety_ellipse = Ellipse((obs_x, obs_y), 2*safety_major, 2*safety_minor, angle=angle_deg,
                                     color='red', alpha=0.2, fill=False,
                                     linestyle='--', linewidth=1, zorder=7,
                                     label='Safety Zone' if j == 0 else "")
            ax.add_patch(safety_ellipse)

            ax.plot(obs_x, obs_y, 'kx', markersize=8, markeredgewidth=2, zorder=9)
    
    ax.set_xlim(-27, 27)
    ax.set_ylim(-18, 18)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right')
    
    ax.set_title(f'Generated Racing Trajectory\n'
                f'Clearance: {min_clear:.2f}m, Smoothness: {smooth_val:.3f}, '
                f'Status: {"SUCCESS" if analysis["success"] else "COLLISION"}')
    
    if save_path:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"results/generated_path_{timestamp}.png"
        plt.savefig(filename)
        print(f"[INFO] Saved figure: {filename}")
        print(f"📊 Visualization saved: {save_path}")
    
    
    plt.close()


def create_test_scenarios(major_axis=None, minor_axis=None, num_obstacles=None):
    """
    Create test scenarios using the SAME generation logic as training data.
    Supports elliptical obstacles with configurable major/minor axes.
    If num_obstacles is specified, all scenarios will use that number of obstacles.
    """
    racing_radius_x = cfg.racing_radius_x
    racing_radius_y = cfg.racing_radius_y
    safety_margin = cfg.inference_safety_margin

    # Use config values if not specified
    if major_axis is None:
        major_axis = cfg.obstacle_major_axis
    if minor_axis is None:
        minor_axis = cfg.obstacle_minor_axis

    scenarios = {}

    # If num_obstacles is specified, use it for all scenarios; otherwise use scenario-specific defaults
    num_obs_single = num_obstacles if num_obstacles is not None else 1
    num_obs_double = num_obstacles if num_obstacles is not None else 2
    num_obs_three = num_obstacles if num_obstacles is not None else 3

    # Use max_obstacles parameter to ensure proper padding for higher obstacle counts
    max_obs = num_obstacles if num_obstacles is not None and num_obstacles > 3 else None

    # Single obstacle
    obs_positions, obs_mask = generate_valid_obstacles(num_obs_single, safety_margin, major_axis, minor_axis, max_obstacles=max_obs)
    scenarios['single_obstacle'] = {
        'name': 'Single Obstacle Test',
        'start': [racing_radius_x, 0.0],
        'goal': [racing_radius_x, 0.0],
        'obstacles': obs_positions,
        'mask': obs_mask
    }

    # Double obstacle
    obs_positions, obs_mask = generate_valid_obstacles(num_obs_double, safety_margin, major_axis, minor_axis, max_obstacles=max_obs)
    scenarios['double_obstacle'] = {
        'name': 'Double Obstacle Test',
        'start': [racing_radius_x, 0.0],
        'goal': [racing_radius_x, 0.0],
        'obstacles': obs_positions,
        'mask': obs_mask
    }

    # Three obstacles
    obs_positions, obs_mask = generate_valid_obstacles(num_obs_three, safety_margin, major_axis, minor_axis, max_obstacles=max_obs)
    scenarios['three_spread'] = {
        'name': 'Three Spread Obstacles',
        'start': [racing_radius_x, 0.0],
        'goal': [racing_radius_x, 0.0],
        'obstacles': obs_positions,
        'mask': obs_mask
    }

    # Slalom (3 obstacles)
    obs_positions, obs_mask = generate_valid_obstacles(num_obs_three, safety_margin, major_axis, minor_axis, max_obstacles=max_obs)
    scenarios['slalom'] = {
        'name': 'Slalom Challenge',
        'start': [racing_radius_x, 0.0],
        'goal': [racing_radius_x, 0.0],
        'obstacles': obs_positions,
        'mask': obs_mask
    }

    # Dense field (3 obstacles)
    obs_positions, obs_mask = generate_valid_obstacles(num_obs_three, safety_margin, major_axis, minor_axis, max_obstacles=max_obs)
    scenarios['dense_field'] = {
        'name': 'Dense Obstacle Field',
        'start': [racing_radius_x, 0.0],
        'goal': [racing_radius_x, 0.0],
        'obstacles': obs_positions,
        'mask': obs_mask
    }

    # Safe test (obstacles away from racing line, using ellipse format)
    scenarios['safe_test'] = {
        'name': 'Safe Test (Away from Racing Line)',
        'start': [racing_radius_x, 0.0],
        'goal': [racing_radius_x, 0.0],
        'obstacles': [
            [random.uniform(3, 8), random.uniform(6, 10), major_axis, minor_axis, 0.0],
            [random.uniform(-8, -3), random.uniform(-10, -6), major_axis, minor_axis, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0]
        ],
        'mask': [True, True, False]
    }

    shape_desc = "circular" if major_axis == minor_axis else "elliptical"
    print(f"Generated {len(scenarios)} valid test scenarios with {shape_desc} obstacles")

    return scenarios


def main():
    parser = argparse.ArgumentParser(description='Inference with trained model')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--scenario', type=str, default='all',
                       choices=['single_obstacle', 'double_obstacle', 'three_spread',
                               'slalom', 'dense_field', 'safe_test', 'all'],
                       help='Test scenario to run')
    parser.add_argument('--save_dir', type=str, default='./results', help='Results directory')
    parser.add_argument('--visualize', action='store_true', help='Save visualizations')
    parser.add_argument('--safety_margin', type=float, default=None, help='Override safety margin')
    parser.add_argument('--blend_factor', type=float, default=None, help='Override blend factor')
    parser.add_argument('--major_axis', type=float, default=1.0,
                       help='Major axis of elliptical obstacles (along track tangent). Use same value as minor_axis for circles.')
    parser.add_argument('--minor_axis', type=float, default=1.0,
                       help='Minor axis of elliptical obstacles (along radial direction). Use same value as major_axis for circles.')
    parser.add_argument('--num_obstacles', type=int, default=None,
                       help='Number of obstacles to use in test scenarios. If not specified, uses scenario-specific defaults.')

    args = parser.parse_args()

    if args.safety_margin is not None:
        cfg.inference_safety_margin = args.safety_margin
        print(f"Using safety margin: {args.safety_margin}")

    if args.blend_factor is not None:
        cfg.inference_blend_factor = args.blend_factor
        print(f"Using blend factor: {args.blend_factor}")

    # Set obstacle shape parameters
    cfg.obstacle_major_axis = args.major_axis
    cfg.obstacle_minor_axis = args.minor_axis
    if args.major_axis == args.minor_axis:
        cfg.obstacle_shape = "circle"
        print(f"Using circular obstacles: radius={args.major_axis}")
    else:
        cfg.obstacle_shape = "ellipse"
        print(f"Using elliptical obstacles: major_axis={args.major_axis}, minor_axis={args.minor_axis}")

    # Set number of obstacles
    if args.num_obstacles is not None:
        print(f"Using fixed number of obstacles for all scenarios: {args.num_obstacles}")
    else:
        print(f"Using scenario-specific number of obstacles (defaults)")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Running inference on {device}")
    print(f"Config: safety_margin={cfg.inference_safety_margin}, blend_factor={cfg.inference_blend_factor}")
    print(f"Obstacle shape: {cfg.obstacle_shape} (major={cfg.obstacle_major_axis}, minor={cfg.obstacle_minor_axis})")
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    trainer, checkpoint = load_model_safe(args.model, device)

    scenarios = create_test_scenarios(major_axis=args.major_axis, minor_axis=args.minor_axis, num_obstacles=args.num_obstacles)
    
    if args.scenario == 'all':
        test_scenarios = scenarios
    else:
        test_scenarios = {args.scenario: scenarios[args.scenario]}
    
    print(f"\n🏁 Running {len(test_scenarios)} test scenario(s)...")
    
    results = {}
    
    for scenario_name, scenario_data in test_scenarios.items():
        print(f"\n📋 Testing: {scenario_data['name']}")
        
        for i, (obs, is_valid) in enumerate(zip(scenario_data['obstacles'], scenario_data['mask'])):
            if is_valid and (obs[2] > 0 or obs[3] > 0):
                obs_orientation = obs[4] if len(obs) > 4 else 0.0
                if obs[2] == obs[3]:
                    print(f"   Obstacle {i+1}: pos=({obs[0]:.1f}, {obs[1]:.1f}), radius={obs[2]:.2f}m")
                else:
                    print(f"   Obstacle {i+1}: pos=({obs[0]:.1f}, {obs[1]:.1f}), axes=({obs[2]:.2f}, {obs[3]:.2f}), angle={np.degrees(obs_orientation):.1f}deg")
        
        start = torch.tensor(scenario_data['start'], dtype=torch.float32, device=device)
        goal = torch.tensor(scenario_data['goal'], dtype=torch.float32, device=device)
        obstacles = torch.tensor(scenario_data['obstacles'], dtype=torch.float32, device=device)
        obstacle_mask = torch.tensor(scenario_data['mask'], device=device)
        
        trajectory = generate_trajectory_safe(trainer, start, goal, obstacles, obstacle_mask, device)
        
        analysis = analyze_trajectory(trajectory, obstacles, obstacle_mask)
        
        status = "SUCCESS" if analysis['success'] else "FAILED"
        print(f"   Result: {status}")
        print(f"   Min Clearance: {analysis['min_clearance']:.3f}m (key metric)")
        print(f"   Avg Clearance: {analysis['avg_clearance']:.3f}m")
        print(f"   Path Length: {analysis['path_length']:.2f}m")
        print(f"   Path Deviation: {analysis['path_deviation']:.3f} (1.0 = ideal)")
        print(f"   Smoothness: {analysis['smoothness']:.4f}")
        print(f"   Safe racing: {analysis['safe_clearance']}")
        
        if args.visualize:
            viz_path = os.path.join(args.save_dir, f'{scenario_name}_result.png')
            visualize_result(trajectory, start, goal, obstacles, obstacle_mask, viz_path)
        
        results[scenario_name] = analysis
    
    print(f"\nInference complete!")
    successful_tests = sum(1 for r in results.values() if r['success'])
    total_tests = len(results)
    print(f"Overall success rate: {successful_tests}/{total_tests} ({successful_tests/total_tests:.1%})")

    # Compute aggregate metrics for comparison
    clearances = [r['min_clearance'] for r in results.values() if r['min_clearance'] < 900]
    path_deviations = [r['path_deviation'] for r in results.values()]
    smoothnesses = [r['smoothness'] for r in results.values()]

    if clearances:
        avg_min_clearance = np.mean(clearances)
        print(f"\n=== COMPARISON METRICS ===")
        print(f"Average Min Clearance: {avg_min_clearance:.3f}m")
        print(f"Average Path Deviation: {np.mean(path_deviations):.3f}")
        print(f"Average Smoothness: {np.mean(smoothnesses):.4f}")
        print(f"Obstacle shape: {cfg.obstacle_shape} (major={cfg.obstacle_major_axis}, minor={cfg.obstacle_minor_axis})")
        print(f"==========================")

    print(f"\nPer-scenario results:")
    for scenario_name, result in results.items():
        status = "OK" if result['success'] else "FAIL"
        print(f"   [{status}] {scenario_name}: min_clearance={result['min_clearance']:.3f}m, path_dev={result['path_deviation']:.3f}")

    if args.visualize:
        print(f"\nVisualizations saved to: {args.save_dir}")


if __name__ == '__main__':
    main()