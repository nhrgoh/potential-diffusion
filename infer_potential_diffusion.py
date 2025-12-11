#!/usr/bin/env python3
"""
Inference Script for Potential Based Diffusion Racing Model
"""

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
    obstacle_blocks_track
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


def analyze_trajectory(trajectory, obstacles, obstacle_mask):
    """Analyze trajectory quality."""
    
    traj = trajectory.cpu().numpy()
    
    velocities = traj[1:] - traj[:-1]
    accelerations = velocities[1:] - velocities[:-1] if velocities.shape[0] >= 2 else np.array([])
    smoothness = np.mean(np.linalg.norm(accelerations, axis=1)) if accelerations.size > 0 else 0.0
    
    min_clearance = float('inf')
    obs = obstacles.cpu().numpy()
    mask = obstacle_mask.cpu().numpy()
    
    any_obstacle = False
    for j, (obstacle, is_valid) in enumerate(zip(obs, mask)):
        if is_valid and obstacle[2] > 0:
            any_obstacle = True
            obs_pos = obstacle[:2]
            obs_radius = obstacle[2]
            
            dists = np.linalg.norm(traj - obs_pos, axis=1)
            clearance = np.min(dists) - obs_radius
            min_clearance = min(min_clearance, clearance)
    
    if not any_obstacle:
        min_clearance = 999.0
    
    collision_free = min_clearance > 0.0
    safe_clearance = min_clearance > 0.5
    
    return {
        'smoothness': smoothness,
        'min_clearance': min_clearance,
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
    
    # Obstacles
    obs = obstacles.cpu().numpy()
    mask = obstacle_mask.cpu().numpy()
    
    for j, (obstacle, is_valid) in enumerate(zip(obs, mask)):
        if is_valid and obstacle[2] > 0:
            circle = plt.Circle((obstacle[0], obstacle[1]), obstacle[2], 
                              color='red', alpha=0.7, zorder=8,
                              label='Obstacle' if j == 0 else "")
            ax.add_patch(circle)
            
            safety_radius = obstacle[2] + cfg.inference_safety_margin
            safety_circle = plt.Circle((obstacle[0], obstacle[1]), safety_radius, 
                                     color='red', alpha=0.2, fill=False,
                                     linestyle='--', linewidth=1, zorder=7,
                                     label='Safety Zone' if j == 0 else "")
            ax.add_patch(safety_circle)
            
            ax.plot(obstacle[0], obstacle[1], 'kx', markersize=8, markeredgewidth=2, zorder=9)
    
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


def create_test_scenarios():
    """
    Create test scenarios using the SAME generation logic as training data.
    """
    
    racing_radius_x = cfg.racing_radius_x
    racing_radius_y = cfg.racing_radius_y
    safety_margin = cfg.inference_safety_margin
    
    scenarios = {}
    
    # Single obstacle
    obs_positions, obs_mask = generate_valid_obstacles(1, safety_margin)
    scenarios['single_obstacle'] = {
        'name': 'Single Obstacle Test',
        'start': [racing_radius_x, 0.0],
        'goal': [racing_radius_x, 0.0],
        'obstacles': obs_positions,
        'mask': obs_mask
    }
    
    # Double obstacle
    obs_positions, obs_mask = generate_valid_obstacles(2, safety_margin)
    scenarios['double_obstacle'] = {
        'name': 'Double Obstacle Test',
        'start': [racing_radius_x, 0.0],
        'goal': [racing_radius_x, 0.0],
        'obstacles': obs_positions,
        'mask': obs_mask
    }
    
    # Three obstacles
    obs_positions, obs_mask = generate_valid_obstacles(3, safety_margin)
    scenarios['three_spread'] = {
        'name': 'Three Spread Obstacles',
        'start': [racing_radius_x, 0.0],
        'goal': [racing_radius_x, 0.0],
        'obstacles': obs_positions,
        'mask': obs_mask
    }
    
    # Slalom (3 obstacles)
    obs_positions, obs_mask = generate_valid_obstacles(3, safety_margin)
    scenarios['slalom'] = {
        'name': 'Slalom Challenge',
        'start': [racing_radius_x, 0.0],
        'goal': [racing_radius_x, 0.0],
        'obstacles': obs_positions,
        'mask': obs_mask
    }
    
    # Dense field (3 obstacles)
    obs_positions, obs_mask = generate_valid_obstacles(3, safety_margin)
    scenarios['dense_field'] = {
        'name': 'Dense Obstacle Field',
        'start': [racing_radius_x, 0.0],
        'goal': [racing_radius_x, 0.0],
        'obstacles': obs_positions,
        'mask': obs_mask
    }
    
    # Safe test (obstacles inside track area, not on racing line)
    scenarios['safe_test'] = {
        'name': 'Safe Test (Away from Racing Line)',
        'start': [racing_radius_x, 0.0],
        'goal': [racing_radius_x, 0.0],
        'obstacles': [
            [random.uniform(3, 8), random.uniform(6, 10), 1.0],
            [random.uniform(-8, -3), random.uniform(-10, -6), 1.0],
            [0.0, 0.0, 0.0]
        ],
        'mask': [True, True, False]
    }
    
    print(f"✅ Generated {len(scenarios)} valid test scenarios")
    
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
    
    args = parser.parse_args()
    
    if args.safety_margin is not None:
        cfg.inference_safety_margin = args.safety_margin
        print(f"🔧 Using safety margin: {args.safety_margin}")
    
    if args.blend_factor is not None:
        cfg.inference_blend_factor = args.blend_factor
        print(f"🔧 Using blend factor: {args.blend_factor}")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🎯 Running inference on {device}")
    print(f"📋 Config: safety_margin={cfg.inference_safety_margin}, blend_factor={cfg.inference_blend_factor}")
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    trainer, checkpoint = load_model_safe(args.model, device)
    
    scenarios = create_test_scenarios()
    
    if args.scenario == 'all':
        test_scenarios = scenarios
    else:
        test_scenarios = {args.scenario: scenarios[args.scenario]}
    
    print(f"\n🏁 Running {len(test_scenarios)} test scenario(s)...")
    
    results = {}
    
    for scenario_name, scenario_data in test_scenarios.items():
        print(f"\n📋 Testing: {scenario_data['name']}")
        
        for i, (obs, is_valid) in enumerate(zip(scenario_data['obstacles'], scenario_data['mask'])):
            if is_valid and obs[2] > 0:
                print(f"   Obstacle {i+1}: pos=({obs[0]:.1f}, {obs[1]:.1f}), radius={obs[2]:.2f}m")
        
        start = torch.tensor(scenario_data['start'], dtype=torch.float32, device=device)
        goal = torch.tensor(scenario_data['goal'], dtype=torch.float32, device=device)
        obstacles = torch.tensor(scenario_data['obstacles'], dtype=torch.float32, device=device)
        obstacle_mask = torch.tensor(scenario_data['mask'], device=device)
        
        trajectory = generate_trajectory_safe(trainer, start, goal, obstacles, obstacle_mask, device)
        
        analysis = analyze_trajectory(trajectory, obstacles, obstacle_mask)
        
        status = "✅ SUCCESS" if analysis['success'] else "❌ FAILED"
        print(f"   Result: {status}")
        print(f"   Clearance: {analysis['min_clearance']:.2f}m")
        print(f"   Smoothness: {analysis['smoothness']:.3f}")
        print(f"   Safe racing: {analysis['safe_clearance']}")
        
        if args.visualize:
            viz_path = os.path.join(args.save_dir, f'{scenario_name}_result.png')
            visualize_result(trajectory, start, goal, obstacles, obstacle_mask, viz_path)
        
        results[scenario_name] = analysis
    
    print(f"\n🎉 Inference complete!")
    successful_tests = sum(1 for r in results.values() if r['success'])
    total_tests = len(results)
    print(f"📊 Overall success rate: {successful_tests}/{total_tests} ({successful_tests/total_tests:.1%})")
    
    for scenario_name, result in results.items():
        status = "✅" if result['success'] else "❌"
        print(f"   {status} {scenario_name}: clearance={result['min_clearance']:.2f}m")
    
    if args.visualize:
        print(f"🖼️ Visualizations saved to: {args.save_dir}")


if __name__ == '__main__':
    main()