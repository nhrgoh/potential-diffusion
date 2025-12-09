#!/usr/bin/env python3
"""
Simple Working Inference Script for Potential Based Diffusion Racing Model

This script loads a trained model and generates trajectories without the problematic
gradient computation that causes crashes.

Usage:
    python simple_inference.py --model ./checkpoints/trained_model.pt
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
from datetime import datetime

from potential_based_diffusion import (
    PotentialBasedDiffusionModel, 
    PotentialScheduler, 
    PotentialBasedTrainer
)
from config import cfg


def load_model_safe(model_path, device):
    """Load model with PyTorch 2.6 compatibility."""
    
    print(f"📂 Loading model from: {model_path}")
    
    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    except:
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    
    # Model config
    if 'model_config' in checkpoint:
        config = checkpoint['model_config']
    else:
        config = {
            'trajectory_length': cfg.trajectory_length,
            'state_dim': cfg.state_dim,
            'hidden_dim': 128,
            'num_layers': 4
        }
    
    # Create and load model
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
    
    # Create trainer
    scheduler = PotentialScheduler(num_timesteps=100)
    trainer = PotentialBasedTrainer(model, scheduler, device)
    
    print(f"✅ Model loaded successfully")
    if 'epoch' in checkpoint:
        print(f"   Trained for {checkpoint['epoch']} epochs")
    if 'final_loss' in checkpoint:
        print(f"   Final loss: {checkpoint['final_loss']:.6f}")
    
    return trainer, checkpoint


def generate_trajectory_safe(trainer, start, goal, obstacles, obstacle_mask, device, num_steps=50):
    """
    Generate a trajectory using the real diffusion sampler.
    Phase 1 version: NO fallback. If sampling fails, we WANT to see the error.
    """

    context = {
        'start_states': start.unsqueeze(0),
        'goal_states': goal.unsqueeze(0),
        'obstacles': obstacles.unsqueeze(0),
        'obstacle_mask': obstacle_mask.unsqueeze(0)
    }

    print(f"[INFO] Running diffusion sampler (num_steps={num_steps})...")

    # --- CALL THE DIFFUSION SAMPLER DIRECTLY ---
    samples = trainer.sample_with_potential_optimization(
        num_samples=1,
        context=context,
        num_steps=num_steps
    )

    traj = samples[0]

    # --- Optional smoothing pass ---
    with torch.no_grad():
        for _ in range(6):
            traj[1:-1] = (
                0.2 * traj[:-2] +
                0.6 * traj[1:-1] +
                0.2 * traj[2:]
            )

        # Enforce start/goal
        traj[0] = start
        traj[-1] = goal

    print("[INFO] Diffusion trajectory generated successfully.")
    return traj



def generate_trajectory_geometric(trainer, start, goal, obstacles, obstacle_mask, device):
    """Fallback geometric method (current working version)."""
    
    context = {
        'start_states': start.unsqueeze(0),
        'goal_states': goal.unsqueeze(0),
        'obstacles': obstacles.unsqueeze(0),
        'obstacle_mask': obstacle_mask.unsqueeze(0)
    }
    
    with torch.no_grad():
        trajectories = trainer._initialize_racing_paths(1, context)
        traj = trajectories[0]
        traj_np = traj.cpu().numpy()
        
        obs = obstacles.cpu().numpy()
        mask = obstacle_mask.cpu().numpy()
        
        for j, (obstacle, is_valid) in enumerate(zip(obs, mask)):
            if is_valid and obstacle[2] > 0:
                obs_x, obs_y, obs_radius = obstacle
                safety_radius = obs_radius + 1
                
                for k in range(len(traj_np)):
                    point = traj_np[k]
                    dist = np.sqrt((point[0] - obs_x)**2 + (point[1] - obs_y)**2)
                    
                    if dist < safety_radius and dist > 0.1:
                        push_factor = safety_radius / dist
                        direction_x = (point[0] - obs_x) / dist
                        direction_y = (point[1] - obs_y) / dist
                        
                        new_x = obs_x + direction_x * safety_radius
                        new_y = obs_y + direction_y * safety_radius
                        
                        blend = 0.7
                        traj_np[k][0] = blend * new_x + (1 - blend) * point[0]
                        traj_np[k][1] = blend * new_y + (1 - blend) * point[1]
        
        for _ in range(5):
            traj_np[1:-1] = 0.25 * traj_np[:-2] + 0.5 * traj_np[1:-1] + 0.25 * traj_np[2:]
        
        traj_np[0] = start.cpu().numpy()
        traj_np[-1] = goal.cpu().numpy()
        
        return torch.tensor(traj_np, device=device)


def analyze_trajectory(trajectory, obstacles, obstacle_mask):
    """Analyze trajectory quality."""
    
    traj = trajectory.cpu().numpy()
    
    # Smoothness
    velocities = traj[1:] - traj[:-1]
    accelerations = velocities[1:] - velocities[:-1] if velocities.shape[0] >= 2 else np.array([])
    smoothness = np.mean(np.linalg.norm(accelerations, axis=1)) if accelerations.size > 0 else 0.0
    
    # Obstacle clearance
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
        # No obstacles: define clearance as large positive to avoid inf in prints
        min_clearance = 999.0
    
    # Success metrics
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
    
    # Track boundaries
    track_outer_x = cfg.track_scale_x
    track_outer_y = cfg.track_scale_y
    track_inner_x = cfg.track_scale_x * cfg.wall_inner_ratio
    track_inner_y = cfg.track_scale_y * cfg.wall_inner_ratio
    racing_radius_x = track_outer_x * cfg.mid_track_ratio
    racing_radius_y = track_outer_y * cfg.mid_track_ratio
    
    theta = np.linspace(0, 2*np.pi, 200)
    
    # Track
    outer_x = track_outer_x * np.cos(theta)
    outer_y = track_outer_y * np.sin(theta)
    ax.plot(outer_x, outer_y, 'k-', linewidth=2, label='Track Bounds')
    
    inner_x = track_inner_x * np.cos(theta)
    inner_y = track_inner_y * np.sin(theta)
    ax.plot(inner_x, inner_y, 'k-', linewidth=2)
    
    # Racing line
    racing_x = racing_radius_x * np.cos(theta)
    racing_y = racing_radius_y * np.sin(theta)
    ax.plot(racing_x, racing_y, 'b--', linewidth=1, alpha=0.5, label='Racing Line')
    
    # Generated trajectory
    traj = trajectory.cpu().numpy()
    analysis = analyze_trajectory(trajectory, obstacles, obstacle_mask)
    color = 'green' if analysis['success'] else 'red'
    
    # Protect title values from inf/nan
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
            # Main obstacle
            circle = plt.Circle((obstacle[0], obstacle[1]), obstacle[2], 
                              color='red', alpha=0.7, zorder=8,
                              label='Obstacle' if j == 0 else "")
            ax.add_patch(circle)
            
            # Safety zone (showing the actual safety margin used)
            safety_radius = obstacle[2] + 1
            safety_circle = plt.Circle((obstacle[0], obstacle[1]), safety_radius, 
                                     color='red', alpha=0.2, fill=False,
                                     linestyle='--', linewidth=1, zorder=7,
                                     label='Safety Zone' if j == 0 else "")
            ax.add_patch(safety_circle)
            
            # Center mark
            ax.plot(obstacle[0], obstacle[1], 'kx', markersize=8, markeredgewidth=2, zorder=9)
    
    ax.set_xlim(-27, 27)
    ax.set_ylim(-18, 18)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right')
    
    # Title with metrics (use safe values)
    ax.set_title(f'Generated Racing Trajectory\n'
                f'Clearance: {min_clear:.2f}, Smoothness: {smooth_val:.3f}, '
                f'Status: {"SUCCESS" if analysis["success"] else "COLLISION"}')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"📊 Visualization saved: {save_path}")
    
    plt.close()


def create_test_scenarios():
    """Create comprehensive test scenarios."""
    
    racing_radius_x = 21.875
    racing_radius_y = 14.0
    track_width = racing_radius_x - (racing_radius_x * 0.75)
    obs_small = track_width * 0.30
    obs_large = track_width * 0.45
    
    scenarios = {
        'single_obstacle': {
            'name': 'Single Obstacle Test',
            'start': [racing_radius_x, 0.0],
            'goal': [racing_radius_x, 0.0],
            'obstacles': [
                [racing_radius_x*0.6, racing_radius_y*0.75, obs_small],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0]
            ],
            'mask': [True, False, False]
        },
        'double_obstacle': {
            'name': 'Double Obstacle Test (Quick Demo Exact)',
            'start': [racing_radius_x, 0.0],
            'goal': [racing_radius_x, 0.0],
            'obstacles': [
                [racing_radius_x*0.6, racing_radius_y*0.75, obs_small],
                [-racing_radius_x*0.85, racing_radius_y*0.4, obs_large],
                [0.0, 0.0, 0.0]
            ],
            'mask': [True, True, False]
        },
        'four_corners': {
            'name': 'Four Corner Challenge',
            'start': [racing_radius_x, 0.0],
            'goal': [racing_radius_x, 0.0],
            'obstacles': [
                [racing_radius_x*0.7, racing_radius_y*0.7, obs_small],
                [-racing_radius_x*0.7, racing_radius_y*0.7, obs_small],
                [-racing_radius_x*0.7, -racing_radius_y*0.7, obs_small]
            ],
            'mask': [True, True, True]
        },
        'slalom': {
            'name': 'Slalom Challenge',
            'start': [racing_radius_x, 0.0],
            'goal': [racing_radius_x, 0.0],
            'obstacles': [
                [racing_radius_x*0.5, racing_radius_y*0.9, obs_small],
                [-racing_radius_x*0.5, racing_radius_y*0.3, obs_small],
                [racing_radius_x*0.5, -racing_radius_y*0.5, obs_small]
            ],
            'mask': [True, True, True]
        },
        'dense_field': {
            'name': 'Dense Obstacle Field',
            'start': [racing_radius_x, 0.0],
            'goal': [racing_radius_x, 0.0],
            'obstacles': [
                [racing_radius_x*0.3, racing_radius_y*0.8, obs_small],
                [-racing_radius_x*0.6, racing_radius_y*0.6, obs_small],
                [-racing_radius_x*0.9, -racing_radius_y*0.2, obs_small]
            ],
            'mask': [True, True, True]
        },
        'safe_test': {
            'name': 'Safe Test (Away from Racing Line)',
            'start': [racing_radius_x, 0.0],
            'goal': [racing_radius_x, 0.0],
            'obstacles': [
                [5.0, 8.0, 1.0],
                [-5.0, -8.0, 1.0],
                [0.0, 0.0, 0.0]
            ],
            'mask': [True, True, False]
        }
    }
    
    return scenarios


def main():
    parser = argparse.ArgumentParser(description='Simple inference with trained model')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--scenario', type=str, default='double_obstacle', 
                       choices=['single_obstacle', 'double_obstacle', 'four_corners', 'slalom', 'dense_field', 'safe_test', 'all'],
                       help='Test scenario to run')
    parser.add_argument('--save_dir', type=str, default='./results', help='Results directory')
    parser.add_argument('--visualize', action='store_true', help='Show visualizations')
    
    args = parser.parse_args()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🎯 Running simple inference on {device}")
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Load model
    trainer, checkpoint = load_model_safe(args.model, device)
    
    # Create scenarios
    scenarios = create_test_scenarios()
    
    # Select scenarios to run
    if args.scenario == 'all':
        test_scenarios = scenarios
    else:
        test_scenarios = {args.scenario: scenarios[args.scenario]}
    
    print(f"\n🏁 Running {len(test_scenarios)} test scenario(s)...")
    
    results = {}
    
    for scenario_name, scenario_data in test_scenarios.items():
        print(f"\n📋 Testing: {scenario_data['name']}")
        
        # Print obstacle details
        for i, (obs, is_valid) in enumerate(zip(scenario_data['obstacles'], scenario_data['mask'])):
            if is_valid and obs[2] > 0:
                print(f"   Obstacle {i+1}: pos=({obs[0]:.1f}, {obs[1]:.1f}), radius={obs[2]:.2f}m")
        
        # Convert to tensors
        start = torch.tensor(scenario_data['start'], dtype=torch.float32, device=device)
        goal = torch.tensor(scenario_data['goal'], dtype=torch.float32, device=device)
        obstacles = torch.tensor(scenario_data['obstacles'], dtype=torch.float32, device=device)
        obstacle_mask = torch.tensor(scenario_data['mask'], device=device)
        
        # Generate trajectory
        trajectory = generate_trajectory_safe(trainer, start, goal, obstacles, obstacle_mask, device)
        
        # Analyze
        analysis = analyze_trajectory(trajectory, obstacles, obstacle_mask)
        
        # Results
        status = "✅ SUCCESS" if analysis['success'] else "❌ FAILED"
        print(f"   Result: {status}")
        print(f"   Clearance: {analysis['min_clearance']:.2f}m")
        print(f"   Smoothness: {analysis['smoothness']:.3f}")
        print(f"   Safe racing: {analysis['safe_clearance']}")
        
        # Visualize
        if args.visualize:
            viz_path = os.path.join(args.save_dir, f'{scenario_name}_result.png')
            visualize_result(trajectory, start, goal, obstacles, obstacle_mask, viz_path)
        
        results[scenario_name] = analysis
    
    # Summary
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
