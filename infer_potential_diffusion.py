#!/usr/bin/env python3
"""
Inference Script for Potential Based Diffusion Racing Model

This script loads a trained model and generates racing trajectories for various scenarios.
Provides comprehensive evaluation and visualization of results.

Usage:
    python infer_potential_diffusion.py --model ./checkpoints/trained_model.pt --visualize
    python infer_potential_diffusion.py --model ./checkpoints/best_model.pt --scenario scenario_2

Features:
- Multiple predefined racing scenarios
- Comprehensive trajectory analysis
- Professional visualizations
- Batch trajectory generation
- Results export and saving
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
import json
from datetime import datetime

from potential_based_diffusion import (
    PotentialBasedDiffusionModel, 
    PotentialScheduler, 
    PotentialBasedTrainer
)
from config import cfg


def load_model(model_path, device):
    """Load a trained model from checkpoint."""
    
    print(f"📂 Loading model from: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    
    # Extract model configuration
    if 'model_config' in checkpoint:
        config = checkpoint['model_config']
    else:
        # Default config if not saved
        config = {
            'trajectory_length': cfg.trajectory_length,
            'state_dim': cfg.state_dim,
            'hidden_dim': 128,
            'num_layers': 4
        }
    
    # Create model with saved configuration
    model = PotentialBasedDiffusionModel(
        trajectory_length=config['trajectory_length'],
        state_dim=config['state_dim'],
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers']
    ).to(device)
    
    # Load model weights
    model.load_state_dict(checkpoint['model_state_dict'])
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


def create_racing_scenarios():
    """Create predefined racing scenarios for testing."""
    
    racing_radius_x = 21.875
    racing_radius_y = 14.0
    track_width = racing_radius_x - (racing_radius_x * 0.75)
    obs_small = track_width * 0.30
    obs_medium = track_width * 0.40
    obs_large = track_width * 0.50
    
    scenarios = {}
    
    # Scenario 1: Four Corner Challenge
    scenarios['four_corners'] = {
        'name': 'Four Corner Challenge',
        'description': 'Obstacles placed at each corner of the track',
        'start_states': torch.tensor([
            [racing_radius_x, 0.0],
            [0.0, racing_radius_y],
            [-racing_radius_x, 0.0], 
            [0.0, -racing_radius_y]
        ], dtype=torch.float32),
        'goal_states': torch.tensor([
            [racing_radius_x, 0.0],
            [0.0, racing_radius_y],
            [-racing_radius_x, 0.0],
            [0.0, -racing_radius_y]
        ], dtype=torch.float32),
        'obstacles': torch.tensor([
            [[racing_radius_x*0.7, racing_radius_y*0.7, obs_medium],
             [-racing_radius_x*0.7, racing_radius_y*0.7, obs_medium],
             [0.0, 0.0, 0.0]],
            [[-racing_radius_x*0.7, racing_radius_y*0.7, obs_medium],
             [-racing_radius_x*0.7, -racing_radius_y*0.7, obs_medium],
             [0.0, 0.0, 0.0]],
            [[-racing_radius_x*0.7, -racing_radius_y*0.7, obs_medium],
             [racing_radius_x*0.7, -racing_radius_y*0.7, obs_medium],
             [0.0, 0.0, 0.0]],
            [[racing_radius_x*0.7, -racing_radius_y*0.7, obs_medium],
             [racing_radius_x*0.7, racing_radius_y*0.7, obs_medium],
             [0.0, 0.0, 0.0]]
        ], dtype=torch.float32),
        'obstacle_mask': torch.tensor([
            [True, True, False],
            [True, True, False],
            [True, True, False],
            [True, True, False]
        ])
    }
    
    # Scenario 2: Mixed Wall Obstacles
    scenarios['mixed_walls'] = {
        'name': 'Mixed Wall Obstacles',
        'description': 'Obstacles on both inner and outer walls',
        'start_states': torch.tensor([
            [racing_radius_x, 0.0],
            [0.0, racing_radius_y]
        ], dtype=torch.float32),
        'goal_states': torch.tensor([
            [racing_radius_x, 0.0],
            [0.0, racing_radius_y]
        ], dtype=torch.float32),
        'obstacles': torch.tensor([
            [[racing_radius_x*0.6, racing_radius_y*0.75, obs_small],   # Outer wall
             [-racing_radius_x*0.85, racing_radius_y*0.4, obs_large], # Inner wall
             [0.0, 0.0, 0.0]],
            [[-racing_radius_x*0.75, racing_radius_y*0.5, obs_large], # Outer wall  
             [racing_radius_x*0.8, -racing_radius_y*0.6, obs_small],  # Inner wall
             [0.0, 0.0, 0.0]]
        ], dtype=torch.float32),
        'obstacle_mask': torch.tensor([
            [True, True, False],
            [True, True, False]
        ])
    }
    
    # Scenario 3: Dense Obstacle Field
    scenarios['dense_field'] = {
        'name': 'Dense Obstacle Field',
        'description': 'Multiple overlapping obstacles requiring precise navigation',
        'start_states': torch.tensor([
            [racing_radius_x, 0.0]
        ], dtype=torch.float32),
        'goal_states': torch.tensor([
            [racing_radius_x, 0.0]
        ], dtype=torch.float32),
        'obstacles': torch.tensor([
            [[racing_radius_x*0.3, racing_radius_y*0.8, obs_small],
             [-racing_radius_x*0.6, racing_radius_y*0.6, obs_medium],
             [-racing_radius_x*0.9, -racing_radius_y*0.2, obs_small]]
        ], dtype=torch.float32),
        'obstacle_mask': torch.tensor([
            [True, True, True]
        ])
    }
    
    # Scenario 4: Slalom Challenge
    scenarios['slalom'] = {
        'name': 'Slalom Challenge',
        'description': 'Alternating obstacles requiring weaving motion',
        'start_states': torch.tensor([
            [racing_radius_x, 0.0],
            [-racing_radius_x, 0.0]
        ], dtype=torch.float32),
        'goal_states': torch.tensor([
            [racing_radius_x, 0.0],
            [-racing_radius_x, 0.0]
        ], dtype=torch.float32),
        'obstacles': torch.tensor([
            [[racing_radius_x*0.5, racing_radius_y*0.9, obs_medium],
             [-racing_radius_x*0.5, racing_radius_y*0.3, obs_medium],
             [racing_radius_x*0.5, -racing_radius_y*0.5, obs_medium]],
            [[-racing_radius_x*0.5, racing_radius_y*0.5, obs_medium],
             [racing_radius_x*0.5, racing_radius_y*0.1, obs_medium], 
             [-racing_radius_x*0.5, -racing_radius_y*0.7, obs_medium]]
        ], dtype=torch.float32),
        'obstacle_mask': torch.tensor([
            [True, True, True],
            [True, True, True]
        ])
    }
    
    return scenarios


def analyze_trajectory(trajectory, obstacles, obstacle_mask):
    """Comprehensive trajectory analysis."""
    
    traj = trajectory.cpu().numpy()
    
    # Basic metrics
    trajectory_length = len(traj)
    total_distance = np.sum(np.linalg.norm(traj[1:] - traj[:-1], axis=1))
    
    # Smoothness analysis
    velocities = traj[1:] - traj[:-1]
    accelerations = velocities[1:] - velocities[:-1]
    
    avg_speed = np.mean(np.linalg.norm(velocities, axis=1))
    max_speed = np.max(np.linalg.norm(velocities, axis=1))
    avg_acceleration = np.mean(np.linalg.norm(accelerations, axis=1))
    max_acceleration = np.max(np.linalg.norm(accelerations, axis=1))
    
    # Curvature analysis (smoothness)
    curvature = np.mean(np.linalg.norm(accelerations, axis=1))
    
    # Obstacle clearance analysis
    min_clearance = float('inf')
    avg_clearance = 0.0
    clearance_violations = 0
    
    obs = obstacles.cpu().numpy()
    mask = obstacle_mask.cpu().numpy()
    
    for j, (obstacle, is_valid) in enumerate(zip(obs, mask)):
        if is_valid and obstacle[2] > 0:
            obs_pos = obstacle[:2]
            obs_radius = obstacle[2]
            
            # Distance from all trajectory points to this obstacle
            dists = np.linalg.norm(traj - obs_pos, axis=1)
            clearances = dists - obs_radius
            
            min_obs_clearance = np.min(clearances)
            avg_obs_clearance = np.mean(clearances)
            
            min_clearance = min(min_clearance, min_obs_clearance)
            avg_clearance += avg_obs_clearance
            
            if min_obs_clearance < 0.5:  # Safety threshold
                clearance_violations += 1
    
    if np.sum(mask) > 0:
        avg_clearance /= np.sum(mask)
    
    # Track compliance analysis
    track_outer_x = cfg.track_scale_x
    track_outer_y = cfg.track_scale_y
    track_inner_x = cfg.track_scale_x * cfg.wall_inner_ratio
    track_inner_y = cfg.track_scale_y * cfg.wall_inner_ratio
    
    track_violations = 0
    for point in traj:
        x, y = point
        
        # Check if outside outer boundary
        outer_dist = (x / track_outer_x)**2 + (y / track_outer_y)**2
        if outer_dist > 1.0:
            track_violations += 1
            
        # Check if inside inner boundary
        inner_dist = (x / track_inner_x)**2 + (y / track_inner_y)**2
        if inner_dist < 1.0:
            track_violations += 1
    
    # Success criteria
    collision_free = min_clearance > 0.0
    safe_clearance = min_clearance > 0.5
    on_track = track_violations == 0
    success = collision_free and on_track
    
    return {
        'trajectory_length': trajectory_length,
        'total_distance': total_distance,
        'avg_speed': avg_speed,
        'max_speed': max_speed,
        'avg_acceleration': avg_acceleration,
        'max_acceleration': max_acceleration,
        'curvature': curvature,
        'min_clearance': min_clearance,
        'avg_clearance': avg_clearance,
        'clearance_violations': clearance_violations,
        'track_violations': track_violations,
        'collision_free': collision_free,
        'safe_clearance': safe_clearance,
        'on_track': on_track,
        'success': success
    }


def visualize_scenario_results(scenario_name, scenario_data, trajectories, analyses, save_dir):
    """Create comprehensive visualization for a scenario."""
    
    num_trajs = len(trajectories)
    fig, axes = plt.subplots(1, num_trajs, figsize=(6*num_trajs, 6))
    
    if num_trajs == 1:
        axes = [axes]
    
    # Track parameters
    track_outer_x = cfg.track_scale_x
    track_outer_y = cfg.track_scale_y
    track_inner_x = cfg.track_scale_x * cfg.wall_inner_ratio
    track_inner_y = cfg.track_scale_y * cfg.wall_inner_ratio
    racing_radius_x = track_outer_x * cfg.mid_track_ratio
    racing_radius_y = track_outer_y * cfg.mid_track_ratio
    
    for i in range(num_trajs):
        ax = axes[i]
        
        # Track boundaries
        theta = np.linspace(0, 2*np.pi, 200)
        
        # Outer boundary
        outer_x = track_outer_x * np.cos(theta)
        outer_y = track_outer_y * np.sin(theta)
        ax.plot(outer_x, outer_y, 'k-', linewidth=2, label='Outer Wall')
        
        # Inner boundary
        inner_x = track_inner_x * np.cos(theta)
        inner_y = track_inner_y * np.sin(theta)
        ax.plot(inner_x, inner_y, 'k-', linewidth=2, label='Inner Wall')
        
        # Racing line
        racing_x = racing_radius_x * np.cos(theta)
        racing_y = racing_radius_y * np.sin(theta)
        ax.plot(racing_x, racing_y, 'b--', linewidth=2, alpha=0.6, label='Racing Line')
        
        # Generated trajectory
        traj = trajectories[i].cpu().numpy()
        success_color = 'green' if analyses[i]['success'] else 'red'
        ax.plot(traj[:, 0], traj[:, 1], color=success_color, linewidth=3, 
                label='Generated Path', alpha=0.9, zorder=5)
        
        # Direction arrows
        for j in range(0, len(traj)-15, 40):
            dx = traj[j+10, 0] - traj[j, 0]
            dy = traj[j+10, 1] - traj[j, 1]
            ax.arrow(traj[j, 0], traj[j, 1], dx*0.4, dy*0.4, 
                    head_width=0.8, head_length=0.6, fc=success_color, ec=success_color, alpha=0.7)
        
        # Start/finish
        start = scenario_data['start_states'][i].cpu().numpy()
        goal = scenario_data['goal_states'][i].cpu().numpy()
        ax.plot(start[0], start[1], 'go', markersize=12, label='Start', zorder=10)
        if not np.allclose(start, goal):
            ax.plot(goal[0], goal[1], 'ro', markersize=12, label='Goal', zorder=10)
        
        # Obstacles with safety zones
        obs = scenario_data['obstacles'][i].cpu().numpy()
        mask = scenario_data['obstacle_mask'][i].cpu().numpy()
        
        for j, (obstacle, is_valid) in enumerate(zip(obs, mask)):
            if is_valid and obstacle[2] > 0:
                # Main obstacle
                circle = plt.Circle((obstacle[0], obstacle[1]), obstacle[2], 
                                  color='red', alpha=0.7, zorder=8,
                                  label='Obstacle' if j == 0 else "")
                ax.add_patch(circle)
                
                # Safety zone
                safety_radius = obstacle[2] + 2.5
                safety_circle = plt.Circle((obstacle[0], obstacle[1]), safety_radius, 
                                         color='red', alpha=0.2, fill=False,
                                         linestyle='--', linewidth=1, zorder=7,
                                         label='Safety Zone' if j == 0 else "")
                ax.add_patch(safety_circle)
                
                # Center mark
                ax.plot(obstacle[0], obstacle[1], 'kx', markersize=8, markeredgewidth=2, zorder=9)
        
        # Format plot
        ax.set_xlim(-27, 27)
        ax.set_ylim(-18, 18)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        
        if i == 0:
            ax.legend(fontsize=10, loc='upper right')
        
        # Title and metrics
        analysis = analyses[i]
        success_text = "SUCCESS" if analysis['success'] else "FAILED"
        ax.set_title(f'Trajectory {i+1} - {success_text}\n'
                    f'Clearance: {analysis["min_clearance"]:.2f}m, '
                    f'Smoothness: {analysis["curvature"]:.3f}', fontsize=12)
        
        # Detailed metrics box
        metrics_text = f"""Metrics:
Speed: {analysis['avg_speed']:.2f} avg, {analysis['max_speed']:.2f} max
Distance: {analysis['total_distance']:.1f}m
Violations: {analysis['clearance_violations']} obs, {analysis['track_violations']} track"""
        
        props = dict(boxstyle='round', facecolor='lightblue', alpha=0.8)
        ax.text(0.02, 0.02, metrics_text, transform=ax.transAxes, fontsize=9,
                verticalalignment='bottom', bbox=props, fontfamily='monospace')
    
    plt.suptitle(f'{scenario_name}\n{scenario_data["description"]}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    # Save visualization
    safe_name = scenario_name.lower().replace(' ', '_')
    viz_path = os.path.join(save_dir, f'{safe_name}_results.png')
    plt.savefig(viz_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Scenario visualization saved: {viz_path}")
    return viz_path


def save_results(scenario_name, scenario_data, trajectories, analyses, save_dir):
    """Save complete results to JSON file."""
    
    results = {
        'scenario_name': scenario_name,
        'description': scenario_data['description'],
        'timestamp': datetime.now().isoformat(),
        'trajectories': []
    }
    
    for i, (traj, analysis) in enumerate(zip(trajectories, analyses)):
        traj_data = {
            'trajectory_id': i,
            'trajectory_points': traj.cpu().numpy().tolist(),
            'start_state': scenario_data['start_states'][i].cpu().numpy().tolist(),
            'goal_state': scenario_data['goal_states'][i].cpu().numpy().tolist(),
            'obstacles': scenario_data['obstacles'][i].cpu().numpy().tolist(),
            'analysis': analysis
        }
        results['trajectories'].append(traj_data)
    
    # Save to JSON
    safe_name = scenario_name.lower().replace(' ', '_')
    results_path = os.path.join(save_dir, f'{safe_name}_results.json')
    
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"💾 Results saved: {results_path}")
    return results_path


def main():
    parser = argparse.ArgumentParser(description='Run inference with Potential Based Diffusion Racing Model')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model checkpoint')
    parser.add_argument('--scenario', type=str, choices=['four_corners', 'mixed_walls', 'dense_field', 'slalom', 'all'],
                       default='all', help='Scenario to run')
    parser.add_argument('--save_dir', type=str, default='./results', help='Directory to save results')
    parser.add_argument('--visualize', action='store_true', help='Generate visualizations')
    parser.add_argument('--num_steps', type=int, default=50, help='Number of diffusion steps')
    
    args = parser.parse_args()
    
    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🎯 Running inference on {device}")
    
    # Create results directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Load model
    trainer, checkpoint = load_model(args.model, device)
    
    # Create scenarios
    scenarios = create_racing_scenarios()
    
    # Move scenarios to device
    for scenario_data in scenarios.values():
        for key in ['start_states', 'goal_states', 'obstacles', 'obstacle_mask']:
            scenario_data[key] = scenario_data[key].to(device)
    
    # Select scenarios to run
    if args.scenario == 'all':
        scenarios_to_run = scenarios
    else:
        scenarios_to_run = {args.scenario: scenarios[args.scenario]}
    
    # Run inference
    print(f"\n🏁 Running inference on {len(scenarios_to_run)} scenario(s)...")
    
    all_results = {}
    
    for scenario_name, scenario_data in scenarios_to_run.items():
        print(f"\n📋 Running scenario: {scenario_name}")
        print(f"   {scenario_data['description']}")
        
        # Prepare context
        context = {
            'start_states': scenario_data['start_states'],
            'goal_states': scenario_data['goal_states'],
            'obstacles': scenario_data['obstacles'],
            'obstacle_mask': scenario_data['obstacle_mask']
        }
        
        # Generate trajectories
        num_trajectories = len(scenario_data['start_states'])
        print(f"   Generating {num_trajectories} trajectory(ies)...")
        
        with torch.no_grad():
            trajectories = trainer.sample_with_potential_optimization(
                num_trajectories, context, num_steps=args.num_steps
            )
        
        # Apply post-processing smoothing
        for i in range(num_trajectories):
            traj = trajectories[i]
            # Smoothing iterations
            for _ in range(5):
                traj[1:-1] = 0.2 * traj[:-2] + 0.6 * traj[1:-1] + 0.2 * traj[2:]
            # Enforce constraints
            traj[0] = scenario_data['start_states'][i]
            traj[-1] = scenario_data['goal_states'][i]
            trajectories[i] = traj
        
        # Analyze trajectories
        analyses = []
        for i in range(num_trajectories):
            analysis = analyze_trajectory(
                trajectories[i], 
                scenario_data['obstacles'][i],
                scenario_data['obstacle_mask'][i]
            )
            analyses.append(analysis)
        
        # Print summary
        success_count = sum(1 for a in analyses if a['success'])
        print(f"   Results: {success_count}/{num_trajectories} successful")
        
        for i, analysis in enumerate(analyses):
            status = "✅ SUCCESS" if analysis['success'] else "❌ FAILED"
            print(f"     Trajectory {i}: {status} | "
                 f"Clearance: {analysis['min_clearance']:.2f}m | "
                 f"Smoothness: {analysis['curvature']:.3f}")
        
        # Save results
        if args.visualize:
            visualize_scenario_results(scenario_name, scenario_data, trajectories, analyses, args.save_dir)
        
        save_results(scenario_name, scenario_data, trajectories, analyses, args.save_dir)
        
        all_results[scenario_name] = {
            'trajectories': trajectories,
            'analyses': analyses,
            'success_rate': success_count / num_trajectories
        }
    
    # Final summary
    print(f"\n🎉 Inference complete!")
    print(f"📊 Results saved to: {args.save_dir}")
    
    overall_success = sum(r['success_rate'] for r in all_results.values()) / len(all_results)
    print(f"🏆 Overall success rate: {overall_success:.1%}")
    
    if args.visualize:
        print(f"🖼️ Visualizations generated")


if __name__ == '__main__':
    main()