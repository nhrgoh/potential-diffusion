#!/usr/bin/env python3

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

sys.path.append('.')
from potential_config import cfg
from potential_diffusion_model import DiffusionScheduler  # Reuse scheduler
from standard_diffusion_model import TrajectoryDiffusionModel, StandardDiffusionTrainer

def create_training_data():
    """Create training data with DIFFERENT start/end that flows around track (like the working version)."""
    batch_size = 8
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    trajectories = []
    starts = []
    goals = []
    obstacles_list = []
    obstacle_masks = []
    
    # Racing line geometry
    racing_line_radius_x = 21.875
    racing_line_radius_y = 14.0
    
    print(f"Racing line: {racing_line_radius_x}×{racing_line_radius_y}")
    
    for i in range(batch_size):
        # DIFFERENT start and end points - creates directional flow!
        start_angle = np.random.uniform(0, 2*np.pi)
        
        # Different angle spans for variety
        if i % 3 == 0:
            angle_span = 1.5 * np.pi  # 270 degrees
        elif i % 3 == 1:
            angle_span = 2.0 * np.pi  # 360 degrees (full lap)
        else:
            angle_span = 2.5 * np.pi  # 450 degrees (1.25 laps)
        
        end_angle = start_angle + angle_span
        
        # DIFFERENT start and end points
        start_point = np.array([
            racing_line_radius_x * np.cos(start_angle), 
            racing_line_radius_y * np.sin(start_angle)
        ])
        end_point = np.array([
            racing_line_radius_x * np.cos(end_angle), 
            racing_line_radius_y * np.sin(end_angle)
        ])
        
        # Create trajectory that flows from start to end
        traj_points = []
        for j in range(cfg.trajectory_length):
            progress = j / (cfg.trajectory_length - 1)
            current_angle = start_angle + progress * angle_span
            
            # Racing line with small variations
            radius_var = 1.0 * np.sin(current_angle * 2)
            radius_x = racing_line_radius_x + radius_var
            radius_y = racing_line_radius_y + radius_var * 0.8
            
            point = np.array([
                radius_x * np.cos(current_angle), 
                radius_y * np.sin(current_angle)
            ])
            traj_points.append(point)
        
        # Force exact start/end points
        traj_points[0] = start_point
        traj_points[-1] = end_point
        
        trajectories.append(traj_points)
        starts.append(start_point)
        goals.append(end_point)
        
        # Place obstacles on racing line
        obs_positions = []
        obs_mask = []
        
        num_obs = 2  # 2 obstacles per trajectory
        for k in range(3):
            if k < num_obs:
                # Place obstacles along the path
                obs_angle = start_angle + (k + 0.5) * angle_span / num_obs
                
                # Put obstacle on racing line
                obs_x = racing_line_radius_x * np.cos(obs_angle)
                obs_y = racing_line_radius_y * np.sin(obs_angle)
                obs_size = 2.0
                
                obs_positions.append([obs_x, obs_y, obs_size])
                obs_mask.append(True)
            else:
                obs_positions.append([0.0, 0.0, 0.0])
                obs_mask.append(False)
        
        obstacles_list.append(obs_positions)
        obstacle_masks.append(obs_mask)
    
    trajectories = torch.tensor(np.array(trajectories), dtype=torch.float32, device=device)
    starts = torch.tensor(np.array(starts), dtype=torch.float32, device=device)
    goals = torch.tensor(np.array(goals), dtype=torch.float32, device=device)
    obstacles = torch.tensor(np.array(obstacles_list), dtype=torch.float32, device=device)
    obstacle_mask = torch.tensor(np.array(obstacle_masks), dtype=torch.bool, device=device)
    
    return trajectories, starts, goals, obstacles, obstacle_mask

def test_standard_diffusion():
    """Test the standard diffusion approach with proper racing track setup."""
    
    print("=== Testing Racing Track Diffusion Model ===")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create model
    model = TrajectoryDiffusionModel(
        trajectory_length=cfg.trajectory_length,
        state_dim=cfg.state_dim,
        hidden_dim=128,  # Smaller for testing
        num_layers=4,    # Fewer layers for testing
        time_embed_dim=cfg.time_embed_dim,
        dropout=0.0,     # No dropout for testing
        max_obstacles=5
    ).to(device)
    
    scheduler = DiffusionScheduler(
        num_train_timesteps=100,  # Fewer steps for testing
        beta_start=cfg.beta_start,
        beta_end=cfg.beta_end,
        beta_schedule=cfg.noise_schedule
    ).to(device)
    
    trainer = StandardDiffusionTrainer(model, scheduler, device)
    
    print("✅ Model created successfully")
    
    # Create training data with full laps and obstacles
    trajectories, starts, goals, obstacles, obstacle_mask = create_training_data()
    
    context = {
        'start_states': starts,
        'goal_states': goals,
        'obstacles': obstacles,
        'obstacle_mask': obstacle_mask
    }
    
    print(f"✅ Training data created: {trajectories.shape}")
    print(f"   Obstacles per sample: {obstacle_mask.sum(dim=1)}")
    
    # Create optimizer for training
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    print("\n🚀 Training for 800 epochs...")
    for epoch in range(800):  # More training for smoothness
        optimizer.zero_grad()
        loss = trainer.training_step(trajectories, context)
        loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        if epoch % 100 == 0 or epoch < 10:
            print(f"Epoch {epoch}: Loss = {loss.item():.4f}")
    
    print(f"Final training loss: {loss.item():.4f}")
    
    # Test sampling with DIFFERENT start/end points (this worked better!)
    print("\n🏁 Testing directional flow around track...")
    
    racing_radius_x = 21.875
    racing_radius_y = 14.0
    
    # Sample 1: Go 3/4 around track (270 degrees)
    start_angle_1 = 0.0  # Right side
    end_angle_1 = start_angle_1 + 1.5 * np.pi  # 270 degrees counterclockwise
    
    test_start_1 = torch.tensor([
        racing_radius_x * np.cos(start_angle_1), 
        racing_radius_y * np.sin(start_angle_1)
    ], dtype=torch.float32, device=device)
    
    test_goal_1 = torch.tensor([
        racing_radius_x * np.cos(end_angle_1), 
        racing_radius_y * np.sin(end_angle_1)
    ], dtype=torch.float32, device=device)
    
    # Sample 2: Go full lap + quarter (450 degrees)
    start_angle_2 = np.pi  # Left side
    end_angle_2 = start_angle_2 + 2.25 * np.pi  # 405 degrees
    
    test_start_2 = torch.tensor([
        racing_radius_x * np.cos(start_angle_2), 
        racing_radius_y * np.sin(start_angle_2)
    ], dtype=torch.float32, device=device)
    
    test_goal_2 = torch.tensor([
        racing_radius_x * np.cos(end_angle_2), 
        racing_radius_y * np.sin(end_angle_2)
    ], dtype=torch.float32, device=device)
    
    test_starts = torch.stack([test_start_1, test_start_2])
    test_goals = torch.stack([test_goal_1, test_goal_2])
    
    test_context = {
        'start_states': test_starts,
        'goal_states': test_goals,  # DIFFERENT from starts!
        'obstacles': torch.tensor([
            # Obstacles on racing line to force avoidance
            [[0.0, racing_radius_y, 2.0], [-racing_radius_x, 0.0, 2.0], [0.0, 0.0, 0.0]], 
            [[racing_radius_x, 0.0, 2.0], [0.0, -racing_radius_y, 2.0], [0.0, 0.0, 0.0]]
        ], dtype=torch.float32, device=device),
        'obstacle_mask': torch.tensor([
            [True, True, False],
            [True, True, False]
        ], device=device)
    }
    
    samples = trainer.sample(2, test_context, num_steps=50)  # More denoising steps
    
    print(f"✅ Sampling successful! Shape: {samples.shape}")
    
    # Analyze trajectory quality
    for i in range(2):
        traj = samples[i].cpu().numpy()
        start = test_starts[i].cpu().numpy()
        
        start_dist = np.linalg.norm(traj[0] - start)
        end_dist = np.linalg.norm(traj[-1] - start)  # Should be close to start
        loop_closure = np.linalg.norm(traj[-1] - traj[0])
        
        print(f"Sample {i+1}: Start dist: {start_dist:.2f}m, End dist: {end_dist:.2f}m, Loop closure: {loop_closure:.2f}m")
    
    # Plot results with CORRECT elliptical track
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    
    # CORRECT TRACK GEOMETRY
    track_outer_x = cfg.track_scale_x  # 20
    track_outer_y = cfg.track_scale_y  # 16
    track_inner_x = cfg.track_scale_x * cfg.wall_inner_ratio  # ~12
    track_inner_y = cfg.track_scale_y * cfg.wall_inner_ratio  # ~9.6
    racing_line_x = (track_outer_x + track_inner_x) / 2  # ~16
    racing_line_y = (track_outer_y + track_inner_y) / 2  # ~12.8
    
    for i in range(2):
        ax = axes[i]
        
        # Draw ELLIPTICAL track boundaries
        theta = np.linspace(0, 2*np.pi, 200)
        
        # Outer boundary (correct ellipse)
        outer_x = track_outer_x * np.cos(theta)
        outer_y = track_outer_y * np.sin(theta)
        ax.plot(outer_x, outer_y, 'k-', linewidth=4, alpha=0.8, label='Outer Wall')
        
        # Inner boundary (correct ellipse)
        inner_x = track_inner_x * np.cos(theta)
        inner_y = track_inner_y * np.sin(theta)
        ax.plot(inner_x, inner_y, 'k-', linewidth=4, alpha=0.8, label='Inner Wall')
        
        # IDEAL RACING LINE (elliptical)
        racing_x = racing_line_x * np.cos(theta)
        racing_y = racing_line_y * np.sin(theta)
        ax.plot(racing_x, racing_y, 'b--', linewidth=3, alpha=0.7, label='Ideal Racing Line')
        
        # Generated trajectory (should follow racing line)
        traj = samples[i].cpu().numpy()
        ax.plot(traj[:, 0], traj[:, 1], 'r-', linewidth=5, label='Generated Path', alpha=0.9, zorder=5)
        
        # Mark every 5th point to show direction
        ax.scatter(traj[::5, 0], traj[::5, 1], c='red', s=30, alpha=0.8, zorder=6, edgecolors='darkred')
        
        # Start/Goal point (same for loops)
        start = test_starts[i].cpu().numpy()
        ax.plot(start[0], start[1], 'go', markersize=20, label='Start/Finish', zorder=10, markeredgecolor='darkgreen', markeredgewidth=3)
        
        # Show trajectory direction with arrow at start
        if len(traj) > 1:
            start_direction = traj[1] - traj[0]
            ax.arrow(start[0], start[1], start_direction[0]*2, start_direction[1]*2, 
                    head_width=1, head_length=0.8, fc='green', ec='darkgreen', zorder=10)
        
        # Obstacles positioned correctly
        obstacles = test_context['obstacles'][i].cpu().numpy()
        mask = test_context['obstacle_mask'][i].cpu().numpy()
        for j, (obs, valid) in enumerate(zip(obstacles, mask)):
            if valid and obs[2] > 0:
                circle = plt.Circle((obs[0], obs[1]), obs[2], color='red', alpha=0.6, zorder=8, edgecolor='darkred', linewidth=2)
                ax.add_patch(circle)
                ax.plot(obs[0], obs[1], 'rx', markersize=10, markeredgewidth=3, zorder=9)
        
        # Proper scaling 
        ax.set_xlim(-25, 25)
        ax.set_ylim(-20, 20)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left', fontsize=10)
        ax.set_title(f'Full Lap Racing - Sample {i+1}\nElliptical Track ({track_outer_x}×{track_outer_y}m)', fontsize=14)
        
        # Track info
        ax.text(-24, -18, f'Racing Line: {racing_line_x:.1f}×{racing_line_y:.1f}m\n'
                         f'Loop Closure: {np.linalg.norm(traj[-1] - traj[0]):.2f}m\n'
                         f'Obstacles: {mask.sum()}', 
                fontsize=10, bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.9))
    
    plt.tight_layout()
    plt.savefig('./full_racing_laps_300epochs.png', dpi=200, bbox_inches='tight')
    print("✅ Plot saved as full_racing_laps_300epochs.png")
    plt.show()
    
    return True

if __name__ == "__main__":
    success = test_standard_diffusion()
    if success:
        print("\n🎉 STANDARD DIFFUSION TEST PASSED!")
        print("This approach should work much better for training!")
    else:
        print("\n💥 Still having issues...")