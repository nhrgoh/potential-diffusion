#!/usr/bin/env python3

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Add paths
sys.path.append('.')
from potential_config import cfg
from potential_diffusion_model import EnergyGuidedDiffusion, ObstacleAwarePotentialNetwork, DiffusionScheduler

def test_diffusion_generation():
    """Test diffusion-based trajectory generation with trained model."""
    
    print("=== Testing Diffusion with Trained Model ===")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Try to load the trained model
    model_path = "./models/potential_diffusion/best_model.pt"
    if Path(model_path).exists():
        print(f"Loading trained model from: {model_path}")
        try:
            checkpoint = torch.load(model_path, map_location=device)
            # Extract model if it's wrapped in trainer state
            if isinstance(checkpoint, dict) and 'model' in checkpoint:
                model_state = checkpoint['model']
            else:
                model_state = checkpoint
                
            # Create model and load weights
            potential_net = ObstacleAwarePotentialNetwork(
                trajectory_length=cfg.trajectory_length,
                state_dim=cfg.state_dim,
                hidden_dim=cfg.hidden_dim,
                num_layers=cfg.num_layers,
                time_embed_dim=cfg.time_embed_dim,
                dropout=cfg.dropout,
                max_obstacles=10
            ).to(device)
            
            potential_net.load_state_dict(model_state)
            print("✅ Loaded trained model weights!")
            
        except Exception as e:
            print(f"⚠️ Could not load trained model: {e}")
            print("Creating untrained model...")
            potential_net = ObstacleAwarePotentialNetwork(
                trajectory_length=cfg.trajectory_length,
                state_dim=cfg.state_dim,
                hidden_dim=cfg.hidden_dim,
                num_layers=cfg.num_layers,
                time_embed_dim=cfg.time_embed_dim,
                dropout=cfg.dropout,
                max_obstacles=10
            ).to(device)
    else:
        print(f"⚠️ No trained model found at {model_path}")
        print("Creating untrained model...")
        potential_net = ObstacleAwarePotentialNetwork(
            trajectory_length=cfg.trajectory_length,
            state_dim=cfg.state_dim,
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            time_embed_dim=cfg.time_embed_dim,
            dropout=cfg.dropout,
            max_obstacles=10
        ).to(device)
    
    scheduler = DiffusionScheduler(
        num_train_timesteps=cfg.num_diffusion_steps,
        beta_start=cfg.beta_start,
        beta_end=cfg.beta_end,
        beta_schedule=cfg.noise_schedule
    ).to(device)
    
    diffusion_model = EnergyGuidedDiffusion(potential_net, scheduler).to(device)
    
    print("✅ Diffusion model created successfully")
    
    # Create realistic test context with obstacles
    batch_size = 2
    context = {
        'obstacles': torch.tensor([
            [[5.0, 2.0, 2.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],  # One obstacle for first sample
            [[-3.0, -2.0, 1.5], [7.0, 1.0, 2.0], [0.0, 0.0, 0.0]]  # Two obstacles for second sample
        ], device=device),
        'obstacle_mask': torch.tensor([
            [True, False, False],   # First sample has 1 obstacle
            [True, True, False]     # Second sample has 2 obstacles
        ], device=device),
        'start_states': torch.tensor([[-15.0, 0.0], [15.0, 5.0]], device=device),
        'goal_states': torch.tensor([[15.0, 0.0], [-15.0, -5.0]], device=device)
    }
    
    print("✅ Context created with obstacles:")
    print(f"Start states: {context['start_states']}")
    print(f"Goal states: {context['goal_states']}")
    print(f"Obstacles: {context['obstacles']}")
    
    # Test energy computation first
    print("\n🔍 Testing energy computation...")
    try:
        # Create a test trajectory from start to goal
        test_traj = torch.zeros(batch_size, cfg.trajectory_length, 2, device=device)
        for b in range(batch_size):
            for t in range(cfg.trajectory_length):
                alpha = t / (cfg.trajectory_length - 1)
                test_traj[b, t] = context['start_states'][b] * (1 - alpha) + context['goal_states'][b] * alpha
        
        test_timestep = torch.tensor([50], device=device).expand(batch_size)
        energy = potential_net(test_traj, test_timestep, context)
        
        if torch.any(torch.isnan(energy)) or torch.any(torch.isinf(energy)):
            print(f"❌ Energy computation returns invalid values: {energy}")
        else:
            print(f"✅ Energy computation works! Values: {energy}")
            
    except Exception as e:
        print(f"❌ Energy computation failed: {e}")
        return False
    
    # Test diffusion sampling
    print("\n🚀 Starting diffusion sampling...")
    try:
        samples = diffusion_model.sample(
            batch_size=batch_size,
            device=device,
            context=context,
            num_inference_steps=20,  # More steps for better quality
            guidance_scale=1.0       # Stronger guidance
        )
        
        print(f"✅ Diffusion sampling successful!")
        print(f"Generated shape: {samples.shape}")
        
        # Detailed analysis
        for i in range(batch_size):
            traj = samples[i].cpu().numpy()
            start = context['start_states'][i].cpu().numpy()
            goal = context['goal_states'][i].cpu().numpy()
            
            start_dist = np.linalg.norm(traj[0] - start)
            goal_dist = np.linalg.norm(traj[-1] - goal)
            
            print(f"Sample {i+1}:")
            print(f"  Range: x=[{traj[:, 0].min():.1f}, {traj[:, 0].max():.1f}], y=[{traj[:, 1].min():.1f}, {traj[:, 1].max():.1f}]")
            print(f"  Start distance: {start_dist:.1f}m, Goal distance: {goal_dist:.1f}m")
        
        # Check trajectory quality
        if torch.all(samples == 0):
            print("❌ ERROR: All samples are zero!")
            return False
        elif torch.any(torch.isnan(samples)):
            print("❌ ERROR: Samples contain NaN values!")
            return False
        else:
            print("✅ Samples look valid!")
            
        # Plot results
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        for i in range(batch_size):
            ax = axes[i]
            
            # Plot generated trajectory
            traj = samples[i].cpu().numpy()
            ax.plot(traj[:, 0], traj[:, 1], 'r-', linewidth=3, label='Diffusion Generated', alpha=0.8)
            ax.scatter(traj[:, 0], traj[:, 1], c='red', s=15, alpha=0.7)
            
            # Plot straight line reference (what we DON'T want)
            start = context['start_states'][i].cpu().numpy()
            goal = context['goal_states'][i].cpu().numpy()
            ax.plot([start[0], goal[0]], [start[1], goal[1]], 'g--', linewidth=1, alpha=0.5, label='Direct Line')
            
            # Plot start and goal
            ax.plot(start[0], start[1], 'go', markersize=12, label='Start')
            ax.plot(goal[0], goal[1], 'ro', markersize=12, label='Goal')
            
            # Plot obstacles
            obstacles = context['obstacles'][i].cpu().numpy()
            mask = context['obstacle_mask'][i].cpu().numpy()
            for j, (obs, valid) in enumerate(zip(obstacles, mask)):
                if valid and obs[2] > 0:  # Valid obstacle
                    circle = plt.Circle((obs[0], obs[1]), obs[2], color='red', alpha=0.5, label='Obstacle' if j == 0 else "")
                    ax.add_patch(circle)
            
            # Add track boundaries
            theta = np.linspace(0, 2*np.pi, 100)
            outer_x = cfg.track_scale_x * np.cos(theta)
            outer_y = cfg.track_scale_y * np.sin(theta)
            inner_x = cfg.track_scale_x * cfg.wall_inner_ratio * np.cos(theta)
            inner_y = cfg.track_scale_y * cfg.wall_inner_ratio * np.sin(theta)
            
            ax.plot(outer_x, outer_y, 'k-', linewidth=2, alpha=0.5, label='Track Boundary')
            ax.plot(inner_x, inner_y, 'k-', linewidth=2, alpha=0.5)
            
            ax.set_xlim(-25, 25)
            ax.set_ylim(-20, 20)
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)
            ax.legend()
            ax.set_title(f'Diffusion Sample {i+1}\nStart→Goal: {start}→{goal}')
        
        plt.tight_layout()
        save_path = 'potential_diffusion/diffusion_with_trained_model.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ Plot saved to: {save_path}")
        plt.show()
        
        return True
        
    except Exception as e:
        print(f"❌ ERROR during diffusion sampling: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_diffusion_generation()
    if success:
        print("\n🎉 DIFFUSION TEST PASSED! The model can generate trajectories!")
    else:
        print("\n💥 DIFFUSION TEST FAILED! Need to debug further.")