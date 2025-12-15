#!/usr/bin/env python3
"""
Training Script for Potential Based Diffusion Racing Model
"""

# Fix OpenMP library conflict on Windows (PyTorch + NumPy)
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
# Disable efficient attention to allow double backward pass
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import pickle
import argparse
from datetime import datetime
from tqdm import tqdm

from potential_based_diffusion import (
    PotentialBasedDiffusionModel, 
    PotentialScheduler, 
    PotentialBasedTrainer,
    create_potential_training_data,
    generate_valid_obstacles,
    apply_obstacle_avoidance
)
from config import cfg


def visualize_training_data(trajectories, starts, goals, obstacles, obstacle_mask, save_dir):
    """Visualize a batch of generated training data."""
    
    num_samples = min(4, trajectories.shape[0])
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    theta = np.linspace(0, 2*np.pi, 200)
    
    for i in range(num_samples):
        ax = axes[i]
        
        # Track boundaries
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
        
        # Training trajectory
        traj = trajectories[i].cpu().numpy()
        ax.plot(traj[:, 0], traj[:, 1], 'g-', linewidth=2, alpha=0.8, label='Training Path')
        
        # Start/goal
        start = starts[i].cpu().numpy()
        goal = goals[i].cpu().numpy()
        ax.plot(start[0], start[1], 'go', markersize=8, label='Start', zorder=10)
        ax.plot(goal[0], goal[1], 'ro', markersize=8, label='Goal', zorder=10)
        
        # Obstacles (ellipses with orientation)
        obs = obstacles[i].cpu().numpy()
        mask = obstacle_mask[i].cpu().numpy()

        for j, (obstacle, is_valid) in enumerate(zip(obs, mask)):
            if is_valid and (obstacle[2] > 0 or obstacle[3] > 0):
                obs_x, obs_y = obstacle[0], obstacle[1]
                obs_major, obs_minor = obstacle[2], obstacle[3]
                obs_orientation = obstacle[4] if len(obstacle) > 4 else 0.0

                # Convert orientation from radians to degrees for matplotlib
                angle_deg = np.degrees(obs_orientation)

                # Draw ellipse (width=2*major, height=2*minor)
                from matplotlib.patches import Ellipse
                ellipse = Ellipse((obs_x, obs_y), 2*obs_major, 2*obs_minor, angle=angle_deg,
                                  color='orange', alpha=0.7, zorder=8,
                                  label='Obstacle' if j == 0 else "")
                ax.add_patch(ellipse)

                # Safety ellipse
                safety_major = obs_major + cfg.obstacle_safety_margin
                safety_minor = obs_minor + cfg.obstacle_safety_margin
                safety_ellipse = Ellipse((obs_x, obs_y), 2*safety_major, 2*safety_minor, angle=angle_deg,
                                         color='orange', alpha=0.2, fill=False,
                                         linestyle='--', linewidth=1, zorder=7)
                ax.add_patch(safety_ellipse)

                ax.plot(obs_x, obs_y, 'kx', markersize=4, markeredgewidth=1.5)
        
        ax.set_xlim(-27, 27)
        ax.set_ylim(-18, 18)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_title(f'Training Sample {i+1}')
        
        if i == 0:
            ax.legend(fontsize=8)
    
    plt.suptitle('Generated Training Data Samples', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    viz_path = os.path.join(save_dir, 'training_data_samples.png')
    plt.savefig(viz_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Training data visualization saved: {viz_path}")
    return viz_path


def save_checkpoint(model, optimizer, epoch, loss, metrics, save_dir):
    """Save model checkpoint."""
    
    os.makedirs(save_dir, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'metrics': metrics,
        'model_config': {
            'trajectory_length': cfg.trajectory_length,
            'state_dim': cfg.state_dim,
            'hidden_dim': 128,
            'num_layers': 4
        },
        'training_config': {
            'obstacle_safety_margin': cfg.obstacle_safety_margin,
            'obstacle_blend_factor': cfg.obstacle_blend_factor,
            'inference_safety_margin': cfg.inference_safety_margin,
            'inference_blend_factor': cfg.inference_blend_factor,
            'obstacle_shape': cfg.obstacle_shape,
            'obstacle_major_axis': cfg.obstacle_major_axis,
            'obstacle_minor_axis': cfg.obstacle_minor_axis,
        },
        'timestamp': datetime.now().isoformat()
    }
    
    checkpoint_path = os.path.join(save_dir, f'checkpoint_epoch_{epoch:04d}.pt')
    torch.save(checkpoint, checkpoint_path)
    
    latest_path = os.path.join(save_dir, 'latest_checkpoint.pt')
    torch.save(checkpoint, latest_path)
    
    print(f"💾 Checkpoint saved: {checkpoint_path}")
    return checkpoint_path



# def evaluate_model(model, device, epoch):
#     """Simple evaluation."""
    
#     model.eval()
    
#     # Generate test obstacles using same method as training
#     from potential_based_diffusion import generate_valid_obstacles
    
#     obs_positions, obs_mask = generate_valid_obstacles(2, cfg.obstacle_safety_margin)
    
#     # Create test trajectory
#     racing_radius_x = cfg.racing_radius_x
#     racing_radius_y = cfg.racing_radius_y
    
#     test_angles = np.linspace(0, 2*np.pi, 100)
#     test_traj = []
#     for angle in test_angles:
#         radius_var = 0.7 * np.sin(angle * 2.5) + 0.3 * np.cos(angle * 4)
#         x = (racing_radius_x + radius_var) * np.cos(angle)
#         y = (racing_radius_y + radius_var * 0.8) * np.sin(angle)
#         test_traj.append([x, y])
    
#     test_traj = np.array(test_traj)
    
#     # Apply avoidance
#     test_traj = apply_obstacle_avoidance(
#         test_traj, obs_positions, obs_mask,
#         cfg.obstacle_safety_margin, cfg.obstacle_blend_factor
#     )
    
#     # Smoothing
#     for _ in range(3):
#         test_traj[1:-1] = 0.25 * test_traj[:-2] + 0.5 * test_traj[1:-1] + 0.25 * test_traj[2:]
    
#     # Compute metrics
#     velocities = test_traj[1:] - test_traj[:-1]
#     accelerations = velocities[1:] - velocities[:-1]
#     avg_smoothness = np.mean(np.linalg.norm(accelerations, axis=1)) if accelerations.size > 0 else 0.0
    
#     min_clearance = float('inf')
#     for obs, is_valid in zip(obs_positions, obs_mask):
#         if is_valid and obs[2] > 0:
#             distances = np.sqrt((test_traj[:, 0] - obs[0])**2 + (test_traj[:, 1] - obs[1])**2)
#             clearance = np.min(distances) - obs[2]
#             min_clearance = min(min_clearance, clearance)
    
#     if min_clearance == float('inf'):
#         min_clearance = 10.0
    
#     collision_free = min_clearance > 0.0
#     success_rate = 1.0 if min_clearance > 0.5 else (0.7 if collision_free else 0.0)
    
#     metrics = {
#         'epoch': epoch,
#         'success_rate': success_rate,
#         'avg_smoothness': avg_smoothness,
#         'avg_clearance': max(0.0, min_clearance),
#         'collision_free': collision_free,
#     }
    
#     return metrics

def evaluate_model(model, device, epoch, trainer=None):
    """
    Evaluate by actually sampling from the model.
    Note: Requires 'trainer' to be passed in.
    Note: Cannot use torch.no_grad() because sampling uses autograd for energy optimization.
    """
    model.eval()

    # 1. Create a Test Scenario with ellipse parameters
    obs_positions, obs_mask = generate_valid_obstacles(
        2, cfg.obstacle_safety_margin,
        major_axis=cfg.obstacle_major_axis,
        minor_axis=cfg.obstacle_minor_axis
    )

    # Prepare batch of size 1
    start = torch.tensor([[cfg.racing_radius_x, 0.0]], dtype=torch.float32, device=device)
    goal = torch.tensor([[cfg.racing_radius_x, 0.0]], dtype=torch.float32, device=device)

    obs_tensor = torch.tensor([obs_positions], dtype=torch.float32, device=device)
    mask_tensor = torch.tensor([obs_mask], dtype=torch.bool, device=device)

    context = {
        'start_states': start,
        'goal_states': goal,
        'obstacles': obs_tensor,
        'obstacle_mask': mask_tensor
    }

    # 2. RUN SAMPLING
    # Note: Do NOT use torch.no_grad() here - the sampler needs gradients for energy optimization
    if trainer is None:
        scheduler = PotentialScheduler(num_timesteps=100)
        trainer_temp = PotentialBasedTrainer(model, scheduler, device)
        sampled_traj = trainer_temp.sample_with_potential_optimization(1, context, num_steps=50)
    else:
        sampled_traj = trainer.sample_with_potential_optimization(1, context, num_steps=50)

    test_traj = sampled_traj[0].detach().cpu().numpy()

    # 3. Compute Metrics using ellipse clearance
    from potential_based_diffusion import compute_ellipse_clearance

    velocities = test_traj[1:] - test_traj[:-1]
    accelerations = velocities[1:] - velocities[:-1]
    avg_smoothness = np.mean(np.linalg.norm(accelerations, axis=1)) if accelerations.size > 0 else 0.0

    min_clearance = float('inf')
    for obs, is_valid in zip(obs_positions, obs_mask):
        if is_valid and (obs[2] > 0 or obs[3] > 0):
            # Use ellipse clearance calculation
            obs_x, obs_y = obs[0], obs[1]
            obs_major, obs_minor = obs[2], obs[3]
            obs_orientation = obs[4] if len(obs) > 4 else 0.0

            clearance = compute_ellipse_clearance(
                test_traj, obs_x, obs_y, obs_major, obs_minor, obs_orientation
            )
            min_clearance = min(min_clearance, clearance)

    if min_clearance == float('inf'):
        min_clearance = 10.0

    collision_free = min_clearance > 0.0
    success_rate = 1.0 if min_clearance > 0.1 else 0.0

    metrics = {
        'epoch': epoch,
        'success_rate': success_rate,
        'avg_smoothness': avg_smoothness,
        'avg_clearance': max(0.0, min_clearance),
        'collision_free': collision_free,
    }

    return metrics

def main():
    parser = argparse.ArgumentParser(description='Train Potential Based Diffusion Racing Model')
    parser.add_argument('--epochs', type=int, default=2000, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--lr', type=float, default=2e-4, help='Learning rate')
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help='Directory to save checkpoints')
    parser.add_argument('--eval_interval', type=int, default=200, help='Evaluation interval')
    parser.add_argument('--checkpoint_interval', type=int, default=500, help='Checkpoint save interval')
    parser.add_argument('--safety_margin', type=float, default=None, help='Override safety margin')
    parser.add_argument('--blend_factor', type=float, default=None, help='Override blend factor')
    parser.add_argument('--major_axis', type=float, default=1.0,
                       help='Major axis of elliptical obstacles (along track tangent). Use same value as minor_axis for circles.')
    parser.add_argument('--minor_axis', type=float, default=1.0,
                       help='Minor axis of elliptical obstacles (along radial direction). Use same value as major_axis for circles.')
    parser.add_argument('--num_obstacles', type=int, default=None,
                       help='Number of obstacles to use in training data. If not specified, uses range (1, 3) for varied training.')

    args = parser.parse_args()
    
    if args.safety_margin is not None:
        cfg.obstacle_safety_margin = args.safety_margin
        cfg.inference_safety_margin = args.safety_margin
        print(f"Using safety margin: {args.safety_margin}")

    if args.blend_factor is not None:
        cfg.obstacle_blend_factor = args.blend_factor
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
        num_obstacles_range = (args.num_obstacles, args.num_obstacles)
        print(f"Using fixed number of obstacles: {args.num_obstacles}")
    else:
        num_obstacles_range = (1, 3)
        print(f"Using variable number of obstacles: range {num_obstacles_range}")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Starting training on {device}")
    print(f"Config: safety_margin={cfg.obstacle_safety_margin}, blend_factor={cfg.obstacle_blend_factor}")
    print(f"Obstacle shape: {cfg.obstacle_shape} (major={cfg.obstacle_major_axis}, minor={cfg.obstacle_minor_axis})")
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    model = PotentialBasedDiffusionModel(
        trajectory_length=cfg.trajectory_length,
        state_dim=cfg.state_dim,
        hidden_dim=128,
        num_layers=4
    ).to(device)
    
    scheduler = PotentialScheduler(num_timesteps=100)
    trainer = PotentialBasedTrainer(model, scheduler, device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    
    print(f"✅ Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    losses = []
    eval_metrics = []
    best_success_rate = 0.0
    
    print(f"\nStarting training for {args.epochs} epochs...")

    # Visualize initial training data
    print("\nGenerating sample training data...")
    sample_data = create_potential_training_data(
        batch_size=args.batch_size, device=device,
        num_obstacles_range=num_obstacles_range,
        major_axis=args.major_axis, minor_axis=args.minor_axis
    )
    visualize_training_data(*sample_data, args.save_dir)

    for epoch in tqdm(range(args.epochs), desc="Training"):
        trajectories, starts, goals, obstacles, obstacle_mask = create_potential_training_data(
            batch_size=args.batch_size, device=device,
            num_obstacles_range=num_obstacles_range,
            major_axis=args.major_axis, minor_axis=args.minor_axis
        )
        
        context = {
            'start_states': starts,
            'goal_states': goals, 
            'obstacles': obstacles,
            'obstacle_mask': obstacle_mask
        }
        
        trainer.model.train()
        optimizer.zero_grad()
        loss = trainer.train_step(trajectories, context)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(trainer.model.parameters(), 1.0)
        optimizer.step()
        
        losses.append(loss.item())
        
        if epoch % 200 == 0:
            print(f"Epoch {epoch:4d}: Loss = {loss.item():.6f}")
        
        if epoch % args.eval_interval == 0 and epoch > 0:
            print(f"\n🔍 Evaluating at epoch {epoch}...")
            
            try:
                metrics = evaluate_model(model, device, epoch, trainer)
                print(f"Success Rate: {metrics['success_rate']:.1%}")
                print(f"Clearance: {metrics['avg_clearance']:.2f}m")
                print(f"Smoothness: {metrics['avg_smoothness']:.3f}")
                
                eval_metrics.append(metrics)
                
                if metrics['success_rate'] > best_success_rate:
                    best_success_rate = metrics['success_rate']
                    best_path = os.path.join(args.save_dir, 'best_model.pt')
                    torch.save({
                        'model_state_dict': model.state_dict(),
                        'model_config': {
                            'trajectory_length': cfg.trajectory_length,
                            'state_dim': cfg.state_dim,
                            'hidden_dim': 128,
                            'num_layers': 4
                        },
                        'metrics': metrics,
                        'epoch': epoch
                    }, best_path)
                    print(f"🏆 New best model saved: {best_path}")
                    
            except Exception as e:
                print(f"⚠️ Evaluation failed: {e}")
        
        if epoch % args.checkpoint_interval == 0 and epoch > 0:
            latest_metrics = eval_metrics[-1] if eval_metrics else {}
            save_checkpoint(model, optimizer, epoch, loss.item(), latest_metrics, args.save_dir)
    
    print(f"\n🎉 Training complete!")
    
    final_metrics = eval_metrics[-1] if eval_metrics else {}
    save_checkpoint(model, optimizer, args.epochs, losses[-1], final_metrics, args.save_dir)
    
    model_path = os.path.join(args.save_dir, 'trained_model.pt')
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': {
            'trajectory_length': cfg.trajectory_length,
            'state_dim': cfg.state_dim,
            'hidden_dim': 128,
            'num_layers': 4
        },
        'final_loss': losses[-1],
        'epoch': args.epochs,
        'eval_metrics': eval_metrics
    }, model_path)
    
    print(f"💾 Final model saved: {model_path}")
    print(f"📈 Final loss: {losses[-1]:.6f}")
    print(f"🏆 Best success rate: {best_success_rate:.1%}")


if __name__ == '__main__':
    main()