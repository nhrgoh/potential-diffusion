#!/usr/bin/env python3
"""
Full Training Script for Potential Based Diffusion Racing Model

This script provides comprehensive training with visualization, checkpointing,
evaluation, and progress tracking.

Usage:
    python train_potential_diffusion.py --epochs 2000 --batch_size 16 --lr 2e-4

Features:
- Complete training pipeline with evaluation
- Training data visualization and export
- Comprehensive progress tracking
- Model checkpointing and best model saving
- Periodic evaluation with metrics
"""

import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import pickle
import argparse
import os
import json
from datetime import datetime
from tqdm import tqdm

from potential_based_diffusion import (
    PotentialBasedDiffusionModel, 
    PotentialScheduler, 
    PotentialBasedTrainer,
    create_potential_training_data
)
from config import cfg


def visualize_training_data(trajectories, starts, goals, obstacles, obstacle_mask, save_dir):
    """Visualize a batch of generated training data."""
    
    # Select 4 samples to visualize
    num_samples = min(4, trajectories.shape[0])
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    # Track parameters
    track_outer_x = cfg.track_scale_x
    track_outer_y = cfg.track_scale_y
    track_inner_x = cfg.track_scale_x * cfg.wall_inner_ratio
    track_inner_y = cfg.track_scale_y * cfg.wall_inner_ratio
    racing_radius_x = track_outer_x * cfg.mid_track_ratio
    racing_radius_y = track_outer_y * cfg.mid_track_ratio
    
    for i in range(num_samples):
        ax = axes[i]
        
        # Track boundaries
        theta = np.linspace(0, 2*np.pi, 200)
        
        # Outer boundary
        outer_x = track_outer_x * np.cos(theta)
        outer_y = track_outer_y * np.sin(theta)
        ax.plot(outer_x, outer_y, 'k-', linewidth=2, label='Track Bounds')
        
        # Inner boundary
        inner_x = track_inner_x * np.cos(theta)
        inner_y = track_inner_y * np.sin(theta)
        ax.plot(inner_x, inner_y, 'k-', linewidth=2)
        
        # Racing line reference
        racing_x = racing_radius_x * np.cos(theta)
        racing_y = racing_radius_y * np.sin(theta)
        ax.plot(racing_x, racing_y, 'b--', linewidth=1, alpha=0.5, label='Racing Line')
        
        # Training trajectory
        traj = trajectories[i].cpu().numpy()
        ax.plot(traj[:, 0], traj[:, 1], 'g-', linewidth=2, alpha=0.8, label='Training Path')
        
        # Start/goal
        start = starts[i].cpu().numpy()
        goal = goals[i].cpu().numpy()
        ax.plot(start[0], start[1], 'go', markersize=8, label='Start', zorder=10)
        ax.plot(goal[0], goal[1], 'ro', markersize=8, label='Goal', zorder=10)
        
        # Obstacles
        obs = obstacles[i].cpu().numpy()
        mask = obstacle_mask[i].cpu().numpy()
        
        for j, (obstacle, is_valid) in enumerate(zip(obs, mask)):
            if is_valid and obstacle[2] > 0:
                circle = plt.Circle((obstacle[0], obstacle[1]), obstacle[2], 
                                  color='orange', alpha=0.7, zorder=8,
                                  label='Obstacle' if j == 0 else "")
                ax.add_patch(circle)
                ax.plot(obstacle[0], obstacle[1], 'kx', markersize=4, markeredgewidth=1.5)
        
        # Formatting
        ax.set_xlim(-27, 27)
        ax.set_ylim(-18, 18)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_title(f'Training Sample {i+1}')
        
        if i == 0:
            ax.legend(fontsize=8)
    
    plt.suptitle('Generated Training Data Samples', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    # Save visualization
    viz_path = os.path.join(save_dir, 'training_data_samples.png')
    plt.savefig(viz_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Training data visualization saved: {viz_path}")
    return viz_path


def save_training_data(trajectories, starts, goals, obstacles, obstacle_mask, save_dir, epoch):
    """Save training data as pickle files."""
    
    data = {
        'trajectories': trajectories.cpu().numpy(),
        'starts': starts.cpu().numpy(), 
        'goals': goals.cpu().numpy(),
        'obstacles': obstacles.cpu().numpy(),
        'obstacle_mask': obstacle_mask.cpu().numpy(),
        'epoch': epoch,
        'timestamp': datetime.now().isoformat()
    }
    
    data_path = os.path.join(save_dir, f'training_data_epoch_{epoch:04d}.pkl')
    with open(data_path, 'wb') as f:
        pickle.dump(data, f)
    
    print(f"💾 Training data saved: {data_path}")
    return data_path


def plot_comprehensive_training_progress(losses, eval_metrics, save_dir):
    """Create comprehensive training progress visualization."""
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Training loss
    axes[0, 0].plot(losses, 'b-', alpha=0.7)
    # Add smoothed line
    if len(losses) > 10:
        window = min(50, len(losses) // 10)
        smoothed = np.convolve(losses, np.ones(window)/window, mode='valid')
        axes[0, 0].plot(range(window-1, len(losses)), smoothed, 'r-', linewidth=2, label='Smoothed')
        axes[0, 0].legend()
    
    axes[0, 0].set_title('Training Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('MSE Loss')
    axes[0, 0].set_yscale('log')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Success rate over time
    if eval_metrics:
        eval_epochs = [m['epoch'] for m in eval_metrics]
        success_rates = [m['success_rate'] for m in eval_metrics]
        
        axes[0, 1].plot(eval_epochs, success_rates, 'g-o', markersize=4)
        axes[0, 1].set_title('Success Rate')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Success Rate')
        axes[0, 1].set_ylim(0, 1)
        axes[0, 1].grid(True, alpha=0.3)
        
        # Average smoothness
        smoothness = [m['avg_smoothness'] for m in eval_metrics]
        axes[0, 2].plot(eval_epochs, smoothness, 'm-o', markersize=4)
        axes[0, 2].set_title('Average Smoothness')
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('Curvature')
        axes[0, 2].grid(True, alpha=0.3)
        
        # Average clearance
        clearance = [m['avg_clearance'] for m in eval_metrics]
        axes[1, 0].plot(eval_epochs, clearance, 'c-o', markersize=4)
        axes[1, 0].set_title('Average Obstacle Clearance')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Clearance (m)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Training efficiency
        if len(losses) > 100:
            # Loss improvement rate
            loss_windows = [np.mean(losses[max(0, i-99):i+1]) for i in range(99, len(losses))]
            improvement_rate = [-((loss_windows[i] - loss_windows[max(0, i-20)]) / 20) 
                              for i in range(20, len(loss_windows))]
            
            axes[1, 1].plot(range(119, len(losses)), improvement_rate, 'orange', alpha=0.7)
            axes[1, 1].set_title('Training Efficiency (Loss Improvement Rate)')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Loss Decrease per Epoch')
            axes[1, 1].grid(True, alpha=0.3)
        
        # Performance summary
        latest_metrics = eval_metrics[-1] if eval_metrics else {}
        final_loss = losses[-1] if losses else 0
        
        summary_text = f"""
        Training Summary:
        
        Final Loss: {final_loss:.6f}
        Best Success Rate: {max(success_rates):.1%}
        Latest Success Rate: {latest_metrics.get('success_rate', 0):.1%}
        
        Latest Smoothness: {latest_metrics.get('avg_smoothness', 0):.3f}
        Latest Clearance: {latest_metrics.get('avg_clearance', 0):.2f}m
        
        Total Epochs: {len(losses)}
        """
        
        axes[1, 2].text(0.05, 0.95, summary_text, transform=axes[1, 2].transAxes,
                        fontsize=10, verticalalignment='top', fontfamily='monospace',
                        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        axes[1, 2].set_xlim(0, 1)
        axes[1, 2].set_ylim(0, 1)
        axes[1, 2].axis('off')
        axes[1, 2].set_title('Training Summary')
    
    plt.suptitle('Potential Diffusion Training Progress', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    progress_path = os.path.join(save_dir, 'comprehensive_training_progress.png')
    plt.savefig(progress_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"📈 Comprehensive training progress saved: {progress_path}")
    return progress_path


def evaluate_model(trainer, device, epoch):
    """Evaluate model and return metrics."""
    
    trainer.model.eval()
    
    # Simple test scenario
    racing_radius_x = 21.875
    racing_radius_y = 14.0
    track_width = racing_radius_x - (racing_radius_x * 0.75)
    obs_small = track_width * 0.30
    obs_large = track_width * 0.45
    
    test_starts = torch.tensor([
        [racing_radius_x, 0.0],      # Right start
        [0.0, racing_radius_y]       # Top start  
    ], dtype=torch.float32, device=device)
    
    test_goals = test_starts.clone()  # Full loops
    
    # Test obstacles
    test_obstacles = torch.tensor([
        [[racing_radius_x*0.6, racing_radius_y*0.75, obs_small],
         [-racing_radius_x*0.85, racing_radius_y*0.4, obs_large], 
         [0.0, 0.0, 0.0]],
        [[-racing_radius_x*0.75, racing_radius_y*0.5, obs_large],
         [racing_radius_x*0.8, -racing_radius_y*0.6, obs_small],
         [0.0, 0.0, 0.0]]
    ], dtype=torch.float32, device=device)
    
    test_mask = torch.tensor([
        [True, True, False],
        [True, True, False]
    ], device=device)
    
    test_context = {
        'start_states': test_starts,
        'goal_states': test_goals,
        'obstacles': test_obstacles, 
        'obstacle_mask': test_mask
    }
    
    # Generate trajectories
    with torch.no_grad():
        trajectories = trainer.sample_with_potential_optimization(2, test_context, num_steps=30)
    
    # Compute metrics
    metrics = {'epoch': epoch}
    
    smoothness_vals = []
    clearance_vals = []
    successes = 0
    
    for i in range(2):
        traj = trajectories[i].cpu().numpy()
        
        # Smoothness
        vel = traj[1:] - traj[:-1]
        acc = vel[1:] - vel[:-1]
        smoothness = np.mean(np.linalg.norm(acc, axis=1))
        smoothness_vals.append(smoothness)
        
        # Obstacle clearance
        min_clearance = float('inf')
        for j in range(2):
            if test_mask[i, j]:
                obs_pos = test_obstacles[i, j, :2].cpu().numpy()
                obs_radius = test_obstacles[i, j, 2].cpu().item()
                
                dists = np.linalg.norm(traj - obs_pos, axis=1)
                clearance = np.min(dists) - obs_radius
                min_clearance = min(min_clearance, clearance)
        
        clearance_vals.append(min_clearance)
        
        # Success check
        if min_clearance > 0.5:  # Safe clearance
            successes += 1
    
    metrics.update({
        'success_rate': successes / 2.0,
        'avg_smoothness': np.mean(smoothness_vals),
        'avg_clearance': np.mean(clearance_vals)
    })
    
    return metrics


def save_checkpoint(model, optimizer, epoch, loss, metrics, save_dir):
    """Save comprehensive model checkpoint."""
    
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
        'timestamp': datetime.now().isoformat()
    }
    
    # Save regular checkpoint
    checkpoint_path = os.path.join(save_dir, f'checkpoint_epoch_{epoch:04d}.pt')
    torch.save(checkpoint, checkpoint_path)
    
    # Save latest checkpoint
    latest_path = os.path.join(save_dir, 'latest_checkpoint.pt')
    torch.save(checkpoint, latest_path)
    
    print(f"💾 Checkpoint saved: {checkpoint_path}")
    return checkpoint_path


def main():
    parser = argparse.ArgumentParser(description='Train Potential Based Diffusion Racing Model')
    parser.add_argument('--epochs', type=int, default=2000, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--lr', type=float, default=2e-4, help='Learning rate')
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help='Directory to save checkpoints')
    parser.add_argument('--eval_interval', type=int, default=200, help='Evaluation interval')
    parser.add_argument('--checkpoint_interval', type=int, default=500, help='Checkpoint save interval')
    parser.add_argument('--data_save_interval', type=int, default=1000, help='Training data save interval')
    
    args = parser.parse_args()
    
    # Setup device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🚀 Starting training on {device}")
    
    # Create directories
    os.makedirs(args.save_dir, exist_ok=True)
    data_dir = os.path.join(args.save_dir, 'training_data')
    os.makedirs(data_dir, exist_ok=True)
    
    # Create model using working pattern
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
    
    # Training loop
    losses = []
    eval_metrics = []
    best_success_rate = 0.0
    
    print(f"\n🏁 Starting training for {args.epochs} epochs...")
    
    # Visualize initial training data
    print("\n📊 Generating sample training data...")
    sample_trajectories, sample_starts, sample_goals, sample_obstacles, sample_mask = create_potential_training_data(
        batch_size=args.batch_size, device=device
    )
    visualize_training_data(sample_trajectories, sample_starts, sample_goals, 
                          sample_obstacles, sample_mask, args.save_dir)
    
    for epoch in tqdm(range(args.epochs), desc="Training"):
        # Generate training data
        trajectories, starts, goals, obstacles, obstacle_mask = create_potential_training_data(
            batch_size=args.batch_size, device=device
        )
        
        context = {
            'start_states': starts,
            'goal_states': goals, 
            'obstacles': obstacles,
            'obstacle_mask': obstacle_mask
        }
        
        # Training step
        trainer.model.train()
        optimizer.zero_grad()
        loss = trainer.train_step(trajectories, context)
        loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(trainer.model.parameters(), 1.0)
        optimizer.step()
        
        losses.append(loss.item())
        
        # Print progress
        if epoch % 200 == 0:
            print(f"Epoch {epoch:4d}: Loss = {loss.item():.6f}")
        
        # Evaluate periodically
        if epoch % args.eval_interval == 0 and epoch > 0:
            print(f"\n🔍 Evaluating at epoch {epoch}...")
            metrics = evaluate_model(trainer, device, epoch)
            eval_metrics.append(metrics)
            
            print(f"Success Rate: {metrics['success_rate']:.1%}")
            print(f"Avg Smoothness: {metrics['avg_smoothness']:.3f}")
            print(f"Avg Clearance: {metrics['avg_clearance']:.2f}m")
            
            # Update comprehensive progress plot
            plot_comprehensive_training_progress(losses, eval_metrics, args.save_dir)
            
            # Save best model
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
        
        # Save checkpoints periodically
        if epoch % args.checkpoint_interval == 0 and epoch > 0:
            latest_metrics = eval_metrics[-1] if eval_metrics else {}
            save_checkpoint(model, optimizer, epoch, loss.item(), latest_metrics, args.save_dir)
        
        # Save training data periodically
        if epoch % args.data_save_interval == 0 and epoch > 0:
            save_training_data(trajectories, starts, goals, obstacles, obstacle_mask, data_dir, epoch)
    
    # Final saves
    print(f"\n🎉 Training complete!")
    
    # Final checkpoint
    final_metrics = eval_metrics[-1] if eval_metrics else {}
    save_checkpoint(model, optimizer, args.epochs, losses[-1], final_metrics, args.save_dir)
    
    # Final progress plot
    plot_comprehensive_training_progress(losses, eval_metrics, args.save_dir)
    
    # Save final trained model (simplified)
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