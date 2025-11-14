import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pickle
import os
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
import matplotlib.pyplot as plt
from tqdm import tqdm
import wandb
import argparse

from potential_config import cfg
from potential_diffusion_model import (
    ObstacleAwarePotentialNetwork, DiffusionScheduler, EnergyGuidedDiffusion
)
from improved_data_generation import TrajectoryScenario, Obstacle

class PotentialTrajectoryDataset(Dataset):
    """Dataset for potential-based diffusion training."""
    
    def __init__(self, scenarios: List[TrajectoryScenario], augment: bool = True):
        self.scenarios = scenarios
        self.augment = augment
        
    def __len__(self):
        return len(self.scenarios)
    
    def _augment_scenario(self, scenario: TrajectoryScenario) -> TrajectoryScenario:
        """Apply data augmentation to scenario."""
        if not self.augment:
            return scenario
            
        # Random rotation augmentation
        angle = np.random.uniform(-np.pi/6, np.pi/6)  # ±30 degrees
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rotation_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        
        # Rotate trajectory
        trajectory = scenario.trajectory @ rotation_matrix.T
        start_state = scenario.start_state @ rotation_matrix.T  
        goal_state = scenario.goal_state @ rotation_matrix.T
        
        # Rotate obstacles
        obstacles = []
        for obs in scenario.obstacles:
            pos = np.array([obs.x, obs.y]) @ rotation_matrix.T
            obstacles.append(Obstacle(pos[0], pos[1], obs.radius, obs.type))
        
        # Rotate track boundaries
        track_bounds = {}
        for key, boundary in scenario.track_bounds.items():
            track_bounds[key] = boundary @ rotation_matrix.T
            
        return TrajectoryScenario(
            trajectory=trajectory,
            start_state=start_state,
            goal_state=goal_state,
            obstacles=obstacles,
            track_bounds=track_bounds,
            success=scenario.success,
            path_length=scenario.path_length,
            collision_free=scenario.collision_free,
            scenario_type=scenario.scenario_type  # Added missing field
        )
    
    def _encode_obstacles(self, obstacles: List[Obstacle]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode obstacles as tensor with padding."""
        max_obstacles = 10  # Fixed max for batching
        
        # Create obstacle tensor (x, y, radius)
        obs_tensor = torch.zeros(max_obstacles, 3)
        mask = torch.zeros(max_obstacles, dtype=torch.bool)
        
        for i, obs in enumerate(obstacles[:max_obstacles]):
            obs_tensor[i] = torch.tensor([obs.x, obs.y, obs.radius])
            mask[i] = True
            
        return obs_tensor, mask
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        scenario = self.scenarios[idx]
        scenario = self._augment_scenario(scenario)
        
        # Convert to tensors
        trajectory = torch.tensor(scenario.trajectory, dtype=torch.float32)
        start_state = torch.tensor(scenario.start_state, dtype=torch.float32)
        goal_state = torch.tensor(scenario.goal_state, dtype=torch.float32)
        
        # Encode obstacles
        obstacles, obstacle_mask = self._encode_obstacles(scenario.obstacles)
        
        return {
            'trajectory': trajectory,
            'start_state': start_state,
            'goal_state': goal_state,
            'obstacles': obstacles,
            'obstacle_mask': obstacle_mask,
            'path_length': torch.tensor(scenario.path_length, dtype=torch.float32),
            'num_obstacles': torch.tensor(len(scenario.obstacles), dtype=torch.long)
        }

class PotentialDiffusionTrainer:
    """Trainer for potential-based diffusion models."""
    
    def __init__(self, config=cfg):
        self.config = config
        self.device = torch.device(config.device)
        
        # Create model components
        self.potential_net = ObstacleAwarePotentialNetwork(
            trajectory_length=config.trajectory_length,
            state_dim=config.state_dim,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            time_embed_dim=config.time_embed_dim,
            dropout=config.dropout,
            max_obstacles=10
        ).to(self.device)
        
        self.scheduler = DiffusionScheduler(
            num_train_timesteps=config.num_diffusion_steps,
            beta_start=config.beta_start,
            beta_end=config.beta_end,
            beta_schedule=config.noise_schedule
        ).to(self.device)  # Move scheduler to device
        
        self.diffusion_model = EnergyGuidedDiffusion(
            self.potential_net, self.scheduler
        ).to(self.device)
        
        # Optimizer
        self.optimizer = optim.AdamW(
            self.potential_net.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        # Learning rate scheduler
        self.lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.num_epochs
        )
        
        # Create directories
        Path(config.model_dir).mkdir(parents=True, exist_ok=True)
        Path(config.log_dir).mkdir(parents=True, exist_ok=True)
        
        self.train_losses = []
        self.val_losses = []
        
    def load_data(self) -> Tuple[DataLoader, DataLoader]:
        """Load training and validation datasets."""
        
        # Load training data
        with open(Path(cfg.data_dir) / "train.pkl", "rb") as f:
            train_scenarios = pickle.load(f)
        train_dataset = PotentialTrajectoryDataset(train_scenarios, augment=True)
        train_loader = DataLoader(
            train_dataset, batch_size=cfg.batch_size, shuffle=True,
            num_workers=cfg.num_workers, pin_memory=cfg.pin_memory
        )
        
        # Load validation data
        with open(Path(cfg.data_dir) / "val.pkl", "rb") as f:
            val_scenarios = pickle.load(f)
        val_dataset = PotentialTrajectoryDataset(val_scenarios, augment=False)
        val_loader = DataLoader(
            val_dataset, batch_size=cfg.batch_size, shuffle=False,
            num_workers=cfg.num_workers, pin_memory=cfg.pin_memory
        )
        
        print(f"Loaded {len(train_dataset)} training and {len(val_dataset)} validation samples")
        return train_loader, val_loader
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        """Train for one epoch."""
        self.potential_net.train()
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(train_loader, desc="Training")
        for batch in pbar:
            # Move to device
            trajectories = batch['trajectory'].to(self.device)
            obstacles = batch['obstacles'].to(self.device)
            obstacle_mask = batch['obstacle_mask'].to(self.device)
            
            # Create context
            context = {
                'obstacles': obstacles,
                'obstacle_mask': obstacle_mask,
                'start_states': batch['start_state'].to(self.device),
                'goal_states': batch['goal_state'].to(self.device)
            }
            
            # Forward pass
            loss = self.diffusion_model.training_step(trajectories, context)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.potential_net.parameters(), self.config.grad_clip_norm
            )
            
            self.optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            num_batches += 1
            
            pbar.set_postfix({'loss': loss.item()})
            
            # Log to wandb if available
            if wandb.run is not None:
                wandb.log({
                    'train_step_loss': loss.item(),
                    'learning_rate': self.optimizer.param_groups[0]['lr']
                })
        
        return total_loss / num_batches
    
    def validate(self, val_loader: DataLoader) -> float:
        """Validate the model."""
        self.potential_net.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                trajectories = batch['trajectory'].to(self.device)
                obstacles = batch['obstacles'].to(self.device)
                obstacle_mask = batch['obstacle_mask'].to(self.device)
                
                context = {
                    'obstacles': obstacles,
                    'obstacle_mask': obstacle_mask,
                    'start_states': batch['start_state'].to(self.device),
                    'goal_states': batch['goal_state'].to(self.device)
                }
                
                loss = self.diffusion_model.training_step(trajectories, context)
                total_loss += loss.item()
                num_batches += 1
        
        return total_loss / num_batches
    
    def sample_trajectories(self, num_samples: int = 4, 
                          context: Optional[Dict] = None) -> torch.Tensor:
        """Sample trajectories for visualization."""
        self.potential_net.eval()
        
        with torch.no_grad():
            samples = self.diffusion_model.sample(
                batch_size=num_samples,
                device=self.device,
                context=context,
                num_inference_steps=cfg.num_sampling_steps
            )
        
        return samples
    
    def visualize_samples(self, epoch: int, val_loader: DataLoader):
        """Visualize generated samples."""
        # Get a validation batch for context
        batch = next(iter(val_loader))
        
        # Sample trajectories
        context = {
            'obstacles': batch['obstacles'][:4].to(self.device),
            'obstacle_mask': batch['obstacle_mask'][:4].to(self.device),
            'start_states': batch['start_state'][:4].to(self.device),
            'goal_states': batch['goal_state'][:4].to(self.device)
        }
        
        samples = self.sample_trajectories(num_samples=4, context=context)
        
        # Plot
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.ravel()
        
        for i in range(4):
            ax = axes[i]
            
            # Plot track boundaries (simplified)
            circle_outer = plt.Circle((0, 0), cfg.track_scale_x, fill=False, color='black', linewidth=2)
            circle_inner = plt.Circle((0, 0), cfg.track_scale_x * cfg.wall_inner_ratio, 
                                    fill=False, color='black', linewidth=2)
            ax.add_patch(circle_outer)
            ax.add_patch(circle_inner)
            
            # Plot obstacles
            obstacles = batch['obstacles'][i]
            mask = batch['obstacle_mask'][i]
            for j, (obs, valid) in enumerate(zip(obstacles, mask)):
                if valid:
                    circle = plt.Circle((obs[0], obs[1]), obs[2], color='red', alpha=0.7)
                    ax.add_patch(circle)
            
            # Plot ground truth trajectory
            gt_traj = batch['trajectory'][i].cpu().numpy()
            ax.plot(gt_traj[:, 0], gt_traj[:, 1], 'b-', linewidth=2, alpha=0.7, label='Ground Truth')
            
            # Plot generated trajectory with debugging
            gen_traj = samples[i].cpu().numpy()
            print(f"Sample {i+1}: Generated trajectory shape: {gen_traj.shape}")
            print(f"Sample {i+1}: Generated trajectory range: x=[{gen_traj[:, 0].min():.2f}, {gen_traj[:, 0].max():.2f}], y=[{gen_traj[:, 1].min():.2f}, {gen_traj[:, 1].max():.2f}]")
            print(f"Sample {i+1}: Ground truth range: x=[{gt_traj[:, 0].min():.2f}, {gt_traj[:, 0].max():.2f}], y=[{gt_traj[:, 1].min():.2f}, {gt_traj[:, 1].max():.2f}]")
            
            # Check if trajectory is all zeros or NaN
            if np.all(gen_traj == 0):
                print(f"WARNING: Generated trajectory {i+1} is all zeros!")
                ax.text(0, 0, "Generated trajectory is all zeros!", color='red', fontsize=12)
            elif np.any(np.isnan(gen_traj)):
                print(f"WARNING: Generated trajectory {i+1} contains NaN values!")
                ax.text(0, 0, "Generated trajectory contains NaN!", color='red', fontsize=12)
            else:
                ax.plot(gen_traj[:, 0], gen_traj[:, 1], 'r-', linewidth=3, label='Generated', alpha=0.8)
                print(f"Sample {i+1}: Successfully plotted generated trajectory")
            
            # Also plot individual points to make sure they're visible
            ax.scatter(gen_traj[:, 0], gen_traj[:, 1], c='red', s=10, alpha=0.6, label='Generated Points')
            
            # Plot start and goal
            start = batch['start_state'][i].cpu().numpy()
            goal = batch['goal_state'][i].cpu().numpy()
            ax.plot(start[0], start[1], 'go', markersize=8, label='Start')
            ax.plot(goal[0], goal[1], 'ro', markersize=8, label='Goal')
            
            print(f"Sample {i+1}: Start: {start}, Goal: {goal}")
            
            ax.set_xlim(-cfg.track_scale_x * 1.2, cfg.track_scale_x * 1.2)
            ax.set_ylim(-cfg.track_scale_y * 1.2, cfg.track_scale_y * 1.2)
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)
            ax.legend()
            ax.set_title(f'Sample {i+1}')
        
        plt.tight_layout()
        
        # Save plot
        save_path = Path(cfg.log_dir) / f"samples_epoch_{epoch}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        # Log to wandb if available
        if wandb.run is not None:
            wandb.log({f"samples_epoch_{epoch}": wandb.Image(str(save_path))})
        
        plt.close()
    
    def train(self):
        """Main training loop."""
        train_loader, val_loader = self.load_data()
        
        best_val_loss = float('inf')
        
        for epoch in range(self.config.num_epochs):
            print(f"\nEpoch {epoch+1}/{self.config.num_epochs}")
            
            # Training
            train_loss = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)
            
            # Validation
            val_loss = self.validate(val_loader)
            self.val_losses.append(val_loss)
            
            # Update learning rate
            self.lr_scheduler.step()
            
            print(f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
            
            # Log to wandb
            if wandb.run is not None:
                wandb.log({
                    'epoch': epoch,
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'learning_rate': self.optimizer.param_groups[0]['lr']
                })
            
            # Visualize samples
            if (epoch + 1) % self.config.plot_freq == 0:
                self.visualize_samples(epoch, val_loader)
            
            # Save model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint(epoch, is_best=True)
            
            if (epoch + 1) % self.config.save_freq == 0:
                self.save_checkpoint(epoch, is_best=False)
        
        print(f"\nTraining completed! Best validation loss: {best_val_loss:.6f}")
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.potential_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.lr_scheduler.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'config': self.config
        }
        
        # Save regular checkpoint
        save_path = Path(self.config.model_dir) / f"checkpoint_epoch_{epoch}.pt"
        torch.save(checkpoint, save_path)
        
        # Save best model
        if is_best:
            best_path = Path(self.config.model_dir) / "best_model.pt"
            torch.save(checkpoint, best_path)
            print(f"Saved best model at epoch {epoch}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.potential_net.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.lr_scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
        return checkpoint['epoch']

def main():
    parser = argparse.ArgumentParser(description="Train potential-based diffusion model")
    parser.add_argument('--wandb', action='store_true', help='Use Weights & Biases logging')
    parser.add_argument('--project', type=str, default='potential-diffusion-racing', 
                       help='WandB project name')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    args = parser.parse_args()
    
    # Initialize wandb if requested
    if args.wandb:
        wandb.init(
            project=args.project,
            config=cfg.__dict__,
            name=f"potential-diffusion-{cfg.hidden_dim}d-{cfg.num_layers}l"
        )
    
    # Create trainer
    trainer = PotentialDiffusionTrainer(cfg)
    
    # Resume from checkpoint if provided
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train model
    trainer.train()
    
    if args.wandb:
        wandb.finish()

if __name__ == "__main__":
    main()