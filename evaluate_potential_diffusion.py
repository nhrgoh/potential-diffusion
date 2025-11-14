import torch
import numpy as np
import matplotlib.pyplot as plt
import pickle
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import argparse
from tqdm import tqdm
import json

from potential_config import cfg
from potential_diffusion_model import ObstacleAwarePotentialNetwork, DiffusionScheduler, EnergyGuidedDiffusion
from generate_potential_data import TrajectoryScenario, Obstacle, PotentialDataGenerator
from train_potential_diffusion import PotentialTrajectoryDataset

class PotentialDiffusionInference:
    """Inference engine for potential-based diffusion motion planning."""
    
    def __init__(self, model_path: str, config=cfg):
        self.config = config
        self.device = torch.device(config.device)
        
        # Load model
        self.potential_net = ObstacleAwarePotentialNetwork(
            trajectory_length=config.trajectory_length,
            state_dim=config.state_dim,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            time_embed_dim=config.time_embed_dim,
            dropout=0.0,  # No dropout for inference
            max_obstacles=10
        ).to(self.device)
        
        self.scheduler = DiffusionScheduler(
            num_train_timesteps=config.num_diffusion_steps,
            beta_start=config.beta_start,
            beta_end=config.beta_end,
            beta_schedule=config.noise_schedule
        )
        
        self.diffusion_model = EnergyGuidedDiffusion(
            self.potential_net, self.scheduler
        ).to(self.device)
        
        # Load trained weights
        self.load_model(model_path)
        
        # Set to evaluation mode
        self.potential_net.eval()
        
    def load_model(self, model_path: str):
        """Load trained model weights."""
        checkpoint = torch.load(model_path, map_location=self.device)
        self.potential_net.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model from {model_path}")
        
    def plan_trajectory(self, start: np.ndarray, goal: np.ndarray, 
                       obstacles: List[Obstacle],
                       num_samples: int = 1,
                       guidance_scale: float = None) -> List[np.ndarray]:
        """
        Plan trajectory from start to goal avoiding obstacles.
        
        Args:
            start: Starting position [x, y]
            goal: Goal position [x, y]
            obstacles: List of obstacles to avoid
            num_samples: Number of trajectory samples to generate
            guidance_scale: Energy guidance scale (uses config default if None)
            
        Returns:
            List of generated trajectories, each of shape [T, 2]
        """
        if guidance_scale is None:
            guidance_scale = cfg.energy_guidance_scale
        
        # Prepare context
        obstacles_tensor = torch.zeros(10, 3, device=self.device)  # max 10 obstacles
        obstacle_mask = torch.zeros(10, dtype=torch.bool, device=self.device)
        
        for i, obs in enumerate(obstacles[:10]):
            obstacles_tensor[i] = torch.tensor([obs.x, obs.y, obs.radius])
            obstacle_mask[i] = True
        
        # Expand for batch
        context = {
            'obstacles': obstacles_tensor.unsqueeze(0).expand(num_samples, -1, -1),
            'obstacle_mask': obstacle_mask.unsqueeze(0).expand(num_samples, -1),
            'start_states': torch.tensor(start, device=self.device, dtype=torch.float32).unsqueeze(0).expand(num_samples, -1),
            'goal_states': torch.tensor(goal, device=self.device, dtype=torch.float32).unsqueeze(0).expand(num_samples, -1)
        }
        
        # Sample trajectories
        with torch.no_grad():
            trajectories = self.diffusion_model.sample(
                batch_size=num_samples,
                device=self.device,
                context=context,
                num_inference_steps=cfg.num_sampling_steps,
                guidance_scale=guidance_scale
            )
        
        # Convert to numpy
        trajectories_np = [traj.cpu().numpy() for traj in trajectories]
        
        return trajectories_np
    
    def plan_with_composition(self, start: np.ndarray, goal: np.ndarray,
                            obstacle_sets: List[List[Obstacle]],
                            weights: List[float] = None) -> np.ndarray:
        """
        Plan trajectory using compositional potentials.
        This demonstrates the key innovation from the paper.
        
        Args:
            start: Starting position
            goal: Goal position  
            obstacle_sets: List of different obstacle configurations
            weights: Weights for each obstacle set (default: equal)
        """
        if weights is None:
            weights = [1.0] * len(obstacle_sets)
        
        # Prepare contexts for each obstacle set
        contexts = []
        for obs_set in obstacle_sets:
            obstacles_tensor = torch.zeros(10, 3, device=self.device)
            obstacle_mask = torch.zeros(10, dtype=torch.bool, device=self.device)
            
            for i, obs in enumerate(obs_set[:10]):
                obstacles_tensor[i] = torch.tensor([obs.x, obs.y, obs.radius])
                obstacle_mask[i] = True
            
            contexts.append({
                'obstacles': obstacles_tensor.unsqueeze(0),
                'obstacle_mask': obstacle_mask.unsqueeze(0),
                'start_states': torch.tensor(start, device=self.device, dtype=torch.float32).unsqueeze(0),
                'goal_states': torch.tensor(goal, device=self.device, dtype=torch.float32).unsqueeze(0),
                'weight': weights[contexts.__len__()]  # Current weight
            })
        
        # Sample with compositional guidance
        with torch.no_grad():
            # Start from random noise
            shape = (1, cfg.trajectory_length, cfg.state_dim)
            sample = torch.randn(shape, device=self.device)
            
            # Set timesteps
            timesteps = torch.linspace(self.scheduler.num_train_timesteps - 1, 0, 
                                     cfg.num_sampling_steps, dtype=torch.long, device=self.device)
            
            for i, t in enumerate(timesteps):
                sample.requires_grad_(True)
                
                if sample.grad is not None:
                    sample.grad.zero_()
                
                # Compose energies from all contexts
                total_energy = 0
                for context in contexts:
                    energy = self.potential_net(sample, t.expand(1), context)
                    total_energy += energy * context['weight']
                
                # Get gradient
                energy_grad = torch.autograd.grad(
                    outputs=total_energy.sum(),
                    inputs=sample,
                    create_graph=False
                )[0]
                
                # Reverse diffusion step
                model_output = -energy_grad * cfg.energy_guidance_scale
                sample = self.scheduler.step(model_output, t.item(), sample)
                sample = sample.detach()
        
        return sample[0].cpu().numpy()
    
    def evaluate_trajectory_quality(self, trajectory: np.ndarray, 
                                   start: np.ndarray, goal: np.ndarray,
                                   obstacles: List[Obstacle]) -> Dict[str, float]:
        """Evaluate trajectory quality metrics."""
        metrics = {}
        
        # Path length
        diffs = np.diff(trajectory, axis=0)
        distances = np.linalg.norm(diffs, axis=1)
        metrics['path_length'] = np.sum(distances)
        
        # Start/goal distance
        metrics['start_distance'] = np.linalg.norm(trajectory[0] - start)
        metrics['goal_distance'] = np.linalg.norm(trajectory[-1] - goal)
        
        # Collision checking
        min_obstacle_distance = float('inf')
        collision_count = 0
        
        for point in trajectory:
            for obs in obstacles:
                obs_pos = np.array([obs.x, obs.y])
                dist = np.linalg.norm(point - obs_pos)
                min_obstacle_distance = min(min_obstacle_distance, dist - obs.radius)
                
                if dist < obs.radius:
                    collision_count += 1
        
        metrics['min_obstacle_clearance'] = min_obstacle_distance
        metrics['collision_points'] = collision_count
        metrics['collision_free'] = collision_count == 0
        
        # Smoothness (curvature)
        if len(trajectory) > 2:
            # Compute second derivatives
            second_diffs = np.diff(trajectory, n=2, axis=0)
            curvatures = np.linalg.norm(second_diffs, axis=1)
            metrics['max_curvature'] = np.max(curvatures)
            metrics['mean_curvature'] = np.mean(curvatures)
        else:
            metrics['max_curvature'] = 0.0
            metrics['mean_curvature'] = 0.0
        
        # Success metric
        metrics['success'] = (metrics['goal_distance'] < cfg.success_threshold and 
                            metrics['collision_free'])
        
        return metrics

class PotentialDiffusionEvaluator:
    """Comprehensive evaluation of the trained model."""
    
    def __init__(self, model_path: str):
        self.inference = PotentialDiffusionInference(model_path)
        self.generator = PotentialDataGenerator()
        
    def evaluate_on_test_set(self, test_data_path: str, num_samples_per_scenario: int = 5) -> Dict:
        """Evaluate model on test set."""
        
        # Load test scenarios
        with open(test_data_path, "rb") as f:
            test_scenarios = pickle.load(f)
        
        print(f"Evaluating on {len(test_scenarios)} test scenarios...")
        
        all_metrics = []
        successful_plans = 0
        
        for scenario in tqdm(test_scenarios, desc="Evaluating"):
            # Generate multiple trajectory samples for this scenario
            trajectories = self.inference.plan_trajectory(
                start=scenario.start_state,
                goal=scenario.goal_state,
                obstacles=scenario.obstacles,
                num_samples=num_samples_per_scenario
            )
            
            # Evaluate each generated trajectory
            scenario_metrics = []
            for traj in trajectories:
                metrics = self.inference.evaluate_trajectory_quality(
                    traj, scenario.start_state, scenario.goal_state, scenario.obstacles
                )
                scenario_metrics.append(metrics)
                
                if metrics['success']:
                    successful_plans += 1
            
            # Store best trajectory for this scenario
            best_idx = np.argmin([m['path_length'] for m in scenario_metrics])
            all_metrics.append(scenario_metrics[best_idx])
        
        # Aggregate results
        results = {
            'num_scenarios': len(test_scenarios),
            'total_trajectories': len(test_scenarios) * num_samples_per_scenario,
            'success_rate': successful_plans / (len(test_scenarios) * num_samples_per_scenario),
            'avg_path_length': np.mean([m['path_length'] for m in all_metrics]),
            'avg_goal_distance': np.mean([m['goal_distance'] for m in all_metrics]),
            'avg_collision_clearance': np.mean([m['min_obstacle_clearance'] for m in all_metrics]),
            'collision_free_rate': np.mean([m['collision_free'] for m in all_metrics]),
            'avg_max_curvature': np.mean([m['max_curvature'] for m in all_metrics])
        }
        
        return results, all_metrics
    
    def test_compositionality(self, num_tests: int = 20) -> Dict:
        """Test the compositional capabilities of the model."""
        
        print(f"Testing compositionality with {num_tests} scenarios...")
        
        results = {
            'single_obstacle_success': [],
            'multi_obstacle_success': [],
            'composed_success': []
        }
        
        for _ in tqdm(range(num_tests), desc="Testing composition"):
            # Generate scenario
            start, goal = self.generator._sample_start_goal_pair()
            
            # Create different obstacle configurations
            obstacles_1 = self.generator._sample_obstacles(start, goal)[:2]  # First set
            obstacles_2 = self.generator._sample_obstacles(start, goal)[:2]  # Second set
            all_obstacles = obstacles_1 + obstacles_2
            
            # Test single obstacle sets
            traj_1 = self.inference.plan_trajectory(start, goal, obstacles_1, num_samples=1)[0]
            traj_2 = self.inference.plan_trajectory(start, goal, obstacles_2, num_samples=1)[0]
            
            metrics_1 = self.inference.evaluate_trajectory_quality(traj_1, start, goal, obstacles_1)
            metrics_2 = self.inference.evaluate_trajectory_quality(traj_2, start, goal, obstacles_2)
            
            # Test combined obstacles
            traj_combined = self.inference.plan_trajectory(start, goal, all_obstacles, num_samples=1)[0]
            metrics_combined = self.inference.evaluate_trajectory_quality(traj_combined, start, goal, all_obstacles)
            
            # Test compositional approach
            traj_composed = self.inference.plan_with_composition(
                start, goal, [obstacles_1, obstacles_2], weights=[1.0, 1.0]
            )
            metrics_composed = self.inference.evaluate_trajectory_quality(traj_composed, start, goal, all_obstacles)
            
            results['single_obstacle_success'].append(metrics_1['success'] and metrics_2['success'])
            results['multi_obstacle_success'].append(metrics_combined['success'])
            results['composed_success'].append(metrics_composed['success'])
        
        # Aggregate results
        summary = {
            'single_success_rate': np.mean(results['single_obstacle_success']),
            'multi_success_rate': np.mean(results['multi_obstacle_success']),
            'composed_success_rate': np.mean(results['composed_success']),
            'composition_advantage': (np.mean(results['composed_success']) - 
                                    np.mean(results['multi_obstacle_success']))
        }
        
        return summary
    
    def generate_visualization_gallery(self, output_dir: str, num_examples: int = 12):
        """Generate gallery of trajectory planning examples."""
        
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Create grid of examples
        fig, axes = plt.subplots(3, 4, figsize=(16, 12))
        axes = axes.ravel()
        
        for i in range(num_examples):
            ax = axes[i]
            
            # Generate random scenario
            start, goal = self.generator._sample_start_goal_pair()
            obstacles = self.generator._sample_obstacles(start, goal)
            
            # Plan trajectory
            trajectories = self.inference.plan_trajectory(start, goal, obstacles, num_samples=3)
            
            # Plot track boundaries
            circle_outer = plt.Circle((0, 0), cfg.track_scale_x, fill=False, color='black', linewidth=1.5)
            circle_inner = plt.Circle((0, 0), cfg.track_scale_x * cfg.wall_inner_ratio, 
                                    fill=False, color='black', linewidth=1.5)
            ax.add_patch(circle_outer)
            ax.add_patch(circle_inner)
            
            # Plot obstacles
            for obs in obstacles:
                circle = plt.Circle((obs.x, obs.y), obs.radius, color='red', alpha=0.6)
                ax.add_patch(circle)
            
            # Plot multiple trajectory samples
            colors = ['blue', 'green', 'orange']
            for j, traj in enumerate(trajectories):
                ax.plot(traj[:, 0], traj[:, 1], color=colors[j % len(colors)], 
                       linewidth=2, alpha=0.8, label=f'Sample {j+1}')
            
            # Plot start and goal
            ax.plot(start[0], start[1], 'go', markersize=8)
            ax.plot(goal[0], goal[1], 'ro', markersize=8)
            
            ax.set_xlim(-cfg.track_scale_x * 1.1, cfg.track_scale_x * 1.1)
            ax.set_ylim(-cfg.track_scale_y * 1.1, cfg.track_scale_y * 1.1)
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)
            ax.set_title(f'Scenario {i+1}', fontsize=10)
            
            if i == 0:  # Add legend to first subplot
                ax.legend(fontsize=8)
        
        plt.tight_layout()
        plt.savefig(Path(output_dir) / "trajectory_gallery.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved trajectory gallery to {output_dir}")

def main():
    parser = argparse.ArgumentParser(description="Evaluate potential-based diffusion model")
    parser.add_argument('--model_path', type=str, required=True, 
                       help='Path to trained model checkpoint')
    parser.add_argument('--test_data', type=str, default=None,
                       help='Path to test data (default: use config path)')
    parser.add_argument('--output_dir', type=str, default='./evaluation_results',
                       help='Output directory for results')
    parser.add_argument('--num_samples', type=int, default=5,
                       help='Number of trajectory samples per scenario')
    parser.add_argument('--test_composition', action='store_true',
                       help='Test compositional capabilities')
    parser.add_argument('--generate_gallery', action='store_true',
                       help='Generate visualization gallery')
    
    args = parser.parse_args()
    
    # Set test data path
    if args.test_data is None:
        args.test_data = str(Path(cfg.data_dir) / "test.pkl")
    
    # Create evaluator
    evaluator = PotentialDiffusionEvaluator(args.model_path)
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Evaluate on test set
    print("Evaluating on test set...")
    results, all_metrics = evaluator.evaluate_on_test_set(args.test_data, args.num_samples)
    
    # Save results
    with open(Path(args.output_dir) / "test_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print("Test Results:")
    for key, value in results.items():
        print(f"  {key}: {value:.4f}")
    
    # Test compositionality if requested
    if args.test_composition:
        print("\nTesting compositional capabilities...")
        comp_results = evaluator.test_compositionality()
        
        with open(Path(args.output_dir) / "composition_results.json", "w") as f:
            json.dump(comp_results, f, indent=2)
        
        print("Composition Results:")
        for key, value in comp_results.items():
            print(f"  {key}: {value:.4f}")
    
    # Generate gallery if requested
    if args.generate_gallery:
        print("\nGenerating visualization gallery...")
        evaluator.generate_visualization_gallery(args.output_dir)
    
    print(f"\nEvaluation complete! Results saved to {args.output_dir}")

if __name__ == "__main__":
    main()
