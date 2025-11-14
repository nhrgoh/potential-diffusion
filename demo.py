#!/usr/bin/env python3
"""
Demo script for Potential-Based Diffusion Motion Planning in Racing Environments
Based on "Potential Based Diffusion Motion Planning" by Luo et al. (ICML 2024)

This script demonstrates:
1. Data generation with obstacles on racing track
2. Training a potential-based diffusion model
3. Inference and trajectory planning with obstacle avoidance
4. Integration with existing racing simulator
"""

import argparse
import sys
from pathlib import Path
import matplotlib.pyplot as plt

# Add current directory to path for imports
sys.path.append('.')

from potential_config import cfg
from generate_potential_data import PotentialDataGenerator
from train_potential_diffusion import PotentialDiffusionTrainer
from evaluate_potential_diffusion import PotentialDiffusionInference
from diffusion_integration import DiffusionRacingEnv

def demo_data_generation():
    """Demonstrate data generation."""
    print("=" * 60)
    print("DEMO: Data Generation")
    print("=" * 60)
    
    generator = PotentialDataGenerator()
    
    # Generate a small sample for demo
    print("Generating 10 sample scenarios...")
    scenarios = generator.generate_dataset(10, "demo")
    
    print(f"Generated {len(scenarios)} scenarios")
    
    # Visualize first few scenarios
    for i, scenario in enumerate(scenarios[:3]):
        print(f"\nScenario {i+1}:")
        print(f"  - Start: ({scenario.start_state[0]:.1f}, {scenario.start_state[1]:.1f})")
        print(f"  - Goal: ({scenario.goal_state[0]:.1f}, {scenario.goal_state[1]:.1f})")
        print(f"  - Obstacles: {len(scenario.obstacles)}")
        print(f"  - Path length: {scenario.path_length:.1f}m")
        print(f"  - Collision-free: {scenario.collision_free}")
        
        # Save visualization
        save_path = f"demo_scenario_{i+1}.png"
        generator.visualize_scenario(scenario, save_path)
        print(f"  - Visualization saved to: {save_path}")

def demo_quick_training():
    """Demonstrate quick training (reduced epochs for demo)."""
    print("=" * 60)
    print("DEMO: Quick Training (Reduced Epochs)")
    print("=" * 60)
    
    # Override config for quick demo
    cfg.num_epochs = 5
    cfg.num_train_scenarios = 100
    cfg.num_val_scenarios = 20
    cfg.batch_size = 8
    
    print(f"Training with {cfg.num_epochs} epochs on {cfg.num_train_scenarios} scenarios")
    
    # Generate minimal data for demo
    generator = PotentialDataGenerator()
    train_scenarios = generator.generate_dataset(cfg.num_train_scenarios, "train")
    generator.save_dataset(train_scenarios, cfg.data_dir, "train")
    
    val_scenarios = generator.generate_dataset(cfg.num_val_scenarios, "val")
    generator.save_dataset(val_scenarios, cfg.data_dir, "val")
    
    # Train model
    trainer = PotentialDiffusionTrainer(cfg)
    trainer.train()
    
    print("Quick training completed!")
    return Path(cfg.model_dir) / "best_model.pt"

def demo_inference(model_path: str):
    """Demonstrate trajectory inference."""
    print("=" * 60)
    print("DEMO: Trajectory Inference")
    print("=" * 60)
    
    # Create inference engine
    inference = PotentialDiffusionInference(str(model_path))
    
    # Define a test scenario
    start = [15.0, 0.0]
    goal = [-15.0, 5.0]
    obstacles = [
        {"x": 5.0, "y": 2.0, "radius": 2.0},
        {"x": -5.0, "y": 3.0, "radius": 1.5},
        {"x": 0.0, "y": -8.0, "radius": 2.5}
    ]
    
    print(f"Planning trajectory:")
    print(f"  Start: ({start[0]}, {start[1]})")
    print(f"  Goal: ({goal[0]}, {goal[1]})")
    print(f"  Obstacles: {len(obstacles)}")
    
    # Convert obstacles to proper format
    from generate_potential_data import Obstacle
    obs_list = [Obstacle(o["x"], o["y"], o["radius"]) for o in obstacles]
    
    # Plan trajectory
    trajectories = inference.plan_trajectory(
        start=start,
        goal=goal, 
        obstacles=obs_list,
        num_samples=3
    )
    
    print(f"Generated {len(trajectories)} trajectory samples")
    
    # Visualize results
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Plot track boundaries (simplified)
    from potential_config import cfg
    circle_outer = plt.Circle((0, 0), cfg.track_scale_x, fill=False, color='black', linewidth=2)
    circle_inner = plt.Circle((0, 0), cfg.track_scale_x * cfg.wall_inner_ratio, 
                             fill=False, color='black', linewidth=2)
    ax.add_patch(circle_outer)
    ax.add_patch(circle_inner)
    
    # Plot obstacles
    for obs in obstacles:
        circle = plt.Circle((obs["x"], obs["y"]), obs["radius"], color='red', alpha=0.7)
        ax.add_patch(circle)
    
    # Plot trajectories
    colors = ['blue', 'green', 'orange']
    for i, traj in enumerate(trajectories):
        ax.plot(traj[:, 0], traj[:, 1], color=colors[i % len(colors)], 
               linewidth=2, label=f'Sample {i+1}')
    
    # Plot start and goal
    ax.plot(start[0], start[1], 'go', markersize=10, label='Start')
    ax.plot(goal[0], goal[1], 'ro', markersize=10, label='Goal')
    
    ax.set_xlim(-cfg.track_scale_x * 1.1, cfg.track_scale_x * 1.1)
    ax.set_ylim(-cfg.track_scale_y * 1.1, cfg.track_scale_y * 1.1)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_title('Diffusion-Generated Racing Trajectories')
    
    plt.savefig('demo_inference_results.png', dpi=150, bbox_inches='tight')
    print("Inference visualization saved to: demo_inference_results.png")
    plt.close()
    
    # Evaluate trajectory quality
    for i, traj in enumerate(trajectories):
        metrics = inference.evaluate_trajectory_quality(traj, start, goal, obs_list)
        print(f"\nTrajectory {i+1} metrics:")
        print(f"  Path length: {metrics['path_length']:.1f}m")
        print(f"  Goal distance: {metrics['goal_distance']:.2f}m")
        print(f"  Collision-free: {metrics['collision_free']}")
        print(f"  Min obstacle clearance: {metrics['min_obstacle_clearance']:.2f}m")

def demo_integration(model_path: str):
    """Demonstrate integration with racing simulator."""
    print("=" * 60)
    print("DEMO: Racing Simulator Integration")
    print("=" * 60)
    
    try:
        # Create racing environment with obstacles
        obstacle_configs = [
            (10.0, 5.0, 2.0),
            (-8.0, -3.0, 1.5),
            (0.0, 12.0, 2.5)
        ]
        
        env = DiffusionRacingEnv(str(model_path))
        env.add_obstacles(obstacle_configs)
        
        print(f"Created racing environment with {len(obstacle_configs)} obstacles")
        
        # Run short simulation
        state = env.reset()
        print(f"Initial state: Position ({state[0]:.1f}, {state[1]:.1f}), Speed {state[2]:.1f}")
        
        for step in range(50):  # Short demo run
            state, done = env.step()
            
            if done:
                break
            
            if step % 10 == 0:
                print(f"Step {step}: Position ({state[0]:.1f}, {state[1]:.1f}), Speed {state[2]:.1f}")
        
        print("Racing simulation demo completed!")
        
    except Exception as e:
        print(f"Integration demo failed: {e}")
        print("This might be due to missing simulator dependencies.")

def main():
    parser = argparse.ArgumentParser(description="Demo Potential-Based Diffusion Motion Planning")
    parser.add_argument('--mode', choices=['data', 'train', 'inference', 'integration', 'all'],
                       default='all', help='Demo mode to run')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Path to trained model (for inference/integration demos)')
    parser.add_argument('--quick', action='store_true',
                       help='Run quick training demo with reduced epochs')
    
    args = parser.parse_args()
    
    print("Potential-Based Diffusion Motion Planning Demo")
    print("Based on Luo et al. (ICML 2024)")
    print()
    
    # Run requested demos
    if args.mode in ['data', 'all']:
        demo_data_generation()
        print()
    
    model_path = args.model_path
    
    if args.mode in ['train', 'all'] or (args.mode in ['inference', 'integration'] and not model_path):
        if args.quick:
            model_path = demo_quick_training()
        else:
            print("Skipping training demo (use --quick for quick training)")
            if not model_path:
                print("Need --model_path for inference/integration demos")
                return
        print()
    
    if args.mode in ['inference', 'all'] and model_path:
        if Path(model_path).exists():
            demo_inference(model_path)
        else:
            print(f"Model not found at {model_path}")
        print()
    
    if args.mode in ['integration', 'all'] and model_path:
        if Path(model_path).exists():
            demo_integration(model_path)
        else:
            print(f"Model not found at {model_path}")
    
    print("Demo completed! Check generated files for results.")

if __name__ == "__main__":
    main()
