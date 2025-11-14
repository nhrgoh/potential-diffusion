#!/usr/bin/env python3
"""
Test environment to verify obstacle avoidance with trained diffusion model.
Creates a racing environment with obstacles and tests the diffusion planner.
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Add paths for imports
import sys
from pathlib import Path

# Try to find simulator in multiple locations
simulator_paths = ['./simulator', '../simulator', '.', '..', './potential_diffusion/simulator', '../potential_diffusion/simulator']
simulator_path = None

for path in simulator_paths:
    if Path(path).joinpath('core/geometry.py').exists():
        simulator_path = path
        break

if simulator_path is None:
    raise ImportError("Cannot find simulator files. Please ensure core/geometry.py exists in one of: " + str(simulator_paths))

# Ensure core module is importable
core_path = Path(simulator_path) / "core"
if not (core_path / "__init__.py").exists():
    print(f"Creating missing __init__.py in {core_path}")
    (core_path / "__init__.py").touch()

sys.path.append(simulator_path)
sys.path.append('.')

from potential_config import cfg
from diffusion_integration import DiffusionRacingEnv, create_racing_env_with_obstacles
from improved_data_generation import Obstacle

def create_test_scenarios():
    """Create several test scenarios with different obstacle configurations."""
    
    scenarios = {
        "simple": [
            (10.0, 5.0, 2.0),   # Single obstacle on the right
        ],
        
        "corridor": [
            (8.0, 3.0, 2.0),    # Two obstacles creating a corridor
            (8.0, -3.0, 2.0),
        ],
        
        "chicane": [
            (15.0, 0.0, 2.5),   # Chicane pattern
            (-5.0, 8.0, 2.0),
            (-15.0, -5.0, 2.5),
        ],
        
        "dense": [
            (12.0, 2.0, 1.5),   # Dense obstacle field
            (8.0, -4.0, 2.0),
            (-10.0, 6.0, 1.8),
            (-5.0, -8.0, 2.2),
            (0.0, 12.0, 2.0),
        ],
        
        "dynamic_sim": [
            (5.0, 0.0, 1.5),    # Simulated dynamic obstacles (other cars)
            (15.0, 8.0, 1.5),
            (-12.0, -3.0, 1.5),
        ]
    }
    
    return scenarios

def test_obstacle_avoidance(model_path: str, scenario_name: str = "simple", 
                          num_steps: int = 500, visualize: bool = True):
    """Test obstacle avoidance with a specific scenario."""
    
    print(f"Testing scenario: {scenario_name}")
    
    # Get test scenario
    scenarios = create_test_scenarios()
    if scenario_name not in scenarios:
        print(f"Unknown scenario: {scenario_name}")
        print(f"Available scenarios: {list(scenarios.keys())}")
        return False
    
    obstacle_configs = scenarios[scenario_name]
    print(f"Obstacles: {len(obstacle_configs)} obstacles")
    for i, (x, y, r) in enumerate(obstacle_configs):
        print(f"  {i+1}: Position ({x:.1f}, {y:.1f}), Radius {r:.1f}m")
    
    try:
        # Create environment with obstacles
        env = create_racing_env_with_obstacles(model_path, obstacle_configs)
        
        # Run simulation
        print(f"Running simulation for {num_steps} steps...")
        state = env.reset()
        
        # Track trajectory for visualization
        trajectory = [state[:2].copy()]
        collision_count = 0
        success = True
        
        for step in range(num_steps):
            prev_state = state.copy()
            state, done = env.step()
            
            if state is not None:
                trajectory.append(state[:2].copy())
                
                # Simple collision detection for verification
                current_pos = state[:2]
                for obs_config in obstacle_configs:
                    obs_pos = np.array(obs_config[:2])
                    obs_radius = obs_config[2]
                    dist = np.linalg.norm(current_pos - obs_pos)
                    
                    if dist < obs_radius + 0.5:  # 0.5m safety margin
                        collision_count += 1
                        if collision_count == 1:
                            print(f"⚠️  Collision detected at step {step}!")
                            print(f"    Position: ({current_pos[0]:.1f}, {current_pos[1]:.1f})")
                            print(f"    Obstacle: ({obs_pos[0]:.1f}, {obs_pos[1]:.1f}), r={obs_radius:.1f}")
                            success = False
            
            if done:
                print(f"Simulation ended at step {step}")
                break
            
            # Progress updates
            if step % 100 == 0 and step > 0:
                print(f"  Step {step}: Position ({state[0]:.1f}, {state[1]:.1f}), Speed {state[2]:.1f} m/s")
        
        # Results summary
        print(f"\n--- Test Results for {scenario_name} ---")
        print(f"Simulation length: {len(trajectory)} steps")
        print(f"Collision count: {collision_count}")
        print(f"Success (collision-free): {success}")
        
        if len(trajectory) > 10:
            trajectory_np = np.array(trajectory)
            total_distance = np.sum(np.linalg.norm(np.diff(trajectory_np, axis=0), axis=1))
            print(f"Total distance traveled: {total_distance:.1f}m")
            
            # Compute average speed (excluding very slow periods)
            speeds = [state[2] if len(state) > 2 else 0 for state in [state]]
            if speeds:
                print(f"Final speed: {speeds[-1]:.1f} m/s")
        
        # Visualization
        if visualize:
            visualize_test_run(trajectory_np, obstacle_configs, scenario_name, success)
        
        return success
        
    except Exception as e:
        print(f"Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False

def visualize_test_run(trajectory: np.ndarray, obstacle_configs: list, 
                      scenario_name: str, success: bool):
    """Visualize the test run results."""
    
    fig, ax = plt.subplots(figsize=(14, 10))
    
    # Plot track boundaries (simplified elliptical track)
    theta = np.linspace(0, 2*np.pi, 200)
    
    # Outer boundary
    outer_x = cfg.track_scale_x * cfg.wall_outer_ratio * np.cos(theta)
    outer_y = cfg.track_scale_y * cfg.wall_outer_ratio * np.sin(theta)
    ax.plot(outer_x, outer_y, 'k-', linewidth=2, label='Outer Wall')
    
    # Inner boundary  
    inner_x = cfg.track_scale_x * cfg.wall_inner_ratio * np.cos(theta)
    inner_y = cfg.track_scale_y * cfg.wall_inner_ratio * np.sin(theta)
    ax.plot(inner_x, inner_y, 'k-', linewidth=2, label='Inner Wall')
    
    # Racing line
    mid_x = cfg.track_scale_x * cfg.mid_track_ratio * np.cos(theta)
    mid_y = cfg.track_scale_y * cfg.mid_track_ratio * np.sin(theta)
    ax.plot(mid_x, mid_y, 'r--', linewidth=1, alpha=0.7, label='Racing Line')
    
    # Plot obstacles
    for i, (x, y, radius) in enumerate(obstacle_configs):
        circle = plt.Circle((x, y), radius, color='red', alpha=0.7, 
                           label='Obstacle' if i == 0 else '')
        ax.add_patch(circle)
        
        # Safety margin
        safety_circle = plt.Circle((x, y), radius + 0.5, fill=False, 
                                 color='red', linestyle='--', alpha=0.5)
        ax.add_patch(safety_circle)
        
        # Label obstacles
        ax.text(x, y + radius + 1, f'Obs {i+1}', ha='center', va='bottom', 
               fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))
    
    # Plot trajectory
    color = 'green' if success else 'orange'
    linewidth = 3 if success else 2
    alpha = 1.0 if success else 0.7
    
    ax.plot(trajectory[:, 0], trajectory[:, 1], color=color, linewidth=linewidth, 
           alpha=alpha, label=f'Planned Trajectory ({"Success" if success else "Collision"})')
    
    # Mark start and end points
    ax.plot(trajectory[0, 0], trajectory[0, 1], 'go', markersize=12, label='Start')
    ax.plot(trajectory[-1, 0], trajectory[-1, 1], 'bo', markersize=12, label='End')
    
    # Mark any collision points (if applicable)
    if not success:
        for i, pos in enumerate(trajectory):
            for obs_x, obs_y, obs_radius in obstacle_configs:
                dist = np.linalg.norm(pos - np.array([obs_x, obs_y]))
                if dist < obs_radius + 0.5:
                    ax.plot(pos[0], pos[1], 'rx', markersize=10, markeredgewidth=3)
                    break
    
    ax.set_xlim(-cfg.track_scale_x * 1.2, cfg.track_scale_x * 1.2)
    ax.set_ylim(-cfg.track_scale_y * 1.2, cfg.track_scale_y * 1.2)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right')
    
    # Title with results
    status = "✅ SUCCESS" if success else "❌ COLLISION"
    ax.set_title(f'Diffusion Planner Test: {scenario_name.title()} Scenario\n'
                f'{status} - {len(trajectory)} steps, {len(obstacle_configs)} obstacles',
                fontsize=14, fontweight='bold')
    
    # Save plot
    save_path = f'test_result_{scenario_name}.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Visualization saved to: {save_path}")
    plt.show()

def run_all_tests(model_path: str):
    """Run all test scenarios."""
    
    print("🏁 Running comprehensive obstacle avoidance tests...")
    print(f"Model: {model_path}")
    print("=" * 60)
    
    scenarios = create_test_scenarios()
    results = {}
    
    for scenario_name in scenarios:
        print(f"\n🧪 Testing {scenario_name} scenario...")
        success = test_obstacle_avoidance(
            model_path=model_path,
            scenario_name=scenario_name,
            num_steps=300,  # Shorter for multiple tests
            visualize=True
        )
        results[scenario_name] = success
        print(f"Result: {'✅ PASS' if success else '❌ FAIL'}")
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 TEST SUMMARY")
    print("=" * 60)
    
    passed = sum(results.values())
    total = len(results)
    
    for scenario, success in results.items():
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{scenario:15s}: {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
    
    if passed == total:
        print("🎉 All tests passed! Diffusion planner successfully avoids obstacles.")
    elif passed > total // 2:
        print("⚠️  Most tests passed. Some challenging scenarios need improvement.")
    else:
        print("🔧 Multiple test failures. Model may need more training or tuning.")
    
    return results

def main():
    """Main test function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Test diffusion planner with obstacles")
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained diffusion model')
    parser.add_argument('--scenario', type=str, default='all',
                       choices=['simple', 'corridor', 'chicane', 'dense', 'dynamic_sim', 'all'],
                       help='Test scenario to run')
    parser.add_argument('--steps', type=int, default=500,
                       help='Number of simulation steps')
    
    args = parser.parse_args()
    
    # Check if model exists
    if not Path(args.model_path).exists():
        print(f"❌ Model not found: {args.model_path}")
        print("Please train a model first using: python train_potential_diffusion.py")
        return
    
    print(f"🤖 Testing diffusion planner: {args.model_path}")
    
    if args.scenario == 'all':
        run_all_tests(args.model_path)
    else:
        success = test_obstacle_avoidance(
            model_path=args.model_path,
            scenario_name=args.scenario,
            num_steps=args.steps,
            visualize=True
        )
        
        if success:
            print("✅ Test completed successfully!")
        else:
            print("❌ Test failed - collisions detected.")

if __name__ == "__main__":
    main()