#!/usr/bin/env python3
"""
Complete Pipeline for Potential-Based Diffusion Motion Planning
Runs: Data Generation → Training → Testing → Demo

Usage:
  python pipeline.py --quick          # Quick demo with reduced data/epochs
  python pipeline.py --full           # Full pipeline with complete training
  python pipeline.py --test-only      # Just test existing model
"""

import subprocess
import sys
import time
import argparse
from pathlib import Path

def run_command(cmd, description, check=True):
    """Run a command with progress tracking."""
    print(f"\n🔄 {description}")
    print(f"Command: {' '.join(cmd) if isinstance(cmd, list) else cmd}")
    print("-" * 60)
    
    start_time = time.time()
    
    if isinstance(cmd, str):
        cmd = cmd.split()
    
    try:
        result = subprocess.run(cmd, check=check, capture_output=False)
        elapsed = time.time() - start_time
        print(f"✅ Completed in {elapsed:.1f}s")
        return True
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        print(f"❌ Failed after {elapsed:.1f}s (exit code: {e.returncode})")
        return False
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"❌ Error after {elapsed:.1f}s: {e}")
        return False

def setup_environment():
    """Check and setup the environment."""
    print("🏗️  Setting up environment...")
    
    # Check if project files exist (try multiple locations)
    simulator_search_paths = ['./simulator', '../simulator', '.', '..', './potential_diffusion/simulator', '../potential_diffusion/simulator']
    
    found_simulator = False
    for sim_path in simulator_search_paths:
        project_files = [
            f'{sim_path}/core/geometry.py',
            f'{sim_path}/core/config.py',
            f'{sim_path}/core/dynamics.py',
        ]
        
        if all(Path(file_path).exists() for file_path in project_files):
            found_simulator = True
            print(f"✅ Found simulator files in: {sim_path}")
            for file_path in project_files:
                print(f"   ✅ {file_path}")
            
            # Ensure core module is importable
            core_path = Path(sim_path) / "core"
            if not (core_path / "__init__.py").exists():
                print(f"🔧 Creating missing __init__.py in {core_path}")
                (core_path / "__init__.py").touch()
            break
    
    if not found_simulator:
        print("❌ Missing required simulator files!")
        print("Searched in:", simulator_search_paths)
        print("Required files: core/geometry.py, core/config.py, core/dynamics.py")
        print("\nPlease ensure the simulator directory contains these files.")
        return False
    
    # Create required directories
    directories = [
        "./data/potential_diffusion",
        "./models/potential_diffusion", 
        "./logs/potential_diffusion",
        "./evaluation_results"
    ]
    
    for dir_path in directories:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"📁 Created directory: {dir_path}")
    
    print("✅ Environment setup complete!")
    return True

def quick_pipeline():
    """Run quick pipeline for testing/demo purposes."""
    print("🚀 Running QUICK pipeline (reduced data/epochs for testing)")
    print("=" * 70)
    
    # Step 1: Generate small dataset
    if not run_command(
        "python improved_data_generation.py",
        "Generating training data (quick mode)"
    ):
        return False
    
    # Step 2: Quick training (5 epochs)
    # Modify config for quick training
    quick_train_cmd = [
        "python", "-c", 
        """
import sys
sys.path.append('.')
from potential_config import cfg
cfg.num_epochs = 5
cfg.num_train_scenarios = 200
cfg.num_val_scenarios = 50
cfg.batch_size = 16
import pickle
with open('./quick_config.pkl', 'wb') as f:
    pickle.dump(cfg, f)
print('Quick config saved')
        """
    ]
    
    if not run_command(quick_train_cmd, "Preparing quick training config"):
        return False
    
    if not run_command(
        "python train_potential_diffusion.py",
        "Training diffusion model (5 epochs)"
    ):
        return False
    
    # Step 3: Test the model
    model_path = "./models/potential_diffusion/best_model.pt"
    if Path(model_path).exists():
        if not run_command(
            f"python test_obstacle_avoidance.py --model_path {model_path} --scenario simple --steps 200",
            "Testing obstacle avoidance"
        ):
            print("⚠️  Testing failed, but continuing...")
    
    print("\n🎉 Quick pipeline completed!")
    print(f"Model saved at: {model_path}")
    
    return True

def full_pipeline():
    """Run full pipeline with complete training."""
    print("🚀 Running FULL pipeline (complete training)")
    print("=" * 70)
    
    # Step 1: Generate full dataset
    if not run_command(
        "python improved_data_generation.py", 
        "Generating full training dataset"
    ):
        return False
    
    # Step 2: Full training
    if not run_command(
        "python train_potential_diffusion.py --wandb",
        "Training diffusion model (full)"
    ):
        return False
    
    # Step 3: Evaluation
    model_path = "./models/potential_diffusion/best_model.pt"
    if Path(model_path).exists():
        if not run_command(
            f"python evaluate_potential_diffusion.py --model_path {model_path} --test_composition --generate_gallery",
            "Evaluating trained model"
        ):
            print("⚠️  Evaluation failed, but continuing...")
        
        # Test obstacle avoidance
        if not run_command(
            f"python test_obstacle_avoidance.py --model_path {model_path} --scenario all",
            "Testing obstacle avoidance scenarios"
        ):
            print("⚠️  Obstacle testing failed, but continuing...")
    
    print("\n🎉 Full pipeline completed!")
    return True

def test_only_pipeline(model_path):
    """Test existing model."""
    print(f"🧪 Testing existing model: {model_path}")
    print("=" * 70)
    
    if not Path(model_path).exists():
        print(f"❌ Model not found: {model_path}")
        return False
    
    # Test obstacle avoidance
    if not run_command(
        f"python test_obstacle_avoidance.py --model_path {model_path} --scenario all",
        "Testing all obstacle avoidance scenarios"
    ):
        return False
    
    # Run evaluation if data exists
    test_data_path = "./data/potential_diffusion/test.pkl"
    if Path(test_data_path).exists():
        if not run_command(
            f"python evaluate_potential_diffusion.py --model_path {model_path} --generate_gallery",
            "Running evaluation on test set"
        ):
            print("⚠️  Evaluation failed, but continuing...")
    
    print("\n✅ Testing completed!")
    return True

def print_results_summary():
    """Print summary of generated files and results."""
    print("\n" + "=" * 70)
    print("📊 PIPELINE RESULTS SUMMARY")
    print("=" * 70)
    
    # Check generated files
    files_to_check = {
        "Training Data": "./data/potential_diffusion/train.pkl",
        "Validation Data": "./data/potential_diffusion/val.pkl", 
        "Test Data": "./data/potential_diffusion/test.pkl",
        "Trained Model": "./models/potential_diffusion/best_model.pt",
        "Training Logs": "./logs/potential_diffusion/",
        "Evaluation Results": "./evaluation_results/",
        "Test Visualizations": "./test_result_simple.png"
    }
    
    for description, path in files_to_check.items():
        if Path(path).exists():
            if Path(path).is_file():
                size = Path(path).stat().st_size
                size_mb = size / (1024 * 1024)
                print(f"✅ {description:20s}: {path} ({size_mb:.1f} MB)")
            else:
                num_files = len(list(Path(path).rglob("*")))
                print(f"✅ {description:20s}: {path} ({num_files} files)")
        else:
            print(f"❌ {description:20s}: {path} (not found)")
    
    # Instructions for next steps
    print("\n🎯 NEXT STEPS:")
    print("1. Check test visualizations (test_result_*.png)")
    print("2. Review training logs in ./logs/potential_diffusion/")
    print("3. Test with your own scenarios:")
    print("   python test_obstacle_avoidance.py --model_path ./models/potential_diffusion/best_model.pt --scenario corridor")
    print("4. Integrate with your simulator:")
    print("   from diffusion_integration import DiffusionRacingEnv")
    print("   env = DiffusionRacingEnv('./models/potential_diffusion/best_model.pt')")

def main():
    parser = argparse.ArgumentParser(description="Run Potential-Based Diffusion Pipeline")
    parser.add_argument('--quick', action='store_true', 
                       help='Run quick pipeline (reduced data/epochs for testing)')
    parser.add_argument('--full', action='store_true',
                       help='Run full pipeline (complete training)')
    parser.add_argument('--test-only', type=str, metavar='MODEL_PATH',
                       help='Test existing model at given path')
    parser.add_argument('--setup-only', action='store_true',
                       help='Only setup environment, don\'t run pipeline')
    
    args = parser.parse_args()
    
    print("🏁 Potential-Based Diffusion Motion Planning Pipeline")
    print("Based on Luo et al. (ICML 2024)")
    print("=" * 70)
    
    # Setup environment
    if not setup_environment():
        print("❌ Environment setup failed!")
        return 1
    
    if args.setup_only:
        print("✅ Environment setup completed!")
        return 0
    
    # Run appropriate pipeline
    success = False
    
    if args.quick:
        success = quick_pipeline()
    elif args.full:
        success = full_pipeline() 
    elif args.test_only:
        success = test_only_pipeline(args.test_only)
    else:
        # Default to quick pipeline
        print("No specific mode selected, running quick pipeline by default.")
        print("Use --help to see all options.")
        success = quick_pipeline()
    
    # Print results
    if success:
        print_results_summary()
        print("\n🎉 Pipeline completed successfully!")
        return 0
    else:
        print("\n❌ Pipeline failed!")
        return 1

if __name__ == "__main__":
    exit(main())