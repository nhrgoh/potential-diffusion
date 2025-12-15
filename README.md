# Potential Based Diffusion for Racing Trajectory Planning

This repository implements **Potential Based Diffusion Motion Planning** for autonomous racing applications, following the paper by Luo et al. ([arXiv:2407.06169](https://arxiv.org/pdf/2407.06169)).

## 🎯 **Overview**

The core idea is to learn an **energy function** `E_θ(trajectory, time, context)` where:
- **Low energy** = Good racing trajectory (smooth, obstacle-free, on-track)
- **High energy** = Bad trajectory (collisions, off-track, jerky)

During inference, we use **energy gradients** to guide trajectory optimization:
```
q^{s-1} = q^s - γ∇E(q^s) + ξ
```

This allows composable constraint handling by combining multiple energy terms.

## 🚀 **Complete Pipeline: Quick Start**

### **Installation**
```bash
# Clone or download the repository
# Install dependencies
pip install -r requirements.txt
```

## 🏗️ **Architecture**

### **Energy Function Model**
```python
class PotentialBasedDiffusionModel(nn.Module):
    # Input: [batch, trajectory_length, state_dim] + timesteps + context
    # Output: [batch] scalar energy per trajectory
    
    def forward(self, trajectories, timesteps, context):
        h = input_proj(trajectories) + pos_embed + time_embed(timesteps)
        # Add start/goal conditioning
        # Process through MLP layers with residuals
        energies = energy_head(h).sum(dim=1)  # Sum over trajectory
        return energies
```

### **Training Process**
1. **Generate synthetic data**: Smooth racing trajectories with obstacles
2. **Add noise**: Forward diffusion `x_t = √ᾱ_t x_0 + √(1-ᾱ_t) ε`
3. **Train denoiser**: `Loss = ||ε - ∇E_θ(x_t)||²` (Equation 4)
4. **Result**: Energy gradients point toward clean trajectories

### **Inference Process** 
1. **Initialize**: Start near racing line instead of pure noise
2. **Compose energies**: `E_total = E_model + w₁E_obstacles + w₂E_track + w₃E_smooth`
3. **Optimize**: Follow energy gradients with stochastic updates
4. **Refine**: Apply smoothing and enforce start/goal constraints

## 📊 **Training Pipeline Features**

### **🎛️ Training Script (`train_potential_diffusion.py`)**
- **Comprehensive training** with periodic evaluation
- **Training data visualization** - See what synthetic data looks like
- **Progress tracking** - 6-panel dashboard with loss, success rate, smoothness
- **Model checkpointing** - Regular saves + best model tracking
- **Data export** - Training data saved as `.pkl` files
- **Configurable** - All parameters adjustable via command line

### **📈 Training Outputs**
```
checkpoints/
├── training_data_samples.png          # Sample training data visualization
├── comprehensive_training_progress.png # 6-panel training dashboard
├── best_model.pt                      # Best performing model
├── trained_model.pt                   # Final model
├── checkpoint_epoch_0500.pt           # Regular checkpoints
├── latest_checkpoint.pt               # Resume from here
└── training_data/                     # Exported data
    ├── training_data_epoch_1000.pkl
    └── training_data_epoch_2000.pkl
```

## 🎯 **Inference Pipeline Features**

### **🏎️ Built-in Racing Scenarios**
1. **Four Corners** - Obstacles at each corner requiring smooth navigation
2. **Mixed Walls** - Obstacles on both inner and outer track walls  
3. **Dense Field** - Multiple overlapping obstacles for precision testing
4. **Slalom** - Alternating obstacles requiring weaving motion

### **📊 Comprehensive Analysis**
For each trajectory, the system computes:
- **Success metrics** - Collision-free, safe clearance, on-track
- **Performance metrics** - Speed, distance, acceleration
- **Quality metrics** - Smoothness (curvature), efficiency
- **Safety metrics** - Minimum clearance, track violations

### **🖼️ Professional Visualizations**
- **Track layout** with inner/outer boundaries and racing line
- **Generated trajectories** with success/failure color coding
- **Direction arrows** showing trajectory flow
- **Obstacles** with safety zones and avoidance radii
- **Detailed metrics** displayed on each plot

## ⚡ **Energy Composition**

```python
E_total = E_model + 8.0×E_obstacles + 2.0×E_track + 1.0×E_smooth
```

- **E_model**: Learned racing preferences from training
- **E_obstacles**: Exponential repulsion with configurable safety margin
- **E_track**: Boundary violation penalties (inner + outer walls)
- **E_smooth**: Acceleration magnitude penalty for realistic motion

## 🎛️ **Configuration & Tuning**

### **Track Parameters** (`config.py`)
```python
track_scale_x: 25.0          # Track width (50m total)
track_scale_y: 16.0          # Track height (32m total)
wall_inner_ratio: 0.75       # Inner boundary (18.75m radius)
wall_outer_ratio: 1.0        # Outer boundary (25m radius) 
mid_track_ratio: 0.88        # Racing line (22m radius)
trajectory_length: 500       # Number of waypoints
```

### **Training Parameters**
```python
# Architecture
hidden_dim: 128              # Model capacity
num_layers: 4                # Network depth
learning_rate: 2e-4          # Training rate

# Data generation
batch_size: 16               # Training batch size
max_epochs: 2000             # Training duration
```

### **Inference Parameters**
```python
# Energy weights (adjustable in code)
obstacle_weight: 8.0         # Avoidance strength
track_weight: 2.0            # Boundary enforcement
smoothness_weight: 1.0       # Motion quality

# Optimization
num_steps: 50                # Diffusion steps (quality vs speed)
safety_margin: 2.5           # Obstacle clearance distance
```

## 🔬 **Model Details vs Paper**

| Component | Paper | Our Implementation |
|-----------|-------|-------------------|
| **Backbone** | U-Net + Transformer | MLP with residuals |
| **Scale** | 48 horizon, 512 batch, 2M iter | 500 horizon, 16 batch, 2K iter |
| **Energy** | `E_L2 = ½||f_θ(x,t)||²` | ✅ Same L2 parameterization |
| **Training** | `||ε - ∇E_θ||²` | ✅ Same denoising objective |
| **Sampling** | `q^{s-1} = q^s - γε + ξ` | ✅ Same optimization process |

### **Key Adaptations for Racing**
- **Simplified architecture** for faster experimentation
- **Racing-specific initialization** (near racing line vs pure noise)
- **Track-aware energy functions** (elliptical boundaries)
- **Racing-quality post-processing** (smoothing for realistic motion)

## Usage

### Training

Train a potential-based diffusion model for racing trajectory generation:
```bash
python train_potential_diffusion.py \
    --epochs 200 \
    --batch_size 16 \
    --lr 2e-4 \
    --num_obstacles 3 \
    --major_axis 1.5 \
    --minor_axis 0.8 \
    --save_dir ./checkpoints_ellipse
```

**Arguments:**
| Argument | Description | Default |
|----------|-------------|---------|
| `--epochs` | Number of training epochs | 2000 |
| `--batch_size` | Training batch size | 16 |
| `--lr` | Learning rate | 2e-4 |
| `--num_obstacles` | Number of obstacles per training sample | 3 |
| `--major_axis` | Obstacle major axis (use same as minor for circles) | 1.0 |
| `--minor_axis` | Obstacle minor axis (use same as major for circles) | 1.0 |
| `--save_dir` | Directory to save checkpoints | ./checkpoints |

### Inference

Generate trajectories using a trained model:
```bash
python infer_potential_diffusion.py \
    --model ./checkpoints_circle/trained_model.pt \
    --scenario single_obstacle \
    --num_obstacles 5 \
    --major_axis 1.5 \
    --minor_axis 0.8 \
    --visualize \
    --save_dir ./results_circle
```

**Arguments:**
| Argument | Description | Default |
|----------|-------------|---------|
| `--model` | Path to trained model checkpoint | (required) |
| `--scenario` | Test scenario: `single_obstacle`, `double_obstacle`, `three_spread`, `slalom`, `dense_field`, `safe_test`, or `all` | all |
| `--num_obstacles` | Number of obstacles for evaluation | 3 |
| `--major_axis` | Obstacle major axis | 1.0 |
| `--minor_axis` | Obstacle minor axis | 1.0 |
| `--visualize` | Save trajectory visualizations | False |
| `--save_dir` | Directory to save results | ./results |

### Examples

**Train on circular obstacles:**
```bash
python train_potential_diffusion.py --major_axis 1.0 --minor_axis 1.0 --save_dir ./checkpoints_circle
```

**Train on elliptical obstacles:**
```bash
python train_potential_diffusion.py --major_axis 1.5 --minor_axis 0.8 --save_dir ./checkpoints_ellipse
```

**Evaluate with visualization:**
```bash
python infer_potential_diffusion.py --model ./checkpoints_circle/trained_model.pt --visualize --scenario all
```

## 📚 **References & Related Work**

- **Primary Paper**: [Potential Based Diffusion Motion Planning](https://arxiv.org/pdf/2407.06169) (Luo et al.)
- **Official Code**: [GitHub Repository](https://github.com/devinluo27/potential-motion-plan-release)
- **Diffusion Models**: [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- **Energy-Based Models**: [Energy-Based Models](https://arxiv.org/abs/1903.05033)
- **Racing Applications**: Motion planning, autonomous driving, trajectory optimization
