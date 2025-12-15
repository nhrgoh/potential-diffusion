# Potential Based Diffusion for Racing Trajectory Planning

This repository implements **Potential-Based Diffusion Motion Planning** for autonomous racing applications, inspired by the paper by Luo et al. ([arXiv:2407.06169](https://arxiv.org/pdf/2407.06169)).

## 🎯 **Overview**

The core idea is to learn an implicit potential energy landscape over trajectory, where a diffusion model predicts gradient updates that iteratively refine trajectories towards smooth, collision free racing paths.
- **Low energy** = Good racing trajectory (smooth, obstacle-free, on-track)
- **High energy** = Bad trajectory (collisions, off-track, jerky)

During inference, trajectories are refined by following learned, gradient updates:
```
q^{s-1} = q^s - γ∇E(q^s) + ξ
```
Interpretation:
- Model predicts update directions that behave like energy gradients
- These updates iteratively push trajectories toward safer, smoother solutions
- Different constraints (track geometry and obstacles) influence the refinement through contextual conditioning

## 🚀 **Complete Pipeline: Quick Start**

### **Installation**
```bash
# Clone or download the repository
# Install dependencies
pip install -r requirements.txt
```

## 🏗️ **Architecture**

### **Trajectory Refinement Network**
```python
class PotentialBasedDiffusionModel(nn.Module):
    # Input:
    #   trajectories: [B, T, D]
    #   timesteps:    [B]  (typically normalized to [0,1])
    #   context: optional dict with:
    #       'start_states': [B, D] or [B, 1, D]
    #       'goal_states' : [B, D] or [B, 1, D]
    #
    # Output:
    #   f_theta: [B, T, D]  (per-waypoint update / vector field)

    def forward(self, trajectories, timesteps, context=None):
        B, T, D = trajectories.shape

        t_emb = self.time_embed(timesteps.float().unsqueeze(-1))  # [B, C]

        h = self.input_proj(trajectories)                         # [B, T, C]
        h = h + self.pos_embed[:T].unsqueeze(0)                   # [B, T, C]
        h = h + t_emb.unsqueeze(1)                                # [B, T, C]

        # Start/goal conditioning injected into first/last waypoint tokens
        if context is not None:
            if "start_states" in context:
                start_feat = self.start_embed(context["start_states"])
                h[:, 0] = h[:, 0] + (start_feat.squeeze(1) if start_feat.ndim == 3 else start_feat)

            if "goal_states" in context:
                goal_feat = self.goal_embed(context["goal_states"])
                h[:, -1] = h[:, -1] + (goal_feat.squeeze(1) if goal_feat.ndim == 3 else goal_feat)

        h = self.transformer_layer(h)      # self-attention over the trajectory
        for layer in self.layers:          # residual MLP blocks
            h = h + layer(h)

        f_theta = self.vector_head(h)      # [B, T, D]
        return f_theta


```

### **Training Process**
1. **Generate training trajectories** Closed-loop rollouts are generated using the simulator’s baseline controller on the elliptical track. These trajectories are dynamically feasible but not treated as expert or optimal demonstrations,
2. **Add diffusion noise**: Gaussian noise is added to waypoint sequences according to a diffusion schedule `x_t = √ᾱ_t x_0 + √(1-ᾱ_t) ε`
3. **Train refinement network**: The model is trained to predict a per-waypoint update field that is consistent with the refinement direction implied by the diffusion corruption, following a score-matching style objective.
4. **Result**: The learned update field behaves like the gradient of an implicit potential, pointing corrupted trajectories toward smooth, collision-free paths.

### **Inference Process** 
1. **Initialize with warm start**: Trajectories are initialized near the racing line using fixed start and terminal anchor states, rather than from pure noise.
2. **Compute total refinement direction**: `At each diffusion step, the learned update field is combined with analytic gradient terms for obstacle avoidance, track boundaries, and smoothness.
3. **Iterative refinement**: Trajectories are updated using stochastic gradient steps while keeping the start and terminal anchor waypoints fixed
4. **Refine**: The refinement process produces smooth, on-track trajectories that avoid obstacles without relying on a fixed, hand-designed cost function.

## 📊 **Training Pipeline Features**

### **🎛️ Training Script (`train_potential_diffusion.py`)**
- Full training loop with periodic evaluation
- Visualization of generated training trajectories
- Tracking of loss and refinement quality metrics
- Model checkpointing and best-model selection
- Optional export of training data for analysis
- Command-line configuration of hyperparameters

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
FIXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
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

### **🖼️ Track Visualizations**
- **Track layout** with inner/outer boundaries and racing line
- **Generated trajectories** with success/failure color coding
- **Direction arrows** showing trajectory flow
- **Obstacles** with safety zones and avoidance radii
- **Detailed metrics** displayed on each plot

## ⚡ **Energy Composition**

During inference, trajectory refinement is guided by a combination of learned and analytic energy terms. The total energy used for gradient-based updates is:
```python
E_total = E_model 
        + w_obs · E_obstacles 
        + w_track · E_track 
        + w_smooth · E_smooth

```
where: 
- E_model
Implicit model energy derived from the diffusion network’s per-waypoint update field
(computed as a squared norm of predicted updates)

- E_obstacles
Analytic obstacle avoidance term based on distance to obstacle centers, with a configurable safety margin

- E_track
Analytic penalty for violations of inner and outer track boundaries

- E_smooth
Regularization term penalizing large waypoint-to-waypoint deviations to encourage smooth trajectories

The obstacle, track, and smoothness terms are not learned. They are combined with the model-derived energy during inference to stabilize refinement and enforce safety constraints.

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

## 🔬 **Model Details vs Paper**


| Component | Luo et al. (ICML 2024) | Our Implementation |
|---------|------------------------|-------------------|
| Backbone | U-Net + Transformer | Residual MLP-based trajectory network |
| Training scale | 48 horizon, 512 batch, ~2M iterations | 500 horizon, 16 batch, ~2K iterations |
| Energy form | \( E_{L2} = \tfrac12 \lVert f_\theta(x,t) \rVert^2 \) | Same L2-based energy construction |
| Training objective | Score-matching denoising | Score-matching style denoising objective |
| Sampling | Gradient-based diffusion refinement | Gradient-based refinement with warm start and analytic constraints |
y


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
