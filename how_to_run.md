## How to Run
### Training with Circles (baseline)
`python train_potential_diffusion.py --epochs 2000 --major_axis 1.0 --minor_axis 1.0 --save_dir ./checkpoints_circle`

### Training with Ellipses
`python train_potential_diffusion.py --epochs 2000 --major_axis 1.5 --minor_axis 0.8 --save_dir ./checkpoints_ellipse`

This creates ellipses with:

Major axis = 1.5 (along track tangent)
Minor axis = 0.8 (along radial direction)

### Inference with Circles
`python infer_potential_diffusion.py --model ./checkpoints_circle/trained_model.pt --major_axis 1.0 --minor_axis 1.0 --visualize --save_dir ./results_circle`

### Inference with Ellipses
`python infer_potential_diffusion.py --model ./checkpoints_ellipse/trained_model.pt --major_axis 1.5 --minor_axis 0.8 --visualize --save_dir ./results_ellipse`

## Comparison Metric
The primary comparison metric is Min Clearance (in meters).

How it's calculated:

For each point on the trajectory, compute the signed distance to each ellipse boundary
For an ellipse centered at (obs_x, obs_y) with semi-axes (a, b) rotated by angle θ:
Transform point to ellipse-local coordinates: rotate by -θ
Compute effective radius in direction of point: r_eff = 1/sqrt((cos(α)/a)² + (sin(α)/b)²)
Signed distance = ||point - center|| - r_eff
Minimum clearance = smallest signed distance across all trajectory points and all obstacles
Positive clearance = no collision; Negative = collision
Additional metrics:

Path Deviation: How much longer the avoidance path is vs ideal racing line (1.0 = perfect)
Smoothness: Average acceleration magnitude (lower = smoother)
Comparing shapes:
Run inference with same scenarios using both shapes, then compare:

Higher min clearance = safer margins
Lower path deviation = less detour
Similar smoothness = comparable trajectory quality