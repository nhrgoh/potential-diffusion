import numpy as np

def ellipse_perimeter(cx, cy, rx, ry, n):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = cx + rx * np.cos(t)
    y = cy + ry * np.sin(t)
    return x, y

def create_ellipse_walls(scale_x, scale_y, n,
                         outer_ratio=1.0, inner_ratio=0.8, mid_ratio=0.9):
    cx, cy = 0.0, 0.0
    outer_rx, outer_ry = scale_x * outer_ratio, scale_y * outer_ratio
    inner_rx, inner_ry = scale_x * inner_ratio, scale_y * inner_ratio
    mid_rx, mid_ry = scale_x * mid_ratio, scale_y * mid_ratio
    x_outer, y_outer = ellipse_perimeter(cx, cy, outer_rx, outer_ry, n)
    x_inner, y_inner = ellipse_perimeter(cx, cy, inner_rx, inner_ry, n)
    x_mid, y_mid = ellipse_perimeter(cx, cy, mid_rx, mid_ry, n)
    return x_outer, y_outer, x_inner, y_inner, x_mid, y_mid
