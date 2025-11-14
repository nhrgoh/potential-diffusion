import math
import numpy as np
from dataclasses import dataclass
from core.config import cfg

@dataclass
class VehicleState:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    v: float = 0.0

class LongitudinalPI:
    def __init__(self, kp, ki):
        self.kp, self.ki = kp, ki
        self.i = 0.0
    def step(self, target, now, dt):
        e = target - now
        self.i += e * dt
        return np.clip(self.kp * e + self.ki * self.i, -2.0, 2.0)

class PurePursuit:
    def __init__(self, L):
        self.L = L
    def steer(self, s: VehicleState, target_xy: np.ndarray):
        dx, dy = target_xy[0] - s.x, target_xy[1] - s.y
        cy, sy = math.cos(s.yaw), math.sin(s.yaw)
        x_v = dx * cy + dy * sy
        y_v = -dx * sy + dy * cy
        Ld = math.hypot(x_v, y_v)
        if Ld < 1e-6:
            return 0.0
        steer = math.atan2(2.0 * self.L * y_v, Ld**2)
        return np.clip(steer, -cfg.max_steer, cfg.max_steer)

class BicycleModel:
    def __init__(self, L):
        self.L = L
    def step(self, s: VehicleState, steer: float, accel: float, dt: float):
        s.x += s.v * math.cos(s.yaw) * dt
        s.y += s.v * math.sin(s.yaw) * dt
        s.yaw += (s.v / max(0.001, self.L)) * math.tan(steer) * dt
        s.v = max(0.0, s.v + accel * dt)
