import numpy as np
import time
from utils.visualization import RaceVisualizer
from core.config import cfg
from core.geometry import create_ellipse_walls
from core.dynamics import VehicleState, BicycleModel, PurePursuit, LongitudinalPI
from core.potential_field import PotentialFieldPlanner
from utils.timing import LapTimer

class Simulator:
    def __init__(self):
        xo, yo, xi, yi, xm, ym = create_ellipse_walls(
            cfg.track_scale_x, cfg.track_scale_y, cfg.track_points,
            cfg.wall_outer_ratio, cfg.wall_inner_ratio, cfg.mid_track_ratio)
        self.outer_wall = np.stack([xo, yo], axis=1)
        self.inner_wall = np.stack([xi, yi], axis=1)
        self.mid_track = np.stack([xm, ym], axis=1)
        start = np.array([xm[0], ym[0]])

        self.state = VehicleState(start[0], start[1], np.pi, 0.0)
        self.model = BicycleModel(cfg.wheelbase)
        self.pp = PurePursuit(cfg.wheelbase)
        self.longi = LongitudinalPI(cfg.kp_v, cfg.ki_v)
        self.planner = PotentialFieldPlanner(self.outer_wall, self.inner_wall, self.mid_track)
        self.timer = LapTimer(start)
        self.vis = RaceVisualizer(self.outer_wall, self.inner_wall, self.mid_track, start)
        self.done = False

    def step(self):
        if self.done:
            return
        pos = np.array([self.state.x, self.state.y])
        target, _ = self.planner.compute_target(pos)
        steer = self.pp.steer(self.state, target)
        accel = self.longi.step(cfg.target_speed, self.state.v, cfg.dt)
        self.model.step(self.state, steer, accel, cfg.dt)
        self.timer.update(pos)
        if self.timer.collision(self.outer_wall, self.inner_wall):
            self.done = True
        self.vis.update(self.state, self.timer)

    def run(self, frames=6000):
        self.vis.animate(self, frames)
