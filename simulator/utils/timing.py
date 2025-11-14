import numpy as np
import time
from core.config import cfg

class LapTimer:
    def __init__(self, start_pt):
        self.start_pt = np.array(start_pt)
        self.reset()

    def reset(self):
        self.lap_count = 0
        self.lap_start_time = time.time()
        self.total_start_time = time.time()
        self.last_lap_time = 0.0
        self.prev_dist = np.inf
        self.lap_traces = []

    def update(self, pos):
        d = np.linalg.norm(pos - self.start_pt)
        threshold = 2.0
        if self.prev_dist > threshold and d <= threshold:
            if time.time() - self.total_start_time > 2.0:
                self.lap_count += 1
                now = time.time()
                self.last_lap_time = now - self.lap_start_time
                self.lap_start_time = now
                print(f"🏁 Lap {self.lap_count}: {self.last_lap_time:.2f}s")
        self.prev_dist = d

    def collision(self, outer_wall, inner_wall):
        d_outer = np.min(np.linalg.norm(outer_wall - self.start_pt, axis=1))
        d_inner = np.min(np.linalg.norm(inner_wall - self.start_pt, axis=1))
        return min(d_outer, d_inner) < cfg.wall_collision_margin
