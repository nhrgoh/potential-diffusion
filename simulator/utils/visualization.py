import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import math, time
from core.config import cfg

class RaceVisualizer:
    def __init__(self, outer_wall, inner_wall, mid_track, start_pt):
        self.outer_wall = outer_wall
        self.inner_wall = inner_wall
        self.mid_track = mid_track
        self.start_pt = start_pt
        self.fig, self.ax = plt.subplots(figsize=(10, 8))
        self.ax.set_aspect('equal')
        pad = 0.2 * max(cfg.track_scale_x, cfg.track_scale_y)
        self.ax.set_xlim(-cfg.track_scale_x - pad, cfg.track_scale_x + pad)
        self.ax.set_ylim(-cfg.track_scale_y - pad, cfg.track_scale_y + pad)
        self.ax.plot(outer_wall[:,0], outer_wall[:,1], 'k', lw=2)
        self.ax.plot(inner_wall[:,0], inner_wall[:,1], 'k', lw=2)
        self.ax.plot(mid_track[:,0], mid_track[:,1], 'r--', lw=1.2)
        self.start_plot = self.ax.plot([start_pt[0]], [start_pt[1]], 'go', ms=8, label='Start A')[0]
        self.body_plot, = self.ax.plot([], [], 'o', color='tab:blue', ms=7)
        self.traj_x, self.traj_y = [], []
        self.text = self.ax.text(0.02, 0.97, '', transform=self.ax.transAxes,
                                 fontsize=12, verticalalignment='top', bbox=dict(facecolor='white', alpha=0.7))
        self.ax.legend(loc='upper right')

    def update(self, state, timer):
        self.traj_x.append(state.x)
        self.traj_y.append(state.y)
        self.body_plot.set_data([state.x], [state.y])
        # plot trajectory as points (avoid replotting entire heavy line repeatedly)
        self.ax.plot([state.x], [state.y], 'b.', ms=2)
        lap_time = time.time() - timer.lap_start_time
        self.text.set_text(f"Laps: {timer.lap_count}\nLap Time: {lap_time:.2f}s")

    def animate(self, sim, frames):
        def update(_):
            sim.step()
        ani = FuncAnimation(self.fig, update, frames=frames, interval=int(cfg.dt*1000), blit=False)
        plt.show()
