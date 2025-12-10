import numpy as np
from core.config import cfg

class PotentialFieldPlanner:
    def __init__(self, outer_pts: np.ndarray, inner_pts: np.ndarray, mid_pts: np.ndarray):
        self.outer_pts = outer_pts
        self.inner_pts = inner_pts
        self.mid_pts = mid_pts

    def _repulsive(self, pos):
        walls = np.vstack([self.outer_pts, self.inner_pts])
        diffs = pos[None, :] - walls
        dists = np.linalg.norm(diffs, axis=1)
        mask = dists < cfg.rep_radius
        F = np.zeros(2)
        if np.any(mask):
            d = np.maximum(dists[mask], 1e-6)
            mags = cfg.k_rep * ((1.0 / d) - (1.0 / cfg.rep_radius)) / (d**2)
            dirs = diffs[mask] / d[:, None]
            F = np.sum(mags[:, None] * dirs, axis=0)
        return F

    def _attractive_to_mid(self, pos):
        diffs = self.mid_pts - pos
        dists = np.linalg.norm(diffs, axis=1)
        idx = int(np.argmin(dists))
        vec = self.mid_pts[idx] - pos
        F_att = cfg.k_att * vec
        next_idx = (idx + 1) % len(self.mid_pts)
        tangent = self.mid_pts[next_idx] - self.mid_pts[idx]
        if cfg.clockwise:
            tangent = -tangent
        tangent_unit = tangent / (np.linalg.norm(tangent) + 1e-6)
        return F_att, self.mid_pts[idx], tangent_unit

    def compute_target(self, pos):
        F_rep = self._repulsive(pos)
        F_att, nearest_mid, tangent_unit = self._attractive_to_mid(pos)
        F_total = F_att + F_rep
        normF = np.linalg.norm(F_total)
        dir_vec = np.zeros(2) if normF < 1e-6 else F_total / normF
        dir_tang = tangent_unit
        target = pos + cfg.tangential_strength * dir_tang + 0.8 * dir_vec
        return target, nearest_mid
