"""Route 1: geometry after corner detection, tracking and bounded handoff."""
from dataclasses import dataclass

import numpy as np


def planar_pose(xy, pixels, intrinsics):
    """Calibrated planar PnP via homography, with ordered, undistorted corners.

    xy is in the bin plane (metres). Return camera_from_bin (R, t).
    """
    xy, pixels = map(lambda a: np.asarray(a, dtype=float), (xy, pixels))
    if xy.shape != pixels.shape or xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 4:
        raise ValueError("Need at least four matched planar points")
    rays = np.linalg.solve(intrinsics, np.c_[pixels, np.ones(len(xy))].T).T
    system = []
    for (x, y), (u, v, w) in zip(xy, rays):
        p = np.array([x, y, 1.])
        system.extend([np.r_[w*p, np.zeros(3), -u*p], np.r_[np.zeros(3), w*p, -v*p]])
    if np.linalg.matrix_rank(system) < 8:
        raise ValueError("Degenerate corner geometry")
    h = np.linalg.svd(system)[2][-1].reshape(3, 3)
    h *= np.sign(h[2, 2]) * 2 / sum(np.linalg.norm(h[:, j]) for j in (0, 1))
    a, b, t = h.T
    u, _, vt = np.linalg.svd(np.column_stack([a, b, np.cross(a, b)]))
    r = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    if np.any(xy @ r[2, :2] + t[2] <= 0):
        raise ValueError("Bin plane behind camera")
    return r, t


def grasp_targets(rotation, center, half_span):
    """Two targets rigidly attached to opposite sides of the bin."""
    return np.array([[0., half_span, 0.], [0., -half_span, 0.]]) @ rotation.T + center


@dataclass
class RimTracker:
    """Measured displacement is relative to the initial rim estimate."""
    base: int = 160
    offset: float = 0.
    delay: int = 0

    def update(self, tick, delta_mm):
        due = self.base + self.delay
        if 80 <= tick <= due and abs(delta_mm) <= 30:
            value = delta_mm / 1000 if abs(delta_mm) >= 4.5 else 0.
            if tick == due and self.delay < 32 and abs(value - self.offset) >= .0035:
                self.delay += 16
            self.offset = value
        return self.offset, self.base + self.delay


def solve_ik(fk_jac, initial, targets, lower, upper, damping=.06, tol=1e-4):
    """Stack both hand Jacobians, including any shared columns such as waist."""
    q = np.array(initial, dtype=float)
    for _ in range(100):
        positions, jac = fk_jac(q)
        err = (targets - positions).reshape(-1)
        if np.max(np.abs(err)) < tol:
            return q
        j = jac.reshape(len(err), -1)
        dq = j.T @ np.linalg.solve(j @ j.T + damping**2 * np.eye(len(err)), err)
        q = np.clip(q + np.clip(dq, -.042, .042), lower, upper)
    raise ValueError("Unreachable bimanual target")


def handoff(ik, policy, fraction):
    """Linearly transfer command authority after lift, in absolute coordinates."""
    u = np.clip(fraction, 0., 1.)
    return ik + u*(policy-ik)


def route_chunk(height, tick, descent, previous, ik_path, policy, limits):
    """Compose 20-channel absolute commands from robot-specific waypoints and VLA.

    ik_path is [H,18] in joint order. The caller must solve entry, hover,
    descent and lift poses for its own calibrated geometry.
    """
    close = {400: .12, 540: .12, 680: .14}[height]
    end = descent + 80 + {400: 80, 540: 64, 680: 0}[height]
    j = [i for i in range(20) if i not in (7, 15)]
    out = np.array(policy, dtype=float, copy=True)
    if (out.shape != (len(ik_path), 20) or np.shape(ik_path) != (len(out), 18)
            or np.shape(previous) != (20,)):
        raise ValueError("Expected matching IK and policy horizons")
    if not all(np.isfinite(x).all() for x in (previous, ik_path, out)):
        raise ValueError("Non-finite IK or policy input")
    last = np.asarray(previous)[j]
    for i, q in enumerate(ik_path):
        t = tick + i
        if t >= end:
            break
        last = np.clip(last + np.clip(q-last, -.042, .042), *limits)
        ik = np.zeros(20)
        ik[j] = last
        u = np.clip((t - descent - 19) / 20., 0., 1.)
        ik[[7, 15]] = 1. + (close - 1.) * u*u*(3-2*u)
        out[i] = handoff(ik, policy[i], (t-end+24) / 24.)
    return out
