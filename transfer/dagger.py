"""Failure-triggered dataset aggregation and replay on the reduced fixture."""
from dataclasses import dataclass
from collections import defaultdict

import numpy as np

from .scene import GOAL, ramp

JOINTS = [i for i in range(20) if i not in (7, 15)]


def continuous(previous, actions, post=True):
    """20-channel robot filter, units radians and normalized gripper opening."""
    a = np.asarray(actions)
    if a.ndim != 2 or not len(a) or a.shape[1] != 20 or not np.isfinite(a).all():
        return False
    delta = np.abs(np.diff(np.vstack([previous, a]), axis=0))
    excursion = np.abs(a[:40] - previous)
    return (delta[0, JOINTS].max() <= .038 and delta[0, [7, 15]].max() <= .12
            and delta[1:, JOINTS].max(initial=0) <= (.068 if post else .056)
            and delta[1:, [7, 15]].max(initial=0) <= .15
            and excursion[:, JOINTS].max() <= (.94 if post else .78)
            and excursion[:, 19].max() <= (.90 if post else .74))


def label_ticks(residual, turn, margin=3, horizon=40, ratio=.35, stride=8):
    """Start ticks whose correction label has a single meaning.

    Before `turn` the same image can precede a left or a right correction, and
    regression averages the two. After it, the residual must keep shrinking.
    """
    r = np.asarray(residual, float)
    if r.ndim != 1 or not np.isfinite(r).all() or (r < 0).any() or turn < 0:
        raise ValueError("Invalid residual")
    ticks = []
    for t in range(turn + margin, len(r) - horizon, stride):
        window = r[t:t+horizon+1]
        if window[0] > 0 and np.diff(window).max() <= 1e-9 and window[-1] <= ratio*window[0]:
            ticks.append(t)
    return ticks


@dataclass
class Window:
    family: str
    stream: str
    state: np.ndarray
    issued: np.ndarray
    commands: np.ndarray


def admit_robot_plan(family, train_families, previous, actions, replay, post=True):
    """Validate a proposed 20-channel correction via a caller's full robot simulator.

    replay returns a mapping with pre-action states and complete trajectory metrics.
    Only the training split may supply corrected examples.
    """
    if family not in train_families:
        raise ValueError("Held-out family")
    actions = np.asarray(actions)
    if len(actions) < 40 or not continuous(previous, actions, post):
        return []
    log = replay(actions.copy())
    if (log["error"] or log["illegal_substeps"] or not log["protocol"]
            or not np.isfinite([log["stable_s"], log["clearance_m"]]).all()
            or not np.isfinite(log["states"]).all()
            or not log["stable_s"] >= 2-1e-8
            or not log["clearance_m"] >= .008 or len(log["states"]) != len(actions)):
        return []
    return [Window(family, "post" if post else "pre", log["states"][t].copy(),
                   np.array(previous if t == 0 else actions[t-1]), actions[t:t+40].copy())
            for t in range(0, len(actions)-39, 8)]


ROBOT_MIX = (("N", 7), ("D", 2), ("DYN", 1), ("post", 6))


def sample_batch(bank, train_families, rng, mix=ROBOT_MIX):
    """Slot mix from the 10 kg recipe. Families, not individual frames, are split."""
    pools = defaultdict(list)
    for w in bank:
        if w.family not in train_families:
            raise ValueError("Unregistered training family")
        pools[w.stream].append(w)
    result = []
    for stream, count in mix:
        if not pools[stream]:
            raise ValueError(f"Empty stream: {stream}")
        result.extend(pools[stream][i] for i in rng.integers(len(pools[stream]), size=count))
    return result


def solve(snapshot, family, train_families, stream="post"):
    """Collect fixture training data only for registered families."""
    if family not in train_families:
        raise ValueError("Refusing to query a teacher on a held-out family")
    return fixture_reference(snapshot, family, stream)


def fixture_reference(snapshot, family, stream="probe"):
    """Generate a synthetic reference trajectory for training or isolated scoring."""
    for extra in (0., .025, .055, .09):
        sim = snapshot.fork()
        x = sim.xz[0]
        top = sim.rim + .045 + extra
        up, across, down = [sim.ik(*p) for p in ((x, top), (GOAL, top), (GOAL, .041))]
        plan = np.vstack([ramp(sim.data.ctrl, up, 30), ramp(up, across, 52),
                          ramp(across, down, 30), np.tile(down, (55, 1))])
        # These are linear slider commands (metres), not the 20-axis radian gate.
        if np.abs(np.diff(np.vstack([sim.data.ctrl, plan]), axis=0)).max() > .02:
            continue
        pending, stable = [], 0
        for i, cmd in enumerate(plan):
            if i % 8 == 0 and len(plan) - i >= 40:
                obs = np.r_[sim.data.qpos, sim.data.qvel, sim.rim, sim.model.body("bin").mass]
                pending.append(Window(family, stream, obs, sim.data.ctrl.copy(), plan[i:i+40].copy()))
            sim.step(cmd)
            bx, bz = sim.xz
            if sim.collision or (abs(bx - .23) <= .082 and bz - .045 - sim.rim < .008):
                break
            stable = stable + 1 if sim.settled() else 0
        else:
            if stable >= 50:
                return pending
    return []


def collect(scene, family, train_families, student, budget=160):
    """Roll in with the current student. Rewind to a pre-contact state on failure."""
    if family not in train_families:
        raise ValueError("Not a training family")
    history = []
    stable = 0
    for _ in range(budget):
        history.append(scene.fork())
        scene.step(student(scene))
        if scene.collision:
            break
        stable = stable + 1 if scene.settled() else 0
        if stable >= 50:
            return []
    for lag in (5, 10, 16, 24, len(history)):
        if len(history) >= lag:
            windows = solve(history[-lag], family, train_families)
            if windows:
                return windows
    return []


class LocalStudent:
    """Nonparametric student for inspecting dataset aggregation without a GPU.

    Use the original student outside the neighborhood of a verified correction.
    Inside, issue the first eight commands, then query the bank again.
    """
    def __init__(self, fallback, windows, radius=.022):
        self.fallback = fallback
        self.bank = windows
        self.radius = radius
        self.pending = []

    def __call__(self, scene):
        if self.pending:
            return self.pending.pop(0)
        if self.bank:
            def distance(w):
                pos = scene.data.qpos - w.state[:6]
                cmd = scene.data.ctrl - w.issued
                return np.linalg.norm(np.r_[pos, cmd, scene.rim-w.state[12],
                                             .001*(scene.model.body("bin").mass[0]-w.state[13])])
            nearest = min(self.bank, key=distance)
            if distance(nearest) <= self.radius:
                self.pending = list(nearest.commands[:8])
                return self.pending.pop(0)
        return self.fallback(scene)
