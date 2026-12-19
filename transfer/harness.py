"""Preview only the execution window. Never write speculative states to live data."""
from dataclasses import dataclass

import numpy as np

from .scene import GOAL, ramp


@dataclass
class Review:
    safe_steps: int
    clearance: float
    reason: str


def preview(scene, chunk, execute=16):
    chunk = np.asarray(chunk)
    if execute <= 0 or chunk.ndim != 2 or chunk.shape[1] != 4 or len(chunk) < execute:
        raise ValueError("Expected at least one complete [execute,4] control window")
    sim = scene.fork()
    margin = float("inf")
    for i, cmd in enumerate(chunk[:execute]):
        if not np.isfinite(cmd).all() or np.any(cmd < -.05) or np.any(cmd > [.55, .30]*2):
            return Review(i, margin, "bounds")
        sim.step(cmd)
        x, z = sim.xz
        margin = min(margin, max(abs(x-.23)-.082, z-.045-sim.rim))
        if sim.collision:
            return Review(i, margin, "contact")
    return Review(min(execute, len(chunk)), margin, "ok")


def select(scene, proposal, alternatives=(), execute=16):
    proposal = np.asarray(proposal)
    if execute <= 0 or len(proposal) < execute:
        raise ValueError("Incomplete execution window")
    first = preview(scene, proposal, execute)
    if first.reason == "ok":
        return "policy", proposal[:execute]
    # Derived slow path plus any fresh samples supplied by the policy.
    idx = np.arange(len(proposal))
    slow = (proposal[idx//2] + proposal[(idx+1)//2]) / 2
    candidates = [("policy", proposal), ("slow", slow)]
    candidates.extend(("resample", plan) for plan in alternatives if len(plan) >= execute)
    best = None
    for name, plan in candidates:
        verdict = preview(scene, plan, execute)
        rank = (verdict.reason == "ok", verdict.safe_steps, round(verdict.clearance, 3))
        if best is None or rank > best[0]:
            best = rank, name, plan, verdict
    _, name, plan, verdict = best
    if verdict.reason == "ok":
        return name, plan[:execute]
    n = max(0, verdict.safe_steps - 1)
    return ("truncate" if n else "blocked"), plan[:n]


def place(scene, clearance=.045):
    """Reduced post-grasp controller. Re-evaluate the phase at every control tick."""
    x, z = scene.xz
    top = scene.rim + .045 + clearance
    if x < GOAL - .006 and z < top - .009:
        stage, destination = "lift", (x, top + .01)
    elif x < GOAL - .006:
        stage, destination = "center", (GOAL, top + .01)
    else:
        stage, destination = "lower", (GOAL, .041)
    target = scene.ik(*destination)
    cmd = scene.data.ctrl + np.clip(target - scene.data.ctrl, -.012, .012)
    return stage, cmd


def run(scene, assisted=True, budget=200, *, gate=None, placement=None):
    """Same straight-line proposal in all modes. Without a gate, PLACE starts at reset."""
    gate = assisted if gate is None else gate
    placement = assisted if placement is None else placement
    counts = {}
    holding = 0
    takeover = placement and not gate
    ticks = 0
    while ticks < budget:
        if not takeover:
            chunk = ramp(scene.data.ctrl.copy(), scene.ik(GOAL, .041), 40)
            if gate:
                mode, plan = select(scene, chunk)
                if mode != "policy":
                    counts["rejected"] = counts.get("rejected", 0) + 1
                    if placement:
                        takeover = True
                        continue
                    if not len(plan):
                        counts["blocked"] = 1
                        return False, counts
            else:
                mode, plan = "policy", chunk[:16]
        elif scene.settled():
            mode, plan = "hold", [scene.data.ctrl.copy()]
        else:
            mode, cmd = place(scene)
            plan = [cmd]
        for command in plan[:budget-ticks]:
            scene.step(command)
            ticks += 1
            counts[mode] = counts.get(mode, 0) + 1
            if scene.collision:
                return False, counts
            holding = holding + 1 if scene.settled() else 0
            if holding >= 50:
                return True, counts
    return False, counts
