"""Portable decision layer extracted from the heavy-load execution loop.

The caller supplies measured features and executes each returned primitive via
a robot-specific planner. Values here describe the reference simulation only.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Telemetry:
    step: int
    grasped: bool
    on_source: bool
    floor: bool = False
    over_opening: bool = False
    stable_s: float = 0.
    hand_clearance: float = 0.
    tilt_deg: float = 0.
    distance_xy: float = float("inf")
    above_rim: float = float("inf")
    above_source: float = 0.
    waist_bias: float = 0.
    waist_torque: float = 0.
    empty_lift: bool = False
    bad_closes: int = 0
    blocked: bool = False


@dataclass
class Supervisor:
    best_xy: float = float("inf")
    best_z: float = -float("inf")
    stalled: int = 0
    retries: int = 0
    recovery_ticks: int = 0
    place_ticks: int = 0
    phase: str = ""

    def decide(self, t):
        if self.phase == "stop":
            return "stop"
        if t.stable_s >= 2 or (t.stable_s >= .12 and t.hand_clearance >= .035):
            self.phase = ""
            return "hold"
        if self.phase:
            return self.phase
        if t.on_source and not t.grasped and (t.empty_lift or t.step >= 260 or t.bad_closes >= 2):
            if self.retries >= 2 or self.recovery_ticks >= 420:
                return "stop"
            self.retries += 1
            self.phase = "open"
            return self.phase
        if self.place_ticks >= 680:
            return "stop"
        if t.floor and t.over_opening and t.tilt_deg <= 3.5:
            return "release_retract"
        if not t.grasped or t.floor:
            self.stalled = 0
            self.best_xy, self.best_z = float("inf"), -float("inf")
            return "policy"
        if t.distance_xy <= self.best_xy-.02 or t.above_source >= self.best_z+.02:
            self.best_xy = min(self.best_xy, t.distance_xy)
            self.best_z = max(self.best_z, t.above_source)
            self.stalled = 0
        else:
            self.stalled += 1
        near = t.distance_xy <= .22 and t.above_rim <= .16
        loaded = t.waist_bias < -74 or (not t.on_source and t.waist_torque < -92)
        if (self.place_ticks or self.retries or t.blocked or self.stalled >= 3
                or t.over_opening or near or loaded or t.step >= 480):
            return "place"
        return "policy"

    def account(self, action, ticks, completed=True):
        """Call after each executed primitive. Completion is supplied by feedback."""
        if self.phase == "stop" or action == "stop":
            raise ValueError("Cannot execute a stop decision")
        if ticks <= 0:
            raise ValueError("Expected positive elapsed ticks")
        if self.phase:
            if action != self.phase:
                raise ValueError("Recovery phase mismatch")
            self.recovery_ticks += ticks
            if self.recovery_ticks >= 420:
                self.phase = "stop"
            elif completed:
                self.phase = {"open": "lift", "lift": "align", "align": "descend",
                              "descend": "close", "close": ""}[action]
        elif action in {"place", "release_retract"}:
            self.place_ticks += ticks
