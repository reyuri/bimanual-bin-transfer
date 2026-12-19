"""Matched controller checks in the reduced fixture, independent of historical scores."""
from .scene import Scene
from .harness import run

MODES = {"direct": (False, False), "gate": (True, False),
         "place": (False, True), "gate+place": (True, True)}


def sweep():
    for mass in (2, 5, 10):
        for rim_mm in (95, 125, 160):
            for mode, (gate, place) in MODES.items():
                sim = Scene(mass, rim_mm/1000)
                ok, events = run(sim, gate=gate, placement=place, budget=200)
                outcome = ("settled" if ok else "contact" if sim.collision else
                           "blocked" if events.get("blocked") else "timeout")
                yield mass, rim_mm, mode, outcome, round(sim.data.time, 2)


if __name__ == "__main__":
    print("kg,rim_mm,mode,outcome,sim_seconds")
    for row in sweep():
        print(*row, sep=",")
