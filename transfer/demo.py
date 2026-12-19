"""Run the standalone physics example without checkpoints or a renderer."""
from .scene import Scene, GOAL, ramp
from .harness import run
from .dagger import LocalStudent, collect


def straight_policy(scene):
    target = scene.ik(GOAL, .041)
    return ramp(scene.data.ctrl, target, 40)[7]


def main():
    for mass in (2., 5., 10.):
        baseline, _ = run(Scene(mass), assisted=False)
        assisted, events = run(Scene(mass))
        print(f"{mass:g} kg | straight={baseline} guarded={assisted} | {events}")
        if baseline or not assisted:
            raise RuntimeError("Unexpected physics regression")
    bank = []
    families = {"nominal", "tall"}
    for family, rim in (("nominal", .125), ("tall", .16)):
        student = LocalStudent(straight_policy, bank)
        windows = collect(Scene(rim=rim), family, families, student)
        if not windows:
            raise RuntimeError("No verified correction for the fixture")
        bank.extend(windows)
        # Re-evaluate all seen families after each update, without a safety layer.
        for name, h in (("nominal", .125), ("tall", .16)):
            if family == "nominal" and name == "tall":
                continue
            sim = Scene(rim=h)
            updated = LocalStudent(straight_policy, bank)
            stable = 0
            for _ in range(200):
                sim.step(updated(sim))
                stable = stable + 1 if sim.settled() else 0
                if sim.collision or stable >= 50:
                    break
            print(f"bank={len(bank)} H40 windows | train replay {name}: stable={stable} ticks")
            if stable < 50:
                raise RuntimeError("Correction replay regression")


if __name__ == "__main__":
    main()
