"""Why a relative action chunk must be anchored to the last issued command.

A position servo under load rests below its command. Suppose the policy is perfect
and asks for "no change". If the zero residual is added to the measured position,
the servo offset is subtracted again at every replan and the payload creeps down.
"""
import argparse

import numpy as np

from .scene import Scene, ramp


def hold(mass, execute, anchor, seconds=4., height=.24):
    """Lift once, then replay zero residuals. Return payload drop in millimetres."""
    if anchor not in ("issued", "measured") or execute < 1:
        raise ValueError("Unknown anchor or execution window")
    scene = Scene(mass)
    for command in ramp(scene.data.ctrl.copy(), scene.ik(0., height), 40):
        scene.step(command)
    for _ in range(40):
        scene.step(scene.data.ctrl.copy())
    start = scene.xz[1]
    offset = float(np.mean(scene.data.ctrl[[1, 3]] - scene.data.qpos[[1, 3]]))
    drops = []
    for tick in range(round(seconds * 25)):
        if tick % execute == 0:
            base = scene.data.ctrl if anchor == "issued" else scene.data.qpos[:4]
            command = base.copy() + np.zeros(4)  # the policy asks for no motion
        scene.step(command)
        drops.append(1000 * (start - scene.xz[1]))
    return 1000 * offset, np.array(drops)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print("kg,execute,anchor,servo_offset_mm,drop_after_1s_mm,drop_after_4s_mm")
    for mass in (2., 5., 10.):
        for execute in (5, 16):
            for anchor in ("issued", "measured"):
                offset, drop = hold(mass, execute, anchor)
                print(f"{mass:g},{execute},{anchor},{offset:.2f},{drop[24]:.1f},{drop[-1]:.1f}")


if __name__ == "__main__":
    main()
