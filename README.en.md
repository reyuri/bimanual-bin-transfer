# Bimanual Bin Transfer

[中文](README.md) · [Evaluation](EVALUATION.md) · [Episode data](data/rollouts.csv)

A two-arm robot picks a bin from a shelf, clears the rim of a receiving container, releases the load and retracts both hands in MuJoCo. On the 5 kg static benchmark, strict success rose from **31.7%** with π0.5 to **75%** with visual IK and **100%** with FastHarness. The full system reached **90% at 10 kg**.

![Low shelf comparison](assets/2kg.gif)

**2 kg · 401 mm shelf.** The baseline stalls during lift. The assisted controller straightens the torso to reduce the moment arm, carries the bin along an arc and finishes with 13.12 seconds of stability. [Three-camera replay](assets/2kg-three-views.mp4)

## Archived benchmark

The full controller used simulator poses, contacts and joint loads. This repository supports score reconstruction and separate reduced experiments. It does not contain the original robot, visual networks or pretrained weights.

![System comparison and per-scene 10 kg results](assets/results.png)

| Benchmark | π0.5 | Visual IK + π0.5 (R1) | R1 + FastHarness |
|---|---:|---:|---:|
| 2 kg static | 61/120 | 113/120 | **120/120** |
| 5 kg static | 38/120 | 90/120 | **120/120** |
| 10 kg static, first seed | — | 20/40 | **37/40** |
| 10 kg static, three seeds | — | — | **108/120** |
| 2 kg lateral shift, ±20 mm | — | 29/35 | **35/35** |
| 5 kg lateral shift, ±20 mm | 9/35 | 24/35 | **35/35** |

Static evaluation uses 40 scenes × 3 seeds per load. Shift rows exclude stationary controls. Strict success requires a full 800-step episode, task completion, no errors or illegal contacts and at least two seconds of final stability. Some scenes informed tuning. Results describe this simulation benchmark.

![5 kg collision versus controlled placement](assets/5kg.gif)

**5 kg · 685 mm shelf.** At 16.54 s the baseline strikes a neighboring bin and tilts by up to 52°. The assisted run clears the obstacle and settles for 13.60 s. Both previews show separate runs at 2× speed. [Three-camera replay](assets/5kg-three-views.mp4)

## Engineering stages

1. **Learn coordinated motion.** Validate [expert trajectories](assets/expert-views.mp4) in MuJoCo and capture head and wrist RGB at 25 Hz. Fine-tune the π0.5 action expert on 18 joint residuals anchored to the last issued command and two absolute gripper openings. Execute 16 of 40 predicted steps with a five-step crossfade.
2. **Improve grasp alignment.** Collect failed training states and replay solver corrections before adding them to supervised training. One 2 kg round yielded 888 correction windows. Visual keypoints, PnP, rim tracking and bimanual IK guide the grasp and initial lift. At 5 kg, lifts rose from 62 to 120 out of 120, yet only 90 runs passed strict scoring.
3. **Control placement.** Preview candidate actions in a physics copy and intervene on overload, stalled motion or approach to the rim. Across 70 paired 2 kg trials, the gate rejected zero actions while active placement accounted for 24.3% of steps. Success increased from 56 to 70. All 500 final runs used active placement. Individual module effects still require ablations.
4. **Scale to 10 kg.** Mix post-lift corrections with recent successful trajectories and base demonstrations. Penalize joint-limit violations. Shorten the load moment arm and brake lateral motion before descent. First-seed success progressed from 20 to 28, 36 and finally 37 out of 40. Across seeds, 34 scenes passed all three times.

## Run the core components

[Expert tuning](transfer/finetune.py) · [DAgger](transfer/dagger.py) · [Visual IK](transfer/route1.py) · [Physics preview](transfer/harness.py) · [Recovery supervisor](transfer/supervisor.py)

~~~bash
python -m pip install -r requirements-sim.txt
python -m transfer.demo
python -m transfer.ablate
~~~

Across nine deterministic fixture settings, the gate alone stopped before contact in all nine. Both immediate placement and preview-triggered placement completed all nine. This check does not establish an advantage over immediate placement.

The standalone MuJoCo fixture starts with a constrained grasp. A straight transfer hits a rim. A physics preview triggers lift, centering and descent. Two correction rounds replay seen training conditions. This fixture is separate from the benchmark. See [implementation notes](IMPLEMENTATION.md) for the CPU training exercise and the OpenPI model interface.

## Reproduce the analysis

~~~bash
python scripts/evaluate.py
python -m unittest discover -s scripts
~~~

The two scoring commands use Python 3.9+ standard library only. See [scope and data](EVALUATION.md) for chart dependencies and limitations. Training assets and weights are excluded.

**Next steps.** Investigate left-rim clearance on low shelves, which account for 11 of the 12 heavy-load failures. Separate gate and placement effects on fresh scenes. Replace simulator state with sensor estimates and measure end-to-end latency against a 40 ms budget before hardware trials.
