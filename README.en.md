# Bimanual Bin Transfer

[中文](README.md) · [Trial explorer](https://reyuri.github.io/bimanual-bin-transfer/explorer.html?lang=en) · [Implementation](IMPLEMENTATION.md) · [Evaluation notes](EVALUATION.md)

A **vision-language-action (VLA) training and closed-loop execution system** for automotive factory logistics. A humanoid takes a small bin from a 400, 540 or 680 mm shelf, lifts it with both arms over the rim of a larger container, sets it down and retracts.

<p align="center">
  <a href="https://reyuri.github.io/bimanual-bin-transfer/?lang=en#robot"><img src="assets/z1-h.gif" width="41%" alt="Planned ZDL Z1-H platform"></a>
  <a href="https://reyuri.github.io/bimanual-bin-transfer/?lang=en#sim"><img src="assets/expert.gif" width="55%" alt="Four views of a 5 kg expert trajectory in MuJoCo"></a>
</p>
<p align="center"><sub>Left: the planned ZDL Z1-H platform. Right: a 5 kg expert demonstration in MuJoCo. Click for full-speed video. Every policy result below comes from MuJoCo.</sub></p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig/results.en.dark.svg">
  <img src="assets/fig/results.en.light.svg" alt="Strict success of π0.5 alone, with Route 1 and with FastHarness across five benchmarks at 2, 5 and 10 kg">
</picture>

**Strict success** requires 800 ticks, task completion, no errors or illegal contacts, and at least two seconds of terminal stability. The static set has 40 scenes with three seeds each. The paired set runs 35 scenes once undisturbed and once with a lateral shift. The 10 kg Route 1 reference covers the first seed only.

### Six findings that changed the project

| Symptom | Evidence | Response |
|---|---|---|
| Low offline error, zero closed-loop successes | Same weights, new execution timing and sampling noise: **0/10 → 74/90** | [Execute 16 ticks per inference, scale initial noise by 0.6](#execution-timing-was-the-first-bottleneck) |
| Heavier bins sink | Anchored to measured joints, a 10 kg bin drops **26 – 68 mm per second** while asked to hold still | [Anchor each chunk to the last issued command](#anchoring-the-action-chunk) |
| The image contains the pose, the action ignores it | Linear probe error 3.4 mm, yet swapping the image moves actions by only 0.01 – 0.03 rad | [Route 1 takes over visual alignment before the grasp](#04route-1-visual-ik-and-policy-handoff) |
| More correction data, lower score | Development score fell from **29/60 to 18/60**. Labels before the turning decision contradict each other | [Sample only after the turn and while the residual shrinks](#dagger-corrections-and-label-timing) |
| The torso cannot straighten at 10 kg | About 49 N·m from the robot plus 54 N·m from the bin exceeds the 99 N·m limit | [Shorten the moment arm and unload on measured torque](#0610-kg-waist-torque-is-the-constraint) |
| Is the execution layer tied to one checkpoint? | With a different policy, 2 kg rises **96/120 → 120/120** and 5 kg **93/120 → 120/120** | [The harness transfers across policies](#does-it-survive-a-policy-swap) |

## 01　System architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig/system.en.dark.svg">
  <img src="assets/fig/system.en.light.svg" alt="Training loop and 25 Hz execution loop. Failed trials are replanned, replayed and returned to the training set">
</picture>

| Component | Specification |
|---|---|
| Platform | ZDL Z1-H wheeled humanoid · 20 DoF: two 7-axis arms, 4 waist axes, 2 grippers |
| Observation and control | Head and two wrist RGB cameras, 640 × 480 · 25 Hz commands · 1 ms physics step |
| Geometry | 400 × 300 × 148 mm bin into a 650 × 450 × 300 mm container |
| Conditions | Three shelf heights with varying poses, lighting, loads and lateral perturbations |

During training, the solver replans from states that precede a failure. Corrections enter the bank only after physics replay. During evaluation, grasp, lift, rest, release and retraction events show which phase failed.

## 02　Jetson Thor benchmarks and model choice

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig/thor.en.dark.svg">
  <img src="assets/fig/thor.en.light.svg" alt="Eager and fastest latency of five VLA models on Jetson Thor with their 540 mm pilot scores">
</picture>

Five candidates ran on a Jetson Thor T5000 at 120 W using 50 observations from one bimanual trajectory, three timed rounds after warmup and a batch size of one. The mean budget was **200 ms per action chunk**.

| Model | Fastest runtime | Mean latency | Peak sampled memory | Board power | Decision |
|---|---|---:|---:|---:|---|
| π0 | torch.compile | 119.8 ms | 7,306 MiB | 89 W | Advance |
| GR00T N1.7 | TensorRT | 124.0 ms | 8,002 MiB | 96 W | Advance |
| **π0.5** | **TensorRT / torch.compile** | **134.8 / 137.3 ms** | **6,562 / 7,688 MiB** | **92 / 90 W** | **Advance with both runtimes** |
| RDT-1B | TensorRT with cached text | 151.3 ms | 4,547 MiB | 102 W | Conditional |
| LingBot-VLA 2.0 · 6B MoE | FlashAttention + compile | 399.8 ms | 12,796 MiB | 73 W | Over budget |

π0 was faster, but π0.5 completed **16/20** pilot trials at 540 mm, against 6 for π0 and 1 for RDT-1B. π0.5 met both the latency and the task requirement and became the only policy we tuned further. Training budgets were unequal, and † GR00T had only an early diagnostic checkpoint, so the pilot supports this project's choice and is not a general ranking.

## 03　Training and closed-loop debugging

**π0.5 fine-tuning.** We froze the PaliGemma vision-language backbone and used flow matching to fine-tune all 18 Transformer blocks of the action expert, both action projections and the time-conditioning MLP. The fixed-shelf stage used 160 demonstrations, 69,066 windows of 40 steps and 8,634 updates. [Layer details and training settings](IMPLEMENTATION.md)

| Stage | Work | Outcome |
|---|---|---|
| 1 · Edge screening | Profile latency, memory and power | Four of five candidates advanced |
| 2 · Fixed shelf | Train the action expert and tune replanning | 16/20 under the original rules, 7/10 with wider perturbations |
| 3 · Multiple shelves | Collect and replay DAgger corrections at 2 kg | 105 of 136 failures corrected in one round, 888 windows |
| 4 · Visual IK | Track the bin, hand control to π0.5 after lift | 70/70 paired 2 kg trials lifted, 56/70 passed |
| 5 · 5 kg | Adjust grip, stage the lift, add FastHarness | 20 → 46 → 70 of 70 paired trials |
| 6 · 10 kg | Post-lift corrections, waist torque guard, lateral braking | 108/120 static, 34 scenes passed all three seeds |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig/execution.en.dark.svg">
  <img src="assets/fig/execution.en.light.svg" alt="Left: success of one checkpoint under different execution windows. Right: payload height under different chunk anchors at 10 kg">
</picture>

### Execution timing was the first bottleneck

The first π0.5 checkpoint had a joint error of 0.0052 rad over the first five steps, yet scored 0/10 when it replanned every five ticks. Bins left the shelf but tilted by 20° – 46°. Longer execution windows kept both arms inside one coordinated chunk and removed replanning seams. Scaling the initial flow-matching noise by 0.6 then reduced outlier samples. Nine seeds reached **74/90** on ten fixed development scenes, with 6/10 for the worst seed.

### Anchoring the action chunk

A position servo under load rests below its command, and that offset is what holds the weight. Adding a relative action to the **measured** joint angle discards the offset at every replan, so the bin sinks chunk by chunk. Anchoring to the **last issued command** holds it still. `python -m transfer.anchor` reproduces the effect on a reduced fixture in a few seconds.

### DAgger corrections and label timing

The teacher replans from a snapshot before the failure. After a full replay passes, 40-step windows are cut only from the corrected segment after takeover. The full system used seven or eight fixed offsets within 52 ticks of takeover, denser near the start. The reduced public code cuts one every eight ticks. An early version added corrections before the bin's turning decision, so one image could carry both a left and a right label, and regression drifted toward their average. The revised rule samples from three ticks after the turn and requires the residual to fall below 35% of its initial value within 40 steps. [Implementation](transfer/dagger.py)

## 04　Route 1: visual IK and policy handoff

A shifted bin moves both hand targets. The policy's visual features resolve that shift, with a linear probe error of 3.4 mm and 0.84°. Swapping the image still changed actions by only 0.01 – 0.03 rad, against 0.10 – 0.13 rad for swapping the joint state. Since the policy leaned on joint state, explicit geometry handles alignment before the grasp and returns control **after a stable initial lift**.

| Phase | Mechanism | Purpose |
|---|---|---|
| Localization | GlobalCornerNet → CornerNetV2 → PnP | Recover position and yaw from four corners, 2.49 mm mean error |
| Hover | RimNet measures the rim every 16 ticks, 0.44 ms per call | Reject outliers and delay descent while the bin moves |
| Grasp and lift | Joint IK for both targets in the bin frame | Keep the hands aligned through rotation and translation |
| Handoff | Fade out IK over 32 ticks at 2 kg and 24 at 5 and 10 kg | Avoid a target jump when the frozen policy resumes |

At 5 kg, successful shifted trials rose from **9** to **24** out of 35. At 2 kg, Route 1 lifted and seated the bin in **all 70** paired trials. Fourteen still failed strict scoring, which moved the problem to clearance, retraction and stability.

## 05　FastHarness: preview, monitoring and recovery

[FastHarness](https://arxiv.org/abs/2610.31427) schedules reviews by task stage, with separate paths for routine actions and supervised recovery. This project adapts that idea with a frozen policy, a **MuJoCo physics copy, contact state and waist torque**.

| Module | Action |
|---|---|
| Preview | Simulate the next execution window, then resample, slow down or truncate risky commands |
| Monitor and recover | Detect missed grasps, stalled lifts and waist saturation, then retreat, regrasp or straighten within a step budget |
| Active placement | Center before descending near a wall, check hand clearance after release and hold the final pose |

**2 kg · Low shelf.** R1 stalls in a deep bend. The assisted run straightens the torso, follows an arc and stays stable for **13.12 s**.

[![R1 and assisted lift at 2 kg](assets/2kg.gif)](https://reyuri.github.io/bimanual-bin-transfer/?lang=en#2kg)

**5 kg · High shelf.** R1 strikes a neighboring bin at 16.54 s and tilts by up to 52°. The assisted run clears the obstacle and stays stable for **13.60 s**.

[![R1 and assisted placement at 5 kg](assets/5kg.gif)](https://reyuri.github.io/bimanual-bin-transfer/?lang=en#5kg)

### Which actions changed the outcome?

| Paired trials | Fail → pass | Pass → fail | Scenes improved | Scene-level exact test | Gate rejects | Active placement |
|---|---:|---:|---:|---:|---:|---:|
| 2 kg | 14 | 0 | 10/35 | p = 0.002 | 0 | 24.3% |
| 5 kg | 24 | 0 | 17/35 | p < 0.001 | 9 | 27.0% |

The 2 kg gate rejected nothing, yet 14 more trials passed. Most of the gain comes from placement taking over before contact, which an interception count would miss. The reduced fixture agrees. Across three loads and three rim heights, direct execution always hits the rim, the gate alone always stops short, and adding placement always settles the bin.

### Does it survive a policy swap?

The Route 1 stack was replaced by a separate **visual-head policy**. Scenes, seed slots and the execution layer stayed the same.

| Payload | Visual-head policy | With FastHarness | Fail → pass | Scenes improved | Regrasps completed |
|---|---:|---:|---:|---:|---:|
| 2 kg | 96/120 | **120/120** | 24 | 9/40 | 21/21 |
| 5 kg | 93/120 | **120/120** | 27 | 9/40 | 18/18 |

Without the harness, 38 and 40 of the 40 scenes gave the same verdict on every seed. The scene decides the failure, so another seed does not help and the execution has to change. [Trial data](data/policy_swap.csv)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig/timeline.en.dark.svg">
  <img src="assets/fig/timeline.en.light.svg" alt="Median and quartile event times in the static set at 2, 5 and 10 kg">
</picture>

## 06　10 kg: waist torque is the constraint

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig/heavy.en.dark.svg">
  <img src="assets/fig/heavy.en.light.svg" alt="Success by shelf height across four iterations at 10 kg, and the outcome of all 120 trials by scene">
</picture>

Reaching a low shelf bends the torso deeply, and the robot's own weight loads the waist with about 49 N·m. Once the bin center is more than 0.46 m from the torso, a 10 kg bin adds about 54 N·m (an equivalent moment arm of about 0.55 m at the waist joint), beyond the 99 N·m motor limit. The result is hovering, timeouts or a forward tip. The simulator's bias term covers the robot only, so the guard reads **both bias and actual actuator torque**, then pulls the arms in and straightens the torso before saturation.

The first 40 trials rose from 20 to 28, 36 and 37 passes. All 12 remaining failures across three seeds involve the left rim, 11 of them on the low shelf. The 10 kg settings were tuned on these 40 scenes, so the score describes known layouts.

## 07　Code and reproduction

| File | Content |
|---|---|
| [transfer/finetune.py](transfer/finetune.py) | Action-expert tuning, relative-action calibration, weighted flow matching, EMA |
| [transfer/dagger.py](transfer/dagger.py) | Failure snapshots, teacher replanning, replay admission, label timing |
| [transfer/route1.py](transfer/route1.py) | Planar PnP, rim tracking, bimanual damped least squares IK, handoff |
| [transfer/harness.py](transfer/harness.py) · [supervisor.py](transfer/supervisor.py) | Physics preview, candidate ranking, placement, regrasp state machine |
| [transfer/anchor.py](transfer/anchor.py) · [ablate.py](transfer/ablate.py) | Anchor experiment, gate and placement ablation |
| [scripts/evaluate.py](scripts/evaluate.py) · [stats.py](scripts/stats.py) | Re-score 500 trials, scene-level intervals and paired tests |

~~~bash
python scripts/evaluate.py                 # re-score, standard library only
python scripts/stats.py                    # scene-level intervals and paired tests
python -m pip install -r requirements-sim.txt
python -m transfer.demo                    # reduced MuJoCo transfer, two correction rounds
python -m transfer.anchor                  # reproduce the anchoring failure
python -m transfer.ablate                  # preview gate against active placement
~~~

## Original deployment plan and limitations

**Original plan:** Deploy on Thor and Z1-H, replace simulator state with camera and proprioceptive estimates, and validate grasping, transfer, placement and recovery in a hardware loop.

**Limitation:** The project ended before the transfer loop could be tested on Z1-H hardware. FastHarness reads simulator ground truth and needs a physics copy, so a hardware version would first need state estimation.
