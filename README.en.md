# Bimanual Bin Transfer

[中文](README.md)

A **vision-language-action (VLA) training and closed-loop execution system** for automotive factory logistics. A wheeled humanoid picks up a bin from shelves of varying heights, lifts it over the rim of a larger container, sets it down and retracts both arms.

<p align="center">
  <a href="https://reyuri.github.io/bimanual-bin-transfer/?lang=en#robot"><img src="assets/z1-h.gif" width="41%" alt="Planned ZDL Z1-H platform"></a>
  <a href="https://reyuri.github.io/bimanual-bin-transfer/?lang=en#sim"><img src="assets/expert.gif" width="55%" alt="Four views of a 5 kg expert trajectory in MuJoCo"></a>
</p>
<p align="center"><a href="https://reyuri.github.io/bimanual-bin-transfer/?lang=en#robot">▶ ZDL Z1-H platform</a>　　<a href="https://reyuri.github.io/bimanual-bin-transfer/?lang=en#sim">▶ MuJoCo expert demonstration</a></p>

The left clip shows the intended hardware and the right clip a simulated demonstration. **Policy evaluation took place in MuJoCo.** The system passed **70/70** paired trials at each of 2 kg and 5 kg, and **108/120** static trials at 10 kg.

## 01　System architecture

| Component | Specification |
|---|---|
| Platform | ZDL Z1-H wheeled humanoid · 20 DoF across two 7-axis arms, 4 waist axes and 2 grippers |
| Observations and control | Head and wrist RGB cameras, 640 × 480 each · 25 Hz control |
| Geometry | 400 × 300 × 148 mm bin into a 650 × 450 × 300 mm container |
| Conditions | 400 / 540 / 680 mm shelves, varying poses, lighting, loads and lateral perturbations |

![Six components of the simulation, training and evaluation loop](assets/loop-en.png)

During training, the solver replans from states preceding a failure. Corrections enter the training bank only after physics replay. During evaluation, grasp, lift, rest, release and retraction events identify which phase failed.

## 02　Jetson Thor benchmarks and model choice

Five candidates ran on a Jetson Thor T5000 at 120 W. Each configuration used the same 50 synchronized observations, three timed rounds after warmup and a batch size of one. The mean policy budget was **200 ms per action chunk**.

| Model | Runtime | Mean latency | Peak sampled memory | Decision |
|---|---|---:|---:|---|
| π0 | torch.compile | 119.8 ms | 7,306 MiB | Advance |
| GR00T N1.7 | TensorRT | 124.0 ms | 8,002 MiB | Advance |
| **π0.5** | **TensorRT / torch.compile** | **134.8 / 137.3 ms** | **6,562 / 7,688 MiB** | **Advance with both runtimes** |
| RDT-1B | TensorRT | 151.3 ms | 4,547 MiB | Conditional, cached text features |
| LingBot-VLA 2.0 · 6B MoE | FlashAttention + compile | 399.8 ms | 12,796 MiB | Over budget |

The edge test used a 14-channel proxy task. Timing starts with GPU-ready inputs and ends at the raw action chunk. The subsequent 20-channel Z1-H controller issues a command every 40 ms and replans in chunks.

**Why π0.5?** π0 was faster, but π0.5 completed **16/20** trials at a fixed shelf height of 540 mm. π0 completed 6, RDT-1B completed 1 and an early GR00T diagnostic checkpoint completed 0. π0.5 met the inference budget and had the best observed task completion. The pilot used unequal training budgets and included development scenes. GR00T did not finish comparable training.

## 03　Six stages of development

**π0.5 fine-tuning.** We froze the PaliGemma vision-language backbone and used flow matching to fine-tune all 18 Transformer blocks of the action expert, both action projections and the time-conditioning MLP. [Layer details and training settings](IMPLEMENTATION.md)

| Stage | Work | Outcome |
|---|---|---|
| 1 · Edge screening | Profile latency, memory and power | Four candidates advanced |
| 2 · Fixed shelf | Train the action expert and tune replanning | 16/20 under the original rules and 7/10 with wider perturbations |
| 3 · Multiple shelves | Collect and replay DAgger corrections | 105 of 136 failures corrected, yielding 888 windows in one 2 kg round |
| 4 · Visual IK | Track the bin and hand control to π0.5 after lift | All 70 paired 2 kg trials lifted, 56 passed strict scoring |
| 5 · 5 kg | Adjust grip, stage the lift and add execution assistance | 20 → 46 → 70 passes in 70 trials |
| 6 · 10 kg | Train post-lift corrections, manage waist torque and brake lateral motion | 108/120 static passes, 34 scenes passed all three seeds |

### Main results

| Simulation benchmark | π0.5 | Route 1 (Visual IK) + π0.5 | With FastHarness |
|---|---:|---:|---:|
| 2 kg · paired development | 10/22 (45.5%) | **19/22 (86.4%)** | — |
| 2 kg · paired test | Unreported | 56/70 (80.0%) | **70/70 (100%)** |
| 5 kg · paired test | 20/70 (28.6%) | 46/70 (65.7%) | **70/70 (100%)** |
| 10 kg · static, three seeds | — | — | **108/120 (90.0%)** |

Each paired scene includes one stationary and one shifted trial. The development split covers 11 scenes and the test split covers 35. At 10 kg, 40 static scenes were each tested with three seeds.

**Strict success** requires 800 ticks, task completion, no errors or illegal contacts, and at least two seconds of terminal stability. [Results by condition and evaluation protocol](EVALUATION.md)

## 04　Route 1: visual IK and policy handoff

| Phase | Mechanism | Purpose |
|---|---|---|
| Localization | GlobalCornerNet → CornerNetV2 → PnP | Recover position and yaw from four corners |
| Hover | RimNet measures the rim every 16 ticks | Reject outliers and delay descent while the bin moves |
| Grasp and lift | Joint IK for both targets in the bin frame | Keep both hands aligned through rotation and translation |
| Handoff | Fade out IK after a stable initial lift | Hand control smoothly to the frozen policy |

At 5 kg the number of successful shifted trials increased from 9 to 24 out of 35. At 2 kg R1 lifted and seated the bin in all 70 paired trials. Fourteen still failed strict scoring, motivating further work on clearance, retraction and stability.

## 05　What did FastHarness change?

[FastHarness](https://arxiv.org/abs/2610.31427) schedules reviews using past experience and the current task stage, with separate paths for routine actions and supervised recovery. This project adapts that idea with a frozen policy, a MuJoCo physics copy and simulator telemetry.

- **Preview** the upcoming execution window. Resample, slow down or truncate risky commands.
- **Monitor** grasp state, progress and waist torque. Retreat, retry the grasp or straighten the torso within a bounded budget.
- **Place** the bin by centering before descent, checking hand clearance after release and holding the terminal pose.

**2 kg · Low shelf.** R1 stalls during lift. The assisted controller shortens the moment arm and completes an arc transfer, with 13.12 seconds of terminal stability.

[![R1 and assisted lift](assets/2kg.gif)](https://reyuri.github.io/bimanual-bin-transfer/?lang=en#2kg)

**5 kg · High shelf.** R1 strikes a neighboring bin at 16.54 s and tilts by up to 52°. The assisted controller clears the obstacle and settles for 13.60 seconds.

[![R1 and assisted placement](assets/5kg.gif)](https://reyuri.github.io/bimanual-bin-transfer/?lang=en#5kg)

Click either preview for a full-speed three-camera comparison. Each shows independent runs of the same scene.

| Paired trials | Fail → pass | Pass → fail | Gate rejects | Active placement share |
|---|---:|---:|---:|---:|
| 2 kg | 14 | 0 | 0 | 24.3% |
| 5 kg | 24 | 0 | 9 | 27.0% |

The 2 kg gate rejected no proposals, yet 14 more trials passed. The placement controller could take over before contact.

At 10 kg, first-seed passes progressed from **20** to **28** with basic assistance, **36** after torque and path adjustments and **37** after lateral braking. All 12 failures across seeds involved the left rim, 11 on low shelves.

## 06　Code and evaluation

See the [implementation guide](IMPLEMENTATION.md) for [expert tuning](transfer/finetune.py), [DAgger](transfer/dagger.py), [Route 1 (Visual IK)](transfer/route1.py) and [FastHarness](transfer/harness.py).

~~~bash
python scripts/evaluate.py
python -m pip install -r requirements-sim.txt
python -m transfer.demo
python -m transfer.ablate
~~~

## Original deployment plan and limitations

**Original plan:** Deploy on Thor and Z1-H, replace simulator state with camera and proprioceptive estimates, and validate grasping, transfer, placement and recovery in a hardware loop.

**Limitation:** The project ended before the custom grippers arrived, so the transfer policy could not be tested on the Z1-H hardware.
