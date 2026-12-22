# Evaluation notes · 评测与数据说明

[中文主页](README.md) · [English overview](README.en.md)

## Scope

The main table compares paired stationary and perturbed trials at 2 and 5 kg, and static trials at 10 kg. The shift is a controlled lateral displacement of ±20 mm before descent. This protocol does not measure generalization to arbitrary object motion. The two intervention videos illustrate static failure modes, separate from the paired table.

## 2 kg · 原生策略与 Route 1 对照

| 评测集 | 条件 | 原生 π0.5（V10_R1） | Route 1 v6 + π0.5 |
|---|---|---:|---:|
| Dev-11 | 静止对照 | 7/11 | 9/11 |
| Dev-11 | 途中横移 | 3/11 | 10/11 |
| **Dev-11 合计** | **动静配对** | **10/22（45.5%）** | **19/22（86.4%）** |
| 正式集 | 动静配对 | 未记录 | 56/70（80.0%） |
| Test-ID40 × 3 | 静态，三种子合计 | 61/120（50.8%） | 113/120（94.2%） |

开发集多通过的 9 局中，7 局来自途中横移条件。开发集成绩来自实验报告汇总，未计入正式集逐局统计。[静态基线](data/baselines.csv)中原生策略三轮分别通过 19、21、21 局，每轮 40 局。

The development results are aggregate counts from the experiment report. The 50.8% baseline belongs to the static benchmark. The paired test report provides no native 2 kg score.

## Confidence and paired tests

Three seeds on one layout are not three independent scenes. `scripts/stats.py` therefore computes an exact bootstrap over whole scenes for static scores and counts improved scenes for paired scores. Exact McNemar p-values use scenes as units.

| Set | Passes | Scene-level 95% interval |
|---|---:|---:|
| 2 kg, static | 120/120 | 91.2 – 100% |
| 5 kg, static | 120/120 | 91.2 – 100% |
| 10 kg, static | 108/120 | 80.8 – 97.5% |

When all 40 scenes pass every seed, the bootstrap interval collapses, so the table reports a Wilson interval on 40 scenes instead.

## Policy swap

[policy_swap.csv](data/policy_swap.csv) holds 240 matched trials: 40 static scenes, three seed slots, two payloads. The visual-head policy keeps the π0.5 backbone and adds an action head trained on 102 scene families for visual alignment. It is a parallel branch and never ran together with Route 1. Baseline runs store no seed value, so trials match by scene and seed slot. Some archived harness runs of an older policy reused cached baseline successes. Those files are excluded.

## Execution ladder and heavy-load iterations

[execution_ladder.csv](data/execution_ladder.csv) and [heavy_iterations.csv](data/heavy_iterations.csv) are aggregate counts from experiment notes. The ladder used ten fixed development scenes at 540 mm and an earlier 600-step scoring protocol. Its nine τ = 0.6 seeds scored 8, 8, 8, 9, 9, 9, 6, 8 and 9 out of 10. The 10 kg iterations reuse the first seed of the test scenes, which makes them development results. The DAgger label-timing comparison (29/60 before the added corrections, 18/60 after) used 20 development scenes with three seeds at 2 kg. The visual probe (3.4 mm, 0.84°) was measured on held-out training scenes, and the image and state swap figures come from the same notes.

[stage_events.csv](data/stage_events.csv) lists the first time each task event became true, in simulated seconds, for the same 500 trials as `rollouts.csv`. A blank means the event never occurred. [training_curve.csv](data/training_curve.csv) averages the fixed-shelf π0.5 loss over 50 updates.

## Edge screening

Thor T5000, 120 W, batch 1. A common proxy sequence supplied three RGB views, 14 state channels and one fixed prompt. Each configuration ran 10 warmup calls, 30 s of continuous warmup and three rounds of 50 measured calls. CUDA-synchronized wall time excludes input preprocessing, host transfers, model loading and initial compilation. The 200 ms screen concerns mean policy latency only. It does not establish the end-to-end latency of the Z1-H system with physics previews.

The four shortlisted models used different training budgets. The fixed-height 20-trial pilot combined ten development and ten additional cases. The GR00T checkpoint was an early diagnostic. [thor_benchmark.csv](data/thor_benchmark.csv) lists all 14 configurations with latency, peak memory and board power, transcribed from the benchmark report.

## Rollout data

`data/rollouts.csv` contains 500 final FastHarness evaluations exported from 11 run summaries. Each load has three static runs of 40 cases. The 2 kg and 5 kg sets each add 35 stationary controls and 35 shifted cases. Development runs and intermediate tuning runs are excluded.

[Static references](data/baselines.csv) contain 13 seed-slot summaries from five runs. Grasp, lift, rest, protocol, illegal contact and strict counts are separate events, not disjoint failure bins. The 10 kg R1 reference covers seed slot 1 only. Static per-episode regressions cannot be reconstructed. The 5 kg split uses the revised scene set matched to the 2 kg benchmark.

[Paired references](data/paired_baselines.csv) contain 210 terminal records from three runs. At each load, 35 of 40 registered families had both trials available. The same five unavailable families are excluded throughout. Each pair has one stationary control and one lateral shift with 16 or 32 ticks of lead time. Join by payload, case ID and condition, with a height check. Baseline seed values are unavailable, so matching does not establish identical policy noise.

| R1 → assisted | Stationary | Shifted | Failed → passed | Passed → failed |
|---|---:|---:|---:|---:|
| 2 kg | 27 → 35 | 29 → 35 | 14 | 0 |
| 5 kg | 22 → 35 | 24 → 35 | 24 | 0 |

The 5 kg native policy scored 11 stationary and 9 shifted passes. The fixed-height pilot, correction-window counts and video failure descriptions are historical notes, outside the exported score tables. Multiple seeds repeat scenes. Treat these as engineering benchmarks on known layouts.

| Payload | Policy checkpoint | Front end | Final execution |
|---|---|---|---|
| 2 kg | V10_R1 | Route 1 v6 | Mode C |
| 5 kg | swa_final | Route 1 v12 | Mode C |
| 10 kg | dag4_clean, EMA step 4000 | Route 1 for 10 kg | Mode C |

`V10_R1` names the policy weights. The visual IK controller is a separate component. The training stages and the execution stack changed across payloads. Comparisons are within a payload and split.

## Reproduction

The [standalone simulation and training examples](IMPLEMENTATION.md) exercise extracted algorithms on new inputs. Only the archived records below are used for the benchmark tables.

~~~bash
python scripts/evaluate.py
python scripts/stats.py
python -m unittest discover -s scripts
# Optional: rebuild the explorer data and the figures
python scripts/build_explorer.py
python -m pip install -r requirements-sim.txt matplotlib
python scripts/figures.py
~~~

Run from the repository root. Figures use Noto Sans CJK SC, Microsoft YaHei or PingFang SC. Set `FIG_FONT_DIR` to use other font files. The evaluator recomputes strict success from recorded terminal fields, verifies the stored label and checks scene coverage. It does not recompute physics, protocol completion or contact legality from raw poses. The action example demonstrates shared-anchor decoding and overlap blending before robot-specific limits.

| Export field | Meaning |
|---|---|
| kg, height_mm | Nominal payload and recorded pick height. Some scenes vary slightly around their nominal shelf height. |
| condition | static = main benchmark, none = stationary control, after = lateral shift |
| case, slot, seed | Scene key, seed slot and rollout seed. Repeat seeds share the same physical scene. |
| steps, error | Executed ticks at 25 Hz and execution error flag |
| protocol, illegal_substeps, stable_s | Task completion flag, illegal contact substeps and terminal continuous stability in seconds |
| strict | No error, 800 ticks, protocol pass, zero illegal substeps and at least 2 s stable |
| place_steps, gate_rejects | Active placement ticks and proposal rejection events. Several events can occur in one episode. |
| first_contact | First recorded illegal geometry pair, blank if absent |

## Video provenance

| Pair | Identification | Baseline observation | Assisted outcome |
|---|---|---|---|
| [2 kg](https://reyuri.github.io/bimanual-bin-transfer/?lang=en#2kg) | 3000024, slot 1, 401 mm | Lift stalls, joint limit at 29.44 s | 288 placement steps, 13.12 s stable |
| [5 kg](https://reyuri.github.io/bimanual-bin-transfer/?lang=en#5kg) | 3000005, slot 1, 685 mm | Neighbor contact at 16.54 s, peak tilt about 52° | 245 placement steps, 13.60 s stable |

Each comparison stacks the baseline above the assisted run and ends at the shorter recording. The GIFs crop the head view, start at 7 s and 8 s respectively and run at 2×. The dark 5 kg preview uses the same gamma adjustment on both sides. The captions summarize the final outcomes. Assisted runs intervene before failure. The [four-view expert clip](https://reyuri.github.io/bimanual-bin-transfer/?lang=en#sim) is a separate demonstration (3× preview). The [hardware clip](https://reyuri.github.io/bimanual-bin-transfer/?lang=en#robot) shows the planned platform, not policy execution. Its blurred side borders were cropped and the audio removed. All four clips play locally in `docs/index.html`, and `docs/explorer.html` opens every scored trial.

## Limits and next experiment

“FastHarness” is the project label for a task-specific execution layer inspired by [FastHarness: Experience-Driven Review Scheduling for Vision-Language-Action Policies](https://arxiv.org/abs/2610.31427). The project uses simulator poses, contact telemetry, joint loads, a physics copy and a placement controller. It does not reproduce the paper's learned review scheduling or establish hardware performance.

To isolate the mechanism, hold weights, scenes, seeds and episode budgets fixed on new scene families. Compare R1, gate only, placement only and the complete system. Toggle final hold separately. Record paired gains and regressions, contact location, timing and intervention share.
