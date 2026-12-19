# Evaluation notes · 评测与数据说明

[中文主页](README.md) · [English overview](README.en.md)

## Scope

`data/rollouts.csv` contains 500 final FastHarness evaluations exported from 11 run summaries. Each load has three static runs of 40 cases. The 2 kg and 5 kg sets each add 35 stationary controls and 35 shifted cases. Development runs and intermediate tuning runs are excluded.

`data/baselines.csv` contains aggregate reference counts. The evaluator prints a reference only when the denominator matches. These counts cannot recover per-episode regressions. The 10 kg R1 reference covers seed slot 1 only. The 5 kg split uses the revised scene set matched to the 2 kg benchmark. Do not combine it with earlier 5 kg results.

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
python -m unittest discover -s scripts
# Optional figure generation
python -m pip install "Pillow>=10"
python scripts/plot.py
~~~

Run from the repository root. The plot uses Segoe UI or DejaVu Sans. The evaluator recomputes strict success from recorded terminal fields, verifies the stored label and checks scene coverage. It does not recompute physics, protocol completion or contact legality from raw poses. The action example demonstrates shared-anchor decoding and overlap blending before robot-specific limits.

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
| [2 kg](assets/2kg-three-views.mp4) | 3000024, slot 1, 401 mm | Lift stalls, joint limit at 29.44 s | 288 placement steps, 13.12 s stable |
| [5 kg](assets/5kg-three-views.mp4) | 3000005, slot 1, 685 mm | Neighbor contact at 16.54 s, peak tilt about 52° | 245 placement steps, 13.60 s stable |

Each MP4 stacks the baseline above the assisted run and ends at the shorter recording. The GIFs crop the head view, start at 7 s and 8 s respectively and run at 2×. The dark 5 kg preview uses the same gamma adjustment on both sides. The captions summarize the final outcomes. Assisted runs intervene before failure. The [four-view expert clip](assets/expert-views.mp4) is a separate demonstration.

## Limits and next experiment

FastHarness uses simulator poses, contact telemetry, joint loads and a physics copy. This implementation adapts the execution-time approach cited in the experiment notes ([FastHarness reference](https://arxiv.org/abs/2610.31427)). The reported system includes a task-specific placement controller. No hardware performance is claimed.

To isolate the mechanism, hold weights, scenes, seeds and episode budgets fixed on new scene families. Compare R1, gate only, placement only and the complete system. Toggle final hold separately. Record paired gains and regressions, contact location, timing and intervention share.
