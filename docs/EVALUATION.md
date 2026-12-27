# Evaluation protocol

## Reproduce the released model

Use a [prepared full trainval dataset](DATASET.md), the [verified weights](MODEL_CARD.md), the four static expansion maps and a fresh output directory for each split. These scores require a current pose in the correct map coordinate frame and the original trainval metadata. The benchmark indexes local camera pose history once per invocation.

```sh
python -m scripts.benchmark_release --split val --device cuda --output outputs/release-val
python -m scripts.benchmark_release --split test --device cuda --output outputs/release-test
```

Read `metrics.json` for the summary and keep the per-example `paired.jsonl` local. Every example is scored with the same obstacle tracks, horizon mask and ego vehicle geometry as its recorded reference. The benchmark rejects duplicate IDs, incomplete splits or examples with no observation coverage.

| Split | ADE (m) ↓ | FDE (m) ↓ | Contacts ↓ | Contact rate ↓ | Score ↓ |
|---|---:|---:|---:|---:|---:|
| Validation | 1.792 | 4.270 | 423 / 4,599 | 9.20% | 3.632 |
| Internal test | 1.886 | 4.431 | 443 / 4,576 | 9.68% | 3.822 |

The training split contains 595 scenes. Validation uses 128 other scenes and the internal test has 127. The release was chosen by validation ADE + 20 × contact rate, with the rate expressed as a fraction. Internal test data has been used in past development cycles. This evaluation is a development benchmark. All 30,551 examples receive commands inferred from the recorded maneuver (`trajectory_oracle`). Results measure conditional imitation on a project-specific split of nuScenes trainval.

### How the planner uses motion

The network receives six views, a command, pose, speed, acceleration and yaw rate. It uses exactly the inputs from preprocessing. For the subsequent planning steps, the benchmark refines the motion estimate from the current front camera pose and its predecessors. The short-window estimate was available on 4,445 validation examples and 4,422 internal test examples. All other examples remain in the benchmark. See [the motion calculation](ARCHITECTURE.md#recent-motion-and-braking).

With a valid history, measured speed of at least 0.10 m/s and an initial displacement of at least 0.05 m, the visual branch nudges step lengths toward the measured half-second displacement. For step index k starting at zero, the correction weight is `0.5 × exp(−0.5 k)`. Steps below 0.05 m preserve their length.

For non-stop commands with history, a motion network fitted on the training split contributes 65% of the planned positions and the visual branch contributes 35%. Without history, the planner uses the visual path alone. An explicit stop uses a forward braking path with history or a nondecreasing forward projection of the visual prediction without history. Headings are held below 0.10 m/s. See [inference](INFERENCE.md) and [the training recipe](TRAINING.md).

### Static map inputs

The release benchmark uses current localization, the current region and static lane geometry after motion fusion. Lane guidance ran on 1,399 of 4,599 validation records and 1,648 of 4,576 internal test records. Every other prediction passes through unchanged, including all straight and stop commands. A map match steers the predicted displacements toward a connected route while preserving their lengths. The largest absolute change in one half-second travel distance over all test examples was below 0.00001 m, attributable to floating-point rounding.

The measured run reused cached six-camera network outputs for all observations. The visual model and its inputs were unchanged. We recomputed the motion and map steps with fixed validation-selected settings. A direct forward pass on eight validation records reproduced the cached evaluation exactly. The public benchmark recomputes all model predictions directly from the six images. No raw observations or prediction caches are distributed.

### Internal test by command

| Command | Examples | Map guided | Contacts | Rate | ADE (m) | FDE (m) |
|---|---:|---:|---:|---:|---:|---:|
| Go straight | 2,239 | 0 | 135 | 6.03% | 1.987 | 4.728 |
| Follow lane | 1,073 | 1,028 | 137 | 12.77% | 2.524 | 5.967 |
| Stop | 614 | 0 | 94 | 15.31% | 0.028 | 0.055 |
| Turn right | 348 | 338 | 37 | 10.63% | 2.230 | 4.879 |
| Turn left | 302 | 282 | 40 | 13.25% | 2.249 | 5.148 |

Among the 650 turns, 77 have at least one contact. The highest contact rate occurs on stop commands. Low speed alone does not eliminate overlap with moving obstacles or boxes close to the current pose. The mean fraction of covered instants with contact is 3.33% across test examples. Predicted travel averages 28.75 m, compared with 28.49 m for recorded motion. The geometry check flags 121 of the recorded paths (2.64%). All reference contacts stay in the evaluation.

Predictions from the same scene share traffic and overlapping time windows. Treat small differences in contact rate cautiously. To estimate the effect of recent motion and braking, we held weights and maps fixed. The comparison used keyframe motion, held stops below 0.15 m/s with history and used the visual trajectory for all other stops. We resampled the 127 test scenes with replacement in 10,000 paired draws (seed 42). The 95% percentile interval for the change in contact rate spans −0.68 to +0.02 percentage points. The corresponding ADE interval is −5.9 to −1.7 cm.

All 4,576 internal test examples had annotation coverage for at least part of the horizon. The metric checks 20 to 60 covered instants per example. A 4.084 × 1.85 m ego rectangle is centered at the predicted position. The collision check uses five substeps per 0.5 s interval with zero evaluation margin. See [aggregate results](../results/metrics.json) for exact values and the dataset fingerprint.

## Evaluate a raw training checkpoint

The general evaluator below scores the network outputs before motion fusion and lane guidance. Use it to assess a local training run.


```bash
python evaluate.py --config outputs/surround/resolved_config.yaml --checkpoint outputs/surround/checkpoints/best.pt --split test --device cuda
```

The output contains `metrics.json`, `predictions.jsonl`, `report.html` and optional trajectory figures. The current figure shows the reference front image and ego-frame trajectory; all six views are used by the model and their paths are exported.

## Metrics

| Key | Definition |
|---|---|
| `ade` | Mean Euclidean position error across valid waypoints, averaged over examples. |
| `fde` | Euclidean position error at each example's final valid waypoint. |
| `miss_rate` | Fraction whose final displacement exceeds the configured threshold. |
| `command_compliance` | Geometric command diagnostic; follow-lane is not scored. |
| `collision_rate` | Fraction of examples with any touching/overlap against a valid annotated obstacle at a covered sampled instant. |
| `collision_step_rate` | Per-example fraction of covered sampled instants with any collision, then averaged over observed examples. |
| `collision_annotation_coverage` | Fraction of valid predicted-horizon sampled instants with annotation-time coverage, averaged over examples. |
| `target_collision_rate` | The same footprint protocol applied to the recorded ego trajectory; no samples are removed because its value is nonzero. |
| `predicted_travel_meters`, `target_travel_meters` | Traveled path length over valid waypoints, including the initial segment. |
| `planning_score` | ADE + configured coefficient × collision rate; the main validation checkpoint-selection criterion. |

Rates are fractions, not percentages. Multiply by 100 for display. Collision metrics omit examples without annotation-time coverage rather than recording a false zero. Coverage must therefore be reported with collision rate.

The collision check uses both oriented rectangles' axes, configurable ego dimensions/center offset, per-agent masks and default five substeps per action interval. Actual overlap uses zero margin; the **training penalty** includes a proximity margin. An actor first seen at an endpoint is checked there without inventing its preceding trajectory.

This is a project-specific **sampled-time, open-loop BEV annotation protocol**, not the official UniAD/ST-P3 collision benchmark. Valid horizons may be shorter than six seconds near scene endings. For full-horizon experiments, reprocess with `--min-valid-waypoints 12` and report the choice. Finite substeps can miss collisions between samples, and planar footprints can misrepresent vertically separated objects. Unknown/unannotated obstacles and roadway violations are not measured.

Other exports include uncertainty diagnostics, lateral/longitudinal errors, ADE by horizon, and kinematic statistics. See `evaluation/metrics.py` and `evaluation/safety.py` for exact formulas. A low collision rate obtained by barely moving is not sufficient: inspect travel distance, FDE, stop behavior and command compliance together.

## Directions at an intersection

For a recorded right turn, evaluate imitation with the right-turn command. If you instead request left, ADE/FDE against the recorded right turn are no longer a valid quality judgment. Use the observation-only inference export to inspect command responses, then evaluate route feasibility and safety in a separate simulator or with additional valid demonstrations.

Ground-truth future obstacle boxes are allowed as evaluation references; they are not policy inputs. Logged obstacles do not react to the predicted ego vehicle. Open-loop collision metrics cannot establish how a full interactive rollout would behave.

## Experimental reporting

Select hyperparameters/checkpoints using validation only. Evaluate the internal test set after those choices. Report dataset/split fingerprints, command provenance, filtering, camera order, footprint assumptions, temporal sampling, coverage and checkpoint-selection settings. Include maneuver-group results and inspect rare turns/stops; a dataset dominated by straight driving can hide failures.
