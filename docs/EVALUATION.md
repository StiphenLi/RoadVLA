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
| Validation | 1.734 | 4.189 | 371 / 4,599 | 8.07% | 3.348 |
| Internal test | 1.780 | 4.201 | 419 / 4,576 | 9.16% | 3.611 |

The training split contains 595 scenes. Validation uses 128 other scenes and the internal test has 127. The release was chosen by validation ADE + 20 × contact rate, with the rate expressed as a fraction. Internal test data has been used in past development cycles. This evaluation is a development benchmark. All 30,551 examples receive commands inferred from the recorded maneuver (`trajectory_oracle`). Results measure conditional imitation on a project-specific split of nuScenes trainval.

### How the planner uses motion

The network receives six views, a command, pose, speed, acceleration and yaw rate. It uses exactly the inputs from preprocessing. For the subsequent planning steps, the benchmark refines the motion estimate from the current front camera pose and its predecessors. The short-window estimate was available on 4,445 validation examples and 4,422 internal test examples. All other examples remain in the benchmark. See [the motion calculation](ARCHITECTURE.md#recent-motion-and-braking).

With a valid history, measured speed of at least 0.10 m/s and an initial displacement of at least 0.05 m, the visual branch nudges step lengths toward the measured half-second displacement. For step index k starting at zero, the correction weight is `0.5 × exp(−0.5 k)`. Steps below 0.05 m preserve their length.

For non-stop commands with history, a motion network fitted on the training split contributes 65% of the planned positions and the visual branch contributes 35%. These positions define a reference path. The planner selects a speed profile by minimizing progress and comfort costs under acceleration bounds. Without history, the planner uses the visual path alone. An explicit stop uses a forward braking path with history or a nondecreasing forward projection of the visual proposal without history. Headings are held below 0.10 m/s. See [inference](INFERENCE.md) and [the training recipe](TRAINING.md).

The [progress planner](ARCHITECTURE.md#speed-profile-selection) selected a profile for 3,829 validation and 3,850 test examples. The rest used the explicit stop rule or lacked speed history. The benchmark supplies **no external tracks, speed limits or future obstacle boxes** to the planner. Obstacle annotations enter the scoring function only. The recorded maneuver supplies the command during benchmarking. A user or route planner supplies it during normal use.

### Static map inputs

The release benchmark uses current localization, the current region and static lane geometry after speed profile selection. Lane guidance ran on 1,399 of 4,599 validation records and 1,649 of 4,576 internal test records. Straight and stop commands bypass map matching. After map matching, [heading alignment](ARCHITECTURE.md#heading-alignment) connects moving plans to the observed direction of travel. Stops and examples without history bypass alignment. A map match steers the planned displacements toward a connected route while preserving their lengths. The largest absolute change in one half-second travel distance over all test examples was below 0.00001 m, attributable to floating-point rounding.

The measured run reused cached six-camera network outputs for all observations. The visual model and its inputs were unchanged. We extracted central front-view SigLIP features from the same keyframes and recomputed motion, progress selection, lane guidance and heading alignment with settings fixed on validation. A direct forward pass on eight validation records reproduced the cached evaluation exactly. The public benchmark recomputes the complete plans directly from the six images. No raw observations or feature caches are distributed.

### Internal test by command

| Command | Examples | Map guided | Contacts | Rate | ADE (m) | FDE (m) |
|---|---:|---:|---:|---:|---:|---:|
| Go straight | 2,239 | 0 | 123 | 5.49% | 1.855 | 4.371 |
| Follow lane | 1,073 | 1,029 | 135 | 12.58% | 2.430 | 5.841 |
| Stop | 614 | 0 | 94 | 15.31% | 0.028 | 0.055 |
| Turn right | 348 | 338 | 30 | 8.62% | 2.072 | 4.659 |
| Turn left | 302 | 282 | 37 | 12.25% | 2.138 | 5.013 |

Among the 650 turns, 67 have at least one contact. The highest contact rate occurs on stop commands. Low speed alone does not eliminate overlap with moving obstacles or boxes close to the current pose. The mean fraction of covered instants with contact is 3.20% across test examples. Planned travel averages 28.77 m, compared with 28.49 m for recorded motion. The geometry check flags 121 of the recorded paths (2.64%). All reference contacts stay in the evaluation.

### Paired contact analysis

For each observation, the benchmark checks the plan and recorded motion separately against the same annotations. The four outcome columns partition the internal test set. **Both** means each trajectory has a contact somewhere in that observation. Actors and contact times can differ. The last two columns include all plans with contact, including shared cases.

| Command | Plan only | Both | Recorded only | Neither | Scenes with plan contact | Median first plan contact |
|---|---:|---:|---:|---:|---:|---:|
| Go straight | 119 | 4 | 8 | 2,108 | 45 | 4.60 s |
| Follow lane | 127 | 8 | 3 | 935 | 30 | 4.40 s |
| Stop | 6 | 88 | 1 | 519 | 5 | 0.10 s |
| Turn right | 30 | 0 | 0 | 318 | 9 | 5.15 s |
| Turn left | 28 | 9 | 0 | 265 | 11 | 2.50 s |
| **Total** | **310** | **109** | **12** | **4,145** | — | — |

The 94 stop contacts come from five scenes with overlapping windows. In 88 cases the recorded path also triggers the geometry check. Inspect the starting geometry and annotations before attributing stop contacts to the planner. The first sampled instant is 0.10 s.

Lane following and going straight account for 246 of 310 plan-only contacts on internal test and 251 of 292 on validation. These groups warrant inspection of speed and lateral position late in the six-second horizon. The diagnostic cannot establish fault or avoidability. All 419 internal test plans with contact count toward the main score.

The benchmark writes these fields in `by_command.<command>.paired_contacts` in `metrics.json`. A missing median is stored as `null` when no plan has contact. Scenes may contribute to several commands. See the [published aggregates](../results/metrics.json) for both splits.

### Effect of heading alignment

We scored the same routes with and without heading alignment. Network outputs, speed choices, maps, masks and obstacle geometry stayed fixed. Across 4,576 internal test examples, alignment removed 24 contacts and introduced 10. The net reduction was 14 plans, with six fewer contacts in lane following, four fewer for straight commands and four fewer on right turns. Left turns and stops had the same contact counts. The mean final error on left turns increased slightly from 5.008 to 5.013 m.

For the 3,604 test examples with an active speed profile and measured speed above 1 m/s, we compared the first segment direction with the recorded displacement from the ego origin. Mean absolute angular error fell from 1.202° to 0.405°. This diagnostic uses the shortest angle on the circle. The main results above include every example.

We resampled all 127 test scenes with replacement in 10,000 paired draws (seed 42), keeping overlapping windows from each scene together. The 95% percentile intervals for aligned minus unaligned results were −0.57 to −0.09 percentage points for contact rate, −1.67 to −0.77 cm for ADE and −0.85 to +0.12 cm for FDE. The FDE difference is small and its interval includes zero.

All 4,576 internal test examples had annotation coverage for at least part of the horizon. The metric checks 20 to 60 covered instants per example. A 4.084 × 1.85 m ego rectangle is centered at the planned position. The collision check uses five substeps per 0.5 s interval with zero evaluation margin. See [aggregate results](../results/metrics.json) for exact values and the dataset fingerprint.

## Separate check with a hypothetical stop line

The benchmark above uses no stop lines. To test the [optional constraint](INFERENCE.md#stop-at-a-supplied-line), we placed a hypothetical line 16 m along every validation plan with a speed history. This checks the planner's response to a supplied distance. It does not test recognition of signals or the location of real stop lines.

Of the 4,599 validation examples, 128 were first observations without history. For the other 4,471, we applied `plan_for_stop_line` to the mapped plan using the same current speed estimate as the planner. The 16 m limit leaves 12.758 m after subtracting a 2.242 m footprint radius and a 1 m buffer.

| Outcome | Examples |
|---|---:|
| Rejected because stopping would require more than 5 m/s² | 189 |
| Accepted | 4,282 |
| Accepted plans with adjusted timing | 3,332 |
| Accepted plans exceeding the travel budget before adjustment | 3,276 |
| Accepted plans exceeding it after adjustment | 0 |

Travel is the sum of all 12 segment lengths from the ego origin, with a numerical tolerance of 0.00001 m. Braking can begin within the horizon even when an unconstrained plan has enough room for its first six seconds. Real-world stopping performance and changes in obstacle contact rates cannot be inferred from this check.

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
| `collision_annotation_coverage` | Fraction of valid planning-horizon sampled instants with annotation-time coverage, averaged over examples. |
| `target_collision_rate` | The same footprint protocol applied to the recorded ego trajectory; no samples are removed because its value is nonzero. |
| `predicted_travel_meters`, `target_travel_meters` | Traveled path length over valid waypoints, including the initial segment. |
| `planning_score` | ADE + configured coefficient × collision rate; the main validation checkpoint-selection criterion. |

Rates are fractions, not percentages. Multiply by 100 for display. Collision metrics omit examples without annotation-time coverage rather than recording a false zero. Coverage must therefore be reported with collision rate.

The collision check uses both oriented rectangles' axes, configurable ego dimensions/center offset, per-agent masks and default five substeps per action interval. Actual overlap uses zero margin; the **training penalty** includes a proximity margin. An actor first seen at an endpoint is checked there without inventing its preceding trajectory.

This is a project-specific **sampled-time, open-loop BEV annotation protocol**, not the official UniAD/ST-P3 collision benchmark. Valid horizons may be shorter than six seconds near scene endings. For full-horizon experiments, reprocess with `--min-valid-waypoints 12` and report the choice. Finite substeps can miss collisions between samples, and planar footprints can misrepresent vertically separated objects. Unknown/unannotated obstacles and roadway violations are not measured.

Other exports include uncertainty diagnostics, lateral/longitudinal errors, ADE by horizon, and kinematic statistics. See `evaluation/metrics.py` and `evaluation/safety.py` for exact formulas. A low collision rate obtained by barely moving is not sufficient: inspect travel distance, FDE, stop behavior and command compliance together.

## Directions at an intersection

For a recorded right turn, evaluate imitation with the right-turn command. If you instead request left, ADE/FDE against the recorded right turn are no longer a valid quality judgment. Use the observation-only inference export to inspect command responses, then evaluate route feasibility and safety in a separate simulator or with additional valid demonstrations.

Ground-truth future obstacle boxes are allowed as evaluation references; they are not policy inputs. Logged obstacles do not react to the ego plan. Open-loop collision metrics cannot establish how a full interactive rollout would behave.

## Experimental reporting

Select hyperparameters/checkpoints using validation only. Evaluate the internal test set after those choices. Report dataset/split fingerprints, command provenance, filtering, camera order, footprint assumptions, temporal sampling, coverage and checkpoint-selection settings. Include maneuver-group results and inspect rare turns/stops; a dataset dominated by straight driving can hide failures.
