# Evaluation protocol

## Reproduce the released model

Use a [prepared full trainval dataset](DATASET.md), the [verified weights](MODEL_CARD.md) and a fresh output directory for each split.

```sh
python -m scripts.benchmark_release --split val --device cuda --output outputs/release-val
python -m scripts.benchmark_release --split test --device cuda --output outputs/release-test
```

Read the aggregate `metrics.json` and keep `paired.jsonl` local. The benchmark scores four trajectories per observation. Only the first three come from the network, and they share one set of weights.

| Split | Trajectory | ADE (m) | FDE (m) | Plans with contact | Rate | Score |
|---|---|---:|---:|---:|---:|---:|
| Validation | Raw | 2.289 | 5.321 | 734 / 4,599 | 15.96% | 5.481 |
| Validation | Heading hold | 2.289 | 5.321 | 602 / 4,599 | 13.09% | 4.907 |
| Validation | **Released** | **2.287** | **5.324** | **587 / 4,599** | **12.76%** | **4.840** |
| Internal test | Raw | 2.353 | 5.386 | 800 / 4,576 | 17.48% | 5.850 |
| Internal test | Heading hold | 2.353 | 5.386 | 652 / 4,576 | 14.25% | 5.203 |
| Internal test | **Released** | **2.342** | **5.375** | **656 / 4,576** | **14.34%** | **5.209** |
| Internal test | Recorded reference | 0.000 | 0.000 | 121 / 4,576 | 2.64% | — |

The released policy was selected using validation. The training loop's raw score favored epoch 5. With the selected postprocessing, epoch 10 outperformed that candidate on validation. We kept the rule fixed for the paired internal test. Earlier experiments also inspected the internal test, so this is a development benchmark. See [aggregate metrics](../results/metrics.json) for the dataset fingerprint and full precision.

### What the corrections change

- **Raw** (`raw`) uses the original coordinates and heading. At very low speed a tiny change in position can rotate the estimated footprint.
- **Heading hold** (`held`) retains the last heading at speeds below 0.10 m/s, starting at zero. This changes footprint orientation with identical XY predictions. Its contact reduction alone therefore does not establish improved path geometry.
- **Released** (`speed`) also adjusts step lengths toward measured speed × 0.5 s. Step index k starts at zero and the blend weight is `0.5 × exp(−0.5 k)`. The rule needs a valid history, speed of at least 0.10 m/s and an initial displacement of at least 0.05 m. Steps below 0.05 m keep their length. No future measurements are used. The correction activated in 3,711 test examples.
- **Recorded reference** (`ref`) checks the logged motion with the same footprint. Contact is possible because of box geometry, annotations, interpolation and the chosen vehicle dimensions. Reference contacts stay in the evaluation.

The speed adjustment reduced the contact count by 15 on validation relative to heading hold alone. On test it increased contacts by four and slightly lowered ADE and FDE. The final mean predicted travel was 29.164 m versus 28.494 m recorded. The mean fraction of covered test instants with contact was 4.39%.

### Internal test by command

| Command | Examples | Contacts | Rate | ADE (m) | FDE (m) |
|---|---:|---:|---:|---:|---:|
| Go straight | 2,239 | 155 | 6.92% | 2.154 | 4.970 |
| Follow lane | 1,073 | 227 | 21.16% | 3.464 | 8.003 |
| Stop | 614 | 102 | 16.61% | 0.162 | 0.289 |
| Turn right | 348 | 90 | 25.86% | 3.188 | 7.191 |
| Turn left | 302 | 82 | 27.15% | 3.213 | 7.297 |

All 4,576 test examples had some annotation-time coverage. The metric checks between 20 and 60 covered instants per example depending on horizon and available observations. A 4.084 × 1.85 m ego rectangle is centered at the predicted position. The collision check uses five substeps per 0.5 s interval, with zero evaluation margin.

All 30,551 records use `trajectory_oracle` commands derived from the recorded maneuver. This evaluates conditional imitation. Results use a project-specific scene split of v1.0-trainval and should be reported separately from official nuScenes scores. No physical vehicle or closed-loop controller was tested.

## Evaluate a raw training checkpoint

The general evaluator below scores the network outputs before the released heading and speed corrections. Use it to assess a local training run.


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
