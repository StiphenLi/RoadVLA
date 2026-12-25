# Evaluation protocol

## Run evaluation after training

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

No result table is supplied for the new surround model. Offline fixture tests are functional tests, not model-quality results. A deployed collision-avoidance claim would need a separate closed-loop simulator/controller integration and experiments; that stack is outside this repository.
