# Six-camera trajectory planning

[Install the project](INSTALLATION.md) and cache the two pinned backbones. From the repository root, run the complete included example.

```sh
python -m scripts.download_published_checkpoint --verify-only
python -m infer --config configs/surround.yaml --checkpoint checkpoints/roadvla-surround.safetensors --views examples/carla/views.json --command turn_right --output outputs/plan.json
python -m scripts.render_example --plan outputs/plan.json --output outputs/example.png
```

The example was generated in CARLA 0.9.15, Town01, ClearNoon, spawn index 1, with six 800 × 450 RGB sensors. The saved frame is sufficient to reproduce inference. Exact floating-point values may vary by precision, GPU and software version.

![Calibrated synthetic input and planned waypoints](../examples/carla/overview.png)

The starting speed is 5.92 m/s. The plan reaches 13.20 m forward and 0.56 m right at 2 s, then 37.19 m forward and 10.32 m right at 6 s. The red traffic light in the front view illustrates a limitation. The model generates a moving trajectory without stopping. The vehicle did not follow these commands.

## Repeated inference

When processing several observations, load the checkpoint once with the sequence runner. Both modes read a JSON array in order. Each row supplies its own motion state through the views file. Frames do not share hidden state. The [sample list](../examples/carla/requests.json) reuses one observation to isolate the effects of changing the command and constraints.

```sh
python -m scripts.plan_sequence --requests examples/carla/requests.json --output outputs/standard
python -m scripts.plan_sequence --requests examples/carla/requests.json --output outputs/compact --compact
```

Each request requires `views` and `command`. Optional fields are `tracks`, `speed_limit_mps`, `stop_line_m` and the boolean `resume_after_yield`. Paths to views and tracks resolve relative to the request list. Image paths resolve relative to the corresponding views file. To apply static guidance to localized nuScenes inputs, add `--map-root data/nuscenes`. Use a fresh output directory. The runner stops at the first failed request, keeps previously completed plans and writes `summary.json` only on success.

The compact runner evaluates the ten built-in navigation prompts individually in the loaded model's precision. It keeps the resulting token states in memory and drops Qwen before processing images. The table is local to that model instance. It uses exact token IDs and attention masks and accepts one unpadded prompt at a time. It rejects unknown inputs. Keep the normal model for training, custom prompts and batched evaluation. The checkpoint and pinned language backbone are still required at startup.

### Local timing

We ran the first five sample requests followed by left turn, lane following and straight commands on the same CARLA snapshot, repeating that eight-request sequence five times. Both processes used the same checkpoint on one RTX 4090. All 40 pairs of output JSON files matched exactly.

| Measurement | Standard | Compact |
|---|---:|---:|
| Model setup, including prompt preparation | 16.82 s | 18.19 s |
| Median request, including reading images and writing JSON | 229.5 ms | 147.2 ms |
| PyTorch memory allocated at the end | 2,372 MiB | 490 MiB |

These figures describe one local run. They exclude process startup and do not represent peak memory or a real-time driving benchmark. Initial loading still needs space for Qwen. In a separate check, 20 nuScenes observations from seven scenes covering all ten prompts produced identical positions, speeds, headings, profile choices and map guidance flags. The full benchmark uses standard batched inference.

## Plan under constraints

Supply an explicit command from a driver or route planner. The output has `task: ego_trajectory_planning`. The `planning` object records the planning mode and, where applicable, the index of the chosen speed profile. Each waypoint speed is the distance over the preceding half-second divided by 0.5. The output is a research plan in a fixed ego frame. It does not actuate the vehicle.

For the same right turn, try a stop line, a 4 m/s limit or a synthetic obstacle. Each command starts from the same saved observation.

```sh
python -m infer --checkpoint checkpoints/roadvla-surround.safetensors --views examples/carla/views.json --command turn_right --stop-line-m 16 --output outputs/stop-line.json
python -m infer --checkpoint checkpoints/roadvla-surround.safetensors --views examples/carla/views.json --command turn_right --speed-limit-mps 4 --output outputs/limited.json
python -m infer --checkpoint checkpoints/roadvla-surround.safetensors --views examples/carla/views.json --command turn_right --tracks examples/carla/tracks.json --output outputs/braking.json
```

| Constraint | Forward at 6 s | Right at 6 s | Last interval speed |
|---|---:|---:|---:|
| None | 37.19 m | 10.32 m | 6.24 m/s |
| Stop line at 16 m | 12.74 m | 0.52 m | 0.00 m/s |
| 4 m/s limit | 22.55 m | 6.35 m | 4.00 m/s |
| Synthetic obstacle at 14 m | 8.76 m | 0.22 m | 0.00 m/s |

All three options require `ego_state.has_history=true`. A speed limit caps the desired interval speeds before the braking bound is applied. When starting far above the limit, early steps may still exceed it. Use `stop` on its own for an explicit stop.

### Stop at a supplied line

Pass `--stop-line-m` when a driver, rule engine or route planner requires a stop. Measure the distance in meters **along the planned route from the current ego origin**. Include the distance to the front of the vehicle. The planner subtracts a radius covering the vehicle footprint and a 1 m buffer. Only use a distance that applies to the selected route. The input is independent of the camera images.

![Planned travel and interval speed on the same right turn](../examples/carla/stop-line.png)

In the [example output](../examples/carla/stop-line.json), the 16 m line leaves 12.76 m of allowed travel. The vehicle follows the curve and reaches 12.74 m forward and 0.52 m right. At 4 s the position stops changing. The speeds from 4.5 through 6 s are zero because they describe the preceding half-second intervals.

Keep the turn command to follow the curved approach. The separate `stop` command uses a straight path. You can combine a line with a speed limit and actor tracks.

```sh
python -m infer --checkpoint checkpoints/roadvla-surround.safetensors --views examples/carla/views.json --command turn_right --speed-limit-mps 4 --stop-line-m 16 --tracks examples/carla/tracks.json --output outputs/combined.json
```

Here the synthetic obstacle brings planned travel down to 7.85 m. The `stop_line` object records the requested distance, footprint radius, margin, allowed travel, whether the line changed the plan, the braking envelope and the final travel after traffic checks. A distant line can leave the trajectory unchanged. A plan may end while still moving if the stop lies beyond the six-second horizon.

A line too close for the margin and the 5 m/s² braking bound produces an error. For example, 5 m is too close at the example speed. Always check the exit code and choose a fresh output filename. A failed request leaves existing output files untouched. The distance constraint cannot verify the real position of a painted line or determine when to resume.

### Optional current actor tracks

The [example track](../examples/carla/tracks.json) is a synthetic test input. It is separate from the six images. Supply a JSON object whose integer `timestamp_us` matches `reference_timestamp_us` exactly and whose `actors` list contains between 1 and 256 observations. Each actor needs these fields in the current fixed ego frame.

| Fields | Units and meaning |
|---|---|
| `x`, `y` | Box center in meters, forward and left |
| `yaw` | Counter-clockwise radians from the forward axis |
| `length`, `width` | Positive dimensions in meters |
| `vx`, `vy` | Ground velocity in m/s expressed in the current ego axes, including ego motion compensation |

The planner checks the nominal plan and five braking alternatives against constant-velocity boxes, starting with the least braking. `traffic_check.braking_profile_mps2` is zero if the nominal path passes and otherwise identifies the chosen braking envelope. If the current boxes overlap or all candidates fail, the command exits with an error before writing a new plan. Use a fresh output path and check the exit code. No track is inferred automatically. The benchmark supplies no tracks.

### Yield and resume

Use `--resume-after-yield` only for a moving conflict when the route is otherwise permitted. This research option requires measured motion and current tracks. The command rejects an explicit `stop`, a supplied stop line or missing tracks. It works with a speed limit. For the sequence runner, set `"resume_after_yield": true` on the individual request.

```sh
python -m infer --checkpoint checkpoints/roadvla-surround.safetensors --views examples/carla/views.json --command turn_right --tracks examples/carla/crossing.json --resume-after-yield --output outputs/yield.json
```

In the [crossing example](../examples/carla/crossing.json), the actor moves left across the route at 4 m/s. Compare outputs `000006.json` and `000007.json` from the [sample sequence](#repeated-inference).

| Crossing response | Total travel | Speed over final 0.5 s | Recovery begins |
|---|---:|---:|---:|
| Brake only | 8.77 m | 0.00 m/s | None |
| [Yield and resume](../examples/carla/yield.json) | 20.45 m | 6.24 m/s | 3.0 s |

The planner keeps a braking prefix through the last conflicting interval of the nominal route. It tries later releases if necessary. Each candidate must pass the [interval checks](ARCHITECTURE.md#track-interval-checks) with an extra 0.5 m margin. If none qualifies, the braking plan remains in effect. `traffic_check.resume_after_s` records the release time in seconds from the observation, or `null` for no recovery. A stationary obstruction on the nominal route disables recovery.

The crossing is synthetic and independent of the image content. The planner assumes constant velocities and headings for supplied actors. It cannot infer right of way, predict sudden motion or authorize crossing the red light visible in the example. No vehicle followed this plan.

## Observation contract

Use [views.json](../examples/carla/views.json) as a complete template. Supply six distinct image paths. Each file must match its calibrated width and height. The keys in `views` must match `CAM_FRONT`, `CAM_FRONT_LEFT`, `CAM_FRONT_RIGHT`, `CAM_BACK`, `CAM_BACK_LEFT` and `CAM_BACK_RIGHT`.

| Field | Meaning |
|---|---|
| `reference_timestamp_us` | Reference time in microseconds |
| `ego_pose` | Global x, y in meters and counter-clockwise heading in radians |
| `ego_state` | Current speed in m/s, acceleration in m/s² and yaw rate in rad/s |
| `ego_state.has_history` | Set to true only with a measured `speed_mps` or explicit `--ego-speed`. Omitted or false disables learned motion fusion and measured-speed correction. |
| `recent_motion` | Optional top-level object containing `speed_mps`, `yaw_rate_rps` and optionally `acceleration_mps2` and `course_offset_rad`, measured at the reference time from past poses |
| `image_path` | Absolute path or path relative to the JSON file |
| `width`, `height`, `intrinsic` | Original resolution and 3 × 3 calibration matrix in pixels |
| `timestamp_us` | Capture time on the same clock as the reference |
| `ego_from_camera` | 4 × 4 rigid transform from camera coordinates to the reference ego frame |

Choose one command from `turn_left`, `turn_right`, `go_straight`, `follow_lane` or `stop`. Alternatively pass `--text "Turn right"` without `--command`. Use the same input and a different command to inspect sensitivity. Recorded targets only describe the demonstrated route.

The [output JSON](../examples/carla/plan.json) contains timestamped positions, yaw and speed. Coordinates remain fixed to the current ego pose. X points forward, Y points left and yaw increases counter-clockwise. The plot uses −Y horizontally. Corrected trajectories omit raw control and uncertainty estimates because the correction changes the underlying geometry.

## Motion behavior

Use `has_history=true` only when the motion state is reliable. The visual branch stabilizes heading below 0.10 m/s and blends early step lengths toward the measured speed. With history, the planner combines a visual proposal with a learned motion prior. The reference path for non-stop commands uses 35% visual and 65% motion. The planner starts from the [selected speed profile](ARCHITECTURE.md#speed-profile-selection).

When available, `recent_motion` refines the planner's speed and turn rate. The visual network still sees the original `ego_state`. The planner falls back to that state if recent measurements are missing. An explicit command-line override for speed, acceleration or yaw rate disables the entire optional estimate. Without history the estimate is ignored.

After speed selection and any lane guidance, the planner [aligns the route](ARCHITECTURE.md#heading-alignment) with the measured direction of travel. The optional `course_offset_rad` is the direction of travel relative to the vehicle heading, positive to the left in [−π, π]. Use zero or omit it if unknown. The nuScenes exporter estimates it from four recent camera intervals. The planner ignores the offset at speeds up to 1 m/s and preserves every interval distance during alignment.

For `go_straight` and `follow_lane`, supplying `recent_motion.acceleration_mps2` with valid history enables [cruise refinement](ARCHITECTURE.md#cruise-refinement). Speed changes require agreement on the sign of acceleration. Straight plans also reduce small heading deviations late in the horizon. The reported profile index identifies the selected candidate before refinement. Read the final waypoint speeds for the actual plan.

For `stop`, a measured speed below 0.15 m/s with history keeps the vehicle at the origin. A moving vehicle brakes in a straight line and stays at its stopping point. Without history, the planner keeps only nondecreasing forward displacement from the visual path. A red light alone does not change the command. These rules do not enforce traffic laws.

`motion_correction_active` indicates whether motion fusion or the stop rule was applied. Displacements determine the final speeds and headings, with the last heading retained near zero speed.

## Use a localized nuScenes observation

To reproduce the benchmark inputs, install the [expansion maps](DATASET.md) and keep the trainval metadata under `data/nuscenes/v1.0-trainval`. Pass `--with-motion` to read the local front camera pose history. This step streams two large metadata tables and needs no sweep images. Validation record 1 in the supplied split is part of a left turn in Singapore One-North.

```sh
python -m scripts.export_inference_sample --config configs/surround.yaml --split val --index 1 --with-motion --output outputs/views.json
python -m infer --config configs/surround.yaml --checkpoint checkpoints/roadvla-surround.safetensors --views outputs/views.json --command turn_left --map-root data/nuscenes --output outputs/turn.json
```

For a moving stop example, export validation record 918 with `--with-motion` and request `--command stop`. With a recent speed of 1.28 m/s and a measured deceleration of 1.44 m/s², the planner places the stop 0.57 m ahead. This illustrates the braking rule on a recorded input. It does not verify obstacle clearance.

The `--map-root` argument points to the directory containing `maps/expansion/`. The exported JSON must include `map_location` and the current `ego_pose` in the same coordinate frame. The supported regions are `boston-seaport`, `singapore-hollandvillage`, `singapore-onenorth` and `singapore-queenstown`. Keep local sample exports private.

The result includes `lane_guidance_active`. It is true when a valid lane route guided this plan. It is false without a match, for straight and stop commands, or when the map option is omitted. The route is inferred from road connectivity, current pose, command and planned travel. No future annotations are read by the map matcher. See [the geometry details](ARCHITECTURE.md#static-lane-guidance).

Omit `--map-root` for CARLA or any observation outside the four supported map frames. The CARLA example illustrates inference without localization on a nuScenes map. The reported benchmark numbers apply to the localized nuScenes setup.

## Optional CARLA capture

Use a separate environment matching your [CARLA 0.9.15 installation](https://carla.readthedocs.io/en/0.9.15/start_quickstart/). The capture client was tested on Windows with Python 3.10 and the matching CARLA API. It requires NumPy and Pillow. Set `CARLA_SERVER` to the full path of the direct `CarlaUE4-Win64-Shipping.exe` binary inside `CarlaUE4/Binaries/Win64`. Use a new output path.

```powershell
python -m pip install carla==0.9.15 numpy Pillow
python -m scripts.carla_demo --server $env:CARLA_SERVER --spawn 1 --port 29340 --output outputs/carla
```

The helper starts a dedicated off-screen server on three unused ports, loads Town01, gives the vehicle initial velocity, captures one synchronized observation and closes its own server. It does not attach to a running CARLA session or apply planned trajectories to the vehicle. See [synchronous mode](https://carla.readthedocs.io/en/0.9.15/adv_synchrony_timestep/) and [camera coordinates](https://carla.readthedocs.io/en/0.9.15/tuto_G_bounding_boxes/).

Back in the RoadVLA Python 3.11 environment, rerun inference with `--views outputs/carla/views.json`. To render the new result, give the same `--views` argument to `scripts.render_example` along with the new plan file.
