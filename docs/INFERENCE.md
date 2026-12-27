# Six-camera inference

[Install the project](INSTALLATION.md) and cache the two pinned backbones. From the repository root, run the complete included example.

```sh
python -m scripts.download_published_checkpoint --verify-only
python -m infer --config configs/surround.yaml --checkpoint checkpoints/roadvla-surround.safetensors --views examples/carla/views.json --command turn_right --output outputs/example.json
python -m scripts.render_example --prediction outputs/example.json --output outputs/example.png
```

The example was generated in CARLA 0.9.15, Town01, ClearNoon, spawn index 1, with six 800 × 450 RGB sensors. The saved frame is sufficient to reproduce inference. Exact floating-point values may vary by precision, GPU and software version.

![Calibrated synthetic input and predicted waypoints](../examples/carla/overview.png)

The starting speed is 5.92 m/s. The predicted position at 2 s is 13.59 m forward and 0.64 m right. At 6 s it is 36.00 m forward and 9.53 m right. The red traffic light in the front view illustrates a limitation. The model generates a moving trajectory without stopping. The vehicle did not follow these commands.

## Observation contract

Use [views.json](../examples/carla/views.json) as a complete template. The keys in `views` must match `CAM_FRONT`, `CAM_FRONT_LEFT`, `CAM_FRONT_RIGHT`, `CAM_BACK`, `CAM_BACK_LEFT` and `CAM_BACK_RIGHT`.

| Field | Meaning |
|---|---|
| `reference_timestamp_us` | Reference time in microseconds |
| `ego_pose` | Global x, y in meters and counter-clockwise heading in radians |
| `ego_state` | Current speed in m/s, acceleration in m/s² and yaw rate in rad/s |
| `ego_state.has_history` | Boolean indicating a valid speed history. Omitted or false disables learned motion fusion and measured-speed correction. |
| `image_path` | Absolute path or path relative to the JSON file |
| `width`, `height`, `intrinsic` | Original resolution and 3 × 3 calibration matrix in pixels |
| `timestamp_us` | Capture time on the same clock as the reference |
| `ego_from_camera` | 4 × 4 rigid transform from camera coordinates to the reference ego frame |

Choose one command from `turn_left`, `turn_right`, `go_straight`, `follow_lane` or `stop`. Alternatively pass `--text "Turn right"` without `--command`. Use the same input and a different command to inspect sensitivity. Recorded targets only describe the demonstrated route.

The [output JSON](../examples/carla/prediction.json) contains timestamped positions, yaw and speed. Coordinates remain fixed to the current ego pose. X points forward, Y points left and yaw increases counter-clockwise. The plot uses −Y horizontally. Corrected trajectories omit raw control and uncertainty estimates because the correction changes the underlying geometry.

## Motion behavior

Use `has_history=true` only when the motion state is reliable. The visual branch stabilizes heading below 0.10 m/s and blends early step lengths toward the measured speed. With history, the model combines the visual prediction with a motion forecast learned from training data. The weights are 35% visual and 65% motion for non-stop commands.

For `stop`, an already stationary vehicle (measured speed below 0.15 m/s with history) stays at the origin. A moving vehicle keeps the visual branch's trajectory. A red light alone does not change the command. These rules do not enforce traffic laws.

`motion_correction_active` indicates whether motion fusion or the stationary hold was applied. Displacements determine the final speeds and headings, with the last heading retained near zero speed.

## Export an observation from a local split

```sh
python -m scripts.export_inference_sample --config configs/surround.yaml --split test --index 0 --output outputs/views.json
```

Pass `--views outputs/views.json` to the inference command with a suitable navigation instruction. Keep exported local sample paths and images private.

## Optional CARLA capture

Use a separate environment matching your [CARLA 0.9.15 installation](https://carla.readthedocs.io/en/0.9.15/start_quickstart/). The capture client was tested on Windows with Python 3.10 and the matching CARLA API. It requires NumPy and Pillow. Set `CARLA_SERVER` to the full path of the direct `CarlaUE4-Win64-Shipping.exe` binary inside `CarlaUE4/Binaries/Win64`. Use a new output path.

```powershell
python -m pip install carla==0.9.15 numpy Pillow
python -m scripts.carla_demo --server $env:CARLA_SERVER --spawn 1 --port 29340 --output outputs/carla
```

The helper starts a dedicated off-screen server on three unused ports, loads Town01, gives the vehicle initial velocity, captures one synchronized observation and closes its own server. It does not attach to a running CARLA session or apply model predictions to the vehicle. See [synchronous mode](https://carla.readthedocs.io/en/0.9.15/adv_synchrony_timestep/) and [camera coordinates](https://carla.readthedocs.io/en/0.9.15/tuto_G_bounding_boxes/).

Back in the RoadVLA Python 3.11 environment, rerun inference with `--views outputs/carla/views.json`. To render the new result, give the same `--views` argument to `scripts.render_example` along with the new prediction file.
