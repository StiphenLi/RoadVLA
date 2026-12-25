# Inference with a navigation command

Use a checkpoint trained for the same camera profile. The new surround model needs six calibrated views. The old release still needs one front image with its original profile; see [legacy checkpoint](LEGACY_CHECKPOINT.md).

## Export a usable surround input

After preprocessing and training:

```bash
python -m scripts.export_inference_sample --config outputs/surround/resolved_config.yaml --split test --index 0 --output outputs/inference/views.json
python infer.py --config outputs/surround/resolved_config.yaml --checkpoint outputs/surround/checkpoints/best.pt --views outputs/inference/views.json --command turn_right --device cuda --output outputs/inference/right.json --visualization outputs/inference/right.png
```

On PowerShell use `$python = '.\\.venv\\Scripts\\python.exe'` and replace `python` with `& $python`.

The export contains only current camera paths/calibration/timestamps and current/past-derived ego state. No future ego target, obstacle target, recorded command or scene description is exported. Choose your own command using `--command`, or supported French/English text using `--text "Turn left"`.

## Custom input format

`--views` accepts a JSON object with:

- `reference_timestamp_us`: reference ego-frame timestamp.
- `views`: exactly the six names from the checkpoint's configured camera order. JSON key order is irrelevant; the model order is taken from configuration.
- Each view: `image_path`, `timestamp_us`, `width`, `height`, a 3×3 `intrinsic` matrix and a 4×4 `ego_from_camera` rigid transform.
- Optional `ego_pose`: global `x`, `y`, `heading_radians`.
- Optional `ego_state`: `speed_mps`, `acceleration_mps2`, `yaw_rate_rps`.

Relative image paths are resolved from the JSON's directory. Intrinsics describe the original image size. `ego_from_camera` maps that camera's coordinates to the common reference ego frame, including the capture-time ego motion. Do not substitute six identical calibrations or copy an unrelated vehicle's calibration. nuScenes preprocessing/export constructs these correctly.

Use the exporter output as a complete schema example, then replace observations/calibration with your own measured values. Provide actual ego state; missing ego values default to zero for compatibility, which changes the planning condition. CLI `--ego-speed`, `--ego-x`, etc. override JSON values. Heading is radians; distances are metres.

Missing views, wrong calibration shapes and excessive capture-time offsets are errors. Captures are only approximately synchronized; camera pose compensation does not compensate moving actors. A sequence/video interface is not included.

## Change the requested route

Reuse the same current observations with different commands:

```bash
python infer.py --config outputs/surround/resolved_config.yaml --checkpoint outputs/surround/checkpoints/best.pt --views outputs/inference/views.json --command turn_left --output outputs/inference/left.json
python infer.py --config outputs/surround/resolved_config.yaml --checkpoint outputs/surround/checkpoints/best.pt --views outputs/inference/views.json --command go_straight --output outputs/inference/straight.json
python infer.py --config outputs/surround/resolved_config.yaml --checkpoint outputs/surround/checkpoints/best.pt --views outputs/inference/views.json --command turn_right --output outputs/inference/right.json
```

These are command-response probes, not three labeled trajectories. A command is meaningful only if the maneuver is feasible from the current road/vehicle state. Do not calculate ADE/FDE for all branches against one recorded continuation. The implementation supports command conditioning but does not guarantee obedience or feasibility; demonstrate those properties experimentally.

## Output and collision scope

JSON contains twelve predicted ego-frame waypoints, heading/speed, command provenance and optional uncertainty/controls. +X is forward and +Y left. The visualization shows the reference front image and trajectory, not a projection into all six images.

Inference does not require future ground-truth obstacle boxes. The training collision loss teaches from annotations; this pipeline does not separately estimate obstacle trajectories or certify/reject the prediction with an online collision filter. Do not interpret an inference JSON as a safety certificate. See [model card](MODEL_CARD.md).
