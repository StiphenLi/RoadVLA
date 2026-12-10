# nuScenes data

RoadVLA uses the front-camera keyframes, current vehicle state and future ego poses in nuScenes `v1.0-trainval`. The full corpus contains 34,149 front-camera keyframes from 850 scenes. The reference run used only this camera. Download instructions, extraction and checks are in the [training guide](TRAINING.md#2-download-and-prepare-nuscenes).

The three manifests use seeded splits by scene within trainval. The internal test split is distinct from the official nuScenes test release. Examples near the end of a scene may have fewer than twelve valid future waypoints. The validity mask excludes unavailable targets. XY coordinates are in the current ego frame, with positive X forward and positive Y left.

## Navigation inputs

- `map_context` estimates a command from the current pose and map topology. It never generates `stop`. At ambiguous junctions or missing connectivity the code can return `follow_lane`.
- `require_external` requires an independent annotation for every example used. Supply `data.navigation_commands` as JSON with top-level `source_ref`, `target_independent: true` and a `commands` mapping keyed by sample token or frame ID. Each record needs `command_type` and may include `text` and `issued_at_timestamp_us`. An issue timestamp cannot be later than the frame.
- The [balanced training profile](../configs/trainval_balanced.yaml) assigns commands from the recorded future motion when examples are loaded. It uses traveled distance, final lateral displacement and heading change. Labels are `stop`, `turn_left`, `turn_right`, `go_straight` and `follow_lane`. The last label covers residual motions. The loader records the source and marks it as `target_independent: false`. The resulting benchmark measures how closely the predicted trajectory matches the recording when the maneuver is supplied.

The optional maneuver sampler cycles among observed classes and shuffles within each class. In the published run, an eight-image training batch contains examples from all five classes. Validation and test retain their natural distributions.

## Official full archive download

After accepting the [nuScenes terms](https://www.nuscenes.org/terms-of-use), use the resumable selective loader if you prefer the official archives. It processes the ten archives in sequence and retains the front-camera keyframes. Expect about 315 GB of network traffic and at least 70 GB of temporary dataset storage.

```bash
python -m dataset.download_nuscenes_trainval --root datasets/nuscenes --archive-dir datasets/nuscenes-archives
python -m dataset.download_nuscenes_trainval --root datasets/nuscenes --verify-only
python -m dataset.download_nuscenes_maps --root datasets/nuscenes
```

If the endpoint requires sign-in, download the official archives from the [nuScenes download page](https://www.nuscenes.org/nuscenes#download) into the archive directory, then rerun the loader. The loader resumes from partial downloads and verifies images against metadata.
