# Data, cameras and command supervision

## Required nuScenes content

The main configuration uses `v1.0-trainval`, its metadata/annotations, and all six keyframe camera folders:

```text
data/nuscenes/
  v1.0-trainval/*.json
  samples/CAM_FRONT/
  samples/CAM_FRONT_LEFT/
  samples/CAM_FRONT_RIGHT/
  samples/CAM_BACK/
  samples/CAM_BACK_LEFT/
  samples/CAM_BACK_RIGHT/
  maps/expansion/*.json
```

Before downloading, register on the [official nuScenes portal](https://www.nuscenes.org/nuscenes#download) and accept its terms. Use the following commands from the repository root.

```bash
python -m dataset.download_nuscenes_trainval --root data/nuscenes --archive-dir data/nuscenes-archives --cameras all
python -m dataset.download_nuscenes_maps --root data/nuscenes
python -m dataset.download_nuscenes_trainval --root data/nuscenes --cameras all --verify-only
python -m dataset.download_nuscenes_maps --root data/nuscenes --verify-only
```

The official downloader downloads ten complete compressed blob archives sequentially and retains selected `samples/CAM_*` files. It does not retain LiDAR, radar or sweeps. This does not make the network transfer camera-only: official archives still contain other sensors. Reserve storage for the largest compressed archive, all retained images, metadata/maps, model caches and retained plus temporary checkpoint files.

Downloads resume using partial files. Completed extraction receipts are checked against the requested camera set and extracted file sizes. An old front-only receipt cannot cause a six-camera download to be skipped. If you already extracted only CAM_FRONT and deleted official archives, obtaining the other views may require downloading those archives again.

The default official endpoints may change. If access requires your nuScenes login, download the official ten blob archives and metadata from the [nuScenes download page](https://www.nuscenes.org/nuscenes#download) into `data/nuscenes-archives`, preserving their names, and rerun the command. `--base-url` supports an alternative authorized archive base URL. Accept the [dataset terms](https://www.nuscenes.org/terms-of-use).

The map verifier parses all four JSON files and checks the lane segments, poses, lengths, radii and outgoing connection lists used by the planner. You can run `python -m scripts.verify_setup --config configs/surround.yaml --check-maps` without decoding images or loading the backbones. The release benchmark checks maps before model loading or output creation. For a broken installation, inspect the named file and preserve any local edits before re-extracting an authorized archive.

For manual map installation, download the map expansion ZIP from the same authorized portal and run `python -m dataset.download_nuscenes_maps --root data/nuscenes --archive PATH_TO_ZIP --keep-archive` to verify and extract it while preserving your local copy.

## Preprocessing

```bash
python -m dataset.preprocess_nuscenes --config configs/surround.yaml
```

The source contains 34,149 annotated sample times and 204,894 camera keyframes. The preprocessing horizon requires at least four valid future waypoints. The result contains 30,551 usable examples in `data/processed/nuscenes-surround/`, split into 595 training scenes, 128 validation scenes and 127 internal test scenes. Compare the local `stats.json` with the [run fingerprint](../results/metrics.json).

The reference time/frame is the current CAM_FRONT ego pose. Other camera transforms are expressed in that frame, including capture-time ego motion. Excessive camera timestamp offsets, missing images and invalid calibration fail rather than silently dropping views.

Manifests must include `camera_views` and `obstacles`. Regenerate incomplete manifests from the six-camera configuration before training.

For full-trainval memory use, obstacle arrays are saved as compressed, pickle-free NPZ sidecars in the processed directory. Manifests hold relative paths, shape metadata and SHA-256 digests; the loader reads targets lazily per example and preflight verifies checksums. Copy the entire processed directory, including `obstacles/`, when moving manifests. Inline targets remain supported for small fixtures. Fingerprints use sorted per-record SHA-256 digests and include sidecar checksums.

Future ego poses are interpolated on the action time grid without extrapolation. The default keeps examples with at least four valid future waypoints; trailing unavailable points are padded and masked. Use `--min-valid-waypoints 12` for complete six-second targets, and record that filtering choice in experiments.

The seeded train/validation/internal-test split is disjoint by scene within trainval. **The internal test split is not the official nuScenes test release and its scores are not directly comparable to papers using official train/validation splits or other horizons.** The full-corpus preflight checks all 850 trainval scenes are represented. Do not use `--max-samples` for the long run.

## Obstacle supervision

Preprocessing reads `sample_annotation` and instance identity to produce future oriented boxes with an initial t=0 box, per-agent validity and a scene-observation mask. Raw LiDAR files are not needed to use these metadata annotations.

A missing track observation is not extrapolated. A scene with available annotation timestamps and no valid annotated obstacles differs from a scene with no annotation coverage. These masks are carried through loss and evaluation. Annotations only represent labeled objects; they do not establish that all physical obstacles or road boundaries have been captured. See [geometry details](ARCHITECTURE.md).

## Navigation command policies

The main surround profile uses `command_fallback: trajectory_oracle`. It classifies recorded motion using traveled distance, endpoint heading and lateral displacement:

- Under 1 m traveled: `stop`.
- Endpoint yaw at least +25 degrees and lateral displacement at least +3 m: `turn_left`.
- Endpoint yaw at most -25 degrees and lateral displacement at most -3 m: `turn_right`.
- Absolute endpoint yaw at most 10 degrees and lateral displacement at most 2 m: `go_straight`.
- Otherwise: `follow_lane`, a residual maneuver category.

These heuristic labels describe the observed horizon, not a full navigation route. A stop label denotes a nearly stationary recording, not a comprehensive braking demonstration. Partial horizons or curved lanes can produce ambiguous labels. Command compliance is a diagnostic, not a perfect route judge.

The label is saved in each manifest with `source=trajectory_oracle`, `source_ref=recorded_future_maneuver` and `target_independent=false`. This is intentional offline maneuver supervision. It is not a claim that the route was independently observed. The model does not receive the future XY coordinates as observations.

For independent navigation labels, provide a JSON file and set `command_fallback: require_external`:

```json
{
  "source_ref": "my-route-annotations",
  "target_independent": true,
  "commands": {
    "SAMPLE_TOKEN": {
      "command_type": "turn_right",
      "issued_at_timestamp_us": 1530000000000000
    }
  }
}
```

```bash
python -m dataset.preprocess_nuscenes --config configs/surround.yaml --navigation-commands route_commands.json --command-fallback require_external
```

Use matching `data.navigation_commands` and `data.command_fallback` settings in your saved training configuration, for example CLI `--set data.navigation_commands=route_commands.json --set data.command_fallback=require_external`. External entries take priority over the oracle fallback. Attest independence only for genuine route annotations known by the capture time. These instructions must match the recorded maneuver for imitation training; the preflight catches clearly opposite left/right demonstrations but cannot verify every route.

The optional `map_context` command heuristic uses current map topology to propose instructions. The released benchmark instead derives commands from the demonstrated maneuver. After speed profile selection, a separate lane guidance step uses the current pose and directed lane geometry from the four expansion maps. It does not read future poses or annotations. See [architecture](ARCHITECTURE.md#static-lane-guidance).

Never relabel one right-turn recording as a left-turn training example while keeping its right-turn target. To supervise several continuations of the identical scene, obtain additional valid demonstrations or simulator rollouts.

## Sampling and augmentation

Only training uses maneuver balancing. It oversamples rare observed maneuver groups; validation/test keep their natural distribution. Effective batch size is physical batch size × accumulation steps × GPU count. A physical batch of one does not contain every maneuver; balancing operates across batches.

Camera order and calibration must stay consistent. Calibrated multi-view and collision-supervised profiles reject horizontal flips; implementing such augmentation would also require updating cameras, geometry and obstacle targets. Color augmentation does not modify trajectory geometry.
