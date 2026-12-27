# RoadVLA surround model card

## Artifact

| Property | Value |
|---|---|
| Checkpoint | [roadvla-surround-e10.safetensors](../checkpoints/roadvla-surround-e10.safetensors) |
| Format | SafeTensors, 248,858,468 bytes, stored via Git LFS |
| SHA-256 | `0a943ea60b6024bb6f0179213b831c2730e7715dbee7dca0521213550f86ddf7` |
| Epoch and optimizer step | 10 and 26,720 |
| Parameters | 619,299,719 total, 62,208,391 trained |
| Vision tower | [SigLIP base patch16 224](https://huggingface.co/google/siglip-base-patch16-224/tree/7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed) |
| Language model | [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) |

The file contains the trained parameters and configuration metadata. The loader reconstructs frozen parameters from [pinned backbone revisions](../models/revisions.py), checks the set of trained keys and verifies the fingerprint of the complete model before inference. The reconstructed tensor state matched the training checkpoint at export. The release excludes optimizer state and training examples.

## Inputs and supervision

The model takes six RGB images resized to 224 × 224, calibration and timing, an English navigation instruction, ego pose and motion. It outputs 12 ego-frame waypoints over six seconds. The released inference path stabilizes near-stationary headings and uses measured speed when history is available. See [inference](INFERENCE.md).

Training used 21,376 records from 595 scenes of nuScenes trainval. The loss combines trajectory imitation and geometric supervision against annotated obstacle tracks. Map inputs and future obstacle boxes are absent from inference. The recorded maneuver supplies the command during the benchmark.

## Performance and intended use

The selected validation contact rate was **12.76%**. On the internal test split, **14.34%** of planned trajectories overlapped an annotated obstacle at least once. ADE was **2.342 m** and FDE was **5.375 m**. See the [full evaluation](EVALUATION.md) and [machine-readable results](../results/metrics.json).

This model is for offline research on command-conditioned imitation. The experiment does not establish real-time feasibility, traffic-rule compliance, route selection, closed-loop reliability or safety. Turning commands have substantially higher test contact rates than straight commands. The simulator example shows motion through a red-light approach. Do not connect the model to a real vehicle.

See the [dataset terms](https://www.nuscenes.org/terms-of-use) and linked upstream model cards before use or redistribution. The [Apache 2.0 license](../LICENSE) covers the project code.
