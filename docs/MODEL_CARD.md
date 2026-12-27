# RoadVLA surround model card

## Artifact

| Property | Value |
|---|---|
| Checkpoint | [roadvla-surround.safetensors](../checkpoints/roadvla-surround.safetensors) |
| Format | SafeTensors, 249,123,676 bytes, stored via Git LFS |
| SHA-256 | `f9e1e27a18730c6d9bea6d1da0fd4786d9a7ab256819ed6dd001eb1b85699532` |
| Main network epoch and optimizer step | 10 and 26,720 |
| Parameters | 619,363,883 total, 62,272,555 trained including both planning components |
| Vision tower | [SigLIP base patch16 224](https://huggingface.co/google/siglip-base-patch16-224/tree/7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed) |
| Language model | [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) |

The file contains the trained parameters and configuration metadata. The loader reconstructs frozen parameters from [pinned backbone revisions](../models/revisions.py), checks the set of trained keys and verifies the fingerprint of the complete model before inference. The reconstructed main network matched the training checkpoint at export. The motion prior and progress cost have their own verified tensor fingerprints. The release excludes optimizer state and training examples.

## Inputs and supervision

The model takes six RGB images resized to 224 × 224, calibration and timing, an English navigation instruction, ego pose and motion. It outputs 12 ego-frame waypoints over six seconds. The planner stabilizes near-stationary headings and selects a speed profile along a command-conditioned reference path when history is available. See [inference](INFERENCE.md).

Training used 21,376 records from 595 scenes of nuScenes trainval. The loss combines trajectory imitation and geometric supervision against annotated obstacle tracks. The reported results use recent front camera poses from local metadata, an explicit stop rule, alignment to measured motion, [cruise refinement](ARCHITECTURE.md#cruise-refinement) and lane guidance from the current localized pose and nuScenes expansion maps. Future obstacle boxes are excluded from inference. The recorded maneuver supplies the command during the benchmark.

## Performance and intended use

The selected validation contact rate was **7.94%**. On the internal test split, **9.09%** of planned trajectories overlapped an annotated obstacle at least once. ADE was **1.778 m** and FDE was **4.196 m**. The final position error exceeded 2 m on **60.36%** of internal test examples. See the [full evaluation](EVALUATION.md) and [machine-readable results](../results/metrics.json).

This model is for offline research on command-conditioned imitation. The experiment does not establish real-time feasibility, traffic-rule compliance, route selection, closed-loop reliability or safety. Turning and stop commands have higher test contact rates than straight commands. Localization errors or incorrect lane matches can introduce new contacts. The results require the mapped benchmark setup and exclude external tracks, stop lines and speed limits. Optional traffic checks use caller-supplied tracks and assume constant velocities. The camera network does not supply actor tracks. The explicit stop command assumes straight forward braking. A separate user-supplied stop line can limit progress along a curve. It cannot identify signals or decide when to restart. The unconstrained simulator example shows motion through a red-light approach. Do not connect the model to a real vehicle.

See the [dataset terms](https://www.nuscenes.org/terms-of-use) and linked upstream model cards before use or redistribution. The [Apache 2.0 license](../LICENSE) covers the project code.
