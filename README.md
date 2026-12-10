# RoadVLA

RoadVLA is a research implementation of command-conditioned ego trajectory prediction. It takes a nuScenes front-camera frame, a navigation command and the current vehicle state, then predicts twelve waypoints at 0.5-second intervals over six seconds.

## Reproduce the results

- [Training and evaluation guide](docs/TRAINING.md) covers installation, data and weight downloads, training, evaluation and the published checkpoint.
- [Dataset](docs/DATASET.md) describes splits, coordinate conventions and command provenance.
- [Inference](docs/INFERENCE.md) shows how to use a checkpoint for a single frame.
- [Architecture](docs/ARCHITECTURE.md), [Model card](docs/MODEL_CARD.md) and [Troubleshooting](docs/TROUBLESHOOTING.md) describe the implementation and limitations.

The published checkpoint is epoch 8 of the 10-epoch balanced oracle run. Its validation ADE/FDE was 2.181/5.051 m. On 4,576 internal test examples, ADE/FDE was 2.266/5.163 m and the final-point miss rate at 2 m was 65.6%. The [checkpoint release](https://github.com/StiphenLi/RoadVLA/releases/tag/oracle-trainval-v1) contains the two parts of this single checkpoint.

The oracle experiment derives navigation commands from the recorded future trajectory. Its scores measure imitation with the maneuver supplied. Live route following requires commands available before the maneuver and a separate evaluation protocol.

## Examples

![Right turn in scene-0234](examples/scene-0234-turn_right.png)

**Validation · scene-0234 · right turn.** This comparison uses the three-epoch cumulative-distance fine-tune and has a final displacement error of 0.983 m. Reproduce this fine-tune using the [training guide](docs/TRAINING.md#reproduce-the-right-turn-example).

![Straight driving in scene-0787](examples/test-go_straight.png)

**Test · scene-0787 · straight.** This low-error example was selected from full six-second straight-driving test trajectories with at least 12 m of forward travel. The published epoch-8 checkpoint has a final displacement error of 0.079 m on the illustrated frame.

The examples incorporate adapted nuScenes camera imagery and recorded trajectories from Motional. They are provided for non-commercial use under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and the [nuScenes Terms of Use](https://www.nuscenes.org/terms-of-use). RoadVLA code is licensed under [Apache-2.0](LICENSE). The checkpoint also incorporates SigLIP and Qwen weights, whose source licenses are linked in the [model card](docs/MODEL_CARD.md).
