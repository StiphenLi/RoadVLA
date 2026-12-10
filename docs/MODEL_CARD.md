# RoadVLA balanced trainval checkpoint

The published checkpoint is epoch 8 of the balanced 10-epoch run. The checkpoint was selected by the lowest validation ADE. The model expects one `CAM_FRONT` image, current ego state and a maneuver command. It produces twelve ego-frame waypoints over six seconds.

| Split | Examples | ADE | FDE |
|---|---:|---:|---:|
| Internal validation | 4,599 | 2.181 m | 5.051 m |
| Internal test | 4,576 | 2.266 m | 5.163 m |

The test miss rate is 65.6% with a 2 m final-point threshold. The evaluation commands are derived from the recorded future motion. The scores measure open-loop imitation given the maneuver. A model deployed on independent navigation commands would require a separate evaluation. RoadVLA is a research project for offline evaluation and simulation.

Training data is [nuScenes](https://www.nuscenes.org/terms-of-use). The model incorporates [SigLIP](https://huggingface.co/google/siglip-base-patch16-224) and [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). Review the dataset and upstream model terms before using the weights.
