# RoadVLA surround collision-aware model card

## Status

This is the training/inference implementation for a new six-camera research model. **No trained surround checkpoint or measured surround results are published.** The user must run the real-data preflight, train and evaluate. Offline test fixtures do not establish model quality.

The historical `trainval-balanced-v1` release uses one front camera and no collision objective. It is not a ready-to-use surround model. See [legacy checkpoint](LEGACY_CHECKPOINT.md) for compatible use or explicit weight initialization.

## Interface and training

Inputs: six calibrated RGB views, current ego state/pose and one navigation command. Output: twelve XY waypoints, derived heading/speed, optional uncertainty and auxiliary controls, over six seconds in the fixed current ego frame.

The shared visual backbone is [SigLIP base](https://huggingface.co/google/siglip-base-patch16-224). The language backbone is [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). Learned camera identity/calibration features and Perceiver fusion connect them to a continuous trajectory head.

The main profile uses nuScenes trainval with disjoint internal scene splits, coarse recorded-maneuver commands and future obstacle boxes for loss/evaluation only. This is imitation conditioned on the supplied maneuver. It does not independently infer the desired navigation route.

## Intended use and limitations

Intended for offline planning research and subsequent simulation experiments. Collision supervision uses sampled-time planar annotated footprints, with configurable dimensions and masks. It does not cover every object, continuous time, road legality or reactions of other agents.

No explicit surround depth/BEV reconstruction, temporal video encoder, learned object tracker/predictor, drivable-area objective, runtime collision filter, closed-loop simulator or emergency controller is included. Six views improve available coverage but their benefit must be demonstrated by training and evaluation. The model is not certified for real-vehicle control.

## Licenses

RoadVLA source code is [Apache-2.0](../LICENSE). Review [nuScenes terms](https://www.nuscenes.org/terms-of-use) for data/imagery, and each upstream backbone's model card/license before using or distributing weights. Historical example images are not results for the new model and remain subject to their original dataset terms. Do not upload datasets or multi-gigabyte checkpoints into ordinary Git history.
