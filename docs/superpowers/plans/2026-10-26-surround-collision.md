# Surround-camera collision-aware planning implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Deliver a trainable, documented six-camera RoadVLA with annotation-based collision supervision and evaluation; the user runs the real training and publishes results.

**Architecture:** Share the existing vision tower across ordered views, add view identity and calibrated camera geometry, and fuse all patch tokens with navigation and ego state. Future obstacle boxes belong exclusively to the loss/evaluator, never the policy inputs. Preserve explicit single-camera configurations and checkpoint loading.

**Tech Stack:** Python, PyTorch, SigLIP, Qwen, nuScenes devkit, YAML, unittest.

**Spec:** User-requested six-camera input, collision handling, coherent command-conditioned imitation, complete download/install/preflight/train/evaluate/inference instructions, and push to StiphenLi/RoadVLA. No claimed results for the new model.

## Global Constraints

- Fixed current-ego coordinates: x forward, y left; 12 future points at 0.5 s.
- Use all six nuScenes cameras in a deterministic order, with calibration and timestamp checks.
- Future annotations are supervision only; distinguish missing annotations from an annotated empty scene.
- Recorded-future commands are explicitly labeled oracle maneuver supervision. Do not pair a changed command with the unchanged recorded target.
- Keep old checkpoints usable with their original single-camera profiles; incompatible new profiles fail clearly.
- No full dataset download or long training in this development session.

## Review Focus

- Omitted views, swapped ordering, invalid calibration and excessive timestamp skew must fail before training.
- Collision geometry must include oriented footprints, masks, time alignment, intermediate samples and finite nonzero gradients.
- Disappearing/appearing annotations must not be extrapolated or counted as confirmed empty observations.
- No ground-truth obstacle or target tensors may enter policy.forward.
- Old model state dictionaries must not silently become six-view checkpoints.

## Task 1: Data contract and preprocessing

**Files:** `dataset/schema.py`, `dataset/cameras.py`, `dataset/obstacles.py`, `dataset/preprocess_nuscenes.py`, `utils/config.py`, `tests/test_surround_collision.py`.

**Interfaces:** Ordered camera records and fixed-grid tracked obstacle targets, plus explicit coverage masks in FrameRecord; legacy records remain readable.

- [x] Add regression fixtures for transformed boxes, wrapped yaw interpolation, observation masks, camera timestamps and schema round trips.
- [x] Implement cameras and obstacle target extraction from nuScenes tables without requiring raw LiDAR.
- [x] Make maneuver-oracle preprocessing explicit and retain map-context as a documented legacy option.
- [x] Verify fixture expectations and absence of future targets in model inputs.

## Task 2: Shared multi-view policy and all entry points

**Files:** `dataset/nuscenes_dataset.py`, `models/roadvla.py`, `models/checkpoint.py`, `infer.py`, `training/engine.py`, `evaluation/evaluator.py`, `scripts/verify_setup.py`.

**Interfaces:** Pixels `[B,V,3,H,W]`, camera geometry `[B,V,22]`; optional arguments preserve legacy `[B,3,H,W]` operation.

- [x] Test all views affect visual tokens, missing geometry fails, and a legacy checkpoint is rejected by a surround profile.
- [x] Encode all views with shared weights, camera embeddings and calibration features.
- [x] Carry camera data through training, evaluation, real-model preflight and multi-view inference JSON.
- [x] Verify save/load and one-epoch offline integration with tiny backbones.

## Task 3: Collision objective and measurements

**Files:** `models/collision.py`, `models/losses.py`, `evaluation/collision.py`, `training/engine.py`, `evaluation/evaluator.py`, `tests/test_surround_collision.py`.

**Interfaces:** Obstacle boxes `[B,A,T+1,5]` in `(x,y,yaw,length,width)` order, agent-valid and observation-coverage masks; no fixed agent truncation.

- [x] Test separated, intersecting, rotated, masked and between-waypoint collisions, including gradients.
- [x] Implement differentiable oriented-rectangle separation penalty with configurable footprint/margin and sampled-time overlap metrics.
- [x] Export collision, ground-truth collision and coverage measurements alongside ADE/FDE and progress; support a documented validation selection score.
- [x] Verify empty annotations do not fabricate collision-free metrics.

## Task 4: Download, preflight and final documentation

**Files:** `dataset/download_nuscenes_trainval.py`, `dataset/validation.py`, `configs/*surround*.yaml`, README and all user guides, CI.

- [x] Test selective six-camera extraction, receipts and upgrade from a CAM_FRONT-only download.
- [x] Add complete default training profile and small-data debugging profile with matching preflight requirements.
- [x] Rewrite theory, data, training, evaluation and inference documentation; isolate historical checkpoint instructions and remove results from the main workflow.
- [x] Run offline suite, lint, type checking, package/dependency and CLI checks. Inspect the final diff, commit and push; verify the remote commit and CI where available.

## Execution record

- Implemented inline under the user's authorization to implement and push; no long training or full dataset download was performed.
- Ruling: future annotations remain supervision only. The delivered research planner does not claim a closed-loop collision-free controller or drivable-area objective.
- Ruling: use compressed NPZ target sidecars and zero loader workers by default to avoid duplicating a large actor history in Windows worker processes.
- Ruling: remove the French guide and links following the user's later instruction; publish English documentation only.
- Verified: 43 offline unit/integration tests; Ruff; mypy on 61 source files; source compilation; package installation/dependency compatibility; PowerShell parsing; official metadata/blob/map endpoints via HEAD.
- Fresh read-only review found the memory issue, verified its correction and reported no remaining actionable findings.
- Real nuScenes/GPU preflight and long training are explicitly left to the user.
- Publication is performed after the final verification in this work session.
