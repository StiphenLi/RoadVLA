# RoadVLA

**Six cameras · One navigation command · A six-second ego plan**

RoadVLA plans a trajectory for the vehicle carrying the cameras. Give it six calibrated RGB views, the current vehicle state and a navigation command. It returns 12 timed waypoints in the vehicle’s coordinate frame, with speed and heading at each step.

SigLIP and Qwen2.5 produce a reference path trained with collision supervision on **nuScenes v1.0-trainval**. For moving maneuvers with a speed history, the planner compares five speed profiles, limits acceleration and braking, and weighs progress against changes in acceleration. You can impose a speed limit, specify a stop line or supply current obstacle tracks to check braking alternatives. Localized nuScenes inputs also support lane guidance.

[Install](#install) · [Run the example](#run-the-example) · [Prepare nuScenes](#prepare-nuscenes) · [Train](#train) · [Evaluate](#evaluate) · [Model card](docs/MODEL_CARD.md)

## A right turn in CARLA

![Six synchronized CARLA views with the planned trajectory for a right turn](examples/carla/overview.png)

The vehicle starts at **5.92 m/s**. With the command `turn_right`, the six-second plan ends **37.19 m forward and 10.32 m right** of the starting pose. Each dot represents half a second. The plot shows rightward distance as positive, while the JSON uses positive Y to the left.

Changing the constraints changes the plan for the same six images. A speed limit of 4 m/s places the endpoint 22.55 m forward. With a [synthetic stationary obstacle](examples/carla/tracks.json) 14 m ahead instead, the planner selects braking and stops 8.76 m forward. The obstacle is an explicit input added for this example. The cameras did not detect it.

The front view shows a red light. The unconstrained turn plan continues through the approach. With a **user-supplied stop line at 16 m**, the plan travels **12.76 m** along the curve and holds position for the final two seconds. The remaining distance accounts for the vehicle footprint and a 1 m margin. The line is hypothetical. RoadVLA does not detect traffic signals or measure the line from the images. No controller executed these paths.

![Planned travel and speed with and without an explicit stop line](examples/carla/stop-line.png)

[Six input images](examples/carla/) · [Calibration and vehicle state](examples/carla/views.json) · [Right turn](examples/carla/plan.json) · [Right turn with a stop line](examples/carla/stop-line.json)

### Yielding to a crossing vehicle

A [synthetic actor](examples/carla/crossing.json) starts 14 m ahead and 8 m to the right, moving left at 4 m/s. Both plans brake for three seconds. Braking alone limits travel to **8.77 m**. With [optional recovery](docs/INFERENCE.md#yield-and-resume), the plan accelerates again after 3 s and travels **20.45 m** over six seconds. The planner checks the complete path against every supplied track, including motion between waypoints.

![Distance and speed for the same synthetic crossing with braking alone and with recovery](examples/carla/yield.png)

This experiment isolates the moving obstacle. The track is an external input and the visible traffic signal is outside the experiment. Recovery is off by default and incompatible with an explicit stop or a stop line. [Inspect the plan](examples/carla/yield.json) or compare requests 6 and 7 in the [sequence example](#process-several-observations-in-one-session).

## Results on nuScenes trainval

The benchmark uses **six cameras, a navigation command, ego pose history and a static nuScenes map**. One checkpoint contains the six-camera network, motion prior and learned progress cost. The benchmark supplies no stop lines, external tracks or speed limits. The planner estimates speed and turn rate from recent poses, brakes on an explicit stop command and uses connected lanes to refine turns and lane following. The planner aligns the first segments with measured motion. For straight driving and lane following, it also adjusts speed when recent and keyframe acceleration agree in sign. We selected the planning rules on validation before scoring the internal test split.

| RoadVLA split | Scenes | Examples | ADE ↓ | FDE ↓ | Plans with contact ↓ |
|---|---:|---:|---:|---:|---:|
| Validation | 128 | 4,599 | 1.717 m | 4.143 m | 365 / 4,599 **(7.94%)** |
| Internal test | 127 | 4,576 | 1.778 m | 4.196 m | 416 / 4,576 **(9.09%)** |

ADE averages position errors over valid waypoints. FDE measures error at the final valid waypoint. A plan counts once if the vehicle footprint touches or overlaps an annotated obstacle at any covered sample time. The same geometry flags 2.64% of recorded test trajectories. Mean planned travel is 28.78 m, compared with 28.49 m recorded.

Lane guidance applied to **1,649 of 4,576** internal test plans. The test includes 650 turns. Of these, 37 of 302 left turns (12.25%) and 30 of 348 right turns (8.62%) had contact. Straight and stop commands bypass lane guidance. Every example remains in the results.

In [paired checks against recorded motion](docs/EVALUATION.md#paired-contact-analysis), 307 test observations had contact only on the planned path and 109 had contact on both paths. Lane following and straight driving accounted for 243 of those 307 plan-only cases. All 416 plans with contact count toward the reported rate.

On the 3,418 internal test observations with [six full seconds of coverage](docs/EVALUATION.md#error-over-time), mean position error grows from **0.215 m at 1 s** to **4.610 m at 6 s**. Across all test observations, [cruise refinement](docs/EVALUATION.md#effect-of-cruise-refinement) slightly reduces mean errors. The share of plans with an endpoint error above 2 m rises from **59.75% to 60.36%**. The small contact reduction is uncertain across scenes.

These are open-loop measurements on a scene-disjoint split of trainval. The internal test set has been used for repeated development comparisons. Commands are derived from the recorded maneuver. The percentages do not measure real-world crash probability or performance on the official nuScenes test server.

[Evaluation protocol and results by maneuver](docs/EVALUATION.md) · [Aggregate results as JSON](results/metrics.json)

## Install

Use Git, [Git LFS](https://git-lfs.com/) and **Python 3.11**. Run commands from the repository root after cloning. The tested CUDA environment uses PyTorch 2.8.0 and torchvision 0.23.0 with CUDA 12.8.

```sh
git lfs install
git clone https://github.com/StiphenLi/RoadVLA.git
cd RoadVLA
```

**Windows PowerShell** with Python 3.11 on PATH or in the active Conda environment

```powershell
.\scripts\setup.ps1 -Python (Get-Command python.exe).Source -Torch cu128
.\.venv\Scripts\Activate.ps1
```

**Linux**

```bash
PYTHON_BIN=python3.11 bash scripts/setup.sh
source .venv/bin/activate
```

Both scripts create `.venv` and install the project, nuScenes tools, training dependencies and quality checks. For Conda, a CPU installation, custom cache locations or a manual installation, see [Installation](docs/INSTALLATION.md).

Download the pinned SigLIP and Qwen backbones once. Check the single Git LFS checkpoint against its SHA-256 digest.

```sh
python -m scripts.download_models
python -m scripts.download_published_checkpoint
python -m pip check
```

## Run the example

The included CARLA snapshot works without a simulator or a nuScenes download. The model automatically selects the available device. Use `--device cuda` to require CUDA.

```sh
python -m infer --config configs/surround.yaml --checkpoint checkpoints/roadvla-surround.safetensors --views examples/carla/views.json --command turn_right --output outputs/plan.json
python -m scripts.render_example --plan outputs/plan.json --output outputs/example.png
```

Open `outputs/example.png` or inspect `outputs/plan.json`. See [Inference](docs/INFERENCE.md) to supply localized observations with `--map-root data/nuscenes` or capture another CARLA frame.

Try the same turn with three different constraints. The [planning guide](docs/INFERENCE.md) describes the units, observation format and failure behavior.

```sh
python -m infer --checkpoint checkpoints/roadvla-surround.safetensors --views examples/carla/views.json --command turn_right --stop-line-m 16 --output outputs/stop-line.json
python -m infer --checkpoint checkpoints/roadvla-surround.safetensors --views examples/carla/views.json --command turn_right --speed-limit-mps 4 --output outputs/limited.json
python -m infer --checkpoint checkpoints/roadvla-surround.safetensors --views examples/carla/views.json --command turn_right --tracks examples/carla/tracks.json --output outputs/braking.json
```

### Process several observations in one session

Use the [sample request list](examples/carla/requests.json) to run seven requests with one model load. The examples reuse the same six views and vary the command and constraints. Compact mode precomputes all ten supported Qwen prompts and releases the language encoder before the first frame.

```sh
python -m scripts.plan_sequence --requests examples/carla/requests.json --output outputs/carla-sequence --compact
```

Choose a new output directory. It will contain one numbered JSON per request and a timing summary. On an RTX 4090, median time per request fell from 229 ms to 147 ms in a [40-request CARLA comparison](docs/INFERENCE.md#repeated-inference). This measurement includes image loading and writing the plan. Model startup is measured separately.

## Prepare nuScenes

Training and benchmarking require the **full trainval split, all six cameras and map expansion**. Register at [nuScenes](https://www.nuscenes.org/nuscenes#download) and accept the [dataset terms](https://www.nuscenes.org/terms-of-use) before downloading. The repository distributes no nuScenes files.

```sh
python -m dataset.download_nuscenes_trainval --root data/nuscenes --archive-dir data/nuscenes-archives --cameras all
python -m dataset.download_nuscenes_maps --root data/nuscenes
python -m dataset.download_nuscenes_trainval --root data/nuscenes --cameras all --verify-only
python -m dataset.download_nuscenes_maps --root data/nuscenes --verify-only
```

The downloader transfers all ten blob archives sequentially, extracts the camera keyframes and removes each completed archive by default. Repeat the same command after an interruption. Expect **204,894 camera keyframes**. See the [dataset guide](docs/DATASET.md) for storage planning and manual access.

```sh
python -m dataset.preprocess_nuscenes --config configs/surround.yaml
python -m scripts.verify_setup --config configs/surround.yaml --require-dataset --require-cuda --check-maps --check-images --check-models
```

Preprocessing produced 21,376 training examples, 4,599 validation examples and 4,576 internal test examples across 850 scenes. Keep all data under `data/` and run artifacts under `outputs/`.

## Train

The following single-GPU recipe uses an effective batch of eight and a ten-epoch budget. It trains a new model from the pinned backbones. Use the [training guide](docs/TRAINING.md) for smaller physical batches, resuming and checkpoint selection.

```sh
python -u train.py --config configs/surround.yaml --set data.batch_size=8 --set data.num_workers=2 --set training.gradient_accumulation_steps=1 --set training.epochs=10 --set training.early_stopping_patience=10
```

After the ten epochs, fit the motion prior and progress cost on the training split. The script packages all components in one checkpoint.

```sh
python -m scripts.fit_motion_prior --checkpoint outputs/surround/checkpoints/last.pt --output outputs/surround/roadvla-surround.safetensors
```

## Evaluate

To reproduce the reported metrics, run the benchmark on the distributed checkpoint with the four verified nuScenes expansion maps. Keep the original trainval metadata in place. The benchmark reads past camera poses from `sample_data.json` and `ego_pose.json` without opening any sweep images. It scores the final trajectory and the recorded reference with identical vehicle geometry.

```sh
python -m scripts.benchmark_release --split val --device cuda --output outputs/release-val
python -m scripts.benchmark_release --split test --device cuda --output outputs/release-test
```

Each command requires a fresh output directory. Read `metrics.json` for the summary. Keep the per-example `paired.jsonl` local. [Compare two runs](docs/EVALUATION.md#compare-two-runs) to count contacts removed or introduced and assess how results vary across scenes. Use [the standard evaluator](docs/EVALUATION.md) for your own training checkpoints.

## Documentation

| Guide | Contents |
|---|---|
| [Installation](docs/INSTALLATION.md) | Python, GPU dependencies, caches and tests |
| [Data](docs/DATASET.md) | Access, extraction, calibration and command labels |
| [Architecture](docs/ARCHITECTURE.md) | Fusion, losses and vehicle geometry |
| [Training](docs/TRAINING.md) | Batch sizing, monitoring and resuming |
| [Evaluation](docs/EVALUATION.md) | Metrics, ablations and limitations |
| [Inference](docs/INFERENCE.md) | Input schema, commands and CARLA capture |
| [Model card](docs/MODEL_CARD.md) | Weights, provenance and intended use |
| [Troubleshooting](docs/TROUBLESHOOTING.md) | Setup, cache and data issues |

RoadVLA source code is licensed under [Apache 2.0](LICENSE). nuScenes, the upstream pretrained models and CARLA assets have their own terms.
