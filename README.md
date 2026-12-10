# RoadVLA

RoadVLA is a research implementation of command-conditioned ego trajectory prediction. It takes a nuScenes front-camera frame, a navigation command and the current vehicle state, then predicts twelve waypoints at 0.5-second intervals over six seconds.

## Repository contents and results

- [Training and evaluation guide](docs/TRAINING.md) covers installation, data and weight downloads, training, evaluation and the published checkpoint.
- [Dataset](docs/DATASET.md) describes splits, coordinate conventions and command provenance.
- [Inference](docs/INFERENCE.md) shows how to use a checkpoint for a single frame.
- [Architecture](docs/ARCHITECTURE.md), [Model card](docs/MODEL_CARD.md) and [Troubleshooting](docs/TROUBLESHOOTING.md) describe the implementation and limitations.

The release checkpoint is epoch 8 of the 10-epoch balanced training run. Its validation ADE/FDE was 2.181/5.051 m. On 4,576 internal test examples, ADE/FDE was 2.266/5.163 m and the final-point miss rate at 2 m was 65.6%. The [checkpoint release](https://github.com/StiphenLi/RoadVLA/releases/tag/trainval-balanced-v1) contains the two parts of this single checkpoint.

For this experiment, the navigation command comes from the recorded future motion. The scores measure how closely the predicted trajectory matches the recording when the maneuver is supplied.

## 1. Install the environment

The reference run used Windows, Python 3.12.13, torch 2.11.0 with CUDA 12.8 and an RTX 3090. Allow about 3.5 GB per training checkpoint, plus space for the dataset, backbones and temporary files.

```powershell
git clone https://github.com/StiphenLi/RoadVLA.git
Set-Location RoadVLA
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0 torchvision==0.26.0
& $python -m pip install -r requirements-reproduction-windows.txt
& $python -m pip install -e '.[nuscenes,train,dev]'
& $python -m pip check
& $python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()"
```

On Linux, create the environment with `python3.12 -m venv .venv`, activate it with `source .venv/bin/activate`, install the appropriate [CUDA wheel pair](https://pytorch.org/get-started/previous-versions/) and install `python -m pip install -e '.[nuscenes,train,dev]'`. Use the Windows lock file for the recorded Windows environment. Hardware, libraries and persistent data-loader workers can affect numerical reproducibility.

## 2. Download and prepare nuScenes

Review the [nuScenes terms](https://www.nuscenes.org/terms-of-use). The reference run used just the `CAM_FRONT` keyframes, trainval tables and four map expansions. The download below is a community mirror of the camera subset, about 5.53 GB. The [dataset guide](docs/DATASET.md) includes the official archive workflow.

```powershell
$hf = '.\.venv\Scripts\hf.exe'
New-Item -ItemType Directory -Force datasets/nuscenes | Out-Null
& $hf download Xiaodong/Nuscenes-v1.0-trainval-CAM_FRONT samples.zip v1.0-trainval_meta.tgz --repo-type dataset --local-dir datasets/nuscenes
& $python -c "from pathlib import Path; from dataset.download_nuscenes_trainval import _extract_metadata; from dataset.download_nuscenes_maps import safe_extract_zip; root=Path('datasets/nuscenes'); _extract_metadata(root/'v1.0-trainval_meta.tgz',root); safe_extract_zip(root/'samples.zip',root)"
& $python -m dataset.download_nuscenes_maps --root datasets/nuscenes --url https://motional-nuscenes.s3.amazonaws.com/public/v1.0/nuScenes-map-expansion-v1.3.zip
& $python -m dataset.download_nuscenes_trainval --root datasets/nuscenes --verify-only
& $python -m dataset.download_nuscenes_maps --root datasets/nuscenes --verify-only
& $python -m dataset.preprocess_nuscenes --config configs/trainval_balanced.yaml
& $python scripts/verify_setup.py --config configs/trainval_balanced.yaml --require-dataset --require-cuda --check-images
```

Stop and inspect any failing command. The raw dataset should contain 34,149 camera keyframes across 850 scenes. The reference preprocessing yielded 21,376 train, 4,599 validation and 4,576 test records. Splits are disjoint by scene within trainval.

## 3. Download the pretrained backbones

```powershell
& $hf download google/siglip-base-patch16-224 config.json preprocessor_config.json model.safetensors --local-dir models_cache/google/siglip-base-patch16-224
& $hf download Qwen/Qwen2.5-0.5B-Instruct config.json tokenizer.json tokenizer_config.json merges.txt vocab.json model.safetensors --local-dir models_cache/Qwen/Qwen2.5-0.5B-Instruct
$env:HF_HUB_OFFLINE = '1'
$env:USE_HUB_KERNELS = 'NO'
$env:DISABLE_KERNEL_MAPPING = '1'
```

Reference SHA-256 for the SigLIP weights is `2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8`. For Qwen it is `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`. You can check them with `Get-FileHash`. The environment variables allow the already downloaded backbones to run locally without fetching optional Transformers kernels.

## 4. Train or download the published checkpoint

To train the recorded 10-epoch profile, run the forward/backward preflight and then start training.

```powershell
& $python scripts/verify_setup.py --config configs/trainval_balanced.yaml --require-dataset --require-cuda --check-models
& $python -u train.py --config configs/trainval_balanced.yaml
```

Use `outputs/trainval-balanced-10/checkpoints/best.pt` for evaluation. To resume an interrupted run, pass its `resolved_config.yaml` to `--config` and its `last.pt` to `--resume`. Checkpoints are written at epoch boundaries. The log and TensorBoard events are in the run directory.

To use the published epoch-8 checkpoint directly, download and verify both parts with this command. For single-frame inference you can skip the full nuScenes download and provide your own image and vehicle state.

```powershell
& $python -m scripts.download_published_checkpoint
```

The reassembled file is `checkpoints/roadvla-trainval-epoch8.pt`. To assemble already downloaded [release assets](https://github.com/StiphenLi/RoadVLA/releases/tag/trainval-balanced-v1), pass `--assets-dir <directory>`. Both parts and the assembled file are checked against SHA-256.

## 5. Evaluate or run inference

```powershell
$checkpoint = 'checkpoints/roadvla-trainval-epoch8.pt'
# For a fresh run, use outputs/trainval-balanced-10/checkpoints/best.pt instead.
& $python -u evaluate.py --config configs/trainval_balanced.yaml --checkpoint $checkpoint --split test --device cuda --output-dir outputs/trainval-test
```

Open `outputs/trainval-test/report.html` and inspect `metrics.json` and `predictions.jsonl`. ADE is the mean error across valid waypoints. FDE is the error at the last valid waypoint. See [single-frame inference](docs/INFERENCE.md) for supplying a command directly.

## Reproduce the right-turn example

Start from the published checkpoint and train the three-epoch cumulative-distance profile. The run selects its checkpoint by validation ADE. The reference illustration used the first fine-tuning epoch.

```powershell
& $python -u train.py --config configs/trainval_distance.yaml --init-checkpoint $checkpoint
& $python -u -m scripts.compare_intersections --run-dir outputs/trainval-distance-3 --checkpoint outputs/trainval-distance-3/checkpoints/epoch-0001.pt --device cuda --right-positive
```

The comparison plots and per-example metrics appear in `outputs/trainval-distance-3/inference/intersections`. The straight test example in the README uses the published checkpoint.

## Examples

![Right turn in scene-0234](examples/scene-0234-turn_right.png)

**Validation · scene-0234 · right turn.** This comparison uses the three-epoch cumulative-distance fine-tune and has a final displacement error of 0.983 m. Reproduce this fine-tune using the [training guide](#reproduce-the-right-turn-example).

![Straight driving in scene-0787](examples/test-go_straight.png)

**Test · scene-0787 · straight.** This low-error example was selected from full six-second straight-driving test trajectories with at least 12 m of forward travel. The published epoch-8 checkpoint has a final displacement error of 0.079 m on the illustrated frame.

The examples incorporate adapted nuScenes camera imagery and recorded trajectories from Motional. They are provided for non-commercial use under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and the [nuScenes Terms of Use](https://www.nuscenes.org/terms-of-use). RoadVLA code is licensed under [Apache-2.0](LICENSE). The checkpoint also incorporates SigLIP and Qwen weights, whose source licenses are linked in the [model card](docs/MODEL_CARD.md).
