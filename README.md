# RoadVLA

RoadVLA is a research pipeline for **six-camera, command-conditioned ego trajectory planning** on nuScenes. The main profile takes the six surrounding camera views, their calibration, a navigation command and the current vehicle state. It predicts twelve ego-frame waypoints over six seconds.

The repository includes data download and verification, preprocessing, shared SigLIP visual encoding, Qwen text encoding, multi-view fusion, trajectory and collision losses, training/resume, evaluation and inference. **The surround model has no published training results or trained checkpoint yet. Run the training and evaluation yourself.** The older release is a separate single-camera model.

- [Installation and training](docs/TRAINING.md)
- [Data, cameras and command supervision](docs/DATASET.md)
- [Architecture and mathematical objectives](docs/ARCHITECTURE.md)
- [Inference with your own command](docs/INFERENCE.md)
- [Evaluation protocol](docs/EVALUATION.md)
- [Model card and scope](docs/MODEL_CARD.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)
- [Historical single-camera checkpoint](docs/LEGACY_CHECKPOINT.md)

## Main workflow

Run commands from the cloned repository root. Use Python 3.11 and an appropriate NVIDIA PyTorch installation for long training. CPU is supported for development tests; GPU memory demand must be measured with the real-batch preflight.

### Windows PowerShell

```powershell
git clone https://github.com/StiphenLi/RoadVLA.git
Set-Location RoadVLA
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
$python = '.\.venv\Scripts\python.exe'
& $python -m dataset.download_nuscenes_trainval --root data/nuscenes --archive-dir data/nuscenes-archives --cameras all
& $python -m dataset.download_nuscenes_maps --root data/nuscenes
& $python -m dataset.download_nuscenes_trainval --root data/nuscenes --cameras all --verify-only
& $python -m dataset.preprocess_nuscenes --config configs/surround.yaml
& $python -m scripts.download_models
& $python scripts/verify_setup.py --config configs/surround.yaml --require-dataset --require-cuda --check-images --check-models
& $python -u train.py --config configs/surround.yaml
& $python -u evaluate.py --config outputs/surround/resolved_config.yaml --checkpoint outputs/surround/checkpoints/best.pt --split test --device cuda
```

Run these stages in order and stop if a command fails. The setup script stops on installation errors; stop subsequent commands if any stage fails.

### Linux

```bash
git clone https://github.com/StiphenLi/RoadVLA.git
cd RoadVLA
PYTHON_BIN=python3.11 bash scripts/setup.sh
source .venv/bin/activate
python -m dataset.download_nuscenes_trainval --root data/nuscenes --archive-dir data/nuscenes-archives --cameras all
python -m dataset.download_nuscenes_maps --root data/nuscenes
python -m dataset.download_nuscenes_trainval --root data/nuscenes --cameras all --verify-only
python -m dataset.preprocess_nuscenes --config configs/surround.yaml
python -m scripts.download_models
python scripts/verify_setup.py --config configs/surround.yaml --require-dataset --require-cuda --check-images --check-models
python -u train.py --config configs/surround.yaml
python -u evaluate.py --config outputs/surround/resolved_config.yaml --checkpoint outputs/surround/checkpoints/best.pt --split test --device cuda
```

The official downloader processes all ten blob archives and retains all six camera keyframe folders. **Selective extraction reduces stored data, not the official archive download volume. A CAM_FRONT-only mirror is insufficient.** Review the [nuScenes terms](https://www.nuscenes.org/terms-of-use) before downloading. Raw LiDAR, radar and sweeps are not needed by this model.

For a smaller real-data check, use nuScenes mini and `configs/surround_mini.yaml`; see [training](docs/TRAINING.md). Do not mistake a mini run for training on all trainval scenes.

## What collision-aware means here

Training penalizes overlap/proximity between the predicted ego footprint and annotated future obstacle footprints. Evaluation measures sampled-time oriented-box collisions, annotation coverage, command compliance and progression, alongside ADE/FDE. Future obstacle boxes and the future ego trajectory are **supervision only**; the policy receives current observations and the command.

This implementation is an offline research planner. It does not contain a closed-loop simulator, a dedicated obstacle tracker/predictor, a drivable-area loss or an emergency controller. Six cameras and a collision objective do not establish collision-free driving. The [evaluation guide](docs/EVALUATION.md) explains what can be measured and what still needs closed-loop experiments.

## Command-conditioned learning

If a recording turns right, its training command is right and its target is that recorded right turn. The main profile derives a coarse maneuver label from the recording and explicitly marks it `trajectory_oracle`. At inference you supply the command; no future trajectory is required. Do not change a training command to left while keeping a right-turn target. Do not evaluate a requested left turn against a recorded right turn using ADE/FDE.

## Development checks

```bash
python -m ruff check .
python -m mypy .
python -m unittest discover -s tests -v
```

Offline tests use fixtures and small randomly initialized networks. They exercise six-view inputs, collision geometry and gradients, checkpoint migration, preprocessing and the training/evaluation/inference lifecycle. They do not replace a real-data GPU preflight or the long training run.

Code: [Apache-2.0](LICENSE). Dataset and any imagery remain subject to [nuScenes terms](https://www.nuscenes.org/terms-of-use); pretrained backbones have their own [licenses](docs/MODEL_CARD.md).
