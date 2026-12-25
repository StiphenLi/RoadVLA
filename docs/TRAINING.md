# Installation, preflight and training

The main recipe is `configs/surround.yaml`: all six cameras, nuScenes trainval, explicit recorded-maneuver supervision and collision loss. No surround results or trained weights are supplied.

## 1. Environment

Run commands from the repository root. Python 3.11 is the recommended environment. Choose a matching torch/torchvision CUDA build supported by your GPU/driver; the setup scripts default to the PyTorch cu124 index and require torch >= 2.6.

Windows:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
$python = '.\.venv\Scripts\python.exe'
& $python -m pip check
& $python -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0)); assert torch.cuda.is_available()"
```

Choose a different supported CUDA index with `scripts/setup.ps1 -Torch cu128`, or `-Torch cpu` for offline development. Python must already be installed and available to the launcher.

Linux:

```bash
PYTHON_BIN=python3.11 bash scripts/setup.sh
source .venv/bin/activate
python -m pip check
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()'
```

Override `TORCH_INDEX` when needed, for example `TORCH_INDEX=https://download.pytorch.org/whl/cu128 PYTHON_BIN=python3.11 bash scripts/setup.sh`.

## 2. All trainval cameras and maps

Review [nuScenes terms](https://www.nuscenes.org/terms-of-use). On Windows replace each `python` below with `& $python`.

```bash
python -m dataset.download_nuscenes_trainval --root data/nuscenes --archive-dir data/nuscenes-archives --cameras all
python -m dataset.download_nuscenes_maps --root data/nuscenes
python -m dataset.download_nuscenes_trainval --root data/nuscenes --cameras all --verify-only
python -m dataset.download_nuscenes_maps --root data/nuscenes --verify-only
python -m dataset.preprocess_nuscenes --config configs/surround.yaml
```

All ten official blob archives are processed. Their full network transfer is necessary for this downloader even though only camera keyframes are retained. Images from just CAM_FRONT, or two official archives, do not constitute the full surround training corpus. See [data](DATASET.md) for disk requirements, resumability, manual authorized downloads, schema and navigation policies.

Set a different dataset location consistently with `--set data.root=D:/datasets/nuscenes`. To avoid mixing old and new records, the surround profile uses its own processed-manifest directory.

## 3. Pretrained backbones

```bash
python -m scripts.download_models
```

This caches the public SigLIP and Qwen backbones named in the configuration. They are initialization weights, not a trained RoadVLA policy. A Hugging Face token may be supplied through `HF_TOKEN` if needed. Leave offline mode disabled for this initial download.

## 4. Check before the long run

```bash
python scripts/verify_setup.py --config configs/surround.yaml --require-dataset --require-cuda --check-images --check-models
```

This checks dependencies/CUDA, raw camera files, all manifests and scene separation, time grids, calibration, collision supervision, effective commands, and a **real configured batch through the actual backbones and backward pass**. Weights are not updated. It must pass on the machine where you will train. The full trainval check requires all 850 scenes; it rejects partial preprocessing.

Do not launch the long run after a failed check. The measured memory demand depends on GPU, precision and library versions; no universal VRAM or duration is promised.

The committed tests can be run independently of real data:

```bash
python -m ruff check .
python -m mypy .
python -m unittest discover -s tests -v
```

They verify software behavior with fixtures/small networks. They do not verify learned planning quality.

## 5. Train

```bash
python -u train.py --config configs/surround.yaml
```

Defaults: 30 epochs, physical batch 1, accumulation 8, AdamW, warmup/cosine learning rate, automatic precision. Maneuver balancing applies only to training. Adjust physical batch size after a passing memory check; keep the same overrides in preflight and training.

The portable default uses `num_workers=0`, avoiding Windows spawn copies of the in-memory manifest. Obstacle arrays are loaded lazily from compressed sidecars. Increase workers only after checking host RAM and throughput on your machine; raw nuScenes preprocessing still loads the devkit metadata tables.

```bash
python scripts/verify_setup.py --config configs/surround.yaml --set data.batch_size=2 --set training.gradient_accumulation_steps=4 --require-dataset --require-cuda --check-models
python -u train.py --config configs/surround.yaml --set data.batch_size=2 --set training.gradient_accumulation_steps=4
```

For Linux multi-GPU training:

```bash
torchrun --standalone --nproc_per_node=2 train.py --config configs/surround.yaml
```

The balanced sampler creates equal-length training shards with deterministic per-epoch sampling. Rare-class oversampling can repeat examples. Effective batch size includes GPU count. Evaluation shards avoid padding duplicates; aggregate metrics are synchronized.

The run directory contains `resolved_config.yaml`, logs, `history.jsonl`/`history.csv`, TensorBoard events and checkpoints. Inspect with:

```bash
python -m tensorboard.main --logdir outputs/surround
```

## 6. Selection and stopping

The main profile selects `best.pt` by minimum validation `planning_score = ADE + 20 * collision_rate`, with collision rate as a fraction. This tunable tradeoff is described in [architecture](ARCHITECTURE.md). The run stops after its epoch budget or eight validation checks without score improvement. Checkpoints are saved at epoch boundaries; `last.pt` is the latest completed epoch.

Inspect ADE/FDE, collision rate and coverage, target collision rate, predicted/target travel and command compliance together. Do not assume a lower training loss means better safety, or that a stopped vehicle is a successful planner.

Resume an interrupted run with its saved configuration and latest checkpoint:

```bash
python -u train.py --config outputs/surround/resolved_config.yaml --resume outputs/surround/checkpoints/last.pt
```

Preserve the objective, camera order and scheduler settings for a true resume. To extend an already completed run, start a new fine-tuning run with deliberate learning-rate/schedule settings rather than assuming the old finished cosine schedule is reset by `--resume`.

For new-run initialization from an existing compatible checkpoint:

```bash
python -u train.py --config configs/surround.yaml --init-checkpoint PATH_TO_CHECKPOINT.pt
```

An explicitly requested single-camera-to-surround initialization reuses matching old modules and initializes only the new camera modules. All other model fields must match; backbone name/path strings must match the checkpoint configuration. It is not optimizer resume and not proof the new cameras are already learned. See [legacy checkpoint](LEGACY_CHECKPOINT.md).

## 7. Evaluate and infer

```bash
python -u evaluate.py --config outputs/surround/resolved_config.yaml --checkpoint outputs/surround/checkpoints/best.pt --split test --device cuda
python -m scripts.export_inference_sample --config outputs/surround/resolved_config.yaml --split test --index 0 --output outputs/inference/views.json
python infer.py --config outputs/surround/resolved_config.yaml --checkpoint outputs/surround/checkpoints/best.pt --views outputs/inference/views.json --command turn_right --device cuda
```

The exporter writes current observations/ego state only. See [inference](INFERENCE.md) for custom cameras and commands and [evaluation](EVALUATION.md) for metric definitions and limits. Do not tune on the internal test set.

## Small real-data pilot

Use all views from nuScenes mini first:

```bash
python -m dataset.download_nuscenes_mini --root data/nuscenes
python -m dataset.download_nuscenes_maps --root data/nuscenes
python -m dataset.preprocess_nuscenes --config configs/surround_mini.yaml
python scripts/verify_setup.py --config configs/surround_mini.yaml --require-dataset --require-cuda --check-images --check-models
python -u train.py --config configs/surround_mini.yaml
python evaluate.py --config outputs/surround-mini/resolved_config.yaml --checkpoint outputs/surround-mini/checkpoints/best.pt --split test --device cuda
```

Mini is for functional/memory checks and pilot experiments. Use the separate full surround profile/manifests/output directory for the actual trainval run. No automatic transition or hidden long training is performed.
