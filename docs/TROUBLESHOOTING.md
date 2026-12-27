# Troubleshooting

- **The checkpoint is a small text file.** Install Git LFS, run `git lfs install` and then `python -m scripts.download_published_checkpoint` from the clone. A source archive may contain just a pointer.
- **Full model fingerprint mismatch.** Verify the checkpoint digest and fetch the pinned model revisions with `python -m scripts.download_models`. Check the [reference environment](INSTALLATION.md) and keep the backbone identifiers unchanged.
- **Benchmark directory already exists.** Choose a new `--output` value for each run. Existing results are preserved.

- **Repository path does not exist.** Clone first, then run commands from that actual folder. Do not copy another user's absolute Windows path. Set `$python = '.\.venv\Scripts\python.exe'` after environment creation.
- **Python or CUDA is unavailable.** Install Python 3.11, run the setup script and verify the selected interpreter. Install a matching NVIDIA torch/torchvision pair for your driver. CPU installation supports tests, not a practical long training run.
- **Missing CAM_BACK or another camera.** A front-only download cannot run the surround profile. Use the official downloader with `--cameras all`, verify all views and regenerate surround manifests.
- **Missing calibration/collision targets.** Old manifests remain usable for old profiles only. Run preprocessing with `configs/surround.yaml`. Use `--overwrite` only when intentionally regenerating existing manifests.
- **Dataset root differs.** Pass `--set data.root=D:/your/nuscenes` consistently to preprocessing, preflight, training and evaluation, or edit a copied YAML. That folder must contain metadata and `samples/CAM_*`.
- **Map download endpoint fails.** The map downloader accepts `--url`. Use an authorized official expansion archive; do not replace a failed download with an HTML login page.
- **Archive download interrupted.** Rerun the same command with the same archive directory. Partial downloads resume; completed extraction receipts are checked. If the official endpoint requires login, obtain the archives through your nuScenes account first.
- **GPU out of memory.** Reduce physical batch size, increase gradient accumulation if needed, and rerun `--check-models`. Six images increase visual work; do not assume the old single-camera batch size fits. A smaller image resolution is only valid if supported by the selected vision backbone.
- **CUDA is requested but absent.** Use `--set project.device=cpu` for development checks, or install the correct CUDA build. Do not report a CPU smoke test as a full GPU validation.
- **No improvement / stopped training.** The main profile stops after 30 epochs or 8 validation checks without improvement in planning score. Inspect ADE, FDE, collision rate, coverage and progress. Lower training loss alone is not a reason to continue indefinitely.
- **Low collisions but little movement.** Inspect predicted versus target travel and FDE. Tune collision weight/margin on validation and retain imitation/progression terms. A planner that always stops is not a successful driving policy.
- **Collision rate missing.** Check annotation coverage. Missing supervision must not be interpreted as a collision-free result.
- **Old checkpoint incompatible with data.cameras.** Use its original single-camera profile or `train.py --init-checkpoint` to initialize a new surround run. Do not use `--resume` for this architecture change.
- **Changed settings on resume.** Use the run's saved `resolved_config.yaml` and matching `last.pt`. Resume restores optimizer/scheduler/RNG state at epoch boundaries; a new objective or camera set requires a new run.
- **Checkpoint save fails.** Leave room for retained full checkpoints and a temporary save on the same volume. Checkpoint size depends on trainable modules and optimizer state.
- **Optional Transformers kernels offline.** Pre-download backbones, then set `HF_HUB_OFFLINE=1`, `USE_HUB_KERNELS=NO` and `DISABLE_KERNEL_MAPPING=1` before Python. Unset offline mode for initial downloads.
- **Requested left but recorded target goes right.** Do not calculate imitation error between those two routes. Use a matching demonstration or a simulator; see [evaluation](EVALUATION.md).
