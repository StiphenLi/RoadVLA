# Training the six-camera planner

[Install dependencies and weights](INSTALLATION.md) and [prepare full nuScenes trainval with maps](DATASET.md). Use `configs/surround.yaml` throughout. It inherits the trainval data version and enables six calibrated views, maneuver balancing, obstacle targets and collision loss.

## Preflight

```sh
python -m scripts.verify_setup --config configs/surround.yaml --require-dataset --require-cuda --check-maps --check-images --check-models --set data.batch_size=8 --set training.gradient_accumulation_steps=1
```

The check reports raw keyframes first, then records by split. A surround record contains six views. With `--check-images`, it decodes each image and compares its dimensions with the calibration. The model check runs a forward and backward pass on a training batch without updating weights. Corrupt or missing inputs should be repaired before training. The reported run used all records in the three generated manifests. No image rejection filter was applied during training.

## Ten-epoch recipe

```sh
python -u train.py --config configs/surround.yaml --set data.batch_size=8 --set data.num_workers=2 --set training.gradient_accumulation_steps=1 --set training.epochs=10 --set training.early_stopping_patience=10
```

Use a fresh output directory for another experiment, for example by appending `--set project.output_dir=outputs/new-run`. The original run resumed at epoch boundaries with different loader settings. The recipe above uses the final settings throughout. Expect variation from batching, hardware and sampling.

| Setting | Value |
|---|---|
| Seed | 42 |
| Training examples per epoch | 21,376 |
| Effective batch on one GPU | 8 |
| Optimizer steps | 2,672 per epoch, 26,720 total |
| Optimizer | AdamW, weight decay 0.05 |
| Learning rates | 0.0002 for the head and fusion, 0.00001 for the encoder |
| Schedule | 200 warmup steps, cosine decay |
| Collision term | Weight 1.0, 0.5 m training margin, 5 substeps per interval |
| Cumulative distance weight | 0.1 |
| Precision | Automatic, BF16 on the reference GPU |

The base surround YAML has conservative memory defaults and a longer epoch budget. For a smaller GPU, replace the physical batch and accumulation overrides with `--set data.batch_size=2 --set training.gradient_accumulation_steps=4` or `--set data.batch_size=1 --set training.gradient_accumulation_steps=8` in both preflight and training. The effective batch equals physical batch times accumulation times GPU count. Use zero workers if Windows multiprocessing exhausts memory.

## Monitor and resume

The default run directory is `outputs/surround/`. Inspect `resolved_config.yaml`, `train.log`, `history.csv`, `history.jsonl` or run `python -m tensorboard.main --logdir outputs/surround`.

```sh
python -u train.py --config outputs/surround/resolved_config.yaml --resume outputs/surround/checkpoints/last.pt
```

Resume restores the training state at a completed epoch. Preserve the camera order, model, loss and scheduler. The epoch budget is the total number of epochs. Load only trusted training checkpoints. A completed cosine schedule does not restart when the budget changes.

To initialize a new fine-tuning run from the release, use a fresh directory and `--init-checkpoint checkpoints/roadvla-surround.safetensors`. Optimizer and scheduler history are absent from the release.

## Fit the planning components and export the checkpoint

The visual network trains for ten epochs. The released model also uses a small feed-forward network fitted separately on training records with observed motion. Run this step after completing the ten-epoch recipe.

```sh
python -m scripts.fit_motion_prior --checkpoint outputs/surround/checkpoints/last.pt --output outputs/surround/roadvla-surround.safetensors
```

The script reads the chronological training manifest and skips the first observation of each scene when fitting the motion branch. It learns displacement residuals relative to constant speed. It uses the command, current speed, acceleration and yaw rate. Future positions supervise the training loss only. The branch fits on CPU with seed 42, two threads, 42 epochs, batches of 256, AdamW and cosine decay. Its loss combines the masked position error and 0.6 times the step displacement error, with smooth norms. No new training data or extra pretrained backbones are needed.

The same script fits the progress cost using 17,552 non-stop training examples with history. It streams the original camera pose metadata, then encodes the front keyframes with frozen SigLIP. It stores pooled features at FP16 precision in memory. The 46,028-parameter network learns preferred longitudinal progress from masked travel and step-length errors. It uses AdamW on CPU, two threads, seed 42, 24 epochs, batches of 256 and cosine decay from 0.0025 to 0.00015. Validation and test samples are excluded. The main network remains fixed.

The output is one planning checkpoint containing the trained language, camera, fusion and trajectory parameters, the motion prior and the learned progress cost. Use a fresh output path for each local run. The downloadable weights already include this step. When using the release as a training initializer, only the main network is loaded into the training engine. Refit both planning components during final packaging.

## Selection

Select on validation using ADE + 20 × contact rate with the rate expressed as a fraction. The training loop writes the checkpoint with the lowest raw validation score to `best.pt`. Its score excludes postprocessing. For the released pipeline, the selected configuration combines ten completed epochs, the motion prior, speed profile selection, a recent motion estimate, the explicit stop rule and static lane guidance. The benchmark computes the recent motion estimate from the original local metadata. The inference rules require no additional training or preprocessing. The internal test was scored after fixing the rule. Keep local training artifacts outside Git.

See [evaluation](EVALUATION.md) for the full protocol.
