# Training the six-camera planner

[Install dependencies and weights](INSTALLATION.md) and [prepare full nuScenes trainval with maps](DATASET.md). Use `configs/surround.yaml` throughout. It inherits the trainval data version and enables six calibrated views, maneuver balancing, obstacle targets and collision loss.

## Preflight

```sh
python -m scripts.verify_setup --config configs/surround.yaml --require-dataset --require-cuda --check-images --check-models --set data.batch_size=8 --set training.gradient_accumulation_steps=1
```

This decodes every manifest image and exercises the actual model on a training batch. Corrupt or missing inputs should be repaired before training. The reported run used all records in the three generated manifests. No image rejection filter was applied during training.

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

To initialize a new fine-tuning run from the release, use a fresh directory and `--init-checkpoint checkpoints/roadvla-surround-e10.safetensors`. Optimizer and scheduler history are absent from the release.

## Selection

The training loop ranks raw checkpoints by validation ADE + 20 × contact rate, using the rate as a fraction. It writes the minimum raw score to `best.pt` and the latest training state to `last.pt`. The raw minimum was at epoch 5. Subsequent validation compared candidates with heading stabilization and a speed correction. Epoch 10 had the lower corrected validation score among the finalists and is the only set of weights distributed here.

See [evaluation](EVALUATION.md) for postprocessing and the limitations of the internal test. Keep training checkpoints and per-example logs local.
