# Historical single-camera checkpoint

The [trainval-balanced-v1 release](https://github.com/StiphenLi/RoadVLA/releases/tag/trainval-balanced-v1) contains a historical CAM_FRONT-only checkpoint. It was trained before multi-view modules and collision supervision were added. It is preserved for reproduction/initialization; it is not a trained surround planner. No historical scores are presented as results of the new architecture.

Install the project environment first. Download/verify the checkpoint:

```bash
python -m scripts.download_published_checkpoint
```

The two release parts are reassembled as `checkpoints/roadvla-trainval-epoch8.pt` with SHA-256 checks. To use already downloaded parts, pass `--assets-dir YOUR_DOWNLOAD_DIRECTORY`.

The original configuration stores local backbone path names. Preserve those names for checkpoint compatibility:

```bash
hf download google/siglip-base-patch16-224 config.json preprocessor_config.json model.safetensors --local-dir models_cache/google/siglip-base-patch16-224
hf download Qwen/Qwen2.5-0.5B-Instruct config.json tokenizer.json tokenizer_config.json merges.txt vocab.json model.safetensors --local-dir models_cache/Qwen/Qwen2.5-0.5B-Instruct
python infer.py --config configs/trainval_balanced.yaml --checkpoint checkpoints/roadvla-trainval-epoch8.pt --image YOUR_FRONT_IMAGE.jpg --command turn_right --ego-speed 5 --device cuda
```

Replace the illustrative speed with your measured ego state/pose. Legacy inference does not require the full dataset.

For legacy dataset evaluation, obtain CAM_FRONT images and all metadata, preprocess using `configs/trainval_balanced.yaml`, and run evaluation with that same config. Its expected root is `datasets/nuscenes`, distinct from the new profile's `data/nuscenes`.

To initialize a **new** surround run from this checkpoint, use matching backbone names in both preflight and training:

```bash
python scripts/verify_setup.py --config configs/surround.yaml --set model.vision.name=models_cache/google/siglip-base-patch16-224 --set model.language.name=models_cache/Qwen/Qwen2.5-0.5B-Instruct --require-dataset --require-cuda --check-models
python train.py --config configs/surround.yaml --set model.vision.name=models_cache/google/siglip-base-patch16-224 --set model.language.name=models_cache/Qwen/Qwen2.5-0.5B-Instruct --init-checkpoint checkpoints/roadvla-trainval-epoch8.pt
```

First prepare the **new six-camera** data/manifests from the main guide. Initialization reuses matching visual/language/fusion/action weights and initializes camera identity/geometry modules. It starts a new optimizer/schedule/run; it does not resume the old run. The new cameras and objective still require training.

Old files in `examples/` and the fixed intersection comparison script are historical illustrations, not evaluation of the new surround model.
