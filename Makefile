.PHONY: install lint download-trainval preprocess-surround check-surround train-surround evaluate-surround test example

install:
	python -m pip install -e ".[nuscenes,train,dev]"

lint:
	python -m ruff check .
	python -m mypy .

download-trainval:
	python -m dataset.download_nuscenes_trainval --root data/nuscenes --archive-dir data/nuscenes-archives --cameras all
	python -m dataset.download_nuscenes_maps --root data/nuscenes

preprocess-surround:
	python -m dataset.preprocess_nuscenes --config configs/surround.yaml

check-surround:
	python scripts/verify_setup.py --config configs/surround.yaml --require-dataset --require-cuda --check-images --check-models

train-surround:
	python -u train.py --config configs/surround.yaml --set data.batch_size=8 --set data.num_workers=2 --set training.gradient_accumulation_steps=1 --set training.epochs=10 --set training.early_stopping_patience=10

evaluate-surround:
	python -m scripts.benchmark_release --split test --device cuda --output outputs/release-test

test:
	python -m unittest discover -s tests -v


example:
	python -m infer --checkpoint checkpoints/roadvla-surround-e10.safetensors --views examples/carla/views.json --command turn_right --output outputs/example.json
	python -m scripts.render_example --prediction outputs/example.json --output outputs/example.png
