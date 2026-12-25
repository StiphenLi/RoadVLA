.PHONY: install lint download-mini download-trainval preprocess-mini preprocess-trainval train-mini train-trainval evaluate-mini evaluate-trainval
.PHONY: preprocess-surround check-surround train-surround evaluate-surround test

install:
	python -m pip install -e ".[nuscenes,train,dev]"

lint:
	python -m ruff check .
	python -m mypy .

download-mini:
	python -m dataset.download_nuscenes_mini --root data/nuscenes
	python -m dataset.download_nuscenes_maps --root data/nuscenes

download-trainval:
	python -m dataset.download_nuscenes_trainval --root data/nuscenes --archive-dir data/nuscenes-archives --cameras all
	python -m dataset.download_nuscenes_maps --root data/nuscenes

preprocess-mini:
	python -m dataset.preprocess_nuscenes --config configs/mini.yaml

preprocess-trainval:
	python -m dataset.preprocess_nuscenes --config configs/trainval.yaml

train-mini:
	python train.py --config configs/mini.yaml

train-trainval:
	python train.py --config configs/trainval.yaml

evaluate-mini:
	python evaluate.py --config configs/mini.yaml --checkpoint outputs/mini/checkpoints/best.pt

evaluate-trainval:
	python evaluate.py --config configs/trainval.yaml --checkpoint outputs/trainval/checkpoints/best.pt

preprocess-surround:
	python -m dataset.preprocess_nuscenes --config configs/surround.yaml

check-surround:
	python scripts/verify_setup.py --config configs/surround.yaml --require-dataset --require-cuda --check-images --check-models

train-surround:
	python train.py --config configs/surround.yaml

evaluate-surround:
	python evaluate.py --config outputs/surround/resolved_config.yaml --checkpoint outputs/surround/checkpoints/best.pt

test:
	python -m unittest discover -s tests -v

