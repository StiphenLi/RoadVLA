.PHONY: install test lint preprocess train evaluate

install:
	python -m pip install -e ".[nuscenes,train,dev]"

test:
	python -m pytest -q

lint:
	python -m ruff check .
	python -m mypy .

preprocess:
	python -m dataset.preprocess_nuscenes --config configs/base.yaml

train:
	python train.py --config configs/base.yaml

evaluate:
	python evaluate.py --config configs/base.yaml --checkpoint outputs/base/checkpoints/best.pt

