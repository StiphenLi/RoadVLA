"""Check Python, dependencies, project layout, configuration, dataset, and CUDA."""

from __future__ import annotations

import argparse
import importlib
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    required: bool = True


def package_check(module: str, required: bool = True) -> Check:
    try:
        imported = importlib.import_module(module)
        version = getattr(imported, "__version__", "installed")
        return Check(f"package:{module}", True, str(version), required)
    except Exception as error:
        return Check(f"package:{module}", False, str(error), required)


def project_checks(root: Path) -> list[Check]:
    required_paths = [
        "dataset",
        "models",
        "training",
        "evaluation",
        "configs/base.yaml",
        "configs/mini.yaml",
        "configs/trainval.yaml",
        "train.py",
        "infer.py",
        "evaluate.py",
        "README.md",
    ]
    return [
        Check(f"path:{relative}", (root / relative).exists(), str(root / relative))
        for relative in required_paths
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/mini.yaml")
    parser.add_argument("--require-dataset", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = PROJECT_ROOT
    checks = [
        Check("python", sys.version_info >= (3, 10), platform.python_version()),
        *project_checks(root),
    ]
    for module in ("torch", "torchvision", "transformers", "numpy", "PIL", "yaml", "tqdm"):
        checks.append(package_check(module))
    for module in ("nuscenes", "pyquaternion", "tensorboard", "peft"):
        checks.append(package_check(module, required=False))

    try:
        from utils.config import load_config

        config = load_config(root / args.config)
        checks.append(Check("config", True, f"profile={config.model.profile}"))
        dataset_root = root / config.data.root
        ready = (dataset_root / config.data.version).exists()
        checks.append(Check("dataset", ready, str(dataset_root), required=args.require_dataset))
    except Exception as error:
        checks.append(Check("config", False, str(error)))

    try:
        import torch

        detail = "available" if torch.cuda.is_available() else "CPU-only"
        if torch.cuda.is_available():
            detail = f"{torch.cuda.get_device_name(0)}; CUDA {torch.version.cuda}"
        checks.append(Check("cuda", True, detail, required=False))
    except ImportError as error:
        checks.append(Check("cuda", False, str(error), required=False))

    print("RoadVLA setup verification\n")
    for check in checks:
        status = "OK" if check.ok else ("WARN" if not check.required else "FAIL")
        print(f"[{status:4}] {check.name:28s} {check.detail}")
    failures = [check for check in checks if check.required and not check.ok]
    if failures:
        print(f"\n{len(failures)} required check(s) failed.")
        return 1
    print("\nAll required checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
