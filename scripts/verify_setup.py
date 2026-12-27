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
        "configs/surround.yaml",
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
    parser.add_argument("--config", default="configs/surround.yaml")
    parser.add_argument("--require-dataset", action="store_true")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--check-maps", action="store_true", help="Require four readable lane maps")
    parser.add_argument("--check-images", action="store_true", help="Decode every manifest image")
    parser.add_argument(
        "--check-models", action="store_true",
        help="Load real backbones and run one real batch forward/backward, without updating weights",
    )
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    return parser


def model_check(config) -> Check:
    import torch

    from dataset.nuscenes_dataset import build_dataloader, build_dataset
    from models.losses import CompositeTrajectoryLoss
    from models.registry import build_model_and_tokenizer
    from utils.device import autocast_context, move_to_device, resolve_device, resolve_precision

    device = resolve_device(config.project.device)
    dtype = resolve_precision(config.training.precision, device)
    model, tokenizer = build_model_and_tokenizer(config)
    model.to(device).train()
    # Preserve the configured batch size: this check should reveal its memory demand.
    loader = build_dataloader(build_dataset(config.data, "train", False), tokenizer, config.data, False)
    batch = move_to_device(next(iter(loader)), device)
    with autocast_context(device, dtype):
        prediction = model(
            pixel_values=batch["pixel_values"], input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"], ego_pose=batch["ego_pose"],
            ego_state=batch["ego_state"], camera_geometry=batch.get("camera_geometry"),
        )
        loss = CompositeTrajectoryLoss(config.training.loss, config.data.waypoint_interval)(
            prediction, batch["trajectory"], batch["trajectory_yaw"],
            batch["trajectory_mask"], batch["trajectory_speed"],
            obstacle_boxes=batch.get("obstacle_boxes"),
            obstacle_mask=batch.get("obstacle_mask"),
            obstacle_observation_mask=batch.get("obstacle_observation_mask"),
        ).total
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite loss on the real training batch")
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
    if not any(gradient is not None for gradient in gradients) or any(
        not torch.isfinite(gradient).all() for gradient in gradients if gradient is not None
    ):
        raise RuntimeError("Missing or non-finite gradients")
    components = ["vision_encoder", "language_encoder", "fusion", "action_head"]
    if config.data.cameras:
        components.extend(["camera_embedding", "camera_geometry_projection"])
    for name in components:
        parameters = [parameter for parameter in getattr(model, name).parameters()
                      if parameter.requires_grad]
        if parameters and not any(parameter.grad is not None for parameter in parameters):
            raise RuntimeError(f"No gradient reaches trainable component: {name}")
    # The trajectory output layer is zero-initialized; earlier policy layers can legitimately
    # have zero gradients on the first backward pass. Require finite rather than nonzero values.
    model.zero_grad(set_to_none=True)
    return Check("model:forward_backward", True, f"{device}; loss={loss.item():.6g}; no weight update")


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
        checks.append(package_check(module, required=args.require_dataset))

    try:
        from utils.config import load_config
        from utils.paths import resolve_project_path

        config = load_config(root / args.config, overrides=args.overrides)
        checks.append(Check("config", True, f"profile={config.model.profile}"))
        dataset_root = resolve_project_path(config.data.root)
        ready = (dataset_root / config.data.version).exists()
        checks.append(Check("dataset", ready, str(dataset_root), required=args.require_dataset))
        check_data = args.require_dataset or args.check_images or args.check_models
        if args.check_maps or (check_data and config.data.command_fallback == "map_context"):
            from dataset.download_nuscenes_maps import verify_map_expansion

            errors = verify_map_expansion(dataset_root)
            checks.append(Check("dataset:maps", not errors, "; ".join(errors) or "4 lane maps verified"))
        if check_data:
            from dataset.validation import validate_manifests

            print("Checking nuScenes tables and raw image paths...", flush=True)

            if config.data.version == "v1.0-trainval":
                from dataset.download_nuscenes_trainval import verify_dataset

                errors, expected, available = verify_dataset(
                    dataset_root, config.data.cameras or [config.data.camera], show_progress=True
                )
                checks.append(Check("dataset:raw", not errors and expected > 0,
                                    "; ".join(errors) or f"Camera images {available}/{expected}"))
            else:
                from dataset.download_nuscenes_mini import verify_dataset as verify_mini

                errors = verify_mini(dataset_root)
                checks.append(Check("dataset:raw", not errors, "; ".join(errors) or "mini tables/images"))
            summary = validate_manifests(
                config, check_images=args.check_images, require_full_corpus=True,
                show_progress=True,
            )
            for split, stats in summary.items():
                checks.append(Check(f"manifest:{split}", True, str(stats)))
            if not summary["train"]["commands"].get("stop"):
                checks.append(Check("commands:stop", False,
                                    "No stop commands in the effective training inputs", False))
    except Exception as error:
        checks.append(Check("config", False, str(error)))

    try:
        import torch

        detail = "available" if torch.cuda.is_available() else "CPU-only"
        if torch.cuda.is_available():
            detail = f"{torch.cuda.get_device_name(0)}; CUDA {torch.version.cuda}"
        checks.append(Check("cuda", torch.cuda.is_available(), detail, required=args.require_cuda))
    except ImportError as error:
        checks.append(Check("cuda", False, str(error), required=args.require_cuda))

    if args.check_models and all(check.ok or not check.required for check in checks):
        try:
            print("Loading backbones and checking a forward/backward pass...", flush=True)
            checks.append(model_check(config))
        except Exception as error:
            checks.append(Check("model:forward_backward", False, str(error)))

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
