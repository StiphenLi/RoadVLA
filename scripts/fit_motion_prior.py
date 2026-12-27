"""Fit the motion and progress costs on the chronological training split."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from dataset.recent_motion import lookup_motion, motion_index
from models.checkpoint import load_checkpoint
from models.motion_prior import COMMANDS, MotionPrior, _motion_state
from models.progress import TravelCost, front_features
from models.registry import build_model_and_tokenizer
from models.release import export_release
from utils.config import load_config
from utils.device import autocast_context, resolve_device
from utils.paths import resolve_manifest_asset, resolve_project_path
from utils.transforms import RoadImageTransform, load_rgb_image


def observations(path: Path):
    times: dict[str, int] = {}
    states, commands, targets, masks, history = [], [], [], [], []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            scene = record["scene_token"]
            timestamp = record["timestamp_us"]
            if record["split"] != "train" or timestamp <= times.get(scene, -1):
                raise ValueError("Use a chronological training split")
            history.append(scene in times)
            times[scene] = timestamp
            state = record["ego_state"]
            states.append([state[k] for k in ("speed_mps", "acceleration_mps2", "yaw_rate_rps")])
            commands.append(COMMANDS.index(record["navigation_command"]["command_type"]))
            targets.append([[v["x"], v["y"]] for v in record["trajectory"]["waypoints"]])
            masks.append(record["trajectory"]["valid_mask"])
    if len(states) != 21376 or len(times) != 595 or not all(any(m) for m in masks):
        raise ValueError("Expected the complete RoadVLA training split")
    return (
        torch.tensor(states, dtype=torch.float32),
        torch.tensor(commands),
        torch.tensor(targets, dtype=torch.float32),
        torch.tensor(masks, dtype=torch.bool),
        torch.tensor(history, dtype=torch.bool),
    )


def train(state, cmd, targets, mask, history, epochs=42):
    torch.manual_seed(42)
    policy = MotionPrior().cpu()
    keep = history.bool()
    state, cmd, targets, mask = [q[keep].cpu() for q in (state, cmd, targets, mask)]
    opt = torch.optim.AdamW(policy.parameters(), lr=0.003, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00015)
    for _ in range(epochs):
        for ix in torch.randperm(len(state)).split(256):
            state_b, cmd_b, target_b, mask_b = [q[ix] for q in (state, cmd, targets, mask)]
            out = policy(state_b, cmd_b)
            residual = out - target_b
            step_diff = torch.diff(residual, dim=1, prepend=torch.zeros_like(residual[:, :1]))
            loss = (
                (
                    (
                        (residual.square().sum(-1) + 0.0025).sqrt()
                        + 0.6 * (step_diff.square().sum(-1) + 0.0004).sqrt()
                    )
                    * mask_b
                ).sum(-1)
                / mask_b.sum(-1)
            ).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 3)
            opt.step()
        schedule.step()
    return policy.eval()


def fit_progress(state, keyframe, cmd, features, xy, mask, history, epochs=24):
    torch.manual_seed(42)
    keep = history.bool() & (cmd != COMMANDS.index("stop"))
    state, keyframe, cmd, features, xy, mask = [
        a[keep].float().cpu() for a in (state, keyframe, cmd, features, xy, mask)
    ]
    lengths = torch.diff(xy, dim=1, prepend=torch.zeros_like(xy[:, :1])).norm(dim=-1)
    model = TravelCost(features.shape[1])
    model.center.copy_(features.mean(0))
    model.scale.copy_(features.std(0).clamp_min(1.0e-3))
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00015)
    for _ in range(epochs):
        for ix in torch.randperm(len(state)).split(256):
            vel = model(state[ix], keyframe[ix], cmd[ix], features[ix])
            step = vel * 0.5 - lengths[ix]
            residual = step.cumsum(1)
            loss = (
                ((residual.square() + 0.0025).sqrt() + 0.6 * (step.square() + 0.0004).sqrt())
                * mask[ix]
            ).sum(1) / mask[ix].sum(1)
            opt.zero_grad(set_to_none=True)
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
        schedule.step()
    return model.eval()


@torch.inference_mode()
def collect_context(model, config, manifest, device):
    """Use the frozen front-view SigLIP grid and past poses. No validation samples."""
    root = resolve_project_path(config.data.root)
    index = motion_index(root, config.data.version)
    paths = []
    recent = []
    with manifest.open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] != "train":
                raise ValueError("Progress preferences require training records only")
            recent.append(lookup_motion(index, row["sample_token"], row["timestamp_us"]))
            view = row["camera_views"]["CAM_FRONT"]
            paths.append(resolve_manifest_asset(view["image_path"], manifest, root))

    transform = RoadImageTransform(config.data.image_size)

    def image(path):
        return transform(load_rgb_image(path))

    encoder = model.vision_encoder.eval().to(device)
    if any(p.requires_grad for p in encoder.parameters()):
        raise ValueError("The released planner requires a frozen vision encoder")
    dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    features = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for start in range(0, len(paths), 48):
            batch = torch.stack(list(pool.map(image, paths[start : start + 48]))).to(device)
            with autocast_context(device, dtype):
                tokens = encoder(batch).tokens
            features.append(front_features(tokens).half().cpu())
            if start % 960 == 0:
                print(
                    f"Encoded {start + len(batch)} / {len(paths)} training observations", flush=True
                )
    encoder.cpu()
    return torch.cat(features).float(), recent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Trusted visual training checkpoint"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/surround/roadvla-surround.safetensors")
    )
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".safetensors":
        raise ValueError("Choose an unused SafeTensors path")
    torch.set_num_threads(2)
    config = load_config(resolve_project_path("configs/surround.yaml"))
    manifest = resolve_project_path(config.data.train_manifest)
    raw, cmd, xy, mask, history = observations(manifest)
    prior = train(raw, cmd, xy, mask, history)
    model, _ = build_model_and_tokenizer(config)
    weights = load_checkpoint(args.checkpoint, model, map_location="cpu")
    features, recent = collect_context(model, config, manifest, resolve_device(args.device))
    state = _motion_state(raw, history, recent)
    progress = fit_progress(state, raw, cmd, features, xy, mask, history)
    export_release(model, args.output, weights["epoch"], weights["global_step"], prior, progress)
    print("Saved", args.output)


if __name__ == "__main__":
    main()
