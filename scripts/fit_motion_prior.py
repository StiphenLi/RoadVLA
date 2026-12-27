"""Fit the motion branch using only the chronological training manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from models.checkpoint import load_checkpoint
from models.motion_prior import COMMANDS, MotionPrior
from models.registry import build_model_and_tokenizer
from models.release import export_release
from utils.config import load_config
from utils.paths import resolve_project_path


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Trusted visual training checkpoint"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/surround/roadvla-surround.safetensors")
    )
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".safetensors":
        raise ValueError("Choose an unused SafeTensors path")
    torch.set_num_threads(2)
    config = load_config(resolve_project_path("configs/surround.yaml"))
    prior = train(*observations(resolve_project_path(config.data.train_manifest)))
    model, _ = build_model_and_tokenizer(config)
    weights = load_checkpoint(args.checkpoint, model, map_location="cpu")
    export_release(model, args.output, weights["epoch"], weights["global_step"], prior)
    print("Saved", args.output)


if __name__ == "__main__":
    main()
