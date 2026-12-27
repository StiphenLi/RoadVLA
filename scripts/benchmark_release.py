"""Evaluate the released six-camera planner on validation or internal test scenes."""

import argparse
import collections
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from dataset.nuscenes_dataset import build_dataloader, build_dataset
from dataset.recent_motion import lookup_motion, motion_index
from evaluation.metrics import compute_batch_metrics
from models.collision import sampled_collision_geometry
from models.planner import PROFILE, WEIGHTS, Planner, configure
from utils.device import move_to_device
from utils.paths import resolve_project_path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def score(c, b, xy, yaw):
    if not torch.isfinite(xy).all() or not torch.isfinite(yaw).all():
        raise ValueError("Cannot evaluate a nonfinite trajectory or heading")
    valid = b["trajectory_mask"].bool()
    gap, mask, covered = sampled_collision_geometry(
        xy,
        yaw,
        b["obstacle_boxes"],
        b["obstacle_mask"],
        b["obstacle_observation_mask"],
        valid,
        c.training.loss,
    )
    hits = ((gap <= 0) & mask).any(1)
    if not covered.any(1).all():
        raise ValueError("Uncovered sample")
    first = torch.where(hits.any(1), hits.int().argmax(1) + 1, 0)
    metrics = compute_batch_metrics(xy, b["trajectory"].float(), valid, waypoint_interval=0.5)
    delta = torch.diff(xy, dim=1, prepend=torch.zeros_like(xy[:, :1]))
    travel = (delta.norm(dim=-1) * valid).sum(-1)
    names = ("first", "hits", "covered", "ade", "fde", "travel", "miss", "lateral", "longitudinal")
    mat = torch.stack(
        (
            first,
            hits.sum(1),
            covered.sum(1),
            metrics.ade,
            metrics.fde,
            travel,
            metrics.miss,
            metrics.lateral_mae,
            metrics.longitudinal_mae,
        ),
        dim=1,
    )
    return [dict(zip(names, row, strict=True)) for row in mat.cpu().tolist()]


def position_errors_at_seconds(plan, target):
    """Position errors at 1, 2, ... 6 s for twelve half-second waypoints."""
    if plan.shape != target.shape or plan.ndim != 3 or plan.shape[1:] != (12, 2):
        raise ValueError("Expected matching six-second plans and references")
    return (plan[:, 1::2].double() - target[:, 1::2].double()).norm(dim=-1).cpu().tolist()


def full_horizon_report(rows, substeps):
    """Use one fixed set of fully observed examples for every time point."""
    ticks = 12 * substeps
    full = [
        row for row in rows if row["planner"]["covered"] == ticks and row["ref"]["covered"] == ticks
    ]
    timeline = []
    if full:
        for second in range(1, 7):
            end = second * 2 * substeps
            errors = [row["position_errors_m"][second - 1] for row in full]
            timeline.append(
                {
                    "second": second,
                    "mean_error_m": statistics.mean(errors),
                    "median_error_m": statistics.median(errors),
                    "plan_contacts_by_time": sum(0 < r["planner"]["first"] <= end for r in full),
                    "ref_contacts_by_time": sum(0 < r["ref"]["first"] <= end for r in full),
                }
            )
    return {"records": len(full), "timeline": timeline}


def paired_contacts(rows, *, tick_seconds: float):
    """Compare contact flags per observation, regardless of actor or contact time."""
    planned = [r for r in rows if r["planner"]["first"] > 0]
    shared = sum(r["ref"]["first"] > 0 for r in planned)
    ref_only = sum(r["ref"]["first"] > 0 for r in rows) - shared
    return {
        "plan_only": len(planned) - shared,
        "both": shared,
        "reference_only": ref_only,
        "neither": len(rows) - len(planned) - ref_only,
        "scenes_with_plan_contact": len({r["scene"] for r in planned}),
        "median_first_plan_contact_s": (
            statistics.median(r["planner"]["first"] for r in planned) * tick_seconds
            if planned
            else None
        ),
    }


@torch.inference_mode()
def run(output, checkpoint, device, split):
    start = time.perf_counter()
    if output.exists():
        raise FileExistsError(f"Choose an unused benchmark directory: {output}")

    def log(*args):
        print(round(time.perf_counter() - start, 1), *args, flush=True)

    from dataset.download_nuscenes_maps import verify_map_expansion

    map_root = resolve_project_path(configure().data.root)
    errors = verify_map_expansion(map_root)
    if errors:
        raise FileNotFoundError(
            "Install the four map expansion files before benchmarking: " + "; ".join(errors)
        )

    path = resolve_project_path(checkpoint)
    sha = digest(path)
    log("Surround checkpoint", sha)
    torch.manual_seed(42)
    model = Planner(path, device)
    c = model.c
    ds = build_dataset(c.data, split, False)
    dl = build_dataloader(ds, model.tokenizer, c.data, False)
    count, scenes = (4576, 127) if split == "test" else (4599, 128)
    if len(ds) != count:
        raise RuntimeError(f"Expected {count} examples in {split}")
    log("Reading CAM_FRONT pose history from local metadata")
    index = motion_index(map_root, c.data.version)
    times: dict[str, int] = {}
    ids = set()
    rows = []
    log("Starting", len(ds), split + " examples")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "paired.jsonl").open("x", encoding="utf8") as f:
        for n, raw in enumerate(dl, 1):
            history = []
            for m in raw["metadata"]:
                scene = m["scene_token"]
                stamp = m["timestamp_us"]
                if scene in times and times[scene] >= stamp:
                    raise ValueError("non chronological")
                history.append(scene in times)
                times[scene] = stamp
            b = move_to_device(raw, model.device)
            recent = [
                lookup_motion(index, m["sample_token"], m["timestamp_us"]) for m in raw["metadata"]
            ]
            plan = model.plan(b, history, recent=recent, map_root=map_root)
            stats = {"planner": score(c, b, plan.trajectory, plan.yaw)}
            stats["ref"] = score(c, b, b["trajectory"].float(), b["trajectory_yaw"].float())
            errors_at_seconds = position_errors_at_seconds(plan.trajectory, b["trajectory"])
            for j, rid in enumerate(raw["record_ids"]):
                if rid in ids:
                    raise ValueError("duplicate ID")
                ids.add(rid)
                r = dict(
                    id=rid,
                    position_errors_m=errors_at_seconds[j]
                    if (stats["planner"][j]["covered"] == 12 * c.training.loss.collision_substeps)
                    else None,
                    scene=raw["metadata"][j]["scene_token"],
                    command=raw["command_types"][j],
                    source=raw["command_sources"][j],
                    active=bool(plan.active[j]),
                    profile_index=int(plan.profile_index[j])
                    if plan.profile_index is not None
                    else -1,
                    map_guided=bool(plan.map_active[j]),
                    history=history[j],
                    recent_motion=history[j] and recent[j] is not None,
                    **{k: v[j] for k, v in stats.items()},
                )
                rows.append(r)
                f.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
            if n in (1, 20, len(dl)) or n % 100 == 0:
                f.flush()
                log(
                    split,
                    n,
                    "/",
                    len(dl),
                    "rows",
                    len(rows),
                    "GPU peak GiB",
                    round(
                        torch.cuda.max_memory_allocated() / 1024**3
                        if model.device.type == "cuda"
                        else 0,
                        2,
                    ),
                )
    if len(times) != scenes or len(ids) != count:
        raise ValueError("Incomplete split")
    summary = dict(
        profile=PROFILE,
        checkpoint=path.name,
        sha256=sha,
        split=split,
        manifest_sha256=digest(resolve_project_path(getattr(c.data, split + "_manifest"))),
        records=len(rows),
        scenes=len(times),
        full_horizon=full_horizon_report(rows, c.training.loss.collision_substeps),
        command_source=dict(collections.Counter(r["source"] for r in rows)),
        active=sum(r["active"] for r in rows),
        profile_counts=[sum(r["profile_index"] == i for r in rows) for i in range(5)],
        recent_motion=sum(r["recent_motion"] for r in rows),
        map_guided=sum(r["map_guided"] for r in rows),
        seconds=time.perf_counter() - start,
        precision=str(model.dtype),
    )
    for name in ("planner", "ref"):
        z = [r[name] for r in rows]
        q = {
            k: statistics.mean(v[k] for v in z)
            for k in ("ade", "fde", "travel", "miss", "lateral", "longitudinal")
        }
        q.update(
            contacts=sum(v["first"] > 0 for v in z),
            instants=sum(v["hits"] for v in z),
            step_rate=statistics.mean(v["hits"] / v["covered"] for v in z),
        )
        q["rate"] = q["contacts"] / len(z)
        q["score"] = q["ade"] + 20 * q["rate"]
        summary[name] = q
    tick = c.data.waypoint_interval / c.training.loss.collision_substeps
    summary["by_command"] = {}
    for command in sorted({r["command"] for r in rows}):
        examples = [r for r in rows if r["command"] == command]
        subset = [r["planner"] for r in examples]
        contacts = sum(v["first"] > 0 for v in subset)
        summary["by_command"][command] = dict(
            records=len(subset),
            map_guided=sum(r["map_guided"] for r in examples),
            contacts=contacts,
            rate=contacts / len(subset),
            ade=statistics.mean(v["ade"] for v in subset),
            fde=statistics.mean(v["fde"] for v in subset),
            paired_contacts=paired_contacts(examples, tick_seconds=tick),
        )
    with (output / "metrics.json").open("x", encoding="utf8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    log("COMPLETE", [(k, summary[k]["contacts"]) for k in ("planner", "ref")])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("outputs/release-test"))
    p.add_argument("--checkpoint", type=Path, default=WEIGHTS)
    p.add_argument("--device", default="auto")
    p.add_argument("--split", choices=["val", "test"], default="test")
    args = p.parse_args()
    run(args.output, args.checkpoint, args.device, args.split)
