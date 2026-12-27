"""Plan independent six-camera observations while loading the release only once."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch

from dataset.instructions import normalize_command_type
from infer import run_inference
from models.planner import WEIGHTS, Planner
from utils.serialization import atomic_write_json


def read_requests(source: Path) -> list[dict]:
    records = json.loads(source.read_text(encoding="utf-8-sig"))
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a nonempty JSON array of planning requests")
    required = {"views", "command"}
    optional = {"tracks", "speed_limit_mps", "stop_line_m", "resume_after_yield"}
    for index, row in enumerate(records, start=1):
        if not isinstance(row, dict) or not required <= row.keys() <= required | optional:
            raise ValueError(f"Request {index} has missing or unknown fields")
        if not isinstance(row["command"], str):
            raise ValueError(f"Request {index} requires a navigation command")
        row["command"] = normalize_command_type(row["command"])
        resume = row.get("resume_after_yield", False)
        if not isinstance(resume, bool) or (
            resume and ("tracks" not in row or "stop_line_m" in row or row["command"] == "stop")
        ):
            raise ValueError(f"Invalid resume_after_yield in request {index}")
        if row["command"] == "stop" and "speed_limit_mps" in row:
            raise ValueError(f"A stop uses its own braking rule in request {index}")
        for key in ("speed_limit_mps", "stop_line_m"):
            if key in row:
                v = row[key]
                if (
                    type(v) not in (int, float)
                    or not math.isfinite(v)
                    or v < 0
                    or (key == "stop_line_m" and v == 0)
                ):
                    raise ValueError(f"Invalid {key} in request {index}")
        for key in ("views", "tracks"):
            if key in row:
                if not isinstance(row[key], str):
                    raise ValueError(f"Expected a {key} file path in request {index}")
                path = (source.parent / row[key]).resolve()
                if not path.is_file():
                    raise FileNotFoundError(f"Request {index} is missing {key}: {path}")
                row[key] = path
    return records


def run(requests: Path, output: Path, device="auto", *, compact=False, map_root=None):
    rows = read_requests(requests)
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    start = time.perf_counter()
    planner = Planner(WEIGHTS, device, compact=compact)
    if planner.device.type == "cuda":
        torch.cuda.synchronize(planner.device)
    load_seconds = time.perf_counter() - start
    output.mkdir(parents=True, exist_ok=False)
    timings = []
    for index, row in enumerate(rows, start=1):
        start = time.perf_counter()
        try:
            plan = run_inference(
                "configs/surround.yaml",
                None,
                row["command"],
                WEIGHTS,
                views_path=row["views"],
                tracks_path=row.get("tracks"),
                resume_after_yield=row.get("resume_after_yield", False),
                stop_line_m=row.get("stop_line_m"),
                speed_limit_mps=row.get("speed_limit_mps"),
                map_root=map_root,
                planner=planner,
            )
            atomic_write_json(output / f"{index:06d}.json", plan)
        except Exception as error:
            raise RuntimeError(f"Request {index} failed ({row['views']}): {error}") from error
        timings.append((time.perf_counter() - start) * 1000)
        if index == 1 or index % 100 == 0 or index == len(rows):
            print(f"Saved {index}/{len(rows)} plans", flush=True)
    summary = {
        "plans": len(rows),
        "compact": compact,
        "device": str(planner.device),
        "load_seconds": load_seconds,
        "first_plan_ms": timings[0],
        "median_plan_ms": statistics.median(timings),
        "allocated_mib": torch.cuda.memory_allocated(planner.device) / 2**20
        if planner.device.type == "cuda"
        else None,
    }
    atomic_write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--map-root", type=Path)
    parser.add_argument(
        "--compact", action="store_true", help="Precompute the fixed prompts and release Qwen"
    )
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
