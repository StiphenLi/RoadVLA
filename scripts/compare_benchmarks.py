"""Compare two release benchmarks on matching observations, resampling whole scenes."""

import argparse
import json
from pathlib import Path

import numpy as np

DRAWS = 10_000
SEED = 42
METRICS = ("ade_m", "fde_m", "contact_rate", "score", "miss", "step_rate")


def _load(directory: Path):
    summary = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    rows = {}
    with (directory / "paired.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["id"]
            if key in rows:
                raise ValueError("Duplicate observation in benchmark")
            rows[key] = row
    if not rows or len(rows) != summary["records"]:
        raise ValueError("Incomplete benchmark")
    if len({r["scene"] for r in rows.values()}) != summary["scenes"]:
        raise ValueError("Scene count differs from summary")
    return summary, rows


def _values(row):
    plan = row["planner"]
    covered = plan["covered"]
    first = plan["first"]
    hits = plan["hits"]
    # A contact time is a tick index. Some earlier ticks can be uncovered.
    if not (
        0 < covered == row["ref"]["covered"] <= 60
        and 0 <= hits <= covered
        and 0 <= first <= 60
        and plan["miss"] in (0, 1)
        and min(plan["ade"], plan["fde"]) >= 0
        and (hits > 0) == (first > 0)
    ):
        raise ValueError("Invalid contact counts or coverage")
    contact = int(first > 0)
    return (
        plan["ade"],
        plan["fde"],
        contact,
        plan["ade"] + 20 * contact,
        plan["miss"],
        hits / covered,
    )


def compare(control: Path, candidate: Path):
    """Report candidate minus control, weighting each observation equally."""
    before, old = _load(control)
    after, new = _load(candidate)
    for key in ("profile", "split", "manifest_sha256"):
        if before[key] != after[key]:
            raise ValueError(f"Benchmarks differ in {key}")
    if old.keys() != new.keys():
        raise ValueError("Observation IDs differ")
    keys = sorted(old)
    for key in keys:
        a, b = old[key], new[key]
        if any(a[field] != b[field] for field in ("scene", "command", "source")):
            raise ValueError("Scene or command metadata differs")
        if any(a["ref"][field] != b["ref"][field] for field in ("covered", "first", "hits")):
            raise ValueError("Reference coverage or contacts differ")
    x = np.array([_values(old[k]) for k in keys], dtype=np.float64)
    y = np.array([_values(new[k]) for k in keys], dtype=np.float64)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Nonfinite benchmark metric")

    scenes, index = np.unique([old[k]["scene"] for k in keys], return_inverse=True)
    sizes = np.bincount(index)
    totals = np.zeros((len(scenes), len(METRICS)))
    np.add.at(totals, index, y - x)
    # Draw the same scenes for each planner. Keep all overlapping windows together.
    rng = np.random.default_rng(SEED)
    samples = np.empty((DRAWS, len(METRICS)))
    for start in range(0, DRAWS, 250):
        batch = samples[start : start + 250]
        draw = rng.integers(len(scenes), size=(len(batch), len(scenes)))
        batch[:] = totals[draw].sum(axis=1) / sizes[draw].sum(axis=1, keepdims=True)
    intervals = np.quantile(samples, (0.025, 0.975), axis=0)
    commands = np.array([old[k]["command"] for k in keys])
    by_command = {}
    for command in sorted(set(commands.tolist())):
        mask = commands == command
        change = y[mask] - x[mask]
        by_command[command] = {
            "records": int(mask.sum()),
            "contacts_removed": int((change[:, 2] < 0).sum()),
            "contacts_introduced": int((change[:, 2] > 0).sum()),
            "misses_removed": int((change[:, 4] < 0).sum()),
            "misses_introduced": int((change[:, 4] > 0).sum()),
        }
    return {
        "split": before["split"],
        "records": len(keys),
        "scenes": len(scenes),
        "contacts_removed": int((x[:, 2] > y[:, 2]).sum()),
        "contacts_introduced": int((x[:, 2] < y[:, 2]).sum()),
        "scene_bootstrap_draws": DRAWS,
        "seed": SEED,
        "by_command": by_command,
        "candidate_minus_control": {
            name: {"difference": float(delta), "ci95": intervals[:, j].tolist()}
            for j, (name, delta) in enumerate(zip(METRICS, (y - x).mean(axis=0), strict=True))
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path, help="Directory of the baseline benchmark")
    parser.add_argument("candidate", type=Path, help="Directory of the proposed benchmark")
    args = parser.parse_args()
    print(json.dumps(compare(args.control, args.candidate), indent=2, allow_nan=False))
