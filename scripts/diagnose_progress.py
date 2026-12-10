"""Compare signed travel-distance errors for two runs on the same examples."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from dataset.manifest import read_manifest
from utils.serialization import iter_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    args = parser.parse_args()

    records = {r.id: r for r in read_manifest(args.manifest)}
    before = {r["id"]: r for r in iter_jsonl(args.before)}
    after = {r["id"]: r for r in iter_jsonl(args.after)}
    if not records or before.keys() != records.keys() or after.keys() != records.keys():
        raise ValueError("Both files must contain the same examples as the manifest")

    groups: dict[tuple[str, str], list[list[float]]] = defaultdict(list)
    for identifier, record in records.items():
        first, second = before[identifier], after[identifier]
        command = first["navigation_command"]["command_type"]
        if (
            first["target_xy"] != second["target_xy"]
            or first["valid_mask"] != second["valid_mask"]
            or command != second["navigation_command"]["command_type"]
        ):
            raise ValueError(f"Different target, mask or command for {identifier}")
        valid = np.asarray(first["valid_mask"], dtype=bool)
        trajectories = np.asarray(
            [first["target_xy"], first["prediction_xy"], second["prediction_xy"]]
        )[:, valid]
        segments = np.diff(trajectories, axis=1, prepend=np.zeros((3, 1, 2)))
        distances = np.linalg.norm(segments, axis=-1).sum(axis=1)
        errors = (distances[1:] - distances[0]).tolist()
        speed = record.ego_state.speed_mps
        speed_band = next(label for upper, label in (
            (1, "0-<1"), (5, "1-<5"), (10, "5-<10"), (float("inf"), "10+")
        ) if speed < upper)
        groups[("all", "all")].append(errors)
        groups[(command, speed_band)].append(errors)

    print("Distance error in metres (predicted minus recorded). Negative means too short.")
    print(f"{'Command':<13} {'m/s':<6} {'N':>5} {'Bias before':>12} {'Bias after':>12} "
          f"{'MAE before':>12} {'MAE after':>12}")
    for (command, band), values in sorted(groups.items()):
        bias_before, bias_after = np.mean(values, axis=0)
        mae_before, mae_after = np.mean(np.abs(values), axis=0)
        print(f"{command:<13} {band:<6} {len(values):>5} {bias_before:>12.2f} {bias_after:>12.2f} "
              f"{mae_before:>12.2f} {mae_after:>12.2f}")


if __name__ == "__main__":
    main()
