"""Balance training samples by observed motion without changing model inputs."""

from __future__ import annotations

import argparse
import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from itertools import pairwise

from torch.utils.data import Sampler

from dataset.manifest import read_manifest
from dataset.schema import FrameRecord
from utils.serialization import atomic_write_jsonl

ORACLE_COMMANDS = {
    "stationary": "stop",
    "left_turn": "turn_left",
    "right_turn": "turn_right",
    "straight": "go_straight",
    "other_motion": "follow_lane",
}


def observed_maneuver(record: FrameRecord) -> str:
    """Classify the valid target geometry for sampling only."""
    points = [point for point, valid in zip(
        record.trajectory.waypoints, record.trajectory.valid_mask, strict=True
    ) if valid]
    if not points:
        raise ValueError(f"No valid target points for {record.id}")
    distance = math.hypot(points[0].x, points[0].y) + sum(
        math.hypot(b.x - a.x, b.y - a.y) for a, b in pairwise(points)
    )
    if distance < 1.0:
        return "stationary"
    end = points[-1]
    angle = math.degrees(end.yaw)
    if angle >= 25 and end.y >= 3:
        return "left_turn"
    if angle <= -25 and end.y <= -3:
        return "right_turn"
    if abs(angle) <= 10 and abs(end.y) <= 2:
        return "straight"
    return "other_motion"


class ManeuverBalancedSampler(Sampler[int]):
    """Cycle through motion groups, shuffling each pool before drawing from it."""

    def __init__(
        self, records: Sequence[FrameRecord], batch_size: int, *, rank: int = 0,
        world_size: int = 1, seed: int | None = None,
    ) -> None:
        if batch_size < 1 or world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("Invalid sampler batch size or distributed rank")
        groups: dict[str, list[int]] = defaultdict(list)
        for index, record in enumerate(records):
            groups[observed_maneuver(record)].append(index)
        self.groups = dict(groups)
        self.size = len(records) // (batch_size * world_size) * batch_size
        self.rank, self.world_size, self.seed, self.epoch = rank, world_size, seed, 0
        if not self.size:
            raise ValueError("Maneuver balancing requires at least one full batch")

    def __len__(self) -> int:
        return self.size

    def __iter__(self) -> Iterator[int]:
        rng = random if self.seed is None else random.Random(self.seed + self.epoch)
        keys = list(self.groups)
        rng.shuffle(keys)
        pools: dict[str, list[int]] = {key: [] for key in keys}
        for index in range(self.size * self.world_size):
            key = keys[index % len(keys)]
            pool = pools[key]
            if not pool:
                pool.extend(self.groups[key])
                rng.shuffle(pool)
            value = pool.pop()
            if self.rank * self.size <= index < (self.rank + 1) * self.size:
                yield value

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/processed/nuscenes-trainval/train.jsonl")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--oracle-labels-output")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    random.seed(args.seed)
    records = read_manifest(args.manifest)
    sampler = ManeuverBalancedSampler(records, args.batch_size)
    classes = [observed_maneuver(record) for record in records]
    indices = list(sampler)
    print("Observed motion in manifest:", dict(Counter(classes)))
    print("Observed motion per balanced epoch:", dict(Counter(classes[i] for i in indices)))
    for start in range(0, len(indices), args.batch_size):
        counts = Counter(classes[i] for i in indices[start:start + args.batch_size])
        sizes = [counts[key] for key in sampler.groups]
        if max(sizes) - min(sizes) > 1:
            raise RuntimeError(f"Unbalanced batch at index {start}: {counts}")
    print(f"Verified {len(indices) // args.batch_size} batches of {args.batch_size}.")
    if args.oracle_labels_output:
        atomic_write_jsonl(args.oracle_labels_output, (
            {"id": record.id, "image_path": record.image_path,
             "observed_maneuver": maneuver, "command": ORACLE_COMMANDS[maneuver],
             "source": "trajectory_oracle", "target_independent": False}
            for record, maneuver in zip(records, classes, strict=True)
        ))
        print(f"Oracle labels written to {args.oracle_labels_output}.")


if __name__ == "__main__":
    main()
