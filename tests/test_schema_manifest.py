from __future__ import annotations

from dataset.manifest import assign_scene_split, manifest_fingerprint, read_manifest, write_manifest
from dataset.schema import EgoState, FrameRecord, NavigationCommand, TrajectoryTarget, Waypoint


def record(identifier: str = "scene:sample") -> FrameRecord:
    return FrameRecord(
        id=identifier,
        image_path="images/x.jpg",
        instruction="Continue straight.",
        navigation_command=NavigationCommand(
            command_type="go_straight",
            text="Continue straight.",
            source="external",
            source_ref="test-route-command",
            target_independent=True,
            issued_at_timestamp_us=5,
        ),
        trajectory=TrajectoryTarget(
            waypoints=(
                Waypoint(time=0.5, x=2, y=0, speed=4),
                Waypoint(time=1.0, x=4, y=0, speed=4),
            ),
            valid_mask=(True, True),
        ),
        timestamp_us=10,
        scene_token="scene",
        sample_token="sample",
        ego_state=EgoState((0, 0, 0), (1, 0, 0, 0), 4),
    )


def test_schema_round_trip(tmp_path):
    source = record()
    manifest = tmp_path / "data.jsonl"
    assert write_manifest(manifest, [source]) == 1
    restored = read_manifest(manifest, validate=True)
    assert restored == [source]
    assert manifest_fingerprint(restored) == manifest_fingerprint([source])


def test_fingerprint_is_deterministic():
    left = [record("a"), record("b")]
    right = list(reversed(left))
    assert manifest_fingerprint(left) == manifest_fingerprint(right)


def test_scene_split_is_deterministic():
    first = [assign_scene_split(f"scene-{i}", seed=42) for i in range(100)]
    second = [assign_scene_split(f"scene-{i}", seed=42) for i in range(100)]
    assert first == second
    assert set(first) == {"train", "val", "test"}


def test_schema_catches_invalid_mask():
    value = record().to_dict()
    value["trajectory"]["valid_mask"] = [True]
    restored = FrameRecord.from_dict(value)
    assert any("valid_mask" in error for error in restored.validate())


def test_schema_rejects_target_dependent_or_late_command():
    value = record().to_dict()
    value["navigation_command"]["target_independent"] = False
    value["navigation_command"]["issued_at_timestamp_us"] = 11
    restored = FrameRecord.from_dict(value)
    errors = restored.validate()
    assert any("target-independent" in error for error in errors)
    assert any("after the frame" in error for error in errors)


def test_schema_rejects_instruction_command_mismatch():
    value = record().to_dict()
    value["instruction"] = "Turn left."
    restored = FrameRecord.from_dict(value)
    assert any("navigation_command.text" in error for error in restored.validate())
