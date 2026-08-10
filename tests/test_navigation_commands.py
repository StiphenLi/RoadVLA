from __future__ import annotations

import inspect
import json

import numpy as np
import pytest

from dataset import instructions
from dataset.instructions import (
    infer_navigation_command_from_map,
    load_external_navigation_commands,
)
from dataset.preprocess_nuscenes import estimate_ego_state


class FakeMap:
    def get_closest_lane(self, x, y, radius):
        return "lane-1"

    def get_outgoing_lane_ids(self, lane_token):
        return []

    def discretize_lanes(self, lane_tokens, resolution_meters):
        return {
            "lane-1": [
                [0.0, 0.0, 0.0],
                [5.0, 0.5, 0.0],
                [10.0, 3.0, 0.0],
                [14.0, 7.0, 0.0],
            ]
        }


def test_command_builder_has_no_trajectory_label_inputs():
    source = inspect.getsource(instructions)
    assert "def classify_motion" not in source
    for function in (
        instructions.build_navigation_command,
        instructions.infer_navigation_command_from_map,
    ):
        parameters = set(inspect.signature(function).parameters)
        assert not parameters & {"xy", "speeds", "trajectory", "target", "future_waypoints"}
    assert "future" not in inspect.signature(estimate_ego_state).parameters


def test_map_command_depends_only_on_current_pose_and_map():
    command_type, context = infer_navigation_command_from_map(
        FakeMap(),
        ego_translation_global=(0.0, 0.0, 0.0),
        ego_rotation_global=(1.0, 0.0, 0.0, 0.0),
    )
    unrelated_target_a = np.zeros((12, 2))
    unrelated_target_b = np.full((12, 2), 999.0)
    repeated, repeated_context = infer_navigation_command_from_map(
        FakeMap(),
        ego_translation_global=(0.0, 0.0, 0.0),
        ego_rotation_global=(1.0, 0.0, 0.0, 0.0),
    )
    assert not np.array_equal(unrelated_target_a, unrelated_target_b)
    assert (command_type, context) == (repeated, repeated_context)
    assert command_type == "turn_left"
    assert context["decision_basis"] == "current_pose_and_map_topology_only"


def test_external_commands_require_target_independent_declaration(tmp_path):
    path = tmp_path / "commands.json"
    path.write_text(
        json.dumps({"commands": {"sample": {"command_type": "turn_left"}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="target_independent=true"):
        load_external_navigation_commands(path)


def test_external_commands_reject_target_fields(tmp_path):
    path = tmp_path / "commands.json"
    path.write_text(
        json.dumps(
            {
                "target_independent": True,
                "commands": {
                    "sample": {
                        "command_type": "turn_left",
                        "future_trajectory": [[1.0, 2.0]],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="forbidden label field"):
        load_external_navigation_commands(path)

