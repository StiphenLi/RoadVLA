from __future__ import annotations

import pytest

from utils.config import load_config


def test_tiny_config_is_valid(project_root):
    config = load_config(project_root / "configs" / "tiny.yaml")
    assert config.model.profile == "tiny"
    assert config.model.action_head.num_waypoints == config.data.num_waypoints == 8
    assert config.data.horizon_seconds == 4.0
    assert config.data.command_fallback == "map_context"


def test_debug_inherits_tiny(project_root):
    config = load_config(project_root / "configs" / "debug.yaml")
    assert config.model.profile == "tiny"
    assert config.project.name == "roadvla-debug"
    assert config.training.epochs == 1
    assert config.data.batch_size == 2


def test_cli_override(project_root):
    config = load_config(
        project_root / "configs" / "tiny.yaml",
        overrides=["training.epochs=9", "project.deterministic=false"],
    )
    assert config.training.epochs == 9
    assert config.project.deterministic is False


def test_unknown_override_rejected(project_root):
    with pytest.raises(KeyError):
        load_config(project_root / "configs" / "tiny.yaml", overrides=["training.fake=3"])


def test_cross_field_validation(project_root):
    with pytest.raises(ValueError, match="num_waypoints"):
        load_config(
            project_root / "configs" / "tiny.yaml",
            overrides=["model.action_head.num_waypoints=7"],
        )


def test_invalid_command_fallback_rejected(project_root):
    with pytest.raises(ValueError, match="command_fallback"):
        load_config(
            project_root / "configs" / "tiny.yaml",
            overrides=["data.command_fallback=future_target"],
        )


def test_invalid_numeric_configuration_is_rejected_cleanly(project_root):
    with pytest.raises(ValueError, match="waypoint_interval"):
        load_config(
            project_root / "configs" / "tiny.yaml",
            overrides=["data.waypoint_interval=0"],
        )
