"""Shared pytest fixtures for VENTEK Team 2 (ventek_cell) Phase 1 tests."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from jsonschema import Draft7Validator
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the absolute repository root path."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def cell_config(repo_root: Path) -> dict[str, Any]:
    """Load ventek_cell/config/cell_config.yaml."""
    config_path = repo_root / "ventek_cell" / "config" / "cell_config.yaml"
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    assert isinstance(data, dict), f"Expected YAML mapping in {config_path}"
    return data


@pytest.fixture(scope="session")
def v01_cell_state_schema(repo_root: Path) -> dict[str, Any]:
    """Load and meta-validate the frozen v0.1 integration cell_state JSON Schema."""
    schema_path = repo_root / "integration" / "schemas" / "cell_state.schema.json"
    with schema_path.open("r", encoding="utf-8") as handle:
        schema = json.load(handle)
    Draft7Validator.check_schema(schema)
    return schema


@pytest.fixture
def base_timestamps() -> dict[str, datetime]:
    """Return five strictly ordered UTC timestamps for lifecycle tests."""
    origin = datetime(2026, 10, 25, 10, 1, 5, 0, tzinfo=timezone.utc)
    return {
        "sample_time": origin,
        "publish_time": origin + timedelta(milliseconds=10),
        "arrival_time": origin + timedelta(milliseconds=25),
        "execution_time": origin + timedelta(milliseconds=50),
        "completion_time": origin + timedelta(milliseconds=250),
    }


@pytest.fixture
def sample_cell_state_kwargs(base_timestamps: dict[str, datetime]) -> dict[str, Any]:
    """Return valid keyword arguments for constructing a CellStateMessage."""
    from ventek_cell.schemas import (
        CellState,
        ClampState,
        ClampStatePayload,
        CommandAck,
        CommandStatus,
        DataQuality,
        DataQualityReport,
        FixtureState,
        FixtureStatePayload,
        PayloadTimestamps,
        ProcessStatePayload,
        RobotOperationalState,
        RobotStatePayload,
        SafetyStatePayload,
        UnitsSpec,
    )

    return {
        "schema_version": "0.1",
        "producer": "team2",
        "timestamp": base_timestamps["publish_time"],
        "seq": 12,
        "frame_id": "robot_base",
        "cell_state": CellState.READY,
        "valid": True,
        "units": UnitsSpec(),
        "timestamps": PayloadTimestamps(
            sample_time=base_timestamps["sample_time"],
            publish_time=base_timestamps["publish_time"],
            arrival_time=base_timestamps["arrival_time"],
        ),
        "data_quality": DataQualityReport(
            quality=DataQuality.OK,
            is_stale=False,
            sequence_gap_detected=False,
            expected_seq=12,
            actual_seq=12,
            age_s=0.025,
            reasons=(),
        ),
        "robot": RobotStatePayload(
            robot_state=RobotOperationalState.IDLE,
            joint_names=(
                "joint_1",
                "joint_2",
                "joint_3",
                "joint_4",
                "joint_5",
                "joint_6",
            ),
            joint_positions_rad=(0.0, -0.5, 0.8, 0.0, 0.6, 0.0),
            tcp_position_m=(0.442, -0.0525, 0.835),
            tcp_orientation_xyzw=(0.0, 0.7071, 0.0, 0.7071),
        ),
        "fixture": FixtureStatePayload(state=FixtureState.LOCKED, angle_rad=0.0),
        "clamps": ClampStatePayload(state=ClampState.LOCKED),
        "process": ProcessStatePayload(
            welding_active=False,
            current_A=None,
            voltage_V=None,
            travel_speed_m_s=None,
        ),
        "safety": SafetyStatePayload(
            plc_ok=True,
            estop_active=False,
            faults=(),
        ),
        "last_command": CommandAck(
            decision_id="cmd_0001",
            status=CommandStatus.COMPLETED,
            message="simulation command completed",
        ),
    }


@pytest.fixture
def sample_command_kwargs(base_timestamps: dict[str, datetime]) -> dict[str, Any]:
    """Return valid keyword arguments for constructing a CellCommand."""
    from ventek_cell.schemas import CommandAction, PayloadTimestamps

    return {
        "schema_version": "0.1",
        "decision_id": "cmd_0001",
        "action": CommandAction.EXECUTE_WELD,
        "frame_id": "robot_base",
        "seq": 1,
        "timeout_s": 5.0,
        "timestamps": PayloadTimestamps(
            sample_time=base_timestamps["sample_time"],
            publish_time=base_timestamps["publish_time"],
            arrival_time=base_timestamps["arrival_time"],
        ),
        "trajectory_ref": "traj_0001",
    }
