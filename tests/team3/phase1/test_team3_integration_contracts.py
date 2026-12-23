
"""Tests for Team 3 frozen integration-contract compatibility."""

import json
from pathlib import Path

import pytest
from jsonschema import FormatChecker, validate
from pydantic import ValidationError

from src.team3_multimodal.contracts import (
    Anomaly,
    CellStateMessage,
    ProcessFeedback,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def test_nominal_feedback_matches_frozen_json_schema():
    schema_path = (
        PROJECT_ROOT / "integration/schemas/process_feedback.schema.json"
    )
    example_path = (
        PROJECT_ROOT / "data/mock/process_feedback_nominal.json"
    )

    schema = json.loads(schema_path.read_text())
    example = json.loads(example_path.read_text())

    feedback = ProcessFeedback.model_validate(example)
    output = feedback.model_dump(mode="json")

    validate(
        instance=output,
        schema=schema,
        format_checker=FormatChecker(),
    )

    assert feedback.frame_id == "robot_base"


def test_normal_anomaly_status_is_normalized_to_ok():
    anomaly = Anomaly(
        status="NORMAL",
        score=None,
        label=None,
        method="test",
    )

    assert anomaly.status == "OK"


def test_input_timestamp_must_include_timezone():
    message = {
        "schema_version": "0.1",
        "producer": "team2",
        "timestamp": "2026-10-25T10:01:05",
        "seq": 1,
        "frame_id": "robot_base",
        "valid": True,
        "process": {
            "welding_active": True,
            "current_A": 180.0,
            "voltage_V": 22.0,
            "travel_speed_m_s": 0.005,
        },
    }

    with pytest.raises(ValidationError, match="timezone"):
        CellStateMessage.model_validate(message)


def test_all_process_channel_keys_are_required():
    message = {
        "schema_version": "0.1",
        "producer": "team2",
        "timestamp": "2026-10-25T10:01:05Z",
        "seq": 1,
        "frame_id": "robot_base",
        "valid": True,
        "process": {
            "welding_active": True,
            "current_A": 180.0,
            "voltage_V": 22.0,
        },
    }

    with pytest.raises(ValidationError):
        CellStateMessage.model_validate(message)
