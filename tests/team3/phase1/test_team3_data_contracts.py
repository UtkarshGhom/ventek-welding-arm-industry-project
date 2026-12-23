
"""Tests for Team 3 data contracts and synthetic telemetry generation."""

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

_PHASE1_DIR = str(Path(__file__).resolve().parent)
try:
    from tests.team3.phase1.schemas import CellState, DefectLabel, MockWeldingRecord
    from tests.team3.phase1.mock_input import generate_dataset
except ModuleNotFoundError:
    if _PHASE1_DIR not in sys.path:
        sys.path.insert(0, _PHASE1_DIR)
    from schemas import CellState, DefectLabel, MockWeldingRecord
    from mock_input import generate_dataset


def test_generated_dataset_has_expected_size_and_labels():
    records = generate_dataset(count=100, seed=42)

    assert len(records) == 100
    assert sum(r.label == DefectLabel.GOOD for r in records) == 80
    assert sum(r.label == DefectLabel.BURN_THROUGH for r in records) == 7
    assert sum(r.label == DefectLabel.POROSITY for r in records) == 7
    assert sum(r.label == DefectLabel.UNDERCUT for r in records) == 6


def test_each_window_has_50_sensor_samples():
    records = generate_dataset(count=10, seed=42)

    for record in records:
        assert len(record.current_samples_a) == 50
        assert len(record.voltage_samples_v) == 50


def test_timestamp_spacing_is_50_milliseconds():
    records = generate_dataset(
        count=10,
        seed=42,
        start_timestamp_us=1_000_000,
    )

    timestamps = [r.timestamp_us for r in records]

    assert all(
        timestamps[i + 1] - timestamps[i] == 50_000
        for i in range(len(timestamps) - 1)
    )


def test_generator_is_reproducible():
    first = generate_dataset(
        count=20, seed=123, start_timestamp_us=1_000_000
    )
    second = generate_dataset(
        count=20, seed=123, start_timestamp_us=1_000_000
    )

    assert [r.model_dump() for r in first] == [
        r.model_dump() for r in second
    ]


def test_invalid_sample_count_is_rejected():
    with pytest.raises(ValidationError):
        CellState(
            timestamp_us=1000,
            sequence_id=0,
            current_samples_a=[180.0] * 49,
            voltage_samples_v=[22.0] * 50,
            robot={
                "joint_positions_rad": [0.0] * 6,
                "tcp_position_m": [0.0] * 3,
                "tcp_orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
            },
            gap_width_mm=2.0,
            temperature_c=185.0,
            wire_feed_speed_mpm=5.5,
            linear_velocity_mms=8.0,
            tracking_error_mm=0.0,
        )


def test_mock_label_is_restricted_to_defined_categories():
    with pytest.raises(ValidationError):
        MockWeldingRecord(
            timestamp_us=1000,
            sequence_id=0,
            current_samples_a=[180.0] * 50,
            voltage_samples_v=[22.0] * 50,
            robot={
                "joint_positions_rad": [0.0] * 6,
                "tcp_position_m": [0.0] * 3,
                "tcp_orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
            },
            gap_width_mm=2.0,
            temperature_c=185.0,
            wire_feed_speed_mpm=5.5,
            linear_velocity_mms=8.0,
            tracking_error_mm=0.0,
            label="UNKNOWN_DEFECT",
        )
