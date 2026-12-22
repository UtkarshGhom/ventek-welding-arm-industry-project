
"""Tests for the Team 3 rolling telemetry adapter."""

from datetime import datetime, timedelta, timezone

import pytest

from src.team3_multimodal.adapter import RollingWindowAdapter


def make_message(seq, current=180.0, voltage=22.0, speed=0.005):
    timestamp = (
        datetime(2026, 1, 1, tzinfo=timezone.utc)
        + timedelta(milliseconds=50 * seq)
    )

    return {
        "schema_version": "0.1",
        "producer": "team2",
        "timestamp": timestamp.isoformat(),
        "seq": seq,
        "frame_id": "robot_base",
        "valid": True,
        "process": {
            "welding_active": True,
            "current_A": current,
            "voltage_V": voltage,
            "travel_speed_m_s": speed,
        },
    }


def test_no_window_before_50_messages():
    adapter = RollingWindowAdapter()

    for seq in range(49):
        assert adapter.add_message(make_message(seq)) is None

    assert adapter.buffer_size == 49


def test_first_window_contains_50_consecutive_messages():
    adapter = RollingWindowAdapter()

    result = None
    for seq in range(50):
        result = adapter.add_message(make_message(seq))

    assert result is not None
    assert result.first_seq == 0
    assert result.last_seq == 49
    assert result.valid is True


def test_window_advances_by_one_message():
    adapter = RollingWindowAdapter()

    for seq in range(50):
        adapter.add_message(make_message(seq))

    result = adapter.add_message(make_message(50))

    assert result.first_seq == 1
    assert result.last_seq == 50
    assert adapter.buffer_size == 50


def test_missing_channel_is_not_zero_filled():
    adapter = RollingWindowAdapter()

    for seq in range(50):
        current = None if seq == 49 else 180.0
        result = adapter.add_message(
            make_message(seq, current=current)
        )

    assert result is not None
    assert result.valid is False
    assert "current_A" in result.missing_channels
    assert result.current_samples_a[-1] is None


def test_window_recovers_after_missing_sample_slides_out():
    adapter = RollingWindowAdapter()

    for seq in range(50):
        current = None if seq == 0 else 180.0
        adapter.add_message(make_message(seq, current=current))

    result = adapter.add_message(make_message(50))

    assert result is not None
    assert result.first_seq == 1
    assert result.valid is True
    assert result.missing_channels == []


def test_sequence_gap_resets_buffer():
    adapter = RollingWindowAdapter()

    for seq in range(10):
        adapter.add_message(make_message(seq))

    result = adapter.add_message(make_message(12))

    assert result is None
    assert adapter.buffer_size == 1


def test_duplicate_sequence_is_rejected_and_resets_buffer():
    adapter = RollingWindowAdapter()

    for seq in range(10):
        adapter.add_message(make_message(seq))

    with pytest.raises(ValueError, match="Duplicate"):
        adapter.add_message(make_message(9))

    assert adapter.buffer_size == 0


def test_invalid_message_marks_window_invalid():
    adapter = RollingWindowAdapter()

    for seq in range(49):
        adapter.add_message(make_message(seq))

    invalid = make_message(49)
    invalid["valid"] = False

    result = adapter.add_message(invalid)

    assert result is not None
    assert result.valid is False
    assert result.invalid_message_sequences == [49]
    assert "message.valid" not in result.missing_channels
    assert result.valid is False


def test_large_timestamp_gap_resets_buffer():
    adapter = RollingWindowAdapter(max_inter_sample_gap_seconds=2.0)

    for seq in range(10):
        adapter.add_message(make_message(seq))

    message = make_message(10)
    message["timestamp"] = "2026-01-01T00:00:10Z"

    result = adapter.add_message(message)

    assert result is None
    assert adapter.buffer_size == 1


def test_out_of_order_timestamp_is_rejected():
    adapter = RollingWindowAdapter()

    for seq in range(5):
        adapter.add_message(make_message(seq))

    message = make_message(5)
    message["timestamp"] = "2025-12-31T23:59:59Z"

    with pytest.raises(ValueError, match="not increasing"):
        adapter.add_message(message)

    assert adapter.buffer_size == 0


def test_missing_voltage_is_recorded():
    adapter = RollingWindowAdapter()

    result = None
    for seq in range(50):
        voltage = None if seq == 49 else 22.0
        result = adapter.add_message(
            make_message(seq, voltage=voltage)
        )

    assert result is not None
    assert result.valid is False
    assert "voltage_V" in result.missing_channels


def test_missing_travel_speed_is_recorded():
    adapter = RollingWindowAdapter()

    result = None
    for seq in range(50):
        speed = None if seq == 49 else 0.005
        result = adapter.add_message(
            make_message(seq, speed=speed)
        )

    assert result is not None
    assert result.valid is False
    assert "travel_speed_m_s" in result.missing_channels


def test_invalid_message_becomes_valid_after_sliding_out():
    adapter = RollingWindowAdapter()

    for seq in range(50):
        message = make_message(seq)
        if seq == 0:
            message["valid"] = False
        adapter.add_message(message)

    result = adapter.add_message(make_message(50))

    assert result is not None
    assert result.first_seq == 1
    assert result.valid is True
    assert result.invalid_message_sequences == []

def test_default_timestamp_gap_threshold_is_disabled():
    adapter = RollingWindowAdapter()

    for seq in range(10):
        adapter.add_message(make_message(seq))

    message = make_message(10)
    message["timestamp"] = "2026-01-01T00:00:10Z"

    result = adapter.add_message(message)

    assert result is None
    assert adapter.buffer_size == 11


@pytest.mark.parametrize("threshold", [0, -1, float("inf"), float("nan")])
def test_invalid_timestamp_gap_threshold_is_rejected(threshold):
    with pytest.raises(ValueError, match="finite positive"):
        RollingWindowAdapter(max_inter_sample_gap_seconds=threshold)
