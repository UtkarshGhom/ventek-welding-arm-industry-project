from src.team3_multimodal.geometry_sync import GeometrySynchronizer


def telemetry(seq=1, timestamp="2026-12-22T12:00:00.001Z"):
    return {
        "seq": seq,
        "timestamp": timestamp,
        "process": {"current_A": 100.0, "voltage_V": 20.0},
    }


def geometry(seq=1, timestamp="2026-12-22T12:00:00.001Z"):
    return {
        "seq": seq,
        "timestamp": timestamp,
        "source": "mock",
        "gap_width_mm": 2.5,
        "tracking_error_mm": 0.4,
    }


def test_telemetry_arrives_first():
    sync = GeometrySynchronizer()

    assert sync.add_telemetry(telemetry()) is None

    result = sync.add_geometry(geometry())

    assert result is not None
    assert result["seq"] == 1
    assert result["gap_width_mm"] == 2.5
    assert result["tracking_error_mm"] == 0.4
    assert result["geometry_source"] == "mock"


def test_geometry_arrives_first():
    sync = GeometrySynchronizer()

    assert sync.add_geometry(geometry()) is None

    result = sync.add_telemetry(telemetry())

    assert result is not None
    assert result["seq"] == 1
    assert result["gap_width_mm"] == 2.5


def test_timestamp_mismatch_is_rejected():
    sync = GeometrySynchronizer()

    sync.add_telemetry(telemetry(timestamp="2026-12-22T12:00:00.001Z"))

    result = sync.add_geometry(
        geometry(timestamp="2026-12-22T12:00:00.002Z")
    )

    assert result is None


def test_already_processed_sequence_is_ignored():
    sync = GeometrySynchronizer()

    sync.add_telemetry(telemetry())
    result = sync.add_geometry(geometry())

    assert result is not None

    # A duplicate sequence must not produce another result.
    assert sync.add_telemetry(telemetry()) is None
    assert sync.add_geometry(geometry()) is None
