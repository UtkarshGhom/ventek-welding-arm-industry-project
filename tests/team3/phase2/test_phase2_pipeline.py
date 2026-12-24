
import json
from datetime import datetime, timedelta, timezone

from src.team3_multimodal.phase2_runner import Phase2PipelineRunner


class FakePipeline:
    def __init__(self):
        self.calls = []

    def predict(self, current_samples, voltage_samples, geometry):
        self.calls.append({
            "current": list(current_samples),
            "voltage": list(voltage_samples),
            "geometry": dict(geometry),
        })
        return {
            "defect_class": "GOOD",
            "confidence": 0.95,
            "is_anomaly": False,
            "model_source": "TEST_FAKE",
        }


def make_sample(seq, base_ts, current=180.0, voltage=22.5,
                gap=2.0, tracking=0.1):
    timestamp = (
        base_ts + timedelta(milliseconds=seq)
    ).isoformat(timespec="milliseconds").replace("+00:00", "Z")

    return {
        "schema_version": "0.1",
        "producer": "team2",
        "timestamp": timestamp,
        "seq": seq,
        "frame_id": "robot_base",
        "valid": True,
        "process": {
            "welding_active": True,
            "current_A": current,
            "voltage_V": voltage,
            "travel_speed_m_s": 0.008,
        },
        "gap_width_mm": gap,
        "tracking_error_mm": tracking,
    }


def test_phase2_waits_for_50_samples_and_predicts():
    fake = FakePipeline()
    runner = Phase2PipelineRunner(pipeline=fake)

    base_ts = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)

    for seq in range(1, 50):
        result = runner.process_sample_json(
            json.dumps(make_sample(seq, base_ts))
        )
        assert result is None

    assert len(fake.calls) == 0

    result = runner.process_sample_json(
        json.dumps(make_sample(50, base_ts))
    )

    assert result is not None
    prediction, latency_ms, should_publish = result

    assert prediction["defect_class"] == "GOOD"
    assert latency_ms >= 0
    assert should_publish is True

    assert len(fake.calls) == 1
    assert len(fake.calls[0]["current"]) == 50
    assert len(fake.calls[0]["voltage"]) == 50
    assert fake.calls[0]["geometry"]["gap_width_mm"] == 2.0
    assert abs(fake.calls[0]["geometry"]["tracking_error_mm"] - 0.1) < 1e-6


def test_phase2_uses_sliding_window():
    fake = FakePipeline()
    runner = Phase2PipelineRunner(pipeline=fake)

    base_ts = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)

    for seq in range(1, 52):
        runner.process_sample_json(
            json.dumps(make_sample(seq, base_ts, current=float(seq)))
        )

    assert len(fake.calls) == 2
    assert fake.calls[0]["current"][0] == 1.0
    assert fake.calls[0]["current"][-1] == 50.0
    assert fake.calls[1]["current"][0] == 2.0
    assert fake.calls[1]["current"][-1] == 51.0


def test_phase2_averages_geometry_over_window():
    fake = FakePipeline()
    runner = Phase2PipelineRunner(pipeline=fake)

    base_ts = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)

    for seq in range(1, 51):
        runner.process_sample_json(
            json.dumps(
                make_sample(
                    seq,
                    base_ts,
                    gap=2.0,
                    tracking=0.2,
                )
            )
        )

    geometry = fake.calls[0]["geometry"]

    assert abs(geometry["gap_width_mm"] - 2.0) < 1e-6
    assert abs(geometry["tracking_error_mm"] - 0.2) < 1e-6
