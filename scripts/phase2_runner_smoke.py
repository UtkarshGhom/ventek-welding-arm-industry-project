
import json
from datetime import datetime, timedelta, timezone

from src.team3_multimodal.phase2_runner import Phase2PipelineRunner


def main():
    runner = Phase2PipelineRunner()

    base_time = datetime(
        2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc
    )

    results = []

    for seq in range(1, 56):
        timestamp = (
            base_time + timedelta(milliseconds=seq)
        ).isoformat(timespec="milliseconds").replace("+00:00", "Z")

        sample = {
            "schema_version": "0.1",
            "producer": "team2",
            "timestamp": timestamp,
            "seq": seq,
            "frame_id": "robot_base",
            "valid": True,
            "process": {
                "welding_active": True,
                "current_A": 180.0,
                "voltage_V": 22.0,
                "travel_speed_m_s": 0.008,
            },
            "gap_width_mm": 2.0,
            "tracking_error_mm": 0.1,
        }

        result = runner.process_sample_json(json.dumps(sample))

        if result is not None:
            prediction, latency_ms, should_publish = result
            results.append(prediction)

            print(f"\nWindow {runner.window_count}")
            print("Defect:", prediction["defect_class"])
            print("Confidence:", prediction["confidence"])
            print("Anomaly:", prediction["is_anomaly"])
            print(f"Latency: {latency_ms:.2f} ms")
            print("Publish:", should_publish)

    assert len(results) == 6, (
        f"Expected 6 predictions, got {len(results)}"
    )

    print("\nPhase 2 actual-model smoke test PASSED.")
    print("Total predictions:", len(results))


if __name__ == "__main__":
    main()
