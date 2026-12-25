"""Replay recorded mock geometry over a dedicated ROS 2 topic."""

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATASET = (
    REPO_ROOT / "data" / "mock" / "team3_welding_windows.jsonl"
)

DEFAULT_TOPIC = "/ventek/mock/weld_geometry"

BASE_TIMESTAMP = datetime(
    2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc
)


def load_records(dataset_path):
    """Load recorded Phase 2 windows."""
    records = []

    with Path(dataset_path).open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on dataset line {line_number}: {exc}"
                ) from exc

    if not records:
        raise ValueError("The geometry dataset contains no records")

    return records


def select_windows(records, stream_filter, max_windows):
    """Use exactly the same window selection as the Phase 1 replay."""
    if stream_filter == "good":
        selected = [
            record for record in records
            if record.get("label") == "GOOD"
        ]

    elif stream_filter == "bad":
        selected = [
            record for record in records
            if record.get("label") != "GOOD"
        ]

    else:
        good = [
            record for record in records
            if record.get("label") == "GOOD"
        ]
        bad = [
            record for record in records
            if record.get("label") != "GOOD"
        ]
        selected = good[:2] + bad[:2]

    if max_windows > 0:
        selected = selected[:max_windows]

    if not selected:
        raise ValueError(
            f"No windows available for filter '{stream_filter}'"
        )

    return selected


def expand_geometry_samples(
    dataset_path=DEFAULT_DATASET,
    stream_filter="live",
    max_windows=15,
):
    """
    Expand recorded geometry into 1-sample-per-tick JSON messages.

    Sequence numbers and timestamps deliberately match
    tests/team3/phase1/ros2_node.py::expand_windows_to_samples.
    """
    records = load_records(dataset_path)

    selected = select_windows(
        records,
        stream_filter,
        max_windows,
    )

    samples = []
    seq = 0

    for record in selected:
        current = record["current_samples_a"]
        voltage = record["voltage_samples_v"]

        if len(current) != 50 or len(voltage) != 50:
            raise ValueError(
                "Each recorded window must contain exactly "
                "50 current and 50 voltage samples"
            )

        gap = record.get("gap_width_mm")
        tracking = record.get("tracking_error_mm")

        for name, value in (
            ("gap_width_mm", gap),
            ("tracking_error_mm", tracking),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"Invalid {name} in recorded dataset"
                )

        if not all(
            __import__("math").isfinite(float(value))
            for value in (gap, tracking)
        ):
            raise ValueError("Geometry values must be finite")

        for _ in range(50):
            seq += 1

            timestamp = (
                BASE_TIMESTAMP + timedelta(milliseconds=seq)
            ).isoformat(timespec="milliseconds").replace(
                "+00:00", "Z"
            )

            samples.append({
                "schema_version": "0.1",
                "producer": "team3_mock_geometry",
                "source": "mock",
                "timestamp": timestamp,
                "seq": seq,
                "valid": True,
                "gap_width_mm": float(gap),
                "tracking_error_mm": float(tracking),
            })

    return samples


def main():
    parser = argparse.ArgumentParser(
        description="Replay mock weld geometry over ROS 2"
    )

    parser.add_argument(
        "--topic",
        default=DEFAULT_TOPIC,
    )

    parser.add_argument(
        "--filter",
        choices=("live", "good", "bad"),
        default="live",
    )

    parser.add_argument(
        "--max-windows",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--interval-ms",
        type=float,
        default=5.0,
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
    )

    args = parser.parse_args()

    if args.interval_ms <= 0:
        parser.error("--interval-ms must be greater than zero")

    if args.max_windows == 0 or args.max_windows < -1:
        parser.error("--max-windows must be positive or -1")

    samples = expand_geometry_samples(
        dataset_path=args.dataset,
        stream_filter=args.filter,
        max_windows=args.max_windows,
    )

    try:
        import rclpy
        from rclpy.node import Node
        from std_msgs.msg import String

    except ImportError:
        print(
            "ROS 2 unavailable. Source /opt/ros/humble/setup.bash.",
            file=sys.stderr,
        )
        return 1


    class MockGeometryPublisher(Node):

        def __init__(self):
            super().__init__("team3_mock_geometry_publisher")

            self.publisher = self.create_publisher(
                String,
                args.topic,
                100,
            )

            self.samples = samples
            self.index = 0
            self.waiting_logged = False

            self.timer = self.create_timer(
                args.interval_ms / 1000.0,
                self.publish_next,
            )

            self.get_logger().info(
                f"Publishing {len(samples)} geometry samples "
                f"on {args.topic}"
            )

        def publish_next(self):
            if self.publisher.get_subscription_count() < 1:
                if not self.waiting_logged:
                    self.get_logger().info(
                        "Waiting for a geometry subscriber..."
                    )
                    self.waiting_logged = True
                return

            if self.waiting_logged:
                self.get_logger().info(
                    "Geometry subscriber detected. Starting replay."
                )
                self.waiting_logged = False

            if self.index >= len(self.samples):
                self.get_logger().info(
                    "Mock geometry replay completed"
                )
                self.timer.cancel()
                return

            payload = self.samples[self.index]

            message = String()
            message.data = json.dumps(payload)

            self.publisher.publish(message)

            if self.index == 0:
                self.get_logger().info(
                    f"First geometry sample: "
                    f"seq={payload['seq']}, "
                    f"timestamp={payload['timestamp']}"
                )

            self.index += 1
    rclpy.init()
    node = MockGeometryPublisher()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
