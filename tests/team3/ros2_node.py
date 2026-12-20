#!/usr/bin/env python3
"""
Team 3 ROS 2 Humble Node & Local Streaming Demo Wrapper.

Subscribes to /cell/state (std_msgs/String JSON matching CellState),
runs Team 3's Isolation Forest + LightGBM + SHAP pipeline (build_models / run_window),
publishes validated ProcessFeedback JSON to /cell/process_feedback (std_msgs/String),
and renders live output via display.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, List, Optional

from pydantic import ValidationError

TEAM3_DIR = Path(__file__).resolve().parent
REPO_ROOT = TEAM3_DIR.parent.parent
for path in (str(TEAM3_DIR), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from defect_lgbm import DEFAULT_DATASET_PATH  # noqa: E402
from display import render_feedback, render_latency_summary  # noqa: E402
from pipeline_demo import build_models, run_window  # noqa: E402
from schemas import CellState, ProcessFeedback  # noqa: E402

try:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String

    _RCLPY_AVAILABLE = True
except ImportError:
    rclpy = None  # type: ignore[assignment]
    Node = object  # type: ignore[assignment,misc]
    String = None  # type: ignore[assignment]
    _RCLPY_AVAILABLE = False

INPUT_TOPIC = "/cell/state"
OUTPUT_TOPIC = "/cell/process_feedback"


def load_filtered_records(stream_filter: str, max_windows: int = 0) -> List[dict[str, Any]]:
    """Load mock welding windows from data/mock/team3_welding_windows.jsonl."""
    with DEFAULT_DATASET_PATH.open(encoding="utf-8") as source:
        records = [json.loads(line) for line in source if line.strip()]

    if stream_filter == "good":
        selected = [r for r in records if r.get("label") == "GOOD"]
    elif stream_filter == "bad":
        selected = [r for r in records if r.get("label") != "GOOD"]
    else:
        good = [r for r in records if r.get("label") == "GOOD"]
        bad = [r for r in records if r.get("label") != "GOOD"]
        selected = good[:5] + bad[:5] + good[5:]

    if max_windows > 0:
        selected = selected[:max_windows]
    return selected


def process_json_payload(
    raw_json: str,
    detector: Any,
    classifier: Any,
) -> Optional[tuple[ProcessFeedback, float]]:
    """
    Parse and validate inbound CellState JSON, run inference, and return
    (ProcessFeedback, latency_ms). Returns None on malformed JSON or validation error.
    """
    if not raw_json or not raw_json.strip():
        print("[ERROR] Received empty /cell/state payload; skipping.", file=sys.stderr)
        return None

    try:
        raw_dict = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        print(f"[ERROR] Malformed JSON on {INPUT_TOPIC}: {exc}", file=sys.stderr)
        return None

    if not isinstance(raw_dict, dict):
        print(f"[ERROR] Expected JSON object on {INPUT_TOPIC}, got {type(raw_dict).__name__}", file=sys.stderr)
        return None

    raw_dict.pop("label", None)
    try:
        cell_state = CellState.model_validate(raw_dict)
    except ValidationError as exc:
        print(f"[ERROR] CellState validation failed: {exc.error_count()} error(s)", file=sys.stderr)
        return None

    t0 = time.perf_counter()
    feedback = run_window(cell_state, detector, classifier)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    feedback.anomaly["inference_latency_ms"] = latency_ms
    return feedback, latency_ms


if _RCLPY_AVAILABLE:

    class Team3Ros2Node(Node):
        """ROS 2 Humble node bridging /cell/state -> Team 3 pipeline -> /cell/process_feedback."""

        def __init__(
            self,
            detector: Any,
            classifier: Any,
            records: List[dict[str, Any]],
            interval_ms: float = 50.0,
            max_windows: int = 0,
            subscribe_only: bool = False,
            json_only: bool = False,
            quiet: bool = False,
        ):
            super().__init__("team3_predictive_intelligence")
            self.detector = detector
            self.classifier = classifier
            self.records = records
            self.max_windows = max_windows
            self.json_only = json_only
            self.quiet = quiet
            self.latencies_ms: List[float] = []
            self.processed_count = 0
            self._pub_index = 0
            self.done = False

            self.feedback_pub = self.create_publisher(String, OUTPUT_TOPIC, 10)
            self.state_sub = self.create_subscription(String, INPUT_TOPIC, self._on_cell_state, 10)

            self.state_pub = None
            self.pub_timer = None
            if not subscribe_only and self.records:
                self.state_pub = self.create_publisher(String, INPUT_TOPIC, 10)
                self.pub_timer = self.create_timer(max(interval_ms, 1.0) / 1000.0, self._on_mock_tick)

            self.get_logger().info(
                f"Team 3 ROS 2 node active (sub={INPUT_TOPIC}, pub={OUTPUT_TOPIC}, "
                f"mock_stream={'off' if subscribe_only else f'{len(self.records)} windows'})"
            )

        def _on_mock_tick(self) -> None:
            if self.state_pub is None or not self.records:
                return
            if self.max_windows > 0 and self._pub_index >= self.max_windows:
                if self.pub_timer is not None:
                    self.pub_timer.cancel()
                return
            record = dict(self.records[self._pub_index % len(self.records)])
            record.pop("label", None)
            msg = String()
            msg.data = json.dumps(record)
            self.state_pub.publish(msg)
            self._pub_index += 1

        def _on_cell_state(self, msg: String) -> None:
            result = process_json_payload(msg.data, self.detector, self.classifier)
            if result is None:
                return
            feedback, latency_ms = result
            self.latencies_ms.append(latency_ms)
            self.processed_count += 1

            out_msg = String()
            out_msg.data = feedback.model_dump_json()
            self.feedback_pub.publish(out_msg)

            if self.json_only:
                print(out_msg.data, flush=True)
            else:
                render_feedback(feedback, latency_ms=latency_ms, quiet=self.quiet)

            if self.max_windows > 0 and self.processed_count >= self.max_windows:
                self.done = True


def run_local_mode(
    stream_filter: str,
    interval_ms: float,
    max_windows: int,
    json_only: bool,
    quiet: bool,
) -> List[float]:
    """Run the mock stream -> run_window() -> display loop locally without ROS 2."""
    detector, classifier = build_models()
    records = load_filtered_records(stream_filter, max_windows=max_windows)
    latencies_ms: List[float] = []

    try:
        for idx, record in enumerate(records):
            payload = dict(record)
            payload.pop("label", None)
            result = process_json_payload(json.dumps(payload), detector, classifier)
            if result is not None:
                feedback, latency_ms = result
                latencies_ms.append(latency_ms)
                if json_only:
                    print(feedback.model_dump_json(), flush=True)
                else:
                    render_feedback(feedback, latency_ms=latency_ms, quiet=quiet)
            if interval_ms > 0 and idx + 1 < len(records):
                time.sleep(interval_ms / 1000.0)
    except KeyboardInterrupt:
        pass

    render_latency_summary(latencies_ms, quiet=quiet or json_only)
    return latencies_ms


def run_ros2_mode(
    stream_filter: str,
    interval_ms: float,
    max_windows: int,
    subscribe_only: bool,
    json_only: bool,
    quiet: bool,
) -> List[float]:
    """Run Team3Ros2Node using rclpy."""
    if not _RCLPY_AVAILABLE:
        print(
            "ERROR: rclpy is not available in this Python environment.\n"
            "Inside Docker/Ubuntu, run: source /opt/ros/humble/setup.bash\n"
            "Or run locally without ROS 2 using: python3 tests/team3/ros2_node.py --mode local",
            file=sys.stderr,
        )
        sys.exit(1)

    detector, classifier = build_models()
    records = [] if subscribe_only else load_filtered_records(stream_filter, max_windows=max_windows)

    rclpy.init()
    node = Team3Ros2Node(
        detector=detector,
        classifier=classifier,
        records=records,
        interval_ms=interval_ms,
        max_windows=max_windows,
        subscribe_only=subscribe_only,
        json_only=json_only,
        quiet=quiet,
    )
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        latencies = list(node.latencies_ms)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        render_latency_summary(latencies, quiet=quiet or json_only)
    return latencies


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("auto", "ros2", "local"),
        default="auto",
        help="Execution mode: ros2 (requires rclpy), local (no ROS), or auto.",
    )
    parser.add_argument(
        "--filter",
        dest="stream_filter",
        choices=("live", "good", "bad"),
        default="live",
        help="Mock stream slice: live (mixed), good (GOOD only), or bad (faults only).",
    )
    parser.add_argument("--interval-ms", type=float, default=50.0, help="Delay between mock windows in ms.")
    parser.add_argument("--max-windows", type=int, default=15, help="Max windows to process (0 = all).")
    parser.add_argument("--subscribe-only", action="store_true", help="ROS 2 only: do not publish mock /cell/state.")
    parser.add_argument("--json-only", action="store_true", help="Print raw ProcessFeedback JSON lines only.")
    parser.add_argument("--quiet", action="store_true", help="Suppress terminal dashboard output.")
    args = parser.parse_args()

    mode = args.mode
    if mode == "auto":
        mode = "ros2" if _RCLPY_AVAILABLE else "local"

    if mode == "ros2":
        run_ros2_mode(
            stream_filter=args.stream_filter,
            interval_ms=args.interval_ms,
            max_windows=args.max_windows,
            subscribe_only=args.subscribe_only,
            json_only=args.json_only,
            quiet=args.quiet,
        )
    else:
        run_local_mode(
            stream_filter=args.stream_filter,
            interval_ms=args.interval_ms,
            max_windows=args.max_windows,
            json_only=args.json_only,
            quiet=args.quiet,
        )


if __name__ == "__main__":
    main()
