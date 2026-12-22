#!/usr/bin/env python3
"""
Team 3 ROS 2 Humble Node & Local Streaming Runner.

Dynamically loads topic contracts from config/ros2_topics.yaml,
feeds 1-sample-per-tick telemetry into src/team3_multimodal/MultimodalAnalytics
(RollingWindowAdapter + Phase1WeldingPipeline), and applies a configurable
publish_every_n throttle (default 1).
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

TEAM3_DIR = Path(__file__).resolve().parent
REPO_ROOT = TEAM3_DIR.parent.parent
for path in (str(REPO_ROOT), str(TEAM3_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from src.team3_multimodal import MultimodalAnalytics, ProcessFeedback  # noqa: E402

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

DEFAULT_TOPICS_YAML = REPO_ROOT / "config" / "ros2_topics.yaml"
DEFAULT_MOCK_DATASET = REPO_ROOT / "data" / "mock" / "team3_welding_windows.jsonl"

FALLBACK_TOPICS: Dict[str, Dict[str, str]] = {
    "input": {
        "name": "/ventek/sensors/welding_signal",
        "msg_type": "ventek_msgs/msg/WeldingSignal",
    },
    "output": {
        "name": "/ventek/analytics/quality_score",
        "msg_type": "ventek_msgs/msg/QualityScore",
    },
    "alert": {
        "name": "/ventek/analytics/anomaly_alert",
        "msg_type": "ventek_msgs/msg/AnomalyAlert",
    },
}


def load_ros2_topics(yaml_path: Optional[Path] = None) -> Dict[str, Dict[str, str]]:
    """Load Team 3 input/output/alert topic names and msg_types from config/ros2_topics.yaml."""
    path = yaml_path or DEFAULT_TOPICS_YAML
    resolved = {k: dict(v) for k, v in FALLBACK_TOPICS.items()}
    if not path.exists():
        return resolved

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    topics = data.get("topics", {})
    mapping = {
        "input": "sensors_welding_signal",
        "output": "analytics_quality_score",
        "alert": "analytics_anomaly_alert",
    }
    for key, yaml_key in mapping.items():
        entry = topics.get(yaml_key)
        if isinstance(entry, dict):
            if entry.get("name"):
                resolved[key]["name"] = str(entry["name"])
            if entry.get("msg_type"):
                resolved[key]["msg_type"] = str(entry["msg_type"])
    return resolved


def resolve_ros2_msg_type(msg_type_str: str) -> Tuple[Any, bool]:
    """
    Resolve a ROS 2 message class from 'pkg/msg/Type'.
    Falls back to std_msgs.msg.String (JSON) if the custom package (e.g. ventek_msgs)
    is not built in the current workspace.
    """
    parts = msg_type_str.split("/")
    if len(parts) == 3:
        pkg, submod, cls_name = parts
        try:
            mod = importlib.import_module(f"{pkg}.{submod}")
            return getattr(mod, cls_name), False
        except Exception:
            pass
    return String, True


def expand_windows_to_samples(
    dataset_path: Path = DEFAULT_MOCK_DATASET,
    stream_filter: str = "live",
    max_windows: int = 15,
) -> List[Dict[str, Any]]:
    """Expand 50-sample mock windows into consecutive 1-sample Team 2 messages."""
    with dataset_path.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    if stream_filter == "good":
        selected = [r for r in records if r.get("label") == "GOOD"]
    elif stream_filter == "bad":
        selected = [r for r in records if r.get("label") != "GOOD"]
    else:
        good = [r for r in records if r.get("label") == "GOOD"]
        bad = [r for r in records if r.get("label") != "GOOD"]
        selected = good[:2] + bad[:2]

    if max_windows > 0:
        selected = selected[:max_windows]

    samples: List[Dict[str, Any]] = []
    base_ts = datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc)
    seq = 0
    for rec in selected:
        currs = rec["current_samples_a"]
        volts = rec["voltage_samples_v"]
        spd = float(rec.get("linear_velocity_mms", 8.0)) / 1000.0
        for c, v in zip(currs, volts):
            seq += 1
            ts = (base_ts + timedelta(milliseconds=seq)).isoformat(timespec="milliseconds").replace("+00:00", "Z")
            samples.append(
                {
                    "schema_version": "0.1",
                    "producer": "team2",
                    "timestamp": ts,
                    "seq": seq,
                    "frame_id": "robot_base",
                    "valid": True,
                    "process": {
                        "welding_active": True,
                        "current_A": float(c),
                        "voltage_V": float(v),
                        "travel_speed_m_s": spd,
                    },
                }
            )
    return samples


class Team3PipelineRunner:
    """Shared 1-sample-per-tick runner + publish_every_n throttle for ROS 2 and local mode."""

    def __init__(
        self,
        analytics: Optional[MultimodalAnalytics] = None,
        publish_every_n: int = 1,
    ) -> None:
        if publish_every_n < 1:
            raise ValueError("publish_every_n must be >= 1")
        self.analytics = analytics or MultimodalAnalytics()
        self.publish_every_n = publish_every_n
        self.window_count = 0
        self.published_count = 0
        self.latencies_ms: List[float] = []

    def process_sample_json(self, raw_json: str) -> Optional[Tuple[ProcessFeedback, float, bool]]:
        """
        Parse one Team 2 JSON sample, advance RollingWindowAdapter by 1 sample,
        and return (ProcessFeedback, latency_ms, should_publish) when a 50-sample
        window is ready. Returns None while warming up or on malformed input.
        """
        if not raw_json or not raw_json.strip():
            print("[ERROR] Received empty telemetry payload; skipping.", file=sys.stderr)
            return None
        try:
            payload = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            print(f"[ERROR] Malformed JSON payload: {exc}", file=sys.stderr)
            return None
        if not isinstance(payload, dict):
            print(f"[ERROR] Expected JSON object, got {type(payload).__name__}", file=sys.stderr)
            return None

        t0 = time.perf_counter()
        try:
            feedback = self.analytics.ingest_message(payload)
        except ValueError as exc:
            print(f"[ERROR] Invalid telemetry sample: {exc}", file=sys.stderr)
            return None
        if feedback is None:
            return None

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.latencies_ms.append(latency_ms)
        self.window_count += 1
        should_publish = (self.window_count % self.publish_every_n) == 0
        if should_publish:
            self.published_count += 1
        return feedback, latency_ms, should_publish


if _RCLPY_AVAILABLE:

    class Team3Ros2Node(Node):
        """ROS 2 Humble node aligned with config/ros2_topics.yaml."""

        def __init__(
            self,
            runner: Team3PipelineRunner,
            samples: List[Dict[str, Any]],
            topics: Optional[Dict[str, Dict[str, str]]] = None,
            interval_ms: float = 10.0,
            subscribe_only: bool = False,
            json_only: bool = False,
        ) -> None:
            super().__init__("team3_predictive_intelligence")
            self.declare_parameter("publish_every_n", runner.publish_every_n)
            runner.publish_every_n = max(1, int(self.get_parameter("publish_every_n").value))

            self.runner = runner
            self.samples = samples
            self.topics = topics or load_ros2_topics()
            self.json_only = json_only
            self._pub_idx = 0
            self.done = False

            in_cfg = self.topics["input"]
            out_cfg = self.topics["output"]
            alert_cfg = self.topics["alert"]

            in_cls, _ = resolve_ros2_msg_type(in_cfg["msg_type"])
            out_cls, _ = resolve_ros2_msg_type(out_cfg["msg_type"])
            alert_cls, _ = resolve_ros2_msg_type(alert_cfg["msg_type"])

            self.feedback_pub = self.create_publisher(out_cls, out_cfg["name"], 10)
            self.alert_pub = self.create_publisher(alert_cls, alert_cfg["name"], 10)
            self.state_sub = self.create_subscription(in_cls, in_cfg["name"], self._on_sample, 10)

            self.sample_pub = None
            self.pub_timer = None
            if not subscribe_only and self.samples:
                self.sample_pub = self.create_publisher(in_cls, in_cfg["name"], 10)
                self.pub_timer = self.create_timer(max(interval_ms, 1.0) / 1000.0, self._on_mock_tick)

            self.get_logger().info(
                f"Team 3 node active (sub={in_cfg['name']}, pub={out_cfg['name']}, "
                f"alert={alert_cfg['name']}, publish_every_n={self.runner.publish_every_n})"
            )

        def _on_mock_tick(self) -> None:
            if self.sample_pub is None or self._pub_idx >= len(self.samples):
                if self.pub_timer is not None:
                    self.pub_timer.cancel()
                self.done = True
                return
            msg = String()
            msg.data = json.dumps(self.samples[self._pub_idx])
            self.sample_pub.publish(msg)
            self._pub_idx += 1

        def _on_sample(self, msg: Any) -> None:
            raw = msg.data if hasattr(msg, "data") else json.dumps(msg)
            res = self.runner.process_sample_json(raw)
            if res is None:
                return
            feedback, latency_ms, should_publish = res
            if not should_publish:
                return

            out_json = feedback.model_dump_json()
            out_msg = String()
            out_msg.data = out_json
            self.feedback_pub.publish(out_msg)
            if feedback.supervisory_team1.alert:
                self.alert_pub.publish(out_msg)

            if self.json_only:
                print(out_json, flush=True)
            else:
                print(
                    f"seq={feedback.seq:03d} | IF={feedback.anomaly.status} | "
                    f"q={feedback.predictions.quality_score} | "
                    f"reason={feedback.supervisory_team1.reason_code} | "
                    f"lat={latency_ms:.2f}ms",
                    flush=True,
                )


def run_local_mode(
    stream_filter: str,
    interval_ms: float,
    max_windows: int,
    publish_every_n: int,
    json_only: bool,
) -> List[float]:
    runner = Team3PipelineRunner(publish_every_n=publish_every_n)
    samples = expand_windows_to_samples(stream_filter=stream_filter, max_windows=max_windows)
    for idx, sample in enumerate(samples):
        res = runner.process_sample_json(json.dumps(sample))
        if res is not None:
            feedback, latency_ms, should_publish = res
            if should_publish:
                if json_only:
                    print(feedback.model_dump_json(), flush=True)
                else:
                    print(
                        f"seq={feedback.seq:03d} | IF={feedback.anomaly.status} | "
                        f"q={feedback.predictions.quality_score} | "
                        f"reason={feedback.supervisory_team1.reason_code} | "
                        f"lat={latency_ms:.2f}ms",
                        flush=True,
                    )
        if interval_ms > 0 and idx + 1 < len(samples):
            time.sleep(interval_ms / 1000.0)
    return runner.latencies_ms


def run_ros2_mode(
    stream_filter: str,
    interval_ms: float,
    max_windows: int,
    publish_every_n: int,
    subscribe_only: bool,
    json_only: bool,
) -> List[float]:
    if not _RCLPY_AVAILABLE:
        print(
            "ERROR: rclpy is not available. Source /opt/ros/humble/setup.bash or use --mode local.",
            file=sys.stderr,
        )
        sys.exit(1)

    topics = load_ros2_topics()
    runner = Team3PipelineRunner(publish_every_n=publish_every_n)
    samples = [] if subscribe_only else expand_windows_to_samples(stream_filter=stream_filter, max_windows=max_windows)

    rclpy.init()
    node = Team3Ros2Node(
        runner=runner,
        samples=samples,
        topics=topics,
        interval_ms=interval_ms,
        subscribe_only=subscribe_only,
        json_only=json_only,
    )
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        latencies = list(runner.latencies_ms)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return latencies


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("auto", "ros2", "local"), default="auto")
    parser.add_argument("--filter", dest="stream_filter", choices=("live", "good", "bad"), default="live")
    parser.add_argument("--interval-ms", type=float, default=5.0)
    parser.add_argument("--max-windows", type=int, default=4)
    parser.add_argument("--publish-every-n", type=int, default=1, help="Publish throttle (default 1 = every tick)")
    parser.add_argument("--subscribe-only", action="store_true")
    parser.add_argument("--json-only", action="store_true")
    args = parser.parse_args()

    mode = args.mode
    if mode == "auto":
        mode = "ros2" if _RCLPY_AVAILABLE else "local"

    if mode == "ros2":
        run_ros2_mode(
            args.stream_filter,
            args.interval_ms,
            args.max_windows,
            args.publish_every_n,
            args.subscribe_only,
            args.json_only,
        )
    else:
        run_local_mode(
            args.stream_filter,
            args.interval_ms,
            args.max_windows,
            args.publish_every_n,
            args.json_only,
        )


if __name__ == "__main__":
    main()
