"""Phase 2 ROS 2 node with separate geometry synchronisation."""

import argparse
import importlib
import json
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.team3_multimodal.phase2_runner import Phase2PipelineRunner
from src.team3_multimodal.geometry_sync import GeometrySynchronizer

try:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String

    RCLPY_AVAILABLE = True
except ImportError:
    rclpy = None
    Node = object
    String = None
    RCLPY_AVAILABLE = False


MOCK_GEOMETRY_TOPIC = "/ventek/mock/weld_geometry"


def load_ros2_topics():
    config_path = REPO_ROOT / "config" / "ros2_topics.yaml"

    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    topics = config["topics"]

    return {
        "input": topics["sensors_welding_signal"],
        "output": topics["analytics_quality_score"],
        "alert": topics["analytics_anomaly_alert"],
    }


def check_string_fallback(topics):
    """Ensure configured custom message types are not installed."""
    for role, config in topics.items():
        msg_type = config["msg_type"]
        parts = msg_type.split("/")

        if len(parts) != 3:
            raise RuntimeError(
                f"Invalid ROS message type for {role}: {msg_type}"
            )

        package, submodule, class_name = parts

        try:
            module = importlib.import_module(
                f"{package}.{submodule}"
            )
            getattr(module, class_name)
        except (ImportError, AttributeError):
            continue

        raise RuntimeError(
            f"{msg_type} is installed, but this node currently supports "
            "only the std_msgs/msg/String JSON fallback."
        )


if RCLPY_AVAILABLE:

    class Phase2Ros2Node(Node):
        """Synchronise telemetry and geometry before inference."""

        def __init__(
            self,
            runner,
            topics,
            geometry_topic,
            geometry_source,
        ):
            super().__init__("team3_phase2_predictive_intelligence")

            self.runner = runner
            self.topics = topics
            self.geometry_source = geometry_source
            self.synchronizer = GeometrySynchronizer()
            self.telemetry_received = 0
            self.geometry_received = 0
            self.matched_samples = 0

            check_string_fallback(topics)

            input_topic = topics["input"]["name"]
            output_topic = topics["output"]["name"]
            alert_topic = topics["alert"]["name"]

            self.quality_publisher = self.create_publisher(
                String, output_topic, 10
            )

            self.alert_publisher = self.create_publisher(
                String, alert_topic, 10
            )

            self.telemetry_subscription = self.create_subscription(
                String,
                input_topic,
                self.on_telemetry,
                500,
            )

            self.geometry_subscription = self.create_subscription(
                String,
                geometry_topic,
                self.on_geometry,
                500,
            )


            self.get_logger().info(
                f"Telemetry subscription: {input_topic}"
            )
            self.get_logger().info(
                f"Geometry subscription: {geometry_topic} "
                f"(source={geometry_source})"
            )
            self.get_logger().info(
                f"Quality output: {output_topic}"
            )
            self.get_logger().info(
                f"Anomaly output: {alert_topic}"
            )

        def on_telemetry(self, msg):
            """Receive Team 2 telemetry without modifying its schema."""
            try:
                payload = json.loads(msg.data)
                if not isinstance(payload, dict):
                    raise ValueError("Expected a JSON object")
            except (json.JSONDecodeError, ValueError) as exc:
                self.get_logger().error(
                    f"Invalid telemetry JSON: {exc}"
                )
                return

            self.telemetry_received += 1
            merged = self.synchronizer.add_telemetry(payload)

            if merged is not None:
                self.matched_samples += 1
                self.process_matched_sample(merged)

        def on_geometry(self, msg):
            """Receive geometry from the selected geometry source."""
            try:
                payload = json.loads(msg.data)
                if not isinstance(payload, dict):
                    raise ValueError("Expected a JSON object")
            except (json.JSONDecodeError, ValueError) as exc:
                self.get_logger().error(
                    f"Invalid geometry JSON: {exc}"
                )
                return

            actual_source = payload.get("source")

            if actual_source != self.geometry_source:
                self.get_logger().warning(
                    f"Ignoring geometry source {actual_source!r}; "
                    f"expected {self.geometry_source!r}"
                )
                return

            self.geometry_received += 1
            merged = self.synchronizer.add_geometry(payload)

            if merged is not None:
                self.matched_samples += 1
                self.process_matched_sample(merged)

        def process_matched_sample(self, payload):
            """Run inference only after an exact telemetry/geometry match."""
            raw_json = json.dumps(payload)

            result = self.runner.process_sample_json(raw_json)

            if result is None:
                return

            prediction, latency_ms, should_publish = result

            action_hint = prediction.get("action_hint")
            if action_hint in ("HOLD_AND_MONITOR", "SAFE_STOP_REVIEW"):
                self.get_logger().warning(
                    f"Phase 2 safety action: {action_hint} "
                    f"(effective_class={prediction.get('effective_class')}, "
                    f"consecutive_low_conf_windows="
                    f"{prediction.get('consecutive_low_conf_windows')})"
                )

            if not should_publish:
                return

            timestamp = payload.get("timestamp")
            seq = payload.get("seq")

            quality_data = {
                "schema_version": "0.1",
                "producer": "team3_phase2",
                "timestamp": timestamp,
                "seq": seq,
                "valid": True,
                "prediction": prediction,
                "latency_ms": latency_ms,
                "model_source": prediction.get("model_source"),
                "geometry_source": payload.get("geometry_source"),
            }

            quality_msg = String()
            quality_msg.data = json.dumps(quality_data)
            self.quality_publisher.publish(quality_msg)

            if prediction.get("is_anomaly", False):
                alert_data = {
                    "schema_version": "0.1",
                    "producer": "team3_phase2",
                    "timestamp": timestamp,
                    "seq": seq,
                    "is_anomaly": True,
                    "anomaly_score": prediction.get("anomaly_score"),
                    "threshold": prediction.get("anomaly_threshold"),
                    "anomaly_threshold": prediction.get("anomaly_threshold"),
                    "defect_class": prediction.get("defect_class"),
                    "confidence": prediction.get("confidence"),
                    "action_hint": prediction.get("action_hint"),
                    "effective_class": prediction.get("effective_class"),
                    "low_confidence": prediction.get("low_confidence"),
                    "confidence_threshold": prediction.get(
                        "confidence_threshold"
                    ),
                    "consecutive_low_conf_windows": prediction.get(
                        "consecutive_low_conf_windows"
                    ),
                    "model_source": prediction.get("model_source"),
                    "geometry_source": payload.get("geometry_source"),
                }

                alert_msg = String()
                alert_msg.data = json.dumps(alert_data)
                self.alert_publisher.publish(alert_msg)

            self.get_logger().info(
                f"Window {self.runner.window_count}: "
                f"seq={seq}, "
                f"defect={prediction.get('defect_class')}, "
                f"anomaly={prediction.get('is_anomaly')}, "
                f"geometry={self.geometry_source}, "
                f"latency={latency_ms:.2f} ms"
            )


def main():
    parser = argparse.ArgumentParser(
        description="VENTEK Team 3 Phase 2 ROS 2 inference node"
    )

    parser.add_argument(
        "--publish-every-n",
        type=int,
        default=1,
        help="Publish every N completed windows",
    )

    parser.add_argument(
        "--geometry-source",
        choices=["mock", "live"],
        default="mock",
        help="Geometry data source (default: mock)",
    )

    parser.add_argument(
        "--geometry-topic",
        default=None,
        help="Geometry topic override; required for live source",
    )

    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.70,
        help="Minimum Stage 2 confidence for compensation actions",
    )

    parser.add_argument(
        "--low-conf-escalate-windows",
        type=int,
        default=3,
        help="Consecutive low-confidence anomaly windows before safe stop",
    )

    args = parser.parse_args()

    if args.publish_every_n < 1:
        parser.error("--publish-every-n must be >= 1")
    if not 0.0 <= args.confidence_threshold <= 1.0:
        parser.error("--confidence-threshold must be between 0 and 1")
    if args.low_conf_escalate_windows < 1:
        parser.error("--low-conf-escalate-windows must be >= 1")

    if args.geometry_source == "live" and not args.geometry_topic:
        parser.error(
            "--geometry-topic must be provided when "
            "--geometry-source is live"
        )

    geometry_topic = (
        args.geometry_topic
        or MOCK_GEOMETRY_TOPIC
    )

    if not RCLPY_AVAILABLE:
        print(
            "ERROR: ROS 2 is unavailable. "
            "Source /opt/ros/humble/setup.bash first.",
            file=sys.stderr,
        )
        return 1

    topics = load_ros2_topics()
    check_string_fallback(topics)

    from src.team3_multimodal.phase2_pipeline import Phase2InferencePipeline

    pipeline = Phase2InferencePipeline(
        confidence_threshold=args.confidence_threshold,
        low_conf_escalate_windows=args.low_conf_escalate_windows,
    )
    runner = Phase2PipelineRunner(
        pipeline=pipeline,
        publish_every_n=args.publish_every_n
    )

    rclpy.init()

    node = Phase2Ros2Node(
        runner,
        topics,
        geometry_topic,
        args.geometry_source,
    )

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    finally:
        node.get_logger().info("========== ROS 2 MESSAGE SUMMARY ==========")
        node.get_logger().info(
            f"Telemetry messages received: {node.telemetry_received}"
        )
        node.get_logger().info(
            f"Geometry messages received: {node.geometry_received}"
        )
        node.get_logger().info(
            f"Matched telemetry/geometry samples: {node.matched_samples}"
        )
        node.get_logger().info(
            f"Inference windows completed: {runner.window_count}"
        )
        node.get_logger().info("===========================================")

        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
