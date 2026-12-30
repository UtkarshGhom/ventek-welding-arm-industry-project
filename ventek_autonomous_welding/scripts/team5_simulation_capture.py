#!/usr/bin/env python3
"""Check the running Gazebo camera and record captures from it. Needs ROS 2.

With ROS 2 sourced, the simulation running, and the project root as the current directory:

    PYTHONPATH=.:$PYTHONPATH python3 scripts/team5_simulation_capture.py check  --output <dir>
    PYTHONPATH=.:$PYTHONPATH python3 scripts/team5_simulation_capture.py record --output <dir> --count 5

``check`` writes environment.json: versions, topics, message details, rates and TF.
``record`` writes team5-capture/1 directories plus session.json and gazebo_poses.txt.
Neither publishes anything. Exit code 0 means every required interface or capture worked.
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import rclpy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from tf2_msgs.msg import TFMessage

from src.team5_vision.capture_writer import write_capture
from src.team5_vision.observation import CaptureError
from src.team5_vision.sources.ros_live import RosCaptureSource
from src.team5_vision.sources.ros_messages import RosCameraConfig

CONFIG = RosCameraConfig()
STREAMS = {  # topic: (type, required)
    CONFIG.depth_topic: (Image, True),
    CONFIG.info_topic: (CameraInfo, True),
    CONFIG.image_topic: (Image, True),
    CONFIG.points_topic: (PointCloud2, False),
    "/clock": (Clock, True),
    "/tf": (TFMessage, True),
    "/tf_static": (TFMessage, True),
}
GAZEBO_POSES = "/world/welding_cell/dynamic_pose/info"


def command(*words, timeout=15):
    """Output of a diagnostic command, or None if it is missing or fails."""
    if shutil.which(words[0]) is None:
        return None
    try:
        done = subprocess.run(words, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def describe(message):
    """Header, layout and calibration of a message, without its pixel data."""
    found = {}
    if hasattr(message, "header"):
        found = {"frame_id": message.header.frame_id, "stamp_s": seconds(message.header.stamp)}
    for name in ("height", "width", "encoding", "is_bigendian", "step", "point_step", "row_step",
                 "distortion_model", "binning_x", "binning_y"):
        if hasattr(message, name):
            found[name] = getattr(message, name)
    for name in ("k", "d", "p", "r"):
        if hasattr(message, name):
            found[name] = [float(x) for x in getattr(message, name)]
    if hasattr(message, "fields"):
        found["fields"] = [[f.name, f.offset, f.datatype] for f in message.fields]
    if hasattr(message, "transforms"):
        found["transforms"] = [
            [t.header.frame_id, t.child_frame_id, seconds(t.header.stamp)]
            for t in message.transforms
        ]
    return found


def listen(topic, kind, duration):
    """Listen to one topic alone, so that a large stream cannot slow another down."""
    node = rclpy.create_node("team5_check")
    first, arrivals, stamps = [], [], []

    def receive(message):
        arrivals.append(time.monotonic())
        if not first:
            first.append(message)
        if hasattr(message, "header"):
            stamps.append(seconds(message.header.stamp))
        elif hasattr(message, "clock"):
            stamps.append(seconds(message.clock))

    qos = rclpy.qos.QoSProfile(depth=10)
    if topic == "/tf_static":
        qos.durability = rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL
    node.create_subscription(kind, topic, receive, qos)
    end = time.monotonic() + duration
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    publishers = [
        [p.node_name, p.topic_type, str(p.qos_profile.reliability)]
        for p in node.get_publishers_info_by_topic(topic)
    ]
    node.destroy_node()

    def rate(values):
        span = values[-1] - values[0] if len(values) > 1 else 0
        return round((len(values) - 1) / span, 2) if span > 0 else None

    return {
        "publishers": publishers, "messages": len(arrivals),
        "rate_wall_hz": rate(arrivals), "rate_sim_hz": rate(stamps),
        "first": describe(first[0]) if first else None,
    }


def check(arguments):
    report = {
        "recorded_at": datetime.now().astimezone().isoformat(),
        "ros_distro": os.environ.get("ROS_DISTRO"),
        "python": platform.python_version(), "platform": platform.platform(),
        "gazebo": command("gz", "sim", "--versions"),
        "gazebo_topics": (command("gz", "topic", "-l") or "").splitlines(),
        "topics": {},
    }
    failed = []
    for topic, (kind, required) in STREAMS.items():
        found = report["topics"][topic] = listen(topic, kind, arguments.seconds)
        works = found["messages"] > 0
        if required and not works:
            failed.append(topic)
        state = "OK" if works else "MISSING" if required else "absent (optional)"
        print(f"{state:18}{topic:38}{found['messages']:6} messages, "
              f"{found['rate_wall_hz']} Hz wall, {found['rate_sim_hz']} Hz sim")
    source = RosCaptureSource(timeout_s=arguments.timeout)
    try:
        frame = source.capture_frame("check")
        report["capture"] = frame.details
        print(f"OK                usable frame, {frame.observation.quality.coverage:.0%} "
              f"valid depth, image frame {frame.details['image_frame_id']!r}")
    except CaptureError as error:
        failed.append("capture")
        report["capture"] = {"refused": error.code.value, "message": str(error)}
        print(f"REFUSED           {error}")
    finally:
        report["tf_frames"] = source.tf_buffer.all_frames_as_yaml()
        source.close()
    report["failed"] = failed
    write_json(arguments.output / "environment.json", report)
    print(f"{'FAILED: ' + ', '.join(failed) if failed else 'All required interfaces work.'}\n"
          f"Details: {arguments.output / 'environment.json'}")
    return not failed


def record(arguments):
    source = RosCaptureSource(with_points=not arguments.no_points, timeout_s=arguments.timeout)
    captures, refused, moved, previous = [], [], [], None
    # Gazebo's own link poses show whether TF, which carries commands, is truthful.
    poses = command("gz", "topic", "-e", "-n", "1", "-t", GAZEBO_POSES)
    if poses:
        (arguments.output / "gazebo_poses.txt").write_text(poses + "\n", encoding="utf-8")
    else:
        print(f"warning: no Gazebo poses on {GAZEBO_POSES}")
    begun = time.monotonic()
    try:
        for number in range(1, arguments.count + 1):
            name = f"{arguments.name}_{number:03d}"
            try:
                frame = source.capture_frame(name)
            except CaptureError as error:
                refused.append({"capture": name, "code": error.code.value, "message": str(error)})
                print(f"REFUSED  {name}: {error}")
                continue
            extras = {
                key: value for key, value in (("rgb", frame.rgb), ("points", frame.points))
                if value is not None
            }
            write_capture(
                frame.observation, frame.raw_depth_m, arguments.output, extras, frame.details
            )
            captures.append({"capture": name, "arrived_s": time.monotonic() - begun,
                             "stamp_ns": frame.observation.time.stamp_ns, **frame.details})
            depth = frame.observation.depth_m
            if previous is not None:
                moved.append(float(np.nanmedian(np.abs(depth - previous)) * 1000))
            previous = depth
            print(f"RECORDED {name}: {frame.observation.quality.coverage:.0%} valid depth, "
                  f"latency {frame.details['latency_sim_ms']:.0f} ms (sim)")
    finally:
        received = dict(source.received)
        source.close()
    if moved and max(moved) > 1.0:
        print(f"warning: depth changed by {max(moved):.1f} mm between captures; "
              "the arm may still be moving. Wait and record again.")
    write_json(arguments.output / "session.json", {
        "recorded_at": datetime.now().astimezone().isoformat(),
        "workpiece": arguments.workpiece, "captures": captures, "refused": refused,
        "median_depth_change_mm": moved, "messages_received": received,
    })
    print(f"{len(captures)} recorded, {len(refused)} refused in {arguments.output}")
    return bool(captures) and not refused


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="action", required=True)
    checking = commands.add_parser("check", help="list and measure the interfaces")
    checking.add_argument("--seconds", type=float, default=4.0, help="listening time per topic")
    recording = commands.add_parser("record", help="record captures")
    recording.add_argument("--count", type=int, default=5)
    recording.add_argument("--name", default="gazebo")
    recording.add_argument("--workpiece", choices=("t_joint", "nominal"), default="t_joint",
                           help="what was launched; written down for the evaluation only")
    recording.add_argument("--no-points", action="store_true", help="skip Gazebo's point cloud")
    for sub in (checking, recording):
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--timeout", type=float, default=15.0, help="seconds to wait per frame")
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    try:
        success = (check if arguments.action == "check" else record)(arguments)
    finally:
        rclpy.shutdown()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
