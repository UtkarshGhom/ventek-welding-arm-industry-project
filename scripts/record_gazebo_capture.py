#!/usr/bin/env python3
"""Record one live Gazebo Harmonic RGB-D capture for Team 5 perception.

Usage (from repository root, with ROS 2 Jazzy & ventek_ws sourced):
    PYTHONPATH=. python3 scripts/record_gazebo_capture.py \\
        --output data/raw/gazebo_captures \\
        --capture-id kuka_nominal_001
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.team5_vision.config import ObservationLimits
from src.team5_vision.observation import CaptureError
from src.team5_vision.sources.gazebo_recorder import (
    DEFAULT_CAMERA_INFO_TOPIC,
    DEFAULT_DEPTH_TOPIC,
    DEFAULT_GZ_POSE_TOPIC,
    DEFAULT_RGB_TOPIC,
    record_live_gazebo_capture,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Record a simulated RGB-D frame from Gazebo Harmonic in team5-capture/1 format."
    )
    parser.add_argument("--output", type=Path, required=True, help="Parent directory for captures.")
    parser.add_argument("--capture-id", required=True, help="Capture directory & ID.")
    parser.add_argument("--depth-topic", default=DEFAULT_DEPTH_TOPIC)
    parser.add_argument("--camera-info-topic", default=DEFAULT_CAMERA_INFO_TOPIC)
    parser.add_argument("--rgb-topic", default=DEFAULT_RGB_TOPIC)
    parser.add_argument("--no-rgb", action="store_true", help="Do not record sidecar RGB PNG.")
    parser.add_argument("--gz-pose-topic", default=DEFAULT_GZ_POSE_TOPIC)
    parser.add_argument(
        "--pose-source",
        choices=("gazebo_pose", "tf"),
        default="gazebo_pose",
        help="Use actual Gazebo physics link_6 pose (default) or strict TF lookup.",
    )
    parser.add_argument(
        "--raw-camera-info",
        action="store_true",
        help="Do not subtract 0.5 px from Gazebo's integer CameraInfo principal point.",
    )
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--min-coverage", type=float, default=0.5)
    parser.add_argument("--max-skew-ms", type=float, default=20.0)
    args = parser.parse_args(argv)

    limits = ObservationLimits(
        min_valid_coverage=args.min_coverage,
        max_transform_skew_ns=int(round(args.max_skew_ms * 1_000_000)),
    )
    try:
        capture_dir = record_live_gazebo_capture(
            args.output,
            capture_id=args.capture_id,
            depth_topic=args.depth_topic,
            camera_info_topic=args.camera_info_topic,
            rgb_topic=None if args.no_rgb else args.rgb_topic,
            gz_pose_topic=args.gz_pose_topic,
            pose_source=args.pose_source,
            timeout_s=args.timeout,
            apply_half_pixel_shift=not args.raw_camera_info,
            limits=limits,
        )
    except CaptureError as exc:
        print(f"CAPTURE REFUSED: {exc}", file=sys.stderr)
        return 1
    print(f"Recorded verified team5-capture/1 (UNVERIFIED simulation): {capture_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
