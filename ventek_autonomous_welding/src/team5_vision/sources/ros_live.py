"""Live capture from the Gazebo camera. This is the only Team 5 module that needs ROS 2.

It only subscribes. It publishes nothing and cannot move the robot.
"""

from __future__ import annotations

import time as _clock
from typing import Optional

import rclpy
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from tf2_ros import Buffer, TransformException, TransformListener

from ..config import ObservationLimits
from ..observation import CaptureError, DepthObservation, ReasonCode
from .base import CaptureSource
from .ros_messages import (
    LiveFrame,
    MessageMatcher,
    RosCameraConfig,
    build_observation,
    check_optical_axes,
    decode_points,
    decode_rgb,
)


class RosCaptureSource(CaptureSource):
    """Matched depth, CameraInfo, RGB and pose from a running simulation.

    ``rclpy.init`` must have been called. ``with_points`` also records Gazebo's own
    point cloud, an independent check of the reconstruction; it is large and slow.
    """

    def __init__(
        self, config: RosCameraConfig = RosCameraConfig(),
        limits: ObservationLimits = ObservationLimits(),
        with_rgb: bool = True, with_points: bool = False, timeout_s: float = 15.0,
    ):
        self.config, self.limits, self.timeout_s = config, limits, timeout_s
        self.node = rclpy.create_node(
            "team5_capture", parameter_overrides=[Parameter("use_sim_time", value=True)]
        )
        self.tf_buffer = Buffer(node=self.node)
        self._listener = TransformListener(self.tf_buffer, self.node)
        streams = {"depth": (Image, config.depth_topic), "info": (CameraInfo, config.info_topic)}
        if with_rgb:
            streams["rgb"] = (Image, config.image_topic)
        if with_points:
            streams["points"] = (PointCloud2, config.points_topic)
        required = tuple(name for name in streams if name != "depth")
        self._matcher = MessageMatcher("depth", required, config.max_sync_skew_ns)
        self._pending: Optional[tuple] = None
        self._bad_message: Optional[CaptureError] = None
        self._count = 0
        self.received = {name: 0 for name in streams}
        # Reliable, like ros_gz_bridge and scripts/view_depth_feed.py.
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self._subscriptions = [
            self.node.create_subscription(
                kind, topic, lambda message, name=name: self._receive(name, message), qos
            )
            for name, (kind, topic) in streams.items()
        ]

    def close(self) -> None:
        self.node.destroy_node()

    def _receive(self, name: str, message) -> None:
        self.received[name] += 1
        try:
            match = self._matcher.add(name, message)
        except CaptureError as error:
            self._bad_message = error
            return
        if match is not None:
            now = self.node.get_clock().now().nanoseconds
            self._pending = (match, now, _clock.monotonic())

    def capture(self) -> DepthObservation:
        return self.capture_frame().observation

    def capture_frame(self, capture_id: Optional[str] = None) -> LiveFrame:
        """Next matched frame for which TF has a pose at the image time."""
        self._pending = self._bad_message = None
        deadline = _clock.monotonic() + self.timeout_s
        waiting, tf_error = None, None
        while _clock.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.05)
            # Keep one frame while its pose is still on the way; TF arrives later.
            if waiting is None or _clock.monotonic() - waiting[2] > 1.0:
                waiting, self._pending = self._pending or waiting, None
            if waiting is None:
                continue
            stamp = Time.from_msg(waiting[0]["depth"].header.stamp)
            try:
                pose = self.tf_buffer.lookup_transform(
                    self.config.tf_world_frame, self.config.optical_frame, stamp
                )
                axes = self.tf_buffer.lookup_transform(
                    self.config.body_frame, self.config.optical_frame, stamp
                )
            except TransformException as error:
                tf_error = error
                continue
            check_optical_axes(axes)
            return self._frame(capture_id, *waiting, pose)
        if waiting is not None:
            raise CaptureError(
                ReasonCode.MISSING_TRANSFORM,
                f"no pose of {self.config.optical_frame} at the image time: {tf_error}. If the "
                "TF times look like the wall clock, joint states are not using sim time",
            )
        if self._bad_message is not None:
            raise self._bad_message
        raise CaptureError(
            ReasonCode.NO_SENSOR_DATA,
            f"no matched camera messages in {self.timeout_s} s; received {self.received}",
        )

    def _frame(self, capture_id, match, now_ns, arrived, pose) -> LiveFrame:
        depth, info = match["depth"], match["info"]
        if capture_id is None:
            self._count += 1
            capture_id = f"gazebo_{self._count:04d}"
        observation, raw = build_observation(
            capture_id, depth, info, pose, self.config, self.limits
        )
        stamp = observation.time.stamp_ns
        details = {
            "topics": {k: getattr(self.config, f"{k}_topic") for k in ("depth", "info", "image")},
            "image_frame_id": depth.header.frame_id,
            "depth_encoding": depth.encoding,
            "distortion_model": info.distortion_model,
            "tf": [pose.header.frame_id, pose.child_frame_id],
            # Age when the last message of the set arrived, on the simulation clock.
            "latency_sim_ms": (now_ns - stamp) / 1e6,
            "wait_for_pose_wall_ms": (_clock.monotonic() - arrived) * 1e3,
            "quality": {**vars(observation.quality), "coverage": observation.quality.coverage},
        }
        points = None
        if "points" in match:
            points = decode_points(match["points"])
            details["points_frame_id"] = match["points"].header.frame_id
        rgb = decode_rgb(match["rgb"]) if "rgb" in match else None
        return LiveFrame(observation, raw, rgb, points, details)
