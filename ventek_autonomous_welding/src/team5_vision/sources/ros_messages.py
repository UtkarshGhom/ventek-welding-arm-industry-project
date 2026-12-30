"""Conversion of ROS camera messages into Team 5 observations.

Nothing here imports ROS: messages are read by attribute, so this module runs and is
tested offline. ``ros_live.py`` does the subscribing.

Every image is refused rather than repaired when its encoding, frame, clock or
calibration is not exactly understood. Results are always simulation data with
UNVERIFIED calibration.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from ..config import ObservationLimits
from ..observation import (
    CalibrationProvenance,
    CalibrationRecord,
    CalibrationStatus,
    CameraIntrinsics,
    CaptureError,
    CaptureTime,
    ClockDomain,
    DepthObservation,
    Frame,
    FrameConvention,
    ReasonCode,
    RigidTransform,
    SourceType,
)

# Optical axes (columns) in a REP 103 body frame: right = -Y, down = -Z, forward = +X.
BODY_FROM_OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


@dataclass(frozen=True)
class RosCameraConfig:
    """Names from launch/simulation.launch.py and the torch Xacro.

    Gazebo labels images ``<model>/<link>/<sensor>``. The link part depends on how it
    merges fixed joints, so only the sensor name is required to match. That label has
    body axes; poses are therefore always looked up for ``optical_frame``.
    """

    depth_topic: str = "/ventek/vision/camera/depth_image"
    info_topic: str = "/ventek/vision/camera/camera_info"
    image_topic: str = "/ventek/vision/camera/image"
    points_topic: str = "/ventek/vision/camera/points"
    sensor_name: str = "oak_d_lite_camera"
    body_frame: str = "camera_link"
    optical_frame: str = "camera_optical_frame"
    tf_world_frame: str = "world"
    max_sync_skew_ns: int = 5_000_000


def capture_time(stamp: Any) -> CaptureTime:
    """Simulation time of a message. A zero stamp means the publisher did not set it."""
    code = ReasonCode.INVALID_TIMESTAMP
    seconds, nanoseconds = stamp.sec, stamp.nanosec
    if seconds < 0 or not 0 <= nanoseconds < 1_000_000_000:
        raise CaptureError(code, f"stamp {seconds} s {nanoseconds} ns is malformed")
    if seconds == nanoseconds == 0:
        raise CaptureError(code, "message has no timestamp")
    return CaptureTime(ClockDomain.SIMULATION, int(seconds) * 1_000_000_000 + int(nanoseconds))


def _pixels(message: Any, dtype: str, channels: int = 1) -> np.ndarray:
    """Image data without row padding, in native byte order."""
    code = ReasonCode.INVALID_ARRAY
    kind = np.dtype(dtype).newbyteorder(">" if message.is_bigendian else "<")
    row = message.width * channels * kind.itemsize
    if message.width <= 0 or message.height <= 0 or message.step < row:
        raise CaptureError(code, "image size and row step are inconsistent")
    data = np.frombuffer(message.data, np.uint8)
    if data.size != message.step * message.height:
        raise CaptureError(
            code, f"{data.size} bytes received, {message.step * message.height} expected"
        )
    rows = data.reshape(message.height, message.step)[:, :row]
    image = np.frombuffer(rows.tobytes(), kind).astype(np.dtype(dtype))
    shape = (message.height, message.width) + ((channels,) if channels > 1 else ())
    return image.reshape(shape)


def decode_depth(message: Any) -> np.ndarray:
    """Depth in metres as float32. REP 118 allows metres (float) or millimetres (uint16)."""
    if message.encoding == "32FC1":
        return _pixels(message, "f4").astype("<f4")
    if message.encoding in ("16UC1", "mono16"):
        return (_pixels(message, "u2") * 0.001).astype("<f4")
    raise CaptureError(
        ReasonCode.UNSUPPORTED_UNITS, f"depth encoding {message.encoding!r} is not supported"
    )


def decode_rgb(message: Any) -> np.ndarray:
    """RGB image for people to look at; perception does not use it."""
    if message.encoding not in ("rgb8", "bgr8"):
        raise CaptureError(
            ReasonCode.INVALID_ARRAY, f"colour encoding {message.encoding!r} is not supported"
        )
    image = _pixels(message, "u1", 3)
    return image if message.encoding == "rgb8" else image[:, :, ::-1].copy()


def decode_points(message: Any) -> np.ndarray:
    """(height, width, 3) float32 XYZ of an organised PointCloud2, in its own axes."""
    code = ReasonCode.INVALID_POINT_CLOUD
    offsets = {f.name: f.offset for f in message.fields if f.datatype == 7}  # FLOAT32
    if not {"x", "y", "z"} <= offsets.keys():
        raise CaptureError(code, "cloud has no float32 x, y and z")
    data = np.frombuffer(message.data, np.uint8)
    if (
        data.size != message.row_step * message.height
        or message.row_step < message.width * message.point_step
        or max(offsets[a] for a in "xyz") + 4 > message.point_step
    ):
        raise CaptureError(code, "cloud size and steps are inconsistent")
    order = ">f4" if message.is_bigendian else "<f4"
    rows = data.reshape(message.height, message.row_step)[:, :message.width * message.point_step]
    cells = rows.reshape(message.height, message.width, message.point_step)
    axes = [
        np.frombuffer(cells[:, :, offsets[a]:offsets[a] + 4].tobytes(), order) for a in "xyz"
    ]
    return np.stack(axes, axis=-1).astype("<f4").reshape(message.height, message.width, 3)


def decode_intrinsics(message: Any) -> CameraIntrinsics:
    """Pinhole intrinsics of an undistorted, uncropped image, exactly as published."""

    def refuse(reason: str) -> None:
        raise CaptureError(ReasonCode.INVALID_INTRINSICS, reason)

    k = np.asarray(message.k, dtype=float).reshape(3, 3)
    d = np.asarray(message.d, dtype=float)
    p = np.asarray(message.p, dtype=float).reshape(3, 4)
    r = np.asarray(message.r, dtype=float).reshape(3, 3)
    if not (np.isfinite(k).all() and np.isfinite(d).all() and np.isfinite(p).all()):
        refuse("CameraInfo has non-finite values")
    if d.any():
        refuse(f"image is distorted ({message.distortion_model}); rectified depth is required")
    if message.binning_x > 1 or message.binning_y > 1:
        refuse("binned images are not supported")
    roi = message.roi
    full = (0, 0, 0, 0), (0, 0, message.width, message.height)
    if (roi.x_offset, roi.y_offset, roi.width, roi.height) not in full:
        refuse("cropped images are not supported")
    if k[0, 1] or k[1, 0] or not np.array_equal(k[2], [0, 0, 1]):
        refuse("K is not a pinhole matrix without skew")
    if r.any() and not np.allclose(r, np.eye(3), atol=1e-9):
        refuse("CameraInfo contains a rectifying rotation")
    # P is optional here, but a different P would mean that K is not this image's model.
    if p.any() and not np.allclose(p[:, :3], k, rtol=1e-3, atol=1e-3):
        refuse("P and K describe different cameras")
    width, height = int(message.width), int(message.height)
    return CameraIntrinsics(
        width, height, float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2]),
        CalibrationRecord(
            f"gazebo-camera-info-{width}x{height}", CalibrationStatus.UNVERIFIED,
            CalibrationProvenance.SIMULATION_MODEL,
        ),
    )


def check_image_frame(frame_id: str, config: RosCameraConfig) -> None:
    """Accept only the optical frame or a label of the expected Gazebo sensor."""
    if frame_id != config.optical_frame and frame_id.split("/")[-1] != config.sensor_name:
        raise CaptureError(
            ReasonCode.INVALID_FRAME,
            f"image frame {frame_id!r} is neither {config.optical_frame!r} nor a "
            f"'.../{config.sensor_name}' label",
        )


def transform_matrix(message: Any) -> np.ndarray:
    """4x4 parent_from_child of a TransformStamped."""
    t, q = message.transform.translation, message.transform.rotation
    quaternion = np.array([q.x, q.y, q.z, q.w], dtype=float)
    norm = np.linalg.norm(quaternion)
    if not abs(norm - 1) < 1e-3:  # also catches NaN
        raise CaptureError(ReasonCode.INVALID_TRANSFORM, f"quaternion norm is {norm}")
    x, y, z, w = quaternion / norm
    matrix = np.eye(4)
    matrix[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    matrix[:3, 3] = [t.x, t.y, t.z]
    return matrix


def check_optical_axes(body_from_optical: Any) -> None:
    """The TF tree must place the optical frame in the camera body with ROS axes."""
    matrix = transform_matrix(body_from_optical)
    if not np.allclose(matrix[:3, :3], BODY_FROM_OPTICAL, rtol=0, atol=1e-3) or not np.allclose(
        matrix[:3, 3], 0, atol=1e-6
    ):
        raise CaptureError(
            ReasonCode.INVALID_FRAME, "optical frame does not have +X right, +Y down, +Z forward"
        )


def decode_pose(
    message: Any, config: RosCameraConfig, limits: ObservationLimits
) -> RigidTransform:
    """Camera pose from TF. TF ``world`` is taken to be the contract's world frame.

    Both have the same origin in this repository (the part is at the same coordinates
    in the URDF and in the mock scene), but no document defines the mapping.
    """
    found = (message.header.frame_id, message.child_frame_id)
    if found != (config.tf_world_frame, config.optical_frame):
        raise CaptureError(ReasonCode.INVALID_FRAME, f"unexpected transform {found}")
    return RigidTransform(
        parent=Frame(limits.world_frame, FrameConvention.WORLD),
        child=Frame(config.optical_frame, FrameConvention.OPTICAL),
        parent_from_child=transform_matrix(message),
        time=capture_time(message.header.stamp),
        calibration=CalibrationRecord(
            f"gazebo-tf-{config.optical_frame}", CalibrationStatus.UNVERIFIED,
            CalibrationProvenance.SIMULATION_MODEL,
        ),
    )


@dataclass(frozen=True, eq=False)
class LiveFrame:
    """One observation, with the unmodified depth needed to store it."""

    observation: DepthObservation
    raw_depth_m: np.ndarray
    rgb: Optional[np.ndarray] = None
    points: Optional[np.ndarray] = None
    details: dict = field(default_factory=dict)


def build_observation(
    capture_id: str, depth: Any, info: Any, pose: Any,
    config: RosCameraConfig = RosCameraConfig(),
    limits: ObservationLimits = ObservationLimits(),
) -> tuple[DepthObservation, np.ndarray]:
    """Validated observation and raw depth from one matched set of messages."""
    time = capture_time(depth.header.stamp)
    skew = abs(time.ns_since(capture_time(info.header.stamp)))
    if skew > config.max_sync_skew_ns:
        raise CaptureError(
            ReasonCode.INVALID_TIMESTAMP, f"CameraInfo is {skew} ns away from the depth image"
        )
    check_image_frame(depth.header.frame_id, config)
    if info.header.frame_id != depth.header.frame_id:
        raise CaptureError(
            ReasonCode.INVALID_FRAME,
            f"CameraInfo is for {info.header.frame_id!r}, depth is {depth.header.frame_id!r}",
        )
    raw = decode_depth(depth)
    observation = DepthObservation(
        capture_id=capture_id, source_type=SourceType.SIMULATION, time=time,
        sensor_frame=Frame(config.optical_frame, FrameConvention.OPTICAL),
        intrinsics=decode_intrinsics(info),
        world_from_sensor=decode_pose(pose, config, limits),
        depth_m=raw, limits=limits,
    )
    return observation, raw


class MessageMatcher:
    """Groups messages of several streams by timestamp.

    ``add`` returns the matched set once every required stream has a message within
    the tolerance of the newest key message, otherwise None. If time runs backwards,
    the simulation was reset and all waiting messages are dropped.
    """

    def __init__(self, key: str, required: tuple, tolerance_ns: int, depth: int = 10):
        self._key, self._required, self._tolerance = key, tuple(required), tolerance_ns
        self._waiting = {name: deque(maxlen=depth) for name in (key, *required)}
        self._latest: dict = {}
        self.resets = 0

    def add(self, name: str, message: Any) -> Optional[dict]:
        stamp = capture_time(message.header.stamp).stamp_ns
        queue = self._waiting[name]
        if stamp < self._latest.get(name, 0):
            self.resets += 1
            self._latest.clear()
            for other in self._waiting.values():
                other.clear()
        self._latest[name] = stamp
        queue.append((stamp, message))
        for key_stamp, key_message in reversed(self._waiting[self._key]):
            match = {self._key: key_message}
            for other in self._required:
                near = min(
                    self._waiting[other], key=lambda item: abs(item[0] - key_stamp), default=None
                )
                if near is not None and abs(near[0] - key_stamp) <= self._tolerance:
                    match[other] = near[1]
            if len(match) == 1 + len(self._required):
                for waiting in self._waiting.values():
                    while waiting and waiting[0][0] <= key_stamp:
                        waiting.popleft()
                return match
        return None
