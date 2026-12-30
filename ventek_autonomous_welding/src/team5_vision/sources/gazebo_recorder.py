"""Gazebo Harmonic RGB-D capture recorder compatible with ``team5-capture/1``.

Turns synchronized live Gazebo/ROS 2 sensor data into an immutable capture
directory readable by :class:`ReplayCaptureSource`.

Safety & contract invariants
----------------------------
- Every recorded capture has ``source_type = "simulation"``,
  ``calibration.status = "UNVERIFIED"``, and
  ``calibration.provenance = "simulation_model"``. Simulated data is never
  promoted to ``VERIFIED`` or ``PHYSICAL_MEASUREMENT``.
- Depth must be ``32FC1`` (little-endian float32) in metres along the optical
  +Z axis. ``-inf`` / ``+inf`` / non-positive values are preserved as NaN in
  the saved ``depth.npy`` or validated as-is by :class:`DepthObservation`.
- Placeholder intrinsics from ``config/camera_config.yaml`` are never read.
- Two pose sources are supported:
  - ``"gazebo_pose"`` (default for the KUKA cell): reads the actual simulated
    ``link_6`` pose from Gazebo's ``/world/<world>/pose/info`` (simulation
    clock) and composes it with the static ``link_6 -> camera_optical_frame``
    transform from ``/tf_static``. This avoids the gravity-sag bias in
    commanded ``/joint_states`` and the wall-clock timestamp mismatch caused
    by ``joint_state_publisher_gui`` lacking ``use_sim_time:=true``.
  - ``"tf"``: performs a strict ``tf2_ros`` lookup at the depth header's
    simulation timestamp and refuses stale or mismatched-clock transforms.
- Never falls back to mock or default geometry on failure; raises
  :class:`CaptureError`.

ROS 2 (``rclpy``, ``tf2_ros``, ``sensor_msgs``) is imported lazily inside the
live capture helper so that all manifest, validation, pose-parsing, and
round-trip tests run without ROS.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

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
from .replay import MANIFEST_NAME, MANIFEST_VERSION, ReplayCaptureSource, manifest_digest

DEFAULT_DEPTH_TOPIC = "/ventek/vision/camera/depth_image"
DEFAULT_CAMERA_INFO_TOPIC = "/ventek/vision/camera/camera_info"
DEFAULT_RGB_TOPIC = "/ventek/vision/camera/image"
DEFAULT_GZ_POSE_TOPIC = "/world/welding_cell/pose/info"
DEFAULT_OPTICAL_FRAME = "camera_optical_frame"
DEFAULT_LINK_FRAME = "link_6"
DEFAULT_GZ_WORLD_FRAME = "world"

_SAFE_CAPTURE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*", re.ASCII)


@dataclass(frozen=True)
class RawCameraInfo:
    """Plain-Python subset of ``sensor_msgs/msg/CameraInfo``."""

    width: int
    height: int
    distortion_model: str
    d: tuple[float, ...]
    k: tuple[float, ...]  # row-major 3x3
    frame_id: str
    stamp_ns: int


@dataclass(frozen=True)
class RawDepthFrame:
    """Plain-Python subset of ``sensor_msgs/msg/Image`` for depth."""

    width: int
    height: int
    encoding: str
    step: int
    is_bigendian: bool
    depth_m: np.ndarray
    frame_id: str
    stamp_ns: int


@dataclass(frozen=True)
class PoseSample:
    """Pose of a named Gazebo entity/link with simulation timestamp."""

    name: str
    matrix: np.ndarray  # 4x4 parent_from_child
    stamp_ns: int


def stamp_to_ns(sec: int, nanosec: int) -> int:
    if sec < 0 or nanosec < 0 or nanosec >= 1_000_000_000:
        raise CaptureError(
            ReasonCode.INVALID_TIMESTAMP,
            f"invalid ROS stamp sec={sec}, nanosec={nanosec}",
        )
    return int(sec) * 1_000_000_000 + int(nanosec)


def quat_xyzw_to_matrix(
    qx: float, qy: float, qz: float, qw: float, tx: float, ty: float, tz: float
) -> np.ndarray:
    """Convert quaternion (x, y, z, w) and translation (m) to a 4x4 SE(3) matrix."""
    vals = [qx, qy, qz, qw, tx, ty, tz]
    if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in vals):
        raise CaptureError(ReasonCode.INVALID_TRANSFORM, "non-finite pose component")
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm <= 1e-9 or abs(norm - 1.0) > 1e-3:
        raise CaptureError(
            ReasonCode.INVALID_TRANSFORM, f"quaternion is not unit length (norm={norm:.6f})"
        )
    x, y, z, w = qx / norm, qy / norm, qz / norm, qw / norm
    mat = np.eye(4, dtype=np.float64)
    mat[0, 0] = 1.0 - 2.0 * (y * y + z * z)
    mat[0, 1] = 2.0 * (x * y - z * w)
    mat[0, 2] = 2.0 * (x * z + y * w)
    mat[1, 0] = 2.0 * (x * y + z * w)
    mat[1, 1] = 1.0 - 2.0 * (x * x + z * z)
    mat[1, 2] = 2.0 * (y * z - x * w)
    mat[2, 0] = 2.0 * (x * z - y * w)
    mat[2, 1] = 2.0 * (y * z + x * w)
    mat[2, 2] = 1.0 - 2.0 * (x * x + y * y)
    mat[:3, 3] = [float(tx), float(ty), float(tz)]
    return mat


def intrinsics_from_camera_info(
    info: RawCameraInfo,
    *,
    apply_half_pixel_shift: bool = True,
    calibration_id: Optional[str] = None,
) -> CameraIntrinsics:
    """Validate and convert ``CameraInfo`` to Team 5 ``CameraIntrinsics``.

    Gazebo Harmonic's ``rgbd_camera`` emits ``cx = width / 2, cy = height / 2``
    in ``CameraInfo``, while its ``PointCloud2`` places pixel centres at
    ``(u + 0.5, v + 0.5)`` (verified against live Gazebo ``PointCloud2`` with
    0.000000 m residual). Subtracting ``0.5`` converts ``cx, cy`` into Team 5's
    integer-pixel-centre convention.
    """
    if len(info.k) != 9:
        raise CaptureError(
            ReasonCode.INVALID_INTRINSICS, f"CameraInfo.k must have 9 entries, got {len(info.k)}"
        )
    if any(abs(float(coeff)) > 1e-9 for coeff in info.d):
        raise CaptureError(
            ReasonCode.INVALID_INTRINSICS,
            f"non-zero distortion coefficients {list(info.d)} require rectification first",
        )
    fx = float(info.k[0])
    fy = float(info.k[4])
    cx = float(info.k[2])
    cy = float(info.k[5])
    skew = float(info.k[1])
    if abs(skew) > 1e-9:
        raise CaptureError(ReasonCode.INVALID_INTRINSICS, f"non-zero skew {skew} unsupported")
    if apply_half_pixel_shift and cx == info.width / 2.0 and cy == info.height / 2.0:
        cx -= 0.5
        cy -= 0.5
        suffix = "halfpixel-adjusted"
    else:
        suffix = "raw"
    cal_id = calibration_id or f"gazebo-rgbd-{info.width}x{info.height}-{suffix}"
    calibration = CalibrationRecord(
        calibration_id=cal_id,
        status=CalibrationStatus.UNVERIFIED,
        provenance=CalibrationProvenance.SIMULATION_MODEL,
    )
    return CameraIntrinsics(
        width=int(info.width),
        height=int(info.height),
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        calibration=calibration,
    )


def validate_depth_frame(frame: RawDepthFrame, intrinsics: CameraIntrinsics) -> np.ndarray:
    """Validate encoding, endianness, dimensions, and return little-endian float32."""
    if frame.encoding != "32FC1":
        raise CaptureError(
            ReasonCode.UNSUPPORTED_UNITS,
            f"expected depth encoding '32FC1' (metres), got {frame.encoding!r}",
        )
    if frame.is_bigendian:
        raise CaptureError(
            ReasonCode.INVALID_ARRAY, "big-endian depth images are not supported"
        )
    if frame.height != intrinsics.height or frame.width != intrinsics.width:
        raise CaptureError(
            ReasonCode.INVALID_INTRINSICS,
            f"depth size {(frame.height, frame.width)} != CameraInfo {(intrinsics.height, intrinsics.width)}",
        )
    expected_step = frame.width * 4
    if frame.step != expected_step:
        raise CaptureError(
            ReasonCode.INVALID_ARRAY, f"unexpected row step {frame.step}, expected {expected_step}"
        )
    arr = np.asarray(frame.depth_m, dtype="<f4")
    if arr.shape != (frame.height, frame.width):
        raise CaptureError(ReasonCode.INVALID_ARRAY, f"unexpected depth array shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype="<f4")


def _parse_proto_scalar(block: str, key: str, default: float = 0.0) -> float:
    match = re.search(rf"\b{key}:\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)", block)
    return float(match.group(1)) if match else default


def _parse_proto_int(block: str, key: str, default: int = 0) -> int:
    match = re.search(rf"\b{key}:\s*(\d+)", block)
    return int(match.group(1)) if match else default


def parse_gz_pose_info(text: str, entity_name: str) -> PoseSample:
    """Parse one ``gz.msgs.Pose_V`` text message from ``gz topic -e`` for ``entity_name``."""
    header_match = re.search(r"header\s*\{\s*stamp\s*\{([^}]*)\}\s*\}", text)
    if header_match is None:
        raise CaptureError(
            ReasonCode.INVALID_TIMESTAMP, "Gazebo pose/info message missing header stamp"
        )
    stamp_block = header_match.group(1)
    stamp_ns = stamp_to_ns(_parse_proto_int(stamp_block, "sec"), _parse_proto_int(stamp_block, "nsec"))

    # Scan each pose block individually so we never match across adjacent poses.
    pos_block, ori_block = None, None
    for block in text.split("pose {")[1:]:
        if re.search(rf'^\s*name:\s*"{re.escape(entity_name)}"\s*$', block, re.M):
            pm = re.search(r"position\s*\{([^}]*)\}", block)
            om = re.search(r"orientation\s*\{([^}]*)\}", block)
            pos_block = pm.group(1) if pm else ""
            ori_block = om.group(1) if om else ""
            break
    if pos_block is None or ori_block is None:
        raise CaptureError(
            ReasonCode.MISSING_TRANSFORM,
            f"entity {entity_name!r} not found in Gazebo pose/info",
        )
    matrix = quat_xyzw_to_matrix(
        _parse_proto_scalar(ori_block, "x"),
        _parse_proto_scalar(ori_block, "y"),
        _parse_proto_scalar(ori_block, "z"),
        _parse_proto_scalar(ori_block, "w", default=1.0),
        _parse_proto_scalar(pos_block, "x"),
        _parse_proto_scalar(pos_block, "y"),
        _parse_proto_scalar(pos_block, "z"),
    )
    return PoseSample(name=entity_name, matrix=matrix, stamp_ns=stamp_ns)


def build_capture_manifest(
    *,
    capture_id: str,
    depth_bytes: bytes,
    depth_shape: tuple[int, int],
    capture_time: CaptureTime,
    sensor_frame: Frame,
    intrinsics: CameraIntrinsics,
    world_from_sensor: RigidTransform,
    depth_filename: str = "depth.npy",
) -> dict[str, Any]:
    """Assemble a canonical ``team5-capture/1`` manifest dict with SHA-256."""
    if not _SAFE_CAPTURE_ID.fullmatch(capture_id):
        raise CaptureError(
            ReasonCode.MALFORMED_MANIFEST, f"invalid capture_id {capture_id!r}"
        )
    if capture_time.clock_domain is not ClockDomain.SIMULATION:
        raise CaptureError(
            ReasonCode.CLOCK_MISMATCH, "Gazebo captures must use simulation clock domain"
        )
    if intrinsics.calibration.status is CalibrationStatus.VERIFIED:
        raise CaptureError(
            ReasonCode.INVALID_CALIBRATION, "simulation intrinsics cannot be VERIFIED"
        )
    if world_from_sensor.calibration.status is CalibrationStatus.VERIFIED:
        raise CaptureError(
            ReasonCode.INVALID_CALIBRATION, "simulation pose cannot be VERIFIED"
        )
    if intrinsics.calibration.provenance is CalibrationProvenance.PHYSICAL_MEASUREMENT:
        raise CaptureError(
            ReasonCode.INVALID_CALIBRATION, "simulation intrinsics cannot claim physical measurement"
        )
    if world_from_sensor.calibration.provenance is CalibrationProvenance.PHYSICAL_MEASUREMENT:
        raise CaptureError(
            ReasonCode.INVALID_CALIBRATION, "simulation pose cannot claim physical measurement"
        )

    manifest: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "capture_id": capture_id,
        "source_type": SourceType.SIMULATION.value,
        "capture_time": {
            "clock_domain": capture_time.clock_domain.value,
            "stamp_ns": capture_time.stamp_ns,
        },
        "sensor_frame": {
            "frame_id": sensor_frame.frame_id,
            "convention": sensor_frame.convention.value,
        },
        "depth": {
            "file": depth_filename,
            "sha256": hashlib.sha256(depth_bytes).hexdigest(),
            "dtype": "float32",
            "shape": [int(depth_shape[0]), int(depth_shape[1])],
            "units": "m",
            "semantics": "optical_axis_z",
        },
        "intrinsics": {
            "model": "pinhole_rectified",
            "width": int(intrinsics.width),
            "height": int(intrinsics.height),
            "fx": float(intrinsics.fx),
            "fy": float(intrinsics.fy),
            "cx": float(intrinsics.cx),
            "cy": float(intrinsics.cy),
            "calibration": {
                "calibration_id": intrinsics.calibration.calibration_id,
                "status": intrinsics.calibration.status.value,
                "provenance": intrinsics.calibration.provenance.value,
            },
        },
        "world_from_sensor": {
            "parent": {
                "frame_id": world_from_sensor.parent.frame_id,
                "convention": world_from_sensor.parent.convention.value,
            },
            "child": {
                "frame_id": world_from_sensor.child.frame_id,
                "convention": world_from_sensor.child.convention.value,
            },
            "matrix": [[float(x) for x in row] for row in world_from_sensor.parent_from_child],
            "time": {
                "clock_domain": world_from_sensor.time.clock_domain.value,
                "stamp_ns": world_from_sensor.time.stamp_ns,
            },
            "calibration": {
                "calibration_id": world_from_sensor.calibration.calibration_id,
                "status": world_from_sensor.calibration.status.value,
                "provenance": world_from_sensor.calibration.provenance.value,
            },
        },
    }
    manifest["manifest_sha256"] = manifest_digest(manifest)
    return manifest


def encode_depth_npy_v1(depth_m: np.ndarray) -> bytes:
    """Serialize a 2D little-endian float32 array as NumPy ``.npy`` format 1.0."""
    arr = np.ascontiguousarray(depth_m, dtype="<f4")
    if arr.ndim != 2:
        raise CaptureError(ReasonCode.INVALID_ARRAY, f"depth must be 2D, got shape {arr.shape}")
    buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        buf,
        {"descr": "<f4", "fortran_order": False, "shape": tuple(int(s) for s in arr.shape)},
    )
    buf.write(arr.tobytes(order="C"))
    return buf.getvalue()


def write_capture_directory(
    output_dir: "str | Path",
    *,
    capture_id: str,
    depth_frame: RawDepthFrame,
    camera_info: RawCameraInfo,
    world_from_sensor_matrix: np.ndarray,
    pose_time_ns: int,
    pose_calibration_id: str,
    limits: ObservationLimits = ObservationLimits(),
    apply_half_pixel_shift: bool = True,
    rgb_image: Optional[np.ndarray] = None,
    recording_meta: Optional[dict[str, Any]] = None,
    verify_replay: bool = True,
) -> Path:
    """Validate and write a complete ``team5-capture/1`` capture directory.

    Always verifies the observation against :class:`DepthObservation` before
    writing, and optionally re-loads it via :class:`ReplayCaptureSource`.
    """
    intrinsics = intrinsics_from_camera_info(
        camera_info, apply_half_pixel_shift=apply_half_pixel_shift
    )
    depth_arr = validate_depth_frame(depth_frame, intrinsics)
    capture_time = CaptureTime(ClockDomain.SIMULATION, depth_frame.stamp_ns)
    pose_time = CaptureTime(ClockDomain.SIMULATION, pose_time_ns)
    sensor_frame = Frame(DEFAULT_OPTICAL_FRAME, FrameConvention.OPTICAL)
    world_frame = Frame(limits.world_frame, FrameConvention.WORLD)
    pose_cal = CalibrationRecord(
        calibration_id=pose_calibration_id,
        status=CalibrationStatus.UNVERIFIED,
        provenance=CalibrationProvenance.SIMULATION_MODEL,
    )
    world_from_sensor = RigidTransform(
        parent=world_frame,
        child=sensor_frame,
        parent_from_child=world_from_sensor_matrix,
        time=pose_time,
        calibration=pose_cal,
    )
    # Enforce all DepthObservation rules (coverage, skew, frame, calibration origin)
    # BEFORE writing anything to disk.
    DepthObservation(
        capture_id=capture_id,
        source_type=SourceType.SIMULATION,
        time=capture_time,
        sensor_frame=sensor_frame,
        intrinsics=intrinsics,
        world_from_sensor=world_from_sensor,
        depth_m=depth_arr,
        limits=limits,
    )

    depth_bytes = encode_depth_npy_v1(depth_arr)
    manifest = build_capture_manifest(
        capture_id=capture_id,
        depth_bytes=depth_bytes,
        depth_shape=(depth_arr.shape[0], depth_arr.shape[1]),
        capture_time=capture_time,
        sensor_frame=sensor_frame,
        intrinsics=intrinsics,
        world_from_sensor=world_from_sensor,
    )

    capture_dir = Path(output_dir) / capture_id
    capture_dir.mkdir(parents=True, exist_ok=True)
    (capture_dir / "depth.npy").write_bytes(depth_bytes)
    (capture_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    # Optional diagnostic sidecars live under sidecar/ (never added to manifest keys).
    if rgb_image is not None or recording_meta is not None:
        sidecar = capture_dir / "sidecar"
        sidecar.mkdir(exist_ok=True)
        if rgb_image is not None:
            import cv2

            bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(sidecar / "rgb.png"), bgr)
        if recording_meta is not None:
            (sidecar / "recording_meta.json").write_text(
                json.dumps(recording_meta, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )

    if verify_replay:
        ReplayCaptureSource(capture_dir, limits=limits).capture()

    return capture_dir


def _fetch_gz_link_pose(gz_pose_topic: str, link_name: str, timeout_s: float) -> PoseSample:
    try:
        output = subprocess.check_output(
            ["gz", "topic", "-e", "-n", "1", "-t", gz_pose_topic],
            text=True,
            timeout=timeout_s,
            stderr=subprocess.PIPE,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise CaptureError(
            ReasonCode.MISSING_TRANSFORM, f"failed to read Gazebo topic {gz_pose_topic}: {exc}"
        ) from exc
    return parse_gz_pose_info(output, link_name)


def record_live_gazebo_capture(
    output_dir: "str | Path",
    *,
    capture_id: str,
    depth_topic: str = DEFAULT_DEPTH_TOPIC,
    camera_info_topic: str = DEFAULT_CAMERA_INFO_TOPIC,
    rgb_topic: Optional[str] = DEFAULT_RGB_TOPIC,
    gz_pose_topic: str = DEFAULT_GZ_POSE_TOPIC,
    pose_source: str = "gazebo_pose",
    link_frame: str = DEFAULT_LINK_FRAME,
    optical_frame: str = DEFAULT_OPTICAL_FRAME,
    gz_world_frame: str = DEFAULT_GZ_WORLD_FRAME,
    timeout_s: float = 10.0,
    apply_half_pixel_shift: bool = True,
    limits: ObservationLimits = ObservationLimits(),
    settle_frames: int = 3,
) -> Path:
    """Capture one live synchronized RGB-D frame from Gazebo Harmonic + ROS 2."""
    if pose_source not in ("gazebo_pose", "tf"):
        raise ValueError(f"pose_source must be 'gazebo_pose' or 'tf', got {pose_source!r}")

    import rclpy
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Image
    from tf2_ros import Buffer, TransformListener

    owns_rclpy = not rclpy.ok()
    if owns_rclpy:
        rclpy.init()
    node = rclpy.create_node("team5_gazebo_recorder")
    try:
        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        buf = Buffer()
        TransformListener(buf, node)

        latest: dict[str, Any] = {
            "depth": None,
            "info": None,
            "rgb": None,
            "depth_count": 0,
            "depth_ring": [],
            "info_ring": [],
            "rgb_ring": [],
        }

        def _push_ring(ring: list, msg: Any, max_len: int = 90) -> None:
            ring.append((stamp_to_ns(msg.header.stamp.sec, msg.header.stamp.nanosec), msg))
            if len(ring) > max_len:
                del ring[:-max_len]

        def _on_depth(msg: Image) -> None:
            latest["depth"] = msg
            latest["depth_count"] += 1
            _push_ring(latest["depth_ring"], msg)

        def _on_info(msg: CameraInfo) -> None:
            latest["info"] = msg
            _push_ring(latest["info_ring"], msg)

        def _on_rgb(msg: Image) -> None:
            latest["rgb"] = msg
            _push_ring(latest["rgb_ring"], msg)

        node.create_subscription(Image, depth_topic, _on_depth, qos)
        node.create_subscription(CameraInfo, camera_info_topic, _on_info, qos)
        if rgb_topic:
            node.create_subscription(Image, rgb_topic, _on_rgb, qos)

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
            have_streams = (
                latest["depth_count"] >= settle_frames
                and latest["depth"] is not None
                and latest["info"] is not None
                and (rgb_topic is None or latest["rgb"] is not None)
            )
            have_tf = buf.can_transform(
                link_frame, optical_frame, rclpy.time.Time()
            ) if pose_source == "gazebo_pose" else buf.can_transform(
                gz_world_frame, optical_frame, rclpy.time.Time()
            )
            if have_streams and have_tf:
                break
        else:
            missing = []
            if latest["depth"] is None:
                missing.append(depth_topic)
            if latest["info"] is None:
                missing.append(camera_info_topic)
            if rgb_topic and latest["rgb"] is None:
                missing.append(rgb_topic)
            if not missing:
                missing.append(f"TF ({link_frame if pose_source == 'gazebo_pose' else gz_world_frame} <- {optical_frame})")
            raise CaptureError(
                ReasonCode.MISSING_TRANSFORM if "TF" in str(missing) else ReasonCode.MISSING_FILE,
                f"timed out after {timeout_s:.1f}s waiting for {missing}",
            )

        depth_msg: Image = latest["depth"]
        depth_stamp_ns = stamp_to_ns(depth_msg.header.stamp.sec, depth_msg.header.stamp.nanosec)

        if pose_source == "gazebo_pose":
            static_tf = buf.lookup_transform(link_frame, optical_frame, rclpy.time.Time())
            st = static_tf.transform
            T_link_opt = quat_xyzw_to_matrix(
                st.rotation.x, st.rotation.y, st.rotation.z, st.rotation.w,
                st.translation.x, st.translation.y, st.translation.z,
            )
            gz_sample = _fetch_gz_link_pose(gz_pose_topic, link_frame, timeout_s=timeout_s)
            # Pick the buffered depth frame closest in sim time to gz_sample.stamp_ns.
            candidates = list(latest["depth_ring"]) or [(depth_stamp_ns, depth_msg)]
            best_stamp_ns, best_depth_msg = min(
                candidates, key=lambda pair: abs(pair[0] - gz_sample.stamp_ns)
            )
            best_skew = abs(best_stamp_ns - gz_sample.stamp_ns)
            if best_skew > limits.max_transform_skew_ns:
                sync_deadline = time.monotonic() + min(1.0, timeout_s)
                while time.monotonic() < sync_deadline and best_skew > limits.max_transform_skew_ns:
                    rclpy.spin_once(node, timeout_sec=0.01)
                    if latest["depth_ring"]:
                        cand_s, cand_m = min(
                            latest["depth_ring"], key=lambda pair: abs(pair[0] - gz_sample.stamp_ns)
                        )
                        sk = abs(cand_s - gz_sample.stamp_ns)
                        if sk < best_skew:
                            best_skew = sk
                            best_stamp_ns = cand_s
                            best_depth_msg = cand_m
            if best_skew > limits.max_transform_skew_ns:
                raise CaptureError(
                    ReasonCode.STALE_TRANSFORM,
                    f"Gazebo pose stamp {gz_sample.stamp_ns} ns is {best_skew} ns away from "
                    f"closest depth stamp {best_stamp_ns} ns",
                )
            depth_msg = best_depth_msg
            depth_stamp_ns = best_stamp_ns
            T_world_opt = gz_sample.matrix @ T_link_opt
            pose_time_ns = gz_sample.stamp_ns
            pose_cal_id = f"gazebo-pose-info-{link_frame}-plus-static-tf-to-{optical_frame}"
        else:
            query_time = rclpy.time.Time(nanoseconds=depth_stamp_ns)
            try:
                tf_msg = buf.lookup_transform(gz_world_frame, optical_frame, query_time)
            except Exception as exc:
                raise CaptureError(
                    ReasonCode.STALE_TRANSFORM,
                    f"strict TF lookup {gz_world_frame} <- {optical_frame} at sim stamp "
                    f"{depth_stamp_ns} ns failed: {exc}",
                ) from exc
            tr = tf_msg.transform
            T_world_opt = quat_xyzw_to_matrix(
                tr.rotation.x, tr.rotation.y, tr.rotation.z, tr.rotation.w,
                tr.translation.x, tr.translation.y, tr.translation.z,
            )
            pose_time_ns = stamp_to_ns(tf_msg.header.stamp.sec, tf_msg.header.stamp.nanosec)
            pose_cal_id = f"ros-tf-{gz_world_frame}-to-{optical_frame}"

        # Match CameraInfo (and optional RGB) closest in simulation time to the chosen depth frame.
        # Spin briefly if info_ring lagged behind while waiting for gz topic CLI.
        info_deadline = time.monotonic() + min(1.0, timeout_s)
        while True:
            info_candidates = latest["info_ring"] or [
                (stamp_to_ns(latest["info"].header.stamp.sec, latest["info"].header.stamp.nanosec), latest["info"])
            ]
            info_stamp_ns, info_msg = min(
                info_candidates, key=lambda pair: abs(pair[0] - depth_stamp_ns)
            )
            info_skew_ns = abs(depth_stamp_ns - info_stamp_ns)
            if info_skew_ns <= limits.max_transform_skew_ns or time.monotonic() >= info_deadline:
                break
            rclpy.spin_once(node, timeout_sec=0.02)
        if info_skew_ns > limits.max_transform_skew_ns:
            raise CaptureError(
                ReasonCode.STALE_TRANSFORM,
                f"CameraInfo stamp skew {info_skew_ns} ns exceeds {limits.max_transform_skew_ns} ns",
            )
        rgb_msg: Optional[Image] = None
        if latest["rgb_ring"]:
            _, rgb_msg = min(
                latest["rgb_ring"], key=lambda pair: abs(pair[0] - depth_stamp_ns)
            )

        raw_depth_arr = np.frombuffer(depth_msg.data, dtype="<f4").reshape(
            depth_msg.height, depth_msg.width
        )
        raw_depth = RawDepthFrame(
            width=int(depth_msg.width),
            height=int(depth_msg.height),
            encoding=str(depth_msg.encoding),
            step=int(depth_msg.step),
            is_bigendian=bool(depth_msg.is_bigendian),
            depth_m=raw_depth_arr.copy(),
            frame_id=str(depth_msg.header.frame_id),
            stamp_ns=depth_stamp_ns,
        )
        raw_info = RawCameraInfo(
            width=int(info_msg.width),
            height=int(info_msg.height),
            distortion_model=str(info_msg.distortion_model),
            d=tuple(float(v) for v in info_msg.d),
            k=tuple(float(v) for v in info_msg.k),
            frame_id=str(info_msg.header.frame_id),
            stamp_ns=info_stamp_ns,
        )

        rgb_arr: Optional[np.ndarray] = None
        rgb_meta: Optional[dict[str, Any]] = None
        if rgb_msg is not None:
            if rgb_msg.encoding == "rgb8":
                rgb_arr = np.frombuffer(rgb_msg.data, dtype=np.uint8).reshape(
                    rgb_msg.height, rgb_msg.width, 3
                ).copy()
            elif rgb_msg.encoding == "bgr8":
                bgr = np.frombuffer(rgb_msg.data, dtype=np.uint8).reshape(
                    rgb_msg.height, rgb_msg.width, 3
                )
                rgb_arr = bgr[:, :, ::-1].copy()
            rgb_meta = {
                "encoding": str(rgb_msg.encoding),
                "frame_id": str(rgb_msg.header.frame_id),
                "stamp_ns": stamp_to_ns(rgb_msg.header.stamp.sec, rgb_msg.header.stamp.nanosec),
                "width": int(rgb_msg.width),
                "height": int(rgb_msg.height),
            }

        recording_meta: dict[str, Any] = {
            "recorder": "team5_vision.sources.gazebo_recorder",
            "note": (
                "Simulated capture. calibration_status is UNVERIFIED. "
                "URDF root frame 'world' is mapped by identity to 'assembly_world'."
            ),
            "pose_source": pose_source,
            "gz_pose_topic": gz_pose_topic if pose_source == "gazebo_pose" else None,
            "gz_world_frame_to_assembly_world": "identity",
            "depth_topic": depth_topic,
            "depth_header_frame_id": raw_depth.frame_id,
            "depth_stamp_ns": depth_stamp_ns,
            "camera_info_topic": camera_info_topic,
            "camera_info_header_frame_id": raw_info.frame_id,
            "camera_info_raw": {
                "width": raw_info.width,
                "height": raw_info.height,
                "distortion_model": raw_info.distortion_model,
                "D": list(raw_info.d),
                "K": list(raw_info.k),
            },
            "half_pixel_shift_applied": apply_half_pixel_shift,
            "pose_stamp_ns": pose_time_ns,
            "pose_depth_skew_ns": int(abs(pose_time_ns - depth_stamp_ns)),
            "rgb": rgb_meta,
        }

        return write_capture_directory(
            output_dir,
            capture_id=capture_id,
            depth_frame=raw_depth,
            camera_info=raw_info,
            world_from_sensor_matrix=T_world_opt,
            pose_time_ns=pose_time_ns,
            pose_calibration_id=pose_cal_id,
            limits=limits,
            apply_half_pixel_shift=apply_half_pixel_shift,
            rgb_image=rgb_arr,
            recording_meta=recording_meta,
            verify_replay=True,
        )
    finally:
        node.destroy_node()
        if owns_rclpy and rclpy.ok():
            rclpy.shutdown()
