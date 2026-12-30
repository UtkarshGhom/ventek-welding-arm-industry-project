"""Sensor-independent observation contract for Team 5 perception.

These types are internal to Team 5. They are not the scene v0.1 contract and
never contain seam, part or weld-intent information.

Conventions
-----------
Units
    Metres, radians and integer nanoseconds.
Pixels
    ``depth_m[v, u]``: row ``v`` grows downwards, column ``u`` grows rightwards.
    Integer (u, v) is the centre of a pixel.
Depth
    Distance along the optical +Z axis, not the length of the viewing ray.
Optical frame
    +X right in the image, +Y down in the image, +Z forward into the scene.
Body frame (ROS REP 103)
    +X forward, +Y left, +Z up. ``camera_link`` is a body frame.
Transforms
    ``parent_from_child`` maps coordinates expressed in the child frame into the
    parent frame: ``p_parent = parent_from_child @ [p_child, 1]``. Its translation
    is the position of the child origin in the parent frame.
"""

from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import numpy as np

from .config import ObservationLimits


class ReasonCode(str, Enum):
    """Machine-readable reason for refusing a capture."""

    MISSING_FILE = "MISSING_FILE"
    UNSAFE_PATH = "UNSAFE_PATH"
    MALFORMED_MANIFEST = "MALFORMED_MANIFEST"
    UNSUPPORTED_VERSION = "UNSUPPORTED_VERSION"
    CHECKSUM_MISMATCH = "CHECKSUM_MISMATCH"
    INVALID_ARRAY = "INVALID_ARRAY"
    UNSUPPORTED_UNITS = "UNSUPPORTED_UNITS"
    INVALID_INTRINSICS = "INVALID_INTRINSICS"
    INVALID_FRAME = "INVALID_FRAME"
    MISSING_TRANSFORM = "MISSING_TRANSFORM"
    INVALID_TRANSFORM = "INVALID_TRANSFORM"
    INVALID_TIMESTAMP = "INVALID_TIMESTAMP"
    CLOCK_MISMATCH = "CLOCK_MISMATCH"
    STALE_TRANSFORM = "STALE_TRANSFORM"
    INVALID_CALIBRATION = "INVALID_CALIBRATION"
    INSUFFICIENT_DEPTH_COVERAGE = "INSUFFICIENT_DEPTH_COVERAGE"
    INVALID_POINT_CLOUD = "INVALID_POINT_CLOUD"
    ALREADY_TRANSFORMED = "ALREADY_TRANSFORMED"
    NO_SENSOR_DATA = "NO_SENSOR_DATA"


class CaptureError(ValueError):
    """A capture was refused. ``code`` is stable; the message is for people."""

    def __init__(self, code: ReasonCode, message: str):
        super().__init__(f"{code.value}: {message}")
        self.code = code


class SourceType(str, Enum):
    SYNTHETIC = "synthetic"
    SIMULATION = "simulation"
    PHYSICAL_SENSOR = "physical_sensor"


class FrameConvention(str, Enum):
    OPTICAL = "optical"
    BODY = "body"
    WORLD = "world"


class ClockDomain(str, Enum):
    UTC = "utc"
    SIMULATION = "simulation"


class CalibrationStatus(str, Enum):
    """Same values as ``calibration_status`` in scene v0.1."""

    VERIFIED = "VERIFIED"
    UNVERIFIED = "UNVERIFIED"
    CALIBRATING = "CALIBRATING"
    FAILED = "FAILED"


class CalibrationProvenance(str, Enum):
    SYNTHETIC = "synthetic"
    SIMULATION_MODEL = "simulation_model"
    PLACEHOLDER = "placeholder"
    PHYSICAL_MEASUREMENT = "physical_measurement"


def _require_type(value: Any, expected: type, name: str, code: ReasonCode) -> None:
    if not isinstance(value, expected):
        raise CaptureError(code, f"{name} must be {expected.__name__}")


def _require_text(value: Any, name: str, code: ReasonCode) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise CaptureError(code, f"{name} must be a non-empty, trimmed string")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _finite_float(value: Any, name: str, code: ReasonCode) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CaptureError(code, f"{name} must be a number")
    try:
        result = float(value)
    except OverflowError:
        result = float("inf")
    if not np.isfinite(result):
        raise CaptureError(code, f"{name} must be finite")
    return result


def _immutable(array: np.ndarray) -> np.ndarray:
    """Copy into a bytes-backed array.

    Unlike ``setflags(write=False)`` on an owned array, this cannot be reversed
    by the caller with ``setflags(write=True)``.
    """
    return np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)


_RFC3339 = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,9}))?"
    r"(?:Z|([+-])(\d{2}):(\d{2}))",
    re.ASCII,
)
_EPOCH = _dt.datetime(1970, 1, 1)


@dataclass(frozen=True)
class CaptureTime:
    """Nanoseconds since the origin of ``clock_domain``.

    UTC counts from 1970-01-01T00:00:00Z. SIMULATION counts from simulation
    start and has no relation to wall-clock time.
    """

    clock_domain: ClockDomain
    stamp_ns: int

    def __post_init__(self) -> None:
        _require_type(self.clock_domain, ClockDomain, "clock_domain", ReasonCode.INVALID_TIMESTAMP)
        if not _is_int(self.stamp_ns) or self.stamp_ns < 0:
            raise CaptureError(
                ReasonCode.INVALID_TIMESTAMP, "stamp_ns must be a non-negative integer"
            )

    @classmethod
    def from_rfc3339(cls, text: Any) -> "CaptureTime":
        """Parse a UTC-domain timestamp. A timezone is mandatory."""
        match = _RFC3339.fullmatch(text) if isinstance(text, str) else None
        if match is None:
            raise CaptureError(
                ReasonCode.INVALID_TIMESTAMP,
                f"{text!r} is not an RFC 3339 date-time with a timezone",
            )
        *date_time, fraction, sign, off_h, off_m = match.groups()
        offset_s = 0
        if sign:
            hours, minutes = int(off_h), int(off_m)
            if hours > 23 or minutes > 59 or (sign == "-" and hours == minutes == 0):
                raise CaptureError(
                    ReasonCode.INVALID_TIMESTAMP, f"{text!r} has an invalid or unknown offset"
                )
            offset_s = (hours * 3600 + minutes * 60) * (1 if sign == "+" else -1)
        try:
            delta = _dt.datetime(*map(int, date_time)) - _EPOCH
        except ValueError as exc:
            raise CaptureError(ReasonCode.INVALID_TIMESTAMP, f"{text!r}: {exc}") from exc
        seconds = delta.days * 86400 + delta.seconds - offset_s
        nanoseconds = int((fraction or "").ljust(9, "0"))
        return cls(ClockDomain.UTC, seconds * 1_000_000_000 + nanoseconds)

    def ns_since(self, other: "CaptureTime") -> int:
        """Signed difference. Refuses to compare different clocks."""
        if self.clock_domain is not other.clock_domain:
            raise CaptureError(
                ReasonCode.CLOCK_MISMATCH,
                f"cannot compare {self.clock_domain.value} with {other.clock_domain.value} time",
            )
        return self.stamp_ns - other.stamp_ns


@dataclass(frozen=True)
class CalibrationRecord:
    """Status and origin of one calibration. Status is never upgraded."""

    calibration_id: str
    status: CalibrationStatus
    provenance: CalibrationProvenance
    calibrated_at: Optional[CaptureTime] = None
    evidence_ref: Optional[str] = None

    def __post_init__(self) -> None:
        code = ReasonCode.INVALID_CALIBRATION
        _require_text(self.calibration_id, "calibration_id", code)
        _require_type(self.status, CalibrationStatus, "calibration status", code)
        _require_type(self.provenance, CalibrationProvenance, "calibration provenance", code)
        if self.evidence_ref is not None:
            _require_text(self.evidence_ref, "evidence_ref", code)
        if self.calibrated_at is not None:
            _require_type(self.calibrated_at, CaptureTime, "calibrated_at", code)
            if self.calibrated_at.clock_domain is not ClockDomain.UTC:
                raise CaptureError(code, "calibrated_at must be UTC")
        if self.status is CalibrationStatus.VERIFIED and (
            self.provenance is not CalibrationProvenance.PHYSICAL_MEASUREMENT
            or self.calibrated_at is None
            or self.evidence_ref is None
        ):
            raise CaptureError(
                code,
                "VERIFIED requires a physical measurement, a UTC calibration time and evidence",
            )


@dataclass(frozen=True)
class CameraIntrinsics:
    """Rectified pinhole model, in pixels, for exactly this image size."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    calibration: CalibrationRecord

    def __post_init__(self) -> None:
        code = ReasonCode.INVALID_INTRINSICS
        for name in ("width", "height"):
            if not _is_int(getattr(self, name)) or getattr(self, name) <= 0:
                raise CaptureError(code, f"{name} must be a positive integer")
        for name in ("fx", "fy", "cx", "cy"):
            object.__setattr__(self, name, _finite_float(getattr(self, name), name, code))
        if self.fx <= 0 or self.fy <= 0:
            raise CaptureError(code, "focal lengths must be positive")
        if not (0 <= self.cx < self.width and 0 <= self.cy < self.height):
            raise CaptureError(code, "principal point must lie inside the image")
        _require_type(self.calibration, CalibrationRecord, "calibration", code)


@dataclass(frozen=True)
class Frame:
    """A coordinate frame name together with its axis convention."""

    frame_id: str
    convention: FrameConvention

    def __post_init__(self) -> None:
        _require_text(self.frame_id, "frame_id", ReasonCode.INVALID_FRAME)
        _require_type(
            self.convention, FrameConvention, "frame convention", ReasonCode.INVALID_FRAME
        )


@dataclass(frozen=True, eq=False)
class RigidTransform:
    """Proper rigid transform mapping child coordinates into the parent frame."""

    parent: Frame
    child: Frame
    parent_from_child: np.ndarray
    time: CaptureTime
    calibration: CalibrationRecord

    def __post_init__(self) -> None:
        code = ReasonCode.INVALID_TRANSFORM
        _require_type(self.parent, Frame, "parent", code)
        _require_type(self.child, Frame, "child", code)
        _require_type(self.time, CaptureTime, "transform time", code)
        _require_type(self.calibration, CalibrationRecord, "calibration", code)
        if self.parent.frame_id == self.child.frame_id:
            raise CaptureError(code, "parent and child must be different frames")
        try:
            matrix = np.array(self.parent_from_child, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise CaptureError(code, f"matrix is not numeric: {exc}") from exc
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise CaptureError(code, "matrix must be 4x4 and finite")
        rotation = matrix[:3, :3]
        if (
            not np.array_equal(matrix[3], [0.0, 0.0, 0.0, 1.0])
            or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-6)
            or np.linalg.det(rotation) <= 0
        ):
            raise CaptureError(code, "matrix is not a proper rigid transform")
        object.__setattr__(self, "parent_from_child", _immutable(matrix))


@dataclass(frozen=True)
class DepthQuality:
    """Pixel counts. The categories are exclusive and sum to ``total``."""

    total: int
    valid: int
    non_finite: int
    non_positive: int
    too_near: int
    too_far: int

    @property
    def coverage(self) -> float:
        return self.valid / self.total


_STATUS_SEVERITY = (
    CalibrationStatus.VERIFIED,
    CalibrationStatus.UNVERIFIED,
    CalibrationStatus.CALIBRATING,
    CalibrationStatus.FAILED,
)


def worst_status(*records: CalibrationRecord) -> CalibrationStatus:
    """A result is only as well calibrated as its worst input."""
    return max((record.status for record in records), key=_STATUS_SEVERITY.index)


def check_sensor_pose(
    sensor_frame: Frame,
    time: CaptureTime,
    world_from_sensor: Optional[RigidTransform],
    limits: ObservationLimits,
) -> None:
    """Refuse a pose that is missing, stale, on another clock or between wrong frames."""
    if world_from_sensor is None:
        raise CaptureError(
            ReasonCode.MISSING_TRANSFORM,
            "no capture-time sensor pose; identity is never assumed",
        )
    _require_type(
        world_from_sensor, RigidTransform, "world_from_sensor", ReasonCode.INVALID_TRANSFORM
    )
    code = ReasonCode.INVALID_FRAME
    if sensor_frame.convention is not FrameConvention.OPTICAL:
        raise CaptureError(code, "depth images must be expressed in an optical frame")
    if sensor_frame.frame_id in limits.known_body_frames:
        raise CaptureError(
            code, f"{sensor_frame.frame_id!r} is a body frame, not an optical frame"
        )
    if world_from_sensor.child != sensor_frame:
        raise CaptureError(code, "transform child does not match the sensor frame")
    if world_from_sensor.parent != Frame(limits.world_frame, FrameConvention.WORLD):
        raise CaptureError(
            code, f"transform parent must be the world frame {limits.world_frame!r}"
        )
    skew = abs(time.ns_since(world_from_sensor.time))
    if skew > limits.max_transform_skew_ns:
        raise CaptureError(
            ReasonCode.STALE_TRANSFORM, f"sensor pose is {skew} ns away from the capture"
        )


def check_calibration_origin(source_type: SourceType, *records: CalibrationRecord) -> None:
    """Refuse physical calibration claims on synthetic or simulated data."""
    if source_type is SourceType.PHYSICAL_SENSOR:
        return
    for record in records:
        if (
            record.status is CalibrationStatus.VERIFIED
            or record.provenance is CalibrationProvenance.PHYSICAL_MEASUREMENT
        ):
            raise CaptureError(
                ReasonCode.INVALID_CALIBRATION,
                f"a {source_type.value} capture cannot claim physical calibration",
            )


@dataclass(frozen=True, eq=False)
class DepthObservation:
    """One validated depth image and everything needed to interpret it.

    ``depth_m`` is an immutable float32 copy in which every unusable pixel is NaN;
    ``valid_mask`` marks the usable ones. ``quality`` counts why pixels were lost.
    """

    capture_id: str
    source_type: SourceType
    time: CaptureTime
    sensor_frame: Frame
    intrinsics: CameraIntrinsics
    world_from_sensor: RigidTransform
    depth_m: np.ndarray
    limits: ObservationLimits = field(default_factory=ObservationLimits)
    valid_mask: np.ndarray = field(init=False)
    quality: DepthQuality = field(init=False)

    def __post_init__(self) -> None:
        _require_text(self.capture_id, "capture_id", ReasonCode.MALFORMED_MANIFEST)
        _require_type(
            self.source_type, SourceType, "source_type", ReasonCode.MALFORMED_MANIFEST
        )
        _require_type(self.time, CaptureTime, "time", ReasonCode.INVALID_TIMESTAMP)
        _require_type(self.sensor_frame, Frame, "sensor_frame", ReasonCode.INVALID_FRAME)
        _require_type(
            self.intrinsics, CameraIntrinsics, "intrinsics", ReasonCode.INVALID_INTRINSICS
        )
        check_sensor_pose(self.sensor_frame, self.time, self.world_from_sensor, self.limits)
        check_calibration_origin(
            self.source_type, self.intrinsics.calibration, self.world_from_sensor.calibration
        )
        self._set_depth()

    def _set_depth(self) -> None:
        raw = self.depth_m
        if not isinstance(raw, np.ndarray) or raw.dtype != np.dtype("<f4") or raw.ndim != 2:
            raise CaptureError(
                ReasonCode.INVALID_ARRAY, "depth must be a two-dimensional float32 array"
            )
        if raw.shape != (self.intrinsics.height, self.intrinsics.width):
            raise CaptureError(
                ReasonCode.INVALID_INTRINSICS,
                f"depth shape {raw.shape} does not match intrinsics "
                f"{(self.intrinsics.height, self.intrinsics.width)}",
            )
        finite = np.isfinite(raw)
        positive = finite & (raw > 0)
        near = positive & (raw < self.limits.min_depth_m)
        far = positive & (raw > self.limits.max_depth_m)
        valid = positive & ~near & ~far
        quality = DepthQuality(
            total=int(raw.size),
            valid=int(valid.sum()),
            non_finite=int((~finite).sum()),
            non_positive=int((finite & ~positive).sum()),
            too_near=int(near.sum()),
            too_far=int(far.sum()),
        )
        if quality.coverage < self.limits.min_valid_coverage:
            raise CaptureError(
                ReasonCode.INSUFFICIENT_DEPTH_COVERAGE,
                f"{quality.coverage:.1%} valid depth, "
                f"{self.limits.min_valid_coverage:.1%} required ({quality})",
            )
        depth = np.where(valid, raw, np.float32(np.nan)).astype("<f4")
        object.__setattr__(self, "depth_m", _immutable(depth))
        object.__setattr__(self, "valid_mask", _immutable(valid))
        object.__setattr__(self, "quality", quality)

    @property
    def calibration_status(self) -> CalibrationStatus:
        """The worse of the intrinsic and sensor-pose calibration statuses."""
        return worst_status(self.intrinsics.calibration, self.world_from_sensor.calibration)
