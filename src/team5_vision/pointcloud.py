"""Point-cloud contract for Team 5 perception.

A ``PointCloud`` is derived from one ``DepthObservation`` and reuses its types.
Points are metres, float64, one row per point, in the axes of ``frame``.

A cloud is in one of two states:

* in the camera optical frame, with ``applied_transform`` None; or
* in the world frame, with ``applied_transform`` holding the pose that took it there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .observation import (
    CalibrationStatus,
    CameraIntrinsics,
    CaptureError,
    CaptureTime,
    DepthQuality,
    Frame,
    FrameConvention,
    ReasonCode,
    RigidTransform,
    SourceType,
    _immutable,
    _require_text,
    _require_type,
    check_calibration_origin,
    worst_status,
)


@dataclass(frozen=True)
class Bounds:
    """Axis-aligned extent in metres, in the frame of the cloud it came from."""

    minimum_m: tuple[float, float, float]
    maximum_m: tuple[float, float, float]


@dataclass(frozen=True, eq=False)
class PointCloud:
    """Immutable points plus the capture metadata needed to interpret them.

    ``pixels_uv[i]`` is the (u, v) source pixel of ``points_m[i]``, or
    ``pixels_uv`` is None if points no longer correspond to single pixels.
    ``source_quality`` describes the depth image, not later filtering.
    """

    capture_id: str
    source_type: SourceType
    time: CaptureTime
    frame: Frame
    points_m: np.ndarray
    pixels_uv: Optional[np.ndarray]
    intrinsics: CameraIntrinsics
    source_quality: DepthQuality
    processing: tuple[str, ...]
    applied_transform: Optional[RigidTransform] = None

    def __post_init__(self) -> None:
        code = ReasonCode.INVALID_POINT_CLOUD
        _require_text(self.capture_id, "capture_id", code)
        _require_type(self.source_type, SourceType, "source_type", code)
        _require_type(self.time, CaptureTime, "time", ReasonCode.INVALID_TIMESTAMP)
        _require_type(self.frame, Frame, "frame", ReasonCode.INVALID_FRAME)
        _require_type(
            self.intrinsics, CameraIntrinsics, "intrinsics", ReasonCode.INVALID_INTRINSICS
        )
        _require_type(self.source_quality, DepthQuality, "source_quality", code)
        if isinstance(self.processing, str) or not self.processing:
            raise CaptureError(code, "processing must list at least one step")
        object.__setattr__(self, "processing", tuple(self.processing))
        for step in self.processing:
            _require_text(step, "processing step", code)
        self._check_frame()
        check_calibration_origin(self.source_type, *self._calibrations)
        self._set_points()
        self._set_pixels()

    def _check_frame(self) -> None:
        code = ReasonCode.INVALID_FRAME
        if self.applied_transform is None:
            if self.frame.convention is not FrameConvention.OPTICAL:
                raise CaptureError(code, "an untransformed cloud must be in an optical frame")
            return
        _require_type(
            self.applied_transform, RigidTransform, "applied_transform",
            ReasonCode.INVALID_TRANSFORM,
        )
        if (
            self.frame.convention is not FrameConvention.WORLD
            or self.applied_transform.parent != self.frame
            or self.applied_transform.child.convention is not FrameConvention.OPTICAL
        ):
            raise CaptureError(
                code, "a transformed cloud must be in the world frame its transform leads to"
            )

    def _set_points(self) -> None:
        code = ReasonCode.INVALID_POINT_CLOUD
        points = self.points_m
        if (
            not isinstance(points, np.ndarray)
            or points.dtype != np.dtype("<f8")
            or points.ndim != 2
            or points.shape[1] != 3
        ):
            raise CaptureError(code, "points_m must be an (N, 3) float64 array")
        if not 0 < len(points) <= self.source_quality.valid:
            raise CaptureError(
                code,
                f"{len(points)} points from {self.source_quality.valid} valid depth pixels",
            )
        if not np.isfinite(points).all():
            raise CaptureError(code, "points_m must be finite")
        if self.applied_transform is None and (points[:, 2] <= 0).any():
            raise CaptureError(code, "optical-frame points must be in front of the camera")
        object.__setattr__(self, "points_m", _immutable(points))

    def _set_pixels(self) -> None:
        code = ReasonCode.INVALID_POINT_CLOUD
        pixels = self.pixels_uv
        if pixels is None:
            return
        if (
            not isinstance(pixels, np.ndarray)
            or pixels.dtype != np.dtype("<i4")
            or pixels.shape != (len(self.points_m), 2)
        ):
            raise CaptureError(code, "pixels_uv must be an (N, 2) int32 array matching points_m")
        width, height = self.intrinsics.width, self.intrinsics.height
        if (pixels < 0).any() or (pixels >= [width, height]).any():
            raise CaptureError(code, "pixels_uv must lie inside the image")
        # Strictly increasing row-major index: unique pixels in the documented order.
        index = pixels[:, 1].astype(np.int64) * width + pixels[:, 0]
        if (np.diff(index) <= 0).any():
            raise CaptureError(code, "pixels_uv must be unique and in row-major order")
        object.__setattr__(self, "pixels_uv", _immutable(pixels))

    @property
    def _calibrations(self) -> tuple:
        pose = self.applied_transform
        intrinsic = self.intrinsics.calibration
        return (intrinsic,) if pose is None else (intrinsic, pose.calibration)

    @property
    def point_count(self) -> int:
        return len(self.points_m)

    @property
    def calibration_status(self) -> CalibrationStatus:
        """Worst status among the calibrations used so far to compute the points."""
        return worst_status(*self._calibrations)

    @property
    def bounds(self) -> Bounds:
        return Bounds(
            tuple(self.points_m.min(axis=0).tolist()), tuple(self.points_m.max(axis=0).tolist())
        )
