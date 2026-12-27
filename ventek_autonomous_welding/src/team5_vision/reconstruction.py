"""Metric depth to 3D points, in the optical frame and in the world frame.

Optical frame: +X right in the image, +Y down, +Z forward. Pixel (u, v) is column,
row, with integers at pixel centres. For depth Z along the optical axis:

    X = (u - cx) * Z / fx        Y = (v - cy) * Z / fy

Z is not the length of the viewing ray, which is longer away from the image centre.
World points are ``p_world = world_from_sensor @ p_optical``.

This module only sees validated observations. It has no access to reference geometry.
"""

from __future__ import annotations

import time as _clock
from dataclasses import dataclass, field, replace
from typing import Any, Optional

import numpy as np

from .config import ObservationLimits
from .observation import (
    CalibrationProvenance,
    CalibrationRecord,
    CalibrationStatus,
    CameraIntrinsics,
    CaptureError,
    DepthObservation,
    ReasonCode,
    RigidTransform,
    SourceType,
    check_sensor_pose,
    worst_status,
)
from .pointcloud import Bounds, PointCloud

# Self-consistency limits for float64 arithmetic at workcell scale. They are far
# below sensor accuracy and say nothing about it.
MAX_REPROJECTION_RESIDUAL_PX = 1e-6
MAX_ROUND_TRIP_RESIDUAL_M = 1e-9


def _refuse_placeholder(record: CalibrationRecord, name: str) -> None:
    if record.provenance is CalibrationProvenance.PLACEHOLDER:
        raise CaptureError(
            ReasonCode.INVALID_CALIBRATION, f"{name} are placeholders, not a calibration"
        )


def back_project(observation: DepthObservation) -> PointCloud:
    """Points of all valid pixels, in row-major pixel order, in the optical frame."""
    camera = observation.intrinsics
    _refuse_placeholder(camera.calibration, "intrinsics")
    v, u = np.nonzero(observation.valid_mask)
    z = observation.depth_m[v, u].astype(np.float64)
    points = np.column_stack(
        [(u - camera.cx) * z / camera.fx, (v - camera.cy) * z / camera.fy, z]
    )
    return PointCloud(
        capture_id=observation.capture_id,
        source_type=observation.source_type,
        time=observation.time,
        frame=observation.sensor_frame,
        points_m=points,
        pixels_uv=np.column_stack([u, v]).astype("<i4"),
        intrinsics=camera,
        source_quality=observation.quality,
        processing=("back_projection",),
    )


def project(points_m: np.ndarray, camera: CameraIntrinsics) -> np.ndarray:
    """(u, v) positions of optical-frame points; the inverse of back-projection."""
    return points_m[:, :2] / points_m[:, 2:] * [camera.fx, camera.fy] + [camera.cx, camera.cy]


def transform_to_world(
    cloud: PointCloud,
    world_from_sensor: Optional[RigidTransform],
    limits: ObservationLimits = ObservationLimits(),
) -> PointCloud:
    """Move an optical-frame cloud into the world frame, exactly once.

    The pose must pass the same frame, clock and age rules as in an observation.
    """
    if cloud.applied_transform is not None:
        raise CaptureError(
            ReasonCode.ALREADY_TRANSFORMED,
            f"cloud {cloud.capture_id!r} is already in {cloud.frame.frame_id!r}",
        )
    check_sensor_pose(cloud.frame, cloud.time, world_from_sensor, limits)
    _refuse_placeholder(world_from_sensor.calibration, "sensor pose values")
    matrix = world_from_sensor.parent_from_child
    return replace(
        cloud,
        frame=world_from_sensor.parent,
        points_m=cloud.points_m @ matrix[:3, :3].T + matrix[:3, 3],
        processing=cloud.processing + ("rigid_transform",),
        applied_transform=world_from_sensor,
    )


@dataclass(frozen=True)
class ReconstructionDiagnostics:
    """What was computed, and separately, how far it can be trusted physically.

    ``numerically_valid`` means only that the arithmetic is self-consistent.
    ``physically_verified`` is true only for a physical capture whose intrinsics
    and sensor pose are both VERIFIED.
    """

    total_pixels: int
    valid_pixels: int
    point_count: int
    depth_coverage: float
    camera_bounds: Bounds
    world_bounds: Bounds
    max_reprojection_residual_px: float
    max_round_trip_residual_m: float
    numerically_valid: bool
    source_type: SourceType
    intrinsics_calibration: CalibrationRecord
    pose_calibration: CalibrationRecord
    calibration_status: CalibrationStatus
    physically_verified: bool
    # Wall time varies between runs, so it does not take part in comparisons.
    processing_time_s: float = field(compare=False)

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible form for logs. This is not part of scene v0.1."""

        def calibration(record: CalibrationRecord) -> dict[str, Any]:
            return {
                "calibration_id": record.calibration_id,
                "status": record.status.value,
                "provenance": record.provenance.value,
                "evidence_ref": record.evidence_ref,
            }

        def bounds(value: Bounds) -> dict[str, Any]:
            return {"minimum_m": list(value.minimum_m), "maximum_m": list(value.maximum_m)}

        return {
            **vars(self),
            "camera_bounds": bounds(self.camera_bounds),
            "world_bounds": bounds(self.world_bounds),
            "source_type": self.source_type.value,
            "intrinsics_calibration": calibration(self.intrinsics_calibration),
            "pose_calibration": calibration(self.pose_calibration),
            "calibration_status": self.calibration_status.value,
        }


@dataclass(frozen=True, eq=False)
class Reconstruction:
    camera_cloud: PointCloud
    world_cloud: PointCloud
    diagnostics: ReconstructionDiagnostics


def reconstruct(observation: DepthObservation) -> Reconstruction:
    """Reconstruct one observation in both frames, or raise ``CaptureError``."""
    started = _clock.perf_counter()
    camera_cloud = back_project(observation)
    pose = observation.world_from_sensor
    world_cloud = transform_to_world(camera_cloud, pose, observation.limits)

    reprojected = project(camera_cloud.points_m, observation.intrinsics)
    reprojection = float(np.abs(reprojected - camera_cloud.pixels_uv).max())
    matrix = pose.parent_from_child
    returned = (world_cloud.points_m - matrix[:3, 3]) @ matrix[:3, :3]
    round_trip = float(np.abs(returned - camera_cloud.points_m).max())

    records = (observation.intrinsics.calibration, pose.calibration)
    status = worst_status(*records)
    diagnostics = ReconstructionDiagnostics(
        total_pixels=observation.quality.total,
        valid_pixels=observation.quality.valid,
        point_count=camera_cloud.point_count,
        depth_coverage=observation.quality.coverage,
        camera_bounds=camera_cloud.bounds,
        world_bounds=world_cloud.bounds,
        max_reprojection_residual_px=reprojection,
        max_round_trip_residual_m=round_trip,
        numerically_valid=(
            reprojection <= MAX_REPROJECTION_RESIDUAL_PX
            and round_trip <= MAX_ROUND_TRIP_RESIDUAL_M
        ),
        source_type=observation.source_type,
        intrinsics_calibration=records[0],
        pose_calibration=records[1],
        calibration_status=status,
        physically_verified=status is CalibrationStatus.VERIFIED,
        processing_time_s=_clock.perf_counter() - started,
    )
    return Reconstruction(camera_cloud, world_cloud, diagnostics)
