"""Provisional straight-seam detection from observed planar surfaces.

A candidate is an inside corner between two observed surfaces that touch, with
measured points on both sides along its whole length. It is a geometric feature
only: weld intent is never inferred, and nothing here authorises execution.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np

from .pointcloud import PointCloud
from .segmentation import (
    PlaneSegment,
    Segmentation,
    SegmentationParams,
    pixel_footprint,
    segment_planes,
    sensor_position,
)


@dataclass(frozen=True)
class SeamParams:
    """Provisional values, tuned on synthetic captures."""

    min_angle_deg: float = 30.0
    max_gap_m: float = 0.004  # largest distance between a surface and the line
    band_m: float = 0.012  # width of the strip used on each surface
    bin_m: float = 0.004
    max_hole_m: float = 0.010  # missing support that is bridged
    min_length_m: float = 0.020
    min_support_ratio: float = 0.7


@dataclass(frozen=True, eq=False)
class SeamCandidate:
    candidate_id: str
    segment_ids: tuple[int, int]
    start_point_m: np.ndarray
    end_point_m: np.ndarray
    direction_unit: np.ndarray
    length_m: float
    bisector_unit: np.ndarray
    start_reason: str
    end_reason: str
    evidence: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "segment_ids": list(self.segment_ids),
            "start_point_m": self.start_point_m.tolist(),
            "end_point_m": self.end_point_m.tolist(),
            "direction_unit": self.direction_unit.tolist(),
            "length_m": self.length_m,
            "bisector_unit": self.bisector_unit.tolist(),
            "start_reason": self.start_reason,
            "end_reason": self.end_reason,
            "evidence": self.evidence,
            "status": "CANDIDATE_REQUIRES_CONFIRMATION",
            "weld_intent_confirmed": False,
        }


@dataclass(frozen=True, eq=False)
class SeamDetection:
    cloud: PointCloud
    segmentation: Segmentation
    candidates: tuple[SeamCandidate, ...]
    rejected_pairs: tuple[dict[str, Any], ...]
    processing_time_s: float = field(compare=False)

    def to_dict(self) -> dict[str, Any]:
        """Diagnostic report. Deliberately not a scene v0.1 payload."""
        cloud, segmentation = self.cloud, self.segmentation
        return {
            "report_type": "team5-seam-candidates/provisional",
            "capture_id": cloud.capture_id,
            "source_type": cloud.source_type.value,
            "frame_id": cloud.frame.frame_id,
            "units": "m",
            "calibration_status": cloud.calibration_status.value,
            "actionable": False,
            "points": {
                "reconstructed": cloud.point_count,
                "outside_workspace": segmentation.outside_workspace,
                "outliers_removed": segmentation.outliers_removed,
                "measured_noise_m": segmentation.noise_m,
                "plane_threshold_m": segmentation.plane_threshold_m,
                "segmented": int(sum(len(s.point_indices) for s in segmentation.segments)),
            },
            "segments": [
                {
                    "segment_id": s.segment_id,
                    "is_support": s.is_support,
                    "plane": [*s.normal.tolist(), s.offset_m],
                    "centroid_m": s.centroid_m.tolist(),
                    "extent_axes": s.extent_axes.tolist(),
                    "extent_m": list(s.extent_m),
                    "points": len(s.point_indices),
                    "rms_residual_m": s.rms_residual_m,
                    "p95_residual_m": s.p95_residual_m,
                    "fill_ratio": s.fill_ratio,
                    "view_cosine": s.view_cosine,
                }
                for s in segmentation.segments
            ],
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "rejected_pairs": list(self.rejected_pairs),
            "processing_time_s": self.processing_time_s,
        }


def detect_seams(
    cloud: PointCloud,
    segmentation_params: SegmentationParams = SegmentationParams(),
    seam_params: SeamParams = SeamParams(),
) -> SeamDetection:
    """Find visible straight inside corners in a world-frame cloud."""
    started = time.perf_counter()
    segmentation = segment_planes(cloud, segmentation_params)
    found, rejected = [], []
    for first, second in combinations(segmentation.segments, 2):
        seams, reason = _seams_between(
            cloud, first, second, seam_params, segmentation.plane_threshold_m
        )
        found += seams
        if reason:
            rejected.append(
                {"segment_ids": [first.segment_id, second.segment_id], "reason": reason}
            )
    found.sort(key=lambda seam: (-seam["evidence"]["score"], -seam["length_m"]))
    found, duplicates = _without_duplicates(found, segmentation.plane_threshold_m)
    rejected += duplicates
    candidates = tuple(
        SeamCandidate(candidate_id=f"seam_{number:03d}", **seam)
        for number, seam in enumerate(found, start=1)
    )
    return SeamDetection(
        cloud, segmentation, candidates, tuple(rejected), time.perf_counter() - started
    )


def _without_duplicates(found, threshold):
    """Drop weaker candidates that describe the same edge as a stronger one."""
    kept, dropped = [], []
    for seam in found:
        middle = (seam["start_point_m"] + seam["end_point_m"]) / 2
        same = False
        for other in kept:
            offset = middle - other["start_point_m"]
            along = offset @ other["direction_unit"]
            beside = np.linalg.norm(offset - along * other["direction_unit"])
            same |= (
                abs(seam["direction_unit"] @ other["direction_unit"]) > np.cos(np.radians(10))
                and beside < 2 * threshold
                and 0 < along < other["length_m"]
            )
        if same:
            dropped.append({"segment_ids": list(seam["segment_ids"]), "reason": "DUPLICATE"})
        else:
            kept.append(seam)
    return kept, dropped


def _intersection(a: PlaneSegment, b: PlaneSegment) -> tuple[np.ndarray, np.ndarray, float]:
    """Point on the line, unit direction and sine of the angle between the planes."""
    cross = np.cross(a.normal, b.normal)
    sine = float(np.linalg.norm(cross))
    direction = cross / sine
    # Fixed sign, so that start and end do not swap between runs.
    if direction[np.abs(direction).argmax()] < 0:
        direction = -direction
    middle = (a.centroid_m + b.centroid_m) / 2
    rows = np.array([a.normal, b.normal, direction])
    point = np.linalg.solve(rows, [-a.offset_m, -b.offset_m, direction @ middle])
    return point, direction, sine


def _seams_between(cloud, a, b, params, threshold):
    angle = np.degrees(np.arccos(np.clip(a.normal @ b.normal, -1, 1)))
    if min(angle, 180 - angle) < params.min_angle_deg:
        return [], "NEARLY_PARALLEL"
    origin, direction, sine = _intersection(a, b)

    # Strip of each surface beside the line: position along it, distance from it.
    strips = []
    for surface, other in ((a, b), (b, a)):
        points = cloud.points_m[surface.point_indices]
        away = other.distance(points) / sine
        close = np.abs(away) < params.band_m
        if not close.any():
            return [], "NOT_ADJACENT"
        strips.append(((points[close] - origin) @ direction, away[close], points[close]))
    pixel = max(
        float(np.median(pixel_footprint(cloud, strip[2]))) / surface.view_cosine
        for strip, surface in zip(strips, (a, b))
    )
    gap_limit = max(params.max_gap_m, 1.5 * pixel, threshold)
    width = max(params.bin_m, 2 * pixel)

    low = max(strip[0].min() for strip in strips)
    high = min(strip[0].max() for strip in strips)
    if high - low < params.min_length_m:
        return [], "NOT_ADJACENT"
    edges = np.arange(low, high + width, width)
    touching = np.ones(len(edges) - 1, dtype=bool)
    for along, away, _ in strips:
        touching &= np.histogram(along[np.abs(away) < gap_limit], edges)[0] > 0
    runs = _runs(touching, int(np.ceil(params.max_hole_m / width)), width, params)
    if not runs:
        return [], "NOT_ADJACENT" if not touching.any() else "TOO_LITTLE_SHARED_SUPPORT"
    # Inside corner: each surface lies in front of the other one.
    if any(np.median(away) <= 0 for _, away, _ in strips):
        return [], "OUTSIDE_CORNER"
    if a.is_support or b.is_support:
        return [], "TOUCHES_SUPPORT_SURFACE"

    image = _depth_image(cloud)
    # Sample spacing along the line itself, for the sub-sample end correction.
    seen = np.concatenate([strip[2] for strip in strips])
    rays = seen - sensor_position(cloud)
    slant = np.abs(rays @ direction) / np.linalg.norm(rays, axis=1)
    along_step = float(np.median(pixel_footprint(cloud, seen) / np.sqrt(1 - slant**2)))
    seams = []
    for first, last in runs:
        limits = [
            _observed_ends(strip, edges[first], edges[last], width, pixel, along_step,
                           threshold, params.band_m)
            for strip in strips
        ]
        start, end = max(limit[0] for limit in limits), min(limit[1] for limit in limits)
        if end - start < params.min_length_m:
            continue
        points = origin + np.array([[start], [end]]) * direction
        counts = [
            int(((s[0] >= start) & (s[0] <= end) & (np.abs(s[1]) < gap_limit)).sum())
            for s in strips
        ]
        ratio = float(touching[first:last].mean())
        worst_fit = max(a.rms_residual_m, b.rms_residual_m)
        bisector = a.normal + b.normal
        seams.append(dict(
            segment_ids=(a.segment_id, b.segment_id),
            start_point_m=points[0], end_point_m=points[1], direction_unit=direction,
            length_m=float(end - start), bisector_unit=bisector / np.linalg.norm(bisector),
            start_reason=_end_reason(cloud, image, points[0], -direction, pixel),
            end_reason=_end_reason(cloud, image, points[1], direction, pixel),
            evidence={
                "supported_fraction": ratio,
                "points_beside_line": counts,
                "plane_rms_m": [a.rms_residual_m, b.rms_residual_m],
                "face_angle_deg": float(180 - angle),
                "sample_spacing_m": pixel,
                # Heuristic ranking value, not a probability of being a weld.
                "score": float(
                    ratio
                    * np.clip(1 - worst_fit / threshold, 0, 1)
                    * min(1.0, min(counts) / 50)
                ),
            },
        ))
    return seams, None if seams else "TOO_SHORT"


def _runs(touching, max_hole, width, params) -> list[tuple[int, int]]:
    """Half-open bin ranges with nearly continuous contact and sufficient length."""
    index = np.flatnonzero(touching)
    if not len(index):
        return []
    groups = np.split(index, np.flatnonzero(np.diff(index) > max_hole + 1) + 1)
    return [
        (int(g[0]), int(g[-1]) + 1) for g in groups
        if (g[-1] + 1 - g[0]) * width >= params.min_length_m
        and len(g) / (g[-1] + 1 - g[0]) >= params.min_support_ratio
    ]


def _observed_ends(strip, low, high, width, pixel, step, inner, band) -> tuple[float, float]:
    """Ends of one surface along the line.

    Takes the extreme sample in several thin rows beside the line and uses the
    median, so single stray points do not matter. The true edge lies on average half
    a sample beyond the last one. Points too near the line are ambiguous and skipped.
    """
    along, away, _ = strip
    inside = (along >= low - width) & (along <= high + width) & (away >= inner)
    along, away = along[inside], away[inside]
    rows = np.floor((away - inner) / max(pixel, (band - inner) / 6)).astype(int)
    starts = [along[rows == row].min() for row in np.unique(rows)]
    ends = [along[rows == row].max() for row in np.unique(rows)]
    if not starts:
        return float(low), float(high)
    return float(np.median(starts)) - step / 2, float(np.median(ends)) + step / 2


def _depth_image(cloud: PointCloud) -> np.ndarray:
    camera = cloud.intrinsics
    image = np.full((camera.height, camera.width), np.nan)
    if cloud.pixels_uv is not None:
        u, v = cloud.pixels_uv.T
        image[v, u] = pixel_footprint(cloud, cloud.points_m) * camera.fx
    return image


def _end_reason(cloud, image, point, outward, pixel) -> str:
    """Why the observed seam stops here: a real end, an obstruction or missing data."""
    camera, matrix = cloud.intrinsics, cloud.applied_transform.parent_from_child
    ahead = point + outward * np.linspace(2, 6, 5)[:, None] * max(pixel, 0.001)
    x, y, z = ((ahead - matrix[:3, 3]) @ matrix[:3, :3]).T
    u = np.rint(x / z * camera.fx + camera.cx).astype(int)
    v = np.rint(y / z * camera.fy + camera.cy).astype(int)
    if ((u < 0) | (u >= camera.width) | (v < 0) | (v >= camera.height)).any():
        return "IMAGE_BORDER"
    difference = image[v, u] - z
    if np.isnan(difference).mean() > 0.5:
        return "NO_DEPTH"
    return "OCCLUDED" if np.nanmedian(difference) < -0.008 else "SURFACE_END"
