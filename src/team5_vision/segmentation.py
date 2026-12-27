"""Point-cloud cleaning and planar segmentation in the world frame.

Works only from observed points. The workspace box is a property of the cell; no
part dimensions, part pose or reference geometry are used.

Coarse steps run on voxel averages for speed. Every reported plane is then refitted
to the raw points, whose indices refer to ``cloud.points_m``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .observation import CaptureError, FrameConvention, ReasonCode
from .pointcloud import PointCloud


@dataclass(frozen=True)
class SegmentationParams:
    """Provisional values, tuned on synthetic captures with 1 mm depth noise."""

    workspace_min_m: tuple[float, float, float] = (0.1, -0.45, 0.70)
    workspace_max_m: tuple[float, float, float] = (1.0, 0.45, 1.30)
    outlier_neighbours: int = 12
    outlier_ratio: float = 3.0  # neighbour distance, relative to the median; 0 disables
    voxel_size_m: float = 0.003  # 0 disables
    # Planes accept points within three times the measured noise, inside these limits.
    # A step smaller than about twice the threshold cannot be separated.
    min_plane_threshold_m: float = 0.003
    max_plane_threshold_m: float = 0.006
    normal_angle_deg: float = 30.0
    ransac_iterations: int = 500
    ransac_sample: int = 4000
    max_planes: int = 10
    min_plane_voxels: int = 60
    min_view_cosine: float = 0.15  # flatter surfaces are usually depth-edge curtains
    seed: int = 0


@dataclass(frozen=True, eq=False)
class PlaneSegment:
    """One connected planar surface: ``normal @ x + offset_m = 0``.

    The normal points to the side the camera sees. ``extent_axes`` are two unit
    vectors in the plane and ``extent_m`` the observed size along them.
    """

    segment_id: int
    normal: np.ndarray
    offset_m: float
    centroid_m: np.ndarray
    extent_axes: np.ndarray
    extent_m: tuple[float, float]
    point_indices: np.ndarray
    rms_residual_m: float
    p95_residual_m: float
    fill_ratio: float  # observed area / bounding-rectangle area
    view_cosine: float
    is_support: bool = False

    def distance(self, points: np.ndarray) -> np.ndarray:
        """Signed distance, positive on the camera side."""
        return points @ self.normal + self.offset_m


@dataclass(frozen=True, eq=False)
class Segmentation:
    segments: tuple[PlaneSegment, ...]
    kept: np.ndarray  # mask over cloud points that survived cleaning
    outside_workspace: int
    outliers_removed: int
    noise_m: float  # measured from local surface roughness
    plane_threshold_m: float  # derived from the noise


def sensor_position(cloud: PointCloud) -> np.ndarray:
    return cloud.applied_transform.parent_from_child[:3, 3]


def pixel_footprint(cloud: PointCloud, points: np.ndarray) -> np.ndarray:
    """Width in metres of one pixel at each world point, facing the camera."""
    matrix = cloud.applied_transform.parent_from_child
    return (points - matrix[:3, 3]) @ matrix[:3, 2] / cloud.intrinsics.fx


def clean(cloud: PointCloud, params: SegmentationParams) -> tuple[np.ndarray, int, int]:
    """Mask of points inside the workspace that have normally spaced neighbours."""
    points = cloud.points_m
    kept = ((points >= params.workspace_min_m) & (points <= params.workspace_max_m)).all(axis=1)
    outside = int((~kept).sum())
    inside = np.flatnonzero(kept)
    if params.outlier_ratio > 0 and len(inside) > params.outlier_neighbours:
        selected = points[inside]
        distance, _ = cKDTree(selected).query(
            selected, k=params.outlier_neighbours + 1, workers=-1
        )
        # Spacing grows with range, so compare in units of the local pixel size.
        spacing = distance[:, 1:].mean(axis=1) / pixel_footprint(cloud, selected)
        kept[inside[spacing > params.outlier_ratio * np.median(spacing)]] = False
    return kept, outside, len(points) - outside - int(kept.sum())


def voxel_average(points: np.ndarray, size: float) -> np.ndarray:
    if size <= 0:
        return points
    cells = np.floor((points - points.min(axis=0)) / size).astype(np.int64)
    shape = cells.max(axis=0) + 1
    keys = (cells[:, 0] * shape[1] + cells[:, 1]) * shape[2] + cells[:, 2]
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    return np.column_stack(
        [np.bincount(inverse, points[:, axis]) / counts for axis in range(3)]
    )


def fit_plane(points: np.ndarray, viewpoint: np.ndarray) -> tuple[np.ndarray, float]:
    """Total least squares plane with its normal facing ``viewpoint``."""
    centre = points.mean(axis=0)
    centred = points - centre
    normal = np.linalg.eigh(centred.T @ centred)[1][:, 0]
    if normal @ (viewpoint - centre) < 0:
        normal = -normal
    return normal, float(-normal @ centre)


def measure_noise(points: np.ndarray, rng: np.random.Generator) -> float:
    """Typical distance of points from their locally fitted plane (one sigma).

    Neighbourhoods across an edge are rough for another reason, so the median is used.
    """
    chosen = points[rng.permutation(len(points))[:500]]
    _, index = cKDTree(points).query(chosen, k=min(300, max(20, len(points) // 200)), workers=-1)
    local = points[index] - points[index].mean(axis=1, keepdims=True)
    covariance = np.einsum("nki,nkj->nij", local, local) / (index.shape[1] - 3)
    return float(np.sqrt(np.median(np.linalg.eigvalsh(covariance)[:, 0].clip(0))))


def _normals(points: np.ndarray, neighbours: int = 20) -> np.ndarray:
    _, index = cKDTree(points).query(points, k=min(neighbours, len(points)), workers=-1)
    local = points[index] - points[index].mean(axis=1, keepdims=True)
    return np.linalg.eigh(np.einsum("nki,nkj->nij", local, local))[1][:, :, 0]


def _ransac_plane(points, normals, viewpoint, params, threshold, rng):
    """Best plane by consensus in distance and normal, then refined on its inliers."""
    cosine = np.cos(np.radians(params.normal_angle_deg))
    subset = rng.permutation(len(points))[: params.ransac_sample]
    sample, sample_normals = points[subset], normals[subset]
    corners = sample[rng.integers(0, len(sample), (params.ransac_iterations, 3))]
    candidates = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.linalg.norm(candidates, axis=1)
    usable = length > 1e-9
    candidates = candidates[usable] / length[usable, None]
    offsets = -np.einsum("ij,ij->i", candidates, corners[usable, 0])
    if not len(candidates):
        return None
    votes = (np.abs(sample @ candidates.T + offsets) < threshold) & (
        np.abs(sample_normals @ candidates.T) > cosine
    )
    best = int(votes.sum(axis=0).argmax())
    normal, offset = candidates[best], offsets[best]
    for _ in range(5):
        inliers = (np.abs(points @ normal + offset) < threshold) & (
            np.abs(normals @ normal) > cosine
        )
        if inliers.sum() < params.min_plane_voxels:
            return None
        normal, offset = fit_plane(points[inliers], viewpoint)
    return normal, offset, inliers


def _link_distance(cloud, points, normal, viewpoint, params) -> float:
    """Largest gap inside one surface; samples are sparser far away and at an angle."""
    rays = viewpoint - points
    cosine = np.abs(rays @ normal) / np.linalg.norm(rays, axis=1)
    spacing = pixel_footprint(cloud, points) / cosine.clip(0.1)
    return float(max(3 * params.voxel_size_m, 2 * np.percentile(spacing, 95)))


def _components(points: np.ndarray, radius: float) -> list[np.ndarray]:
    pairs = cKDTree(points).query_pairs(radius, output_type="ndarray")
    graph = coo_matrix(
        (np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])), shape=(len(points),) * 2
    )
    _, labels = connected_components(graph, directed=False)
    return [np.flatnonzero(labels == label) for label in np.unique(labels)]


def _describe(cloud, index, normal, offset, viewpoint, cell) -> dict:
    points = cloud.points_m[index]
    residual = points @ normal + offset
    centroid = points.mean(axis=0)
    centred = points - centroid
    axes = np.linalg.eigh(centred.T @ centred)[1][:, :0:-1].T
    flat = centred @ axes.T
    low, high = flat.min(axis=0), flat.max(axis=0)
    cells = np.unique(np.floor((flat - low) / cell).astype(np.int64), axis=0)
    rectangle = np.prod(np.ceil((high - low) / cell).clip(1))
    rays = viewpoint - points
    cosines = rays @ normal / np.linalg.norm(rays, axis=1)
    return dict(
        normal=normal, offset_m=float(offset), centroid_m=centroid, extent_axes=axes,
        extent_m=tuple((high - low).tolist()), point_indices=index,
        rms_residual_m=float(np.sqrt((residual**2).mean())),
        p95_residual_m=float(np.percentile(np.abs(residual), 95)),
        fill_ratio=float(min(1.0, len(cells) / rectangle)),
        view_cosine=float(np.median(cosines)),
    )


def segment_planes(cloud: PointCloud, params: SegmentationParams) -> Segmentation:
    """Split a world-frame cloud into connected planar surfaces."""
    if cloud.frame.convention is not FrameConvention.WORLD:
        raise CaptureError(ReasonCode.INVALID_FRAME, "segmentation needs a world-frame cloud")
    viewpoint = sensor_position(cloud)
    kept, outside, outliers = clean(cloud, params)
    raw_index = np.flatnonzero(kept)
    raw = cloud.points_m[raw_index]
    if len(raw) < params.min_plane_voxels:
        return Segmentation((), kept, outside, outliers, 0.0, params.min_plane_threshold_m)

    rng = np.random.default_rng(params.seed)
    noise = measure_noise(raw, rng)
    threshold = float(
        np.clip(3 * noise, params.min_plane_threshold_m, params.max_plane_threshold_m)
    )
    coarse = voxel_average(raw, params.voxel_size_m)
    normals = _normals(coarse)
    pool = np.ones(len(coarse), dtype=bool)
    found = []
    for _ in range(params.max_planes):
        index = np.flatnonzero(pool)
        if len(index) < params.min_plane_voxels:
            break
        plane = _ransac_plane(coarse[index], normals[index], viewpoint, params, threshold, rng)
        if plane is None:
            break
        normal, offset, inliers = plane
        surface = coarse[index[inliers]]
        link = _link_distance(cloud, surface, normal, viewpoint, params)
        for part in _components(surface, link):
            if len(part) >= params.min_plane_voxels:
                members = surface[part]
                found.append((*fit_plane(members, viewpoint), members, link))
        pool[index[inliers]] = False
    if not found:
        return Segmentation((), kept, outside, outliers, noise, threshold)

    # Give each raw point to its closest nearby plane, then refit on raw points that
    # belong clearly to one plane: those in a corner would bend both fits.
    distances = np.full((len(raw), len(found)), np.inf)
    for column, (normal, offset, members, link) in enumerate(found):
        distance = np.abs(raw @ normal + offset)
        close = np.flatnonzero(distance < threshold)
        reach, _ = cKDTree(members).query(raw[close], distance_upper_bound=link, workers=-1)
        near = close[np.isfinite(reach)]
        distances[near, column] = distance[near]
    owner = np.where(np.isfinite(distances).any(axis=1), distances.argmin(axis=1), -1)
    clear = np.isfinite(distances).sum(axis=1) == 1

    described = []
    for column in range(len(found)):
        own = owner == column
        fit_points = raw[own & clear]
        if len(fit_points) < params.min_plane_voxels:
            continue
        normal, offset = fit_plane(fit_points, viewpoint)
        entry = _describe(cloud, raw_index[own], normal, offset, viewpoint, found[column][3])
        if entry["view_cosine"] >= params.min_view_cosine:
            described.append(entry)
    described.sort(key=lambda entry: -len(entry["point_indices"]))
    support = _support_surfaces(described, raw, threshold)
    return Segmentation(
        tuple(
            PlaneSegment(segment_id=number, is_support=number in support, **entry)
            for number, entry in enumerate(described)
        ),
        kept, outside, outliers, noise, threshold,
    )


def _support_surfaces(described: list[dict], raw: np.ndarray, threshold: float) -> set[int]:
    """The table or fixture: the lowest horizontal plane, with everything above it.

    If no table is visible, the lowest face of the part is taken instead and its
    seams are lost, so a view must include some of the table.
    """
    level = [
        number for number, entry in enumerate(described)
        if entry["normal"][2] > 0.98
        and (raw @ entry["normal"] + entry["offset_m"] > -2 * threshold).mean() > 0.98
    ]
    if not level:
        return set()
    lowest = min(level, key=lambda number: described[number]["centroid_m"][2])
    height = described[lowest]["centroid_m"][2]
    return {n for n in level if described[n]["centroid_m"][2] < height + threshold}
