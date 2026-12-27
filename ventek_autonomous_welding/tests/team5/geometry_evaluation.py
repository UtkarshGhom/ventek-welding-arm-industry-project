"""Evaluation of reconstructions against the repository's T-joint STL.

Evaluation only: this file reads the reference mesh and the ground truth, which
production code must never do. The reference surface is intersected with rays
built directly from the manifest, without using the renderer or the reconstruction.

Results describe synthetic data. They are not evidence of physical accuracy.

With the package root on PYTHONPATH:
    PYTHONPATH=. python tests/team5/geometry_evaluation.py
"""

from __future__ import annotations

import json
import struct
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from src.team5_vision.reconstruction import reconstruct
from src.team5_vision.sources import ReplayCaptureSource

PKG_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
MESH = PKG_ROOT / "simulation" / "cell" / "meshes" / "workpiece_t_joint.stl"
NOMINAL = "tjoint_nominal"


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def mesh_triangles() -> np.ndarray:
    data = MESH.read_bytes()
    count = struct.unpack_from("<I", data, 80)[0]
    layout = [("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]
    return np.frombuffer(data, layout, count, 84)["vertices"].astype(float)


def apply(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def first_hits(origin: np.ndarray, rays: np.ndarray, triangles: np.ndarray, support_z: float):
    """Ray parameter of the nearest surface (Moller-Trumbore plus support plane)."""
    nearest = (support_z - origin[2]) / rays[:, 2]
    nearest = np.where(nearest > 0, nearest, np.inf)
    for a, b, c in triangles:
        p = np.cross(rays, c - a)
        det = p @ (b - a)
        usable = np.abs(det) > 1e-12
        inverse = np.where(usable, 1 / np.where(usable, det, 1), 0)
        s = p @ (origin - a) * inverse
        q = np.cross(origin - a, b - a)
        t = rays @ q * inverse
        distance = q @ (c - a) * inverse
        hit = usable & (s >= -1e-9) & (t >= -1e-9) & (s + t <= 1 + 1e-9) & (distance > 0)
        nearest = np.where(hit, np.minimum(nearest, distance), nearest)
    return nearest


def segment_distance(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    along = end - start
    t = np.clip((points - start) @ along / (along @ along), 0, 1)
    return np.linalg.norm(points - start - t[:, None] * along, axis=1)


def surface_distance(points: np.ndarray, triangles: np.ndarray, support_z: float) -> np.ndarray:
    """Unsigned distance to the nearest part triangle or to the support plane."""
    nearest = np.abs(points[:, 2] - support_z)
    for a, b, c in triangles:
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal)
        inside = np.ones(len(points), dtype=bool)
        edges = np.full(len(points), np.inf)
        for start, end in ((a, b), (b, c), (c, a)):
            inside &= (points - start) @ np.cross(normal, end - start) >= 0
            edges = np.minimum(edges, segment_distance(points, start, end))
        nearest = np.minimum(nearest, np.where(inside, np.abs((points - a) @ normal), edges))
    return nearest


def summary(errors: np.ndarray, scale: float = 1000.0) -> dict:
    """Statistics of non-negative errors; the default scale turns m into mm."""
    return {
        "mean": float(errors.mean() * scale),
        "rms": float(np.sqrt((errors**2).mean()) * scale),
        "max": float(errors.max() * scale),
    }


def evaluate(fixtures: Path, name: str) -> dict:
    """Reconstruct one capture and compare it with the independent reference."""
    source = ReplayCaptureSource(fixtures / name)
    result, again = reconstruct(source.capture()), reconstruct(source.capture())
    camera_points, world_points = result.camera_cloud.points_m, result.world_cloud.points_m
    pixels = result.camera_cloud.pixels_uv

    manifest = read_json(fixtures / name / "manifest.json")
    k = manifest["intrinsics"]
    pose = np.array(manifest["world_from_sensor"]["matrix"])
    truth = read_json(fixtures / "ground_truth" / f"{name}.json")
    part = np.array(truth["world_from_part"])
    nominal = np.array(
        read_json(fixtures / "ground_truth" / f"{NOMINAL}.json")["world_from_part"]
    )
    triangles, support_z = mesh_triangles(), part[2, 3]

    rays = np.column_stack([
        (pixels[:, 0] - k["cx"]) / k["fx"], (pixels[:, 1] - k["cy"]) / k["fy"],
        np.ones(len(pixels)),
    ])
    world_rays = rays @ pose[:3, :3].T
    depth = first_hits(pose[:3, 3], world_rays, apply(part, triangles), support_z)
    reference_camera = rays * depth[:, None]
    reference_world = pose[:3, 3] + world_rays * depth[:, None]

    # Independent 3x4 projection of the reconstructed world points.
    sensor_from_world = np.linalg.inv(pose)[:3]
    kmat = np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]])
    homogeneous = (
        np.column_stack([world_points, np.ones(len(world_points))]) @ (kmat @ sensor_from_world).T
    )
    reprojected = homogeneous[:, :2] / homogeneous[:, 2:]

    # Undo the known displacement: the points must then fit the nominal part.
    aligned = apply(nominal @ np.linalg.inv(part), world_points)
    nominal_triangles = apply(nominal, triangles)
    seam_gaps = {}
    for key, seam in truth["seams"].items():
        start, end = np.array(seam["endpoints_assembly_world_m"])
        inner = 0.05 * (end - start)
        seam_gaps[key] = float(
            segment_distance(world_points, start + inner, end - inner).min() * 1000
        )
    return {
        "points": len(world_points),
        "camera_error_mm": summary(np.linalg.norm(camera_points - reference_camera, axis=1)),
        "world_error_mm": summary(np.linalg.norm(world_points - reference_world, axis=1)),
        "depth_error_mm": summary(np.abs(camera_points[:, 2] - depth)),
        "surface_distance_mm": summary(
            surface_distance(world_points, apply(part, triangles), support_z)
        ),
        "displacement_undone_mm": summary(
            surface_distance(aligned, nominal_triangles, support_z)
        ),
        "displacement_ignored_mm": summary(
            surface_distance(world_points, nominal_triangles, support_z)
        ),
        "reprojection_error_px": summary(
            np.linalg.norm(reprojected - pixels, axis=1), scale=1.0
        ),
        "nearest_point_to_seam_mm": seam_gaps,
        "repeatable": (
            camera_points.tobytes() == again.camera_cloud.points_m.tobytes()
            and world_points.tobytes() == again.world_cloud.points_m.tobytes()
            and result.diagnostics == again.diagnostics
        ),
    }


def main() -> None:
    import synthetic_scenes as scenes

    accepted = [case for case in scenes.CASES if case.name != "tjoint_insufficient_depth"]
    print("SYNTHETIC DATA ONLY - not evidence of physical accuracy")
    with tempfile.TemporaryDirectory() as temporary, ThreadPoolExecutor(4) as pool:
        high = Path(temporary)
        list(pool.map(lambda case: scenes.write_case(case, high, 640, 480), accepted))
        jobs = [
            (label, folder, case.name)
            for label, folder in (("160x120", FIXTURES), ("640x480", high))
            for case in accepted
        ]
        for (label, _, name), values in zip(jobs, pool.map(lambda job: evaluate(*job[1:]), jobs)):
            print(f"\n{label} {name}")
            for key, value in values.items():
                if isinstance(value, dict):
                    value = "  ".join(f"{k}={v:.3g}" for k, v in value.items())
                print(f"  {key:26} {value}")


if __name__ == "__main__":
    main()
