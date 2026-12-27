"""Deterministic synthetic T-joint captures for Team 5 tests.

The geometry is the T-joint in ``scripts/generate_cell_assets.py``: a
240 x 120 x 10 mm base plate with a 10 mm thick, 70 mm high web along +X, resting
on a plane. ``test_synthetic_scenes.py`` checks it against the checked-in STL.

Captures go to ``<output>/<case>/`` and true seams to
``<output>/ground_truth/<case>.json``. Nothing in a capture refers to its truth.

Regenerate with the package root on PYTHONPATH (existing files are overwritten):
    PYTHONPATH=. python tests/team5/synthetic_scenes.py tests/team5/fixtures
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.team5_vision.sources.replay import MANIFEST_NAME, MANIFEST_VERSION, manifest_digest

# T-joint in its own part frame: X along the seams, Z up, origin under the plate.
HALF_LENGTH = 0.120
PLATE = np.array([[-HALF_LENGTH, -0.060, 0.0], [HALF_LENGTH, 0.060, 0.010]])
WEB = np.array([[-HALF_LENGTH, -0.005, 0.010], [HALF_LENGTH, 0.005, 0.080]])
SEAMS_PART = {
    "positive_y": np.array([[-HALF_LENGTH, 0.005, 0.010], [HALF_LENGTH, 0.005, 0.010]]),
    "negative_y": np.array([[-HALF_LENGTH, -0.005, 0.010], [HALF_LENGTH, -0.005, 0.010]]),
}
PART_ORIGIN = np.array([0.55, 0.0, 0.775])  # part_frame in assembly_world

WIDTH, HEIGHT = 160, 120
HFOV_RAD = 1.204  # simulated camera in urdf/tool/welding_torch.urdf.xacro
CAMERA_DISTANCE = 0.32
STAMP_NS = 1_000_000_000


@dataclass(frozen=True, eq=False)
class Case:
    name: str
    shift_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw_rad: float = 0.0
    noise_sigma_m: float = 0.0
    keep_fraction: float = 1.0
    seed: int = 0
    boxes: tuple = (PLATE, WEB)  # part-frame solids, as [minimum, maximum]
    seams: tuple[str, ...] = ("positive_y", "negative_y")
    edge_artefacts: bool = False
    outlier_fraction: float = 0.0


CASES = (
    Case("tjoint_nominal"),
    Case("tjoint_translated", shift_m=(0.020, -0.015, 0.0)),
    Case("tjoint_rotated", yaw_rad=math.radians(15.0)),
    Case("tjoint_noisy", noise_sigma_m=0.001, keep_fraction=0.98, seed=5),
    Case("tjoint_insufficient_depth", keep_fraction=0.04, seed=6),
)

# Harder scenes. They are generated on demand and not stored in Git.
CHALLENGES = (
    Case("edge_artefacts", noise_sigma_m=0.001, seed=11, edge_artefacts=True),
    Case("outliers", noise_sigma_m=0.001, seed=12, outlier_fraction=0.03),
    Case("raised_web", noise_sigma_m=0.001, seed=13, seams=(),
         boxes=(PLATE, WEB + [0.0, 0.0, 0.015])),
    Case("plate_only", noise_sigma_m=0.001, seed=14, seams=(), boxes=(PLATE,)),
    Case("block_only", noise_sigma_m=0.001, seed=15, seams=(),
         boxes=(np.array([[-0.10, -0.03, 0.0], [0.10, 0.03, 0.06]]),)),
    Case("occluded_middle", noise_sigma_m=0.001, seed=16,
         boxes=(PLATE, WEB, np.array([[-0.02, 0.065, 0.071], [0.02, 0.085, 0.091]]))),
    Case("clamp_on_plate", noise_sigma_m=0.001, seed=17,
         boxes=(PLATE, WEB, np.array([[0.04, 0.005, 0.010], [0.08, 0.045, 0.040]]))),
)


def intrinsics(width: int = WIDTH, height: int = HEIGHT) -> dict:
    focal = (width / 2) / math.tan(HFOV_RAD / 2)
    return {
        "width": width, "height": height, "fx": focal, "fy": focal,
        "cx": (width - 1) / 2, "cy": (height - 1) / 2,
    }


def world_from_part(case: Case) -> np.ndarray:
    c, s = math.cos(case.yaw_rad), math.sin(case.yaw_rad)
    pose = np.eye(4)
    pose[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    pose[:3, 3] = PART_ORIGIN + case.shift_m
    return pose


def world_from_optical() -> np.ndarray:
    """Fixed view from the +Y side, 45 degrees above horizontal.

    It looks at the nominal part, not at the shifted one, so a displaced part
    really does appear displaced. This is a free camera, not a robot pose.
    """
    target = PART_ORIGIN + [0.0, 0.005, 0.010]
    forward = np.array([0.0, -math.sqrt(0.5), -math.sqrt(0.5)])
    right = np.array([-1.0, 0.0, 0.0])
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([right, np.cross(forward, right), forward])
    pose[:3, 3] = target - CAMERA_DISTANCE * forward
    return pose


def _box_hits(origin: np.ndarray, rays: np.ndarray, box: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        near_far = np.sort((box[:, None, :] - origin) / rays, axis=0)
    enter = np.nanmax(near_far[0], axis=-1)
    leave = np.nanmin(near_far[1], axis=-1)
    return np.where((enter <= leave) & (enter > 0), enter, np.inf)


def cast_depth(pixels: np.ndarray, camera: dict, case: Case) -> np.ndarray:
    """Exact optical-axis depth at an (N, 2) array of (u, v) positions."""
    rays = np.column_stack([
        (pixels[:, 0] - camera["cx"]) / camera["fx"],
        (pixels[:, 1] - camera["cy"]) / camera["fy"],
        np.ones(len(pixels)),
    ])
    # With ray z = 1 in the optical frame, the ray parameter is the optical depth.
    part_from_optical = np.linalg.inv(world_from_part(case)) @ world_from_optical()
    origin = part_from_optical[:3, 3]
    rays = rays @ part_from_optical[:3, :3].T
    with np.errstate(divide="ignore"):
        support = -origin[2] / rays[:, 2]
    support = np.where(support > 0, support, np.inf)
    return np.minimum.reduce(
        [support, *(_box_hits(origin, rays, box) for box in case.boxes)]
    )


def render(case: Case, width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    v, u = np.mgrid[0:height, 0:width]
    pixels = np.column_stack([u.ravel(), v.ravel()]).astype(float)
    depth = cast_depth(pixels, intrinsics(width, height), case).reshape(height, width)
    rng = np.random.default_rng(case.seed)
    if case.noise_sigma_m:
        depth = depth + rng.normal(0.0, case.noise_sigma_m, depth.shape)
    if case.keep_fraction < 1:
        depth = np.where(rng.random(depth.shape) < case.keep_fraction, depth, 0.0)
    if case.edge_artefacts:
        # Pixels on a depth step report a mixture of foreground and background.
        for axis in (0, 1):
            beyond = np.roll(depth, -1, axis)
            step = np.abs(beyond - depth) > 0.005
            step[(-1, slice(None)) if axis == 0 else (slice(None), -1)] = False
            depth = np.where(step, depth + rng.random(depth.shape) * (beyond - depth), depth)
    if case.outlier_fraction:
        wrong = rng.random(depth.shape) < case.outlier_fraction
        depth = np.where(wrong, rng.uniform(0.2, 0.7, depth.shape), depth)
    return depth.astype("<f4")


def _npy_bytes(array: np.ndarray) -> bytes:
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=False)
    return stream.getvalue()


def build_manifest(
    case: Case, depth_bytes: bytes, width: int = WIDTH, height: int = HEIGHT
) -> dict:
    def calibration(calibration_id: str) -> dict:
        return {
            "calibration_id": calibration_id, "status": "UNVERIFIED", "provenance": "synthetic",
        }

    def time() -> dict:
        return {"clock_domain": "simulation", "stamp_ns": STAMP_NS}

    optical = {"frame_id": "camera_optical_frame", "convention": "optical"}
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "capture_id": case.name,
        "source_type": "synthetic",
        "capture_time": time(),
        "sensor_frame": optical,
        "depth": {
            "file": "depth.npy", "sha256": hashlib.sha256(depth_bytes).hexdigest(),
            "dtype": "float32", "shape": [height, width], "units": "m",
            "semantics": "optical_axis_z",
        },
        "intrinsics": {
            "model": "pinhole_rectified", **intrinsics(width, height),
            "calibration": calibration(f"synthetic-pinhole-{width}x{height}"),
        },
        "world_from_sensor": {
            "parent": {"frame_id": "assembly_world", "convention": "world"},
            "child": dict(optical),
            "matrix": world_from_optical().tolist(),
            "time": time(),
            "calibration": calibration("synthetic-free-camera-pose"),
        },
    }
    manifest["manifest_sha256"] = manifest_digest(manifest)
    return manifest


def _visible_segments(case: Case, world: np.ndarray) -> list:
    """Parts of a true seam that the camera sees, sampled every 0.5 mm."""
    fraction = np.linspace(0, 1, 481)
    points = world[0] + fraction[:, None] * (world[1] - world[0])
    optical_from_world = np.linalg.inv(world_from_optical())
    x, y, z = (points @ optical_from_world[:3, :3].T + optical_from_world[:3, 3]).T
    camera = intrinsics()
    pixels = np.column_stack(
        [x / z * camera["fx"] + camera["cx"], y / z * camera["fy"] + camera["cy"]]
    )
    seen = np.flatnonzero(np.abs(cast_depth(pixels, camera, case) - z) < 1e-6)
    groups = np.split(seen, np.flatnonzero(np.diff(seen) > 2) + 1) if len(seen) else []
    return [points[[group[0], group[-1]]].tolist() for group in groups if len(group) > 1]


def ground_truth(case: Case) -> dict:
    pose = world_from_part(case)
    seams = {}
    for name in case.seams:
        part_points = SEAMS_PART[name]
        world = part_points @ pose[:3, :3].T + pose[:3, 3]
        seams[name] = {
            "endpoints_part_frame_m": part_points.tolist(),
            "endpoints_assembly_world_m": world.tolist(),
            "length_m": 2 * HALF_LENGTH,
            # The web hides the -Y seam from this viewpoint.
            "geometrically_visible": name == "positive_y",
        }
        if case in CHALLENGES:
            seams[name]["visible_segments_assembly_world_m"] = _visible_segments(case, world)
    return {
        "warning": "Evaluation only. Perception code must never read this file.",
        "capture_id": case.name,
        "world_from_part": pose.tolist(),
        "noise_sigma_m": case.noise_sigma_m,
        "keep_fraction": case.keep_fraction,
        "seed": case.seed,
        "seams": seams,
    }


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, indent=2) + "\n").encode("utf-8"))


def write_case(case: Case, output: Path, width: int = WIDTH, height: int = HEIGHT) -> Path:
    depth_bytes = _npy_bytes(render(case, width, height))
    capture_dir = Path(output) / case.name
    _write_json(capture_dir / MANIFEST_NAME, build_manifest(case, depth_bytes, width, height))
    (capture_dir / "depth.npy").write_bytes(depth_bytes)
    _write_json(Path(output) / "ground_truth" / f"{case.name}.json", ground_truth(case))
    return capture_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write the synthetic T-joint captures.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, nargs=2, default=(WIDTH, HEIGHT),
                        metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--challenges", action="store_true", help="add the harder scenes")
    arguments = parser.parse_args()
    for item in CASES + (CHALLENGES if arguments.challenges else ()):
        print(write_case(item, arguments.output, *arguments.size))
