"""Reference model of the simulated KUKA cell, built from the project's URDF and meshes.

Evaluation and rehearsal only. It answers "what should the Gazebo camera see from
this pose?" without Gazebo. Production code must never import it. A depth image made
here is NOT a Gazebo capture and proves nothing about the live integration.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ElementTree
from functools import lru_cache
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[2]
URDF = PKG_ROOT / "urdf" / "welding_cell" / "welding_cell.urdf"
JOINTS = tuple(f"joint_a{i}" for i in range(1, 7))
WORKPIECES = {"nominal": "workpiece_nominal", "t_joint": "workpiece_t_joint"}
CAMERA_FRAME = "camera_optical_frame"

# Weldable inside corners in the part frame, from the box dimensions in the STL files.
_T = 0.120
SEAMS_PART = {
    "t_joint": {
        "positive_y": [[-_T, 0.005, 0.010], [_T, 0.005, 0.010]],
        "negative_y": [[-_T, -0.005, 0.010], [_T, -0.005, 0.010]],
    },
    "nominal": {
        "inner_negative_y": [[-0.110, -0.0525, 0.010], [0.110, -0.0525, 0.010]],
        "inner_positive_y": [[-0.110, 0.0525, 0.010], [0.110, 0.0525, 0.010]],
        "inner_negative_x": [[-0.110, -0.0525, 0.010], [-0.110, 0.0525, 0.010]],
        "inner_positive_x": [[0.110, -0.0525, 0.010], [0.110, 0.0525, 0.010]],
        "corner_nn": [[-0.110, -0.0525, 0.010], [-0.110, -0.0525, 0.080]],
        "corner_np": [[-0.110, 0.0525, 0.010], [-0.110, 0.0525, 0.080]],
        "corner_pn": [[0.110, -0.0525, 0.010], [0.110, -0.0525, 0.080]],
        "corner_pp": [[0.110, 0.0525, 0.010], [0.110, 0.0525, 0.080]],
    },
}


def rotation(axis, angle: float) -> np.ndarray:
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=float)
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def _origin(element) -> np.ndarray:
    origin = element.find("origin")
    pose = np.eye(4)
    if origin is not None:
        roll, pitch, yaw = map(float, origin.get("rpy", "0 0 0").split())
        pose[:3, :3] = (
            rotation((0, 0, 1), yaw) @ rotation((0, 1, 0), pitch) @ rotation((1, 0, 0), roll)
        )
        pose[:3, 3] = list(map(float, origin.get("xyz", "0 0 0").split()))
    return pose


@lru_cache
def _robot():
    return ElementTree.parse(URDF).getroot()


@lru_cache
def read_stl(path: Path) -> np.ndarray:
    data = path.read_bytes()
    layout = [("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]
    count = int.from_bytes(data[80:84], "little")
    return np.frombuffer(data, layout, count, 84)["vertices"].astype(float)


def link_poses(joints=(0.0,) * 6) -> dict:
    """world_from_link for every link, by forward kinematics."""
    angles = dict(zip(JOINTS, joints))
    by_parent = {}
    for joint in _robot().findall("joint"):
        by_parent.setdefault(joint.find("parent").get("link"), []).append(joint)
    poses, queue = {"world": np.eye(4)}, ["world"]
    while queue:
        parent = queue.pop()
        for joint in by_parent.get(parent, ()):
            pose = poses[parent] @ _origin(joint)
            if joint.get("type") != "fixed":
                axis = list(map(float, joint.find("axis").get("xyz").split()))
                turn = np.eye(4)
                turn[:3, :3] = rotation(axis, angles[joint.get("name")])
                pose = pose @ turn
            child = joint.find("child").get("link")
            poses[child] = pose
            queue.append(child)
    return poses


def joint_limits() -> np.ndarray:
    found = {j.get("name"): j.find("limit") for j in _robot().findall("joint")}
    return np.array([[float(found[n].get(k)) for k in ("lower", "upper")] for n in JOINTS])


def triangles(joints, workpiece: str = "t_joint", links=None) -> np.ndarray:
    """World-frame collision triangles. The camera's own housing is left out."""
    poses, found = link_poses(joints), []
    for link in _robot().findall("link"):
        name = link.get("name")
        if name == "camera_link" or (links is not None and name not in links):
            continue
        for shape in link.findall("collision"):
            mesh = shape.find("geometry/mesh")
            if mesh is None:
                continue
            file = mesh.get("filename").split("ventek_autonomous_welding/", 1)[1]
            file = file.replace(WORKPIECES["nominal"], WORKPIECES[workpiece])
            pose = poses[name] @ _origin(shape)
            found.append(read_stl(PKG_ROOT / file) @ pose[:3, :3].T + pose[:3, 3])
    return np.concatenate(found)


def _clip_near(polygon: np.ndarray, near: float) -> np.ndarray:
    kept = []
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        if a[2] >= near:
            kept.append(a)
        if (a[2] >= near) != (b[2] >= near):
            kept.append(a + (near - a[2]) / (b[2] - a[2]) * (b - a))
    return np.array(kept)


def render_depth(
    world_triangles: np.ndarray, world_from_camera: np.ndarray, camera: dict,
    near: float = 0.05, far: float = 4.0, floor: bool = True,
) -> np.ndarray:
    """Optical-axis depth image; +inf where nothing is within range, as in Gazebo."""
    width, height = camera["width"], camera["height"]
    inverse_depth = np.zeros((height, width))
    v, u = np.mgrid[0:height, 0:width]
    x = (u - camera["cx"]) / camera["fx"]
    y = (v - camera["cy"]) / camera["fy"]
    origin, turn = world_from_camera[:3, 3], world_from_camera[:3, :3]
    if floor:
        down = turn[2, 0] * x + turn[2, 1] * y + turn[2, 2]
        inverse_depth = np.maximum(0, -down / origin[2])
    local = (world_triangles - origin) @ turn
    for triangle in local[local[:, :, 2].max(axis=1) > near]:
        normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        size = np.linalg.norm(normal)
        polygon = _clip_near(triangle, near)
        if size < 1e-12 or len(polygon) < 3:
            continue
        normal /= size
        offset = normal @ triangle[0]
        if abs(offset) < 1e-9:
            continue
        px = polygon[:, 0] / polygon[:, 2] * camera["fx"] + camera["cx"]
        py = polygon[:, 1] / polygon[:, 2] * camera["fy"] + camera["cy"]
        left, right = max(0, math.ceil(px.min())), min(width - 1, math.floor(px.max()))
        top, bottom = max(0, math.ceil(py.min())), min(height - 1, math.floor(py.max()))
        if left > right or top > bottom:
            continue
        window = np.s_[top:bottom + 1, left:right + 1]
        uu, vv = u[window], v[window]
        sides = [
            (bx - ax) * (vv - ay) - (by - ay) * (uu - ax)
            for ax, ay, bx, by in zip(px, py, np.roll(px, -1), np.roll(py, -1))
        ]
        inside = np.all([s >= -1e-9 for s in sides], axis=0)
        inside |= np.all([s <= 1e-9 for s in sides], axis=0)
        value = (normal[0] * x[window] + normal[1] * y[window] + normal[2]) / offset
        inverse_depth[window] = np.where(
            inside, np.maximum(inverse_depth[window], value), inverse_depth[window]
        )
    with np.errstate(divide="ignore"):
        depth = 1 / inverse_depth
    return np.where((depth >= near) & (depth <= far), depth, np.inf)


def simulated_camera(width: int = 640, height: int = 480) -> dict:
    """Pinhole model of the camera in the Xacro, with integers at pixel centres."""
    focal = (width / 2) / math.tan(1.204 / 2)
    return {"width": width, "height": height, "fx": focal, "fy": focal,
            "cx": (width - 1) / 2, "cy": (height - 1) / 2}


def seams_world(workpiece: str) -> dict:
    pose = link_poses()["part_frame"]
    return {
        name: np.array(ends) @ pose[:3, :3].T + pose[:3, 3]
        for name, ends in SEAMS_PART[workpiece].items()
    }


def visible_segments(ends, world_triangles, world_from_camera, camera) -> list:
    """Stretches of a seam inside the image and not hidden, sampled every 0.5 mm."""
    count = int(round(np.linalg.norm(ends[1] - ends[0]) / 0.0005)) + 1
    points = ends[0] + np.linspace(0, 1, count)[:, None] * (ends[1] - ends[0])
    seen = []
    depth = render_depth(world_triangles, world_from_camera, camera)
    x, y, z = ((points - world_from_camera[:3, 3]) @ world_from_camera[:3, :3]).T
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.rint(x / z * camera["fx"] + camera["cx"])
        v = np.rint(y / z * camera["fy"] + camera["cy"])
    for i in range(count):
        if z[i] > 0 and 0 <= u[i] < camera["width"] and 0 <= v[i] < camera["height"]:
            # Tolerance: about two pixels of slant around the sampled point.
            if depth[int(v[i]), int(u[i])] > z[i] - max(0.003, 3 * z[i] / camera["fx"]):
                seen.append(i)
    groups = np.split(seen, np.flatnonzero(np.diff(seen) > 4) + 1) if seen else []
    return [points[[int(g[0]), int(g[-1])]] for g in groups if len(g) >= 40]
