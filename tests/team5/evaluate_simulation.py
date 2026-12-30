"""Evaluate captures recorded from Gazebo with scripts/team5_simulation_capture.py.

    PYTHONPATH=. python tests/team5/evaluate_simulation.py <recording_dir> --output <dir>

For every capture: replay, reconstruction and seam detection exactly as offline, then a
comparison with references the detector never sees: the project's meshes and URDF,
Gazebo's own point cloud, and Gazebo's own link poses. Writes the demo pictures and
summary.json. Results describe a simulated camera, not a physical one.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gazebo_cell as cell  # noqa: E402

from scripts import team5_seam_demo as demo  # noqa: E402
from src.team5_vision.reconstruction import back_project, reconstruct  # noqa: E402
from src.team5_vision.seam_detection import detect_seams  # noqa: E402
from src.team5_vision.segmentation import SegmentationParams, segment_planes  # noqa: E402
from src.team5_vision.sources import ReplayCaptureSource  # noqa: E402
from src.team5_vision.sources.ros_messages import BODY_FROM_OPTICAL  # noqa: E402

FIXED = ("welding_table", "fixture_base_link", "part_frame",
         "clamp_1", "clamp_2", "clamp_3", "clamp_4")
ON_CAMERA = ("welding_torch_link", "link_6")
NOTE = "Simulated camera. Not evidence of physical accuracy."


def scene_triangles(camera_pose, workpiece):
    """Cell geometry as the camera sees it, with torch and flange fixed to the camera."""
    zero = cell.link_poses()[cell.CAMERA_FRAME]
    move = camera_pose @ np.linalg.inv(zero)
    tool = cell.triangles((0.0,) * 6, workpiece, ON_CAMERA)
    return np.concatenate([
        cell.triangles((0.0,) * 6, workpiece, FIXED), tool @ move[:3, :3].T + move[:3, 3],
    ])


def intrinsics_dict(camera):
    return {k: getattr(camera, k) for k in ("width", "height", "fx", "fy", "cx", "cy")}


def compare_depth(observation, triangles, pose):
    """Measured minus expected depth. Also tried with the principal point moved by half a
    pixel, because simulators differ on whether pixel 0 is centred at 0 or at 0.5."""
    result = {}
    for name, shift in (("as_published", 0.0), ("shifted_half_pixel", -0.5)):
        camera = intrinsics_dict(observation.intrinsics)
        camera["cx"], camera["cy"] = camera["cx"] + shift, camera["cy"] + shift
        expected = cell.render_depth(triangles, pose, camera)
        both = observation.valid_mask & np.isfinite(expected)
        error = (observation.depth_m[both] - expected[both]) * 1000
        result[name] = {
            "pixels": int(both.sum()), "median_mm": float(np.median(error)),
            "median_absolute_mm": float(np.median(np.abs(error))),
            "p90_absolute_mm": float(np.percentile(np.abs(error), 90)),
            "over_10_mm": float((np.abs(error) > 10).mean()),
        }
    return result


def compare_points(observation, points):
    """Gazebo's point cloud against our back-projection of the same pixels."""
    if points.shape[:2] != observation.depth_m.shape:
        return {"error": f"cloud is {points.shape[:2]}, depth is {observation.depth_m.shape}"}
    cloud = back_project(observation)
    u, v = cloud.pixels_uv.T
    theirs = points[v, u].astype(float)
    usable = np.isfinite(theirs).all(axis=1)
    mine, theirs, u, v = cloud.points_m[usable], theirs[usable], u[usable], v[usable]
    if len(mine) < 100:
        return {"error": "too few common points"}
    options = {"optical": theirs, "body": theirs @ BODY_FROM_OPTICAL}
    axes = min(options, key=lambda k: np.median(np.linalg.norm(options[k] - mine, axis=1)))
    x, y, z = options[axes].T
    distance = np.linalg.norm(options[axes] - mine, axis=1) * 1000
    # Pinhole model implied by the cloud, independent of CameraInfo.
    fx, cx = np.polyfit(x / z, u, 1)
    fy, cy = np.polyfit(y / z, v, 1)
    return {
        "cloud_axes": axes, "points": len(mine),
        "median_distance_mm": float(np.median(distance)), "max_distance_mm": float(distance.max()),
        "implied_intrinsics": {"fx": float(fx), "fy": float(fy), "cx": float(cx), "cy": float(cy)},
    }


def parse_gazebo_poses(text):
    """Poses by entity name from ``gz topic -e`` text. Omitted fields are zero."""
    poses = {}
    for block in re.split(r"^pose \{", text, flags=re.MULTILINE)[1:]:
        name = re.search(r'name: "([^"]*)"', block)
        fields = {}
        for part in ("position", "orientation"):
            body = re.search(part + r" \{([^}]*)\}", block)
            fields[part] = {
                key: float(value)
                for key, value in re.findall(r"(\w): (\S+)", body.group(1) if body else "")
            }
        q = np.array([fields["orientation"].get(k, 0.0) for k in "wxyz"])
        if name is None or not q.any():
            continue
        w, xyz = q[0], q[1:]
        angle = 2 * np.arctan2(np.linalg.norm(xyz), w)
        axis = xyz / np.linalg.norm(xyz) if xyz.any() else np.array([0.0, 0.0, 1.0])
        pose = np.eye(4)
        pose[:3, :3] = cell.rotation(axis, angle)
        pose[:3, 3] = [fields["position"].get(k, 0.0) for k in "xyz"]
        poses[name.group(1)] = pose
    return poses


def compare_pose(observation, text):
    """Camera pose in TF against the simulated one. TF only repeats joint commands."""
    poses = parse_gazebo_poses(text)
    if "link_6" not in poses:
        return {"error": f"no link_6 among {sorted(poses)}"}
    zero = cell.link_poses()
    mount = np.linalg.inv(zero["link_6"]) @ zero[cell.CAMERA_FRAME]
    actual = poses.get("ventek_welding_cell", np.eye(4)) @ poses["link_6"] @ mount
    claimed = observation.world_from_sensor.parent_from_child
    turn = actual[:3, :3].T @ claimed[:3, :3]
    return {
        "translation_error_mm": float(np.linalg.norm(actual[:3, 3] - claimed[:3, 3]) * 1000),
        "rotation_error_deg": float(np.degrees(np.arctan2(
            np.linalg.norm([turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0],
                            turn[1, 0] - turn[0, 1]]), np.trace(turn) - 1))),
    }


def reference(observation, workpiece, triangles, pose):
    camera = intrinsics_dict(observation.intrinsics)
    seams = {}
    for name, ends in cell.seams_world(workpiece).items():
        parts = cell.visible_segments(ends, triangles, pose, camera)
        seams[name] = {
            "endpoints_assembly_world_m": ends.tolist(), "geometrically_visible": bool(parts),
            "visible_segments_assembly_world_m": [p.tolist() for p in parts],
        }
    return {"note": NOTE, "warning": "Evaluation only.", "workpiece": workpiece, "seams": seams}


def evaluate_capture(folder, output, workpiece, poses_text, ply):
    started = time.perf_counter()
    observation = ReplayCaptureSource(folder).capture()
    replayed = time.perf_counter()
    cloud = reconstruct(observation).world_cloud
    rebuilt = time.perf_counter()
    segment_planes(cloud, SegmentationParams())
    segmented = time.perf_counter()
    detected = detect_seams(cloud).processing_time_s

    pose = observation.world_from_sensor.parent_from_child
    triangles = scene_triangles(pose, workpiece)
    result = {
        "depth_coverage": observation.quality.coverage,
        "time_ms": {
            "replay": (replayed - started) * 1000, "reconstruction": (rebuilt - replayed) * 1000,
            "segmentation": (segmented - rebuilt) * 1000,
            "seam_search": max(0.0, detected - (segmented - rebuilt)) * 1000,
        },
        "depth_vs_mesh": compare_depth(observation, triangles, pose),
    }
    if (folder / "points.npy").exists():
        points = np.load(folder / "points.npy", allow_pickle=False)
        result["gazebo_cloud"] = compare_points(observation, points)
    if poses_text:
        result["tf_vs_gazebo_pose"] = compare_pose(observation, poses_text)
    truth = output / "reference" / f"{folder.name}.json"
    truth.parent.mkdir(parents=True, exist_ok=True)
    demo.write_json(truth, reference(observation, workpiece, triangles, pose))
    _, result["seams"] = demo.run(folder, output, truth, ply=ply)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recording", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workpiece", choices=sorted(cell.WORKPIECES),
                        help="default: the one written down while recording")
    arguments = parser.parse_args()
    session = arguments.recording / "session.json"
    recorded = json.loads(session.read_text(encoding="utf-8")) if session.exists() else {}
    workpiece = arguments.workpiece or recorded.get("workpiece")
    if workpiece is None:
        parser.error("no session.json; state --workpiece")
    poses = arguments.recording / "gazebo_poses.txt"
    poses_text = poses.read_text(encoding="utf-8") if poses.exists() else None
    folders = sorted(p.parent for p in arguments.recording.glob("*/manifest.json"))
    if not folders:
        parser.error("no captures found")
    captures = {
        folder.name: evaluate_capture(folder, arguments.output, workpiece, poses_text, i == 0)
        for i, folder in enumerate(folders)
    }
    matches = [m for c in captures.values() for m in c["seams"]["matches"]]
    ends = [m[k] for m in matches for k in ("start_error_mm", "end_error_mm")]
    summary = {
        "note": NOTE, "workpiece": workpiece, "captures": captures,
        "refused_while_recording": recorded.get("refused", []),
        "latency_sim_ms": [c["latency_sim_ms"] for c in recorded.get("captures", [])],
        "median_time_ms": {
            key: float(np.median([c["time_ms"][key] for c in captures.values()]))
            for key in ("replay", "reconstruction", "segmentation", "seam_search")
        },
        "endpoint_error_mm": {
            "median": float(np.median(ends)), "max": float(max(ends))} if ends else None,
        "found": len(matches),
        "missed": sum(len(c["seams"]["missed"]) for c in captures.values()),
        "false_candidates": sum(len(c["seams"]["false_positives"]) for c in captures.values()),
    }
    demo.write_json(arguments.output / "summary.json", summary)
    print("\n" + NOTE)
    print(json.dumps({k: v for k, v in summary.items() if k != "captures"}, indent=2))
    first = next(iter(captures.values()))
    print(json.dumps({k: first[k] for k in ("depth_vs_mesh", "gazebo_cloud", "tf_vs_gazebo_pose")
                      if k in first}, indent=2))


if __name__ == "__main__":
    main()
