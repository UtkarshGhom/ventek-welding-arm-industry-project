"""Write point clouds as binary PLY for offline viewing (MeshLab, CloudCompare, ...).

From the package root, with the root on PYTHONPATH:
    python -m src.team5_vision.ply_export <capture_dir> <output_dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .pointcloud import PointCloud
from .reconstruction import reconstruct
from .sources import ReplayCaptureSource

_AXES = {
    "optical": "+X right, +Y down, +Z forward",
    "world": "right-handed, +Z up",
}


def write_ply(cloud: PointCloud, path: "str | Path") -> Path:
    """Write ``cloud``, replacing ``path``. Coordinates stay in metres and float64."""
    path = Path(path)
    if path.suffix.lower() != ".ply":
        raise ValueError(f"{path} must end in .ply")
    comments = {
        "units": "metres",
        "frame_id": cloud.frame.frame_id,
        "axes": _AXES[cloud.frame.convention.value],
        "capture_id": cloud.capture_id,
        "source_type": cloud.source_type.value,
        "clock_domain": cloud.time.clock_domain.value,
        "stamp_ns": cloud.time.stamp_ns,
        "calibration_status": cloud.calibration_status.value,
        "processing": list(cloud.processing),
    }
    fields = [("x", "<f8"), ("y", "<f8"), ("z", "<f8")]
    if cloud.pixels_uv is not None:
        fields += [("u", "<i4"), ("v", "<i4")]
    vertices = np.empty(cloud.point_count, dtype=fields)
    for axis, name in enumerate("xyz"):
        vertices[name] = cloud.points_m[:, axis]
    if cloud.pixels_uv is not None:
        vertices["u"], vertices["v"] = cloud.pixels_uv.T
    ply_types = {"<f8": "double", "<i4": "int"}
    header = [
        "ply",
        "format binary_little_endian 1.0",
        # JSON escapes line breaks, so a value cannot add its own header lines.
        *(f"comment {key} {json.dumps(value)}" for key, value in comments.items()),
        f"element vertex {cloud.point_count}",
        *(f"property {ply_types[kind]} {name}" for name, kind in fields),
        "end_header\n",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("\n".join(header).encode("ascii") + vertices.tobytes())
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconstruct a capture and export PLY files.")
    parser.add_argument("capture_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    arguments = parser.parse_args()
    result = reconstruct(ReplayCaptureSource(arguments.capture_dir).capture())
    name = arguments.capture_dir.resolve().name
    for cloud, label in ((result.camera_cloud, "camera"), (result.world_cloud, "world")):
        print(write_ply(cloud, arguments.output_dir / f"{name}_{label}.ply"))
    print(json.dumps(result.diagnostics.to_dict(), indent=2))


if __name__ == "__main__":
    main()
