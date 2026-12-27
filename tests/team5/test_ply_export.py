"""PLY export: exact coordinates and honest labels."""

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.team5_vision.ply_export import write_ply
from src.team5_vision.reconstruction import reconstruct
from test_observation import make_observation

PKG_ROOT = Path(__file__).resolve().parents[2]


def read_ply(path):
    header, body = path.read_bytes().split(b"end_header\n", 1)
    lines = header.decode("ascii").splitlines()
    assert lines[:2] == ["ply", "format binary_little_endian 1.0"]
    comments = dict(line.split(" ", 2)[1:] for line in lines if line.startswith("comment "))
    types = {"double": "<f8", "int": "<i4"}
    layout = [(line.split()[2], types[line.split()[1]])
              for line in lines if line.startswith("property ")]
    count = int(next(line for line in lines if line.startswith("element vertex")).split()[2])
    vertices = np.frombuffer(body, dtype=layout)
    assert len(vertices) == count
    return {key: json.loads(value) for key, value in comments.items()}, vertices


@pytest.fixture
def result():
    return reconstruct(make_observation())


@pytest.mark.parametrize(
    "name, frame, axes",
    [("camera_cloud", "camera_optical_frame", "+X right, +Y down, +Z forward"),
     ("world_cloud", "assembly_world", "right-handed, +Z up")],
)
def test_round_trip(tmp_path, result, name, frame, axes):
    cloud = getattr(result, name)
    comments, vertices = read_ply(write_ply(cloud, tmp_path / "new" / "cloud.ply"))
    points = np.column_stack([vertices[axis] for axis in "xyz"])
    assert np.array_equal(points, cloud.points_m)
    assert np.array_equal(np.column_stack([vertices["u"], vertices["v"]]), cloud.pixels_uv)
    assert (comments["units"], comments["frame_id"], comments["axes"]) == ("metres", frame, axes)
    assert comments["source_type"] == "synthetic"
    assert comments["calibration_status"] == "UNVERIFIED"


def test_cloud_without_pixels(tmp_path, result):
    cloud = dataclasses.replace(result.world_cloud, pixels_uv=None)
    _, vertices = read_ply(write_ply(cloud, tmp_path / "cloud.ply"))
    assert vertices.dtype.names == ("x", "y", "z")


def test_metadata_cannot_inject_header_lines(tmp_path):
    name = "a\nelement vertex 1\nend_header\né"
    cloud = reconstruct(make_observation(capture_id=name)).world_cloud
    comments, vertices = read_ply(write_ply(cloud, tmp_path / "cloud.ply"))
    assert comments["capture_id"] == name
    assert len(vertices) == cloud.point_count


def test_other_extensions_are_refused(tmp_path, result):
    with pytest.raises(ValueError):
        write_ply(result.world_cloud, tmp_path / "depth.npy")


def test_command_line(tmp_path):
    capture = Path(__file__).resolve().parent / "fixtures" / "tjoint_nominal"
    completed = subprocess.run(
        [sys.executable, "-B", "-m", "src.team5_vision.ply_export", str(capture), str(tmp_path)],
        cwd=PKG_ROOT, capture_output=True, text=True, check=True, timeout=60,
    )
    assert '"physically_verified": false' in completed.stdout
    for frame in ("camera", "world"):
        _, vertices = read_ply(tmp_path / f"tjoint_nominal_{frame}.ply")
        assert len(vertices) == 160 * 120
