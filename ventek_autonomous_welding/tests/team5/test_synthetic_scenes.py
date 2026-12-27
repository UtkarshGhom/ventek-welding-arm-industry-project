"""Checks of the synthetic data against geometry that the renderer does not use."""

import json
import struct
from pathlib import Path

import numpy as np
import pytest

import synthetic_scenes as scenes
from src.team5_vision.sources import ReplayCaptureSource

PKG_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
MESH = PKG_ROOT / "simulation" / "cell" / "meshes" / "workpiece_t_joint.stl"
CASES = {case.name: case for case in scenes.CASES}
CLEAN = ["tjoint_nominal", "tjoint_translated", "tjoint_rotated"]


@pytest.fixture(scope="module")
def triangles():
    data = MESH.read_bytes()
    count = struct.unpack_from("<I", data, 80)[0]
    records = np.frombuffer(
        data, offset=84, count=count, dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]
    )
    return records["v"].astype(float)


def truth(name):
    return json.loads((FIXTURES / "ground_truth" / f"{name}.json").read_text(encoding="utf-8"))


def mesh_depth(triangles, name, pixels):
    """Moller-Trumbore intersection in world coordinates, including the support plane.

    Uses only the stored capture metadata, the stored part pose and the STL.
    """
    manifest = json.loads((FIXTURES / name / "manifest.json").read_text(encoding="utf-8"))
    camera = manifest["intrinsics"]
    pose = np.array(manifest["world_from_sensor"]["matrix"])
    part = np.array(truth(name)["world_from_part"])
    a, b, c = np.moveaxis(triangles @ part[:3, :3].T + part[:3, 3], 1, 0)
    origin = pose[:3, 3]
    result = []
    for u, v in pixels:
        optical = [(u - camera["cx"]) / camera["fx"], (v - camera["cy"]) / camera["fy"], 1.0]
        ray = pose[:3, :3] @ optical
        p = np.cross(ray, c - a)
        det = np.einsum("ij,ij->i", b - a, p)
        usable = np.abs(det) > 1e-12
        inverse = np.where(usable, 1 / np.where(usable, det, 1), 0)
        offset = origin - a
        s = np.einsum("ij,ij->i", offset, p) * inverse
        q = np.cross(offset, b - a)
        t = q @ ray * inverse
        w = np.einsum("ij,ij->i", c - a, q) * inverse
        hit = usable & (s >= -1e-9) & (t >= -1e-9) & (s + t <= 1 + 1e-9) & (w > 0)
        support = (part[2, 3] - origin[2]) / ray[2]
        result.append(min([support, *w[hit]]) if support > 0 else min(w[hit]))
    return np.array(result)


def test_dimensions_match_the_repository_mesh(triangles):
    boxes = [triangles[i:i + 12].reshape(-1, 3) for i in (0, 12)]
    for points, expected in zip(boxes, (scenes.PLATE, scenes.WEB)):
        np.testing.assert_allclose([points.min(0), points.max(0)], expected, atol=1e-7)


@pytest.mark.parametrize("name", list(CASES))
def test_true_seams_match_the_repository_mesh(triangles, name):
    """A seam is where a side face of the web meets the top of the plate."""
    plate, web = (triangles[i:i + 12].reshape(-1, 3) for i in (0, 12))
    record = truth(name)
    pose = np.array(record["world_from_part"])
    for key, y in (("negative_y", web.min(0)[1]), ("positive_y", web.max(0)[1])):
        expected = np.array([[x, y, plate.max(0)[2]] for x in (web.min(0)[0], web.max(0)[0])])
        seam = record["seams"][key]
        np.testing.assert_allclose(seam["endpoints_part_frame_m"], expected, atol=1e-7)
        world = np.array(seam["endpoints_assembly_world_m"])
        np.testing.assert_allclose(world, expected @ pose[:3, :3].T + pose[:3, 3], atol=1e-7)
        assert np.linalg.norm(world[1] - world[0]) == pytest.approx(seam["length_m"], abs=1e-9)


@pytest.mark.parametrize("name", CLEAN)
def test_stored_depth_matches_independent_mesh_intersection(triangles, name):
    stored = np.load(FIXTURES / name / "depth.npy", allow_pickle=False)
    v, u = np.mgrid[0:stored.shape[0]:3, 0:stored.shape[1]:3]
    pixels = np.column_stack([u.ravel(), v.ravel()])
    expected = mesh_depth(triangles, name, pixels)
    np.testing.assert_allclose(stored[pixels[:, 1], pixels[:, 0]], expected, rtol=0, atol=1e-6)


def test_known_plane_distance():
    """Principal ray, solved by hand for the unobstructed support plane.

    At 45 degrees the camera is ``distance * sqrt(1/2) + 0.010`` above the plane.
    A part moved far away leaves only the plane in view.
    """
    empty = scenes.Case("empty", shift_m=(10.0, 0.0, 0.0))
    camera = scenes.intrinsics()
    depth = scenes.cast_depth(np.array([[camera["cx"], camera["cy"]]]), camera, empty)
    assert depth[0] == pytest.approx(scenes.CAMERA_DISTANCE + 0.010 * np.sqrt(2), abs=1e-12)


@pytest.mark.parametrize("name", list(CASES))
def test_visibility_flags(triangles, name):
    """Project true seam points and compare them with the first surface hit."""
    manifest = json.loads((FIXTURES / name / "manifest.json").read_text(encoding="utf-8"))
    camera = manifest["intrinsics"]
    optical_from_world = np.linalg.inv(np.array(manifest["world_from_sensor"]["matrix"]))
    for seam in truth(name)["seams"].values():
        start, end = np.array(seam["endpoints_assembly_world_m"])
        points = start + np.linspace(0.02, 0.98, 25)[:, None] * (end - start)
        optical = points @ optical_from_world[:3, :3].T + optical_from_world[:3, 3]
        pixels = optical[:, :2] / optical[:, 2:] * camera["fx"] + [camera["cx"], camera["cy"]]
        assert (pixels >= 0).all() and (pixels < [camera["width"], camera["height"]]).all()
        gap = optical[:, 2] - mesh_depth(triangles, name, pixels)
        if seam["geometrically_visible"]:
            assert np.abs(gap).max() < 1e-6
        else:
            assert gap.min() > 0.001


@pytest.mark.parametrize("name", list(CASES))
def test_generation_is_deterministic_and_matches_the_stored_fixture(tmp_path, name):
    first = scenes.write_case(CASES[name], tmp_path / "a")
    second = scenes.write_case(CASES[name], tmp_path / "b")
    for file in ("manifest.json", "depth.npy"):
        assert (first / file).read_bytes() == (second / file).read_bytes()
    # Other platforms may round the last bit differently, so do not compare hashes.
    np.testing.assert_allclose(
        np.load(first / "depth.npy"), np.load(FIXTURES / name / "depth.npy"), rtol=0, atol=1e-6
    )
    regenerated = json.loads(
        (tmp_path / "a" / "ground_truth" / f"{name}.json").read_text(encoding="utf-8")
    )
    for key, seam in truth(name)["seams"].items():
        np.testing.assert_allclose(
            regenerated["seams"][key]["endpoints_assembly_world_m"],
            seam["endpoints_assembly_world_m"], rtol=0, atol=1e-9,
        )


def test_displaced_parts_change_the_observation():
    nominal = scenes.render(CASES["tjoint_nominal"])
    for name in ("tjoint_translated", "tjoint_rotated"):
        assert (np.abs(scenes.render(CASES[name]) - nominal) > 0.001).mean() > 0.05


def test_noise_statistics():
    noisy = ReplayCaptureSource(FIXTURES / "tjoint_noisy").capture()
    error = (noisy.depth_m - scenes.render(CASES["tjoint_nominal"]))[noisy.valid_mask]
    assert error.std() == pytest.approx(0.001, rel=0.05)
    assert abs(error.mean()) < 0.0001
    assert noisy.quality.coverage == pytest.approx(0.98, abs=0.01)


def test_captures_contain_no_truth():
    for name in CASES:
        assert {p.name for p in (FIXTURES / name).iterdir()} == {"manifest.json", "depth.npy"}
        text = (FIXTURES / name / "manifest.json").read_text(encoding="utf-8")
        for word in ("seam", "truth", "world_from_part", "joint_id", "endpoint"):
            assert word not in text.lower()
