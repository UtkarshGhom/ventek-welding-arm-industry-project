"""Reconstruction accuracy against the STL, using synthetic captures only.

Tolerance: depth is stored as float32 and stays below 1 m, so it is rounded by at
most 2**-25 m (30 nm). Viewing rays are at most 1.4 times longer than their depth.
The limit of 1e-4 mm (100 nm) leaves a factor of two for STL rounding.
"""

import numpy as np
import pytest

import geometry_evaluation as evaluation
import synthetic_scenes as scenes

CLEAN = ["tjoint_nominal", "tjoint_translated", "tjoint_rotated"]
ROUNDING_MM = 1e-4


@pytest.fixture(scope="module")
def results():
    names = [*CLEAN, "tjoint_noisy"]
    return {name: evaluation.evaluate(evaluation.FIXTURES, name) for name in names}


def assert_exact(result):
    for metric in ("camera_error_mm", "world_error_mm", "surface_distance_mm",
                   "displacement_undone_mm"):
        assert result[metric]["max"] < ROUNDING_MM, metric


@pytest.mark.parametrize("name", CLEAN)
def test_clean_captures_match_the_mesh(results, name):
    assert_exact(results[name])


@pytest.mark.parametrize("name", ["tjoint_translated", "tjoint_rotated"])
def test_displacement_is_really_measured(results, name):
    """Without undoing the displacement the same points must miss the nominal part."""
    assert results[name]["displacement_ignored_mm"]["max"] > 10


def test_noise_is_neither_hidden_nor_amplified(results):
    """1 mm depth noise in, 1 mm out; 3% is over five standard errors here."""
    noisy = results["tjoint_noisy"]
    assert noisy["depth_error_mm"]["rms"] == pytest.approx(1.0, rel=0.03)
    assert noisy["surface_distance_mm"]["rms"] < noisy["world_error_mm"]["rms"]


@pytest.mark.parametrize("name", [*CLEAN, "tjoint_noisy"])
def test_reprojection_and_repeatability(results, name):
    assert results[name]["reprojection_error_px"]["max"] < 1e-9
    assert results[name]["repeatable"]


@pytest.mark.parametrize("name", CLEAN)
def test_hidden_seam_has_no_observed_points(results, name):
    """The web is 10 mm thick: nothing may appear at the seam behind it."""
    gaps = results[name]["nearest_point_to_seam_mm"]
    assert gaps["positive_y"] < 3
    assert gaps["negative_y"] > 9.9


def test_full_resolution_capture(tmp_path):
    """640x480 is generated on demand instead of being stored in Git."""
    for case in scenes.CASES:
        if case.name in ("tjoint_nominal", "tjoint_rotated"):
            scenes.write_case(case, tmp_path, 640, 480)
    result = evaluation.evaluate(tmp_path, "tjoint_rotated")
    assert result["points"] == 640 * 480
    assert_exact(result)


def test_evaluation_detects_wrong_geometry():
    """The metric itself must respond to a known 1 mm offset."""
    triangles = evaluation.mesh_triangles()
    on_plate = np.array([[0.05, 0.04, 0.010], [-0.05, 0.03, 0.010]])
    assert evaluation.surface_distance(on_plate, triangles, 0.0).max() < 1e-6
    np.testing.assert_allclose(
        evaluation.surface_distance(on_plate + [0, 0, 0.001], triangles, 0.0), 0.001, atol=1e-8
    )
    beyond_edge = np.array([[0.123, 0.0, 0.084]])  # 3 mm and 4 mm past the web corner
    np.testing.assert_allclose(
        evaluation.surface_distance(beyond_edge, triangles, 0.0), 0.005, atol=1e-8
    )
