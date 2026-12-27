"""Functional tests of seam detection on 640x480 synthetic captures.

Endpoints are limited by the sample spacing, about 0.7 mm here. The limits below
allow roughly two samples; measured errors are printed by the demo and the sweep.
"""

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("matplotlib")

import synthetic_scenes as scenes
from scripts.team5_seam_demo import evaluate, run
from src.team5_vision.observation import CaptureError
from src.team5_vision.reconstruction import back_project, reconstruct
from src.team5_vision.seam_detection import detect_seams
from src.team5_vision.sources import ReplayCaptureSource

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CASES = [c for c in scenes.CASES + scenes.CHALLENGES if c.name != "tjoint_insufficient_depth"]
WHOLE_SEAM = ["tjoint_nominal", "tjoint_translated", "tjoint_rotated", "tjoint_noisy",
              "edge_artefacts", "outliers"]


def detect(capture_dir):
    return detect_seams(reconstruct(ReplayCaptureSource(capture_dir).capture()).world_cloud)


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """Detection runs on captures that have been separated from their ground truth."""
    written, alone = tmp_path_factory.mktemp("written"), tmp_path_factory.mktemp("alone")

    def process(case):
        capture = scenes.write_case(case, written, 640, 480)
        detection = detect(shutil.move(capture, alone / case.name))
        truth = json.loads((written / "ground_truth" / f"{case.name}.json").read_text("utf-8"))
        return case.name, (detection, evaluate(detection.to_dict(), truth))

    with ThreadPoolExecutor(4) as pool:
        return dict(pool.map(process, CASES))


@pytest.mark.parametrize("name", WHOLE_SEAM)
def test_visible_seam_is_measured(results, name):
    detection, evaluation = results[name]
    assert len(detection.candidates) == 1
    assert evaluation["missed"] == evaluation["false_positives"] == []
    match = evaluation["matches"][0]
    assert max(match["start_error_mm"], match["end_error_mm"]) < 1.5
    assert abs(match["length_error_mm"]) < 1.5
    assert match["direction_error_deg"] < 0.1
    assert match["max_distance_to_reference_line_mm"] < 0.3
    seam = detection.candidates[0]
    assert (seam.start_reason, seam.end_reason) == ("SURFACE_END", "SURFACE_END")


def test_coordinates_follow_the_part(results):
    """Known motions: (+20, -15, 0) mm, and 15 degrees about the part origin."""
    seams = {name: results[name][0].candidates[0] for name in WHOLE_SEAM[:3]}
    nominal, moved, turned = (seams[name] for name in WHOLE_SEAM[:3])
    for end in ("start_point_m", "end_point_m"):
        shift = getattr(moved, end) - getattr(nominal, end)
        np.testing.assert_allclose(shift, [0.020, -0.015, 0.0], atol=0.0005)
    angle = np.degrees(np.arctan2(turned.direction_unit[1], turned.direction_unit[0]))
    assert angle == pytest.approx(15.0, abs=0.1)


@pytest.mark.parametrize("name", ["raised_web", "plate_only", "block_only"])
def test_no_seam_is_invented(results, name):
    detection, _ = results[name]
    assert len(detection.segmentation.segments) >= 3
    assert detection.candidates == ()


def test_rejections_have_reasons(results):
    reasons = {r["reason"] for name in ("tjoint_nominal", "raised_web")
               for r in results[name][0].rejected_pairs}
    assert {"OUTSIDE_CORNER", "TOUCHES_SUPPORT_SURFACE", "NOT_ADJACENT"} <= reasons


def test_obstruction_splits_the_seam(results):
    detection, evaluation = results["occluded_middle"]
    assert evaluation["missed"] == evaluation["false_positives"] == []
    left, right = sorted(detection.candidates, key=lambda seam: seam.start_point_m[0])
    assert (left.start_reason, left.end_reason) == ("SURFACE_END", "OCCLUDED")
    assert (right.start_reason, right.end_reason) == ("OCCLUDED", "SURFACE_END")


def test_known_limitation_clamp_edges_are_also_candidates(results):
    """Documents present behaviour: a touching clamp forms real inside corners."""
    _, evaluation = results["clamp_on_plate"]
    assert evaluation["missed"] == []
    assert len(evaluation["false_positives"]) == 2


def test_segments_are_supported_by_observed_points(results):
    detection, _ = results["tjoint_noisy"]
    owned = np.concatenate([s.point_indices for s in detection.segmentation.segments])
    assert len(owned) == len(np.unique(owned))
    assert [s.segment_id for s in detection.segmentation.segments if s.is_support] == [0]
    for segment in detection.segmentation.segments:
        distance = segment.distance(detection.cloud.points_m[segment.point_indices])
        assert np.linalg.norm(segment.normal) == pytest.approx(1.0)
        assert np.sqrt((distance**2).mean()) == pytest.approx(segment.rms_residual_m)
        assert segment.rms_residual_m < 0.001
    # 1 mm along the viewing direction is about 0.7 mm across these surfaces.
    assert detection.segmentation.noise_m == pytest.approx(0.0007, abs=0.0002)


def test_report_claims_no_weld_intent(results):
    report = results["tjoint_nominal"][0].to_dict()
    json.dumps(report, allow_nan=False)
    assert report["actionable"] is False
    assert report["calibration_status"] == "UNVERIFIED"
    for candidate in report["candidates"]:
        assert candidate["weld_intent_confirmed"] is False
        assert candidate["status"] == "CANDIDATE_REQUIRES_CONFIRMATION"


def test_detection_is_deterministic():
    first, second = (detect(FIXTURES / "tjoint_noisy").to_dict() for _ in range(2))
    del first["processing_time_s"], second["processing_time_s"]
    assert first == second


def test_camera_frame_cloud_is_refused():
    observation = ReplayCaptureSource(FIXTURES / "tjoint_nominal").capture()
    with pytest.raises(CaptureError):
        detect_seams(back_project(observation))


def test_evaluation_reports_errors():
    """The metric must notice a shifted, a missing and an extra candidate."""
    truth = scenes.ground_truth(scenes.CASES[0])
    start, end = np.array(truth["seams"]["positive_y"]["endpoints_assembly_world_m"])

    def report(*seams):
        return {"capture_id": "x", "candidates": [
            {"candidate_id": str(n), "start_point_m": (a).tolist(), "end_point_m": b.tolist(),
             "length_m": float(np.linalg.norm(b - a))} for n, (a, b) in enumerate(seams)]}

    match = evaluate(report((end + [0, 0.002, 0], start + [0, 0.002, 0])), truth)["matches"][0]
    assert match["start_error_mm"] == pytest.approx(2.0)
    assert match["max_distance_to_reference_line_mm"] == pytest.approx(2.0)
    far = evaluate(report((start + [0, 0.02, 0], end + [0, 0.02, 0])), truth)
    assert (len(far["matches"]), len(far["missed"]), far["false_positives"]) == (0, 1, ["0"])


def test_demo_writes_all_outputs(tmp_path):
    truth = FIXTURES / "ground_truth" / "tjoint_rotated.json"
    run(FIXTURES / "tjoint_rotated", tmp_path, truth)
    assert {p.name for p in (tmp_path / "tjoint_rotated").iterdir()} == {
        "overview.png", "reconstructed.ply", "segmented.ply", "candidates.json", "evaluation.json"
    }
    report, _ = run(FIXTURES / "tjoint_insufficient_depth", tmp_path)
    assert report is None
    refused = json.loads(
        (tmp_path / "tjoint_insufficient_depth" / "candidates.json").read_text("utf-8")
    )
    assert refused == {"refused": "INSUFFICIENT_DEPTH_COVERAGE", "candidates": []}
