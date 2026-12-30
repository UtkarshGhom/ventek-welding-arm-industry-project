"""Back-projection, world transformation and diagnostics, checked by hand values."""

import ast
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from src.team5_vision.config import ObservationLimits
from src.team5_vision.observation import (
    CalibrationProvenance as Provenance,
    CalibrationRecord,
    CalibrationStatus as Status,
    CaptureError,
    CaptureTime,
    ClockDomain,
    Frame,
    FrameConvention as Convention,
    ReasonCode,
    SourceType,
)
from src.team5_vision.reconstruction import (
    back_project, project, reconstruct, transform_to_world,
)
from src.team5_vision.sources import ReplayCaptureSource
from test_observation import (
    NOW, SYNTHETIC, assert_refused, make_intrinsics, make_observation, make_transform,
)

PKG_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
PLACEHOLDER = CalibrationRecord("config", Status.UNVERIFIED, Provenance.PLACEHOLDER)
QUARTER_TURN_Z = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def matrix(rotation=np.eye(3), translation=(0.0, 0.0, 0.0)):
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = rotation, translation
    return result


def moved(points_of, **pose):
    """World points of a cloud under the given pose."""
    transform = make_transform(parent_from_child=matrix(**pose))
    return transform_to_world(points_of, transform).points_m


class TestBackProjection:
    @pytest.mark.parametrize(
        "u, v, z, expected",
        [
            (4, 3, 0.5, (0.0, 0.0, 0.5)),       # principal point
            (6, 3, 0.5, (0.1, 0.0, 0.5)),       # right of centre is +X
            (4, 5, 0.5, (0.0, 0.05, 0.5)),      # below centre is +Y
            (0, 0, 2.0, (-0.8, -0.3, 2.0)),     # top left is -X, -Y
        ],
    )
    def test_single_pixel_by_hand(self, u, v, z, expected):
        """fx=10, fy=20, cx=4, cy=3. Z values are exact in float32."""
        depth = np.zeros((6, 8), dtype=np.float32)
        depth[v, u] = z
        cloud = back_project(make_observation(
            depth_m=depth, intrinsics=make_intrinsics(fx=10.0, fy=20.0, cx=4.0, cy=3.0),
            limits=ObservationLimits(min_valid_coverage=0.01),
        ))
        assert cloud.pixels_uv.tolist() == [[u, v]]
        np.testing.assert_allclose(cloud.points_m, [expected], rtol=0, atol=1e-15)

    def test_all_pixels_match_a_scalar_loop(self):
        depth = np.random.default_rng(1).uniform(0.3, 2.0, (6, 8)).astype(np.float32)
        depth[1, 2], depth[4, 7] = 0.0, np.nan
        camera = make_intrinsics(fx=11.0, fy=9.0, cx=3.2, cy=2.9)
        points, pixels = [], []
        for v in range(6):
            for u in range(8):
                z = float(depth[v, u])
                if z > 0:
                    points.append([(u - 3.2) * z / 11.0, (v - 2.9) * z / 9.0, z])
                    pixels.append([u, v])
        cloud = back_project(make_observation(depth_m=depth, intrinsics=camera))
        assert cloud.pixels_uv.tolist() == pixels
        np.testing.assert_allclose(cloud.points_m, points, rtol=0, atol=1e-15)

    def test_depth_is_axial_not_ray_length(self):
        """Constant depth is a flat plane, so corner points are farther away."""
        cloud = back_project(make_observation())
        assert (cloud.points_m[:, 2] == 0.5).all()
        ranges = np.linalg.norm(cloud.points_m, axis=1)
        assert ranges[0] == pytest.approx(0.5 * np.sqrt(1 + 0.35**2 + 0.25**2))

    def test_invalid_pixels_are_excluded(self):
        depth = np.full((6, 8), 0.5, dtype=np.float32)
        depth[0, :7] = [np.nan, np.inf, -np.inf, 0.0, -1.0, 0.1, 6.0]
        cloud = back_project(make_observation(depth_m=depth))
        assert cloud.point_count == cloud.source_quality.valid == 41
        assert cloud.pixels_uv[0].tolist() == [7, 0]

    def test_reprojection_returns_the_source_pixels(self):
        observation = ReplayCaptureSource(FIXTURES / "tjoint_noisy").capture()
        cloud = back_project(observation)
        np.testing.assert_allclose(
            project(cloud.points_m, observation.intrinsics), cloud.pixels_uv, rtol=0, atol=1e-10
        )
        assert np.array_equal(
            cloud.points_m[:, 2],
            observation.depth_m[cloud.pixels_uv[:, 1], cloud.pixels_uv[:, 0]],
        )

    def test_placeholder_intrinsics_are_refused(self):
        observation = make_observation(intrinsics=make_intrinsics(calibration=PLACEHOLDER))
        assert_refused(ReasonCode.INVALID_CALIBRATION, lambda: back_project(observation))


class TestWorldTransformation:
    @pytest.fixture
    def cloud(self):
        return back_project(make_observation())

    def test_explicit_identity(self, cloud):
        assert np.array_equal(moved(cloud), cloud.points_m)

    def test_translation(self, cloud):
        np.testing.assert_allclose(
            moved(cloud, translation=(1.0, -2.0, 3.0)), cloud.points_m + [1.0, -2.0, 3.0],
            rtol=0, atol=1e-15,
        )

    def test_rotation(self, cloud):
        """A quarter turn about Z sends (x, y, z) to (-y, x, z)."""
        x, y, z = cloud.points_m.T
        np.testing.assert_allclose(
            moved(cloud, rotation=QUARTER_TURN_Z), np.column_stack([-y, x, z]), rtol=0, atol=1e-15
        )

    def test_rotation_is_applied_before_translation(self, cloud):
        x, y, z = cloud.points_m.T
        np.testing.assert_allclose(
            moved(cloud, rotation=QUARTER_TURN_Z, translation=(1.0, 2.0, 3.0)),
            np.column_stack([1 - y, 2 + x, 3 + z]), rtol=0, atol=1e-15,
        )

    def test_result_metadata(self, cloud):
        pose = make_transform()
        world = transform_to_world(cloud, pose)
        assert world.frame == pose.parent
        assert world.applied_transform is pose
        assert world.processing == ("back_projection", "rigid_transform")
        assert world.intrinsics.calibration == world.applied_transform.calibration == SYNTHETIC
        for name in ("capture_id", "source_type", "time", "source_quality"):
            assert getattr(world, name) == getattr(cloud, name)
        assert np.array_equal(world.pixels_uv, cloud.pixels_uv)
        assert cloud.applied_transform is None

    def test_double_transformation_is_refused(self, cloud):
        world = transform_to_world(cloud, make_transform())
        chained = make_transform(
            parent=Frame("another_world", Convention.WORLD), child=world.frame
        )
        for pose in (make_transform(), chained):
            assert_refused(
                ReasonCode.ALREADY_TRANSFORMED, lambda: transform_to_world(world, pose)
            )

    @pytest.mark.parametrize(
        "pose, code",
        [
            (lambda: None, ReasonCode.MISSING_TRANSFORM),
            (lambda: np.eye(4), ReasonCode.INVALID_TRANSFORM),
            (lambda: make_transform(child=Frame("other", Convention.OPTICAL)),
             ReasonCode.INVALID_FRAME),
            (lambda: make_transform(parent=Frame("robot_base", Convention.WORLD)),
             ReasonCode.INVALID_FRAME),
            (lambda: make_transform(time=CaptureTime(ClockDomain.UTC, NOW.stamp_ns)),
             ReasonCode.CLOCK_MISMATCH),
            (lambda: make_transform(time=CaptureTime(ClockDomain.SIMULATION, 0)),
             ReasonCode.STALE_TRANSFORM),
            (lambda: make_transform(calibration=PLACEHOLDER), ReasonCode.INVALID_CALIBRATION),
        ],
        ids=["missing", "bare-matrix", "child", "parent", "clock", "stale", "placeholder"],
    )
    def test_unusable_pose_is_refused(self, cloud, pose, code):
        assert_refused(code, lambda: transform_to_world(cloud, pose()))

    def test_overflow_is_refused(self):
        extreme = make_observation(intrinsics=make_intrinsics(fx=1e-309))
        with np.errstate(over="ignore"):
            assert_refused(ReasonCode.INVALID_POINT_CLOUD, lambda: back_project(extreme))


class TestDiagnostics:
    def test_values(self):
        depth = np.full((6, 8), 0.5, dtype=np.float32)
        depth[0, 0] = 0.0
        result = reconstruct(make_observation(depth_m=depth))
        report = result.diagnostics
        assert (report.total_pixels, report.valid_pixels, report.point_count) == (48, 47, 47)
        assert report.depth_coverage == 47 / 48
        # x: (0..7 - 3.5) * 0.05, y: (0..5 - 2.5) * 0.05; pose adds (0.5, 0, 1.2)
        np.testing.assert_allclose(report.camera_bounds.minimum_m, [-0.175, -0.125, 0.5])
        np.testing.assert_allclose(report.camera_bounds.maximum_m, [0.175, 0.125, 0.5])
        np.testing.assert_allclose(report.world_bounds.minimum_m, [0.325, -0.125, 1.7])
        np.testing.assert_allclose(report.world_bounds.maximum_m, [0.675, 0.125, 1.7])
        assert report.processing_time_s > 0

    @pytest.mark.parametrize("source", [SourceType.SYNTHETIC, SourceType.SIMULATION])
    def test_numerically_valid_is_not_physically_verified(self, source):
        report = reconstruct(make_observation(source_type=source)).diagnostics
        assert report.numerically_valid
        assert not report.physically_verified
        assert report.calibration_status is Status.UNVERIFIED
        assert report.intrinsics_calibration == report.pose_calibration == SYNTHETIC

    def test_physical_verification_needs_both_calibrations(self):
        verified = CalibrationRecord(
            "cal", Status.VERIFIED, Provenance.PHYSICAL_MEASUREMENT,
            CaptureTime(ClockDomain.UTC, 1), "report",
        )
        measured = CalibrationRecord("cal", Status.UNVERIFIED, Provenance.PHYSICAL_MEASUREMENT)
        for pose_record, expected in ((verified, True), (measured, False)):
            report = reconstruct(make_observation(
                source_type=SourceType.PHYSICAL_SENSOR,
                intrinsics=make_intrinsics(calibration=verified),
                world_from_sensor=make_transform(calibration=pose_record),
            )).diagnostics
            assert report.physically_verified is expected

    def test_loss_of_precision_is_reported(self):
        """At 1e12 m from the origin float64 cannot hold sub-millimetre detail."""
        far = make_transform(parent_from_child=matrix(translation=(1e12, 0.0, 0.0)))
        report = reconstruct(make_observation(world_from_sensor=far)).diagnostics
        assert report.max_round_trip_residual_m > 1e-9
        assert not report.numerically_valid

    def test_report_is_json_compatible(self):
        report = reconstruct(make_observation()).diagnostics.to_dict()
        assert json.loads(json.dumps(report, allow_nan=False)) == report
        assert report["physically_verified"] is False
        assert report["pose_calibration"]["provenance"] == "synthetic"


class TestReplayedCaptures:
    def test_reconstruction_is_deterministic(self):
        source = ReplayCaptureSource(FIXTURES / "tjoint_noisy")
        first, second = reconstruct(source.capture()), reconstruct(source.capture())
        for name in ("camera_cloud", "world_cloud"):
            a, b = getattr(first, name), getattr(second, name)
            assert a.points_m.tobytes() == b.points_m.tobytes()
            assert a.pixels_uv.tobytes() == b.pixels_uv.tobytes()
        assert first.diagnostics == second.diagnostics

    def test_insufficient_depth_yields_no_reconstruction(self):
        with pytest.raises(CaptureError) as caught:
            reconstruct(ReplayCaptureSource(FIXTURES / "tjoint_insufficient_depth").capture())
        assert caught.value.code is ReasonCode.INSUFFICIENT_DEPTH_COVERAGE

    def test_result_does_not_depend_on_ground_truth(self, tmp_path):
        capture = shutil.copytree(FIXTURES / "tjoint_rotated", tmp_path / "capture")
        alone = reconstruct(ReplayCaptureSource(capture).capture())
        beside_truth = reconstruct(ReplayCaptureSource(FIXTURES / "tjoint_rotated").capture())
        assert alone.world_cloud.points_m.tobytes() == beside_truth.world_cloud.points_m.tobytes()


def test_production_code_has_no_access_to_reference_geometry():
    package = PKG_ROOT / "src" / "team5_vision"
    paths = [p for p in package.rglob("*.py") if p.name not in ("perception.py", "__init__.py")]
    assert len(paths) == 13
    known_numbers = {0.442, 0.658, 0.0525, 0.785, 0.216, 0.108, 0.55, 0.775, 0.12, 0.24, 860.0}
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 10))
        docs = {
            ast.get_docstring(node, clean=False) for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef))
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant):
                if isinstance(node.value, float):
                    assert node.value not in known_numbers, path
                if isinstance(node.value, str) and node.value not in docs:
                    text = node.value.lower()
                    for word in ("ground_truth", ".stl", "tjoint", "t_joint", "camera_config"):
                        assert word not in text, path
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [getattr(node, "module", None) or "", *(a.name for a in node.names)]
                for name in names:
                    for word in ("perception", "synthetic", "evaluation", "tests"):
                        assert word not in name.lower(), path
