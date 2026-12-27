"""Contract tests for depth observations (no files, ROS or hardware)."""

import dataclasses

import numpy as np
import pytest

from src.team5_vision.config import ObservationLimits
from src.team5_vision.observation import (
    CalibrationProvenance as Provenance,
    CalibrationRecord,
    CalibrationStatus as Status,
    CameraIntrinsics,
    CaptureError,
    CaptureTime,
    ClockDomain,
    DepthObservation,
    Frame,
    FrameConvention as Convention,
    ReasonCode,
    RigidTransform,
    SourceType,
)

SYNTHETIC = CalibrationRecord("synthetic", Status.UNVERIFIED, Provenance.SYNTHETIC)
OPTICAL = Frame("camera_optical_frame", Convention.OPTICAL)
WORLD = Frame("assembly_world", Convention.WORLD)
NOW = CaptureTime(ClockDomain.SIMULATION, 1_000_000_000)


def make_intrinsics(**changes):
    values = dict(width=8, height=6, fx=10.0, fy=10.0, cx=3.5, cy=2.5, calibration=SYNTHETIC)
    return CameraIntrinsics(**{**values, **changes})


def make_transform(**changes):
    matrix = np.eye(4)
    matrix[:3, 3] = [0.5, 0.0, 1.2]
    values = dict(
        parent=WORLD, child=OPTICAL, parent_from_child=matrix, time=NOW, calibration=SYNTHETIC
    )
    return RigidTransform(**{**values, **changes})


def make_observation(**changes):
    values = dict(
        capture_id="unit",
        source_type=SourceType.SYNTHETIC,
        time=NOW,
        sensor_frame=OPTICAL,
        intrinsics=make_intrinsics(),
        world_from_sensor=make_transform(),
        depth_m=np.full((6, 8), 0.5, dtype=np.float32),
    )
    return DepthObservation(**{**values, **changes})


def assert_refused(code, action):
    with pytest.raises(CaptureError) as caught:
        action()
    assert caught.value.code is code


class TestDepth:
    def test_unusable_pixels_are_masked_and_counted(self):
        depth = np.full((6, 8), 0.5, dtype=np.float32)
        depth[0, :7] = [np.nan, np.inf, -np.inf, 0.0, -1.0, 0.1, 6.0]
        observation = make_observation(depth_m=depth)
        quality = observation.quality
        assert (quality.non_finite, quality.non_positive) == (3, 2)
        assert (quality.too_near, quality.too_far) == (1, 1)
        assert quality.coverage == 41 / 48
        assert np.isnan(observation.depth_m[~observation.valid_mask]).all()
        assert (observation.depth_m[observation.valid_mask] == np.float32(0.5)).all()

    @pytest.mark.parametrize("bad_value", [np.nan, 0.0, -0.5, 0.1, 500.0])
    def test_low_coverage_is_refused(self, bad_value):
        """500.0 also covers millimetre depth mislabelled as metres."""
        depth = np.full((6, 8), bad_value, dtype=np.float32)
        depth[0, 0] = 0.5
        assert_refused(
            ReasonCode.INSUFFICIENT_DEPTH_COVERAGE, lambda: make_observation(depth_m=depth)
        )

    @pytest.mark.parametrize("valid_pixels, accepted", [(24, True), (23, False)])
    def test_coverage_limit_is_inclusive(self, valid_pixels, accepted):
        depth = np.zeros(48, dtype=np.float32)
        depth[:valid_pixels] = 0.5
        depth = depth.reshape(6, 8)
        if accepted:
            assert make_observation(depth_m=depth).quality.coverage == 0.5
        else:
            assert_refused(
                ReasonCode.INSUFFICIENT_DEPTH_COVERAGE, lambda: make_observation(depth_m=depth)
            )

    @pytest.mark.parametrize(
        "depth",
        [
            [[0.5] * 8] * 6,
            np.full((6, 8), 0.5, dtype=np.float64),
            np.full((6, 8), 500, dtype=np.uint16),
            np.full((6, 8), 0.5, dtype=">f4"),
            np.full((6, 8, 1), 0.5, dtype=np.float32),
        ],
    )
    def test_wrong_array_type_is_refused(self, depth):
        assert_refused(ReasonCode.INVALID_ARRAY, lambda: make_observation(depth_m=depth))


class TestIntrinsics:
    @pytest.mark.parametrize(
        "change",
        [
            {"fx": 0.0}, {"fy": -1.0}, {"fx": float("nan")}, {"fx": float("inf")},
            {"fx": "10"}, {"fx": True}, {"cx": 8.0}, {"cy": -0.1}, {"width": 0},
            {"width": 8.0}, {"height": True}, {"calibration": None},
        ],
    )
    def test_invalid_values_are_refused(self, change):
        assert_refused(ReasonCode.INVALID_INTRINSICS, lambda: make_intrinsics(**change))

    def test_image_size_mismatch_is_refused(self):
        assert_refused(
            ReasonCode.INVALID_INTRINSICS,
            lambda: make_observation(intrinsics=make_intrinsics(width=16)),
        )


class TestFramesAndTransforms:
    def test_direction_is_parent_from_child(self):
        """Optical +Z of a camera looking straight down must be world -Z."""
        matrix = np.eye(4)
        matrix[:3, :3] = np.diag([1.0, -1.0, -1.0])
        matrix[:3, 3] = [0.5, 0.0, 1.2]
        transform = make_transform(parent_from_child=matrix)
        point = transform.parent_from_child @ [0.0, 0.0, 0.4, 1.0]
        np.testing.assert_allclose(point[:3], [0.5, 0.0, 0.8])

    def test_missing_transform_is_never_replaced(self):
        assert_refused(
            ReasonCode.MISSING_TRANSFORM, lambda: make_observation(world_from_sensor=None)
        )

    @pytest.mark.parametrize(
        "rotation",
        [np.diag([1.0, 1.0, -1.0]), 2 * np.eye(3), np.zeros((3, 3)), np.full((3, 3), np.nan)],
    )
    def test_improper_rotation_is_refused(self, rotation):
        matrix = np.eye(4)
        matrix[:3, :3] = rotation
        assert_refused(
            ReasonCode.INVALID_TRANSFORM, lambda: make_transform(parent_from_child=matrix)
        )

    def test_malformed_matrix_is_refused(self):
        projective = np.eye(4)
        projective[3, 0] = 0.1
        for matrix in (np.eye(3), projective, [[1, 0], [0]], None):
            assert_refused(
                ReasonCode.INVALID_TRANSFORM, lambda: make_transform(parent_from_child=matrix)
            )

    def test_body_convention_is_refused_for_depth(self):
        body = Frame("camera_optical_frame", Convention.BODY)
        assert_refused(
            ReasonCode.INVALID_FRAME,
            lambda: make_observation(
                sensor_frame=body, world_from_sensor=make_transform(child=body)
            ),
        )

    @pytest.mark.parametrize("name", ObservationLimits().known_body_frames)
    def test_known_body_frame_cannot_be_declared_optical(self, name):
        mislabelled = Frame(name, Convention.OPTICAL)
        assert_refused(
            ReasonCode.INVALID_FRAME,
            lambda: make_observation(
                sensor_frame=mislabelled, world_from_sensor=make_transform(child=mislabelled)
            ),
        )

    @pytest.mark.parametrize(
        "change",
        [
            {"child": Frame("another_optical_frame", Convention.OPTICAL)},
            {"parent": Frame("robot_base", Convention.WORLD)},
            {"parent": Frame("assembly_world", Convention.BODY)},
        ],
    )
    def test_wrong_transform_frames_are_refused(self, change):
        assert_refused(
            ReasonCode.INVALID_FRAME,
            lambda: make_observation(world_from_sensor=make_transform(**change)),
        )


class TestTime:
    @pytest.mark.parametrize(
        "text, expected_ns",
        [
            ("1970-01-01T00:00:00Z", 0),
            ("1970-01-01T05:30:00.000000001+05:30", 1),
            ("2000-02-29T00:00:00.25Z", 951_782_400_250_000_000),
            ("2026-12-26T23:00:00-01:00", 1_798_329_600_000_000_000),
        ],
    )
    def test_valid_rfc3339(self, text, expected_ns):
        assert CaptureTime.from_rfc3339(text) == CaptureTime(ClockDomain.UTC, expected_ns)

    @pytest.mark.parametrize(
        "text",
        [
            "garbage", "", None, 5, "2026-12-27", "2026-12-27T10:00:00", "2026-12-27 10:00:00Z",
            "2026-02-29T00:00:00Z", "2026-13-01T00:00:00Z", "2026-12-27T24:00:00Z",
            "2026-12-27T10:00:60Z", "2026-12-27T10:00:00-00:00", "2026-12-27T10:00:00+24:00",
            "2026-12-27T10:00:00.1234567890Z", "2026-12-27T10:00:00Z\n", "1969-12-31T23:59:59Z",
            "٢٠٢٦-12-27T10:00:00Z",
        ],
    )
    def test_invalid_rfc3339_is_refused(self, text):
        assert_refused(ReasonCode.INVALID_TIMESTAMP, lambda: CaptureTime.from_rfc3339(text))

    @pytest.mark.parametrize("stamp", [-1, 1.0, True, "1", None])
    def test_invalid_stamp_is_refused(self, stamp):
        assert_refused(
            ReasonCode.INVALID_TIMESTAMP, lambda: CaptureTime(ClockDomain.SIMULATION, stamp)
        )

    def test_clock_domain_is_mandatory(self):
        assert_refused(ReasonCode.INVALID_TIMESTAMP, lambda: CaptureTime(None, 1))

    def test_different_clocks_are_never_compared(self):
        utc = CaptureTime(ClockDomain.UTC, NOW.stamp_ns)
        assert_refused(ReasonCode.CLOCK_MISMATCH, lambda: utc.ns_since(NOW))
        assert_refused(
            ReasonCode.CLOCK_MISMATCH,
            lambda: make_observation(world_from_sensor=make_transform(time=utc)),
        )

    @pytest.mark.parametrize("direction", [-1, 1])
    def test_transform_skew_limit(self, direction):
        def observe(skew):
            time = CaptureTime(ClockDomain.SIMULATION, NOW.stamp_ns + direction * skew)
            return make_observation(world_from_sensor=make_transform(time=time))

        observe(20_000_000)
        assert_refused(ReasonCode.STALE_TRANSFORM, lambda: observe(20_000_001))


class TestCalibration:
    MEASURED = dict(
        calibration_id="cal-1",
        status=Status.VERIFIED,
        provenance=Provenance.PHYSICAL_MEASUREMENT,
        calibrated_at=CaptureTime(ClockDomain.UTC, 1),
        evidence_ref="report-1",
    )

    @pytest.mark.parametrize(
        "change",
        [
            {"provenance": Provenance.SYNTHETIC},
            {"provenance": Provenance.SIMULATION_MODEL},
            {"provenance": Provenance.PLACEHOLDER},
            {"calibrated_at": None},
            {"calibrated_at": CaptureTime(ClockDomain.SIMULATION, 1)},
            {"evidence_ref": None},
            {"evidence_ref": " "},
            {"status": "VERIFIED"},
        ],
    )
    def test_unsupported_verified_claim_is_refused(self, change):
        assert_refused(
            ReasonCode.INVALID_CALIBRATION,
            lambda: CalibrationRecord(**{**self.MEASURED, **change}),
        )

    @pytest.mark.parametrize("source", [SourceType.SYNTHETIC, SourceType.SIMULATION])
    @pytest.mark.parametrize("status", [Status.VERIFIED, Status.UNVERIFIED])
    def test_only_physical_captures_carry_physical_calibration(self, source, status):
        record = CalibrationRecord(**{**self.MEASURED, "status": status})
        for change in (
            {"intrinsics": make_intrinsics(calibration=record)},
            {"world_from_sensor": make_transform(calibration=record)},
        ):
            assert_refused(
                ReasonCode.INVALID_CALIBRATION,
                lambda: make_observation(source_type=source, **change),
            )

    @pytest.mark.parametrize("status", list(Status))
    def test_overall_status_is_the_worse_one(self, status):
        verified = CalibrationRecord(**self.MEASURED)
        other = CalibrationRecord(**{**self.MEASURED, "status": status})
        for first, second in ((verified, other), (other, verified)):
            observation = make_observation(
                source_type=SourceType.PHYSICAL_SENSOR,
                intrinsics=make_intrinsics(calibration=first),
                world_from_sensor=make_transform(calibration=second),
            )
            assert observation.calibration_status is status

    def test_unverified_status_and_provenance_are_preserved(self):
        observation = make_observation()
        assert observation.calibration_status is Status.UNVERIFIED
        assert observation.intrinsics.calibration == SYNTHETIC


class TestImmutability:
    def test_inputs_are_copied(self):
        depth = np.full((6, 8), 0.5, dtype=np.float32)
        matrix = np.eye(4)
        observation = make_observation(
            depth_m=depth, world_from_sensor=make_transform(parent_from_child=matrix)
        )
        depth[:] = 9.0
        matrix[:] = 9.0
        assert (observation.depth_m == np.float32(0.5)).all()
        np.testing.assert_array_equal(
            observation.world_from_sensor.parent_from_child, np.eye(4)
        )

    def test_arrays_cannot_be_made_writeable(self):
        observation = make_observation()
        arrays = (
            observation.depth_m,
            observation.valid_mask,
            observation.world_from_sensor.parent_from_child,
        )
        for array in arrays:
            with pytest.raises(ValueError):
                array[0, 0] = 1
            with pytest.raises(ValueError):
                array.setflags(write=True)

    def test_fields_cannot_be_reassigned(self):
        observation = make_observation()
        for target, name in (
            (observation, "depth_m"),
            (observation.intrinsics, "fx"),
            (observation.world_from_sensor, "parent_from_child"),
            (observation.intrinsics.calibration, "status"),
            (observation.limits, "min_valid_coverage"),
        ):
            with pytest.raises(dataclasses.FrozenInstanceError):
                setattr(target, name, None)


@pytest.mark.parametrize(
    "change",
    [
        {"min_depth_m": 0.0}, {"min_depth_m": 6.0}, {"max_depth_m": float("inf")},
        {"min_depth_m": float("nan")}, {"min_valid_coverage": 0.0}, {"min_valid_coverage": 1.1},
        {"max_transform_skew_ns": -1}, {"world_frame": ""},
    ],
)
def test_invalid_limits_are_refused(change):
    with pytest.raises(ValueError):
        ObservationLimits(**change)
