"""Contract tests for PointCloud."""

import dataclasses

import numpy as np
import pytest

from src.team5_vision.observation import (
    CalibrationProvenance as Provenance,
    CalibrationRecord,
    CalibrationStatus as Status,
    CaptureTime,
    ClockDomain,
    Frame,
    FrameConvention as Convention,
    ReasonCode,
    SourceType,
)
from src.team5_vision.reconstruction import back_project, transform_to_world
from test_observation import (
    OPTICAL, WORLD, assert_refused, make_intrinsics, make_observation, make_transform,
)

INVALID = ReasonCode.INVALID_POINT_CLOUD


@pytest.fixture
def cloud():
    return back_project(make_observation())


def refuse_change(code, cloud, **changes):
    assert_refused(code, lambda: dataclasses.replace(cloud, **changes))


def test_metadata_comes_from_the_observation():
    observation = make_observation()
    cloud = back_project(observation)
    assert cloud.capture_id == observation.capture_id
    assert cloud.source_type is observation.source_type
    assert cloud.time is observation.time
    assert cloud.frame is observation.sensor_frame
    assert cloud.intrinsics is observation.intrinsics
    assert cloud.source_quality is observation.quality
    assert cloud.point_count == observation.quality.valid == 48
    assert cloud.processing == ("back_projection",)
    assert cloud.applied_transform is None


@pytest.mark.parametrize(
    "points",
    [
        [[0.0, 0.0, 1.0]], np.ones((48, 3), dtype=np.float32), np.ones((48, 3), dtype=int),
        np.ones((48, 2)), np.ones(3), np.ones((48, 3), dtype=">f8"),
        np.empty((0, 3)), np.ones((49, 3)),
        np.full((48, 3), np.nan), np.full((48, 3), np.inf), -np.ones((48, 3)),
    ],
    ids=["list", "float32", "int", "columns", "flat", "big-endian", "empty",
         "more-than-valid-pixels", "nan", "inf", "behind-camera"],
)
def test_invalid_points(cloud, points):
    refuse_change(INVALID, cloud, points_m=points, pixels_uv=None)


def test_invalid_pixels(cloud):
    good = cloud.pixels_uv
    outside, negative, duplicate = good.copy(), good.copy(), good.copy()
    outside[-1] = [8, 5]
    negative[0] = [-1, 0]
    duplicate[1] = duplicate[0]
    for bad in (good[:-1], good.astype(np.int64), good.astype(float), good[::-1].copy(),
                outside, negative, duplicate, good.tolist()):
        refuse_change(INVALID, cloud, pixels_uv=bad)


def test_pixel_correspondence_is_optional(cloud):
    assert dataclasses.replace(cloud, pixels_uv=None).pixels_uv is None


def test_state_and_frame_must_agree(cloud):
    world = transform_to_world(cloud, make_transform())
    body = Frame("camera_link", Convention.BODY)
    for source, changes in (
        (cloud, {"frame": WORLD}),
        (cloud, {"frame": body}),
        (cloud, {"applied_transform": make_transform()}),
        (world, {"frame": OPTICAL}),
        (world, {"applied_transform": None}),
        (world, {"frame": Frame("robot_base", Convention.WORLD)}),
        (world, {"applied_transform": make_transform(child=body)}),
    ):
        refuse_change(ReasonCode.INVALID_FRAME, source, **changes)


def test_other_metadata_is_validated(cloud):
    refuse_change(INVALID, cloud, capture_id="")
    refuse_change(INVALID, cloud, source_type="synthetic")
    refuse_change(INVALID, cloud, processing=())
    refuse_change(INVALID, cloud, processing="back_projection")
    refuse_change(INVALID, cloud, source_quality=None)
    refuse_change(ReasonCode.INVALID_TIMESTAMP, cloud, time=0)
    refuse_change(ReasonCode.INVALID_INTRINSICS, cloud, intrinsics=None)
    refuse_change(ReasonCode.INVALID_TRANSFORM, cloud, frame=WORLD, applied_transform=np.eye(4))


def test_synthetic_cloud_cannot_become_verified(cloud):
    verified = CalibrationRecord(
        "cal", Status.VERIFIED, Provenance.PHYSICAL_MEASUREMENT,
        CaptureTime(ClockDomain.UTC, 1), "report",
    )
    code = ReasonCode.INVALID_CALIBRATION
    refuse_change(code, cloud, intrinsics=make_intrinsics(calibration=verified))
    world = transform_to_world(cloud, make_transform())
    refuse_change(code, world, applied_transform=make_transform(calibration=verified))
    assert world.source_type is SourceType.SYNTHETIC


def test_output_is_immutable(cloud):
    for item in (cloud, transform_to_world(cloud, make_transform())):
        for array in (item.points_m, item.pixels_uv):
            with pytest.raises(ValueError):
                array[0, 0] = 1
            with pytest.raises(ValueError):
                array.setflags(write=True)
        with pytest.raises(dataclasses.FrozenInstanceError):
            item.frame = WORLD


def test_inputs_are_copied(cloud):
    points, pixels = cloud.points_m.copy(), cloud.pixels_uv.copy()
    copy = dataclasses.replace(cloud, points_m=points, pixels_uv=pixels)
    points[:] = 9.0
    pixels[:] = 0
    np.testing.assert_array_equal(copy.points_m, cloud.points_m)
    np.testing.assert_array_equal(copy.pixels_uv, cloud.pixels_uv)
