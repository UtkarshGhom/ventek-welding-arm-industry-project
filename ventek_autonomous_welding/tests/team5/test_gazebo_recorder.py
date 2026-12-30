"""Unit tests for the Team 5 Gazebo RGB-D recorder (no ROS required)."""

from __future__ import annotations

import json
import numpy as np
import pytest

from src.team5_vision.config import ObservationLimits
from src.team5_vision.observation import (
    CalibrationProvenance,
    CalibrationStatus,
    CaptureError,
    ClockDomain,
    FrameConvention,
    ReasonCode,
    SourceType,
)
from src.team5_vision.reconstruction import reconstruct
from src.team5_vision.sources.gazebo_recorder import (
    RawCameraInfo,
    RawDepthFrame,
    intrinsics_from_camera_info,
    parse_gz_pose_info,
    quat_xyzw_to_matrix,
    stamp_to_ns,
    validate_depth_frame,
    write_capture_directory,
)
from src.team5_vision.sources.replay import MANIFEST_VERSION, ReplayCaptureSource


def _sample_info(width=16, height=12, cx=8.0, cy=6.0, d=(0.0, 0.0, 0.0, 0.0, 0.0)):
    return RawCameraInfo(
        width=width,
        height=height,
        distortion_model="plumb_bob",
        d=d,
        k=(100.0, 0.0, cx, 0.0, 100.0, cy, 0.0, 0.0, 1.0),
        frame_id="ventek_welding_cell/link_6/oak_d_lite_camera",
        stamp_ns=1_000_000_000,
    )


def _sample_depth(width=16, height=12, value=0.6, encoding="32FC1", is_bigendian=False):
    arr = np.full((height, width), value, dtype="<f4")
    return RawDepthFrame(
        width=width,
        height=height,
        encoding=encoding,
        step=width * 4,
        is_bigendian=is_bigendian,
        depth_m=arr,
        frame_id="ventek_welding_cell/link_6/oak_d_lite_camera",
        stamp_ns=1_000_000_000,
    )


def test_intrinsics_half_pixel_adjustment_and_unverified_origin():
    intr = intrinsics_from_camera_info(_sample_info(), apply_half_pixel_shift=True)
    assert intr.cx == 7.5
    assert intr.cy == 5.5
    assert intr.calibration.status is CalibrationStatus.UNVERIFIED
    assert intr.calibration.provenance is CalibrationProvenance.SIMULATION_MODEL

    raw = intrinsics_from_camera_info(_sample_info(), apply_half_pixel_shift=False)
    assert raw.cx == 8.0
    assert raw.cy == 6.0


def test_intrinsics_rejects_nonzero_distortion():
    info = _sample_info(d=(0.1, 0.0, 0.0, 0.0, 0.0))
    with pytest.raises(CaptureError) as exc:
        intrinsics_from_camera_info(info)
    assert exc.value.code is ReasonCode.INVALID_INTRINSICS


def test_depth_validation_rejects_wrong_encoding_and_endianness():
    intr = intrinsics_from_camera_info(_sample_info())
    with pytest.raises(CaptureError) as exc:
        validate_depth_frame(_sample_depth(encoding="16UC1"), intr)
    assert exc.value.code is ReasonCode.UNSUPPORTED_UNITS

    with pytest.raises(CaptureError) as exc2:
        validate_depth_frame(_sample_depth(is_bigendian=True), intr)
    assert exc2.value.code is ReasonCode.INVALID_ARRAY


def test_parse_gz_pose_info_extracts_named_link_without_cross_block_leak():
    text = """
header {
  stamp {
    sec: 12
    nsec: 500000000
  }
}
pose {
  name: "link_5"
  id: 53
  position {
    x: 0.9
    z: 0.98
  }
  orientation {
    w: 1
  }
}
pose {
  name: "link_6"
  id: 56
  position {
    x: 0.9803
    z: 0.9769
  }
  orientation {
    y: 0.0056
    w: 0.99998432
  }
}
"""
    sample = parse_gz_pose_info(text, "link_6")
    assert sample.stamp_ns == 12_500_000_000
    assert np.allclose(sample.matrix[:3, 3], [0.9803, 0.0, 0.9769])
    assert np.allclose(sample.matrix[:3, :3].T @ sample.matrix[:3, :3], np.eye(3), atol=1e-6)

    with pytest.raises(CaptureError) as exc:
        parse_gz_pose_info(text, "missing_link")
    assert exc.value.code is ReasonCode.MISSING_TRANSFORM


def test_write_capture_round_trip_and_reconstruction(tmp_path):
    pose = quat_xyzw_to_matrix(0.0, 1.0, 0.0, 0.0, 0.55, 0.0, 1.35)
    rgb = np.zeros((12, 16, 3), dtype=np.uint8)
    rgb[:, :, 0] = 200
    capture_dir = write_capture_directory(
        tmp_path,
        capture_id="gz_unit_test_001",
        depth_frame=_sample_depth(value=0.6),
        camera_info=_sample_info(),
        world_from_sensor_matrix=pose,
        pose_time_ns=1_005_000_000,
        pose_calibration_id="gazebo-pose-info-test",
        rgb_image=rgb,
        recording_meta={"pose_source": "gazebo_pose"},
        verify_replay=True,
    )
    manifest = json.loads((capture_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == MANIFEST_VERSION
    assert manifest["source_type"] == "simulation"
    assert manifest["intrinsics"]["calibration"]["status"] == "UNVERIFIED"
    assert manifest["intrinsics"]["calibration"]["provenance"] == "simulation_model"
    assert manifest["world_from_sensor"]["calibration"]["status"] == "UNVERIFIED"
    assert manifest["sensor_frame"] == {
        "frame_id": "camera_optical_frame",
        "convention": "optical",
    }
    assert (capture_dir / "sidecar" / "rgb.png").is_file()
    assert (capture_dir / "sidecar" / "recording_meta.json").is_file()

    obs = ReplayCaptureSource(capture_dir).capture()
    assert obs.source_type is SourceType.SIMULATION
    assert obs.time.clock_domain is ClockDomain.SIMULATION
    assert obs.calibration_status is CalibrationStatus.UNVERIFIED
    assert obs.sensor_frame.convention is FrameConvention.OPTICAL

    rec = reconstruct(obs)
    assert rec.diagnostics.numerically_valid is True
    assert rec.diagnostics.physically_verified is False
    assert np.allclose(rec.world_cloud.points_m[:, 2], 0.75, atol=1e-6)


def test_write_capture_refuses_stale_pose_and_low_coverage(tmp_path):
    pose = quat_xyzw_to_matrix(0.0, 0.0, 0.0, 1.0, 0.55, 0.0, 1.2)
    with pytest.raises(CaptureError) as exc:
        write_capture_directory(
            tmp_path,
            capture_id="stale_pose",
            depth_frame=_sample_depth(),
            camera_info=_sample_info(),
            world_from_sensor_matrix=pose,
            pose_time_ns=1_050_000_000,  # 50 ms skew > 20 ms default
            pose_calibration_id="test",
            limits=ObservationLimits(),
        )
    assert exc.value.code is ReasonCode.STALE_TRANSFORM
    assert not (tmp_path / "stale_pose").exists()

    with pytest.raises(CaptureError) as exc2:
        write_capture_directory(
            tmp_path,
            capture_id="bad_cov",
            depth_frame=_sample_depth(value=np.inf),
            camera_info=_sample_info(),
            world_from_sensor_matrix=pose,
            pose_time_ns=1_000_000_000,
            pose_calibration_id="test",
        )
    assert exc2.value.code is ReasonCode.INSUFFICIENT_DEPTH_COVERAGE
    assert not (tmp_path / "bad_cov").exists()


def test_stamp_to_ns_validation():
    assert stamp_to_ns(3, 500) == 3_000_000_500
    with pytest.raises(CaptureError):
        stamp_to_ns(-1, 0)
    with pytest.raises(CaptureError):
        stamp_to_ns(0, 1_000_000_000)
