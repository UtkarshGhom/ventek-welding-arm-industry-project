"""Phase 4A: ROS messages to observations, recording and replay. No ROS is used here."""

import ast
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gazebo_cell as cell  # noqa: E402
import ros_fakes as ros  # noqa: E402

from src.team5_vision.capture_writer import write_capture  # noqa: E402
from src.team5_vision.observation import (  # noqa: E402
    CalibrationProvenance,
    CalibrationStatus,
    CaptureError,
    ClockDomain,
    ReasonCode,
    SourceType,
)
from src.team5_vision.reconstruction import back_project  # noqa: E402
from src.team5_vision.sources import ReplayCaptureSource  # noqa: E402
from src.team5_vision.sources.ros_messages import (  # noqa: E402
    BODY_FROM_OPTICAL,
    MessageMatcher,
    RosCameraConfig,
    build_observation,
    capture_time,
    check_image_frame,
    check_optical_axes,
    decode_depth,
    decode_intrinsics,
    decode_points,
    decode_rgb,
    transform_matrix,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = RosCameraConfig()
CAMERA = cell.simulated_camera(64, 48)
DEPTH = np.linspace(0.3, 0.9, 64 * 48, dtype="<f4").reshape(48, 64)


def refused(code, function, *arguments, **options):
    with pytest.raises(CaptureError) as caught:
        function(*arguments, **options)
    assert caught.value.code is code


def camera_pose():
    return cell.link_poses(ros.SCAN_POSE)[cell.CAMERA_FRAME]


def messages(depth=DEPTH, **times):
    return (
        ros.image(depth, "32FC1", times.get("depth", ros.STAMP)),
        ros.camera_info(CAMERA, times.get("info", ros.STAMP)),
        ros.transform(camera_pose(), stamp_ns=times.get("pose", ros.STAMP)),
    )


# Depth encoding

@pytest.mark.parametrize("big_endian", [False, True])
@pytest.mark.parametrize("padding", [0, 12])
def test_float_depth_is_metres_for_any_layout(padding, big_endian):
    message = ros.image(DEPTH, "32FC1", padding=padding, big_endian=big_endian)
    decoded = decode_depth(message)
    assert decoded.dtype == np.dtype("<f4")
    assert np.array_equal(decoded, DEPTH)


def test_integer_depth_is_millimetres():
    decoded = decode_depth(ros.image(np.array([[0, 451], [1000, 65535]], "<u2"), "16UC1"))
    assert np.allclose(decoded, [[0, 0.451], [1.0, 65.535]])


def test_unknown_or_truncated_images_are_refused():
    refused(ReasonCode.UNSUPPORTED_UNITS, decode_depth, ros.image(DEPTH, "64FC1"))
    short = ros.image(DEPTH, "32FC1")
    short.data = short.data[:-4]
    refused(ReasonCode.INVALID_ARRAY, decode_depth, short)
    narrow = ros.image(DEPTH, "32FC1")
    narrow.step = 8
    refused(ReasonCode.INVALID_ARRAY, decode_depth, narrow)


def test_colour_order():
    pixel = np.array([[[1, 2, 3]]], "u1")
    assert decode_rgb(ros.image(pixel, "rgb8")).tolist() == [[[1, 2, 3]]]
    assert decode_rgb(ros.image(pixel, "bgr8")).tolist() == [[[3, 2, 1]]]


def test_point_cloud_layout():
    points = np.arange(48 * 64 * 3, dtype="<f4").reshape(48, 64, 3)
    assert np.array_equal(decode_points(ros.cloud(points)), points)


# CameraInfo

def test_intrinsics_are_taken_as_published_and_never_verified():
    camera = decode_intrinsics(ros.camera_info(CAMERA))
    assert (camera.fx, camera.cy, camera.width) == (CAMERA["fx"], CAMERA["cy"], 64)
    assert camera.calibration.status is CalibrationStatus.UNVERIFIED
    assert camera.calibration.provenance is CalibrationProvenance.SIMULATION_MODEL


@pytest.mark.parametrize("changes", [
    {"d": [0.1, 0, 0, 0, 0]},
    {"k": [0.0] * 9},
    {"k": [float("nan")] * 9},
    {"binning_x": 2},
    {"roi": ros.Msg(x_offset=4, y_offset=0, width=32, height=48)},
    {"r": [0.0, -1, 0, 1, 0, 0, 0, 0, 1]},
    {"p": [900.0, 0, 32, 0, 0, 900, 24, 0, 0, 0, 1, 0]},
])
def test_unusable_camera_info_is_refused(changes):
    refused(ReasonCode.INVALID_INTRINSICS, decode_intrinsics, ros.camera_info(CAMERA, **changes))


# Time

def test_message_time_is_simulation_time():
    time = capture_time(ros.header(3_000_000_007).stamp)
    assert (time.clock_domain, time.stamp_ns) == (ClockDomain.SIMULATION, 3_000_000_007)
    refused(ReasonCode.INVALID_TIMESTAMP, capture_time, ros.header(0).stamp)
    refused(ReasonCode.INVALID_TIMESTAMP, capture_time, ros.Msg(sec=1, nanosec=10**9))


def test_unsynchronised_inputs_are_refused():
    refused(ReasonCode.INVALID_TIMESTAMP, build_observation, "x",
            *messages(info=ros.STAMP + 6_000_000))
    # A wall-clock TF stamp, as published by launch/simulation.launch.py.
    refused(ReasonCode.STALE_TRANSFORM, build_observation, "x",
            *messages(pose=1_798_000_000 * 10**9))


def test_matcher_pairs_by_time_and_restarts_after_a_reset():
    matcher = MessageMatcher("depth", ("info",), 5_000_000)

    def add(name, ms):
        return matcher.add(name, ros.Msg(header=ros.header(ms * 1_000_000), id=ms))

    assert add("depth", 100) is None
    assert add("info", 133) is None
    match = add("depth", 134)
    assert (match["depth"].id, match["info"].id) == (134, 133)
    assert add("info", 134) is None  # an older frame is not reused
    assert add("depth", 50) is None and matcher.resets == 1
    assert add("info", 50)["depth"].id == 50


# Frames and TF

def test_image_frame_must_belong_to_the_expected_sensor():
    for name in (ros.SENSOR_FRAME, "ventek_welding_cell/camera_link/oak_d_lite_camera",
                 "camera_optical_frame"):
        check_image_frame(name, CONFIG)
    for name in ("", "camera_link", "world", "cell/link_6/other_camera"):
        refused(ReasonCode.INVALID_FRAME, check_image_frame, name, CONFIG)


def test_optical_axes_match_the_xacro():
    assert np.allclose(ros.body_from_optical()[:3, :3], BODY_FROM_OPTICAL, atol=1e-6)
    check_optical_axes(ros.transform(ros.body_from_optical()))
    refused(ReasonCode.INVALID_FRAME, check_optical_axes, ros.transform(np.eye(4)))


def test_transform_conversion_and_refusals():
    message = ros.transform(camera_pose())
    assert np.allclose(transform_matrix(message), camera_pose(), atol=1e-9)
    message.transform.rotation.w += 0.5
    refused(ReasonCode.INVALID_TRANSFORM, transform_matrix, message)
    depth, info, _ = messages()
    swapped = ros.transform(camera_pose(), parent="robot_base_link")
    refused(ReasonCode.INVALID_FRAME, build_observation, "x", depth, info, swapped)


# Capture and replay

def test_recorded_capture_replays_exactly(tmp_path):
    raw = DEPTH.copy()
    raw[0, :5] = [np.inf, -np.inf, np.nan, 0.0, 9.0]
    observation, stored = build_observation("sim_001", *messages(raw))
    assert observation.source_type is SourceType.SIMULATION
    assert observation.calibration_status is CalibrationStatus.UNVERIFIED
    rgb = np.zeros((48, 64, 3), "u1")
    folder = write_capture(observation, stored, tmp_path, {"rgb": rgb}, {"latency_sim_ms": 1.0})
    replayed = ReplayCaptureSource(folder).capture()
    assert replayed.depth_m.tobytes() == observation.depth_m.tobytes()
    assert replayed.quality == observation.quality and replayed.quality.non_finite == 3
    assert np.array_equal(replayed.world_from_sensor.parent_from_child,
                          observation.world_from_sensor.parent_from_child)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["sim_001"]
    with pytest.raises(FileExistsError):
        write_capture(observation, stored, tmp_path)
    data = bytearray((folder / "depth.npy").read_bytes())
    data[-1] ^= 1
    (folder / "depth.npy").write_bytes(data)
    refused(ReasonCode.CHECKSUM_MISMATCH, ReplayCaptureSource(folder).capture)


def test_failed_write_leaves_nothing_behind(tmp_path):
    observation, stored = build_observation("sim_001", *messages())
    refused(ReasonCode.CHECKSUM_MISMATCH, write_capture, observation, stored + 0.01, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_synthetic_or_unsafe_captures_are_not_recorded(tmp_path):
    observation = ReplayCaptureSource(
        Path(__file__).parent / "fixtures" / "tjoint_nominal").capture()
    refused(ReasonCode.MALFORMED_MANIFEST, write_capture, observation, observation.depth_m,
            tmp_path)
    unsafe, raw = build_observation("../x", *messages())
    refused(ReasonCode.UNSAFE_PATH, write_capture, unsafe, raw, tmp_path)


# Live source, with rclpy replaced

def live_source(monkeypatch, sent, lookup, **options):
    ros.install_fake_ros(monkeypatch, sent, lookup)
    module = importlib.import_module("src.team5_vision.sources.ros_live")
    monkeypatch.delitem(sys.modules, module.__name__)
    return module.RosCaptureSource(timeout_s=0.2, **options)


def poses(target, source, stamp_ns):
    matrix = camera_pose() if target == "world" else ros.body_from_optical()
    return ros.transform(matrix, target, source, stamp_ns)


def camera_stream():
    depth, info, _ = messages()
    points = np.zeros((48, 64, 3), "<f4")
    return [
        (CONFIG.info_topic, info), (CONFIG.depth_topic, depth),
        (CONFIG.image_topic, ros.image(np.zeros((48, 64, 3), "u1"), "rgb8")),
        (CONFIG.points_topic, ros.cloud(points)),
    ]


def test_live_source_waits_for_the_pose(monkeypatch, tmp_path):
    attempts = []

    def late(*arguments):
        attempts.append(arguments)
        return poses(*arguments) if len(attempts) > 2 else None

    frame = live_source(monkeypatch, camera_stream(), late, with_points=True).capture_frame()
    assert frame.details["latency_sim_ms"] == 20.0
    assert frame.details["image_frame_id"] == ros.SENSOR_FRAME
    extras = {"rgb": frame.rgb, "points": frame.points}
    folder = write_capture(frame.observation, frame.raw_depth_m, tmp_path, extras, frame.details)
    assert json.loads((folder / "recording.json").read_text())["depth_encoding"] == "32FC1"


def test_live_source_never_invents_data(monkeypatch):
    refused(ReasonCode.NO_SENSOR_DATA, live_source(monkeypatch, [], poses).capture)
    refused(ReasonCode.MISSING_TRANSFORM,
            live_source(monkeypatch, camera_stream(), lambda *_: None).capture)
    only_depth = [item for item in camera_stream() if item[0] == CONFIG.depth_topic]
    refused(ReasonCode.NO_SENSOR_DATA, live_source(monkeypatch, only_depth, poses).capture)


# Evaluation tools and repository consistency

def test_points_check_recognises_axes_and_pixel_centres():
    import evaluate_simulation as evaluation

    published = dict(CAMERA, cx=CAMERA["cx"] + 0.5)  # published half a pixel away from the truth
    depth, _, pose = messages()
    observation, _ = build_observation("x", depth, ros.camera_info(published), pose)
    truth, _ = build_observation("x", *messages())
    optical = back_project(truth).points_m
    points = np.full((48, 64, 3), np.nan, "<f4")
    points[truth.valid_mask] = optical @ BODY_FROM_OPTICAL.T
    found = evaluation.compare_points(observation, points)
    assert found["cloud_axes"] == "body"
    assert found["implied_intrinsics"]["cx"] == pytest.approx(CAMERA["cx"], abs=1e-3)


def test_gazebo_pose_text_is_compared_with_tf():
    import evaluate_simulation as evaluation

    link = cell.link_poses(ros.SCAN_POSE)["link_6"]
    q = ros.transform(link).transform.rotation
    x, y, z = link[:3, 3] + [0.003, 0, 0]
    text = (
        'pose {\n  name: "ventek_welding_cell"\n  id: 8\n  position {\n  }\n'
        '  orientation {\n    w: 1\n  }\n}\n'
        f'pose {{\n  name: "link_6"\n  id: 9\n  position {{\n    x: {x}\n    y: {y}\n    z: {z}\n'
        f'  }}\n  orientation {{\n    x: {q.x}\n    y: {q.y}\n    z: {q.z}\n    w: {q.w}\n  }}\n}}\n'
    )
    observation, _ = build_observation("x", *messages())
    found = evaluation.compare_pose(observation, text)
    assert found["translation_error_mm"] == pytest.approx(3.0, abs=1e-3)
    assert found["rotation_error_deg"] < 1e-3


def test_rehearsal_from_messages_to_seam(tmp_path, monkeypatch, capsys):
    """The whole chain on an image of the cell model. This is not a Gazebo capture."""
    import evaluate_simulation as evaluation

    camera = cell.simulated_camera(320, 240)
    depth = cell.render_depth(cell.triangles(ros.SCAN_POSE), camera_pose(), camera)
    observation, raw = build_observation(
        "rehearsal", ros.image(depth.astype("<f4"), "32FC1"), ros.camera_info(camera),
        ros.transform(camera_pose()))
    write_capture(observation, raw, tmp_path / "recorded")
    monkeypatch.setattr(sys, "argv", [
        "evaluate", str(tmp_path / "recorded"), "--output", str(tmp_path / "out"),
        "--workpiece", "t_joint"])
    evaluation.main()
    capsys.readouterr()
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert (summary["found"], summary["missed"]) == (1, 0)
    assert summary["endpoint_error_mm"]["max"] < 3.0
    assert summary["captures"]["rehearsal"]["depth_vs_mesh"]["as_published"]["median_mm"] == (
        pytest.approx(0.0, abs=0.01))


def test_only_the_live_module_imports_ros():
    for path in (ROOT / "src" / "team5_vision").rglob("*.py"):
        imported = {
            name.split(".")[0]
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            for name in (
                [a.name for a in node.names] if isinstance(node, ast.Import)
                else [node.module or ""] if isinstance(node, ast.ImportFrom) and not node.level
                else []
            )
        }
        uses_ros = bool(imported & {"rclpy", "sensor_msgs", "tf2_ros"})
        assert uses_ros == (path.name in ("ros_live.py", "gazebo_recorder.py")), path


def test_names_match_the_simulation_files():
    launch = (ROOT / "launch" / "simulation.launch.py").read_text(encoding="utf-8")
    for topic in (CONFIG.depth_topic, CONFIG.info_topic, CONFIG.image_topic, CONFIG.points_topic):
        assert f"{topic}@sensor_msgs" in launch
    torch = (ROOT / "urdf" / "tool" / "welding_torch.urdf.xacro").read_text(encoding="utf-8")
    assert f'<sensor name="{CONFIG.sensor_name}" type="rgbd_camera">' in torch
    scan = (ROOT / "launch" / "team5_scan.launch.py").read_text(encoding="utf-8")
    assert ",".join(str(a) for a in ros.SCAN_POSE) in scan
    for name in ("launch/team5_scan.launch.py", "scripts/team5_simulation_capture.py"):
        ast.parse((ROOT / name).read_text(encoding="utf-8"), feature_version=(3, 10))
