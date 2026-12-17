"""Team 4 acceptance tests using the shared contracts and the Team 6 mock planner."""

import json
from datetime import datetime, timedelta, timezone
from math import dist, hypot, sin, sqrt

import pytest
from jsonschema import ValidationError, validate

from integration.pipeline import VentekIntegrationPipeline
from src.team4_adaptive import AdaptiveController, SeamTracker
from src.team6_planning import TrajectoryPlanner

START = datetime(2026, 10, 25, 10, 1, 5, tzinfo=timezone.utc)


@pytest.fixture
def track(load_example):
    return SeamTracker(load_example("trajectory_ok"), load_example("scene_ok"),
                       trajectory_revision=1, joint_id="candidate_001")


def reading(tick=0, y_mm=0.4, z_mm=0, **changes):
    return {
        "trajectory_id": "traj_001", "trajectory_revision": 1, "joint_id": "candidate_001",
        "waypoint_index": 1, "timestamp": (START + timedelta(seconds=tick / 10)).isoformat(),
        "valid": True, "frame_id": "robot_base", "position_unit": "m",
        "position_m": [0.442, -0.0525 + y_mm / 1000, 0.785 + z_mm / 1000], **changes,
    }


def checked(track, sample, **kwargs):
    return track.update(1, sample, received_at=sample["timestamp"], **kwargs)


def assert_pause(result, schema):
    validate(result, schema)
    json.dumps(result, allow_nan=False)
    assert result["action_requested"] == "REQUEST_PAUSE"
    assert result["valid"] is False
    assert result["within_limits"] is False
    assert result["proposed_absolute_offset_m"] == [0, 0, 0]
    assert result["speed_proposal_m_s"] is None


@pytest.mark.parametrize("changes", [
    {"timestamp": None}, {"timestamp": "nonsense"}, {"timestamp": "2026-10-25T10:01:05"},
    {"timestamp": (START - timedelta(seconds=0.301)).isoformat()},
    {"timestamp": (START + timedelta(milliseconds=1)).isoformat()},
    {"position_m": None}, {"position_m": [0, 0]}, {"position_m": [True, 0, 0]},
    {"position_m": [0, 0, float("nan")]}, {"position_m": [0, float("inf"), 0]},
    {"position_m": [0, "0", 0]}, {"position_m": [0.443, -0.0525, 0.785]}, {"valid": False}, {"frame_id": "assembly_world"},
    {"position_unit": "mm"}, {"trajectory_id": "other"}, {"trajectory_revision": 0},
    {"trajectory_revision": True}, {"joint_id": "other"}, {"waypoint_index": 2},
])
def test_invalid_observation_pauses(track, load_schema, changes):
    assert_pause(track.update(1, reading(**changes), received_at=START), load_schema("correction"))


@pytest.mark.parametrize("index,sample", [(1, None), (None, {}), (False, {}), ([], {}),
                                         (0, reading(waypoint_index=0))])
def test_missing_observation_or_nonweld_station(track, load_schema, index, sample):
    assert_pause(track.update(index, sample, received_at=START), load_schema("correction"))


def test_inclusive_age_boundary_and_expiration(track, load_schema):
    sample = reading()
    boundary = START + timedelta(seconds=0.3)
    msg = track.update(1, sample, received_at=boundary)
    assert msg["within_limits"]
    assert msg["expires_at"] == "2026-10-25T10:01:05.300Z"
    assert_pause(track.update(1, sample, received_at=boundary + timedelta(milliseconds=1)),
                 load_schema("correction"))
    assert checked(track, reading(4))["within_limits"]


def test_duplicate_out_of_order_conflict_and_recovery(track, load_schema):
    first = checked(track, reading())
    packet = checked(track, reading(1))
    saved = list(packet["proposed_absolute_offset_m"])
    packet["proposed_absolute_offset_m"][1] = 99
    duplicate = track.update(1, reading(1), received_at=START + timedelta(seconds=0.15))
    assert duplicate["seq"] == first["seq"] + 1
    assert duplicate["timestamp"] == packet["timestamp"]
    assert duplicate["proposed_absolute_offset_m"] == saved
    assert_pause(track.update(1, reading(), received_at=START + timedelta(seconds=0.2)),
                 load_schema("correction"))
    assert_pause(checked(track, reading(1, -0.4)), load_schema("correction"))
    recovered = checked(track, reading(2))
    assert recovered["proposed_absolute_offset_m"][1] == pytest.approx(0.000075)


@pytest.mark.parametrize("y_mm,z_mm,action", [
    (0.05, 0, "NO_CORRECTION"), (0.0501, 0, "CORRECT_WITH_REVALIDATION"),
    (0.6, -0.8, "CORRECT_WITH_REVALIDATION"), (0.8, 0.8, "REQUEST_REPLAN"),
    (1.001, 0, "REQUEST_REPLAN"),
])
def test_raw_envelope_and_deadband(track, load_schema, y_mm, z_mm, action):
    msg = checked(track, reading(y_mm=y_mm, z_mm=z_mm))
    validate(msg, load_schema("correction"))
    assert msg["action_requested"] == action
    if action == "REQUEST_REPLAN":
        assert msg["valid"] and not msg["within_limits"]
        assert msg["proposed_absolute_offset_m"] == [0, 0, 0]
        assert checked(track, reading(1, y_mm=-0.2))["proposed_absolute_offset_m"][1] < 0


def test_three_axis_rate_and_filter_use_measurement_clock(track):
    msg = checked(track, reading(y_mm=0.4, z_mm=-0.3))
    assert msg["measurement"]["deviation_m"] == pytest.approx([0, 0.0004, -0.0003])
    assert msg["filtered_offset_m"] == pytest.approx([0, 0.00032, -0.00024])
    previous = msg["proposed_absolute_offset_m"]
    assert previous == pytest.approx([0, 0.000020, -0.000015])
    # Only 20 ms between measurements although the second delivery took 200 ms.
    sample = reading(0.2, y_mm=-0.4, z_mm=0.3)
    next_msg = track.update(1, sample, received_at=START + timedelta(seconds=0.22))
    assert dist(previous, next_msg["proposed_absolute_offset_m"]) <= 0.000005 + 1e-12


def test_return_to_zero_is_rate_limited_and_revalidated(track):
    for tick in range(4):
        last = checked(track, reading(tick))
    last_offset = last["proposed_absolute_offset_m"]
    for tick in range(4, 12):
        msg = checked(track, reading(tick, 0))
        offset = msg["proposed_absolute_offset_m"]
        assert dist(last_offset, offset) <= 0.000025 + 1e-12
        expected = "CORRECT_WITH_REVALIDATION" if any(last_offset) or any(offset) else "NO_CORRECTION"
        assert msg["action_requested"] == expected
        last_offset = offset
    assert last_offset == [0, 0, 0]


def test_revision_reset_rejects_old_stream(track, load_example, load_schema):
    for tick in range(5):
        checked(track, reading(tick))
    updated = SeamTracker(load_example("trajectory_ok"), load_example("scene_ok"),
                          trajectory_revision=2, joint_id="candidate_001", controller=track.controller)
    msg = checked(updated, reading(5, y_mm=-0.5, trajectory_revision=2))
    assert msg["proposed_absolute_offset_m"] == pytest.approx([0, -0.000025, 0])
    assert_pause(checked(track, reading(6)), load_schema("correction"))
    assert_pause(checked(updated, reading(6)), load_schema("correction"))


@pytest.mark.parametrize("field,value", [
    ("status", "FAILED_VALIDATION"), ("next_action", "HOLD"), ("schema_version", "1.0"),
    ("coordinate_frame", "camera"), ("waypoints", []),
])
def test_reject_unusable_nominal_plan(load_example, field, value):
    plan = load_example("trajectory_ok")
    plan[field] = value
    with pytest.raises((ValidationError, ValueError)):
        SeamTracker(plan, load_example("scene_ok"), trajectory_revision=1, joint_id="candidate_001")


@pytest.mark.parametrize("field,value", [
    ("calibration_status", "UNVERIFIED"), ("valid", False), ("candidate_joints", []),
])
def test_reject_unusable_scene(load_example, field, value):
    scene = load_example("scene_ok")
    scene[field] = value
    with pytest.raises(ValueError):
        SeamTracker(load_example("trajectory_ok"), scene, trajectory_revision=1, joint_id="candidate_001")


def test_advisory_is_context_only(track, load_example):
    feedback = load_example("process_feedback_unavailable")
    feedback["advisory_team4"] = {"recommendation": "ADVISE_PROCESS_CHECK", "reason": "synthetic"}
    msg = checked(track, reading(1), process_feedback=feedback)
    assert msg["process_advisory"] == feedback["advisory_team4"]
    assert msg["speed_proposal_m_s"] is None
    assert msg["proposed_absolute_offset_m"] == pytest.approx([0, 0.000025, 0])
    assert checked(track, reading(5), process_feedback=feedback)["process_advisory"] is None
    assert checked(track, reading(6), process_feedback={})["process_advisory"] is None


@pytest.mark.parametrize("settings", [
    {"deadband_m": -1}, {"deadband_m": 0.002}, {"max_rate_m_s": 0},
    {"alpha_filter": float("nan")}, {"alpha_filter": 1.01}, {"timeout_s": 0},
])
def test_invalid_simulation_settings(settings):
    with pytest.raises(ValueError):
        AdaptiveController(**settings)


def test_step_ramp_and_noise_improve_proposed_target_rmse(track):
    # Independent synthetic seam reference and deterministic measurement noise.
    fixed_sq, proposed_sq = [], []
    previous = [0, 0, 0]
    for tick in range(100):
        truth_mm = 0 if tick < 10 else min(0.5, 0.2 + (tick - 10) * 0.005)
        sample = reading(tick, y_mm=truth_mm + 0.015 * sin(tick))
        elapsed = 2.0 + tick / 10  # 2..12 s WELD segment of trajectory_ok
        sample["time_from_start_s"] = elapsed
        sample["position_m"][0] = 0.442 + (0.658 - 0.442) * tick / 100
        msg = track.update(1, sample, received_at=sample["timestamp"], time_from_start_s=elapsed)
        assert msg["measurement"]["planned_position_m"][0] == pytest.approx(sample["position_m"][0])
        offset = msg["proposed_absolute_offset_m"]
        assert msg["within_limits"] and hypot(*offset) <= 0.001
        assert dist(previous, offset) <= 0.000025 + 1e-12
        previous = offset
        fixed_sq.append(truth_mm ** 2)
        proposed_sq.append((truth_mm - offset[1] * 1000) ** 2)
    assert sqrt(sum(fixed_sq) / 100) == pytest.approx(0.38981, abs=1e-5)
    assert sqrt(sum(proposed_sq) / 100) < 0.04


def test_team6_revalidates_absolute_proposals_from_original(track, load_example, load_schema):
    planner = TrajectoryPlanner()
    original = load_example("trajectory_ok")["waypoints"]
    segment = {"start_point_m": original[1]["tcp_position_m"],
               "end_point_m": original[2]["tcp_position_m"]}
    for tick in range(5):
        msg = checked(track, reading(tick))
    offset = msg["proposed_absolute_offset_m"]
    revised = planner.plan_seam(segment, offset_m=offset)
    validate(revised, load_schema("trajectory"))
    assert revised["status"] == "VALIDATED_CANDIDATE"
    assert revised["waypoints"][1]["tcp_position_m"][1] > segment["start_point_m"][1]
    duplicate = checked(track, reading(4))
    repeated = planner.plan_seam(segment, offset_m=duplicate["proposed_absolute_offset_m"])
    assert repeated["waypoints"] == revised["waypoints"]


def test_pipeline_rejects_correction_that_moves_into_clamp():
    # Nominal clearance 50.01 mm. The first positive 0.025 mm step crosses the mock limit.
    pipeline = VentekIntegrationPipeline()
    result = pipeline.run_happy_path(clamp_positions_robot_base_m=[[0.442, -0.00249, 0.785]])
    assert not result["success"]
    assert pipeline.supervisor.state.value == "PAUSED"
    revised = next(e["trajectory"] for e in result["events"] if e["step"] == "8b_correction_revalidated")
    assert revised["validation"]["collision"] == "FAIL"
    assert revised["waypoints"] == []


def test_receipt_clock_and_delayed_sample_after_invalid_input(track, load_schema):
    schema = load_schema("correction")
    assert_pause(track.update(1, reading(), received_at="bad"), schema)
    checked(track, reading())
    assert_pause(checked(track, reading(2, valid=False)), schema)
    assert_pause(track.update(1, reading(1), received_at=START + timedelta(seconds=0.25)), schema)
    assert checked(track, reading(3))["within_limits"]


def test_demo_and_custom_replay(load_schema, load_example, tmp_path, monkeypatch, capsys):
    from src.team4_adaptive import replay

    # Use explicit paths so this also works when the suite runs outside the source tree.
    scene = tmp_path / "scene.json"
    trajectory = tmp_path / "trajectory.json"
    scene.write_text(json.dumps(load_example("scene_ok")), encoding="utf-8")
    trajectory.write_text(json.dumps(load_example("trajectory_ok")), encoding="utf-8")
    args = ["replay", "--trajectory", str(trajectory), "--scene", str(scene)]
    monkeypatch.setattr("sys.argv", args)
    replay.main()
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    for row in rows:
        validate(row, load_schema("correction"))
    assert rows[3] == rows[4]
    assert [row["action_requested"] for row in rows[-2:]] == ["REQUEST_REPLAN", "REQUEST_PAUSE"]

    events = tmp_path / "events.jsonl"
    event = {"received_at": START.isoformat(), "waypoint_index": 1, "observation": reading()}
    events.write_text(json.dumps(event) + "\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", args + ["--events", str(events)])
    replay.main()
    assert json.loads(capsys.readouterr().out)["action_requested"] == "CORRECT_WITH_REVALIDATION"


def test_revalidation_requires_latest_unexpired_proposal(track):
    first = checked(track, reading())
    assert track.ready_for_revalidation(first, now=START)
    assert not track.ready_for_revalidation(first, now=START + timedelta(seconds=0.301))
    checked(track, reading(1))
    assert not track.ready_for_revalidation(first, now=START + timedelta(seconds=0.15))
    replan = checked(track, reading(2, y_mm=1.5))
    assert not track.ready_for_revalidation(replan, now=START + timedelta(seconds=0.2))


@pytest.mark.parametrize("expected,reported", [(7, 6.9), (12.1, 12.1), (1.9, 1.9),
                                               (None, 7), (float("nan"), None)])
def test_interpolation_rejects_wrong_segment_or_time(track, load_schema, expected, reported):
    result = track.update(1, reading(time_from_start_s=reported), received_at=START,
                          time_from_start_s=expected)
    assert_pause(result, load_schema("correction"))
