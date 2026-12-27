"""Phase 1 configuration validation tests for ventek_cell/config/cell_config.yaml."""

from __future__ import annotations

import math
from typing import Any

REQUIRED_TOP_LEVEL_KEYS = {
    "schema_version",
    "profile",
    "cell_name",
    "frames",
    "units",
    "robot",
    "fixture",
    "clamps",
    "timeouts_s",
    "safety",
    "ros_bridge",
    "observability",
}

REQUIRED_TIMEOUT_KEYS = {
    "heartbeat_timeout_s",
    "plc_timeout_s",
    "command_timeout_s",
    "sensor_stale_timeout_s",
    "command_freshness_max_age_s",
    "scan_timeout_s",
    "fixture_rotation_timeout_s",
    "arc_on_timeout_s",
    "max_weld_time_s",
    "estop_deceleration_time_s",
}


def _assert_finite_number(
    value: Any,
    name: str,
    *,
    positive: bool = False,
    non_negative: bool = False,
) -> float:
    """Assert value is a finite int/float (never bool, NaN, or Inf) and return float."""
    assert isinstance(value, (int, float)) and not isinstance(value, bool), (
        f"{name} must be int/float (not bool), got {type(value).__name__}: {value!r}"
    )
    fval = float(value)
    assert math.isfinite(fval), f"{name} must be finite, got {value!r}"
    if positive:
        assert fval > 0.0, f"{name} must be > 0, got {fval}"
    elif non_negative:
        assert fval >= 0.0, f"{name} must be >= 0, got {fval}"
    return fval


def _assert_xyz_mapping(mapping: Any, name: str) -> None:
    """Assert mapping defines finite x, y, z float/int coordinates."""
    assert isinstance(mapping, dict), f"{name} must be a dict, got {type(mapping).__name__}"
    assert set(mapping.keys()) == {"x", "y", "z"}, (
        f"{name} must have exact keys {{'x', 'y', 'z'}}, got {set(mapping.keys())}"
    )
    for axis in ("x", "y", "z"):
        _assert_finite_number(mapping[axis], f"{name}.{axis}")


def _extract_strict_joint_bounds(entry: Any, joint: str) -> tuple[float, float]:
    """Extract (min, max) bounds from a strict {min, max} dict."""
    assert isinstance(entry, dict), (
        f"Joint limit for {joint} must be a {{min, max}} dict, got {entry!r}"
    )
    assert set(entry.keys()) == {"min", "max"}, (
        f"Joint limit for {joint} must have exact keys {{'min', 'max'}}, got {set(entry.keys())}"
    )
    low = _assert_finite_number(entry["min"], f"joint_limits_rad.{joint}.min")
    high = _assert_finite_number(entry["max"], f"joint_limits_rad.{joint}.max")
    return low, high


class TestCellConfig:
    """Validate structure, SI units, kinematics, timeouts, and safety flags."""

    def test_required_top_level_sections(self, cell_config: dict[str, Any]) -> None:
        missing = REQUIRED_TOP_LEVEL_KEYS - set(cell_config.keys())
        assert not missing, f"Missing top-level config keys: {sorted(missing)}"

    def test_identity_and_schema_version(self, cell_config: dict[str, Any]) -> None:
        assert cell_config["schema_version"] == "0.1"
        assert cell_config["profile"] == "simulation"
        assert cell_config["cell_name"] == "ventek_welding_cell"

    def test_frames_configuration(self, cell_config: dict[str, Any]) -> None:
        frames = cell_config["frames"]
        required_frame_keys = (
            "world",
            "robot_base",
            "robot_flange",
            "tcp",
            "camera",
            "fixture_base",
        )
        for key in (*required_frame_keys, "default_state_frame"):
            assert isinstance(frames[key], str)
            assert frames[key].strip() != ""
        assert frames["default_state_frame"] == "robot_base"
        assert frames["default_state_frame"] in {frames[k] for k in required_frame_keys}

    def test_si_units_and_quaternion_order(self, cell_config: dict[str, Any]) -> None:
        units = cell_config["units"]
        assert units["position"] == "m"
        assert units["angle"] == "rad"
        assert units["time"] == "s"
        assert units["quaternion_order"] == "xyzw"

    def test_robot_kinematics_and_limits(self, cell_config: dict[str, Any]) -> None:
        robot = cell_config["robot"]
        dof = robot["dof"]
        assert isinstance(dof, int) and not isinstance(dof, bool) and dof == 6

        joint_names = robot["joint_names"]
        assert len(joint_names) == dof
        assert joint_names == [f"joint_{i}" for i in range(1, dof + 1)]
        joint_name_set = set(joint_names)

        limits = robot["joint_limits_rad"]
        max_vels = robot["max_joint_velocities_rad_s"]
        max_accels = robot["max_joint_accelerations_rad_s2"]
        home = robot["home_position_rad"]
        margin = _assert_finite_number(
            robot["joint_limit_margin_rad"],
            "robot.joint_limit_margin_rad",
            positive=True,
        )

        assert isinstance(limits, dict) and set(limits.keys()) == joint_name_set
        assert isinstance(max_vels, dict) and set(max_vels.keys()) == joint_name_set
        assert isinstance(max_accels, dict) and set(max_accels.keys()) == joint_name_set
        assert len(home) == dof

        for idx, joint in enumerate(joint_names):
            low, high = _extract_strict_joint_bounds(limits[joint], joint)
            assert low < high, f"Invalid joint limits for {joint}: ({low}, {high})"
            home_pos = _assert_finite_number(
                home[idx], f"robot.home_position_rad[{idx}]"
            )
            assert (low + margin) <= home_pos <= (high - margin), (
                f"Home position {home_pos} for {joint} outside margin-adjusted "
                f"[{low + margin}, {high - margin}]"
            )
            _assert_finite_number(
                max_vels[joint], f"max_joint_velocities_rad_s.{joint}", positive=True
            )
            _assert_finite_number(
                max_accels[joint],
                f"max_joint_accelerations_rad_s2.{joint}",
                positive=True,
            )

        max_tcp_vel = _assert_finite_number(
            robot["max_tcp_velocity_m_s"], "robot.max_tcp_velocity_m_s", positive=True
        )
        _assert_finite_number(
            robot["max_tcp_acceleration_m_s2"],
            "robot.max_tcp_acceleration_m_s2",
            positive=True,
        )
        weld_tcp_vel = _assert_finite_number(
            robot["welding_max_tcp_velocity_m_s"],
            "robot.welding_max_tcp_velocity_m_s",
            positive=True,
        )
        assert weld_tcp_vel <= max_tcp_vel
        _assert_xyz_mapping(robot["tcp_offset_m"], "robot.tcp_offset_m")
        _assert_finite_number(
            robot["tool_weight_kg"], "robot.tool_weight_kg", positive=True
        )

    def test_fixture_and_clamps_configuration(self, cell_config: dict[str, Any]) -> None:
        fixture = cell_config["fixture"]
        angle_min = _assert_finite_number(
            fixture["angle_min_rad"], "fixture.angle_min_rad"
        )
        angle_max = _assert_finite_number(
            fixture["angle_max_rad"], "fixture.angle_max_rad"
        )
        assert angle_min < angle_max
        assert angle_min >= -math.pi
        assert angle_max <= math.pi

        max_rot = _assert_finite_number(
            fixture["max_rotation_speed_rad_s"],
            "fixture.max_rotation_speed_rad_s",
            positive=True,
        )
        default_rot = _assert_finite_number(
            fixture["default_rotation_speed_rad_s"],
            "fixture.default_rotation_speed_rad_s",
            positive=True,
        )
        assert default_rot <= max_rot
        _assert_xyz_mapping(
            fixture["position_relative_to_robot_m"],
            "fixture.position_relative_to_robot_m",
        )

        clamps = cell_config["clamps"]
        count = clamps["count"]
        assert isinstance(count, int) and not isinstance(count, bool) and count > 0
        _assert_finite_number(
            clamps["actuation_time_s"], "clamps.actuation_time_s", positive=True
        )
        assert clamps["require_all_locked_for_weld"] is True

    def test_all_timeouts_are_positive(self, cell_config: dict[str, Any]) -> None:
        timeouts = cell_config["timeouts_s"]
        missing = REQUIRED_TIMEOUT_KEYS - set(timeouts.keys())
        assert not missing, f"Missing timeout keys: {sorted(missing)}"
        for key, value in timeouts.items():
            _assert_finite_number(value, f"timeouts_s.{key}", positive=True)

    def test_safety_hard_boundaries_and_envelopes(
        self, cell_config: dict[str, Any]
    ) -> None:
        safety = cell_config["safety"]
        assert safety["require_manual_reset_after_estop"] is True
        assert safety["require_manual_reset_after_collision"] is True
        assert safety["require_manual_reset_after_plc_fault"] is True
        assert safety["allow_auto_resume_from_fault"] is False
        assert safety["plc_read_only"] is True
        assert safety["reject_unvalidated_ai_commands"] is True
        assert safety["hold_position_after_stop"] is True
        assert safety["check_self_collision"] is True
        assert safety["check_environment_collision"] is True

        vel_scale = _assert_finite_number(
            safety["max_joint_velocity_scale"],
            "safety.max_joint_velocity_scale",
            positive=True,
        )
        assert vel_scale <= 1.0
        _assert_finite_number(
            safety["collision_check_rate_hz"],
            "safety.collision_check_rate_hz",
            positive=True,
        )
        _assert_finite_number(
            safety["collision_min_clearance_m"],
            "safety.collision_min_clearance_m",
            positive=True,
        )
        _assert_finite_number(
            safety["robot_padding_m"], "safety.robot_padding_m", non_negative=True
        )

        # workspace_cylinder
        cyl = safety["workspace_cylinder"]
        _assert_finite_number(cyl["radius_m"], "workspace_cylinder.radius_m", positive=True)
        _assert_finite_number(cyl["height_m"], "workspace_cylinder.height_m", positive=True)
        _assert_finite_number(cyl["base_height_m"], "workspace_cylinder.base_height_m")

        # workspace_box_m
        box = safety["workspace_box_m"]
        for axis in ("x", "y", "z"):
            lo = _assert_finite_number(box[f"{axis}_min"], f"workspace_box_m.{axis}_min")
            hi = _assert_finite_number(box[f"{axis}_max"], f"workspace_box_m.{axis}_max")
            assert lo < hi, f"workspace_box_m {axis}_min ({lo}) must be < {axis}_max ({hi})"

        # welding_limits
        weld = safety["welding_limits"]
        for key in ("max_current_A", "max_voltage_V", "max_temperature_C"):
            _assert_finite_number(weld[key], f"welding_limits.{key}", positive=True)

        # fault_response
        fault_response = safety["fault_response"]
        assert isinstance(fault_response, dict) and len(fault_response) > 0
        for key, value in fault_response.items():
            assert isinstance(key, str) and key.strip() != ""
            assert isinstance(value, str) and value.strip() != ""

    def test_ros_bridge_and_observability(self, cell_config: dict[str, Any]) -> None:
        ros_bridge = cell_config["ros_bridge"]
        assert ros_bridge["state_topic"] == "/cell/state"
        _assert_finite_number(
            ros_bridge["publish_rate_hz"], "ros_bridge.publish_rate_hz", positive=True
        )
        assert isinstance(ros_bridge["use_sim_time"], bool)

        obs = cell_config["observability"]
        assert isinstance(obs["log_directory"], str) and obs["log_directory"].strip() != ""
        filename = obs["jsonl_filename"]
        assert isinstance(filename, str)
        assert filename == filename.strip() and filename != ""
        assert "/" not in filename and "\\" not in filename
        assert filename.endswith(".jsonl") and len(filename) > len(".jsonl")
