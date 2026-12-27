"""Phase 4 tests for the synchronous fail-closed SafetyGate."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import pytest
from pydantic import ValidationError

import ventek_cell.core as core_pkg
from ventek_cell.adapters import (
    DEFAULT_FIXTURE_ANGLE_TOL_RAD,
    FixtureClampAdapter,
    FixtureClampError,
    FixtureClampSnapshot,
    MockFixtureClampAdapter,
    MockPLCSafetyAdapter,
    MockRobotAdapter,
    MockSensorAggregator,
    PLCSafetySnapshot,
    SensorAdapterError,
)
from ventek_cell.core.safety_gate import (
    DEFAULT_AI_SOURCES,
    DEFAULT_SAFETY_FAULT_PRECEDENCE,
    SafetyCheckResult,
    SafetyGate,
    SafetyGateConfig,
    SafetyGateVerdict,
    WorkspaceBox,
    WorkspaceCylinder,
)
from ventek_cell.schemas import (
    CellCommand,
    ClampState,
    ClampStatePayload,
    CommandAction,
    DataQuality,
    DataQualityReport,
    FaultCode,
    FixtureState,
    FixtureStatePayload,
    PayloadTimestamps,
    SensorFrame,
    TrajectoryValidation,
    TrajectoryWaypoint,
    ValidationStatus,
    WaypointPhase,
)

UTC_ORIGIN = datetime(2026, 10, 25, 15, 0, 0, tzinfo=timezone.utc)

CHECK_NAMES: tuple[str, ...] = (
    "command_freshness",
    "idempotency",
    "robot_readiness",
    "fixture_readiness_bounds",
    "clamp_interlocks",
    "plc_health",
    "estop_inactive",
    "trajectory_bounds",
    "ai_command_validation",
    "sensor_quality",
)

NOMINAL_QUAT: tuple[float, float, float, float] = (0.0, 0.7071, 0.0, 0.7071)


class VirtualClock:
    """Deterministic virtual UTC clock with zero wall-clock sleeping."""

    def __init__(self, start: datetime = UTC_ORIGIN) -> None:
        self._now = start
        self.slept_s: float = 0.0

    def now(self) -> datetime:
        return self._now

    def __call__(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> datetime:
        self._now = self._now + timedelta(seconds=seconds)
        return self._now

    def sleep(self, seconds: float) -> None:
        if seconds < 0.0:
            raise ValueError(f"Virtual sleep duration must be >= 0.0, got {seconds}.")
        self.slept_s += seconds
        self.advance(seconds)


def _make_waypoint(
    time_from_start_s: float,
    joint_positions_rad: tuple[float, ...],
    tcp_position_m: tuple[float, float, float],
    phase: WaypointPhase,
) -> TrajectoryWaypoint:
    return TrajectoryWaypoint(
        time_from_start_s=time_from_start_s,
        joint_positions_rad=joint_positions_rad,
        tcp_position_m=tcp_position_m,
        tcp_orientation_xyzw=NOMINAL_QUAT,
        phase=phase,
    )


def _make_nominal_waypoints() -> tuple[TrajectoryWaypoint, ...]:
    return (
        _make_waypoint(
            0.0,
            (0.0, -1.2, 1.3, 0.0, 0.1, 0.0),
            (0.45, -0.05, 0.75),
            WaypointPhase.APPROACH,
        ),
        _make_waypoint(
            0.5,
            (0.1, -1.0, 1.1, 0.0, 0.2, 0.0),
            (0.50, 0.0, 0.60),
            WaypointPhase.WELD,
        ),
        _make_waypoint(
            1.0,
            (0.0, -1.4, 1.5, 0.0, 0.0, 0.0),
            (0.45, -0.05, 0.80),
            WaypointPhase.RETREAT,
        ),
    )


NOMINAL_WAYPOINTS: tuple[TrajectoryWaypoint, ...] = _make_nominal_waypoints()


def _make_passing_validation() -> TrajectoryValidation:
    return TrajectoryValidation(
        ik=ValidationStatus.PASS,
        joint_limits=ValidationStatus.PASS,
        singularity=ValidationStatus.PASS,
        collision=ValidationStatus.PASS,
        velocity_acceleration=ValidationStatus.PASS,
        torque=ValidationStatus.PASS,
    )


def _make_timestamps(ts: datetime) -> PayloadTimestamps:
    return PayloadTimestamps(sample_time=ts, publish_time=ts, arrival_time=ts)


def _make_command(
    action: CommandAction,
    decision_id: str,
    now: datetime,
    *,
    seq: int = 1,
    timeout_s: float = 5.0,
    job_id: Optional[str] = None,
    target_fixture_angle_rad: Optional[float] = None,
    trajectory_ref: Optional[str] = None,
    human_confirmed: bool = False,
    source: str = "team1",
    metadata: Optional[dict[str, Any]] = None,
    data_quality: Optional[DataQualityReport] = None,
    sample_time: Optional[datetime] = None,
) -> CellCommand:
    if action == CommandAction.LOAD_JOB and job_id is None:
        job_id = "job_safety_001"
    if action == CommandAction.ROTATE_FIXTURE and target_fixture_angle_rad is None:
        target_fixture_angle_rad = 0.785398
    if action == CommandAction.EXECUTE_WELD and trajectory_ref is None:
        trajectory_ref = "traj_nominal_001"
    ts = now if sample_time is None else sample_time
    kwargs: dict[str, Any] = {
        "decision_id": decision_id,
        "seq": seq,
        "action": action,
        "frame_id": "robot_base",
        "timestamps": _make_timestamps(ts),
        "timeout_s": timeout_s,
        "job_id": job_id,
        "target_fixture_angle_rad": target_fixture_angle_rad,
        "trajectory_ref": trajectory_ref,
        "human_confirmed": human_confirmed,
        "source": source,
        "metadata": {} if metadata is None else metadata,
    }
    if data_quality is not None:
        kwargs["data_quality"] = data_quality
    return CellCommand(**kwargs)


def _record_frame(
    sensors: MockSensorAggregator,
    ts: datetime,
    *,
    sensor_id: str = "seam_cam",
    seq: int = 1,
    quality: DataQuality = DataQuality.OK,
    is_stale: bool = False,
    reasons: tuple[str, ...] = (),
) -> DataQualityReport:
    if (quality != DataQuality.OK or is_stale) and not reasons:
        reasons = ("injected frame quality issue",)
    frame = SensorFrame(
        producer="team3_vision",
        sensor_id=sensor_id,
        seq=seq,
        frame_id="robot_base",
        timestamps=_make_timestamps(ts),
        data_quality=DataQualityReport(
            quality=quality,
            is_stale=is_stale,
            reasons=reasons,
        ),
        readings={"seam_confidence": 0.99},
        is_simulated=True,
    )
    return sensors.record_frame(frame)


@dataclass
class GateHarness:
    clock: VirtualClock
    robot: MockRobotAdapter
    fixture: MockFixtureClampAdapter
    plc: MockPLCSafetyAdapter
    sensors: MockSensorAggregator
    gate: SafetyGate


def _build_harness(
    *,
    config: Optional[SafetyGateConfig] = None,
    record_frame: bool = True,
    trajectory_lookup: Optional[dict[str, Sequence[TrajectoryWaypoint]]] = None,
    validation_lookup: Optional[dict[str, TrajectoryValidation]] = None,
    gate_kwargs: Optional[dict[str, Any]] = None,
) -> GateHarness:
    clock = VirtualClock()
    robot = MockRobotAdapter(latency_s=0.0, clock=clock.now, sleep_fn=clock.sleep)
    fixture = MockFixtureClampAdapter(
        latency_s=0.0, clock=clock.now, sleep_fn=clock.sleep
    )
    plc = MockPLCSafetyAdapter(latency_s=0.0, clock=clock.now, sleep_fn=clock.sleep)
    sensors = MockSensorAggregator(clock=clock.now, sleep_fn=clock.sleep)
    if record_frame:
        report = _record_frame(sensors, clock.now())
        assert report.quality == DataQuality.OK
    extras: dict[str, Any] = dict(gate_kwargs or {})
    if trajectory_lookup is not None:
        extras["trajectory_lookup"] = trajectory_lookup
    if validation_lookup is not None:
        extras["validation_lookup"] = validation_lookup
    gate = SafetyGate(
        robot=robot,
        fixture=fixture,
        plc=plc,
        sensors=sensors,
        config=config,
        clock=clock.now,
        **extras,
    )
    return GateHarness(
        clock=clock,
        robot=robot,
        fixture=fixture,
        plc=plc,
        sensors=sensors,
        gate=gate,
    )


def _check_by_name(verdict: SafetyGateVerdict, name: str) -> SafetyCheckResult:
    matches = [check for check in verdict.checks if check.name == name]
    assert len(matches) == 1, f"expected exactly one {name!r} check"
    return matches[0]


def _failed_names(verdict: SafetyGateVerdict) -> set[str]:
    return {check.name for check in verdict.checks if not check.passed}


def _make_fixture_snapshot(
    ts: datetime,
    *,
    fixture_state: FixtureState = FixtureState.LOCKED,
    angle_rad: float = 0.0,
    clamp_state: ClampState = ClampState.LOCKED,
    engaged_count: Optional[int] = 4,
    clamp_states: tuple[ClampState, ...] = (),
) -> FixtureClampSnapshot:
    return FixtureClampSnapshot(
        fixture=FixtureStatePayload(state=fixture_state, angle_rad=angle_rad),
        clamps=ClampStatePayload(state=clamp_state, engaged_count=engaged_count),
        clamp_states=clamp_states,
        target_angle_rad=None,
        timestamp=ts,
    )


class RigidFixtureStub(FixtureClampAdapter):
    """Fixture adapter returning a fixed snapshot/clamp verdict for gate tests."""

    def __init__(
        self,
        snapshot: FixtureClampSnapshot,
        *,
        clamps_locked: bool = True,
        snapshot_error: Optional[Exception] = None,
        clamps_error: Optional[Exception] = None,
    ) -> None:
        self._snapshot = snapshot
        self._clamps_locked = clamps_locked
        self._snapshot_error = snapshot_error
        self._clamps_error = clamps_error

    def get_fixture_state(self) -> FixtureStatePayload:
        return self._snapshot.fixture

    def get_clamp_state(self) -> ClampStatePayload:
        return self._snapshot.clamps

    def get_snapshot(self) -> FixtureClampSnapshot:
        if self._snapshot_error is not None:
            raise self._snapshot_error
        return self._snapshot

    def rotate_to(
        self,
        target_angle_rad: float,
        *,
        speed_rad_s: Optional[float] = None,
        timeout_s: Optional[float] = None,
    ) -> FixtureStatePayload:
        raise NotImplementedError

    def verify_angle(
        self,
        expected_angle_rad: float,
        *,
        tolerance_rad: float = DEFAULT_FIXTURE_ANGLE_TOL_RAD,
    ) -> bool:
        return True

    def lock_clamps(self, *, timeout_s: Optional[float] = None) -> ClampStatePayload:
        raise NotImplementedError

    def unlock_clamps(self, *, timeout_s: Optional[float] = None) -> ClampStatePayload:
        raise NotImplementedError

    def are_clamps_locked(self) -> bool:
        if self._clamps_error is not None:
            raise self._clamps_error
        return self._clamps_locked


class _RaisingReadyRobot(MockRobotAdapter):
    def is_ready(self) -> bool:
        raise RuntimeError("robot driver offline")


class _NonBoolReadyRobot(MockRobotAdapter):
    def is_ready(self) -> bool:
        return 1  # type: ignore[return-value]


class _RaisingClearanceRobot(MockRobotAdapter):
    def is_at_safe_clearance(self) -> bool:
        raise RuntimeError("clearance sensor offline")


class _RaisingPlc(MockPLCSafetyAdapter):
    def read_safety_state(self) -> PLCSafetySnapshot:
        raise RuntimeError("plc driver crashed")


class _WrongTypePlc(MockPLCSafetyAdapter):
    def read_safety_state(self) -> PLCSafetySnapshot:
        return None  # type: ignore[return-value]


class _RaisingSensors(MockSensorAggregator):
    def get_overall_quality(
        self,
        *,
        now: Optional[datetime] = None,
    ) -> DataQualityReport:
        raise SensorAdapterError("sensor bus offline")


class _WrongTypeSensors(MockSensorAggregator):
    def get_overall_quality(
        self,
        *,
        now: Optional[datetime] = None,
    ) -> DataQualityReport:
        return None  # type: ignore[return-value]


def _build_gate_with_custom(
    *,
    robot: Optional[MockRobotAdapter] = None,
    fixture: Optional[FixtureClampAdapter] = None,
    plc: Optional[MockPLCSafetyAdapter] = None,
    sensors: Optional[MockSensorAggregator] = None,
    config: Optional[SafetyGateConfig] = None,
) -> tuple[VirtualClock, SafetyGate]:
    clock = VirtualClock()
    resolved_robot = (
        robot
        if robot is not None
        else MockRobotAdapter(latency_s=0.0, clock=clock.now, sleep_fn=clock.sleep)
    )
    resolved_fixture = (
        fixture
        if fixture is not None
        else MockFixtureClampAdapter(
            latency_s=0.0, clock=clock.now, sleep_fn=clock.sleep
        )
    )
    resolved_plc = (
        plc
        if plc is not None
        else MockPLCSafetyAdapter(latency_s=0.0, clock=clock.now, sleep_fn=clock.sleep)
    )
    resolved_sensors = (
        sensors
        if sensors is not None
        else MockSensorAggregator(clock=clock.now, sleep_fn=clock.sleep)
    )
    if isinstance(resolved_sensors, MockSensorAggregator):
        _record_frame(resolved_sensors, clock.now())
    gate = SafetyGate(
        robot=resolved_robot,
        fixture=resolved_fixture,
        plc=resolved_plc,
        sensors=resolved_sensors,
        config=config,
        clock=clock.now,
        trajectory_lookup={"traj_nominal_001": NOMINAL_WAYPOINTS},
    )
    return clock, gate


# ---------------------------------------------------------------------------
# 1. Exports & configuration
# ---------------------------------------------------------------------------


class TestSafetyGateExportsAndConfig:
    def test_exports_and_core_package_reexports(self) -> None:
        for name in (
            "DEFAULT_AI_SOURCES",
            "DEFAULT_SAFETY_FAULT_PRECEDENCE",
            "IdempotencyChecker",
            "SafetyCheckResult",
            "SafetyGate",
            "SafetyGateConfig",
            "SafetyGateVerdict",
            "TrajectoryProvider",
            "TrajectoryValidationProvider",
            "VerdictListener",
            "WorkspaceBox",
            "WorkspaceCylinder",
        ):
            assert hasattr(core_pkg, name), f"ventek_cell.core missing export {name}"
        assert "ai" in DEFAULT_AI_SOURCES
        assert DEFAULT_SAFETY_FAULT_PRECEDENCE[0] == FaultCode.ESTOP_ACTIVE
        assert FaultCode.NONE not in DEFAULT_SAFETY_FAULT_PRECEDENCE

    def test_default_config_is_fail_closed(self) -> None:
        cfg = SafetyGateConfig()
        assert cfg.command_freshness_max_age_s == 2.0
        assert cfg.max_future_skew_s == 0.0
        assert cfg.expected_clamp_count == 4
        assert cfg.max_clamp_count == 4
        assert cfg.require_clamps_locked_for_rotate is True
        assert cfg.require_clamps_locked_for_weld is True
        assert cfg.reject_unvalidated_ai_commands is True
        assert cfg.require_trajectory_for_weld is True
        assert cfg.allow_degraded_sensors is False
        assert cfg.fail_on_sequence_gap is True
        assert len(cfg.joint_names) == 6
        assert set(cfg.joint_limits_rad) == set(cfg.joint_names)

    def test_config_from_cell_config_matches_yaml(
        self,
        cell_config: dict[str, Any],
    ) -> None:
        cfg = SafetyGateConfig.from_cell_config(cell_config)
        assert (
            cfg.command_freshness_max_age_s
            == cell_config["timeouts_s"]["command_freshness_max_age_s"]
        )
        assert cfg.joint_names == tuple(cell_config["robot"]["joint_names"])
        for joint_name, bounds in cell_config["robot"]["joint_limits_rad"].items():
            assert cfg.joint_limits_rad[joint_name] == (bounds["min"], bounds["max"])
        assert cfg.fixture_angle_min_rad == cell_config["fixture"]["angle_min_rad"]
        assert cfg.fixture_angle_max_rad == cell_config["fixture"]["angle_max_rad"]
        assert cfg.expected_clamp_count == cell_config["clamps"]["count"] == 4
        assert cfg.max_clamp_count == cell_config["clamps"]["count"] == 4
        assert cfg.require_clamps_locked_for_weld is True
        assert cfg.require_clamps_locked_for_rotate is True
        box = cell_config["safety"]["workspace_box_m"]
        assert cfg.workspace_box_m == WorkspaceBox.model_validate(box)
        cyl = cell_config["safety"]["workspace_cylinder"]
        assert cfg.workspace_cylinder == WorkspaceCylinder.model_validate(cyl)
        assert cfg.reject_unvalidated_ai_commands is True
        assert cfg.require_trajectory_for_weld is True
        assert cfg.allow_degraded_sensors is False
        assert cfg.fail_on_sequence_gap is True

    def test_config_from_yaml_matches_cell_config_path(self, repo_root: Path) -> None:
        config_path = repo_root / "ventek_cell" / "config" / "cell_config.yaml"
        from_yaml = SafetyGateConfig.from_yaml(config_path)
        from_str = SafetyGateConfig.from_yaml(str(config_path))
        assert from_yaml == from_str
        assert from_yaml.expected_clamp_count == 4

    def test_config_from_yaml_rejects_non_mapping(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.yaml"
        bad.write_text("- just\n- a\n- list\n", encoding="utf-8")
        with pytest.raises(ValueError, match="top-level mapping"):
            SafetyGateConfig.from_yaml(bad)

    def test_config_from_cell_config_partial_overrides(self) -> None:
        defaults = SafetyGateConfig()
        custom_limits = {
            name: {"min": -1.0, "max": 1.0} for name in defaults.joint_names
        }
        cfg = SafetyGateConfig.from_cell_config(
            {
                "timeouts_s": {
                    "command_freshness_max_age_s": 1.5,
                    "max_future_skew_s": 0.25,
                },
                "fixture": {"angle_min_rad": -1.0, "angle_max_rad": 1.0},
                "clamps": {"count": 2, "require_all_locked_for_rotate": False},
                "robot": {"joint_limits_rad": custom_limits},
                "safety": {
                    "allow_degraded_sensors": True,
                    "fail_on_sequence_gap": False,
                    "require_trajectory_for_weld": False,
                    "ai_sources": ["ai", "custom_ai"],
                },
            }
        )
        assert cfg.joint_limits_rad == {name: (-1.0, 1.0) for name in defaults.joint_names}
        assert cfg.command_freshness_max_age_s == 1.5
        assert cfg.max_future_skew_s == 0.25
        assert cfg.fixture_angle_min_rad == -1.0
        assert cfg.fixture_angle_max_rad == 1.0
        assert cfg.expected_clamp_count == 2
        assert cfg.max_clamp_count == 2
        assert cfg.require_clamps_locked_for_rotate is False
        assert cfg.allow_degraded_sensors is True
        assert cfg.fail_on_sequence_gap is False
        assert cfg.require_trajectory_for_weld is False
        assert cfg.ai_sources == ("ai", "custom_ai")

    @pytest.mark.parametrize(
        ("bad_config", "match"),
        [
            ([], "must be a mapping"),
            ({"timeouts_s": []}, "must be a mapping"),
            ({"robot": {"joint_names": "joint_1"}}, "sequence of strings"),
            ({"robot": {"joint_limits_rad": []}}, "must be a mapping"),
            (
                {"robot": {"joint_limits_rad": {"joint_1": {"min": 0.0}}}},
                "must contain 'min' and 'max'",
            ),
            (
                {"robot": {"joint_limits_rad": {"joint_1": [1.0, 2.0, 3.0]}}},
                "mapping or 2-element sequence",
            ),
            (
                {"robot": {"joint_limits_rad": {"joint_1": [-1.0, 1.0]}}},
                "joint_limits_rad keys must exactly match",
            ),
            ({"safety": {"workspace_box_m": {"x_min": 2.0, "x_max": 1.0}}}, "x_min"),
            ({"safety": {"ai_sources": "ai"}}, "sequence of strings"),
        ],
    )
    def test_config_from_cell_config_rejects_malformed_sections(
        self,
        bad_config: Any,
        match: str,
    ) -> None:
        with pytest.raises((ValueError, ValidationError), match=match):
            SafetyGateConfig.from_cell_config(bad_config)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"joint_names": ()},
            {"joint_names": ("joint_1", "joint_1")},
            {"joint_limits_rad": {"joint_1": (0.0, 1.0)}},
            {
                "joint_limits_rad": {
                    **dict(SafetyGateConfig().joint_limits_rad),
                    "joint_1": (1.0, -1.0),
                }
            },
            {"fixture_angle_min_rad": 1.0, "fixture_angle_max_rad": 1.0},
            {"max_clamp_count": 0},
            {"expected_clamp_count": 0},
            {"expected_clamp_count": 4, "max_clamp_count": 3},
            {"command_freshness_max_age_s": 0.0},
            {"max_future_skew_s": -0.1},
        ],
    )
    def test_config_rejects_invalid_invariants(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValidationError):
            SafetyGateConfig(**kwargs)

    def test_workspace_box_contains(self) -> None:
        box = WorkspaceBox(x_min=-1.0, x_max=1.0, y_min=-2.0, y_max=2.0, z_min=0.0, z_max=1.5)
        assert box.contains(0.0, 0.0, 0.0) is True
        assert box.contains(-1.0, 2.0, 1.5) is True
        assert box.contains(1.001, 0.0, 0.5) is False
        assert box.contains(0.0, -2.001, 0.5) is False
        assert box.contains(0.0, 0.0, -0.001) is False
        assert box.contains(0.0, 0.0, 1.501) is False
        assert box.contains(float("nan"), 0.0, 0.5) is False
        assert box.contains(float("inf"), 0.0, 0.5) is False
        assert box.contains(True, 0.0, 0.5) is False  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            WorkspaceBox(x_min=1.0, x_max=-1.0)
        with pytest.raises(ValidationError):
            WorkspaceBox(y_min=1.0, y_max=-1.0)
        with pytest.raises(ValidationError):
            WorkspaceBox(z_min=2.0, z_max=1.0)

    def test_workspace_cylinder_contains(self) -> None:
        cyl = WorkspaceCylinder(radius_m=0.9, height_m=1.5, base_height_m=0.0)
        assert cyl.contains(0.0, 0.0, 0.0) is True
        assert cyl.contains(0.9, 0.0, 0.75) is True
        assert cyl.contains(0.0, 0.0, 1.5) is True
        assert cyl.contains(0.0, 0.0, 1.501) is False
        assert cyl.contains(0.0, 0.0, -0.001) is False
        assert cyl.contains(0.8, 0.6, 0.5) is False  # radial = 1.0 > 0.9
        assert cyl.contains(float("nan"), 0.0, 0.5) is False
        assert cyl.contains(True, 0.0, 0.5) is False  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            WorkspaceCylinder(radius_m=0.0)

    def test_check_result_and_verdict_validators(self) -> None:
        good_check = SafetyCheckResult(name="x", passed=True, reason="ok")
        assert good_check.fault_code == FaultCode.NONE
        with pytest.raises(ValidationError):
            SafetyCheckResult(
                name="x", passed=True, fault_code=FaultCode.ESTOP_ACTIVE, reason="bad"
            )
        with pytest.raises(ValidationError):
            SafetyCheckResult(name="x", passed=False, reason="bad")
        assert SafetyGateVerdict(
            allowed=True,
            reason="ok",
            checks=(good_check,),
            command_id="cmd_1",
            action=CommandAction.SCAN,
            timestamp=UTC_ORIGIN,
        ).to_hook_result() is None
        with pytest.raises(ValidationError):
            SafetyGateVerdict(
                allowed=True,
                fault_code=FaultCode.ESTOP_ACTIVE,
                reason="bad",
                checks=(good_check,),
                command_id="cmd_1",
                action=CommandAction.SCAN,
                timestamp=UTC_ORIGIN,
            )
        with pytest.raises(ValidationError):
            SafetyGateVerdict(
                allowed=False,
                reason="bad",
                checks=(good_check,),
                command_id="cmd_1",
                action=CommandAction.SCAN,
                timestamp=UTC_ORIGIN,
            )


# ---------------------------------------------------------------------------
# 2. Nominal verdicts & structure
# ---------------------------------------------------------------------------


class TestSafetyGateVerdicts:
    def test_verify_allows_rotate_fixture_after_all_checks_pass(self) -> None:
        h = _build_harness()
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_rot_ok", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is True
        assert verdict.fault_code == FaultCode.NONE
        assert verdict.command_id == "cmd_rot_ok"
        assert verdict.action == CommandAction.ROTATE_FIXTURE
        assert verdict.timestamp == h.clock.now()
        assert tuple(check.name for check in verdict.checks) == CHECK_NAMES
        assert all(check.passed for check in verdict.checks)
        assert all(check.fault_code == FaultCode.NONE for check in verdict.checks)
        assert "All 10 safety checks passed" in verdict.reason
        assert verdict.to_hook_result() is None

    def test_verify_allows_execute_weld_with_explicit_waypoints(self) -> None:
        h = _build_harness()
        cmd = _make_command(CommandAction.EXECUTE_WELD, "cmd_weld_ok", h.clock.now())
        verdict = h.gate.verify(cmd, waypoints=NOMINAL_WAYPOINTS)
        assert verdict.allowed is True
        traj = _check_by_name(verdict, "trajectory_bounds")
        assert traj.passed is True
        assert "Validated 3 waypoint(s)" in traj.reason
        assert verdict.to_hook_result() is None

    def test_verify_allows_execute_weld_with_lookup_and_validation(self) -> None:
        h = _build_harness(
            trajectory_lookup={"traj_nominal_001": NOMINAL_WAYPOINTS},
            validation_lookup={"traj_nominal_001": _make_passing_validation()},
        )
        cmd = _make_command(CommandAction.EXECUTE_WELD, "cmd_weld_lookup", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is True
        assert verdict.to_hook_result() is None

    def test_verify_rejects_rotate_fixture_without_safe_clearance(self) -> None:
        h = _build_harness()
        h.robot.move_joints((0.5, -1.2, 1.3, 0.0, 0.1, 0.0))
        assert h.robot.is_ready() is True
        assert h.robot.is_at_safe_clearance() is False
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_rot_clear", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.ROBOT_NOT_READY
        assert _failed_names(verdict) == {"robot_readiness"}
        hook_result = verdict.to_hook_result()
        assert hook_result is not None
        assert hook_result[0] == FaultCode.ROBOT_NOT_READY
        assert "safe clearance" in hook_result[1]

    def test_all_ten_checks_always_evaluated_and_primary_fault_uses_precedence(
        self,
    ) -> None:
        h = _build_harness(record_frame=False)
        h.plc.inject_estop(True, reason="e-stop pressed")
        expired = _make_command(
            CommandAction.EXECUTE_WELD,
            "cmd_multi_fail",
            h.clock.now(),
            sample_time=h.clock.now() - timedelta(seconds=10),
        )
        verdict = h.gate.verify(expired)
        assert verdict.allowed is False
        # Every check is still reported, even though earlier checks failed.
        assert len(verdict.checks) == len(CHECK_NAMES)
        assert tuple(check.name for check in verdict.checks) == CHECK_NAMES
        assert _failed_names(verdict) == {
            "command_freshness",
            "plc_health",
            "estop_inactive",
            "trajectory_bounds",
            "sensor_quality",
        }
        # E-stop outranks every other failure in the primary fault precedence.
        assert verdict.fault_code == FaultCode.ESTOP_ACTIVE
        assert "estop_inactive" in verdict.reason
        assert "failed checks:" in verdict.reason

    def test_verify_validates_command_and_now_types(self) -> None:
        h = _build_harness()
        with pytest.raises(TypeError, match="CellCommand"):
            h.gate.verify("not-a-command")  # type: ignore[arg-type]
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_naive_now", h.clock.now())
        with pytest.raises(ValueError, match="timezone-aware"):
            h.gate.verify(cmd, now=datetime(2026, 10, 25, 15, 0, 0))

    def test_clock_returning_naive_or_non_datetime_fails(self) -> None:
        h = _build_harness()
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_bad_clock", h.clock.now())
        h.gate._clock = lambda: datetime(2026, 10, 25, 15, 0, 0)  # type: ignore[assignment]
        with pytest.raises(ValueError, match="timezone-aware"):
            h.gate.verify(cmd)
        h.gate._clock = lambda: "2026-10-25T15:00:00Z"  # type: ignore[return-value,assignment]
        with pytest.raises(ValueError, match="datetime"):
            h.gate.verify(cmd)

    def test_verify_normalizes_non_utc_aware_now(self) -> None:
        h = _build_harness()
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_tz", h.clock.now())
        plus_five = timezone(timedelta(hours=5))
        verdict = h.gate.verify(cmd, now=h.clock.now().astimezone(plus_five))
        assert verdict.allowed is True
        assert verdict.timestamp == h.clock.now()
        assert verdict.timestamp.tzinfo == timezone.utc

    def test_as_coordinator_hook(self) -> None:
        h = _build_harness()
        hook = h.gate.as_coordinator_hook()
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_hook_ok", h.clock.now())
        assert hook(cmd) is None
        h.plc.inject_guard_open(True, reason="guard opened")
        cmd2 = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_hook_bad", h.clock.now())
        result = hook(cmd2)
        assert result is not None
        assert result[0] == FaultCode.PLC_SAFETY_FAULT

    def test_constructor_validation(self) -> None:
        clock = VirtualClock()
        robot = MockRobotAdapter(latency_s=0.0, clock=clock.now, sleep_fn=clock.sleep)
        fixture = MockFixtureClampAdapter(
            latency_s=0.0, clock=clock.now, sleep_fn=clock.sleep
        )
        plc = MockPLCSafetyAdapter(latency_s=0.0, clock=clock.now, sleep_fn=clock.sleep)
        sensors = MockSensorAggregator(clock=clock.now, sleep_fn=clock.sleep)
        base: dict[str, Any] = {
            "robot": robot,
            "fixture": fixture,
            "plc": plc,
            "sensors": sensors,
        }
        with pytest.raises(TypeError, match="robot"):
            SafetyGate(**{**base, "robot": object()})
        with pytest.raises(TypeError, match="fixture"):
            SafetyGate(**{**base, "fixture": object()})
        with pytest.raises(TypeError, match="plc"):
            SafetyGate(**{**base, "plc": object()})
        with pytest.raises(TypeError, match="sensors"):
            SafetyGate(**{**base, "sensors": object()})
        with pytest.raises(TypeError, match="SafetyGateConfig"):
            SafetyGate(**base, config=object())  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="clock"):
            SafetyGate(**base, clock="nope")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="seen_command_ids"):
            SafetyGate(**base, seen_command_ids=["cmd"])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="idempotency_checker"):
            SafetyGate(**base, idempotency_checker="nope")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="trajectory_provider"):
            SafetyGate(**base, trajectory_provider="nope")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="trajectory_lookup"):
            SafetyGate(**base, trajectory_lookup=[])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="validation_provider"):
            SafetyGate(**base, validation_provider="nope")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="validation_lookup"):
            SafetyGate(**base, validation_lookup=[])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="on_verdict"):
            SafetyGate(**base, on_verdict="nope")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 3. Command freshness & idempotency
# ---------------------------------------------------------------------------


class TestCommandFreshnessCheck:
    def test_expired_command_is_rejected(self) -> None:
        h = _build_harness()
        cmd = _make_command(
            CommandAction.ROTATE_FIXTURE,
            "cmd_expired",
            h.clock.now(),
            sample_time=h.clock.now() - timedelta(seconds=2.5),
        )
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.COMMAND_EXPIRED
        assert _failed_names(verdict) == {"command_freshness"}
        assert "exceeds" in _check_by_name(verdict, "command_freshness").reason

    def test_command_at_exact_freshness_boundary_is_allowed(self) -> None:
        h = _build_harness()
        cmd = _make_command(
            CommandAction.ROTATE_FIXTURE,
            "cmd_boundary",
            h.clock.now(),
            sample_time=h.clock.now() - timedelta(seconds=2.0),
        )
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is True

    def test_future_command_skew_is_rejected(self) -> None:
        h = _build_harness()
        cmd = _make_command(
            CommandAction.ROTATE_FIXTURE,
            "cmd_future",
            h.clock.now(),
            sample_time=h.clock.now() + timedelta(seconds=1.0),
        )
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.COMMAND_EXPIRED
        assert _failed_names(verdict) == {"command_freshness"}
        assert "future" in _check_by_name(verdict, "command_freshness").reason

    def test_configured_future_skew_tolerance(self) -> None:
        h = _build_harness(config=SafetyGateConfig(max_future_skew_s=0.25))
        within = _make_command(
            CommandAction.ROTATE_FIXTURE,
            "cmd_skew_within",
            h.clock.now(),
            sample_time=h.clock.now() + timedelta(seconds=0.1),
        )
        beyond = _make_command(
            CommandAction.ROTATE_FIXTURE,
            "cmd_skew_beyond",
            h.clock.now(),
            sample_time=h.clock.now() + timedelta(seconds=0.5),
        )
        assert h.gate.verify(within).allowed is True
        assert h.gate.verify(beyond).allowed is False

    def test_command_flagged_stale_is_rejected(self) -> None:
        h = _build_harness()
        cmd = _make_command(
            CommandAction.ROTATE_FIXTURE,
            "cmd_stale",
            h.clock.now(),
            data_quality=DataQualityReport(
                quality=DataQuality.DEGRADED, is_stale=True, reasons=("delayed relay",)
            ),
        )
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.COMMAND_EXPIRED
        assert _failed_names(verdict) == {"command_freshness"}
        assert "is_stale=True" in _check_by_name(verdict, "command_freshness").reason

    def test_command_flagged_invalid_is_rejected(self) -> None:
        h = _build_harness()
        cmd = _make_command(
            CommandAction.ROTATE_FIXTURE,
            "cmd_invalid_dq",
            h.clock.now(),
            data_quality=DataQualityReport(
                quality=DataQuality.INVALID, reasons=("corrupt payload",)
            ),
        )
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.COMMAND_EXPIRED
        assert _failed_names(verdict) == {"command_freshness"}
        assert "INVALID" in _check_by_name(verdict, "command_freshness").reason


class TestIdempotencyCheck:
    def test_idempotency_check_is_read_only_until_marked_seen(self) -> None:
        h = _build_harness()
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_idem", h.clock.now())
        assert h.gate.verify(cmd).allowed is True
        assert h.gate.is_command_seen("cmd_idem") is False
        assert h.gate.verify(cmd).allowed is True

        h.gate.mark_command_seen("cmd_idem")
        assert h.gate.is_command_seen("cmd_idem") is True
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.DUPLICATE_COMMAND
        assert _failed_names(verdict) == {"idempotency"}
        assert "already recorded as seen" in _check_by_name(verdict, "idempotency").reason

    def test_mark_and_is_command_seen_validate_ids(self) -> None:
        h = _build_harness()
        with pytest.raises(ValueError, match="command_id"):
            h.gate.mark_command_seen("   ")
        with pytest.raises(ValueError, match="command_id"):
            h.gate.is_command_seen("")

    def test_external_seen_command_ids_reject_duplicates(self) -> None:
        seen = {"cmd_external"}
        h = _build_harness(gate_kwargs={"seen_command_ids": seen})
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_external", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.DUPLICATE_COMMAND
        assert "seen_command_ids" in _check_by_name(verdict, "idempotency").reason
        assert h.gate.is_command_seen("cmd_external") is True
        assert h.gate.is_command_seen("cmd_not_seen") is False

    def test_idempotency_checker_semantics(self) -> None:
        h = _build_harness(gate_kwargs={"idempotency_checker": lambda _cid: False})
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_checker_false", h.clock.now())
        assert h.gate.verify(cmd).allowed is True

        h2 = _build_harness(gate_kwargs={"idempotency_checker": lambda _cid: True})
        verdict = h2.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.DUPLICATE_COMMAND
        assert "rejected as duplicate" in _check_by_name(verdict, "idempotency").reason

    def test_idempotency_checker_non_bool_fails_closed(self) -> None:
        h = _build_harness(gate_kwargs={"idempotency_checker": lambda _cid: 1})
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_checker_int", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.DUPLICATE_COMMAND
        assert "strict bool" in _check_by_name(verdict, "idempotency").reason

    def test_idempotency_checker_exception_fails_closed(self) -> None:
        def exploding(_cid: str) -> bool:
            raise RuntimeError("cache offline")

        h = _build_harness(gate_kwargs={"idempotency_checker": exploding})
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_checker_boom", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.DUPLICATE_COMMAND
        assert "RuntimeError" in _check_by_name(verdict, "idempotency").reason


# ---------------------------------------------------------------------------
# 4. Robot, fixture, and clamp checks
# ---------------------------------------------------------------------------


class TestRobotReadinessCheck:
    def test_faulted_robot_is_rejected(self) -> None:
        h = _build_harness()
        h.robot.inject_fault(FaultCode.ROBOT_NOT_READY, "drive fault")
        cmd = _make_command(CommandAction.EXECUTE_WELD, "cmd_robot_fault", h.clock.now())
        verdict = h.gate.verify(cmd, waypoints=NOMINAL_WAYPOINTS)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.ROBOT_NOT_READY
        assert _failed_names(verdict) == {"robot_readiness"}

    def test_exception_in_robot_readiness_fails_closed(self) -> None:
        clock = VirtualClock()
        robot = _RaisingReadyRobot(latency_s=0.0, clock=clock.now, sleep_fn=clock.sleep)
        _clock, gate = _build_gate_with_custom(robot=robot)
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_robot_raise", clock.now())
        verdict = gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.ROBOT_NOT_READY
        assert _failed_names(verdict) == {"robot_readiness"}
        assert "RuntimeError" in _check_by_name(verdict, "robot_readiness").reason

    def test_non_bool_is_ready_fails_closed(self) -> None:
        clock = VirtualClock()
        robot = _NonBoolReadyRobot(latency_s=0.0, clock=clock.now, sleep_fn=clock.sleep)
        _clock, gate = _build_gate_with_custom(robot=robot)
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_robot_nonbool", clock.now())
        verdict = gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.ROBOT_NOT_READY
        assert _failed_names(verdict) == {"robot_readiness"}

    def test_exception_in_clearance_check_fails_closed_for_rotate(self) -> None:
        clock = VirtualClock()
        robot = _RaisingClearanceRobot(
            latency_s=0.0, clock=clock.now, sleep_fn=clock.sleep
        )
        _clock, gate = _build_gate_with_custom(robot=robot)
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_clear_raise", clock.now())
        verdict = gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.ROBOT_NOT_READY
        assert _failed_names(verdict) == {"robot_readiness"}
        assert "RuntimeError" in _check_by_name(verdict, "robot_readiness").reason


class TestFixtureAndClampChecks:
    def test_unlocked_clamps_block_rotate_fixture(self) -> None:
        h = _build_harness()
        h.fixture.unlock_clamps()
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_clamps_open", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.CLAMP_INTERLOCK_OPEN
        failed = _failed_names(verdict)
        assert "clamp_interlocks" in failed
        assert "fixture_readiness_bounds" not in failed
        assert "unlocked" in _check_by_name(verdict, "clamp_interlocks").reason

    def test_unlocked_fixture_and_clamps_block_execute_weld(self) -> None:
        clock = VirtualClock()
        stub = RigidFixtureStub(
            _make_fixture_snapshot(
                clock.now(),
                fixture_state=FixtureState.UNLOCKED,
                clamp_state=ClampState.UNLOCKED,
                engaged_count=0,
                clamp_states=(ClampState.UNLOCKED,) * 4,
            ),
            clamps_locked=False,
        )
        _clock, gate = _build_gate_with_custom(fixture=stub)
        cmd = _make_command(CommandAction.EXECUTE_WELD, "cmd_weld_unlocked", clock.now())
        verdict = gate.verify(cmd, waypoints=NOMINAL_WAYPOINTS)
        assert verdict.allowed is False
        # Clamp interlock outranks fixture-not-locked in the primary precedence.
        assert verdict.fault_code == FaultCode.CLAMP_INTERLOCK_OPEN
        assert _failed_names(verdict) == {"fixture_readiness_bounds", "clamp_interlocks"}

    def test_clamps_not_required_for_non_motion_commands(self) -> None:
        h = _build_harness()
        h.fixture.unlock_clamps()
        cmd = _make_command(CommandAction.SCAN, "cmd_scan_unlocked", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is True
        assert "not required" in _check_by_name(verdict, "clamp_interlocks").reason

    def test_jammed_fixture_error_state_blocks_rotate(self) -> None:
        h = _build_harness()
        h.fixture.inject_jam("fixture jammed on tooling pin")
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_jam", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.FIXTURE_NOT_LOCKED
        assert _failed_names(verdict) == {"fixture_readiness_bounds"}
        assert "'error'" in _check_by_name(verdict, "fixture_readiness_bounds").reason

    def test_out_of_bounds_fixture_target_is_rejected(self) -> None:
        h = _build_harness()
        cmd = _make_command(
            CommandAction.ROTATE_FIXTURE,
            "cmd_target_oob",
            h.clock.now(),
            target_fixture_angle_rad=3.5,
        )
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS
        assert _failed_names(verdict) == {"fixture_readiness_bounds"}
        assert "target_fixture_angle_rad" in _check_by_name(
            verdict, "fixture_readiness_bounds"
        ).reason

    def test_moving_fixture_state_blocks_rotate(self) -> None:
        clock = VirtualClock()
        stub = RigidFixtureStub(
            _make_fixture_snapshot(
                clock.now(),
                fixture_state=FixtureState.MOVING,
                clamp_state=ClampState.LOCKED,
                engaged_count=4,
                clamp_states=(ClampState.LOCKED,) * 4,
            )
        )
        _clock, gate = _build_gate_with_custom(fixture=stub)
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_moving", clock.now())
        verdict = gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.FIXTURE_NOT_LOCKED
        assert _failed_names(verdict) == {"fixture_readiness_bounds"}

    def test_fixture_must_be_locked_for_execute_weld(self) -> None:
        clock = VirtualClock()
        stub = RigidFixtureStub(
            _make_fixture_snapshot(
                clock.now(),
                fixture_state=FixtureState.UNLOCKED,
                clamp_state=ClampState.LOCKED,
                engaged_count=4,
                clamp_states=(ClampState.LOCKED,) * 4,
            )
        )
        _clock, gate = _build_gate_with_custom(fixture=stub)
        weld = _make_command(CommandAction.EXECUTE_WELD, "cmd_weld_unlocked_fx", clock.now())
        verdict = gate.verify(weld, waypoints=NOMINAL_WAYPOINTS)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.FIXTURE_NOT_LOCKED
        assert _failed_names(verdict) == {"fixture_readiness_bounds"}
        rotate = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_rot_unlocked_fx", clock.now())
        assert gate.verify(rotate).allowed is True

    def test_rigid_fixture_angle_out_of_bounds_is_rejected(self) -> None:
        clock = VirtualClock()
        stub = RigidFixtureStub(
            _make_fixture_snapshot(
                clock.now(),
                angle_rad=4.0,
                clamp_state=ClampState.LOCKED,
                engaged_count=4,
                clamp_states=(ClampState.LOCKED,) * 4,
            )
        )
        _clock, gate = _build_gate_with_custom(fixture=stub)
        weld = _make_command(CommandAction.EXECUTE_WELD, "cmd_angle_oob_weld", clock.now())
        verdict = gate.verify(weld, waypoints=NOMINAL_WAYPOINTS)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS
        assert _failed_names(verdict) == {"fixture_readiness_bounds"}

    def test_engaged_count_exceeding_configured_max_fails_closed(self) -> None:
        clock = VirtualClock()
        stub = RigidFixtureStub(
            _make_fixture_snapshot(
                clock.now(),
                clamp_state=ClampState.LOCKED,
                engaged_count=5,
                clamp_states=(),
            ),
            clamps_locked=True,
        )
        _clock, gate = _build_gate_with_custom(fixture=stub)
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_engaged_5", clock.now())
        verdict = gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.CLAMP_INTERLOCK_OPEN
        assert _failed_names(verdict) == {"clamp_interlocks"}
        reason = _check_by_name(verdict, "clamp_interlocks").reason
        assert "exceeds max_clamp_count (4)" in reason
        # The hardened config-level check must reject even when all reported
        # clamp signals claim locked.
        assert stub.are_clamps_locked() is True

    def test_engaged_count_below_expected_fails_closed(self) -> None:
        clock = VirtualClock()
        stub = RigidFixtureStub(
            _make_fixture_snapshot(
                clock.now(),
                clamp_state=ClampState.LOCKED,
                engaged_count=3,
                clamp_states=(ClampState.LOCKED,) * 3,
            ),
            clamps_locked=True,
        )
        _clock, gate = _build_gate_with_custom(fixture=stub)
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_engaged_3", clock.now())
        verdict = gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.CLAMP_INTERLOCK_OPEN
        assert _failed_names(verdict) == {"clamp_interlocks"}
        assert "does not match expected_clamp_count (4)" in _check_by_name(
            verdict, "clamp_interlocks"
        ).reason

    def test_missing_engaged_count_fails_closed(self) -> None:
        clock = VirtualClock()
        stub = RigidFixtureStub(
            _make_fixture_snapshot(
                clock.now(),
                clamp_state=ClampState.LOCKED,
                engaged_count=None,
                clamp_states=(ClampState.LOCKED,) * 4,
            ),
            clamps_locked=True,
        )
        _clock, gate = _build_gate_with_custom(fixture=stub)
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_engaged_none", clock.now())
        verdict = gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.CLAMP_INTERLOCK_OPEN
        assert _failed_names(verdict) == {"clamp_interlocks"}

    def test_fixture_snapshot_exception_fails_closed(self) -> None:
        clock = VirtualClock()
        stub = RigidFixtureStub(
            _make_fixture_snapshot(clock.now()),
            snapshot_error=FixtureClampError("fixture bus timeout"),
        )
        _clock, gate = _build_gate_with_custom(fixture=stub)
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_snap_raise", clock.now())
        verdict = gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.CLAMP_INTERLOCK_OPEN
        assert _failed_names(verdict) == {
            "fixture_readiness_bounds",
            "clamp_interlocks",
        }
        assert "FixtureClampError" in _check_by_name(
            verdict, "fixture_readiness_bounds"
        ).reason
        assert "snapshot unavailable" in _check_by_name(
            verdict, "clamp_interlocks"
        ).reason

    def test_clamp_status_exception_fails_closed(self) -> None:
        clock = VirtualClock()
        stub = RigidFixtureStub(
            _make_fixture_snapshot(clock.now()),
            clamps_error=RuntimeError("clamp PLC link down"),
        )
        _clock, gate = _build_gate_with_custom(fixture=stub)
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_clamp_raise", clock.now())
        verdict = gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.CLAMP_INTERLOCK_OPEN
        assert _failed_names(verdict) == {"clamp_interlocks"}
        assert "RuntimeError" in _check_by_name(verdict, "clamp_interlocks").reason

    def test_non_bool_are_clamps_locked_fails_closed(self) -> None:
        clock = VirtualClock()
        stub = RigidFixtureStub(
            _make_fixture_snapshot(clock.now()),
            clamps_locked=1,  # type: ignore[arg-type]
        )
        _clock, gate = _build_gate_with_custom(fixture=stub)
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_clamp_nonbool", clock.now())
        verdict = gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.CLAMP_INTERLOCK_OPEN
        assert _failed_names(verdict) == {"clamp_interlocks"}


# ---------------------------------------------------------------------------
# 5. PLC health & E-stop
# ---------------------------------------------------------------------------


class TestPlcAndEstopChecks:
    @pytest.mark.parametrize(
        ("injector", "expected_primary", "expected_failed", "plc_check_code"),
        [
            (
                lambda plc: plc.inject_estop(True, reason="e-stop pressed"),
                FaultCode.ESTOP_ACTIVE,
                {"plc_health", "estop_inactive"},
                FaultCode.PLC_SAFETY_FAULT,
            ),
            (
                lambda plc: plc.inject_guard_open(True, reason="guard opened"),
                FaultCode.PLC_SAFETY_FAULT,
                {"plc_health"},
                FaultCode.PLC_SAFETY_FAULT,
            ),
            (
                lambda plc: plc.inject_relay_trip(True, reason="relay welded"),
                FaultCode.PLC_SAFETY_FAULT,
                {"plc_health"},
                FaultCode.PLC_SAFETY_FAULT,
            ),
            (
                lambda plc: plc.inject_interlock_fault(True, reason="interlock open"),
                FaultCode.PLC_SAFETY_FAULT,
                {"plc_health"},
                FaultCode.PLC_SAFETY_FAULT,
            ),
            (
                lambda plc: plc.inject_heartbeat_loss(True, reason="plc heartbeat lost"),
                FaultCode.PLC_SAFETY_FAULT,
                {"plc_health"},
                FaultCode.PLC_SAFETY_FAULT,
            ),
            (
                lambda plc: plc.inject_timeout(True, reason="plc read timeout"),
                FaultCode.PLC_SAFETY_FAULT,
                {"plc_health", "estop_inactive"},
                FaultCode.COMMAND_TIMEOUT,
            ),
        ],
    )
    def test_plc_fault_injections_are_rejected(
        self,
        injector: Any,
        expected_primary: FaultCode,
        expected_failed: set[str],
        plc_check_code: FaultCode,
    ) -> None:
        h = _build_harness()
        injector(h.plc)
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_plc_fault", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == expected_primary
        assert _failed_names(verdict) == expected_failed
        plc_check = _check_by_name(verdict, "plc_health")
        assert plc_check.passed is False
        assert plc_check.fault_code == plc_check_code
        estop_check = _check_by_name(verdict, "estop_inactive")
        if "estop_inactive" in expected_failed:
            assert estop_check.passed is False
        else:
            assert estop_check.passed is True

    def test_clearing_injections_restores_verdict(self) -> None:
        h = _build_harness()
        h.plc.inject_guard_open(True)
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_plc_recover", h.clock.now())
        assert h.gate.verify(cmd).allowed is False
        h.plc.clear_injections()
        assert h.gate.verify(cmd).allowed is True

    def test_plc_exception_and_wrong_type_fail_closed(self) -> None:
        clock_a = VirtualClock()
        raising_plc = _RaisingPlc(latency_s=0.0, clock=clock_a.now, sleep_fn=clock_a.sleep)
        _clock, gate_a = _build_gate_with_custom(plc=raising_plc)
        cmd_a = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_plc_raise", clock_a.now())
        verdict_a = gate_a.verify(cmd_a)
        assert verdict_a.allowed is False
        assert verdict_a.fault_code == FaultCode.PLC_SAFETY_FAULT
        assert _failed_names(verdict_a) == {"plc_health", "estop_inactive"}
        assert "RuntimeError" in _check_by_name(verdict_a, "plc_health").reason

        clock_b = VirtualClock()
        wrong_plc = _WrongTypePlc(latency_s=0.0, clock=clock_b.now, sleep_fn=clock_b.sleep)
        _clock_b, gate_b = _build_gate_with_custom(plc=wrong_plc)
        cmd_b = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_plc_wrong", clock_b.now())
        verdict_b = gate_b.verify(cmd_b)
        assert verdict_b.allowed is False
        assert verdict_b.fault_code == FaultCode.PLC_SAFETY_FAULT
        assert "invalid type" in _check_by_name(verdict_b, "plc_health").reason

    def test_estop_outranks_expired_command_and_stale_sensor(self) -> None:
        h = _build_harness()
        _record_frame(h.sensors, h.clock.now(), seq=2)
        h.sensors.inject_stale("seam_cam", reason="camera frozen")
        h.plc.inject_estop(True, reason="e-stop pressed")
        cmd = _make_command(
            CommandAction.EXECUTE_WELD,
            "cmd_estop_precedence",
            h.clock.now(),
            sample_time=h.clock.now() - timedelta(seconds=30),
        )
        verdict = h.gate.verify(cmd, waypoints=NOMINAL_WAYPOINTS)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.ESTOP_ACTIVE
        assert _failed_names(verdict) == {
            "command_freshness",
            "plc_health",
            "estop_inactive",
            "sensor_quality",
        }
        assert _check_by_name(verdict, "estop_inactive").fault_code == FaultCode.ESTOP_ACTIVE


# ---------------------------------------------------------------------------
# 6. Trajectory bounds
# ---------------------------------------------------------------------------


class TestTrajectoryBoundsCheck:
    def test_missing_trajectory_waypoints_are_rejected(self) -> None:
        h = _build_harness()
        cmd = _make_command(CommandAction.EXECUTE_WELD, "cmd_no_traj", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS
        assert _failed_names(verdict) == {"trajectory_bounds"}
        assert "none were provided" in _check_by_name(verdict, "trajectory_bounds").reason

    def test_empty_waypoints_are_rejected(self) -> None:
        h = _build_harness()
        cmd = _make_command(CommandAction.EXECUTE_WELD, "cmd_empty_traj", h.clock.now())
        verdict = h.gate.verify(cmd, waypoints=())
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS
        assert "contains no waypoints" in _check_by_name(
            verdict, "trajectory_bounds"
        ).reason

    def test_trajectory_provider_resolution(self) -> None:
        h = _build_harness(
            trajectory_lookup={"traj_nominal_001": NOMINAL_WAYPOINTS},
            gate_kwargs={
                "trajectory_provider": lambda ref: NOMINAL_WAYPOINTS
                if ref == "traj_provider_001"
                else None
            },
        )
        cmd = _make_command(
            CommandAction.EXECUTE_WELD,
            "cmd_provider_ok",
            h.clock.now(),
            trajectory_ref="traj_provider_001",
        )
        assert h.gate.verify(cmd).allowed is True
        # Falls through to trajectory_lookup when the provider returns None.
        cmd_lookup = _make_command(
            CommandAction.EXECUTE_WELD,
            "cmd_provider_fallback",
            h.clock.now(),
            trajectory_ref="traj_nominal_001",
        )
        assert h.gate.verify(cmd_lookup).allowed is True
        # Unknown refs fail closed.
        cmd_missing = _make_command(
            CommandAction.EXECUTE_WELD,
            "cmd_provider_missing",
            h.clock.now(),
            trajectory_ref="traj_unknown",
        )
        assert h.gate.verify(cmd_missing).allowed is False

    def test_trajectory_provider_exception_and_bad_type_fail_closed(self) -> None:
        def exploding(ref: str) -> Optional[Sequence[TrajectoryWaypoint]]:
            raise RuntimeError(f"trajectory store offline for {ref}")

        h = _build_harness(gate_kwargs={"trajectory_provider": exploding})
        cmd = _make_command(CommandAction.EXECUTE_WELD, "cmd_provider_boom", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS
        reason = _check_by_name(verdict, "trajectory_bounds").reason
        assert "RuntimeError" in reason

        h_bad = _build_harness(
            gate_kwargs={"trajectory_provider": lambda _ref: ["not-a-waypoint"]}
        )
        cmd_bad = _make_command(
            CommandAction.EXECUTE_WELD, "cmd_provider_bad_type", h_bad.clock.now()
        )
        verdict_bad = h_bad.gate.verify(cmd_bad)
        assert verdict_bad.allowed is False
        assert verdict_bad.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS
        assert "must be a TrajectoryWaypoint" in _check_by_name(
            verdict_bad, "trajectory_bounds"
        ).reason

    def test_validation_provider_exception_fails_closed(self) -> None:
        def exploding_validation(ref: str) -> Optional[TrajectoryValidation]:
            raise RuntimeError(f"validator offline for {ref}")

        h = _build_harness(
            trajectory_lookup={"traj_nominal_001": NOMINAL_WAYPOINTS},
            gate_kwargs={"validation_provider": exploding_validation},
        )
        cmd = _make_command(
            CommandAction.EXECUTE_WELD, "cmd_validation_boom", h.clock.now()
        )
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS
        assert "RuntimeError" in _check_by_name(verdict, "trajectory_bounds").reason

    def test_joint_outside_limits_is_rejected(self) -> None:
        h = _build_harness()
        bad = NOMINAL_WAYPOINTS[1].model_copy(
            update={"joint_positions_rad": (0.1, -1.0, 1.1, 0.0, 2.5, 0.0)}
        )
        cmd = _make_command(CommandAction.EXECUTE_WELD, "cmd_joint_oob", h.clock.now())
        verdict = h.gate.verify(cmd, waypoints=(NOMINAL_WAYPOINTS[0], bad))
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS
        assert "joint_5" in _check_by_name(verdict, "trajectory_bounds").reason
        assert "outside" in _check_by_name(verdict, "trajectory_bounds").reason

    def test_joint_count_mismatch_is_rejected(self) -> None:
        h = _build_harness()
        bad = NOMINAL_WAYPOINTS[1].model_copy(
            update={"joint_positions_rad": (0.1, -1.0, 1.1, 0.0, 0.2)}
        )
        cmd = _make_command(CommandAction.EXECUTE_WELD, "cmd_joint_count", h.clock.now())
        verdict = h.gate.verify(cmd, waypoints=(bad,))
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS
        assert "length (5)" in _check_by_name(verdict, "trajectory_bounds").reason

    @pytest.mark.parametrize(
        ("tcp_position", "expected_fragment"),
        [
            ((1.6, 0.0, 0.5), "workspace_box_m"),
            ((0.8, 0.6, 0.5), "workspace_cylinder"),
            ((0.0, 0.0, -0.1), "workspace_box_m"),
            ((0.0, 0.0, 2.5), "workspace_box_m"),
        ],
    )
    def test_tcp_outside_workspace_envelopes_is_rejected(
        self,
        tcp_position: tuple[float, float, float],
        expected_fragment: str,
    ) -> None:
        h = _build_harness()
        bad = NOMINAL_WAYPOINTS[1].model_copy(update={"tcp_position_m": tcp_position})
        cmd = _make_command(CommandAction.EXECUTE_WELD, "cmd_tcp_oob", h.clock.now())
        verdict = h.gate.verify(cmd, waypoints=(bad,))
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS
        assert expected_fragment in _check_by_name(verdict, "trajectory_bounds").reason

    def test_non_monotonic_waypoint_times_are_rejected(self) -> None:
        h = _build_harness()
        bad_middle = NOMINAL_WAYPOINTS[1].model_copy(update={"time_from_start_s": 2.0})
        cmd = _make_command(CommandAction.EXECUTE_WELD, "cmd_time_order", h.clock.now())
        verdict = h.gate.verify(
            cmd,
            waypoints=(NOMINAL_WAYPOINTS[0], bad_middle, NOMINAL_WAYPOINTS[2]),
        )
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS
        assert "monotonically non-decreasing" in _check_by_name(
            verdict, "trajectory_bounds"
        ).reason

    @pytest.mark.parametrize(
        ("status", "expected_fragment"),
        [
            (ValidationStatus.FAIL, "joint_limits=FAIL"),
            (ValidationStatus.NOT_RUN, "joint_limits=NOT_RUN"),
            (ValidationStatus.NOT_AVAILABLE, "joint_limits=NOT_AVAILABLE"),
        ],
    )
    def test_failed_trajectory_validation_is_rejected(
        self,
        status: ValidationStatus,
        expected_fragment: str,
    ) -> None:
        h = _build_harness()
        validation = _make_passing_validation().model_copy(
            update={"joint_limits": status}
        )
        cmd = _make_command(CommandAction.EXECUTE_WELD, "cmd_val_fail", h.clock.now())
        verdict = h.gate.verify(
            cmd, waypoints=NOMINAL_WAYPOINTS, trajectory_validation=validation
        )
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS
        assert expected_fragment in _check_by_name(verdict, "trajectory_bounds").reason

    def test_validation_lookup_all_pass_is_accepted(self) -> None:
        h = _build_harness(
            trajectory_lookup={"traj_nominal_001": NOMINAL_WAYPOINTS},
            validation_lookup={"traj_nominal_001": _make_passing_validation()},
        )
        cmd = _make_command(CommandAction.EXECUTE_WELD, "cmd_val_pass", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is True

    def test_optional_trajectory_when_configured(self) -> None:
        h = _build_harness(config=SafetyGateConfig(require_trajectory_for_weld=False))
        cmd = _make_command(CommandAction.EXECUTE_WELD, "cmd_traj_optional", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is True
        assert "optional" in _check_by_name(verdict, "trajectory_bounds").reason

    def test_blob_waypoints_rejected(self) -> None:
        h = _build_harness(
            gate_kwargs={"trajectory_provider": lambda _ref: "not-a-waypoint-list"}
        )
        cmd = _make_command(CommandAction.EXECUTE_WELD, "cmd_traj_blob", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS
        assert "sequence of TrajectoryWaypoint" in _check_by_name(
            verdict, "trajectory_bounds"
        ).reason


# ---------------------------------------------------------------------------
# 7. AI command validation
# ---------------------------------------------------------------------------


class TestAiCommandValidation:
    @pytest.mark.parametrize(
        ("source", "metadata", "expected_allowed"),
        [
            ("team1", {}, True),
            ("ai_planner", {}, False),
            ("AI_Planner", {}, False),
            ("llm", {}, False),
            ("ai_planner", {"validated": True}, True),
            ("ai_planner", {"ai_validated": True}, True),
            ("ai_planner", {"validation_status": "PASS"}, True),
            ("ai_planner", {"validated": False}, False),
            ("ai_planner", {"validation_status": "FAIL"}, False),
            ("ai_planner", {"validated": 1}, False),
            ("team1", {"validated": False}, False),
            ("team1", {"validated": True}, True),
            ("team1", {"unvalidated_ai": True}, False),
            ("team1", {"unvalidated_ai": False}, True),
            ("team1", {"ai_generated": True}, False),
            ("team1", {"ai_generated": True, "validated": True}, True),
            ("team1", {"ai_generated": "yes"}, False),
            ("team1", {"ai_generated": False}, True),
            ("team1", {"origin": "AI"}, False),
            ("team1", {"origin": "ai", "validation_status": "PASS"}, True),
        ],
    )
    def test_ai_command_validation_matrix(
        self,
        source: str,
        metadata: dict[str, Any],
        expected_allowed: bool,
    ) -> None:
        h = _build_harness()
        cmd = _make_command(
            CommandAction.EXECUTE_WELD,
            "cmd_ai_matrix",
            h.clock.now(),
            source=source,
            metadata=metadata,
        )
        verdict = h.gate.verify(cmd, waypoints=NOMINAL_WAYPOINTS)
        assert verdict.allowed is expected_allowed
        ai_check = _check_by_name(verdict, "ai_command_validation")
        if expected_allowed:
            assert ai_check.passed is True
        else:
            assert verdict.fault_code == FaultCode.SCHEMA_VALIDATION_ERROR
            assert _failed_names(verdict) == {"ai_command_validation"}
            assert ai_check.fault_code == FaultCode.SCHEMA_VALIDATION_ERROR

    def test_ai_rejection_reason_mentions_source(self) -> None:
        h = _build_harness()
        cmd = _make_command(
            CommandAction.EXECUTE_WELD,
            "cmd_ai_reason",
            h.clock.now(),
            source="ai_planner",
        )
        verdict = h.gate.verify(cmd, waypoints=NOMINAL_WAYPOINTS)
        reason = _check_by_name(verdict, "ai_command_validation").reason
        assert "ai_planner" in reason
        assert "lacks explicit validation approval" in reason

    def test_disabling_ai_enforcement_allows_ai_command(self) -> None:
        h = _build_harness(
            config=SafetyGateConfig(reject_unvalidated_ai_commands=False)
        )
        cmd = _make_command(
            CommandAction.EXECUTE_WELD,
            "cmd_ai_disabled",
            h.clock.now(),
            source="ai_planner",
        )
        verdict = h.gate.verify(cmd, waypoints=NOMINAL_WAYPOINTS)
        assert verdict.allowed is True
        assert "disabled" in _check_by_name(verdict, "ai_command_validation").reason

    def test_custom_ai_sources_from_config(self) -> None:
        h = _build_harness(
            config=SafetyGateConfig(ai_sources=("robot_copilot",))
        )
        cmd = _make_command(
            CommandAction.EXECUTE_WELD,
            "cmd_custom_ai",
            h.clock.now(),
            source="robot_copilot",
        )
        verdict = h.gate.verify(cmd, waypoints=NOMINAL_WAYPOINTS)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.SCHEMA_VALIDATION_ERROR


# ---------------------------------------------------------------------------
# 8. Sensor quality
# ---------------------------------------------------------------------------


class TestSensorQualityCheck:
    def test_no_sensor_frames_fails_closed(self) -> None:
        h = _build_harness(record_frame=False)
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_no_frames", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.SENSOR_INVALID
        assert _failed_names(verdict) == {"sensor_quality"}
        assert "No sensor frames recorded" in _check_by_name(
            verdict, "sensor_quality"
        ).reason

    def test_fresh_ok_frame_passes(self) -> None:
        h = _build_harness()
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_fresh", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is True
        assert "OK" in _check_by_name(verdict, "sensor_quality").reason

    def test_injected_stale_sensor_is_rejected(self) -> None:
        h = _build_harness()
        h.sensors.inject_stale("seam_cam", reason="camera frozen")
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_stale_sensor", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.SENSOR_STALE
        assert _failed_names(verdict) == {"sensor_quality"}
        assert "stale" in _check_by_name(verdict, "sensor_quality").reason.lower()

    def test_injected_invalid_sensor_is_rejected(self) -> None:
        h = _build_harness()
        h.sensors.inject_invalid("seam_cam", reason="crc mismatch")
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_invalid_sensor", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.SENSOR_INVALID
        assert _failed_names(verdict) == {"sensor_quality"}
        assert "INVALID" in _check_by_name(verdict, "sensor_quality").reason

    def test_aged_sensor_frame_goes_stale(self) -> None:
        h = _build_harness()
        h.clock.advance(0.6)
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_aged", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.SENSOR_STALE
        assert _failed_names(verdict) == {"sensor_quality"}

    def test_sequence_gap_is_rejected(self) -> None:
        h = _build_harness()
        _record_frame(h.sensors, h.clock.now() - timedelta(seconds=0.01), seq=3)
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_gap", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.SEQUENCE_GAP
        assert _failed_names(verdict) == {"sensor_quality"}
        assert "sequence gap" in _check_by_name(verdict, "sensor_quality").reason.lower()

    def test_sequence_gap_can_be_permitted_when_degraded_is_allowed(self) -> None:
        h = _build_harness(
            config=SafetyGateConfig(
                fail_on_sequence_gap=False, allow_degraded_sensors=True
            )
        )
        _record_frame(h.sensors, h.clock.now() - timedelta(seconds=0.01), seq=3)
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_gap_allowed", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is True
        assert "DEGRADED" in _check_by_name(verdict, "sensor_quality").reason

    def test_degraded_frame_is_rejected_by_default(self) -> None:
        h = _build_harness(record_frame=False)
        _record_frame(
            h.sensors,
            h.clock.now(),
            quality=DataQuality.DEGRADED,
            reasons=("low seam confidence",),
        )
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_degraded", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.SENSOR_INVALID
        assert _failed_names(verdict) == {"sensor_quality"}
        assert "DEGRADED" in _check_by_name(verdict, "sensor_quality").reason

    def test_degraded_frame_allowed_when_configured(self) -> None:
        h = _build_harness(
            record_frame=False,
            config=SafetyGateConfig(allow_degraded_sensors=True),
        )
        _record_frame(
            h.sensors,
            h.clock.now(),
            quality=DataQuality.DEGRADED,
            reasons=("low seam confidence",),
        )
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_degraded_ok", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is True

    def test_sequence_gap_rejected_when_degraded_disallowed(self) -> None:
        h = _build_harness(
            config=SafetyGateConfig(fail_on_sequence_gap=False)
        )
        _record_frame(h.sensors, h.clock.now() - timedelta(seconds=0.01), seq=3)
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_gap_strict", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.SENSOR_INVALID
        assert "DEGRADED" in _check_by_name(verdict, "sensor_quality").reason

    def test_sensor_adapter_exception_fails_closed(self) -> None:
        clock = VirtualClock()
        sensors = _RaisingSensors(clock=clock.now, sleep_fn=clock.sleep)
        _clock, gate = _build_gate_with_custom(sensors=sensors)
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_sensor_raise", clock.now())
        verdict = gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.SENSOR_INVALID
        assert _failed_names(verdict) == {"sensor_quality"}
        assert "SensorAdapterError" in _check_by_name(verdict, "sensor_quality").reason

    def test_sensor_adapter_wrong_type_fails_closed(self) -> None:
        clock = VirtualClock()
        sensors = _WrongTypeSensors(clock=clock.now, sleep_fn=clock.sleep)
        _clock, gate = _build_gate_with_custom(sensors=sensors)
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_sensor_wrong", clock.now())
        verdict = gate.verify(cmd)
        assert verdict.allowed is False
        assert verdict.fault_code == FaultCode.SENSOR_INVALID
        assert _failed_names(verdict) == {"sensor_quality"}
        assert "invalid type" in _check_by_name(verdict, "sensor_quality").reason


# ---------------------------------------------------------------------------
# 9. Listeners & concurrency
# ---------------------------------------------------------------------------


class TestVerdictListenersAndConcurrency:
    def test_listeners_receive_verdicts_and_deduplicate(self) -> None:
        ctor_received: list[SafetyGateVerdict] = []
        added_received: list[SafetyGateVerdict] = []
        h = _build_harness(gate_kwargs={"on_verdict": ctor_received.append})
        h.gate.add_listener(added_received.append)
        h.gate.add_listener(added_received.append)
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_listener", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert ctor_received == [verdict]
        assert added_received == [verdict]

        h.gate.remove_listener(added_received.append)
        h.gate.verify(cmd)
        assert len(ctor_received) == 2
        assert len(added_received) == 1

    def test_constructor_and_added_same_listener_fires_once(self) -> None:
        received: list[SafetyGateVerdict] = []
        h = _build_harness(gate_kwargs={"on_verdict": received.append})
        h.gate.add_listener(received.append)
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_listener_same", h.clock.now())
        h.gate.verify(cmd)
        assert len(received) == 1

    def test_failing_listener_is_isolated(self) -> None:
        received: list[SafetyGateVerdict] = []

        def broken(_verdict: SafetyGateVerdict) -> None:
            raise RuntimeError("listener exploded")

        h = _build_harness(gate_kwargs={"on_verdict": broken})
        h.gate.add_listener(received.append)
        cmd = _make_command(CommandAction.ROTATE_FIXTURE, "cmd_bad_listener", h.clock.now())
        verdict = h.gate.verify(cmd)
        assert verdict.allowed is True
        assert received == [verdict]

    def test_add_listener_requires_callable(self) -> None:
        h = _build_harness()
        with pytest.raises(TypeError, match="callable"):
            h.gate.add_listener("not-callable")  # type: ignore[arg-type]
        # Removing an absent listener is a no-op.
        h.gate.remove_listener(lambda _verdict: None)

    def test_concurrent_verify_calls_are_thread_safe(self) -> None:
        h = _build_harness()
        verdicts: list[SafetyGateVerdict] = []
        errors: list[BaseException] = []
        lock = threading.Lock()

        def listener(verdict: SafetyGateVerdict) -> None:
            with lock:
                verdicts.append(verdict)

        h.gate.add_listener(listener)

        def worker(worker_id: int) -> None:
            try:
                for idx in range(10):
                    cmd = _make_command(
                        CommandAction.ROTATE_FIXTURE,
                        f"cmd_concurrent_{worker_id}_{idx}",
                        h.clock.now(),
                    )
                    verdict = h.gate.verify(cmd)
                    if not verdict.allowed:
                        errors.append(AssertionError(verdict.reason))
            except BaseException as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10.0)
        assert not errors
        assert all(not thread.is_alive() for thread in threads)
        assert len(verdicts) == 80
        assert all(verdict.allowed for verdict in verdicts)
        assert len({verdict.command_id for verdict in verdicts}) == 80
