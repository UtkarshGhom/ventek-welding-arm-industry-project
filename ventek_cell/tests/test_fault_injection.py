"""Phase 4 fault-injection and integration tests across gate, watchdog, and coordinator."""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

from ventek_cell.adapters import (
    MockFixtureClampAdapter,
    MockPLCSafetyAdapter,
    MockRobotAdapter,
    MockSensorAggregator,
    PLCSafetyReadError,
    RobotAdapterError,
    TrajectoryExecutionResult,
)
from ventek_cell.core.coordinator import CellCoordinator
from ventek_cell.core.safety_gate import SafetyGate
from ventek_cell.core.state_machine import CellStateMachine
from ventek_cell.core.watchdog import Watchdog, WatchdogConfig, WatchdogReport
from ventek_cell.schemas import (
    CellCommand,
    CellState,
    CommandAction,
    CommandStatus,
    DataQuality,
    DataQualityReport,
    FaultCode,
    PayloadTimestamps,
    SensorFrame,
    TrajectoryValidation,
    TrajectoryWaypoint,
    ValidationStatus,
    WaypointPhase,
)

UTC_ORIGIN = datetime(2026, 10, 25, 17, 0, 0, tzinfo=timezone.utc)
NOMINAL_QUAT: tuple[float, float, float, float] = (0.0, 0.7071, 0.0, 0.7071)
NOMINAL_TRAJ_REF = "traj_nominal_001"
NOMINAL_JOB_ID = "job_fault_001"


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


def _make_timestamps(ts: datetime) -> PayloadTimestamps:
    return PayloadTimestamps(sample_time=ts, publish_time=ts, arrival_time=ts)


def _make_sensor_frame(
    sensor_id: str,
    seq: int,
    ts: datetime,
    *,
    quality: DataQuality = DataQuality.OK,
) -> SensorFrame:
    reasons: tuple[str, ...] = (
        () if quality == DataQuality.OK else ("injected frame quality issue",)
    )
    return SensorFrame(
        producer="team3_vision",
        sensor_id=sensor_id,
        seq=seq,
        frame_id="robot_base",
        timestamps=_make_timestamps(ts),
        data_quality=DataQualityReport(
            quality=quality,
            is_stale=False,
            reasons=reasons,
        ),
        readings={"seam_confidence": 0.99},
        is_simulated=True,
    )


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
    sample_time: Optional[datetime] = None,
) -> CellCommand:
    if action == CommandAction.LOAD_JOB and job_id is None:
        job_id = NOMINAL_JOB_ID
    if action == CommandAction.ROTATE_FIXTURE and target_fixture_angle_rad is None:
        target_fixture_angle_rad = 0.5
    if action == CommandAction.EXECUTE_WELD and trajectory_ref is None:
        trajectory_ref = NOMINAL_TRAJ_REF
    ts = now if sample_time is None else sample_time
    return CellCommand(
        decision_id=decision_id,
        seq=seq,
        action=action,
        frame_id="robot_base",
        timestamps=_make_timestamps(ts),
        timeout_s=timeout_s,
        job_id=job_id,
        target_fixture_angle_rad=target_fixture_angle_rad,
        trajectory_ref=trajectory_ref,
        human_confirmed=human_confirmed,
        source=source,
        metadata={} if metadata is None else metadata,
    )


def _make_nominal_waypoints() -> tuple[TrajectoryWaypoint, ...]:
    return (
        TrajectoryWaypoint(
            time_from_start_s=0.0,
            joint_positions_rad=(0.0, -1.2, 1.3, 0.0, 0.1, 0.0),
            tcp_position_m=(0.45, -0.05, 0.75),
            tcp_orientation_xyzw=NOMINAL_QUAT,
            phase=WaypointPhase.APPROACH,
        ),
        TrajectoryWaypoint(
            time_from_start_s=0.5,
            joint_positions_rad=(0.1, -1.0, 1.1, 0.0, 0.2, 0.0),
            tcp_position_m=(0.50, 0.0, 0.60),
            tcp_orientation_xyzw=NOMINAL_QUAT,
            phase=WaypointPhase.WELD,
        ),
        TrajectoryWaypoint(
            time_from_start_s=1.0,
            joint_positions_rad=(0.0, -1.4, 1.5, 0.0, 0.0, 0.0),
            tcp_position_m=(0.45, -0.05, 0.80),
            tcp_orientation_xyzw=NOMINAL_QUAT,
            phase=WaypointPhase.RETREAT,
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


class CellHarness:
    """Fully wired cell with real SafetyGate and Watchdog over deterministic mocks."""

    def __init__(
        self,
        *,
        gate_config: Any = None,
        watchdog_config: Optional[WatchdogConfig] = None,
    ) -> None:
        self.clock = VirtualClock()
        self.robot = MockRobotAdapter(
            latency_s=0.0, clock=self.clock.now, sleep_fn=self.clock.sleep
        )
        self.fixture = MockFixtureClampAdapter(
            latency_s=0.0, clock=self.clock.now, sleep_fn=self.clock.sleep
        )
        self.plc = MockPLCSafetyAdapter(
            latency_s=0.0, clock=self.clock.now, sleep_fn=self.clock.sleep
        )
        self.sensors = MockSensorAggregator(
            clock=self.clock.now, sleep_fn=self.clock.sleep
        )
        self.seq = 0
        self.cmd_seq = 0
        self.scan_calls: list[str] = []
        self.rotate_calls: list[str] = []
        self.weld_calls: list[TrajectoryExecutionResult] = []
        self.weld_before_execute: Optional[Callable[[CellCommand], None]] = None
        self.reports: list[WatchdogReport] = []

        assert self.record_sensor_frame().quality == DataQuality.OK

        self.gate = SafetyGate(
            robot=self.robot,
            fixture=self.fixture,
            plc=self.plc,
            sensors=self.sensors,
            config=gate_config,
            clock=self.clock.now,
            trajectory_lookup={NOMINAL_TRAJ_REF: NOMINAL_WAYPOINTS},
            validation_lookup={NOMINAL_TRAJ_REF: _make_passing_validation()},
        )
        self.fsm = CellStateMachine(clock=self.clock.now)
        self.coordinator = CellCoordinator(
            state_machine=self.fsm,
            clearance_checker=self.robot.is_at_safe_clearance,
            safety_verifier=self._safety_verifier,
            recovery_checker=self._recovery_checker,
            safety_gate_hook=self.gate.as_coordinator_hook(),
            action_handlers={
                CommandAction.SCAN: self._handle_scan,
                CommandAction.ROTATE_FIXTURE: self._handle_rotate_fixture,
                CommandAction.EXECUTE_WELD: self._handle_weld,
            },
            clock=self.clock.now,
            monotonic_clock=self._monotonic,
        )
        self.watchdog = Watchdog(
            coordinator=self.coordinator,
            state_machine=self.fsm,
            plc=self.plc,
            sensors=self.sensors,
            config=watchdog_config,
            clock=self.clock.now,
            monotonic_clock=self._monotonic,
            on_report=self.reports.append,
        )

    def _monotonic(self) -> float:
        return (self.clock.now() - UTC_ORIGIN).total_seconds()

    def record_sensor_frame(self) -> DataQualityReport:
        self.seq += 1
        return self.sensors.record_frame(
            _make_sensor_frame("seam_cam", self.seq, self.clock.now())
        )

    def record_gap_sensor_frame(self, skip: int = 2) -> DataQualityReport:
        self.seq += skip
        return self.sensors.record_frame(
            _make_sensor_frame("seam_cam", self.seq, self.clock.now())
        )

    def make_command(self, action: CommandAction, decision_id: str, **kwargs: Any) -> CellCommand:
        self.cmd_seq += 1
        return _make_command(
            action,
            decision_id,
            self.clock.now(),
            seq=self.cmd_seq,
            **kwargs,
        )

    def make_ready(self) -> None:
        self.coordinator.mark_safe_idle(reason="boot self-check ok", command_id="cmd_boot")
        result = self.coordinator.submit_command(
            self.make_command(CommandAction.LOAD_JOB, "cmd_load_1")
        )
        assert result.ack.status == CommandStatus.COMPLETED
        assert self.coordinator.current_state == CellState.READY

    def submit_reset(self, decision_id: str, *, human_confirmed: bool = True) -> Any:
        return self.coordinator.submit_command(
            self.make_command(
                CommandAction.RESET_FAULT,
                decision_id,
                human_confirmed=human_confirmed,
            )
        )

    def _safety_verifier(self, _command: CellCommand) -> bool:
        try:
            plc_snapshot = self.plc.read_safety_state()
        except PLCSafetyReadError:
            return False
        if plc_snapshot.safety.estop_active or not plc_snapshot.is_healthy:
            return False
        if self.fixture.are_clamps_locked() is not True:
            return False
        if not self.robot.is_ready():
            return False
        quality = self.sensors.get_overall_quality()
        return (
            quality.quality == DataQuality.OK
            and not quality.is_stale
            and not quality.sequence_gap_detected
        )

    def _recovery_checker(self, command: CellCommand) -> bool:
        return self._safety_verifier(command)

    def _handle_scan(self, command: CellCommand) -> None:
        self.scan_calls.append(command.decision_id)
        assert self.record_sensor_frame().quality == DataQuality.OK

    def _handle_rotate_fixture(self, command: CellCommand) -> None:
        self.rotate_calls.append(command.decision_id)
        assert command.target_fixture_angle_rad is not None
        self.fixture.rotate_to(command.target_fixture_angle_rad)
        assert self.fixture.verify_angle(command.target_fixture_angle_rad) is True

    def _handle_weld(self, command: CellCommand) -> None:
        hook = self.weld_before_execute
        if hook is not None:
            self.weld_before_execute = None
            hook(command)
            if self.fsm.state == CellState.FAULT:
                raise RobotAdapterError(
                    "weld aborted because the cell entered FAULT",
                    FaultCode.ESTOP_ACTIVE,
                )
        assert command.trajectory_ref is not None
        result = self.robot.execute_trajectory(
            command.trajectory_ref,
            NOMINAL_WAYPOINTS,
            timeout_s=command.timeout_s,
        )
        self.weld_calls.append(result)


# ---------------------------------------------------------------------------
# 1. SafetyGate as coordinator pre-flight hook
# ---------------------------------------------------------------------------


class TestSafetyGateCoordinatorIntegration:
    def test_nominal_rotate_scan_and_weld_pass_through_gate(self) -> None:
        h = CellHarness()
        h.make_ready()

        rotate = h.coordinator.submit_command(
            h.make_command(
                CommandAction.ROTATE_FIXTURE,
                "cmd_rotate_ok",
                target_fixture_angle_rad=0.5,
            )
        )
        assert rotate.ack.status == CommandStatus.COMPLETED
        assert rotate.cell_state == CellState.READY
        assert h.rotate_calls == ["cmd_rotate_ok"]

        scan = h.coordinator.submit_command(
            h.make_command(CommandAction.SCAN, "cmd_scan_ok")
        )
        assert scan.ack.status == CommandStatus.COMPLETED
        assert scan.cell_state == CellState.READY
        assert h.scan_calls == ["cmd_scan_ok"]

        weld = h.coordinator.submit_command(
            h.make_command(CommandAction.EXECUTE_WELD, "cmd_weld_ok")
        )
        assert weld.ack.status == CommandStatus.COMPLETED
        assert weld.cell_state == CellState.COMPLETE
        assert len(h.weld_calls) == 1
        assert h.weld_calls[0].waypoints_executed == len(NOMINAL_WAYPOINTS)

    def test_gate_blocks_stale_sensor_before_handler_runs(self) -> None:
        h = CellHarness()
        h.make_ready()
        h.clock.advance(0.6)
        result = h.coordinator.submit_command(
            h.make_command(
                CommandAction.ROTATE_FIXTURE,
                "cmd_rotate_stale",
                target_fixture_angle_rad=0.5,
            )
        )
        assert result.ack.status == CommandStatus.FAILED
        assert result.fault_code == FaultCode.SENSOR_STALE
        assert result.cell_state == CellState.READY
        assert h.rotate_calls == []
        assert h.fsm.state == CellState.READY

        assert h.record_sensor_frame().quality == DataQuality.OK
        retry = h.coordinator.submit_command(
            h.make_command(
                CommandAction.ROTATE_FIXTURE,
                "cmd_rotate_fresh",
                target_fixture_angle_rad=0.5,
            )
        )
        assert retry.ack.status == CommandStatus.COMPLETED
        assert h.rotate_calls == ["cmd_rotate_fresh"]

    def test_gate_blocks_estop_and_plc_faults_before_handler_runs(self) -> None:
        h = CellHarness()
        h.make_ready()
        h.plc.inject_estop(True, reason="operator e-stop")
        estop_result = h.coordinator.submit_command(
            h.make_command(
                CommandAction.ROTATE_FIXTURE,
                "cmd_rotate_estop",
                target_fixture_angle_rad=0.5,
            )
        )
        assert estop_result.ack.status == CommandStatus.FAILED
        assert estop_result.fault_code == FaultCode.ESTOP_ACTIVE
        assert h.rotate_calls == []
        assert h.fsm.state == CellState.READY

        h.plc.clear_injections()
        h.plc.inject_guard_open(True, reason="guard opened")
        guard_result = h.coordinator.submit_command(
            h.make_command(
                CommandAction.EXECUTE_WELD,
                "cmd_weld_guard",
            )
        )
        assert guard_result.ack.status == CommandStatus.FAILED
        assert guard_result.fault_code == FaultCode.PLC_SAFETY_FAULT
        assert h.weld_calls == []
        assert h.fsm.state == CellState.READY

    def test_gate_blocks_expired_unvalidated_ai_and_bad_trajectory(self) -> None:
        h = CellHarness()
        h.make_ready()

        expired_cmd = h.make_command(
            CommandAction.ROTATE_FIXTURE,
            "cmd_rotate_expired",
            target_fixture_angle_rad=0.5,
            sample_time=h.clock.now() - timedelta(seconds=10.0),
        )
        expired = h.coordinator.submit_command(expired_cmd)
        assert expired.ack.status == CommandStatus.FAILED
        assert expired.fault_code == FaultCode.COMMAND_EXPIRED
        assert h.rotate_calls == []

        ai_cmd = h.make_command(
            CommandAction.ROTATE_FIXTURE,
            "cmd_rotate_ai_unvalidated",
            target_fixture_angle_rad=0.5,
            source="ai_planner",
            metadata={},
        )
        ai_unvalidated = h.coordinator.submit_command(ai_cmd)
        assert ai_unvalidated.ack.status == CommandStatus.FAILED
        assert ai_unvalidated.fault_code == FaultCode.SCHEMA_VALIDATION_ERROR
        assert h.rotate_calls == []
        assert h.fsm.state == CellState.READY

        ai_valid_cmd = h.make_command(
            CommandAction.ROTATE_FIXTURE,
            "cmd_rotate_ai_validated",
            target_fixture_angle_rad=0.5,
            source="ai_planner",
            metadata={"validated": True},
        )
        assert h.coordinator.submit_command(ai_valid_cmd).ack.status == (
            CommandStatus.COMPLETED
        )
        assert h.rotate_calls == ["cmd_rotate_ai_validated"]

        bad_traj = h.coordinator.submit_command(
            h.make_command(
                CommandAction.EXECUTE_WELD,
                "cmd_weld_bad_traj",
                trajectory_ref="traj_missing",
            )
        )
        assert bad_traj.ack.status == CommandStatus.FAILED
        assert bad_traj.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS
        assert h.weld_calls == []
        assert h.fsm.state == CellState.READY

        good_traj = h.coordinator.submit_command(
            h.make_command(CommandAction.EXECUTE_WELD, "cmd_weld_good_traj")
        )
        assert good_traj.ack.status == CommandStatus.COMPLETED
        assert len(h.weld_calls) == 1
        assert h.fsm.state == CellState.COMPLETE

    def test_gate_blocks_robot_collision_fault_and_clamp_interlock(self) -> None:
        h = CellHarness()
        h.make_ready()

        h.robot.inject_collision("collision detected during setup")
        robot_result = h.coordinator.submit_command(
            h.make_command(CommandAction.EXECUTE_WELD, "cmd_weld_collision")
        )
        assert robot_result.ack.status == CommandStatus.FAILED
        assert robot_result.fault_code == FaultCode.ROBOT_NOT_READY
        assert h.weld_calls == []
        assert h.fsm.state == CellState.READY
        h.robot.clear_fault_injection()

        h.fixture.unlock_clamps()
        clamp_result = h.coordinator.submit_command(
            h.make_command(
                CommandAction.ROTATE_FIXTURE,
                "cmd_rotate_clamps_open",
                target_fixture_angle_rad=0.5,
            )
        )
        assert clamp_result.ack.status == CommandStatus.FAILED
        assert clamp_result.fault_code == FaultCode.CLAMP_INTERLOCK_OPEN
        assert h.rotate_calls == []
        assert h.fsm.state == CellState.READY

        h.fixture.lock_clamps()
        retry = h.coordinator.submit_command(
            h.make_command(
                CommandAction.ROTATE_FIXTURE,
                "cmd_rotate_clamps_locked",
                target_fixture_angle_rad=0.5,
            )
        )
        assert retry.ack.status == CommandStatus.COMPLETED
        assert h.rotate_calls == ["cmd_rotate_clamps_locked"]

    def test_gate_rejection_is_cached_until_fresh_command_id(self) -> None:
        h = CellHarness()
        h.make_ready()
        h.fixture.unlock_clamps()
        rejected_cmd = h.make_command(
            CommandAction.ROTATE_FIXTURE,
            "cmd_rotate_retry",
            target_fixture_angle_rad=0.5,
        )
        first = h.coordinator.submit_command(rejected_cmd)
        assert first.ack.status == CommandStatus.FAILED
        assert first.fault_code == FaultCode.CLAMP_INTERLOCK_OPEN

        h.fixture.lock_clamps()
        replay = h.coordinator.submit_command(rejected_cmd)
        assert replay.idempotent_replay is True
        assert replay.fault_code == FaultCode.DUPLICATE_COMMAND
        assert replay.ack.status == CommandStatus.FAILED
        assert replay.cell_state == CellState.READY
        assert h.rotate_calls == []

        fresh = h.coordinator.submit_command(
            h.make_command(
                CommandAction.ROTATE_FIXTURE,
                "cmd_rotate_retry_fresh",
                target_fixture_angle_rad=0.5,
            )
        )
        assert fresh.ack.status == CommandStatus.COMPLETED
        assert h.rotate_calls == ["cmd_rotate_retry_fresh"]


# ---------------------------------------------------------------------------
# 2. Watchdog trips, latched faults, and manual-only recovery
# ---------------------------------------------------------------------------


class TestFaultInjectionAndRecovery:
    def test_estop_during_weld_faults_cell_and_blocks_auto_resume(self) -> None:
        h = CellHarness()
        h.make_ready()
        hook_state: dict[str, Any] = {}

        def on_weld_before_execute(_command: CellCommand) -> None:
            hook_state["state_during_hook"] = h.fsm.state
            hook_state["robot_lock_held"] = (
                h.coordinator.robot_lock_status.held
            )
            h.plc.inject_estop(True, reason="operator pressed e-stop mid-weld")
            hook_state["report"] = h.watchdog.poll_once()

        h.weld_before_execute = on_weld_before_execute
        result = h.coordinator.submit_command(
            h.make_command(CommandAction.EXECUTE_WELD, "cmd_weld_estop_mid")
        )
        assert hook_state["state_during_hook"] == CellState.EXECUTING
        assert hook_state["robot_lock_held"] is True
        hook_report = hook_state["report"]
        assert hook_report.fault_code == FaultCode.ESTOP_ACTIVE
        assert hook_report.triggered_fault is True
        assert hook_report.cell_state_after == CellState.FAULT

        assert result.ack.status == CommandStatus.FAILED
        assert result.fault_code == FaultCode.ESTOP_ACTIVE
        assert result.cell_state == CellState.FAULT
        assert h.weld_calls == []
        assert h.fsm.state == CellState.FAULT
        assert h.fsm.active_fault == FaultCode.ESTOP_ACTIVE
        assert FaultCode.ESTOP_ACTIVE in h.fsm.latched_faults
        locks = h.coordinator.locks_snapshot()
        assert locks["robot_lock"].held is False
        assert locks["fixture_lock"].held is False
        assert [(r.from_state, r.to_state) for r in h.fsm.history[-2:]] == [
            (CellState.READY, CellState.EXECUTING),
            (CellState.EXECUTING, CellState.FAULT),
        ]

        # Duplicate polling while E-stop remains active does not spam FAULT->FAULT.
        history_len = len(h.fsm.history)
        duplicate = h.watchdog.poll_once()
        assert duplicate.healthy is False
        assert duplicate.fault_code == FaultCode.ESTOP_ACTIVE
        assert duplicate.triggered_fault is False
        assert len(h.fsm.history) == history_len

        # Reset while E-stop is still active fails safety verification.
        blocked_reset = h.submit_reset("cmd_reset_while_estop")
        assert blocked_reset.ack.status == CommandStatus.FAILED
        assert blocked_reset.fault_code == FaultCode.PLC_SAFETY_FAULT
        assert h.fsm.state == CellState.FAULT

        # Clearing E-stop and getting a healthy watchdog poll never auto-resumes.
        h.plc.clear_injections()
        healthy_report = h.watchdog.poll_once()
        assert healthy_report.healthy is True
        assert healthy_report.triggered_fault is False
        assert healthy_report.cell_state_after == CellState.FAULT
        assert h.fsm.state == CellState.FAULT
        assert len(h.fsm.history) == history_len

        # All operational commands remain rejected while in FAULT.
        for action, decision_id in (
            (CommandAction.SCAN, "cmd_scan_while_fault"),
            (CommandAction.EXECUTE_WELD, "cmd_weld_while_fault"),
        ):
            rejected = h.coordinator.submit_command(
                h.make_command(action, decision_id)
            )
            assert rejected.ack.status == CommandStatus.FAILED
            assert rejected.fault_code == FaultCode.ROBOT_NOT_READY
            assert "FAULT" in rejected.ack.message
            assert rejected.cell_state == CellState.FAULT
        assert h.scan_calls == []
        assert h.weld_calls == []

        # Reset without explicit human confirmation is rejected.
        unconfirmed = h.submit_reset(
            "cmd_reset_unconfirmed", human_confirmed=False
        )
        assert unconfirmed.ack.status == CommandStatus.FAILED
        assert unconfirmed.fault_code == FaultCode.ILLEGAL_TRANSITION
        assert "human_confirmed" in unconfirmed.ack.message
        assert h.fsm.state == CellState.FAULT

        # Manual reset with human confirmation + passing safety verifier succeeds.
        reset_cmd = h.make_command(
            CommandAction.RESET_FAULT,
            "cmd_reset_ok",
            human_confirmed=True,
        )
        reset_ok = h.coordinator.submit_command(reset_cmd)
        assert reset_ok.ack.status == CommandStatus.COMPLETED
        assert reset_ok.cell_state == CellState.SAFE_IDLE
        assert h.coordinator.active_job_id is None
        assert h.fsm.state == CellState.SAFE_IDLE
        assert h.fsm.active_fault == FaultCode.NONE
        assert h.fsm.latched_faults == ()
        assert h.fsm.history[-1].from_state == CellState.FAULT
        assert h.fsm.history[-1].to_state == CellState.SAFE_IDLE

        # Cell can be reloaded and operated again after manual recovery.
        reload_result = h.coordinator.submit_command(
            h.make_command(CommandAction.LOAD_JOB, "cmd_load_after_reset")
        )
        assert reload_result.ack.status == CommandStatus.COMPLETED
        assert h.coordinator.current_state == CellState.READY
        scan_after = h.coordinator.submit_command(
            h.make_command(CommandAction.SCAN, "cmd_scan_after_reset")
        )
        assert scan_after.ack.status == CommandStatus.COMPLETED
        assert h.scan_calls == ["cmd_scan_after_reset"]

        # Replaying the consumed reset command id never re-executes recovery.
        history_len = len(h.fsm.history)
        replay = h.coordinator.submit_command(reset_cmd)
        assert replay.idempotent_replay is True
        assert replay.fault_code == FaultCode.DUPLICATE_COMMAND
        assert replay.cell_state == CellState.READY
        assert len(h.fsm.history) == history_len

    def test_failed_reset_attempt_requires_fresh_command_id_after_fix(self) -> None:
        h = CellHarness()
        h.make_ready()
        h.plc.inject_estop(True, reason="operator e-stop")
        fault_report = h.watchdog.poll_once()
        assert fault_report.fault_code == FaultCode.ESTOP_ACTIVE
        assert h.fsm.state == CellState.FAULT

        h.plc.clear_injections()
        h.clock.advance(0.6)  # Stale sensor blocks safety verification.
        stale_report = h.watchdog.poll_once()
        assert stale_report.fault_code == FaultCode.SENSOR_STALE
        assert stale_report.triggered_fault is True
        assert h.fsm.state == CellState.FAULT
        assert h.fsm.latched_faults == (
            FaultCode.ESTOP_ACTIVE,
            FaultCode.SENSOR_STALE,
        )

        failed_cmd = h.make_command(
            CommandAction.RESET_FAULT,
            "cmd_reset_stale_blocked",
            human_confirmed=True,
        )
        failed = h.coordinator.submit_command(failed_cmd)
        assert failed.ack.status == CommandStatus.FAILED
        assert failed.fault_code == FaultCode.PLC_SAFETY_FAULT
        assert h.fsm.state == CellState.FAULT

        assert h.record_sensor_frame().quality == DataQuality.OK
        replay_failed = h.coordinator.submit_command(failed_cmd)
        assert replay_failed.idempotent_replay is True
        assert replay_failed.fault_code == FaultCode.DUPLICATE_COMMAND
        assert replay_failed.ack.status == CommandStatus.FAILED
        assert replay_failed.cell_state == CellState.FAULT
        assert h.fsm.state == CellState.FAULT

        fresh = h.submit_reset("cmd_reset_after_sensor_fix")
        assert fresh.ack.status == CommandStatus.COMPLETED
        assert fresh.cell_state == CellState.SAFE_IDLE
        assert h.fsm.state == CellState.SAFE_IDLE
        assert h.coordinator.active_job_id is None

    def test_reset_rejects_fault_trigger_command_id(self) -> None:
        h = CellHarness()
        h.make_ready()
        h.coordinator.trigger_fault(
            FaultCode.ESTOP_ACTIVE,
            "manual fault trigger",
            command_id="cmd_fault_trigger",
        )
        assert h.fsm.state == CellState.FAULT

        rejected = h.submit_reset("cmd_fault_trigger")
        assert rejected.ack.status == CommandStatus.FAILED
        assert rejected.fault_code == FaultCode.ILLEGAL_TRANSITION
        assert rejected.cell_state == CellState.FAULT
        assert h.fsm.state == CellState.FAULT

        fresh = h.submit_reset("cmd_reset_fresh_trigger")
        assert fresh.ack.status == CommandStatus.COMPLETED
        assert fresh.cell_state == CellState.SAFE_IDLE

    def test_sensor_stale_and_sequence_gap_trip_and_recover_manually(self) -> None:
        h = CellHarness()
        h.make_ready()

        h.clock.advance(0.6)
        stale_report = h.watchdog.poll_once()
        assert stale_report.healthy is False
        assert stale_report.fault_code == FaultCode.SENSOR_STALE
        assert stale_report.triggered_fault is True
        assert h.fsm.state == CellState.FAULT
        assert h.fsm.active_fault == FaultCode.SENSOR_STALE
        locks = h.coordinator.locks_snapshot()
        assert locks["robot_lock"].held is False
        assert locks["fixture_lock"].held is False

        assert h.record_sensor_frame().quality == DataQuality.OK
        recovered_poll = h.watchdog.poll_once()
        assert recovered_poll.healthy is True
        assert recovered_poll.triggered_fault is False
        assert recovered_poll.cell_state_after == CellState.FAULT
        assert h.fsm.state == CellState.FAULT

        first_reset = h.submit_reset("cmd_reset_stale")
        assert first_reset.ack.status == CommandStatus.COMPLETED
        assert first_reset.cell_state == CellState.SAFE_IDLE
        reloaded = h.coordinator.submit_command(
            h.make_command(CommandAction.LOAD_JOB, "cmd_load_after_stale")
        )
        assert reloaded.ack.status == CommandStatus.COMPLETED
        assert h.coordinator.current_state == CellState.READY

        gap_quality = h.record_gap_sensor_frame(skip=2)
        assert gap_quality.sequence_gap_detected is True
        assert gap_quality.is_stale is False
        gap_report = h.watchdog.poll_once()
        assert gap_report.healthy is False
        assert gap_report.fault_code == FaultCode.SEQUENCE_GAP
        assert gap_report.triggered_fault is True
        assert "sequence gap" in gap_report.reason.lower()
        assert h.fsm.state == CellState.FAULT
        assert h.fsm.active_fault == FaultCode.SEQUENCE_GAP

        assert h.record_sensor_frame().quality == DataQuality.OK
        assert h.watchdog.poll_once().healthy is True
        assert h.fsm.state == CellState.FAULT
        gap_reset = h.submit_reset("cmd_reset_sequence_gap")
        assert gap_reset.ack.status == CommandStatus.COMPLETED
        assert gap_reset.cell_state == CellState.SAFE_IDLE
        assert h.coordinator.active_job_id is None

    def test_plc_guard_open_fault_requires_manual_reset(self) -> None:
        h = CellHarness()
        h.make_ready()
        h.plc.inject_guard_open(True, reason="guard door opened")
        report = h.watchdog.poll_once()
        assert report.healthy is False
        assert report.fault_code == FaultCode.PLC_SAFETY_FAULT
        assert report.triggered_fault is True
        assert h.fsm.state == CellState.FAULT
        assert h.fsm.active_fault == FaultCode.PLC_SAFETY_FAULT
        assert "guard door opened" in report.reason

        h.plc.clear_injections()
        healthy = h.watchdog.poll_once()
        assert healthy.healthy is True
        assert healthy.cell_state_after == CellState.FAULT
        assert h.fsm.state == CellState.FAULT

        rejected = h.submit_reset("cmd_reset_plc_unconfirmed", human_confirmed=False)
        assert rejected.ack.status == CommandStatus.FAILED
        assert h.fsm.state == CellState.FAULT

        reset = h.submit_reset("cmd_reset_plc")
        assert reset.ack.status == CommandStatus.COMPLETED
        assert reset.cell_state == CellState.SAFE_IDLE

    def test_illegal_transitions_are_rejected_without_mutation(self) -> None:
        h = CellHarness()
        h.make_ready()
        weld = h.coordinator.submit_command(
            h.make_command(CommandAction.EXECUTE_WELD, "cmd_weld_complete")
        )
        assert weld.ack.status == CommandStatus.COMPLETED
        assert weld.cell_state == CellState.COMPLETE
        history_len = len(h.fsm.history)

        scan = h.coordinator.submit_command(
            h.make_command(CommandAction.SCAN, "cmd_scan_illegal")
        )
        assert scan.ack.status == CommandStatus.FAILED
        assert scan.fault_code == FaultCode.ILLEGAL_TRANSITION
        assert scan.cell_state == CellState.COMPLETE
        assert h.scan_calls == []
        assert len(h.fsm.history) == history_len

        reset = h.submit_reset("cmd_reset_illegal")
        assert reset.ack.status == CommandStatus.FAILED
        assert reset.fault_code == FaultCode.ILLEGAL_TRANSITION
        assert reset.cell_state == CellState.COMPLETE
        assert h.fsm.state == CellState.COMPLETE
        assert len(h.fsm.history) == history_len

    def test_background_watchdog_detects_runtime_plc_fault_and_latches(self) -> None:
        h = CellHarness()
        h.make_ready()
        h.plc.inject_guard_open(True, reason="guard tripped while idle")
        fault_event = threading.Event()
        reports: list[WatchdogReport] = []

        def on_report(report: WatchdogReport) -> None:
            reports.append(report)
            if not report.healthy:
                fault_event.set()

        watchdog = Watchdog(
            coordinator=h.coordinator,
            plc=h.plc,
            sensors=None,
            config=WatchdogConfig(poll_interval_s=0.005),
            on_report=on_report,
        )
        watchdog.start()
        try:
            assert fault_event.wait(timeout=3.0)
        finally:
            watchdog.stop()
        assert watchdog.is_running is False
        assert reports
        first = reports[0]
        assert first.healthy is False
        assert first.fault_code == FaultCode.PLC_SAFETY_FAULT
        assert first.triggered_fault is True
        assert first.cell_state_after == CellState.FAULT
        assert h.fsm.state == CellState.FAULT
        assert h.fsm.active_fault == FaultCode.PLC_SAFETY_FAULT
        assert any(
            record.from_state == CellState.READY
            and record.to_state == CellState.FAULT
            and record.fault_code == FaultCode.PLC_SAFETY_FAULT
            for record in h.fsm.history
        )
        # Fault remains latched after the background monitor stops.
        h.plc.clear_injections()
        assert h.watchdog.poll_once().healthy is True
        assert h.fsm.state == CellState.FAULT
