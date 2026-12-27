"""Phase 5 final end-to-end validation across logger, bridge, and dashboard."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import pytest
from jsonschema import Draft7Validator  # type: ignore[import-untyped]

from ventek_cell.adapters import (
    MockFixtureClampAdapter,
    MockPLCSafetyAdapter,
    MockRobotAdapter,
    MockSensorAggregator,
    TrajectoryExecutionResult,
)
from ventek_cell.core.coordinator import CellCoordinator
from ventek_cell.core.safety_gate import SafetyGate
from ventek_cell.core.state_machine import CellStateMachine
from ventek_cell.core.watchdog import Watchdog, WatchdogReport
from ventek_cell.observability import (
    EVENT_TYPE_FAULT,
    EVENT_TYPE_SAFETY_GATE_VERDICT,
    EVENT_TYPE_STATE_TRANSITION,
    AuditLogger,
    CellDashboard,
    DashboardSnapshot,
    read_audit_events,
)
from ventek_cell.ros_node import (
    BridgeConfig,
    CellBridge,
    RclpyCellNode,
    Ros2Bindings,
)
from ventek_cell.schemas import (
    CellCommand,
    CellState,
    CommandAction,
    CommandStatus,
    DataQuality,
    DataQualityReport,
    FaultCode,
    PayloadTimestamps,
    ProcessStatePayload,
    SensorFrame,
    TrajectoryValidation,
    TrajectoryWaypoint,
    ValidationStatus,
    WaypointPhase,
)

UTC_ORIGIN = datetime(2026, 10, 25, 17, 0, 0, tzinfo=timezone.utc)
NOMINAL_QUAT: tuple[float, float, float, float] = (0.0, 0.7071, 0.0, 0.7071)
NOMINAL_TRAJ_REF = "traj_phase5_001"
NOMINAL_JOB_ID = "job_phase5_001"


class VirtualClock:
    def __init__(self, start: datetime = UTC_ORIGIN) -> None:
        self._now = start

    def now(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> datetime:
        self._now = self._now + timedelta(seconds=seconds)
        return self._now

    def sleep(self, seconds: float) -> None:
        self.advance(seconds)


def _make_timestamps(ts: datetime) -> PayloadTimestamps:
    return PayloadTimestamps(sample_time=ts, publish_time=ts, arrival_time=ts)


def _make_sensor_frame(sensor_id: str, seq: int, ts: datetime) -> SensorFrame:
    return SensorFrame(
        producer="team3_vision",
        sensor_id=sensor_id,
        seq=seq,
        frame_id="robot_base",
        timestamps=_make_timestamps(ts),
        data_quality=DataQualityReport(quality=DataQuality.OK),
        readings={"seam_confidence": 0.99},
        is_simulated=True,
    )


def _make_waypoints() -> tuple[TrajectoryWaypoint, ...]:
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


WAYPOINTS = _make_waypoints()


def _passing_validation() -> TrajectoryValidation:
    return TrajectoryValidation(
        ik=ValidationStatus.PASS,
        joint_limits=ValidationStatus.PASS,
        singularity=ValidationStatus.PASS,
        collision=ValidationStatus.PASS,
        velocity_acceleration=ValidationStatus.PASS,
        torque=ValidationStatus.PASS,
    )


class Phase5Cell:
    """Complete Team 2 stack: scheduler, safety gate, watchdog, logger, bridge."""

    def __init__(self, tmp_path: Path) -> None:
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
        self.sensor_seq = 0
        self.cmd_seq = 0
        self.scan_calls: list[str] = []
        self.rotate_calls: list[str] = []
        self.weld_calls: list[TrajectoryExecutionResult] = []
        self.watchdog_reports: list[WatchdogReport] = []
        assert self.record_sensor_frame().quality == DataQuality.OK

        self.gate = SafetyGate(
            robot=self.robot,
            fixture=self.fixture,
            plc=self.plc,
            sensors=self.sensors,
            clock=self.clock.now,
            trajectory_lookup={NOMINAL_TRAJ_REF: WAYPOINTS},
            validation_lookup={NOMINAL_TRAJ_REF: _passing_validation()},
        )
        self.fsm = CellStateMachine(clock=self.clock.now)
        self.coordinator = CellCoordinator(
            state_machine=self.fsm,
            clearance_checker=self.robot.is_at_safe_clearance,
            safety_verifier=self._safety_verifier,
            recovery_checker=self._recovery_verifier,
            safety_gate_hook=lambda command: self.gate.verify(command).to_hook_result(),
            action_handlers={
                CommandAction.SCAN: self._handle_scan,
                CommandAction.ROTATE_FIXTURE: self._handle_rotate,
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
            clock=self.clock.now,
            monotonic_clock=self._monotonic,
            on_report=self.watchdog_reports.append,
        )
        self.log_path = tmp_path / "data/logs/ventek_cell/cell_events.jsonl"
        self.logger = AuditLogger(self.log_path, clock=self.clock.now)
        self.logger.attach_state_machine(self.fsm)
        self.logger.attach_safety_gate(self.gate, state_machine=self.fsm)
        self.logger.attach_watchdog(self.watchdog)
        self.bridge = CellBridge(
            coordinator=self.coordinator,
            state_machine=self.fsm,
            robot=self.robot,
            fixture=self.fixture,
            plc=self.plc,
            sensors=self.sensors,
            config=BridgeConfig.from_cell_config(
                {
                    "ros_bridge": {
                        "state_topic": "/cell/state",
                        "publish_rate_hz": 10.0,
                        "use_sim_time": True,
                    },
                    "frames": {"default_state_frame": "robot_base"},
                }
            ),
            clock=self.clock.now,
            process_provider=self._process_state,
        )
        self.dashboard = CellDashboard.from_bridge(self.bridge)

    def _monotonic(self) -> float:
        return (self.clock.now() - UTC_ORIGIN).total_seconds()

    def _process_state(self) -> ProcessStatePayload:
        if self.fsm.state == CellState.EXECUTING:
            return ProcessStatePayload(
                welding_active=True,
                current_A=175.0,
                voltage_V=22.0,
                travel_speed_m_s=0.012,
            )
        return ProcessStatePayload(welding_active=False)

    def record_sensor_frame(self) -> DataQualityReport:
        self.sensor_seq += 1
        return self.sensors.record_frame(
            _make_sensor_frame("seam_cam", self.sensor_seq, self.clock.now())
        )

    def make_command(
        self,
        action: CommandAction,
        decision_id: str,
        **overrides: Any,
    ) -> CellCommand:
        self.cmd_seq += 1
        defaults: dict[str, Any] = {
            "decision_id": decision_id,
            "seq": self.cmd_seq,
            "action": action,
            "frame_id": "robot_base",
            "timestamps": _make_timestamps(self.clock.now()),
            "timeout_s": 5.0,
        }
        if action == CommandAction.LOAD_JOB:
            defaults["job_id"] = NOMINAL_JOB_ID
        if action == CommandAction.ROTATE_FIXTURE:
            defaults["target_fixture_angle_rad"] = 0.5
        if action == CommandAction.EXECUTE_WELD:
            defaults["trajectory_ref"] = NOMINAL_TRAJ_REF
        defaults.update(overrides)
        return CellCommand(**defaults)

    def submit(
        self, action: CommandAction, decision_id: str, **overrides: Any
    ) -> Any:
        command = self.make_command(action, decision_id, **overrides)
        return self.bridge.handle_autonomy_command(command.model_dump_json())

    # Action handlers -----------------------------------------------------

    def _safety_verifier(self, _command: CellCommand) -> bool:
        try:
            plc_snapshot = self.plc.read_safety_state()
        except Exception:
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

    def _recovery_verifier(self, command: CellCommand) -> bool:
        return self._safety_verifier(command)

    def _handle_scan(self, command: CellCommand) -> None:
        self.scan_calls.append(command.decision_id)
        assert self.record_sensor_frame().quality == DataQuality.OK

    def _handle_rotate(self, command: CellCommand) -> None:
        self.rotate_calls.append(command.decision_id)
        assert command.target_fixture_angle_rad is not None
        self.fixture.rotate_to(command.target_fixture_angle_rad)
        assert self.fixture.verify_angle(command.target_fixture_angle_rad) is True

    def _handle_weld(self, command: CellCommand) -> None:
        self.weld_calls.append(
            self.robot.execute_trajectory(
                command.trajectory_ref or "",
                WAYPOINTS,
                timeout_s=command.timeout_s,
            )
        )

    def read_events(self) -> list[Any]:
        return read_audit_events(self.log_path)


# ---------------------------------------------------------------------------
# Final end-to-end validation scenarios
# ---------------------------------------------------------------------------


def test_full_nominal_pipeline_logs_audit_publishes_bridge_and_renders_dashboard(
    tmp_path: Path, v01_cell_state_schema: dict[str, Any]
) -> None:
    cell = Phase5Cell(tmp_path)

    # Boot to SAFE_IDLE, then run the entire nominal workflow via inbound
    # autonomy JSON payloads (Team 1 -> Team 2 -> coordinator -> adapters).
    cell.coordinator.mark_safe_idle(
        reason="boot self-check ok", command_id="cmd_boot"
    )
    cell.clock.advance(0.1)
    load = cell.submit(CommandAction.LOAD_JOB, "cmd_load_p5")
    assert load.ack.status == CommandStatus.COMPLETED
    assert cell.fsm.state == CellState.READY

    cell.clock.advance(0.1)
    rotate = cell.submit(CommandAction.ROTATE_FIXTURE, "cmd_rotate_p5")
    assert rotate.ack.status == CommandStatus.COMPLETED
    assert rotate.cell_state == CellState.READY

    cell.clock.advance(0.1)
    # SCAN handler records a fresh sensor frame at the current virtual time.
    scan = cell.submit(CommandAction.SCAN, "cmd_scan_p5")
    assert scan.ack.status == CommandStatus.COMPLETED
    assert scan.cell_state == CellState.READY

    cell.clock.advance(0.1)
    weld = cell.submit(CommandAction.EXECUTE_WELD, "cmd_weld_p5")
    assert weld.ack.status == CommandStatus.COMPLETED
    assert weld.cell_state == CellState.COMPLETE
    assert cell.scan_calls == ["cmd_scan_p5"]
    assert cell.rotate_calls == ["cmd_rotate_p5"]
    assert len(cell.weld_calls) == 1
    assert cell.weld_calls[0].waypoints_executed == len(WAYPOINTS)

    # Structured audit log: strict AuditEvent JSONL, valid and timestamped.
    raw_lines = cell.log_path.read_text(encoding="utf-8").splitlines()
    assert raw_lines
    for raw_line in raw_lines:
        parsed_line = json.loads(raw_line)
        assert parsed_line["timestamp"].endswith("Z")
        assert set(parsed_line.keys()) == {
            "schema_version",
            "event_id",
            "timestamp",
            "event_type",
            "cell_state",
            "fault_code",
            "decision_id",
            "frame_id",
            "message",
            "data_quality",
        }
    events = cell.read_events()
    assert len(events) == len(raw_lines)
    assert [event.event_id for event in events] == [
        f"evt_{index:06d}" for index in range(1, len(events) + 1)
    ]
    # Virtual-clock timestamps are monotonically non-decreasing and UTC.
    assert all(
        earlier.timestamp <= later.timestamp
        for earlier, later in zip(events, events[1:])
    )
    assert all(event.timestamp.tzinfo == timezone.utc for event in events)

    transitions = [
        event for event in events if event.event_type == EVENT_TYPE_STATE_TRANSITION
    ]
    assert [event.cell_state for event in transitions] == [
        CellState.SAFE_IDLE,
        CellState.READY,
        CellState.ROTATING_FIXTURE,
        CellState.READY,
        CellState.SCANNING,
        CellState.READY,
        CellState.EXECUTING,
        CellState.COMPLETE,
    ]
    assert any(
        "SAFE_IDLE -> READY" in event.message for event in transitions
    )
    assert any(
        "EXECUTING -> COMPLETE" in event.message for event in transitions
    )

    verdicts = [
        event
        for event in events
        if event.event_type == EVENT_TYPE_SAFETY_GATE_VERDICT
    ]
    assert [event.decision_id for event in verdicts] == [
        "cmd_rotate_p5",
        "cmd_weld_p5",
    ]
    assert all(event.fault_code == FaultCode.NONE for event in verdicts)
    assert all("allowed" in event.message for event in verdicts)
    assert all(event.cell_state == CellState.READY for event in verdicts)
    assert not [event for event in events if event.event_type == EVENT_TYPE_FAULT]

    # Bridge serialization: reconciled topics and frozen v0.1 schema.
    payloads = cell.bridge.poll_outbound()
    assert list(payloads.keys()) == [
        "/cell/state",
        "/ventek/cell/robot_state",
        "/ventek/cell/fixture_state",
        "/ventek/cell/execution_status",
    ]
    state_payload = json.loads(payloads["/cell/state"])
    Draft7Validator(v01_cell_state_schema).validate(state_payload)
    assert state_payload["seq"] == 1
    assert state_payload["valid"] is True
    assert state_payload["robot"]["robot_state"] == "idle"
    assert state_payload["fixture"]["angle_rad"] == pytest.approx(0.5)
    assert state_payload["last_command"] == {
        "decision_id": "cmd_weld_p5",
        "status": "completed",
        "message": weld.ack.message,
    }
    assert state_payload["safety"]["plc_ok"] is True
    assert state_payload["safety"]["estop_active"] is False
    execution = json.loads(payloads["/ventek/cell/execution_status"])
    assert execution["cell_state"] == "COMPLETE"
    assert execution["active_fault"] == "NONE"
    assert execution["latched_faults"] == []
    assert execution["active_job_id"] == NOMINAL_JOB_ID
    assert {
        name: lock["held"] for name, lock in execution["locks"].items()
    } == {"robot_lock": False, "fixture_lock": False}
    second_payloads = cell.bridge.poll_outbound()
    assert json.loads(second_payloads["/cell/state"])["seq"] == 2

    # Live dashboard rendering from the bridge snapshot.
    snapshot = cell.bridge.dashboard_snapshot()
    assert isinstance(snapshot, DashboardSnapshot)
    assert snapshot.cell_state == CellState.COMPLETE
    assert snapshot.active_fault == FaultCode.NONE
    assert snapshot.plc_ok is True
    assert snapshot.estop_active is False
    text = cell.dashboard.render_text(width=120)
    for fragment in (
        "VENTEK Team 2 Cell Status | /cell/state",
        "COMPLETE",
        "NONE",
        "cmd_weld_p5",
        "completed",
        "robot_lock",
        "fixture_lock",
        "FREE",
        "No active faults",
        "job_phase5_001",
    ):
        assert fragment in text, f"Missing dashboard fragment: {fragment!r}"


def test_estop_fault_capture_manual_reset_and_recovery(
    tmp_path: Path, v01_cell_state_schema: dict[str, Any]
) -> None:
    cell = Phase5Cell(tmp_path)
    cell.coordinator.mark_safe_idle(reason="boot self-check ok", command_id="cmd_boot")
    load = cell.submit(CommandAction.LOAD_JOB, "cmd_load_fault")
    assert load.ack.status == CommandStatus.COMPLETED
    assert cell.fsm.state == CellState.READY

    # Healthy watchdog poll does not create fault audit noise.
    healthy = cell.watchdog.poll_once()
    assert healthy.healthy is True
    assert not [
        event
        for event in cell.read_events()
        if event.event_type == EVENT_TYPE_FAULT
    ]

    # E-stop fault injection immediately trips FAULT via watchdog and is audited.
    cell.clock.advance(0.2)
    cell.plc.inject_estop(True, reason="operator e-stop pressed")
    report = cell.watchdog.poll_once()
    assert report.healthy is False
    assert report.triggered_fault is True
    assert report.fault_code == FaultCode.ESTOP_ACTIVE
    assert cell.fsm.state == CellState.FAULT
    assert cell.fsm.active_fault == FaultCode.ESTOP_ACTIVE

    events = cell.read_events()
    fault_events = [
        event for event in events if event.event_type == EVENT_TYPE_FAULT
    ]
    assert len(fault_events) == 1
    fault_event = fault_events[0]
    assert fault_event.fault_code == FaultCode.ESTOP_ACTIVE
    assert fault_event.cell_state == CellState.FAULT
    assert "Watchdog fault ESTOP_ACTIVE" in fault_event.message
    assert "operator e-stop pressed" in fault_event.message
    fault_transition = [
        event
        for event in events
        if event.event_type == EVENT_TYPE_STATE_TRANSITION
        and event.cell_state == CellState.FAULT
    ]
    assert len(fault_transition) == 1
    assert fault_transition[0].fault_code == FaultCode.ESTOP_ACTIVE

    # Bridge state fails closed with E-stop and validates against frozen v0.1.
    payloads = cell.bridge.poll_outbound()
    state_payload = json.loads(payloads["/cell/state"])
    Draft7Validator(v01_cell_state_schema).validate(state_payload)
    assert state_payload["safety"]["estop_active"] is True
    assert state_payload["safety"]["plc_ok"] is False
    assert any(
        "operator e-stop pressed" in fault
        for fault in state_payload["safety"]["faults"]
    )
    execution = json.loads(payloads["/ventek/cell/execution_status"])
    assert execution["cell_state"] == "FAULT"
    assert execution["active_fault"] == "ESTOP_ACTIVE"
    assert "ESTOP_ACTIVE" in execution["latched_faults"]

    # Dashboard shows the fault clearly.
    text = cell.dashboard.render_text(width=130)
    for fragment in (
        "FAULT",
        "ESTOP_ACTIVE",
        "ACTIVE",
        "operator e-stop pressed",
        "Latched faults",
    ):
        assert fragment in text, f"Missing dashboard fragment: {fragment!r}"

    # Operational commands are rejected while in FAULT and never touch hardware.
    scan_attempt = cell.submit(CommandAction.SCAN, "cmd_scan_in_fault")
    assert scan_attempt.ack.status == CommandStatus.FAILED
    assert scan_attempt.fault_code == FaultCode.ROBOT_NOT_READY
    assert scan_attempt.cell_state == CellState.FAULT
    assert cell.scan_calls == []
    assert cell.weld_calls == []

    # Repeated unhealthy polls while latched do not duplicate fault audit events.
    duplicate_report = cell.watchdog.poll_once()
    assert duplicate_report.healthy is False
    assert duplicate_report.triggered_fault is False
    assert (
        len(
            [
                event
                for event in cell.read_events()
                if event.event_type == EVENT_TYPE_FAULT
            ]
        )
        == 1
    )

    # Clearing E-stop + healthy watchdog poll NEVER auto-resumes.
    history_len = len(cell.fsm.history)
    cell.plc.clear_injections()
    recovered_poll = cell.watchdog.poll_once()
    assert recovered_poll.healthy is True
    assert recovered_poll.cell_state_after == CellState.FAULT
    assert cell.fsm.state == CellState.FAULT
    assert len(cell.fsm.history) == history_len

    # Reset without explicit human confirmation is rejected.
    unconfirmed = cell.submit(
        CommandAction.RESET_FAULT,
        "cmd_reset_unconfirmed_p5",
        human_confirmed=False,
    )
    assert unconfirmed.ack.status == CommandStatus.FAILED
    assert unconfirmed.fault_code == FaultCode.ILLEGAL_TRANSITION
    assert "human_confirmed" in unconfirmed.ack.message
    assert cell.fsm.state == CellState.FAULT

    # Fresh human-confirmed reset succeeds after safety re-verification.
    confirmed = cell.submit(
        CommandAction.RESET_FAULT,
        "cmd_reset_confirmed_p5",
        human_confirmed=True,
    )
    assert confirmed.ack.status == CommandStatus.COMPLETED
    assert confirmed.cell_state == CellState.SAFE_IDLE
    assert cell.fsm.state == CellState.SAFE_IDLE
    assert cell.fsm.active_fault == FaultCode.NONE
    assert cell.fsm.latched_faults == ()

    recovered_payloads = cell.bridge.poll_outbound()
    recovered_state = json.loads(recovered_payloads["/cell/state"])
    Draft7Validator(v01_cell_state_schema).validate(recovered_state)
    assert recovered_state["safety"] == {
        "plc_ok": True,
        "estop_active": False,
        "faults": [],
    }
    recovered_execution = json.loads(
        recovered_payloads["/ventek/cell/execution_status"]
    )
    assert recovered_execution["cell_state"] == "SAFE_IDLE"
    assert recovered_execution["active_fault"] == "NONE"
    assert recovered_execution["latched_faults"] == []
    assert recovered_execution["active_job_id"] is None

    recovered_text = cell.dashboard.render_text(width=120)
    assert "SAFE_IDLE" in recovered_text
    assert "No active faults" in recovered_text

    # Complete audit log remains strictly valid with fault, verdict, transitions.
    final_events = cell.read_events()
    assert any(
        event.event_type == EVENT_TYPE_STATE_TRANSITION
        and "FAULT -> SAFE_IDLE" in event.message
        for event in final_events
    )
    assert any(
        event.event_type == EVENT_TYPE_SAFETY_GATE_VERDICT
        and event.decision_id == "cmd_load_fault"  # no verdict for LOAD_JOB
        for event in final_events
    ) is False
    raw_lines = cell.log_path.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == len(final_events)
    assert [json.loads(line)["event_id"] for line in raw_lines] == [
        f"evt_{index:06d}" for index in range(1, len(final_events) + 1)
    ]


def test_invalid_autonomy_payload_and_safety_fault_do_not_trigger_hardware(
    tmp_path: Path, v01_cell_state_schema: dict[str, Any]
) -> None:
    cell = Phase5Cell(tmp_path)
    cell.coordinator.mark_safe_idle(reason="boot self-check ok", command_id="cmd_boot")
    assert (
        cell.submit(CommandAction.LOAD_JOB, "cmd_load_reject").ack.status
        == CommandStatus.COMPLETED
    )

    # Invalid JSON and schema-invalid AI command payloads fail closed.
    bad_json = cell.bridge.handle_autonomy_command("{not json")
    assert bad_json.ack.status == CommandStatus.FAILED
    assert bad_json.fault_code == FaultCode.SCHEMA_VALIDATION_ERROR
    assert cell.fsm.state == CellState.READY

    ai_bad = cell.bridge.handle_autonomy_command(
        cell.make_command(
            CommandAction.EXECUTE_WELD,
            "cmd_ai_unvalidated_p5",
            source="ai_planner",
            metadata={"note": "unvalidated suggestion"},
        ).model_dump_json()
    )
    assert ai_bad.ack.status == CommandStatus.FAILED
    assert ai_bad.fault_code == FaultCode.SCHEMA_VALIDATION_ERROR
    assert cell.weld_calls == []
    assert cell.fsm.state == CellState.READY

    # Safety gate verdict rejection is audited even though no state transition occurs.
    events = cell.read_events()
    rejected_verdicts = [
        event
        for event in events
        if event.event_type == EVENT_TYPE_SAFETY_GATE_VERDICT
        and event.decision_id == "cmd_ai_unvalidated_p5"
    ]
    assert len(rejected_verdicts) == 1
    assert rejected_verdicts[0].fault_code == FaultCode.SCHEMA_VALIDATION_ERROR
    assert "rejected" in rejected_verdicts[0].message
    assert rejected_verdicts[0].cell_state == CellState.READY

    # Guard opening trips the cell via watchdog, updates bridge and dashboard.
    cell.plc.inject_guard_open(True, reason="guard ajar")
    report = cell.watchdog.poll_once()
    assert report.healthy is False
    assert report.fault_code == FaultCode.PLC_SAFETY_FAULT
    assert cell.fsm.state == CellState.FAULT

    payloads = cell.bridge.poll_outbound()
    state_payload = json.loads(payloads["/cell/state"])
    Draft7Validator(v01_cell_state_schema).validate(state_payload)
    assert state_payload["safety"]["plc_ok"] is False
    assert state_payload["safety"]["estop_active"] is False
    assert any("guard ajar" in fault for fault in state_payload["safety"]["faults"])
    execution = json.loads(payloads["/ventek/cell/execution_status"])
    assert execution["cell_state"] == "FAULT"
    assert execution["active_fault"] == "PLC_SAFETY_FAULT"
    text = cell.dashboard.render_text(width=120)
    assert "FAULT" in text
    assert "NOT OK" in text
    assert "guard ajar" in text


# Minimal fake rclpy bindings to validate the thin node wrapper in the E2E stack.


class _FakeString:
    def __init__(self, data: str = "") -> None:
        self.data = data


class _FakePublisher:
    def __init__(self, topic: str) -> None:
        self.topic = topic
        self.messages: list[_FakeString] = []

    def publish(self, message: _FakeString) -> None:
        self.messages.append(message)


class _FakeNode:
    def __init__(self, name: str) -> None:
        self.name = name
        self.publishers: dict[str, _FakePublisher] = {}
        self.subscriptions: dict[str, Any] = {}
        self.timer: Any = None
        self.destroyed = False

    def create_publisher(self, _msg_type: Any, topic: str, _qos: Any) -> _FakePublisher:
        publisher = _FakePublisher(topic)
        self.publishers[topic] = publisher
        return publisher

    def create_subscription(
        self, _msg_type: Any, topic: str, callback: Any, _qos: Any
    ) -> Any:
        self.subscriptions[topic] = callback
        return callback

    def create_timer(self, period_s: float, callback: Any) -> Any:
        self.timer = (period_s, callback)
        return self.timer

    def destroy_node(self) -> None:
        self.destroyed = True


class _FakeRclpy:
    def spin(self, _node: Any) -> None:
        return None

    def spin_once(self, _node: Any, timeout_sec: Optional[float] = None) -> None:
        return None


class _FakeQoS:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _FakeReliability:
    RELIABLE = "reliable"
    BEST_EFFORT = "best_effort"


class _FakeHistory:
    KEEP_LAST = "keep_last"


def test_ros_node_wrapper_end_to_end_with_logger_bridge_and_dashboard(
    tmp_path: Path, v01_cell_state_schema: dict[str, Any]
) -> None:
    cell = Phase5Cell(tmp_path)
    cell.coordinator.mark_safe_idle(reason="boot self-check ok", command_id="cmd_boot")
    bindings = Ros2Bindings(
        rclpy=_FakeRclpy(),
        Node=_FakeNode,
        String=_FakeString,
        QoSProfile=_FakeQoS,
        ReliabilityPolicy=_FakeReliability,
        HistoryPolicy=_FakeHistory,
    )
    with RclpyCellNode(cell.bridge, node_name="phase5_e2e", bindings=bindings) as node:
        raw_node = node.node
        assert isinstance(raw_node, _FakeNode)
        assert raw_node.name == "phase5_e2e"
        assert raw_node.timer is not None
        assert raw_node.timer[0] == pytest.approx(0.1)

        load = cell.make_command(CommandAction.LOAD_JOB, "cmd_ros_load_p5")
        raw_node.subscriptions["/ventek/autonomy/command"](
            _FakeString(data=load.model_dump_json())
        )
        assert node.last_command_result is not None
        assert node.last_command_result.ack.status == CommandStatus.COMPLETED
        assert cell.fsm.state == CellState.READY

        raw_node.subscriptions["/ventek/planning/trajectory"](
            _FakeString(data='{"waypoints": [{"t": 0.0}]}')
        )
        inbound = cell.bridge.latest_inbound("planning_trajectory")
        assert inbound is not None
        assert inbound.team == "team6"
        assert inbound.payload == {"waypoints": [{"t": 0.0}]}

        # Timer publishes the canonical state on every reconciled topic.
        raw_node.timer[1]()
        for publisher in raw_node.publishers.values():
            assert len(publisher.messages) == 1
        state_payload = json.loads(
            raw_node.publishers["/cell/state"].messages[0].data
        )
        Draft7Validator(v01_cell_state_schema).validate(state_payload)
        execution = json.loads(
            raw_node.publishers["/ventek/cell/execution_status"].messages[0].data
        )
        assert execution["cell_state"] == "READY"

        dashboard_text = cell.dashboard.render_text(width=120)
        assert "READY" in dashboard_text
        assert "cmd_ros_load_p5" in dashboard_text

        # State transitions and gate verdicts from ROS bridge submissions are audited.
        events = cell.read_events()
        assert any(
            event.event_type == EVENT_TYPE_STATE_TRANSITION
            and event.decision_id == "cmd_ros_load_p5"
            for event in events
        )
    assert raw_node.destroyed is True
