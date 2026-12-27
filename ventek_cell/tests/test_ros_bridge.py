"""Phase 5 ROS bridge tests (offline, dependency-guarded, simulation-first)."""

from __future__ import annotations

import importlib
import importlib.util
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

import pytest
import yaml  # type: ignore[import-untyped]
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
from ventek_cell.observability import DashboardSnapshot
from ventek_cell.ros_node import (
    AUTONOMY_COMMAND_CHANNEL,
    CHANNEL_BY_INBOUND_TOPIC,
    DEFAULT_EMERGENCY_STOP_SERVICE,
    DEFAULT_EXECUTE_WELD_SERVICE,
    DEFAULT_EXECUTION_STATUS_TOPIC,
    DEFAULT_FIXTURE_STATE_TOPIC,
    DEFAULT_MOVE_FIXTURE_SERVICE,
    DEFAULT_ROBOT_STATE_TOPIC,
    DEFAULT_STATE_TOPIC,
    INBOUND_TOPIC_BY_CHANNEL,
    TEAM2_SERVICE_NAMES,
    TEAM_BY_CHANNEL,
    TELEMETRY_TOPIC_BY_CHANNEL,
    BridgeConfig,
    BridgeError,
    BridgeSnapshotError,
    CellBridge,
    InboundMessage,
    RclpyCellNode,
    Ros2Bindings,
    Ros2UnavailableError,
    UnknownTopicError,
    create_ros_node,
)
from ventek_cell.schemas import (
    CellCommand,
    CellState,
    CellStateMessage,
    CommandAction,
    CommandStatus,
    DataQuality,
    DataQualityReport,
    FaultCode,
    PayloadTimestamps,
    ProcessStatePayload,
    RobotOperationalState,
    SensorFrame,
    TrajectoryValidation,
    TrajectoryWaypoint,
    ValidationStatus,
    WaypointPhase,
)

UTC_ORIGIN = datetime(2026, 10, 25, 17, 0, 0, tzinfo=timezone.utc)
NOMINAL_QUAT: tuple[float, float, float, float] = (0.0, 0.7071, 0.0, 0.7071)
NOMINAL_TRAJ_REF = "traj_bridge_001"
NOMINAL_JOB_ID = "job_bridge_001"


class VirtualClock:
    def __init__(self, start: datetime = UTC_ORIGIN) -> None:
        self._now = start
        self.slept_s = 0.0

    def now(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> datetime:
        self._now = self._now + timedelta(seconds=seconds)
        return self._now

    def sleep(self, seconds: float) -> None:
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
        data_quality=DataQualityReport(quality=quality, reasons=reasons),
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
) -> CellCommand:
    if action == CommandAction.LOAD_JOB and job_id is None:
        job_id = NOMINAL_JOB_ID
    if action == CommandAction.ROTATE_FIXTURE and target_fixture_angle_rad is None:
        target_fixture_angle_rad = 0.5
    if action == CommandAction.EXECUTE_WELD and trajectory_ref is None:
        trajectory_ref = NOMINAL_TRAJ_REF
    return CellCommand(
        decision_id=decision_id,
        seq=seq,
        action=action,
        frame_id="robot_base",
        timestamps=_make_timestamps(now),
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


NOMINAL_WAYPOINTS = _make_nominal_waypoints()


def _make_passing_validation() -> TrajectoryValidation:
    return TrajectoryValidation(
        ik=ValidationStatus.PASS,
        joint_limits=ValidationStatus.PASS,
        singularity=ValidationStatus.PASS,
        collision=ValidationStatus.PASS,
        velocity_acceleration=ValidationStatus.PASS,
        torque=ValidationStatus.PASS,
    )


class BridgeHarness:
    """Deterministic cell harness for offline bridge tests."""

    def __init__(self, *, record_frame: bool = True) -> None:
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
        if record_frame:
            assert self.record_sensor_frame().quality == DataQuality.OK

        self.gate = SafetyGate(
            robot=self.robot,
            fixture=self.fixture,
            plc=self.plc,
            sensors=self.sensors,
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

    def _monotonic(self) -> float:
        return (self.clock.now() - UTC_ORIGIN).total_seconds()

    def record_sensor_frame(self) -> DataQualityReport:
        self.seq += 1
        return self.sensors.record_frame(
            _make_sensor_frame("seam_cam", self.seq, self.clock.now())
        )

    def make_command(
        self, action: CommandAction, decision_id: str, **kwargs: Any
    ) -> CellCommand:
        self.cmd_seq += 1
        return _make_command(
            action,
            decision_id,
            self.clock.now(),
            seq=self.cmd_seq,
            **kwargs,
        )

    def mark_safe_idle(self) -> None:
        self.coordinator.mark_safe_idle(
            reason="boot self-check ok", command_id="cmd_boot"
        )

    def make_ready(self) -> None:
        self.mark_safe_idle()
        result = self.coordinator.submit_command(
            self.make_command(CommandAction.LOAD_JOB, "cmd_load_1")
        )
        assert result.ack.status == CommandStatus.COMPLETED
        assert self.coordinator.current_state == CellState.READY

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
        assert command.trajectory_ref is not None
        result = self.robot.execute_trajectory(
            command.trajectory_ref,
            NOMINAL_WAYPOINTS,
            timeout_s=command.timeout_s,
        )
        self.weld_calls.append(result)

    def build_bridge(
        self,
        *,
        config: Optional[BridgeConfig] = None,
        clock: Optional[Callable[[], datetime]] = None,
        **kwargs: Any,
    ) -> CellBridge:
        return CellBridge(
            coordinator=self.coordinator,
            state_machine=self.fsm,
            robot=self.robot,
            fixture=self.fixture,
            plc=self.plc,
            sensors=self.sensors,
            config=config,
            clock=self.clock.now if clock is None else clock,
            **kwargs,
        )


# ---------------------------------------------------------------------------
# 1. Contract reconciliation with ros2_topics.yaml and cell_config.yaml
# ---------------------------------------------------------------------------


class TestTopicContractReconciliation:
    def test_default_topics_match_constants(self) -> None:
        assert DEFAULT_STATE_TOPIC == "/cell/state"
        assert DEFAULT_ROBOT_STATE_TOPIC == "/ventek/cell/robot_state"
        assert DEFAULT_FIXTURE_STATE_TOPIC == "/ventek/cell/fixture_state"
        assert DEFAULT_EXECUTION_STATUS_TOPIC == "/ventek/cell/execution_status"

    def test_inbound_topics_and_teams_match_ros2_topics_yaml(
        self, repo_root: Path
    ) -> None:
        path = repo_root / "ventek_autonomous_welding/config/ros2_topics.yaml"
        topics = yaml.safe_load(path.read_text(encoding="utf-8"))["topics"]
        expected_channels = {
            "autonomy_command",
            "planning_trajectory",
            "planning_torch_poses",
            "planning_weld_sequence",
            "control_corrected_path",
            "control_adjusted_params",
            "vision_point_cloud",
            "vision_weld_joints",
            "vision_segmentation",
            "sensors_welding_signal",
            "analytics_quality_score",
            "analytics_anomaly_alert",
        }
        assert set(INBOUND_TOPIC_BY_CHANNEL) == expected_channels
        assert set(TEAM_BY_CHANNEL) == expected_channels
        for channel, topic in INBOUND_TOPIC_BY_CHANNEL.items():
            entry = topics[channel]
            assert entry["name"] == topic
            assert str(entry["publisher"]).startswith(TEAM_BY_CHANNEL[channel])
        assert CHANNEL_BY_INBOUND_TOPIC == {
            topic: channel for channel, topic in INBOUND_TOPIC_BY_CHANNEL.items()
        }
        assert AUTONOMY_COMMAND_CHANNEL not in TELEMETRY_TOPIC_BY_CHANNEL
        assert len(TELEMETRY_TOPIC_BY_CHANNEL) == len(expected_channels) - 1

    def test_outbound_topics_match_ros2_topics_yaml_and_cell_config(
        self, repo_root: Path, cell_config: dict[str, Any]
    ) -> None:
        path = repo_root / "ventek_autonomous_welding/config/ros2_topics.yaml"
        topics = yaml.safe_load(path.read_text(encoding="utf-8"))["topics"]
        assert topics["cell_robot_state"]["name"] == DEFAULT_ROBOT_STATE_TOPIC
        assert topics["cell_fixture_state"]["name"] == DEFAULT_FIXTURE_STATE_TOPIC
        assert topics["cell_execution_status"]["name"] == (
            DEFAULT_EXECUTION_STATUS_TOPIC
        )
        assert topics["cell_robot_state"]["publisher"].startswith("team2")
        assert topics["cell_fixture_state"]["publisher"].startswith("team2")
        assert topics["cell_execution_status"]["publisher"].startswith("team2")
        assert cell_config["ros_bridge"]["state_topic"] == DEFAULT_STATE_TOPIC
        config = BridgeConfig.from_cell_config(cell_config)
        assert config.state_topic == DEFAULT_STATE_TOPIC
        assert config.publish_rate_hz == cell_config["ros_bridge"]["publish_rate_hz"]
        assert config.use_sim_time is cell_config["ros_bridge"]["use_sim_time"]
        assert config.frame_id == cell_config["frames"]["default_state_frame"]
        outbound = {
            config.state_topic,
            config.robot_state_topic,
            config.fixture_state_topic,
            config.execution_status_topic,
        }
        assert outbound.isdisjoint(set(CHANNEL_BY_INBOUND_TOPIC))

    def test_team2_service_constants_match_ros2_topics_yaml(
        self, repo_root: Path
    ) -> None:
        path = repo_root / "ventek_autonomous_welding/config/ros2_topics.yaml"
        services = yaml.safe_load(path.read_text(encoding="utf-8"))["services"]
        expected = {
            key: entry["name"]
            for key, entry in services.items()
            if str(entry["server"]).startswith("team2")
        }
        assert expected == {
            "execute_weld": DEFAULT_EXECUTE_WELD_SERVICE,
            "move_fixture": DEFAULT_MOVE_FIXTURE_SERVICE,
            "emergency_stop": DEFAULT_EMERGENCY_STOP_SERVICE,
        }
        assert dict(TEAM2_SERVICE_NAMES) == expected


# ---------------------------------------------------------------------------
# 2. BridgeConfig validation
# ---------------------------------------------------------------------------


class TestBridgeConfig:
    def test_defaults(self) -> None:
        config = BridgeConfig()
        assert config.state_topic == "/cell/state"
        assert config.robot_state_topic == "/ventek/cell/robot_state"
        assert config.fixture_state_topic == "/ventek/cell/fixture_state"
        assert config.execution_status_topic == "/ventek/cell/execution_status"
        assert config.publish_rate_hz == 10.0
        assert config.use_sim_time is True
        assert config.frame_id == "robot_base"

    def test_from_cell_config_validation(self) -> None:
        with pytest.raises(TypeError):
            BridgeConfig.from_cell_config([])  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            BridgeConfig.from_cell_config({"ros_bridge": []})
        with pytest.raises(ValueError):
            BridgeConfig.from_cell_config({"frames": []})

    def test_from_cell_config_missing_sections(self) -> None:
        config = BridgeConfig.from_cell_config({})
        assert config == BridgeConfig()

    @pytest.mark.parametrize(
        "topic", ["", "cell/state", "/bad topic", "/has\ttab"]
    )
    def test_invalid_topic_names_rejected(self, topic: str) -> None:
        with pytest.raises(ValueError):
            BridgeConfig(state_topic=topic)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"robot_state_topic": "/cell/state"},
            {"fixture_state_topic": "/ventek/cell/robot_state"},
            {"execution_status_topic": "/ventek/cell/fixture_state"},
        ],
    )
    def test_duplicate_outbound_topics_rejected(
        self, overrides: dict[str, str]
    ) -> None:
        with pytest.raises(ValueError):
            BridgeConfig(**overrides)  # type: ignore[arg-type]

    def test_outbound_inbound_topic_collision_rejected(self) -> None:
        with pytest.raises(ValueError):
            BridgeConfig(robot_state_topic="/ventek/autonomy/command")
        with pytest.raises(ValueError):
            BridgeConfig(state_topic="/ventek/vision/point_cloud")

    @pytest.mark.parametrize("rate", [0.0, -1.0, True, float("inf")])
    def test_invalid_publish_rate_rejected(self, rate: Any) -> None:
        with pytest.raises(ValueError):
            BridgeConfig(publish_rate_hz=rate)

    def test_use_sim_time_must_be_bool(self) -> None:
        with pytest.raises(ValueError):
            BridgeConfig(use_sim_time="yes")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            BridgeConfig(use_sim_time=1)  # type: ignore[arg-type]

    def test_blank_frame_id_rejected(self) -> None:
        with pytest.raises(ValueError):
            BridgeConfig(frame_id="  ")


# ---------------------------------------------------------------------------
# 3. CellBridge construction and state snapshot building
# ---------------------------------------------------------------------------


class TestCellBridgeConstruction:
    def test_initial_properties(self) -> None:
        h = BridgeHarness()
        bridge = h.build_bridge()
        assert bridge.config == BridgeConfig()
        assert bridge.state_machine is h.fsm
        assert bridge.seq == 0
        assert bridge.last_ack is None
        assert bridge.last_message is None
        assert bridge.latest_inbound("planning_trajectory") is None

    def test_constructor_validation_errors(self) -> None:
        h = BridgeHarness()
        base: dict[str, Any] = {
            "coordinator": h.coordinator,
            "robot": h.robot,
            "fixture": h.fixture,
            "plc": h.plc,
            "sensors": h.sensors,
            "clock": h.clock.now,
        }
        with pytest.raises(TypeError):
            CellBridge(**{**base, "coordinator": "bad"})  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            CellBridge(**{**base, "state_machine": "bad"})  # type: ignore[arg-type]
        other_fsm = CellStateMachine(clock=h.clock.now)
        with pytest.raises(ValueError):
            CellBridge(**base, state_machine=other_fsm)
        with pytest.raises(TypeError):
            CellBridge(**{**base, "robot": "bad"})  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            CellBridge(**{**base, "fixture": "bad"})  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            CellBridge(**{**base, "plc": "bad"})  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            CellBridge(**{**base, "sensors": "bad"})  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            CellBridge(**{**base, "config": "bad"})  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            CellBridge(**{**base, "clock": 42})  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            CellBridge(**base, process_provider=42)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            CellBridge(**base, default_ack="bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            CellBridge(**{**base, "clock": lambda: datetime(2026, 1, 1)})

    def test_state_machine_defaults_to_coordinator_fsm(self) -> None:
        h = BridgeHarness()
        bridge = CellBridge(
            coordinator=h.coordinator,
            robot=h.robot,
            fixture=h.fixture,
            plc=h.plc,
            clock=h.clock.now,
        )
        assert bridge.state_machine is h.coordinator.state_machine


class TestCellBridgeStateMessage:
    def test_nominal_initial_message_and_v01_projection(
        self, v01_cell_state_schema: dict[str, Any]
    ) -> None:
        h = BridgeHarness()
        bridge = h.build_bridge()
        message = bridge.build_state_message()
        assert isinstance(message, CellStateMessage)
        assert message.timestamp == h.clock.now()
        assert message.seq == 1
        assert message.frame_id == "robot_base"
        assert message.valid is True
        assert message.cell_state == CellState.INITIALIZING
        assert message.data_quality.quality == DataQuality.OK
        assert message.robot.robot_state == RobotOperationalState.IDLE
        assert message.fixture.state.value == "locked"
        assert message.fixture.angle_rad == pytest.approx(0.0)
        assert message.clamps.state.value == "locked"
        assert message.process.welding_active is False
        assert message.safety.plc_ok is True
        assert message.safety.estop_active is False
        assert message.safety.faults == ()
        assert message.safety.fault_codes == ()
        assert message.last_command.decision_id == "none"
        assert message.last_command.status == CommandStatus.ACCEPTED
        assert message.last_command.message == "no command received"
        assert message.active_fault == FaultCode.NONE
        assert bridge.last_message == message
        assert bridge.seq == 1

        second = bridge.build_state_message()
        assert second.seq == 2
        assert bridge.seq == 2
        v01 = message.to_v01_cell_state_dict()
        Draft7Validator(v01_cell_state_schema).validate(v01)
        assert set(v01.keys()) == set(
            v01_cell_state_schema["required"]
        )

    def test_custom_default_ack_is_used_until_command(self) -> None:
        from ventek_cell.schemas import CommandAck

        h = BridgeHarness()
        ack = CommandAck(
            decision_id="initial_ack",
            status=CommandStatus.IN_PROGRESS,
            message="awaiting command",
        )
        bridge = h.build_bridge(default_ack=ack)
        assert bridge.build_state_message().last_command == ack

    def test_fsm_state_to_robot_and_process_mapping(self) -> None:
        h = BridgeHarness()
        h.make_ready()
        bridge = h.build_bridge()

        assert h.fsm.state == CellState.READY
        ready_msg = bridge.build_state_message()
        assert ready_msg.cell_state == CellState.READY
        assert ready_msg.robot.robot_state == RobotOperationalState.IDLE
        assert ready_msg.process.welding_active is False

        h.fsm.transition_to(CellState.SCANNING, reason="scanning part")
        scan_msg = bridge.build_state_message()
        assert scan_msg.cell_state == CellState.SCANNING
        assert scan_msg.robot.robot_state == RobotOperationalState.MOVING
        assert scan_msg.process.welding_active is False

        h.fsm.transition_to(CellState.READY, reason="scan done")
        h.fsm.transition_to(CellState.ROTATING_FIXTURE, reason="rotating")
        rotate_msg = bridge.build_state_message()
        assert rotate_msg.cell_state == CellState.ROTATING_FIXTURE
        assert rotate_msg.robot.robot_state == RobotOperationalState.MOVING

        h.fsm.transition_to(CellState.READY, reason="rotation done")
        h.fsm.transition_to(CellState.EXECUTING, reason="welding")
        weld_msg = bridge.build_state_message()
        assert weld_msg.cell_state == CellState.EXECUTING
        assert weld_msg.robot.robot_state == RobotOperationalState.WELDING
        assert weld_msg.process.welding_active is True

        h.fsm.transition_to(CellState.PAUSED, reason="operator paused")
        paused_msg = bridge.build_state_message()
        assert paused_msg.cell_state == CellState.PAUSED
        assert paused_msg.robot.robot_state == RobotOperationalState.PAUSED
        assert paused_msg.process.welding_active is False

        h.fsm.enter_fault(FaultCode.COLLISION_DETECTED, reason="collision simulated")
        fault_msg = bridge.build_state_message()
        assert fault_msg.cell_state == CellState.FAULT
        assert fault_msg.robot.robot_state == RobotOperationalState.FAULT
        assert fault_msg.active_fault == FaultCode.COLLISION_DETECTED
        assert FaultCode.COLLISION_DETECTED in fault_msg.safety.fault_codes
        assert "COLLISION_DETECTED" in fault_msg.safety.faults

    def test_robot_adapter_fault_overrides_robot_operational_state(self) -> None:
        h = BridgeHarness()
        h.make_ready()
        bridge = h.build_bridge()
        h.robot.inject_fault(FaultCode.ROBOT_NOT_READY, reason="robot fault")
        message = bridge.build_state_message()
        assert message.cell_state == CellState.READY
        assert message.robot.robot_state == RobotOperationalState.FAULT
        assert message.valid is True

    def test_custom_process_provider_and_errors(self) -> None:
        h = BridgeHarness()
        h.make_ready()
        process = ProcessStatePayload(
            welding_active=True,
            current_A=180.0,
            voltage_V=22.5,
            travel_speed_m_s=0.01,
        )
        bridge = h.build_bridge(process_provider=lambda: process)
        message = bridge.build_state_message()
        assert message.process == process

        def broken() -> ProcessStatePayload:
            raise RuntimeError("weld telemetry offline")

        broken_bridge = h.build_bridge(process_provider=broken)
        with pytest.raises(BridgeSnapshotError, match="weld telemetry offline"):
            broken_bridge.build_state_message()

        wrong_bridge = h.build_bridge(
            process_provider=lambda: {"welding_active": True}  # type: ignore[arg-type,return-value]
        )
        with pytest.raises(BridgeSnapshotError, match="invalid type"):
            wrong_bridge.build_state_message()

    def test_plc_estop_forces_fail_closed_fault_state(
        self, v01_cell_state_schema: dict[str, Any]
    ) -> None:
        h = BridgeHarness()
        h.make_ready()
        bridge = h.build_bridge()
        h.plc.inject_estop(True, reason="operator e-stop")
        message = bridge.build_state_message()
        assert h.fsm.state == CellState.READY
        assert message.cell_state == CellState.FAULT
        assert message.active_fault == FaultCode.ESTOP_ACTIVE
        assert message.safety.estop_active is True
        assert message.safety.plc_ok is False
        assert "operator e-stop" in message.safety.faults
        assert FaultCode.ESTOP_ACTIVE in message.safety.fault_codes
        Draft7Validator(v01_cell_state_schema).validate(
            message.to_v01_cell_state_dict()
        )

    def test_plc_guard_fault_forces_fail_closed_fault_state(self) -> None:
        h = BridgeHarness()
        h.make_ready()
        bridge = h.build_bridge()
        h.plc.inject_guard_open(True, reason="guard door opened")
        message = bridge.build_state_message()
        assert message.cell_state == CellState.FAULT
        assert message.active_fault == FaultCode.PLC_SAFETY_FAULT
        assert message.safety.plc_ok is False
        assert message.safety.estop_active is False
        assert FaultCode.PLC_SAFETY_FAULT in message.safety.fault_codes
        assert "guard door opened" in message.safety.faults

    def test_plc_read_failure_raises_snapshot_error(self) -> None:
        h = BridgeHarness()
        bridge = h.build_bridge()
        h.plc.inject_timeout(True, reason="plc bus timeout")
        with pytest.raises(BridgeSnapshotError, match="plc bus timeout"):
            bridge.build_state_message()
        assert bridge.seq == 0
        assert bridge.last_message is None

    def test_sensor_invalid_marks_message_invalid(self) -> None:
        h = BridgeHarness()
        h.make_ready()
        bridge = h.build_bridge()
        h.sensors.inject_invalid("seam_cam", reason="camera frame corrupt")
        message = bridge.build_state_message()
        assert message.valid is False
        assert message.data_quality.quality == DataQuality.INVALID
        assert any("camera frame corrupt" in reason for reason in message.data_quality.reasons)

    def test_sensor_stale_marks_message_degraded_but_valid(self) -> None:
        h = BridgeHarness()
        h.make_ready()
        bridge = h.build_bridge()
        h.sensors.inject_stale("seam_cam", reason="camera frame stale")
        message = bridge.build_state_message()
        assert message.valid is True
        assert message.data_quality.quality == DataQuality.DEGRADED
        assert message.data_quality.is_stale is True

    def test_no_sensor_frames_marks_message_invalid(self) -> None:
        h = BridgeHarness(record_frame=False)
        bridge = h.build_bridge()
        message = bridge.build_state_message()
        assert message.valid is False
        assert message.data_quality.quality == DataQuality.INVALID

    def test_without_sensors_defaults_to_ok_quality(self) -> None:
        h = BridgeHarness(record_frame=False)
        bridge = CellBridge(
            coordinator=h.coordinator,
            robot=h.robot,
            fixture=h.fixture,
            plc=h.plc,
            sensors=None,
            clock=h.clock.now,
        )
        message = bridge.build_state_message()
        assert message.valid is True
        assert message.data_quality.quality == DataQuality.OK

    def test_fault_fsm_without_safety_fault_uses_unknown_fault_fallback(
        self,
    ) -> None:
        h = BridgeHarness()
        h.make_ready()
        bridge = h.build_bridge()
        # Directly mutate the FSM into FAULT with a real fault code, then build.
        h.fsm.enter_fault(FaultCode.UNKNOWN_FAULT, reason="unclassified fault")
        message = bridge.build_state_message()
        assert message.cell_state == CellState.FAULT
        assert message.active_fault == FaultCode.UNKNOWN_FAULT
        assert message.valid is True

    def test_estop_while_already_faulted_preserves_fsm_active_fault(self) -> None:
        h = BridgeHarness()
        h.make_ready()
        bridge = h.build_bridge()
        h.fsm.enter_fault(FaultCode.COLLISION_DETECTED, reason="collision")
        h.plc.inject_estop(True, reason="operator e-stop")
        message = bridge.build_state_message()
        assert message.cell_state == CellState.FAULT
        assert message.active_fault == FaultCode.COLLISION_DETECTED
        assert message.safety.estop_active is True
        assert FaultCode.ESTOP_ACTIVE in message.safety.fault_codes
        assert FaultCode.COLLISION_DETECTED in message.safety.fault_codes
        # No duplicate fault strings/codes.
        assert len(set(message.safety.faults)) == len(message.safety.faults)
        assert len(set(message.safety.fault_codes)) == len(message.safety.fault_codes)

    def test_submit_command_tracks_last_ack_until_next_build(self) -> None:
        h = BridgeHarness()
        bridge = h.build_bridge()
        with pytest.raises(TypeError):
            bridge.submit_command("bad")  # type: ignore[arg-type]
        h.mark_safe_idle()
        load = h.make_command(CommandAction.LOAD_JOB, "cmd_bridge_load")
        result = bridge.submit_command(load)
        assert result.ack.status == CommandStatus.COMPLETED
        assert bridge.last_ack == result.ack
        message = bridge.build_state_message()
        assert message.last_command == result.ack
        assert message.cell_state == CellState.READY

    def test_clock_invalid_at_build_raises(self) -> None:
        h = BridgeHarness()
        with pytest.raises(ValueError):
            h.build_bridge(clock=lambda: datetime(2026, 1, 1))
        value: list[datetime] = [UTC_ORIGIN]
        bridge = h.build_bridge(clock=lambda: value[0])
        assert bridge.build_state_message().seq == 1
        value[0] = datetime(2026, 1, 1)
        with pytest.raises(ValueError):
            bridge.build_state_message()


# ---------------------------------------------------------------------------
# 4. Outbound serialization and dashboard snapshot
# ---------------------------------------------------------------------------


class TestCellBridgeOutputs:
    def test_poll_outbound_serializes_reconciled_topics(
        self, v01_cell_state_schema: dict[str, Any]
    ) -> None:
        h = BridgeHarness()
        h.make_ready()
        bridge = h.build_bridge()
        payloads = bridge.poll_outbound()
        assert list(payloads.keys()) == [
            "/cell/state",
            "/ventek/cell/robot_state",
            "/ventek/cell/fixture_state",
            "/ventek/cell/execution_status",
        ]
        decoded = {topic: json.loads(raw) for topic, raw in payloads.items()}
        state_payload = decoded["/cell/state"]
        Draft7Validator(v01_cell_state_schema).validate(state_payload)
        assert decoded["/ventek/cell/robot_state"] == state_payload["robot"]
        fixture_payload = decoded["/ventek/cell/fixture_state"]
        assert fixture_payload == {
            "fixture": state_payload["fixture"],
            "clamps": state_payload["clamps"],
            "plc": state_payload["safety"],
        }
        execution = decoded["/ventek/cell/execution_status"]
        assert execution["schema_version"] == "0.1"
        assert execution["timestamp"] == state_payload["timestamp"]
        assert execution["seq"] == state_payload["seq"] == 1
        assert execution["cell_state"] == "READY"
        assert execution["valid"] is True
        assert execution["data_quality"] == "OK"
        assert execution["active_fault"] == "NONE"
        assert execution["latched_faults"] == []
        assert execution["active_job_id"] == NOMINAL_JOB_ID
        assert execution["last_command"] == state_payload["last_command"]
        assert execution["locks"] == {
            name: {
                "held": status.held,
                "owner_command_id": status.owner_command_id,
                "operation": status.operation,
            }
            for name, status in h.coordinator.locks_snapshot().items()
        }
        assert "robot_lock" in execution["locks"]
        assert "fixture_lock" in execution["locks"]

    def test_custom_bridge_config_topics_used_in_poll_outbound(self) -> None:
        h = BridgeHarness()
        bridge = h.build_bridge(
            config=BridgeConfig(
                state_topic="/custom/cell/state",
                robot_state_topic="/custom/cell/robot",
                fixture_state_topic="/custom/cell/fixture",
                execution_status_topic="/custom/cell/execution",
                publish_rate_hz=25.0,
                frame_id="custom_frame",
            )
        )
        payloads = bridge.poll_outbound()
        assert list(payloads.keys()) == [
            "/custom/cell/state",
            "/custom/cell/robot",
            "/custom/cell/fixture",
            "/custom/cell/execution",
        ]
        assert json.loads(payloads["/custom/cell/state"])["frame_id"] == "custom_frame"

    def test_dashboard_snapshot_from_bridge(self) -> None:
        h = BridgeHarness()
        h.make_ready()
        bridge = h.build_bridge()
        scan = bridge.submit_command(h.make_command(CommandAction.SCAN, "cmd_snap"))
        assert scan.ack.status == CommandStatus.COMPLETED
        snapshot = bridge.dashboard_snapshot()
        assert isinstance(snapshot, DashboardSnapshot)
        assert snapshot.cell_state == CellState.READY
        assert snapshot.seq == 1
        assert snapshot.plc_ok is True
        assert snapshot.estop_active is False
        assert snapshot.active_job_id == NOMINAL_JOB_ID
        assert snapshot.last_command.decision_id == "cmd_snap"
        assert snapshot.last_command.status == CommandStatus.COMPLETED
        assert {lock.name for lock in snapshot.locks} == set(
            h.coordinator.locks_snapshot()
        )

    def test_dashboard_snapshot_reflects_estop_and_latched_faults(self) -> None:
        h = BridgeHarness()
        h.make_ready()
        bridge = h.build_bridge()
        h.plc.inject_estop(True, reason="operator e-stop")
        h.fsm.enter_fault(FaultCode.ESTOP_ACTIVE, reason="operator e-stop")
        snapshot = bridge.dashboard_snapshot()
        assert snapshot.cell_state == CellState.FAULT
        assert snapshot.estop_active is True
        assert snapshot.plc_ok is False
        assert snapshot.active_fault == FaultCode.ESTOP_ACTIVE
        assert FaultCode.ESTOP_ACTIVE in snapshot.latched_faults
        assert any("operator e-stop" in fault for fault in snapshot.safety_faults)


# ---------------------------------------------------------------------------
# 5. Inbound autonomy commands and telemetry routing
# ---------------------------------------------------------------------------


class TestInboundAutonomyCommands:
    def test_valid_command_json_and_mapping_submission(self) -> None:
        h = BridgeHarness()
        h.mark_safe_idle()
        bridge = h.build_bridge()
        command = h.make_command(CommandAction.LOAD_JOB, "cmd_ai_load")
        result = bridge.handle_autonomy_command(command.model_dump_json())
        assert result.ack.status == CommandStatus.COMPLETED
        assert result.cell_state == CellState.READY
        assert bridge.last_ack == result.ack
        assert h.fsm.state == CellState.READY

        scan = h.make_command(CommandAction.SCAN, "cmd_ai_scan")
        mapping_result = bridge.handle_autonomy_command(
            scan.model_dump(mode="json")
        )
        assert mapping_result.ack.status == CommandStatus.COMPLETED
        assert h.scan_calls == ["cmd_ai_scan"]
        assert bridge.build_state_message().last_command == mapping_result.ack

        bytes_scan = h.make_command(CommandAction.SCAN, "cmd_ai_scan_bytes")
        bytes_result = bridge.handle_autonomy_command(
            bytes_scan.model_dump_json().encode("utf-8")
        )
        assert bytes_result.ack.status == CommandStatus.COMPLETED
        assert h.scan_calls == ["cmd_ai_scan", "cmd_ai_scan_bytes"]

    def test_invalid_json_payload_rejected_fail_closed(self) -> None:
        h = BridgeHarness()
        h.make_ready()
        bridge = h.build_bridge()
        result = bridge.handle_autonomy_command("{not valid json")
        assert result.ack.status == CommandStatus.FAILED
        assert result.ack.fault_code == FaultCode.SCHEMA_VALIDATION_ERROR
        assert result.ack.decision_id == "invalid_command_1"
        assert "invalid JSON payload" in result.ack.message
        assert result.fault_code == FaultCode.SCHEMA_VALIDATION_ERROR
        assert result.cell_state == CellState.READY
        assert bridge.last_ack == result.ack
        assert h.fsm.state == CellState.READY
        assert h.scan_calls == []

        second = bridge.handle_autonomy_command(b"\xff\xfe")
        assert second.ack.decision_id == "invalid_command_2"
        assert second.ack.status == CommandStatus.FAILED

    def test_non_object_json_and_non_text_inputs_rejected(self) -> None:
        h = BridgeHarness()
        h.make_ready()
        bridge = h.build_bridge()
        for raw in ("[1, 2, 3]", "5", '"text"', "null"):
            result = bridge.handle_autonomy_command(raw)
            assert result.ack.status == CommandStatus.FAILED
            assert result.ack.fault_code == FaultCode.SCHEMA_VALIDATION_ERROR
            assert result.ack.decision_id.startswith("invalid_command_")
            assert "payload must be a JSON object" in result.ack.message
        for raw_value in (123, None, 1.5):
            result = bridge.handle_autonomy_command(raw_value)  # type: ignore[arg-type]
            assert result.ack.status == CommandStatus.FAILED
            assert result.ack.fault_code == FaultCode.SCHEMA_VALIDATION_ERROR
            assert "payload must be JSON text or a mapping" in result.ack.message
        assert h.fsm.state == CellState.READY
        assert bridge.last_message is None or bridge.last_message.seq == 0

    def test_schema_invalid_command_preserves_decision_id_and_never_executes(
        self,
    ) -> None:
        h = BridgeHarness()
        h.make_ready()
        bridge = h.build_bridge()
        bad_payload = {
            "decision_id": "cmd_bad_schema",
            "action": "EXPLODE",
            "seq": 1,
        }
        result = bridge.handle_autonomy_command(bad_payload)
        assert result.ack.status == CommandStatus.FAILED
        assert result.ack.decision_id == "cmd_bad_schema"
        assert result.ack.fault_code == FaultCode.SCHEMA_VALIDATION_ERROR
        assert "schema validation failed" in result.ack.message
        assert h.scan_calls == []
        assert h.rotate_calls == []
        assert h.weld_calls == []
        assert h.fsm.state == CellState.READY

    def test_unvalidated_ai_command_is_rejected_without_hardware_trigger(
        self,
    ) -> None:
        h = BridgeHarness()
        h.make_ready()
        bridge = h.build_bridge()
        ai_command = h.make_command(
            CommandAction.ROTATE_FIXTURE,
            "cmd_ai_unvalidated",
            target_fixture_angle_rad=0.5,
            source="ai_planner",
            metadata={},
        )
        result = bridge.handle_autonomy_command(ai_command.model_dump_json())
        assert result.ack.status == CommandStatus.FAILED
        assert result.ack.fault_code == FaultCode.SCHEMA_VALIDATION_ERROR
        assert result.ack.decision_id == "cmd_ai_unvalidated"
        assert h.rotate_calls == []
        assert h.fsm.state == CellState.READY

    def test_estop_blocks_inbound_autonomy_command_action(self) -> None:
        h = BridgeHarness()
        h.make_ready()
        bridge = h.build_bridge()
        h.plc.inject_estop(True, reason="operator e-stop")
        rotate = h.make_command(
            CommandAction.ROTATE_FIXTURE,
            "cmd_estop_rotate",
            target_fixture_angle_rad=0.5,
        )
        result = bridge.handle_autonomy_command(rotate.model_dump_json())
        assert result.ack.status == CommandStatus.FAILED
        assert result.fault_code == FaultCode.ESTOP_ACTIVE
        assert h.rotate_calls == []
        assert h.fsm.state == CellState.READY
        # Bridge output remains fail-closed FAULT while PLC E-stop is active.
        message = bridge.build_state_message()
        assert message.cell_state == CellState.FAULT
        assert message.active_fault == FaultCode.ESTOP_ACTIVE

    def test_handle_topic_routes_autonomy_and_unknown_topic_error(self) -> None:
        h = BridgeHarness()
        h.mark_safe_idle()
        bridge = h.build_bridge()
        command = h.make_command(CommandAction.LOAD_JOB, "cmd_topic_load")
        result = bridge.handle_topic(
            "/ventek/autonomy/command", command.model_dump_json()
        )
        assert result.ack.status == CommandStatus.COMPLETED  # type: ignore[union-attr]
        with pytest.raises(UnknownTopicError) as exc_info:
            bridge.handle_topic("/ventek/unknown/topic", "{}")
        assert exc_info.value.topic == "/ventek/unknown/topic"
        with pytest.raises(TypeError):
            bridge.handle_topic("  ", "{}")
        with pytest.raises(TypeError):
            bridge.handle_topic(123, "{}")  # type: ignore[arg-type]


class TestInboundTelemetry:
    def test_record_inbound_mapping_and_json_payloads(self) -> None:
        h = BridgeHarness()
        bridge = h.build_bridge()
        payload = {"waypoints": [{"t": 0.0}], "nested": {"ok": True}}
        record = bridge.record_inbound("planning_trajectory", payload)
        assert isinstance(record, InboundMessage)
        assert record.channel == "planning_trajectory"
        assert record.topic == "/ventek/planning/trajectory"
        assert record.team == "team6"
        assert record.seq == 1
        assert record.received_at == h.clock.now()
        assert record.payload == payload
        assert bridge.latest_inbound("planning_trajectory") == record

        # Stored payload is normalized/decoupled from caller mapping mutation.
        payload["nested"]["ok"] = False  # type: ignore[index]
        assert bridge.latest_inbound("planning_trajectory").payload["nested"] == {  # type: ignore[union-attr]
            "ok": True
        }

        h.clock.advance(0.25)
        second = bridge.record_inbound(
            "planning_trajectory", json.dumps({"waypoints": []})
        )
        assert second.seq == 2
        assert second.received_at == h.clock.now()
        assert bridge.latest_inbound("planning_trajectory") == second

    def test_record_inbound_all_channels_and_handle_topic(self) -> None:
        h = BridgeHarness()
        bridge = h.build_bridge()
        for index, (channel, topic) in enumerate(
            TELEMETRY_TOPIC_BY_CHANNEL.items(), start=1
        ):
            if index % 2 == 0:
                record = bridge.record_inbound(channel, {"index": index})
            else:
                record = bridge.handle_topic(topic, json.dumps({"index": index}))
            assert isinstance(record, InboundMessage)
            assert record.channel == channel
            assert record.topic == topic
            assert record.team == TEAM_BY_CHANNEL[channel]
            assert record.payload == {"index": index}
            assert record.seq == index
            assert bridge.latest_inbound(channel) == record
        assert bridge.latest_inbound("autonomy_command") is None

    def test_record_inbound_validation_errors(self) -> None:
        h = BridgeHarness()
        bridge = h.build_bridge()
        with pytest.raises(TypeError):
            bridge.record_inbound(123, {})  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            bridge.record_inbound("autonomy_command", {})
        with pytest.raises(ValueError):
            bridge.record_inbound("unknown_channel", {})
        with pytest.raises(ValueError):
            bridge.record_inbound("planning_trajectory", "{bad json")
        with pytest.raises(ValueError):
            bridge.record_inbound("planning_trajectory", "[1, 2]")
        with pytest.raises(ValueError):
            bridge.record_inbound("planning_trajectory", {"bad": object()})
        with pytest.raises(TypeError):
            bridge.record_inbound("planning_trajectory", 42)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            bridge.latest_inbound("  ")
        with pytest.raises(TypeError):
            bridge.latest_inbound(42)  # type: ignore[arg-type]
        assert bridge.latest_inbound("planning_trajectory") is None

    def test_bytes_telemetry_payload_accepted(self) -> None:
        h = BridgeHarness()
        bridge = h.build_bridge()
        record = bridge.record_inbound(
            "vision_segmentation", b'{"objects": []}'
        )
        assert record.payload == {"objects": []}
        assert record.team == "team5"

    def test_inbound_telemetry_does_not_affect_outbound_state(self) -> None:
        h = BridgeHarness()
        h.make_ready()
        bridge = h.build_bridge()
        bridge.record_inbound("analytics_anomaly_alert", {"severity": "high"})
        message = bridge.build_state_message()
        assert message.cell_state == CellState.READY
        assert message.seq == 1


# ---------------------------------------------------------------------------
# 6. Dependency-guarded rclpy wrapper
# ---------------------------------------------------------------------------


@dataclass
class FakeString:
    data: str = ""


@dataclass
class FakePublisher:
    msg_type: Any
    topic: str
    qos: Any
    published: list[Any] = field(default_factory=list)

    def publish(self, message: Any) -> None:
        self.published.append(message)


@dataclass
class FakeSubscription:
    msg_type: Any
    topic: str
    callback: Any
    qos: Any


@dataclass
class FakeTimer:
    period_s: float
    callback: Any


class FakeQoSProfile:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.depth = kwargs.get("depth")
        self.history = kwargs.get("history")
        self.reliability = kwargs.get("reliability")


class FakeReliabilityPolicy:
    RELIABLE = "reliable"
    BEST_EFFORT = "best_effort"


class FakeHistoryPolicy:
    KEEP_LAST = "keep_last"


class FakeNode:
    instances: list[FakeNode] = []

    def __init__(self, name: str) -> None:
        self.name = name
        self.publishers: list[FakePublisher] = []
        self.subscriptions: list[FakeSubscription] = []
        self.timers: list[FakeTimer] = []
        self.destroyed = False
        FakeNode.instances.append(self)

    def create_publisher(self, msg_type: Any, topic: str, qos: Any) -> FakePublisher:
        publisher = FakePublisher(msg_type=msg_type, topic=topic, qos=qos)
        self.publishers.append(publisher)
        return publisher

    def create_subscription(
        self, msg_type: Any, topic: str, callback: Any, qos: Any
    ) -> FakeSubscription:
        subscription = FakeSubscription(
            msg_type=msg_type, topic=topic, callback=callback, qos=qos
        )
        self.subscriptions.append(subscription)
        return subscription

    def create_timer(self, period_s: float, callback: Any) -> FakeTimer:
        timer = FakeTimer(period_s=period_s, callback=callback)
        self.timers.append(timer)
        return timer

    def destroy_node(self) -> None:
        self.destroyed = True


class FakeRclpy:
    def __init__(self) -> None:
        self.spun_with: Any = None
        self.spin_once_calls: list[tuple[Any, Optional[float]]] = []

    def spin(self, node: Any) -> None:
        self.spun_with = node

    def spin_once(self, node: Any, timeout_sec: Optional[float] = None) -> None:
        self.spin_once_calls.append((node, timeout_sec))


def _fake_bindings() -> tuple[Ros2Bindings, FakeRclpy]:
    fake_rclpy = FakeRclpy()
    bindings = Ros2Bindings(
        rclpy=fake_rclpy,
        Node=FakeNode,
        String=FakeString,
        QoSProfile=FakeQoSProfile,
        ReliabilityPolicy=FakeReliabilityPolicy,
        HistoryPolicy=FakeHistoryPolicy,
    )
    return bindings, fake_rclpy


class TestRos2DependencyGuard:
    def test_package_import_does_not_require_rclpy(self) -> None:
        module = importlib.import_module("ventek_cell.ros_node")
        assert module.CellBridge is CellBridge
        assert module.RclpyCellNode is RclpyCellNode

    def test_missing_rclpy_raises_helpful_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        h = BridgeHarness()
        bridge = h.build_bridge()
        if importlib.util.find_spec("rclpy") is None:
            with pytest.raises(Ros2UnavailableError) as exc_info:
                RclpyCellNode(bridge)
            message = str(exc_info.value)
            assert "rclpy" in message
            assert "ROS 2" in message
            assert "simulation-first" in message
            with pytest.raises(Ros2UnavailableError):
                create_ros_node(bridge)
        else:  # pragma: no cover - environment-specific
            pytest.skip("ROS 2 is installed in this environment")

        import ventek_cell.ros_node.cell_bridge as cell_bridge_module

        def unavailable() -> Ros2Bindings:
            raise Ros2UnavailableError("rclpy unavailable (patched)")

        monkeypatch.setattr(cell_bridge_module, "_load_rclpy", unavailable)
        with pytest.raises(Ros2UnavailableError, match="patched"):
            create_ros_node(bridge)

    def test_node_constructor_validation_before_ros_load(self) -> None:
        h = BridgeHarness()
        bridge = h.build_bridge()
        bindings, _ = _fake_bindings()
        with pytest.raises(TypeError):
            RclpyCellNode("bad", bindings=bindings)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            RclpyCellNode(bridge, node_name="  ", bindings=bindings)
        with pytest.raises(TypeError):
            RclpyCellNode(bridge, bindings="bad")  # type: ignore[arg-type]


class TestRclpyCellNodeWithFakeBindings:
    def test_node_wires_publishers_subscriptions_timer_and_qos(self) -> None:
        FakeNode.instances.clear()
        h = BridgeHarness()
        bridge = h.build_bridge()
        bindings, _ = _fake_bindings()
        node = RclpyCellNode(bridge, node_name="test_bridge_node", bindings=bindings)
        raw_node = node.node
        assert isinstance(raw_node, FakeNode)
        assert raw_node.name == "test_bridge_node"
        assert node.bridge is bridge
        assert node.last_command_result is None
        assert node.publisher_topics == (
            "/cell/state",
            "/ventek/cell/robot_state",
            "/ventek/cell/fixture_state",
            "/ventek/cell/execution_status",
        )
        assert node.subscription_topics == (
            "/ventek/autonomy/command",
            *TELEMETRY_TOPIC_BY_CHANNEL.values(),
        )
        assert [publisher.topic for publisher in raw_node.publishers] == list(
            node.publisher_topics
        )
        assert [sub.topic for sub in raw_node.subscriptions] == list(
            node.subscription_topics
        )
        assert len(raw_node.timers) == 1
        assert raw_node.timers[0].period_s == pytest.approx(0.1)

        qos_by_topic = {
            publisher.topic: publisher.qos for publisher in raw_node.publishers
        }
        assert qos_by_topic["/cell/state"].reliability == "reliable"
        assert qos_by_topic["/ventek/cell/robot_state"].reliability == "best_effort"
        assert qos_by_topic["/ventek/cell/fixture_state"].reliability == "best_effort"
        assert qos_by_topic["/ventek/cell/execution_status"].reliability == (
            "reliable"
        )
        for publisher in raw_node.publishers:
            assert publisher.msg_type is FakeString
            assert publisher.qos.depth == 10
            assert publisher.qos.history == "keep_last"
        for subscription in raw_node.subscriptions:
            assert subscription.msg_type is FakeString
            assert subscription.qos == 10

    def test_publish_once_publishes_every_topic(
        self, v01_cell_state_schema: dict[str, Any]
    ) -> None:
        FakeNode.instances.clear()
        h = BridgeHarness()
        h.make_ready()
        bridge = h.build_bridge()
        bindings, _ = _fake_bindings()
        node = RclpyCellNode(bridge, bindings=bindings)
        payloads = node.publish_once()
        raw_node = node.node
        assert isinstance(raw_node, FakeNode)
        assert set(payloads) == {
            "/cell/state",
            "/ventek/cell/robot_state",
            "/ventek/cell/fixture_state",
            "/ventek/cell/execution_status",
        }
        for publisher in raw_node.publishers:
            assert len(publisher.published) == 1
            message = publisher.published[0]
            assert isinstance(message, FakeString)
            assert message.data == payloads[publisher.topic]
            parsed = json.loads(message.data)
            if publisher.topic == "/cell/state":
                Draft7Validator(v01_cell_state_schema).validate(parsed)

    def test_callbacks_route_commands_and_telemetry(self) -> None:
        FakeNode.instances.clear()
        h = BridgeHarness()
        h.mark_safe_idle()
        bridge = h.build_bridge()
        bindings, _ = _fake_bindings()
        node = RclpyCellNode(bridge, bindings=bindings)
        raw_node = node.node
        assert isinstance(raw_node, FakeNode)
        callbacks = {
            subscription.topic: subscription.callback
            for subscription in raw_node.subscriptions
        }
        command = h.make_command(CommandAction.LOAD_JOB, "cmd_ros_load")
        callbacks["/ventek/autonomy/command"](
            FakeString(data=command.model_dump_json())
        )
        assert node.last_command_result is not None
        assert node.last_command_result.ack.status == CommandStatus.COMPLETED
        assert h.fsm.state == CellState.READY

        callbacks["/ventek/planning/trajectory"](
            FakeString(data='{"waypoints": [1, 2]}')
        )
        inbound = bridge.latest_inbound("planning_trajectory")
        assert inbound is not None
        assert inbound.payload == {"waypoints": [1, 2]}
        assert inbound.team == "team6"

    def test_callbacks_handle_invalid_messages_and_errors_safely(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        FakeNode.instances.clear()
        h = BridgeHarness()
        bridge = h.build_bridge()
        bindings, _ = _fake_bindings()
        node = RclpyCellNode(bridge, bindings=bindings)
        raw_node = node.node
        assert isinstance(raw_node, FakeNode)
        callbacks = {
            subscription.topic: subscription.callback
            for subscription in raw_node.subscriptions
        }
        with caplog.at_level(logging.ERROR, logger="ventek_cell.ros_node.cell_bridge"):
            callbacks["/ventek/autonomy/command"](SimpleNamespace(data=None))
            callbacks["/ventek/planning/trajectory"](SimpleNamespace(data=123))
            assert "non-text payload" in caplog.text
            assert node.last_command_result is None
            assert bridge.latest_inbound("planning_trajectory") is None

            # Invalid payload is converted to a failed ack rather than raising.
            callbacks["/ventek/autonomy/command"](
                FakeString(data="{broken json")
            )
            assert node.last_command_result is not None
            assert node.last_command_result.ack.status == CommandStatus.FAILED

            # Fault raised inside bridge is caught and logged.
            def boom(*args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("injected bridge failure")

            monkeypatch_bridge = bridge
            monkeypatch_bridge.handle_autonomy_command = boom  # type: ignore[method-assign]
            callbacks["/ventek/autonomy/command"](FakeString(data="{}"))
            monkeypatch_bridge.record_inbound = boom  # type: ignore[method-assign]
            callbacks["/ventek/planning/trajectory"](FakeString(data="{}"))
            assert "injected bridge failure" in caplog.text

    def test_timer_publishes_and_catches_publish_errors(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        FakeNode.instances.clear()
        h = BridgeHarness()
        bridge = h.build_bridge()
        bindings, _ = _fake_bindings()
        node = RclpyCellNode(bridge, bindings=bindings)
        raw_node = node.node
        assert isinstance(raw_node, FakeNode)
        timer = raw_node.timers[0]
        timer.callback()
        for publisher in raw_node.publishers:
            assert len(publisher.published) == 1

        def boom() -> dict[str, str]:
            raise BridgeSnapshotError("adapter offline")

        bridge.poll_outbound = boom  # type: ignore[method-assign]
        with caplog.at_level(logging.ERROR, logger="ventek_cell.ros_node.cell_bridge"):
            timer.callback()
        assert "Cell bridge publish failed" in caplog.text
        assert "adapter offline" in caplog.text
        for publisher in raw_node.publishers:
            assert len(publisher.published) == 1

    def test_spin_spin_once_destroy_and_context_manager(self) -> None:
        FakeNode.instances.clear()
        h = BridgeHarness()
        bridge = h.build_bridge()
        bindings, fake_rclpy = _fake_bindings()

        with RclpyCellNode(bridge, bindings=bindings) as node:
            raw_node = node.node
            assert isinstance(raw_node, FakeNode)
            node.spin()
            assert fake_rclpy.spun_with is raw_node
            node.spin_once(timeout_sec=0.5)
            assert fake_rclpy.spin_once_calls == [(raw_node, 0.5)]
            node.spin_once()
            assert fake_rclpy.spin_once_calls[-1] == (raw_node, None)
            with pytest.raises(ValueError):
                node.spin_once(timeout_sec=-0.1)
            with pytest.raises(ValueError):
                node.spin_once(timeout_sec=True)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                node.spin_once(timeout_sec="bad")  # type: ignore[arg-type]
            assert raw_node.destroyed is False
        assert raw_node.destroyed is True

        node2 = create_ros_node(bridge, node_name="factory_node", bindings=bindings)
        assert isinstance(node2, RclpyCellNode)
        raw_node2 = node2.node
        assert isinstance(raw_node2, FakeNode)
        assert raw_node2.name == "factory_node"
        node2.destroy_node()
        assert raw_node2.destroyed is True

    def test_publish_error_when_publisher_missing(self) -> None:
        FakeNode.instances.clear()
        h = BridgeHarness()
        bridge = h.build_bridge()
        bindings, _ = _fake_bindings()
        node = RclpyCellNode(bridge, bindings=bindings)
        node._publishers.pop("/cell/state")  # type: ignore[attr-defined]
        with pytest.raises(BridgeError, match="No publisher registered"):
            node.publish_once()
