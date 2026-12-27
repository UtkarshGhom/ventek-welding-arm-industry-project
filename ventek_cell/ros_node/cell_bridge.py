"""Thin, dependency-guarded ROS 2 bridge for Team 2 cell orchestration.

Simulation-first design
-----------------------
Importing this module **never** imports ``rclpy`` at module load time. All
ROS 2 imports happen lazily inside :func:`_load_rclpy`, called only when an
:class:`RclpyCellNode` is actually constructed. :class:`CellBridge` is pure
Python and fully testable offline (no ROS 2 installation required).

Topic contract reconciliation (single source of truth:
``ventek_autonomous_welding/config/ros2_topics.yaml`` + ``cell_config.yaml``)
--------------------------------------------------------------------------------
Outbound (Team 2 -> Teams 1, 3, 4, 5, 6), JSON payloads over
``std_msgs/msg/String`` as the simulation-first fallback for custom
``ventek_msgs``:

- ``/cell/state`` (``cell_config.yaml`` ``ros_bridge.state_topic``): frozen v0.1
  ``cell_state.schema.json`` projection (``CellStateMessage.to_v01_cell_state_dict()``)
- ``/ventek/cell/robot_state`` (best_effort, 100 Hz contract): robot state section
- ``/ventek/cell/fixture_state`` (best_effort, 10 Hz contract): fixture, clamps,
  and PLC safety state
- ``/ventek/cell/execution_status`` (reliable, 10 Hz contract): FSM state,
  active/latched faults, active job, last command ack, and lock status

Inbound (Teams 1, 3, 4, 5, 6 -> Team 2):

- Team 1: ``/ventek/autonomy/command`` -> schema-validated ``CellCommand``
  submitted to :class:`CellCoordinator` (invalid payloads are rejected with
  ``SCHEMA_VALIDATION_ERROR`` and never reach the coordinator)
- Team 6: ``/ventek/planning/trajectory``, ``/ventek/planning/torch_poses``,
  ``/ventek/planning/weld_sequence``
- Team 4: ``/ventek/control/corrected_path``, ``/ventek/control/adjusted_params``
- Team 5: ``/ventek/vision/point_cloud``, ``/ventek/vision/weld_joints``,
  ``/ventek/vision/segmentation``
- Team 3: ``/ventek/sensors/welding_signal``, ``/ventek/analytics/quality_score``,
  ``/ventek/analytics/anomaly_alert``

Telemetry payloads are stored as the latest immutable :class:`InboundMessage`
per channel for downstream consumers.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any, Final, Optional, Union

from pydantic import (
    StrictBool,
    ValidationError,
    field_validator,
    model_validator,
)

from ventek_cell.adapters import (
    FixtureClampAdapter,
    FixtureClampSnapshot,
    PLCSafetyAdapter,
    PLCSafetySnapshot,
    RobotAdapter,
    SensorAggregator,
)
from ventek_cell.core.coordinator import CellCoordinator, CommandResult
from ventek_cell.core.state_machine import CellStateMachine
from ventek_cell.observability.dashboard import DashboardSnapshot
from ventek_cell.schemas import (
    CellCommand,
    CellState,
    CellStateMessage,
    CommandAck,
    CommandStatus,
    ContractBase,
    DataQuality,
    DataQualityReport,
    FaultCode,
    NonEmptyStr,
    NonNegInt,
    PayloadTimestamps,
    PosFloat,
    ProcessStatePayload,
    RobotOperationalState,
    RobotStatePayload,
    SafetyStatePayload,
    UtcDatetime,
)

_logger = logging.getLogger(__name__)

# Legacy/frozen v0.1 topic from ventek_cell/config/cell_config.yaml.
DEFAULT_STATE_TOPIC: Final[str] = "/cell/state"
# Namespaced Team 2 output topics per ros2_topics.yaml.
DEFAULT_ROBOT_STATE_TOPIC: Final[str] = "/ventek/cell/robot_state"
DEFAULT_FIXTURE_STATE_TOPIC: Final[str] = "/ventek/cell/fixture_state"
DEFAULT_EXECUTION_STATUS_TOPIC: Final[str] = "/ventek/cell/execution_status"
# Team 2 server services declared in ros2_topics.yaml (contract constants only;
# custom .srv definitions / ventek_srvs are not available in simulation-first mode).
DEFAULT_EXECUTE_WELD_SERVICE: Final[str] = "/ventek/cell/execute_weld"
DEFAULT_MOVE_FIXTURE_SERVICE: Final[str] = "/ventek/cell/move_fixture"
DEFAULT_EMERGENCY_STOP_SERVICE: Final[str] = "/ventek/cell/emergency_stop"
TEAM2_SERVICE_NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "execute_weld": DEFAULT_EXECUTE_WELD_SERVICE,
        "move_fixture": DEFAULT_MOVE_FIXTURE_SERVICE,
        "emergency_stop": DEFAULT_EMERGENCY_STOP_SERVICE,
    }
)

AUTONOMY_COMMAND_CHANNEL: Final[str] = "autonomy_command"

# Inbound channel -> exact topic name from ros2_topics.yaml.
INBOUND_TOPIC_BY_CHANNEL: Final[Mapping[str, str]] = MappingProxyType(
    {
        "autonomy_command": "/ventek/autonomy/command",
        "planning_trajectory": "/ventek/planning/trajectory",
        "planning_torch_poses": "/ventek/planning/torch_poses",
        "planning_weld_sequence": "/ventek/planning/weld_sequence",
        "control_corrected_path": "/ventek/control/corrected_path",
        "control_adjusted_params": "/ventek/control/adjusted_params",
        "vision_point_cloud": "/ventek/vision/point_cloud",
        "vision_weld_joints": "/ventek/vision/weld_joints",
        "vision_segmentation": "/ventek/vision/segmentation",
        "sensors_welding_signal": "/ventek/sensors/welding_signal",
        "analytics_quality_score": "/ventek/analytics/quality_score",
        "analytics_anomaly_alert": "/ventek/analytics/anomaly_alert",
    }
)

# Inbound channel -> owning team (per ros2_topics.yaml publisher).
TEAM_BY_CHANNEL: Final[Mapping[str, str]] = MappingProxyType(
    {
        "autonomy_command": "team1",
        "planning_trajectory": "team6",
        "planning_torch_poses": "team6",
        "planning_weld_sequence": "team6",
        "control_corrected_path": "team4",
        "control_adjusted_params": "team4",
        "vision_point_cloud": "team5",
        "vision_weld_joints": "team5",
        "vision_segmentation": "team5",
        "sensors_welding_signal": "team3",
        "analytics_quality_score": "team3",
        "analytics_anomaly_alert": "team3",
    }
)

TELEMETRY_TOPIC_BY_CHANNEL: Final[Mapping[str, str]] = MappingProxyType(
    {
        channel: topic
        for channel, topic in INBOUND_TOPIC_BY_CHANNEL.items()
        if channel != AUTONOMY_COMMAND_CHANNEL
    }
)
CHANNEL_BY_INBOUND_TOPIC: Final[Mapping[str, str]] = MappingProxyType(
    {topic: channel for channel, topic in INBOUND_TOPIC_BY_CHANNEL.items()}
)


class BridgeError(Exception):
    """Base exception raised by the cell bridge."""


class BridgeSnapshotError(BridgeError):
    """Raised when a fail-closed cell state snapshot cannot be constructed."""


class UnknownTopicError(BridgeError):
    """Raised when an inbound topic is not part of the reconciled contract."""

    def __init__(self, topic: str) -> None:
        self.topic = topic
        super().__init__(f"Unknown inbound ROS topic {topic!r}.")


class Ros2UnavailableError(RuntimeError):
    """Raised when ROS 2 Python packages are not installed in this environment."""


def _default_clock() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_utc(value: Any, *, context: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(
            f"{context} must be a datetime instance; got {type(value).__name__}."
        )
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{context} must be timezone-aware (UTC).")
    return value.astimezone(timezone.utc)


def _require_non_empty_str(value: Any, *, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a non-empty string.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{name} must be a non-empty string.")
    return cleaned


def _require_mapping_section(
    config: Mapping[str, Any],
    section: str,
) -> Optional[Mapping[str, Any]]:
    if section not in config:
        return None
    value = config[section]
    if not isinstance(value, Mapping):
        raise ValueError(f"{section} must be a mapping; got {type(value).__name__}.")
    return value


class BridgeConfig(ContractBase):
    """Immutable ROS bridge topic/rate configuration aligned with cell_config."""

    state_topic: NonEmptyStr = DEFAULT_STATE_TOPIC
    robot_state_topic: NonEmptyStr = DEFAULT_ROBOT_STATE_TOPIC
    fixture_state_topic: NonEmptyStr = DEFAULT_FIXTURE_STATE_TOPIC
    execution_status_topic: NonEmptyStr = DEFAULT_EXECUTION_STATUS_TOPIC
    publish_rate_hz: PosFloat = 10.0
    use_sim_time: StrictBool = True
    frame_id: NonEmptyStr = "robot_base"

    @field_validator(
        "state_topic",
        "robot_state_topic",
        "fixture_state_topic",
        "execution_status_topic",
    )
    @classmethod
    def _validate_topic_name(cls, value: str) -> str:
        if not value.startswith("/") or len(value) < 2:
            raise ValueError("ROS topic must start with '/' and be non-empty.")
        if any(char.isspace() for char in value):
            raise ValueError("ROS topic must not contain whitespace.")
        return value

    @model_validator(mode="after")
    def _check_topic_uniqueness(self) -> BridgeConfig:
        outbound = (
            self.state_topic,
            self.robot_state_topic,
            self.fixture_state_topic,
            self.execution_status_topic,
        )
        if len(set(outbound)) != len(outbound):
            raise ValueError("Outbound ROS topic names must be distinct.")
        inbound_topics = set(INBOUND_TOPIC_BY_CHANNEL.values())
        collisions = sorted(topic for topic in outbound if topic in inbound_topics)
        if collisions:
            raise ValueError(
                f"Outbound ROS topics collide with inbound topics: {collisions}."
            )
        return self

    @classmethod
    def from_cell_config(cls, config: Mapping[str, Any]) -> BridgeConfig:
        """Build a :class:`BridgeConfig` from a parsed ``cell_config.yaml`` mapping."""
        if not isinstance(config, Mapping):
            raise TypeError(
                f"config must be a Mapping; got {type(config).__name__}."
            )
        kwargs: dict[str, Any] = {}
        ros_bridge = _require_mapping_section(config, "ros_bridge")
        if ros_bridge is not None:
            if "state_topic" in ros_bridge:
                kwargs["state_topic"] = ros_bridge["state_topic"]
            if "publish_rate_hz" in ros_bridge:
                kwargs["publish_rate_hz"] = ros_bridge["publish_rate_hz"]
            if "use_sim_time" in ros_bridge:
                kwargs["use_sim_time"] = ros_bridge["use_sim_time"]
        frames = _require_mapping_section(config, "frames")
        if frames is not None and "default_state_frame" in frames:
            kwargs["frame_id"] = frames["default_state_frame"]
        return cls(**kwargs)


class InboundMessage(ContractBase):
    """Immutable record of the latest telemetry payload received on a channel."""

    channel: NonEmptyStr
    topic: NonEmptyStr
    team: NonEmptyStr
    seq: NonNegInt
    received_at: UtcDatetime
    payload: dict[str, Any]


def _map_robot_operational_state(
    effective_state: CellState,
    adapter_state: RobotOperationalState,
) -> RobotOperationalState:
    if effective_state == CellState.FAULT or adapter_state == RobotOperationalState.FAULT:
        return RobotOperationalState.FAULT
    if effective_state == CellState.EXECUTING:
        return RobotOperationalState.WELDING
    if effective_state == CellState.PAUSED:
        return RobotOperationalState.PAUSED
    if effective_state in (CellState.SCANNING, CellState.ROTATING_FIXTURE):
        return RobotOperationalState.MOVING
    if effective_state == CellState.INITIALIZING and adapter_state == RobotOperationalState.HOMING:
        return RobotOperationalState.HOMING
    return RobotOperationalState.IDLE


class CellBridge:
    """Pure-Python cell state snapshot source and inbound command/telemetry router."""

    def __init__(
        self,
        *,
        coordinator: CellCoordinator,
        state_machine: Optional[CellStateMachine] = None,
        robot: RobotAdapter,
        fixture: FixtureClampAdapter,
        plc: PLCSafetyAdapter,
        sensors: Optional[SensorAggregator] = None,
        config: Optional[BridgeConfig] = None,
        clock: Optional[Callable[[], datetime]] = None,
        process_provider: Optional[Callable[[], ProcessStatePayload]] = None,
        default_ack: Optional[CommandAck] = None,
    ) -> None:
        if not isinstance(coordinator, CellCoordinator):
            raise TypeError(
                f"coordinator must be a CellCoordinator; "
                f"got {type(coordinator).__name__}."
            )
        if state_machine is not None and not isinstance(
            state_machine, CellStateMachine
        ):
            raise TypeError(
                f"state_machine must be a CellStateMachine or None; "
                f"got {type(state_machine).__name__}."
            )
        if (
            state_machine is not None
            and coordinator.state_machine is not state_machine
        ):
            raise ValueError(
                "coordinator.state_machine must be the exact same instance as state_machine."
            )
        if not isinstance(robot, RobotAdapter):
            raise TypeError(
                f"robot must be a RobotAdapter; got {type(robot).__name__}."
            )
        if not isinstance(fixture, FixtureClampAdapter):
            raise TypeError(
                f"fixture must be a FixtureClampAdapter; got {type(fixture).__name__}."
            )
        if not isinstance(plc, PLCSafetyAdapter):
            raise TypeError(
                f"plc must be a PLCSafetyAdapter; got {type(plc).__name__}."
            )
        if sensors is not None and not isinstance(sensors, SensorAggregator):
            raise TypeError(
                f"sensors must be a SensorAggregator or None; "
                f"got {type(sensors).__name__}."
            )
        if config is not None and not isinstance(config, BridgeConfig):
            raise TypeError(
                f"config must be a BridgeConfig or None; got {type(config).__name__}."
            )
        if clock is not None and not callable(clock):
            raise TypeError("clock must be callable or None.")
        if process_provider is not None and not callable(process_provider):
            raise TypeError("process_provider must be callable or None.")
        if default_ack is not None and not isinstance(default_ack, CommandAck):
            raise TypeError(
                f"default_ack must be a CommandAck or None; "
                f"got {type(default_ack).__name__}."
            )

        self._coordinator: CellCoordinator = coordinator
        self._state_machine: CellStateMachine = (
            coordinator.state_machine if state_machine is None else state_machine
        )
        self._robot: RobotAdapter = robot
        self._fixture: FixtureClampAdapter = fixture
        self._plc: PLCSafetyAdapter = plc
        self._sensors: Optional[SensorAggregator] = sensors
        self._config: BridgeConfig = BridgeConfig() if config is None else config
        self._clock: Callable[[], datetime] = _default_clock if clock is None else clock
        self._process_provider = process_provider
        self._default_ack: Optional[CommandAck] = default_ack
        self._lock: threading.RLock = threading.RLock()
        self._seq: int = 0
        self._last_ack: Optional[CommandAck] = None
        self._last_message: Optional[CellStateMessage] = None
        self._inbound_seq: int = 0
        self._latest_inbound: dict[str, InboundMessage] = {}
        self._invalid_command_count: int = 0

        _normalize_utc(self._clock(), context="clock()")

    @property
    def config(self) -> BridgeConfig:
        """Return the immutable :class:`BridgeConfig`."""
        return self._config

    @property
    def state_machine(self) -> CellStateMachine:
        """Return the state machine instance backing the bridge."""
        return self._state_machine

    @property
    def seq(self) -> int:
        """Return the latest outbound state-message sequence number."""
        with self._lock:
            return self._seq

    @property
    def last_ack(self) -> Optional[CommandAck]:
        """Return the most recent command acknowledgement (if any)."""
        with self._lock:
            return self._last_ack

    @property
    def last_message(self) -> Optional[CellStateMessage]:
        """Return the most recently built :class:`CellStateMessage`."""
        with self._lock:
            return self._last_message

    def _fallback_ack(self) -> CommandAck:
        if self._default_ack is not None:
            return self._default_ack
        return CommandAck(
            decision_id="none",
            status=CommandStatus.ACCEPTED,
            message="no command received",
        )

    def submit_command(self, command: CellCommand) -> CommandResult:
        """Submit a schema-validated command and track its acknowledgement."""
        if not isinstance(command, CellCommand):
            raise TypeError(
                f"command must be a CellCommand; got {type(command).__name__}."
            )
        result = self._coordinator.submit_command(command)
        with self._lock:
            self._last_ack = result.ack
        return result

    def _extract_decision_id(self, payload: Any) -> str:
        if isinstance(payload, Mapping):
            value = payload.get("decision_id")
            if isinstance(value, str) and value.strip():
                return value.strip()
        with self._lock:
            self._invalid_command_count += 1
            suffix = self._invalid_command_count
        return f"invalid_command_{suffix}"

    @staticmethod
    def _format_validation_error(exc: ValidationError) -> str:
        errors = exc.errors()
        count = len(errors)
        if not errors:
            return f"schema validation failed ({count} error(s))"
        first = errors[0]
        location = ".".join(str(part) for part in first.get("loc", ())) or "payload"
        detail = str(first.get("msg", "invalid value"))
        if len(detail) > 160:
            detail = detail[:157] + "..."
        return f"schema validation failed at {location}: {detail} ({count} error(s))"

    def _reject_autonomy_payload(
        self,
        payload: Any,
        detail: str,
    ) -> CommandResult:
        decision_id = self._extract_decision_id(payload)
        timestamp = _normalize_utc(self._clock(), context="clock()")
        ack = CommandAck(
            decision_id=decision_id,
            status=CommandStatus.FAILED,
            message=f"Rejected inbound autonomy command: {detail}",
            fault_code=FaultCode.SCHEMA_VALIDATION_ERROR,
            timestamp=timestamp,
        )
        with self._lock:
            self._last_ack = ack
        return CommandResult(
            ack=ack,
            cell_state=self._coordinator.current_state,
            idempotent_replay=False,
            fault_code=FaultCode.SCHEMA_VALIDATION_ERROR,
            transition_records=(),
        )

    def handle_autonomy_command(
        self,
        raw: Union[str, bytes, bytearray, Mapping[str, Any]],
    ) -> CommandResult:
        """Validate an inbound Team 1 command payload and submit it if valid.

        Accepts a JSON string/bytes payload (as carried by ``std_msgs/String``)
        or an already-decoded mapping. Invalid payloads fail closed with a
        ``SCHEMA_VALIDATION_ERROR`` acknowledgement and never call the
        coordinator.
        """
        parsed: Any
        if isinstance(raw, Mapping):
            parsed = raw
        elif isinstance(raw, (str, bytes, bytearray)):
            try:
                parsed = json.loads(raw)
            except (ValueError, UnicodeDecodeError) as exc:
                return self._reject_autonomy_payload(
                    None, f"invalid JSON payload: {type(exc).__name__}: {exc}"
                )
            if not isinstance(parsed, Mapping):
                return self._reject_autonomy_payload(
                    None,
                    f"payload must be a JSON object; got {type(parsed).__name__}.",
                )
        else:
            return self._reject_autonomy_payload(
                None,
                f"payload must be JSON text or a mapping; got {type(raw).__name__}.",
            )
        try:
            command = CellCommand.model_validate(parsed)
        except ValidationError as exc:
            return self._reject_autonomy_payload(
                parsed, self._format_validation_error(exc)
            )
        return self.submit_command(command)

    def record_inbound(
        self,
        channel: str,
        raw: Union[str, bytes, bytearray, Mapping[str, Any]],
    ) -> InboundMessage:
        """Validate and store the latest telemetry payload for ``channel``."""
        if not isinstance(channel, str):
            raise TypeError("channel must be a string.")
        clean_channel = channel.strip()
        if clean_channel == AUTONOMY_COMMAND_CHANNEL:
            raise ValueError(
                "autonomy_command must be routed through handle_autonomy_command()."
            )
        if clean_channel not in TELEMETRY_TOPIC_BY_CHANNEL:
            raise ValueError(f"Unknown inbound telemetry channel {channel!r}.")

        parsed: Any
        if isinstance(raw, Mapping):
            parsed = raw
        elif isinstance(raw, (str, bytes, bytearray)):
            try:
                parsed = json.loads(raw)
            except (ValueError, UnicodeDecodeError) as exc:
                raise ValueError(f"Invalid JSON telemetry payload: {exc}") from exc
        else:
            raise TypeError(
                f"raw must be JSON text or a mapping; got {type(raw).__name__}."
            )
        if not isinstance(parsed, Mapping):
            raise ValueError(
                f"Telemetry payload must be a JSON object; got {type(parsed).__name__}."
            )
        try:
            normalized = json.loads(json.dumps(dict(parsed)))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Telemetry payload must be JSON-serializable: {exc}"
            ) from exc

        now = _normalize_utc(self._clock(), context="clock()")
        with self._lock:
            self._inbound_seq += 1
            inbound_seq = self._inbound_seq
        record = InboundMessage(
            channel=clean_channel,
            topic=TELEMETRY_TOPIC_BY_CHANNEL[clean_channel],
            team=TEAM_BY_CHANNEL[clean_channel],
            seq=inbound_seq,
            received_at=now,
            payload=normalized,
        )
        with self._lock:
            self._latest_inbound[clean_channel] = record
        return record

    def handle_topic(
        self,
        topic: str,
        raw: Union[str, bytes, bytearray, Mapping[str, Any]],
    ) -> Union[CommandResult, InboundMessage]:
        """Route an inbound ROS topic payload by its reconciled topic name."""
        if not isinstance(topic, str) or not topic.strip():
            raise TypeError("topic must be a non-empty string.")
        clean_topic = topic.strip()
        channel = CHANNEL_BY_INBOUND_TOPIC.get(clean_topic)
        if channel is None:
            raise UnknownTopicError(clean_topic)
        if channel == AUTONOMY_COMMAND_CHANNEL:
            return self.handle_autonomy_command(raw)
        return self.record_inbound(channel, raw)

    def latest_inbound(self, channel: str) -> Optional[InboundMessage]:
        """Return the latest inbound telemetry message for ``channel``, if any."""
        if not isinstance(channel, str) or not channel.strip():
            raise TypeError("channel must be a non-empty string.")
        with self._lock:
            return self._latest_inbound.get(channel.strip())

    def _read_adapters(
        self, now: datetime
    ) -> tuple[
        RobotStatePayload,
        FixtureClampSnapshot,
        PLCSafetySnapshot,
        DataQualityReport,
    ]:
        try:
            robot_state = self._robot.get_state()
            fixture_snapshot = self._fixture.get_snapshot()
            plc_snapshot = self._plc.read_safety_state()
            if self._sensors is not None:
                quality = self._sensors.get_overall_quality(now=now)
            else:
                quality = DataQualityReport()
        except Exception as exc:
            raise BridgeSnapshotError(
                f"Failed to read cell state from adapters: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        if not isinstance(robot_state, RobotStatePayload):
            raise BridgeSnapshotError(
                "robot.get_state() returned an invalid type: "
                f"{type(robot_state).__name__}."
            )
        if not isinstance(fixture_snapshot, FixtureClampSnapshot):
            raise BridgeSnapshotError(
                "fixture.get_snapshot() returned an invalid type: "
                f"{type(fixture_snapshot).__name__}."
            )
        if not isinstance(plc_snapshot, PLCSafetySnapshot):
            raise BridgeSnapshotError(
                "plc.read_safety_state() returned an invalid type: "
                f"{type(plc_snapshot).__name__}."
            )
        if not isinstance(quality, DataQualityReport):
            raise BridgeSnapshotError(
                "sensors.get_overall_quality() returned an invalid type: "
                f"{type(quality).__name__}."
            )
        return robot_state, fixture_snapshot, plc_snapshot, quality

    def _build_process_state(self, fsm_state: CellState) -> ProcessStatePayload:
        if self._process_provider is None:
            return ProcessStatePayload(
                welding_active=(fsm_state == CellState.EXECUTING)
            )
        try:
            process = self._process_provider()
        except Exception as exc:
            raise BridgeSnapshotError(
                f"process_provider() failed: {type(exc).__name__}: {exc}"
            ) from exc
        if not isinstance(process, ProcessStatePayload):
            raise BridgeSnapshotError(
                "process_provider() returned an invalid type: "
                f"{type(process).__name__}."
            )
        return process

    def build_state_message(self) -> CellStateMessage:
        """Construct a fail-closed :class:`CellStateMessage` snapshot."""
        now = _normalize_utc(self._clock(), context="clock()")
        fsm_state = self._state_machine.state
        fsm_active_fault = self._state_machine.active_fault
        latched_faults = self._state_machine.latched_faults
        robot_state, fixture_snapshot, plc_snapshot, quality = self._read_adapters(now)
        process_payload = self._build_process_state(fsm_state)

        plc_safety = plc_snapshot.safety
        plc_requires_fault = (
            plc_safety.estop_active or not plc_safety.plc_ok
        )
        effective_state = fsm_state
        effective_active_fault = fsm_active_fault
        if plc_requires_fault and effective_state != CellState.FAULT:
            effective_state = CellState.FAULT
            effective_active_fault = (
                FaultCode.ESTOP_ACTIVE
                if plc_safety.estop_active
                else FaultCode.PLC_SAFETY_FAULT
            )
        elif (
            effective_state == CellState.FAULT
            and effective_active_fault == FaultCode.NONE
        ):
            effective_active_fault = FaultCode.UNKNOWN_FAULT

        merged_codes: list[FaultCode] = list(
            dict.fromkeys([*plc_safety.fault_codes, *latched_faults])
        )
        if (
            effective_state == CellState.FAULT
            and effective_active_fault != FaultCode.NONE
            and effective_active_fault not in merged_codes
        ):
            merged_codes.append(effective_active_fault)
        merged_faults: list[str] = list(
            dict.fromkeys(
                [
                    *plc_safety.faults,
                    *(code.value for code in merged_codes),
                ]
            )
        )
        if plc_requires_fault and not merged_faults:
            fallback = (
                effective_active_fault
                if effective_active_fault != FaultCode.NONE
                else FaultCode.PLC_SAFETY_FAULT
            )
            merged_faults.append(fallback.value)
        safety_payload = SafetyStatePayload(
            plc_ok=plc_safety.plc_ok,
            estop_active=plc_safety.estop_active,
            faults=tuple(merged_faults),
            fault_codes=tuple(merged_codes),
        )

        mapped_robot_state = _map_robot_operational_state(
            effective_state, robot_state.robot_state
        )
        if mapped_robot_state != robot_state.robot_state:
            robot_payload = RobotStatePayload(
                robot_state=mapped_robot_state,
                joint_names=robot_state.joint_names,
                joint_positions_rad=robot_state.joint_positions_rad,
                tcp_position_m=robot_state.tcp_position_m,
                tcp_orientation_xyzw=robot_state.tcp_orientation_xyzw,
            )
        else:
            robot_payload = robot_state

        timestamps = PayloadTimestamps(
            sample_time=now,
            publish_time=now,
            arrival_time=now,
        )
        with self._lock:
            self._seq += 1
            seq = self._seq
            last_ack = (
                self._last_ack if self._last_ack is not None else self._fallback_ack()
            )
        message = CellStateMessage(
            timestamp=now,
            seq=seq,
            frame_id=self._config.frame_id,
            valid=(quality.quality != DataQuality.INVALID),
            cell_state=effective_state,
            timestamps=timestamps,
            data_quality=quality,
            robot=robot_payload,
            fixture=fixture_snapshot.fixture,
            clamps=fixture_snapshot.clamps,
            process=process_payload,
            safety=safety_payload,
            last_command=last_ack,
            active_fault=effective_active_fault,
        )
        with self._lock:
            self._last_message = message
        return message

    @staticmethod
    def _dump_json(payload: Any) -> str:
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    def poll_outbound(self) -> dict[str, str]:
        """Build one snapshot and serialize every outbound topic payload.

        Returns an ordered ``topic -> JSON string`` mapping.
        """
        message = self.build_state_message()
        v01 = message.to_v01_cell_state_dict()
        latched_faults = self._state_machine.latched_faults
        locks = self._coordinator.locks_snapshot()
        active_job_id = self._coordinator.active_job_id

        robot_payload = v01["robot"]
        fixture_payload = {
            "fixture": v01["fixture"],
            "clamps": v01["clamps"],
            "plc": v01["safety"],
        }
        execution_payload = {
            "schema_version": message.schema_version,
            "timestamp": v01["timestamp"],
            "seq": message.seq,
            "cell_state": message.cell_state.value,
            "valid": message.valid,
            "data_quality": message.data_quality.quality.value,
            "active_fault": message.active_fault.value,
            "latched_faults": [code.value for code in latched_faults],
            "active_job_id": active_job_id,
            "last_command": v01["last_command"],
            "locks": {
                name: {
                    "held": status.held,
                    "owner_command_id": status.owner_command_id,
                    "operation": status.operation,
                }
                for name, status in locks.items()
            },
        }
        return {
            self._config.state_topic: self._dump_json(v01),
            self._config.robot_state_topic: self._dump_json(robot_payload),
            self._config.fixture_state_topic: self._dump_json(fixture_payload),
            self._config.execution_status_topic: self._dump_json(
                execution_payload
            ),
        }

    def dashboard_snapshot(self) -> DashboardSnapshot:
        """Build a :class:`DashboardSnapshot` from the current cell state."""
        message = self.build_state_message()
        return DashboardSnapshot.from_state_message(
            message,
            locks=self._coordinator.locks_snapshot(),
            latched_faults=self._state_machine.latched_faults,
            active_job_id=self._coordinator.active_job_id,
        )


# ---------------------------------------------------------------------------
# Thin rclpy node wrapper (lazy import, dependency-guarded)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Ros2Bindings:
    """Container for lazily imported ROS 2 Python symbols."""

    rclpy: Any
    Node: Any
    String: Any
    QoSProfile: Any
    ReliabilityPolicy: Any
    HistoryPolicy: Any


def _load_rclpy() -> Ros2Bindings:
    """Import ROS 2 Python packages lazily or raise :class:`Ros2UnavailableError`."""
    try:
        import rclpy  # type: ignore[import-not-found]
        from rclpy.node import Node  # type: ignore[import-not-found]
        from rclpy.qos import (  # type: ignore[import-not-found]
            HistoryPolicy,
            QoSProfile,
            ReliabilityPolicy,
        )
        from std_msgs.msg import String  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover - depends on ROS 2 installation
        raise Ros2UnavailableError(
            "ROS 2 Python runtime (rclpy) is not available in this environment. "
            "CellBridge operates in simulation-first mode without ROS 2; install "
            "a ROS 2 distribution (for example Humble or Jazzy) to use RclpyCellNode."
        ) from exc
    return Ros2Bindings(
        rclpy=rclpy,
        Node=Node,
        String=String,
        QoSProfile=QoSProfile,
        ReliabilityPolicy=ReliabilityPolicy,
        HistoryPolicy=HistoryPolicy,
    )


class RclpyCellNode:
    """Thin ``rclpy`` wrapper around :class:`CellBridge` (JSON ``String`` transport).

    The node never contains cell logic; it only wires publishers, subscriptions,
    and a timer to the pure-Python :class:`CellBridge`. ROS-specific payloads
    use ``std_msgs/msg/String`` JSON envelopes as the simulation-first fallback
    for custom ``ventek_msgs`` when those packages are unavailable.
    """

    def __init__(
        self,
        bridge: CellBridge,
        *,
        node_name: str = "ventek_cell_bridge",
        bindings: Optional[Ros2Bindings] = None,
    ) -> None:
        if not isinstance(bridge, CellBridge):
            raise TypeError(
                f"bridge must be a CellBridge; got {type(bridge).__name__}."
            )
        clean_name = _require_non_empty_str(node_name, name="node_name")
        if bindings is not None and not isinstance(bindings, Ros2Bindings):
            raise TypeError(
                f"bindings must be Ros2Bindings or None; "
                f"got {type(bindings).__name__}."
            )
        resolved = _load_rclpy() if bindings is None else bindings

        self._bridge: CellBridge = bridge
        self._bindings: Ros2Bindings = resolved
        self._String = resolved.String
        self._node = resolved.Node(clean_name)
        self._last_command_result: Optional[CommandResult] = None

        reliable_qos = resolved.QoSProfile(
            depth=10,
            history=resolved.HistoryPolicy.KEEP_LAST,
            reliability=resolved.ReliabilityPolicy.RELIABLE,
        )
        best_effort_qos = resolved.QoSProfile(
            depth=10,
            history=resolved.HistoryPolicy.KEEP_LAST,
            reliability=resolved.ReliabilityPolicy.BEST_EFFORT,
        )
        config = bridge.config
        self._publishers: dict[str, Any] = {
            config.state_topic: self._node.create_publisher(
                resolved.String, config.state_topic, reliable_qos
            ),
            config.robot_state_topic: self._node.create_publisher(
                resolved.String, config.robot_state_topic, best_effort_qos
            ),
            config.fixture_state_topic: self._node.create_publisher(
                resolved.String, config.fixture_state_topic, best_effort_qos
            ),
            config.execution_status_topic: self._node.create_publisher(
                resolved.String, config.execution_status_topic, reliable_qos
            ),
        }
        self._subscriptions: list[Any] = []
        autonomy_topic = INBOUND_TOPIC_BY_CHANNEL[AUTONOMY_COMMAND_CHANNEL]
        self._subscriptions.append(
            self._node.create_subscription(
                resolved.String,
                autonomy_topic,
                self._on_autonomy_command,
                10,
            )
        )
        for channel, topic in TELEMETRY_TOPIC_BY_CHANNEL.items():
            callback = self._make_telemetry_callback(channel)
            self._subscriptions.append(
                self._node.create_subscription(
                    resolved.String,
                    topic,
                    callback,
                    10,
                )
            )
        self._timer = self._node.create_timer(
            1.0 / bridge.config.publish_rate_hz,
            self._on_timer,
        )

    def _make_telemetry_callback(self, channel: str) -> Callable[[Any], None]:
        def _callback(message: Any) -> None:
            self._on_telemetry(channel, message)

        return _callback

    @property
    def bridge(self) -> CellBridge:
        """Return the underlying pure-Python cell bridge."""
        return self._bridge

    @property
    def node(self) -> Any:
        """Return the underlying ``rclpy.node.Node`` instance."""
        return self._node

    @property
    def publisher_topics(self) -> tuple[str, ...]:
        """Return the publisher topic names in creation order."""
        return tuple(self._publishers.keys())

    @property
    def subscription_topics(self) -> tuple[str, ...]:
        """Return the subscription topic names in creation order."""
        return (
            INBOUND_TOPIC_BY_CHANNEL[AUTONOMY_COMMAND_CHANNEL],
            *TELEMETRY_TOPIC_BY_CHANNEL.values(),
        )

    @property
    def last_command_result(self) -> Optional[CommandResult]:
        """Return the result of the most recent inbound autonomy command."""
        return self._last_command_result

    def publish_once(self) -> dict[str, str]:
        """Build and publish one snapshot on every outbound topic."""
        payloads = self._bridge.poll_outbound()
        for topic, payload in payloads.items():
            publisher = self._publishers.get(topic)
            if publisher is None:  # pragma: no cover - defensive
                raise BridgeError(f"No publisher registered for topic {topic!r}.")
            publisher.publish(self._String(data=payload))
        return payloads

    def _on_timer(self) -> None:
        try:
            self.publish_once()
        except Exception as exc:
            _logger.error(
                "Cell bridge publish failed: %s: %s", type(exc).__name__, exc
            )

    @staticmethod
    def _message_data(message: Any) -> Optional[Union[str, bytes, bytearray]]:
        data = getattr(message, "data", None)
        if isinstance(data, (str, bytes, bytearray)):
            return data
        return None

    def _on_autonomy_command(self, message: Any) -> None:
        data = self._message_data(message)
        if data is None:
            _logger.error("Ignoring autonomy command with non-text payload.")
            return
        try:
            self._last_command_result = self._bridge.handle_autonomy_command(data)
        except Exception as exc:
            _logger.error(
                "Failed to handle autonomy command: %s: %s",
                type(exc).__name__,
                exc,
            )

    def _on_telemetry(self, channel: str, message: Any) -> None:
        data = self._message_data(message)
        if data is None:
            _logger.error(
                "Ignoring telemetry message on channel %s with non-text payload.",
                channel,
            )
            return
        try:
            self._bridge.record_inbound(channel, data)
        except Exception as exc:
            _logger.error(
                "Failed to record telemetry on channel %s: %s: %s",
                channel,
                type(exc).__name__,
                exc,
            )

    def spin(self) -> None:
        """Block and spin the underlying node."""
        self._bindings.rclpy.spin(self._node)

    def spin_once(self, *, timeout_sec: Optional[float] = None) -> None:
        """Process one ROS callback cycle."""
        if timeout_sec is not None:
            if (
                isinstance(timeout_sec, bool)
                or not isinstance(timeout_sec, (int, float))
                or timeout_sec < 0.0
            ):
                raise ValueError("timeout_sec must be a non-negative number or None.")
        self._bindings.rclpy.spin_once(self._node, timeout_sec=timeout_sec)

    def destroy_node(self) -> None:
        """Destroy the underlying ROS node."""
        self._node.destroy_node()

    def __enter__(self) -> RclpyCellNode:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.destroy_node()


def create_ros_node(
    bridge: CellBridge,
    *,
    node_name: str = "ventek_cell_bridge",
    bindings: Optional[Ros2Bindings] = None,
) -> RclpyCellNode:
    """Construct an :class:`RclpyCellNode` or raise :class:`Ros2UnavailableError`."""
    return RclpyCellNode(bridge, node_name=node_name, bindings=bindings)


__all__ = [
    "DEFAULT_STATE_TOPIC",
    "DEFAULT_ROBOT_STATE_TOPIC",
    "DEFAULT_FIXTURE_STATE_TOPIC",
    "DEFAULT_EXECUTION_STATUS_TOPIC",
    "DEFAULT_EXECUTE_WELD_SERVICE",
    "DEFAULT_MOVE_FIXTURE_SERVICE",
    "DEFAULT_EMERGENCY_STOP_SERVICE",
    "TEAM2_SERVICE_NAMES",
    "AUTONOMY_COMMAND_CHANNEL",
    "INBOUND_TOPIC_BY_CHANNEL",
    "TEAM_BY_CHANNEL",
    "TELEMETRY_TOPIC_BY_CHANNEL",
    "CHANNEL_BY_INBOUND_TOPIC",
    "BridgeError",
    "BridgeSnapshotError",
    "UnknownTopicError",
    "Ros2UnavailableError",
    "BridgeConfig",
    "InboundMessage",
    "CellBridge",
    "Ros2Bindings",
    "RclpyCellNode",
    "create_ros_node",
]
