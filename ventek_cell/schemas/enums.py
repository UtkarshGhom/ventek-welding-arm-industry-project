"""Canonical enumerations for Team 2 cell orchestration contracts.

All enums inherit from ``(str, Enum)`` for Python 3.10+ compatibility.
In Python 3.11+, ``str(member)`` returns ``"EnumClass.MEMBER"`` rather than
the wire value; always use ``member.value`` when serializing to plain strings.
"""

from __future__ import annotations

from enum import Enum


class CellState(str, Enum):
    """Top-level deterministic FSM states for the Ventek welding cell."""

    INITIALIZING = "INITIALIZING"
    SAFE_IDLE = "SAFE_IDLE"
    READY = "READY"
    SCANNING = "SCANNING"
    ROTATING_FIXTURE = "ROTATING_FIXTURE"
    EXECUTING = "EXECUTING"
    COMPLETE = "COMPLETE"
    PAUSED = "PAUSED"
    FAULT = "FAULT"


class FaultCode(str, Enum):
    """Canonical fault and rejection codes produced by Team 2."""

    NONE = "NONE"
    ESTOP_ACTIVE = "ESTOP_ACTIVE"
    PLC_SAFETY_FAULT = "PLC_SAFETY_FAULT"
    COLLISION_DETECTED = "COLLISION_DETECTED"
    SENSOR_STALE = "SENSOR_STALE"
    SENSOR_INVALID = "SENSOR_INVALID"
    SEQUENCE_GAP = "SEQUENCE_GAP"
    COMMAND_TIMEOUT = "COMMAND_TIMEOUT"
    COMMAND_EXPIRED = "COMMAND_EXPIRED"
    ILLEGAL_TRANSITION = "ILLEGAL_TRANSITION"
    DUPLICATE_COMMAND = "DUPLICATE_COMMAND"
    CLAMP_INTERLOCK_OPEN = "CLAMP_INTERLOCK_OPEN"
    FIXTURE_NOT_LOCKED = "FIXTURE_NOT_LOCKED"
    ROBOT_NOT_READY = "ROBOT_NOT_READY"
    TRAJECTORY_OUT_OF_BOUNDS = "TRAJECTORY_OUT_OF_BOUNDS"
    HEARTBEAT_LOST = "HEARTBEAT_LOST"
    SCHEMA_VALIDATION_ERROR = "SCHEMA_VALIDATION_ERROR"
    UNKNOWN_FAULT = "UNKNOWN_FAULT"


class DataQuality(str, Enum):
    """Data quality classification for sensor frames, commands, and cell state."""

    OK = "OK"
    DEGRADED = "DEGRADED"
    INVALID = "INVALID"


class RobotOperationalState(str, Enum):
    """Frozen v0.1 robot operational state enum."""

    IDLE = "idle"
    MOVING = "moving"
    WELDING = "welding"
    PAUSED = "paused"
    FAULT = "fault"
    HOMING = "homing"


class FixtureState(str, Enum):
    """Frozen v0.1 fixture state enum."""

    LOCKED = "locked"
    UNLOCKED = "unlocked"
    MOVING = "moving"
    ERROR = "error"


class ClampState(str, Enum):
    """Frozen v0.1 clamp state enum."""

    LOCKED = "locked"
    UNLOCKED = "unlocked"
    ERROR = "error"


class CommandStatus(str, Enum):
    """Frozen v0.1 command acknowledgement lifecycle status."""

    ACCEPTED = "accepted"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMED_OUT = "timed_out"


class CommandAction(str, Enum):
    """Supported cell orchestration command actions."""

    LOAD_JOB = "load_job"
    SCAN = "scan"
    ROTATE_FIXTURE = "rotate_fixture"
    EXECUTE_WELD = "execute_weld"
    PAUSE = "pause"
    RESUME = "resume"
    RESET_FAULT = "reset_fault"
    ABORT = "abort"


class WaypointPhase(str, Enum):
    """Frozen v0.1 trajectory waypoint phase enum."""

    APPROACH = "APPROACH"
    WELD = "WELD"
    RETREAT = "RETREAT"
    TRANSFER = "TRANSFER"


class ValidationStatus(str, Enum):
    """Frozen v0.1 trajectory validation check status enum."""

    PASS = "PASS"
    FAIL = "FAIL"
    NOT_RUN = "NOT_RUN"
    NOT_AVAILABLE = "NOT_AVAILABLE"


__all__ = [
    "CellState",
    "FaultCode",
    "DataQuality",
    "RobotOperationalState",
    "FixtureState",
    "ClampState",
    "CommandStatus",
    "CommandAction",
    "WaypointPhase",
    "ValidationStatus",
]
