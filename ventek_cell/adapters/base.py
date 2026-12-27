"""Abstract adapter interfaces, exceptions, and snapshot models for Team 2.

Defines the hardware-agnostic boundary between cell orchestration and concrete
robot, fixture/clamp, PLC safety (strictly read-only), and sensor adapters.
Values for default constants are aligned with ``ventek_cell/config/cell_config.yaml``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import datetime
from typing import Final, Optional

from pydantic import StrictBool, model_validator

from ventek_cell.schemas.contracts import (
    ClampStatePayload,
    ContractBase,
    DataQualityReport,
    FiniteFloat,
    FixtureStatePayload,
    NonEmptyStr,
    NonNegFloat,
    NonNegInt,
    Pose3D,
    PosFloat,
    RobotStatePayload,
    SafetyStatePayload,
    SensorFrame,
    TrajectoryWaypoint,
    UtcDatetime,
)
from ventek_cell.schemas.enums import ClampState, DataQuality, FaultCode

DEFAULT_JOINT_NAMES: Final[tuple[str, ...]] = (
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6",
)
DEFAULT_HOME_POSITION_RAD: Final[tuple[float, ...]] = (
    0.0,
    -1.571,
    1.571,
    0.0,
    0.0,
    0.0,
)
DEFAULT_FRAME_ID: Final[str] = "robot_base"
DEFAULT_CLAMP_COUNT: Final[int] = 4
DEFAULT_FIXTURE_ANGLE_MIN_RAD: Final[float] = -3.141592
DEFAULT_FIXTURE_ANGLE_MAX_RAD: Final[float] = 3.141592
# Local software default (no matching key in cell_config.yaml).
DEFAULT_FIXTURE_ANGLE_TOL_RAD: Final[float] = 1e-3
DEFAULT_SENSOR_STALE_TIMEOUT_S: Final[float] = 0.5
DEFAULT_PLC_TIMEOUT_S: Final[float] = 0.5


class AdapterError(Exception):
    """Base exception raised by hardware and simulation adapters."""

    def __init__(
        self,
        message: str,
        fault_code: FaultCode = FaultCode.UNKNOWN_FAULT,
        *,
        adapter_name: str = "",
    ) -> None:
        self.message = message
        self.fault_code = fault_code
        self.adapter_name = adapter_name
        super().__init__(message)


class RobotAdapterError(AdapterError):
    """Exception raised by :class:`RobotAdapter` implementations."""

    def __init__(
        self,
        message: str,
        fault_code: FaultCode = FaultCode.ROBOT_NOT_READY,
        *,
        adapter_name: str = "robot",
    ) -> None:
        super().__init__(
            message=message,
            fault_code=fault_code,
            adapter_name=adapter_name,
        )


class FixtureClampError(AdapterError):
    """Exception raised by :class:`FixtureClampAdapter` implementations."""

    def __init__(
        self,
        message: str,
        fault_code: FaultCode = FaultCode.FIXTURE_NOT_LOCKED,
        *,
        adapter_name: str = "fixture_clamp",
    ) -> None:
        super().__init__(
            message=message,
            fault_code=fault_code,
            adapter_name=adapter_name,
        )


class PLCSafetyReadError(AdapterError):
    """Exception raised by :class:`PLCSafetyAdapter` implementations on read errors."""

    def __init__(
        self,
        message: str,
        fault_code: FaultCode = FaultCode.PLC_SAFETY_FAULT,
        *,
        adapter_name: str = "plc_safety",
    ) -> None:
        super().__init__(
            message=message,
            fault_code=fault_code,
            adapter_name=adapter_name,
        )


class SensorAdapterError(AdapterError):
    """Exception raised by :class:`SensorAggregator` implementations."""

    def __init__(
        self,
        message: str,
        fault_code: FaultCode = FaultCode.SENSOR_INVALID,
        *,
        adapter_name: str = "sensor_aggregator",
    ) -> None:
        super().__init__(
            message=message,
            fault_code=fault_code,
            adapter_name=adapter_name,
        )


class FixtureClampSnapshot(ContractBase):
    """Immutable combined snapshot of rotary fixture and workholding clamps."""

    fixture: FixtureStatePayload
    clamps: ClampStatePayload
    clamp_states: tuple[ClampState, ...] = ()
    angle_tolerance_rad: PosFloat = DEFAULT_FIXTURE_ANGLE_TOL_RAD
    target_angle_rad: Optional[FiniteFloat] = None
    timestamp: UtcDatetime

    @model_validator(mode="after")
    def _check_clamp_counts(self) -> FixtureClampSnapshot:
        if self.clamp_states:
            if ClampState.ERROR in self.clamp_states:
                expected_state = ClampState.ERROR
            elif all(state == ClampState.LOCKED for state in self.clamp_states):
                expected_state = ClampState.LOCKED
            else:
                expected_state = ClampState.UNLOCKED
            if self.clamps.state != expected_state:
                raise ValueError(
                    f"clamps.state ({self.clamps.state.value}) must match aggregate "
                    f"clamp_states ({expected_state.value})."
                )
            if self.clamps.engaged_count is not None:
                locked_count = sum(
                    1 for state in self.clamp_states if state == ClampState.LOCKED
                )
                if self.clamps.engaged_count != locked_count:
                    raise ValueError(
                        f"clamps.engaged_count ({self.clamps.engaged_count}) must match "
                        f"LOCKED count in clamp_states ({locked_count})."
                    )
        return self


class PLCSafetySnapshot(ContractBase):
    """Immutable read-only snapshot of PLC safety interlock and E-stop signals."""

    safety: SafetyStatePayload
    estop_ok: StrictBool
    guard_closed: StrictBool
    safety_relay_ok: StrictBool
    interlocks_ok: StrictBool
    plc_heartbeat_ok: StrictBool
    seq: NonNegInt = 0
    timestamp: UtcDatetime

    @model_validator(mode="after")
    def _check_safety_consistency(self) -> PLCSafetySnapshot:
        if self.estop_ok == self.safety.estop_active:
            raise ValueError(
                f"estop_ok ({self.estop_ok}) must be the logical inverse of "
                f"safety.estop_active ({self.safety.estop_active})."
            )
        signal_states = (
            ("estop_ok", self.estop_ok),
            ("guard_closed", self.guard_closed),
            ("safety_relay_ok", self.safety_relay_ok),
            ("interlocks_ok", self.interlocks_ok),
            ("plc_heartbeat_ok", self.plc_heartbeat_ok),
        )
        unhealthy = [name for name, ok in signal_states if not ok]
        if self.safety.plc_ok and unhealthy:
            raise ValueError(
                "safety.plc_ok cannot be True when safety signals are unhealthy: "
                f"{', '.join(unhealthy)}."
            )
        return self

    @property
    def is_healthy(self) -> bool:
        """Return ``True`` only when all PLC safety signals and payload flags are healthy."""
        return (
            self.safety.plc_ok
            and not self.safety.estop_active
            and self.estop_ok
            and self.guard_closed
            and self.safety_relay_ok
            and self.interlocks_ok
            and self.plc_heartbeat_ok
            and not self.safety.faults
            and not self.safety.fault_codes
        )


class TrajectoryExecutionResult(ContractBase):
    """Immutable outcome record for an executed robot trajectory."""

    trajectory_ref: NonEmptyStr
    waypoints_executed: NonNegInt
    final_state: RobotStatePayload
    duration_s: NonNegFloat
    completed: StrictBool = True
    message: str = ""
    timestamp: UtcDatetime


class SensorSnapshot(ContractBase):
    """Immutable snapshot of the latest frame and quality status for a sensor."""

    sensor_id: NonEmptyStr
    frame: Optional[SensorFrame] = None
    data_quality: DataQualityReport
    last_seq: Optional[NonNegInt] = None
    last_sample_time: Optional[UtcDatetime] = None
    age_s: Optional[NonNegFloat] = None
    timestamp: UtcDatetime

    @model_validator(mode="after")
    def _check_sensor_consistency(self) -> SensorSnapshot:
        if self.frame is None:
            if self.data_quality.quality == DataQuality.OK:
                raise ValueError(
                    "data_quality.quality cannot be OK when frame is None."
                )
        else:
            if self.frame.sensor_id != self.sensor_id:
                raise ValueError(
                    f"frame.sensor_id ({self.frame.sensor_id!r}) must match "
                    f"sensor_id ({self.sensor_id!r})."
                )
            if self.last_seq is not None and self.last_seq != self.frame.seq:
                raise ValueError(
                    f"last_seq ({self.last_seq}) must match "
                    f"frame.seq ({self.frame.seq})."
                )
            if (
                self.last_sample_time is not None
                and self.last_sample_time != self.frame.timestamps.sample_time
            ):
                raise ValueError(
                    "last_sample_time must match frame.timestamps.sample_time."
                )
        if (
            self.age_s is not None
            and self.data_quality.age_s is not None
            and not math.isclose(
                self.age_s,
                self.data_quality.age_s,
                abs_tol=1e-9,
            )
        ):
            raise ValueError(
                f"age_s ({self.age_s}) must match "
                f"data_quality.age_s ({self.data_quality.age_s})."
            )
        return self


class RobotAdapter(ABC):
    """Abstract interface for robot manipulator state and motion execution."""

    @abstractmethod
    def get_state(self) -> RobotStatePayload:
        """Return the current robot kinematic and operational state."""

    @abstractmethod
    def move_joints(
        self,
        target_positions_rad: Sequence[float],
        *,
        velocity_scale: float = 1.0,
        timeout_s: Optional[float] = None,
    ) -> RobotStatePayload:
        """Move joints to ``target_positions_rad`` and return the resulting state."""

    @abstractmethod
    def move_tcp(
        self,
        target_pose: Pose3D,
        *,
        velocity_scale: float = 1.0,
        timeout_s: Optional[float] = None,
    ) -> RobotStatePayload:
        """Move the tool center point to ``target_pose`` and return the resulting state."""

    @abstractmethod
    def execute_trajectory(
        self,
        trajectory_ref: str,
        waypoints: Sequence[TrajectoryWaypoint],
        *,
        timeout_s: Optional[float] = None,
    ) -> TrajectoryExecutionResult:
        """Execute a validated sequence of waypoints and return the outcome record."""

    @abstractmethod
    def safe_stop(
        self,
        reason: str = "safe stop requested",
    ) -> RobotStatePayload:
        """Halt robot motion safely and return the resulting state."""

    @abstractmethod
    def is_at_safe_clearance(self) -> bool:
        """Return ``True`` when the robot is verified clear of the fixture envelope."""

    @abstractmethod
    def is_ready(self) -> bool:
        """Return ``True`` when the robot is ready to accept motion commands."""


class FixtureClampAdapter(ABC):
    """Abstract interface for rotary fixture indexing and workholding clamps."""

    @abstractmethod
    def get_fixture_state(self) -> FixtureStatePayload:
        """Return the current rotary fixture state and angle."""

    @abstractmethod
    def get_clamp_state(self) -> ClampStatePayload:
        """Return the current aggregate workholding clamp state."""

    @abstractmethod
    def get_snapshot(self) -> FixtureClampSnapshot:
        """Return an atomic snapshot of fixture and clamp state."""

    @abstractmethod
    def rotate_to(
        self,
        target_angle_rad: float,
        *,
        speed_rad_s: Optional[float] = None,
        timeout_s: Optional[float] = None,
    ) -> FixtureStatePayload:
        """Rotate the fixture to ``target_angle_rad`` and return the resulting state."""

    @abstractmethod
    def verify_angle(
        self,
        expected_angle_rad: float,
        *,
        tolerance_rad: float = DEFAULT_FIXTURE_ANGLE_TOL_RAD,
    ) -> bool:
        """Return ``True`` if the fixture angle is within ``tolerance_rad`` of expected."""

    @abstractmethod
    def lock_clamps(
        self,
        *,
        timeout_s: Optional[float] = None,
    ) -> ClampStatePayload:
        """Engage all workholding clamps and return the resulting state."""

    @abstractmethod
    def unlock_clamps(
        self,
        *,
        timeout_s: Optional[float] = None,
    ) -> ClampStatePayload:
        """Release all workholding clamps and return the resulting state."""

    @abstractmethod
    def are_clamps_locked(self) -> bool:
        """Return ``True`` when all required workholding clamps are locked."""


class PLCSafetyAdapter(ABC):
    """Strictly read-only abstract interface for PLC safety telemetry."""

    @abstractmethod
    def read_safety_state(self) -> PLCSafetySnapshot:
        """Read and return a full immutable snapshot of PLC safety status."""

    @abstractmethod
    def read_safety_payload(self) -> SafetyStatePayload:
        """Read and return the canonical :class:`SafetyStatePayload`."""

    @abstractmethod
    def is_estop_active(self) -> bool:
        """Return ``True`` if the emergency stop circuit is currently active."""

    @abstractmethod
    def is_guard_closed(self) -> bool:
        """Return ``True`` if the safety guard interlock reports closed."""

    @abstractmethod
    def is_safety_relay_ok(self) -> bool:
        """Return ``True`` if the safety relay circuit reports healthy."""

    @abstractmethod
    def are_interlocks_ok(self) -> bool:
        """Return ``True`` if all monitored safety interlocks report healthy."""

    @abstractmethod
    def is_plc_healthy(self) -> bool:
        """Return ``True`` if the PLC reports healthy with no active safety faults."""


class SensorAggregator(ABC):
    """Abstract interface for timestamped sensor ingestion and quality tracking."""

    @abstractmethod
    def record_frame(self, frame: SensorFrame) -> DataQualityReport:
        """Ingest ``frame``, update sequence/freshness tracking, and return quality."""

    @abstractmethod
    def get_latest_frame(self, sensor_id: str) -> Optional[SensorFrame]:
        """Return the most recent frame recorded for ``sensor_id``, if any."""

    @abstractmethod
    def get_data_quality(
        self,
        sensor_id: str,
        *,
        now: Optional[datetime] = None,
    ) -> DataQualityReport:
        """Return the current :class:`DataQualityReport` for ``sensor_id``."""

    @abstractmethod
    def is_fresh(
        self,
        sensor_id: str,
        *,
        max_age_s: Optional[float] = None,
        now: Optional[datetime] = None,
    ) -> bool:
        """Return ``True`` if ``sensor_id`` has a frame within ``max_age_s``."""

    @abstractmethod
    def get_snapshot(
        self,
        sensor_id: str,
        *,
        now: Optional[datetime] = None,
    ) -> SensorSnapshot:
        """Return an immutable snapshot of ``sensor_id`` and its quality status."""

    @abstractmethod
    def get_overall_quality(
        self,
        *,
        now: Optional[datetime] = None,
    ) -> DataQualityReport:
        """Return aggregated data quality across all registered sensors."""

    @abstractmethod
    def list_sensor_ids(self) -> tuple[str, ...]:
        """Return the tuple of known sensor identifiers in deterministic order."""


__all__ = [
    "DEFAULT_JOINT_NAMES",
    "DEFAULT_HOME_POSITION_RAD",
    "DEFAULT_FRAME_ID",
    "DEFAULT_CLAMP_COUNT",
    "DEFAULT_FIXTURE_ANGLE_MIN_RAD",
    "DEFAULT_FIXTURE_ANGLE_MAX_RAD",
    "DEFAULT_FIXTURE_ANGLE_TOL_RAD",
    "DEFAULT_SENSOR_STALE_TIMEOUT_S",
    "DEFAULT_PLC_TIMEOUT_S",
    "AdapterError",
    "RobotAdapterError",
    "FixtureClampError",
    "PLCSafetyReadError",
    "SensorAdapterError",
    "FixtureClampSnapshot",
    "PLCSafetySnapshot",
    "TrajectoryExecutionResult",
    "SensorSnapshot",
    "RobotAdapter",
    "FixtureClampAdapter",
    "PLCSafetyAdapter",
    "SensorAggregator",
]
