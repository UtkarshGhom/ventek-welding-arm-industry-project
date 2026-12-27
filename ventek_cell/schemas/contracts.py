"""Immutable Pydantic v2 data contracts aligned with VENTEK v0.1 schemas."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Annotated, Any, Final, Literal, Optional, Union

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    StrictBool,
    StringConstraints,
    field_validator,
    model_validator,
)

from ventek_cell.schemas.enums import (
    CellState,
    ClampState,
    CommandAction,
    CommandStatus,
    DataQuality,
    FaultCode,
    FixtureState,
    RobotOperationalState,
    ValidationStatus,
    WaypointPhase,
)

SCHEMA_VERSION: Final[Literal["0.1"]] = "0.1"
PRODUCER_ID: Final[Literal["team2"]] = "team2"
QUATERNION_NORM_TOL: Final[float] = 1e-3


def _reject_bool(value: Any) -> Any:
    """Reject boolean values where numeric int/float values are required."""
    if isinstance(value, bool):
        raise ValueError("Boolean value is not allowed for numeric fields.")
    return value


def _require_datetime_or_str(value: Any) -> Any:
    """Reject raw epoch int/float/bool values and numeric strings for datetimes."""
    if not isinstance(value, (datetime, str)):
        raise ValueError(
            "Datetime must be a timezone-aware datetime or ISO-8601 string."
        )
    if isinstance(value, str):
        try:
            float(value)
        except ValueError:
            pass
        else:
            raise ValueError(
                "Datetime must be an ISO-8601 string, not a numeric timestamp."
            )
    return value


def _validate_utc_datetime(value: datetime) -> datetime:
    """Reject naive datetimes and normalize aware datetimes to UTC."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Datetime must be timezone-aware (UTC).")
    return value.astimezone(timezone.utc)


def format_utc_ms(value: datetime) -> str:
    """Format a timezone-aware datetime as ISO-8601 UTC millisecond string."""
    utc_dt = _validate_utc_datetime(value)
    return utc_dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _validate_unit_quaternion(
    x: float,
    y: float,
    z: float,
    w: float,
    tol: float = QUATERNION_NORM_TOL,
) -> None:
    """Ensure quaternion components are finite and within unit-norm tolerance."""
    if not (
        math.isfinite(x)
        and math.isfinite(y)
        and math.isfinite(z)
        and math.isfinite(w)
    ):
        raise ValueError("Quaternion components must be finite numbers.")
    norm = math.hypot(x, y, z, w)
    if not math.isfinite(norm) or abs(norm - 1.0) > tol:
        raise ValueError(
            f"Quaternion must be unit-norm within tolerance {tol}; got norm={norm}."
        )


NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
NonBoolInt = Annotated[int, BeforeValidator(_reject_bool)]
NonNegInt = Annotated[int, BeforeValidator(_reject_bool), Field(ge=0)]
FiniteFloat = Annotated[
    float,
    BeforeValidator(_reject_bool),
    Field(allow_inf_nan=False),
]
NonNegFloat = Annotated[
    float,
    BeforeValidator(_reject_bool),
    Field(ge=0.0, allow_inf_nan=False),
]
PosFloat = Annotated[
    float,
    BeforeValidator(_reject_bool),
    Field(gt=0.0, allow_inf_nan=False),
]
ScalarValue = Union[str, StrictBool, NonBoolInt, FiniteFloat, None]
UtcDatetime = Annotated[
    datetime,
    BeforeValidator(_require_datetime_or_str),
    AfterValidator(_validate_utc_datetime),
    PlainSerializer(format_utc_ms, return_type=str, when_used="json"),
]


class ContractBase(BaseModel):
    """Strict, immutable base model for all Team 2 contract payloads.

    Attribute reassignment is forbidden via ``frozen=True`` and all sequence
    fields use immutable ``tuple`` containers. Mapping fields (``metadata``,
    ``readings``) remain shallow-frozen Pydantic ``dict`` attributes.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
    )


class UnitsSpec(ContractBase):
    """Canonical SI units contract."""

    position: Literal["m"] = "m"
    angle: Literal["rad"] = "rad"
    time: Literal["s"] = "s"


class QuaternionXYZW(ContractBase):
    """Unit-norm quaternion in (x, y, z, w) order."""

    x: FiniteFloat
    y: FiniteFloat
    z: FiniteFloat
    w: FiniteFloat

    @model_validator(mode="after")
    def _check_unit_norm(self) -> QuaternionXYZW:
        _validate_unit_quaternion(self.x, self.y, self.z, self.w)
        return self

    def as_list(self) -> list[float]:
        """Return quaternion components as [x, y, z, w]."""
        return [self.x, self.y, self.z, self.w]


class Pose3D(ContractBase):
    """3D pose expressed in a named coordinate frame with SI units."""

    position_m: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    orientation_xyzw: QuaternionXYZW
    frame_id: NonEmptyStr


class PayloadTimestamps(ContractBase):
    """Lifecycle timestamps with monotonic non-decreasing invariant."""

    sample_time: UtcDatetime
    publish_time: UtcDatetime
    arrival_time: UtcDatetime
    execution_time: Optional[UtcDatetime] = None
    completion_time: Optional[UtcDatetime] = None

    @model_validator(mode="after")
    def _check_temporal_invariants(self) -> PayloadTimestamps:
        if self.completion_time is not None and self.execution_time is None:
            raise ValueError(
                "completion_time cannot be set when execution_time is None."
            )

        ordered: list[tuple[str, datetime]] = [
            ("sample_time", self.sample_time),
            ("publish_time", self.publish_time),
            ("arrival_time", self.arrival_time),
        ]
        if self.execution_time is not None:
            ordered.append(("execution_time", self.execution_time))
        if self.completion_time is not None:
            ordered.append(("completion_time", self.completion_time))

        for (prev_name, prev_ts), (curr_name, curr_ts) in zip(
            ordered, ordered[1:]
        ):
            if curr_ts < prev_ts:
                raise ValueError(
                    f"Timestamps must be monotonically non-decreasing: "
                    f"{prev_name} ({format_utc_ms(prev_ts)}) > "
                    f"{curr_name} ({format_utc_ms(curr_ts)})."
                )
        return self


class DataQualityReport(ContractBase):
    """Structured data quality assessment for a message or sensor frame."""

    quality: DataQuality = DataQuality.OK
    is_stale: bool = False
    sequence_gap_detected: bool = False
    expected_seq: Optional[NonNegInt] = None
    actual_seq: Optional[NonNegInt] = None
    age_s: Optional[NonNegFloat] = None
    reasons: tuple[NonEmptyStr, ...] = ()

    @model_validator(mode="after")
    def _check_quality_invariants(self) -> DataQualityReport:
        if (self.expected_seq is None) != (self.actual_seq is None):
            raise ValueError(
                "expected_seq and actual_seq must both be set or both be None."
            )
        if self.expected_seq is not None and self.actual_seq is not None:
            has_gap = self.expected_seq != self.actual_seq
            if self.sequence_gap_detected != has_gap:
                raise ValueError(
                    f"sequence_gap_detected ({self.sequence_gap_detected}) must "
                    f"match expected_seq != actual_seq ({has_gap})."
                )
        if (self.is_stale or self.sequence_gap_detected) and (
            self.quality == DataQuality.OK
        ):
            raise ValueError(
                "quality cannot be OK when is_stale or sequence_gap_detected is True."
            )
        if self.quality != DataQuality.OK and not self.reasons:
            raise ValueError(
                "reasons must be non-empty when quality is not OK."
            )
        return self


class RobotStatePayload(ContractBase):
    """Robot kinematic and operational state aligned with v0.1 cell_state."""

    robot_state: RobotOperationalState
    joint_names: tuple[NonEmptyStr, ...] = Field(min_length=1)
    joint_positions_rad: tuple[FiniteFloat, ...]
    tcp_position_m: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    tcp_orientation_xyzw: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]

    @field_validator("tcp_orientation_xyzw", mode="after")
    @classmethod
    def _check_tcp_orientation(
        cls,
        value: tuple[float, float, float, float],
    ) -> tuple[float, float, float, float]:
        _validate_unit_quaternion(*value)
        return value

    @model_validator(mode="after")
    def _check_joints(self) -> RobotStatePayload:
        if len(set(self.joint_names)) != len(self.joint_names):
            raise ValueError("joint_names must not contain duplicates.")
        if len(self.joint_positions_rad) != len(self.joint_names):
            raise ValueError(
                f"joint_positions_rad length ({len(self.joint_positions_rad)}) "
                f"must match joint_names length ({len(self.joint_names)})."
            )
        return self


class FixtureStatePayload(ContractBase):
    """Rotary fixture state aligned with v0.1 cell_state."""

    state: FixtureState
    angle_rad: FiniteFloat


class ClampStatePayload(ContractBase):
    """Workholding clamp state aligned with v0.1 cell_state."""

    state: ClampState
    engaged_count: Optional[NonNegInt] = None


class ProcessStatePayload(ContractBase):
    """Welding process telemetry aligned with v0.1 cell_state."""

    welding_active: bool
    current_A: Optional[NonNegFloat] = None
    voltage_V: Optional[NonNegFloat] = None
    travel_speed_m_s: Optional[NonNegFloat] = None


class SafetyStatePayload(ContractBase):
    """PLC and E-stop safety interlock state."""

    plc_ok: bool
    estop_active: bool
    faults: tuple[NonEmptyStr, ...] = ()
    fault_codes: tuple[FaultCode, ...] = ()


class CommandAck(ContractBase):
    """Acknowledgement record for a processed orchestration command."""

    decision_id: NonEmptyStr
    status: CommandStatus
    message: str
    fault_code: FaultCode = FaultCode.NONE
    timestamp: Optional[UtcDatetime] = None


class TrajectoryWaypoint(ContractBase):
    """Single trajectory waypoint aligned with v0.1 trajectory schema."""

    time_from_start_s: NonNegFloat
    joint_positions_rad: tuple[FiniteFloat, ...] = Field(min_length=1)
    tcp_position_m: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    tcp_orientation_xyzw: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]
    phase: WaypointPhase

    @field_validator("tcp_orientation_xyzw", mode="after")
    @classmethod
    def _check_tcp_orientation(
        cls,
        value: tuple[float, float, float, float],
    ) -> tuple[float, float, float, float]:
        _validate_unit_quaternion(*value)
        return value


class TrajectoryValidation(ContractBase):
    """Trajectory validation check summary aligned with v0.1 trajectory schema."""

    ik: ValidationStatus
    joint_limits: ValidationStatus
    singularity: ValidationStatus
    collision: ValidationStatus
    velocity_acceleration: ValidationStatus
    torque: ValidationStatus


class CellCommand(ContractBase):
    """Inbound supervisory command sent to Team 2 orchestration."""

    schema_version: Literal["0.1"] = SCHEMA_VERSION
    decision_id: NonEmptyStr
    seq: NonNegInt
    action: CommandAction
    frame_id: NonEmptyStr
    units: UnitsSpec = Field(default_factory=UnitsSpec)
    timestamps: PayloadTimestamps
    data_quality: DataQualityReport = Field(default_factory=DataQualityReport)
    timeout_s: PosFloat
    target_fixture_angle_rad: Optional[FiniteFloat] = None
    trajectory_ref: Optional[NonEmptyStr] = None
    job_id: Optional[NonEmptyStr] = None
    human_confirmed: bool = False
    source: NonEmptyStr = "team1"
    metadata: dict[str, ScalarValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_action_requirements(self) -> CellCommand:
        if (
            self.action == CommandAction.ROTATE_FIXTURE
            and self.target_fixture_angle_rad is None
        ):
            raise ValueError(
                "ROTATE_FIXTURE command requires target_fixture_angle_rad."
            )
        if (
            self.action == CommandAction.EXECUTE_WELD
            and self.trajectory_ref is None
        ):
            raise ValueError(
                "EXECUTE_WELD command requires trajectory_ref."
            )
        if self.action == CommandAction.LOAD_JOB and self.job_id is None:
            raise ValueError("LOAD_JOB command requires job_id.")
        return self


class SensorFrame(ContractBase):
    """Timestamped, quality-annotated sensor frame consumed by Team 2."""

    schema_version: Literal["0.1"] = SCHEMA_VERSION
    producer: NonEmptyStr
    sensor_id: NonEmptyStr
    seq: NonNegInt
    frame_id: NonEmptyStr
    units: UnitsSpec = Field(default_factory=UnitsSpec)
    timestamps: PayloadTimestamps
    data_quality: DataQualityReport
    pose: Optional[Pose3D] = None
    readings: dict[str, ScalarValue] = Field(default_factory=dict)
    is_simulated: bool = False

    @model_validator(mode="after")
    def _check_pose_frame(self) -> SensorFrame:
        if self.pose is not None and self.pose.frame_id != self.frame_id:
            raise ValueError(
                f"pose.frame_id ({self.pose.frame_id!r}) must match "
                f"frame_id ({self.frame_id!r})."
            )
        return self


class CellStateMessage(ContractBase):
    """Canonical Team 2 cell state message with v0.1 projection helper."""

    schema_version: Literal["0.1"] = SCHEMA_VERSION
    producer: Literal["team2"] = PRODUCER_ID
    timestamp: UtcDatetime
    seq: NonNegInt
    frame_id: NonEmptyStr
    units: UnitsSpec = Field(default_factory=UnitsSpec)
    valid: bool
    cell_state: CellState
    timestamps: PayloadTimestamps
    data_quality: DataQualityReport
    robot: RobotStatePayload
    fixture: FixtureStatePayload
    clamps: ClampStatePayload
    process: ProcessStatePayload
    safety: SafetyStatePayload
    last_command: CommandAck
    active_fault: FaultCode = FaultCode.NONE

    @model_validator(mode="after")
    def _check_state_invariants(self) -> CellStateMessage:
        if self.data_quality.quality == DataQuality.INVALID and self.valid:
            raise ValueError(
                "valid must be False when data_quality.quality is INVALID."
            )
        if self.safety.estop_active or not self.safety.plc_ok:
            if self.cell_state != CellState.FAULT:
                raise ValueError(
                    "cell_state must be FAULT when estop_active is True or plc_ok is False."
                )
            if (
                self.active_fault == FaultCode.NONE
                and not self.safety.faults
                and not self.safety.fault_codes
            ):
                raise ValueError(
                    "At least one fault indicator (active_fault, safety.faults, "
                    "or safety.fault_codes) must be set when estop_active is True "
                    "or plc_ok is False."
                )
        return self

    def to_v01_cell_state_dict(self) -> dict[str, Any]:
        """Project this message to the exact frozen v0.1 cell_state.schema.json dict."""
        merged_faults = list(
            dict.fromkeys(
                [
                    *self.safety.faults,
                    *(code.value for code in self.safety.fault_codes),
                ]
            )
        )
        return {
            "schema_version": self.schema_version,
            "producer": self.producer,
            "timestamp": format_utc_ms(self.timestamp),
            "seq": self.seq,
            "frame_id": self.frame_id,
            "valid": self.valid,
            "robot": {
                "robot_state": self.robot.robot_state.value,
                "joint_names": list(self.robot.joint_names),
                "joint_positions_rad": list(self.robot.joint_positions_rad),
                "tcp_position_m": list(self.robot.tcp_position_m),
                "tcp_orientation_xyzw": list(self.robot.tcp_orientation_xyzw),
            },
            "fixture": {
                "state": self.fixture.state.value,
                "angle_rad": self.fixture.angle_rad,
            },
            "clamps": {
                "state": self.clamps.state.value,
            },
            "process": {
                "welding_active": self.process.welding_active,
                "current_A": self.process.current_A,
                "voltage_V": self.process.voltage_V,
                "travel_speed_m_s": self.process.travel_speed_m_s,
            },
            "safety": {
                "plc_ok": self.safety.plc_ok,
                "estop_active": self.safety.estop_active,
                "faults": merged_faults,
            },
            "last_command": {
                "decision_id": self.last_command.decision_id,
                "status": self.last_command.status.value,
                "message": self.last_command.message,
            },
        }


class AuditEvent(ContractBase):
    """Append-only structured audit record emitted by Team 2."""

    schema_version: Literal["0.1"] = SCHEMA_VERSION
    event_id: NonEmptyStr
    timestamp: UtcDatetime
    event_type: NonEmptyStr
    cell_state: CellState
    fault_code: FaultCode = FaultCode.NONE
    decision_id: Optional[NonEmptyStr] = None
    frame_id: NonEmptyStr
    message: str
    data_quality: DataQuality = DataQuality.OK


__all__ = [
    "SCHEMA_VERSION",
    "PRODUCER_ID",
    "QUATERNION_NORM_TOL",
    "NonEmptyStr",
    "NonBoolInt",
    "NonNegInt",
    "FiniteFloat",
    "NonNegFloat",
    "PosFloat",
    "ScalarValue",
    "UtcDatetime",
    "format_utc_ms",
    "ContractBase",
    "UnitsSpec",
    "QuaternionXYZW",
    "Pose3D",
    "PayloadTimestamps",
    "DataQualityReport",
    "RobotStatePayload",
    "FixtureStatePayload",
    "ClampStatePayload",
    "ProcessStatePayload",
    "SafetyStatePayload",
    "CommandAck",
    "TrajectoryWaypoint",
    "TrajectoryValidation",
    "CellCommand",
    "SensorFrame",
    "CellStateMessage",
    "AuditEvent",
]
