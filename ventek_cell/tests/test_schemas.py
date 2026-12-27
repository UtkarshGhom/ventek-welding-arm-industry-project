"""Phase 1 schema and contract validation tests for ventek_cell.schemas."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any

from jsonschema import Draft7Validator, FormatChecker
import pytest
from pydantic import ValidationError

import ventek_cell.schemas as schemas_pkg
from ventek_cell.schemas import (
    PRODUCER_ID,
    QUATERNION_NORM_TOL,
    SCHEMA_VERSION,
    AuditEvent,
    CellCommand,
    CellStateMessage,
    ClampStatePayload,
    CommandAck,
    ContractBase,
    DataQualityReport,
    FixtureStatePayload,
    PayloadTimestamps,
    Pose3D,
    ProcessStatePayload,
    QuaternionXYZW,
    RobotStatePayload,
    SafetyStatePayload,
    SensorFrame,
    TrajectoryValidation,
    TrajectoryWaypoint,
    UnitsSpec,
    format_utc_ms,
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

UTC_MILLIS_Z_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")

EXPECTED_CELL_STATES = {
    "INITIALIZING",
    "SAFE_IDLE",
    "READY",
    "SCANNING",
    "ROTATING_FIXTURE",
    "EXECUTING",
    "COMPLETE",
    "PAUSED",
    "FAULT",
}

EXPECTED_FAULT_CODES = {
    "NONE",
    "ESTOP_ACTIVE",
    "PLC_SAFETY_FAULT",
    "COLLISION_DETECTED",
    "SENSOR_STALE",
    "SENSOR_INVALID",
    "SEQUENCE_GAP",
    "COMMAND_TIMEOUT",
    "COMMAND_EXPIRED",
    "ILLEGAL_TRANSITION",
    "DUPLICATE_COMMAND",
    "CLAMP_INTERLOCK_OPEN",
    "FIXTURE_NOT_LOCKED",
    "ROBOT_NOT_READY",
    "TRAJECTORY_OUT_OF_BOUNDS",
    "HEARTBEAT_LOST",
    "SCHEMA_VALIDATION_ERROR",
    "UNKNOWN_FAULT",
}

EXPECTED_DATA_QUALITIES = {"OK", "DEGRADED", "INVALID"}

EXPECTED_COMMAND_ACTIONS = {
    "load_job",
    "scan",
    "rotate_fixture",
    "execute_weld",
    "pause",
    "resume",
    "reset_fault",
    "abort",
}

ALL_CONTRACT_MODELS: tuple[type[ContractBase], ...] = (
    UnitsSpec,
    QuaternionXYZW,
    Pose3D,
    PayloadTimestamps,
    DataQualityReport,
    RobotStatePayload,
    FixtureStatePayload,
    ClampStatePayload,
    ProcessStatePayload,
    SafetyStatePayload,
    CommandAck,
    TrajectoryWaypoint,
    TrajectoryValidation,
    CellCommand,
    SensorFrame,
    CellStateMessage,
    AuditEvent,
)


def _make_timestamps(base: dict[str, datetime]) -> PayloadTimestamps:
    return PayloadTimestamps(
        sample_time=base["sample_time"],
        publish_time=base["publish_time"],
        arrival_time=base["arrival_time"],
    )


def _make_valid_instance(
    model_cls: type[ContractBase],
    base_timestamps: dict[str, datetime],
    sample_cell_state_kwargs: dict[str, Any],
    sample_command_kwargs: dict[str, Any],
) -> ContractBase:
    """Build a valid instance of any ContractBase subclass for generic invariant tests."""
    ts = _make_timestamps(base_timestamps)
    dq = DataQualityReport(
        quality=DataQuality.OK,
        is_stale=False,
        sequence_gap_detected=False,
        expected_seq=1,
        actual_seq=1,
        age_s=0.01,
        reasons=(),
    )
    factories: dict[type[ContractBase], Any] = {
        UnitsSpec: lambda: UnitsSpec(),
        QuaternionXYZW: lambda: QuaternionXYZW(x=0.0, y=0.0, z=0.0, w=1.0),
        Pose3D: lambda: Pose3D(
            frame_id="robot_base",
            position_m=(0.1, 0.2, 0.3),
            orientation_xyzw=QuaternionXYZW(x=0.0, y=0.0, z=0.0, w=1.0),
        ),
        PayloadTimestamps: lambda: ts,
        DataQualityReport: lambda: dq,
        RobotStatePayload: lambda: RobotStatePayload(
            robot_state=RobotOperationalState.IDLE,
            joint_names=("joint_1", "joint_2"),
            joint_positions_rad=(0.0, 0.0),
            tcp_position_m=(0.1, 0.2, 0.3),
            tcp_orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
        ),
        FixtureStatePayload: lambda: FixtureStatePayload(
            state=FixtureState.LOCKED, angle_rad=0.0
        ),
        ClampStatePayload: lambda: ClampStatePayload(
            state=ClampState.LOCKED, engaged_count=4
        ),
        ProcessStatePayload: lambda: ProcessStatePayload(
            welding_active=False,
            current_A=None,
            voltage_V=None,
            travel_speed_m_s=None,
        ),
        SafetyStatePayload: lambda: SafetyStatePayload(
            plc_ok=True, estop_active=False, faults=(), fault_codes=()
        ),
        CommandAck: lambda: CommandAck(
            decision_id="cmd_0001", status=CommandStatus.ACCEPTED, message="ok"
        ),
        TrajectoryWaypoint: lambda: TrajectoryWaypoint(
            time_from_start_s=0.0,
            joint_positions_rad=(0.0, 0.1),
            tcp_position_m=(0.1, 0.2, 0.3),
            tcp_orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
            phase=WaypointPhase.APPROACH,
        ),
        TrajectoryValidation: lambda: TrajectoryValidation(
            ik=ValidationStatus.PASS,
            joint_limits=ValidationStatus.PASS,
            singularity=ValidationStatus.PASS,
            collision=ValidationStatus.PASS,
            velocity_acceleration=ValidationStatus.PASS,
            torque=ValidationStatus.NOT_RUN,
        ),
        CellCommand: lambda: CellCommand(**sample_command_kwargs),
        SensorFrame: lambda: SensorFrame(
            producer="team5",
            sensor_id="cam_0",
            seq=1,
            frame_id="camera_optical",
            timestamps=ts,
            data_quality=dq,
        ),
        CellStateMessage: lambda: CellStateMessage(**sample_cell_state_kwargs),
        AuditEvent: lambda: AuditEvent(
            event_id="evt_0001",
            timestamp=base_timestamps["sample_time"],
            event_type="state_transition",
            cell_state=CellState.READY,
            frame_id="robot_base",
            message="ready",
        ),
    }
    return factories[model_cls]()


def _validate_v01_strict(
    payload: dict[str, Any], schema: dict[str, Any]
) -> None:
    """Validate payload with Draft7Validator + FormatChecker and exact keys."""
    validator = Draft7Validator(schema, format_checker=FormatChecker())
    validator.validate(payload)
    assert set(payload.keys()) == set(schema["required"])
    for section in ("robot", "fixture", "clamps", "process", "safety", "last_command"):
        expected_keys = set(schema["properties"][section]["required"])
        assert set(payload[section].keys()) == expected_keys
    assert type(payload["robot"]["joint_names"]) is list
    assert type(payload["robot"]["joint_positions_rad"]) is list
    assert type(payload["robot"]["tcp_position_m"]) is list
    assert type(payload["robot"]["tcp_orientation_xyzw"]) is list
    assert type(payload["safety"]["faults"]) is list
    assert json.loads(json.dumps(payload)) == payload


class TestConstantsExportsAndEnums:
    """Verify contract constants, __all__ exports, and all enum definitions."""

    def test_contract_constants(self) -> None:
        assert SCHEMA_VERSION == "0.1"
        assert PRODUCER_ID == "team2"
        assert QUATERNION_NORM_TOL == pytest.approx(1e-3)

    def test_public_exports_in_all(self) -> None:
        expected_exports = {
            "SCHEMA_VERSION",
            "PRODUCER_ID",
            "QUATERNION_NORM_TOL",
            "format_utc_ms",
            "NonEmptyStr",
            "FiniteFloat",
            "UtcDatetime",
            "ContractBase",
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
        }
        assert expected_exports.issubset(set(schemas_pkg.__all__))
        for name in schemas_pkg.__all__:
            assert hasattr(schemas_pkg, name), f"{name} listed in __all__ but missing"

    def test_cell_state_exact_members(self) -> None:
        assert {m.name for m in CellState} == EXPECTED_CELL_STATES
        assert all(m.value == m.name for m in CellState)
        assert len(CellState) == 9
        assert issubclass(CellState, str)
        assert issubclass(CellState, Enum)
        assert json.dumps(CellState.READY) == f'"{CellState.READY.value}"'

    def test_data_quality_exact_members(self) -> None:
        assert {m.name for m in DataQuality} == EXPECTED_DATA_QUALITIES
        assert all(m.value == m.name for m in DataQuality)
        assert len(DataQuality) == 3
        assert issubclass(DataQuality, str)
        assert issubclass(DataQuality, Enum)
        assert json.dumps(DataQuality.OK) == f'"{DataQuality.OK.value}"'

    def test_fault_code_exact_members_and_serialization(self) -> None:
        assert {m.name for m in FaultCode} == EXPECTED_FAULT_CODES
        assert all(m.value == m.name for m in FaultCode)
        assert len(FaultCode) == 18
        assert issubclass(FaultCode, str)
        assert issubclass(FaultCode, Enum)
        assert json.dumps(FaultCode.ESTOP_ACTIVE) == f'"{FaultCode.ESTOP_ACTIVE.value}"'

    @pytest.mark.parametrize(
        "enum_cls",
        [
            RobotOperationalState,
            FixtureState,
            ClampState,
            CommandStatus,
            CommandAction,
            WaypointPhase,
            ValidationStatus,
        ],
    )
    def test_supporting_enums_are_string_enums(self, enum_cls: type[Enum]) -> None:
        assert issubclass(enum_cls, str)
        assert issubclass(enum_cls, Enum)
        for member in enum_cls:
            assert isinstance(member.value, str)
            assert member.value.strip() != ""
            assert json.loads(json.dumps(member)) == member.value

    def test_supporting_enum_exact_values(self) -> None:
        assert {m.value for m in RobotOperationalState} == {
            "idle",
            "moving",
            "welding",
            "paused",
            "fault",
            "homing",
        }
        assert {m.value for m in FixtureState} == {
            "locked",
            "unlocked",
            "moving",
            "error",
        }
        assert {m.value for m in ClampState} == {"locked", "unlocked", "error"}
        assert {m.value for m in CommandStatus} == {
            "accepted",
            "in_progress",
            "completed",
            "failed",
            "timed_out",
        }
        assert {m.value for m in CommandAction} == EXPECTED_COMMAND_ACTIONS
        assert {m.value for m in WaypointPhase} == {
            "APPROACH",
            "WELD",
            "RETREAT",
            "TRANSFER",
        }
        assert all(m.value == m.name for m in WaypointPhase)
        assert {m.value for m in ValidationStatus} == {
            "PASS",
            "FAIL",
            "NOT_RUN",
            "NOT_AVAILABLE",
        }
        assert all(m.value == m.name for m in ValidationStatus)


class TestStrictModelBehaviorAndUnits:
    """Verify schema_version, extra='forbid', frozen=True across ALL models, and SI units."""

    def test_schema_version_rejects_non_01(
        self, sample_cell_state_kwargs: dict[str, Any]
    ) -> None:
        for bad_version in ("0.2", "1.0", "", "v0.1"):
            with pytest.raises(ValidationError):
                CellStateMessage(
                    **{**sample_cell_state_kwargs, "schema_version": bad_version}
                )

    @pytest.mark.parametrize("model_cls", ALL_CONTRACT_MODELS)
    def test_all_models_forbid_extra_fields(
        self,
        model_cls: type[ContractBase],
        base_timestamps: dict[str, datetime],
        sample_cell_state_kwargs: dict[str, Any],
        sample_command_kwargs: dict[str, Any],
    ) -> None:
        valid_inst = _make_valid_instance(
            model_cls, base_timestamps, sample_cell_state_kwargs, sample_command_kwargs
        )
        payload = json.loads(valid_inst.model_dump_json())
        payload["__unexpected_extra__"] = "nope"
        with pytest.raises(ValidationError):
            model_cls.model_validate(payload)

    @pytest.mark.parametrize("model_cls", ALL_CONTRACT_MODELS)
    def test_all_models_are_frozen(
        self,
        model_cls: type[ContractBase],
        base_timestamps: dict[str, datetime],
        sample_cell_state_kwargs: dict[str, Any],
        sample_command_kwargs: dict[str, Any],
    ) -> None:
        inst = _make_valid_instance(
            model_cls, base_timestamps, sample_cell_state_kwargs, sample_command_kwargs
        )
        first_field = next(iter(model_cls.model_fields.keys()))
        with pytest.raises(ValidationError):
            setattr(inst, first_field, None)

    def test_units_spec_defaults_to_si(self) -> None:
        units = UnitsSpec()
        assert units.position == "m"
        assert units.angle == "rad"
        assert units.time == "s"

    @pytest.mark.parametrize(
        ("field", "bad_value"),
        [
            ("position", "mm"),
            ("position", "cm"),
            ("angle", "deg"),
            ("time", "ms"),
        ],
    )
    def test_units_spec_rejects_non_si_values(self, field: str, bad_value: str) -> None:
        with pytest.raises(ValidationError):
            UnitsSpec(**{field: bad_value})


class TestNumericHardeningBoolAndNonFinite:
    """Reject bool on numeric fields and NaN/Inf/-Inf on float fields (Python + JSON)."""

    @pytest.mark.parametrize("bad_bool", [True, False])
    def test_bool_rejected_on_all_numeric_fields(
        self,
        bad_bool: bool,
        base_timestamps: dict[str, datetime],
        sample_cell_state_kwargs: dict[str, Any],
        sample_command_kwargs: dict[str, Any],
    ) -> None:
        ts = _make_timestamps(base_timestamps)

        # QuaternionXYZW (Python + JSON)
        with pytest.raises(ValidationError):
            QuaternionXYZW(x=bad_bool, y=0.0, z=0.0, w=1.0)
        with pytest.raises(ValidationError):
            QuaternionXYZW.model_validate_json(
                json.dumps({"x": bad_bool, "y": 0.0, "z": 0.0, "w": 1.0})
            )

        # Pose3D
        with pytest.raises(ValidationError):
            Pose3D(
                frame_id="robot_base",
                position_m=(bad_bool, 0.0, 0.0),
                orientation_xyzw=QuaternionXYZW(x=0.0, y=0.0, z=0.0, w=1.0),
            )

        # DataQualityReport: expected_seq, actual_seq, age_s
        for field_name, extra in (
            ("expected_seq", {"actual_seq": 1}),
            ("actual_seq", {"expected_seq": 1}),
            ("age_s", {}),
        ):
            with pytest.raises(ValidationError):
                DataQualityReport(**{field_name: bad_bool, **extra})
            with pytest.raises(ValidationError):
                DataQualityReport.model_validate_json(
                    json.dumps({field_name: bad_bool, **extra})
                )

        # RobotStatePayload
        with pytest.raises(ValidationError):
            RobotStatePayload(
                robot_state=RobotOperationalState.IDLE,
                joint_names=("joint_1",),
                joint_positions_rad=(bad_bool,),
                tcp_position_m=(0.1, 0.2, 0.3),
                tcp_orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
            )
        with pytest.raises(ValidationError):
            RobotStatePayload(
                robot_state=RobotOperationalState.IDLE,
                joint_names=("joint_1",),
                joint_positions_rad=(0.0,),
                tcp_position_m=(bad_bool, 0.2, 0.3),
                tcp_orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
            )
        with pytest.raises(ValidationError):
            RobotStatePayload(
                robot_state=RobotOperationalState.IDLE,
                joint_names=("joint_1",),
                joint_positions_rad=(0.0,),
                tcp_position_m=(0.1, 0.2, 0.3),
                tcp_orientation_xyzw=(bad_bool, 0.0, 0.0, 1.0),
            )

        # FixtureStatePayload
        with pytest.raises(ValidationError):
            FixtureStatePayload(state=FixtureState.LOCKED, angle_rad=bad_bool)
        with pytest.raises(ValidationError):
            FixtureStatePayload.model_validate_json(
                json.dumps({"state": "locked", "angle_rad": bad_bool})
            )

        # ClampStatePayload
        with pytest.raises(ValidationError):
            ClampStatePayload(state=ClampState.LOCKED, engaged_count=bad_bool)
        with pytest.raises(ValidationError):
            ClampStatePayload.model_validate_json(
                json.dumps({"state": "locked", "engaged_count": bad_bool})
            )

        # ProcessStatePayload
        for field_name in ("current_A", "voltage_V", "travel_speed_m_s"):
            with pytest.raises(ValidationError):
                ProcessStatePayload(welding_active=False, **{field_name: bad_bool})
            with pytest.raises(ValidationError):
                ProcessStatePayload.model_validate_json(
                    json.dumps({"welding_active": False, field_name: bad_bool})
                )

        # TrajectoryWaypoint
        with pytest.raises(ValidationError):
            TrajectoryWaypoint(
                time_from_start_s=bad_bool,
                joint_positions_rad=(0.0,),
                tcp_position_m=(0.1, 0.2, 0.3),
                tcp_orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
                phase=WaypointPhase.WELD,
            )
        with pytest.raises(ValidationError):
            TrajectoryWaypoint(
                time_from_start_s=0.1,
                joint_positions_rad=(bad_bool,),
                tcp_position_m=(0.1, 0.2, 0.3),
                tcp_orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
                phase=WaypointPhase.WELD,
            )

        # CellCommand: seq, timeout_s, target_fixture_angle_rad
        for field_name in ("seq", "timeout_s", "target_fixture_angle_rad"):
            with pytest.raises(ValidationError):
                CellCommand(**{**sample_command_kwargs, field_name: bad_bool})
            cmd_json = json.loads(CellCommand(**sample_command_kwargs).model_dump_json())
            cmd_json[field_name] = bad_bool
            with pytest.raises(ValidationError):
                CellCommand.model_validate_json(json.dumps(cmd_json))

        # SensorFrame: seq
        with pytest.raises(ValidationError):
            SensorFrame(
                producer="team5",
                sensor_id="cam_0",
                seq=bad_bool,
                frame_id="camera_optical",
                timestamps=ts,
                data_quality=DataQualityReport(),
            )

        # CellStateMessage: seq
        with pytest.raises(ValidationError):
            CellStateMessage(**{**sample_cell_state_kwargs, "seq": bad_bool})

    @pytest.mark.parametrize("bad_float", [math.nan, math.inf, -math.inf])
    def test_non_finite_rejected_on_all_float_fields(
        self,
        bad_float: float,
        base_timestamps: dict[str, datetime],
        sample_command_kwargs: dict[str, Any],
    ) -> None:
        ts = _make_timestamps(base_timestamps)

        # Python-level checks
        with pytest.raises(ValidationError):
            Pose3D(
                frame_id="robot_base",
                position_m=(bad_float, 0.0, 0.0),
                orientation_xyzw=QuaternionXYZW(x=0.0, y=0.0, z=0.0, w=1.0),
            )
        with pytest.raises(ValidationError):
            DataQualityReport(age_s=bad_float)
        with pytest.raises(ValidationError):
            FixtureStatePayload(state=FixtureState.LOCKED, angle_rad=bad_float)
        for field_name in ("current_A", "voltage_V", "travel_speed_m_s"):
            with pytest.raises(ValidationError):
                ProcessStatePayload(welding_active=False, **{field_name: bad_float})
        with pytest.raises(ValidationError):
            RobotStatePayload(
                robot_state=RobotOperationalState.IDLE,
                joint_names=("joint_1",),
                joint_positions_rad=(bad_float,),
                tcp_position_m=(0.1, 0.2, 0.3),
                tcp_orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
            )
        with pytest.raises(ValidationError):
            RobotStatePayload(
                robot_state=RobotOperationalState.IDLE,
                joint_names=("joint_1",),
                joint_positions_rad=(0.0,),
                tcp_position_m=(0.1, bad_float, 0.3),
                tcp_orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
            )
        with pytest.raises(ValidationError):
            TrajectoryWaypoint(
                time_from_start_s=bad_float,
                joint_positions_rad=(0.0,),
                tcp_position_m=(0.1, 0.2, 0.3),
                tcp_orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
                phase=WaypointPhase.WELD,
            )
        with pytest.raises(ValidationError):
            CellCommand(**{**sample_command_kwargs, "timeout_s": bad_float})
        with pytest.raises(ValidationError):
            CellCommand(
                **{**sample_command_kwargs, "target_fixture_angle_rad": bad_float}
            )
        with pytest.raises(ValidationError):
            CellCommand(
                **{**sample_command_kwargs, "metadata": {"gain": bad_float}}
            )
        with pytest.raises(ValidationError):
            SensorFrame(
                producer="team5",
                sensor_id="cam_0",
                seq=1,
                frame_id="camera_optical",
                timestamps=ts,
                data_quality=DataQualityReport(),
                readings={"temp_C": bad_float},
            )

        # JSON-level checks (Python json.dumps allows NaN/Infinity tokens by default)
        cmd_json = json.loads(CellCommand(**sample_command_kwargs).model_dump_json())
        cmd_json["metadata"] = {"gain": bad_float}
        with pytest.raises(ValidationError):
            CellCommand.model_validate_json(json.dumps(cmd_json, allow_nan=True))

        frame_json = json.loads(
            SensorFrame(
                producer="team5",
                sensor_id="cam_0",
                seq=1,
                frame_id="camera_optical",
                timestamps=ts,
                data_quality=DataQualityReport(),
            ).model_dump_json()
        )
        frame_json["readings"] = {"temp_C": bad_float}
        with pytest.raises(ValidationError):
            SensorFrame.model_validate_json(json.dumps(frame_json, allow_nan=True))

    def test_metadata_and_readings_preserve_scalar_types(
        self,
        base_timestamps: dict[str, datetime],
        sample_command_kwargs: dict[str, Any],
    ) -> None:
        mixed = {
            "flag": True,
            "count": 7,
            "ratio": 0.25,
            "label": "seam_a",
            "note": None,
        }
        cmd = CellCommand(**{**sample_command_kwargs, "metadata": mixed})
        cmd_rt = CellCommand.model_validate_json(cmd.model_dump_json())
        for key, expected in mixed.items():
            assert type(cmd_rt.metadata[key]) is type(expected)
            assert cmd_rt.metadata[key] == expected

        frame = SensorFrame(
            producer="team5",
            sensor_id="cam_0",
            seq=1,
            frame_id="camera_optical",
            timestamps=_make_timestamps(base_timestamps),
            data_quality=DataQualityReport(),
            readings=mixed,
        )
        frame_rt = SensorFrame.model_validate_json(frame.model_dump_json())
        for key, expected in mixed.items():
            assert type(frame_rt.readings[key]) is type(expected)
            assert frame_rt.readings[key] == expected


class TestGeometryAndFrames:
    """Verify QuaternionXYZW, Pose3D, frame_id rules, and SensorFrame consistency."""

    @pytest.mark.parametrize(
        ("x", "y", "z", "w"),
        [
            (0.0, 0.0, 0.0, 1.0),
            (0.0, 0.7071, 0.0, 0.7071),
        ],
    )
    def test_quaternion_accepts_unit_norm(
        self, x: float, y: float, z: float, w: float
    ) -> None:
        quat = QuaternionXYZW(x=x, y=y, z=z, w=w)
        assert quat.as_list() == [x, y, z, w]

    @pytest.mark.parametrize("norm", [1.0 - 0.9e-3, 1.0 + 0.9e-3])
    def test_quaternion_accepts_within_tolerance(self, norm: float) -> None:
        quat = QuaternionXYZW(x=0.0, y=0.0, z=0.0, w=norm)
        assert quat.w == pytest.approx(norm)

    @pytest.mark.parametrize("norm", [1.0 - 1.1e-3, 1.0 + 1.1e-3])
    def test_quaternion_rejects_outside_tolerance(self, norm: float) -> None:
        with pytest.raises(ValidationError):
            QuaternionXYZW(x=0.0, y=0.0, z=0.0, w=norm)

    @pytest.mark.parametrize(
        "values",
        [
            (0.0, 0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0, 1.0),
            (0.5, 0.5, 0.5, 0.6),
            (math.nan, 0.0, 0.0, 1.0),
            (math.inf, 0.0, 0.0, 0.0),
            (-math.inf, 0.0, 0.0, 1.0),
        ],
    )
    def test_quaternion_rejects_invalid_values(
        self, values: tuple[float, float, float, float]
    ) -> None:
        x, y, z, w = values
        with pytest.raises(ValidationError):
            QuaternionXYZW(x=x, y=y, z=z, w=w)

    def test_pose3d_round_trip_json(self) -> None:
        pose = Pose3D(
            frame_id="robot_base",
            position_m=(0.442, -0.0525, 0.835),
            orientation_xyzw=QuaternionXYZW(x=0.0, y=0.7071, z=0.0, w=0.7071),
        )
        restored = Pose3D.model_validate_json(pose.model_dump_json())
        assert restored == pose

    @pytest.mark.parametrize("bad_frame", ["", "   ", "\t\n"])
    def test_frame_id_rejects_empty_or_whitespace(
        self, bad_frame: str, sample_cell_state_kwargs: dict[str, Any]
    ) -> None:
        with pytest.raises(ValidationError):
            Pose3D(
                frame_id=bad_frame,
                position_m=(0.0, 0.0, 0.0),
                orientation_xyzw=QuaternionXYZW(x=0.0, y=0.0, z=0.0, w=1.0),
            )
        with pytest.raises(ValidationError):
            CellStateMessage(**{**sample_cell_state_kwargs, "frame_id": bad_frame})

    def test_sensor_frame_validation_and_round_trip(
        self, base_timestamps: dict[str, datetime]
    ) -> None:
        ts = _make_timestamps(base_timestamps)
        dq = DataQualityReport(
            quality=DataQuality.OK,
            is_stale=False,
            sequence_gap_detected=False,
            expected_seq=1,
            actual_seq=1,
            age_s=0.01,
            reasons=(),
        )
        pose_ok = Pose3D(
            frame_id="camera_optical",
            position_m=(0.1, 0.2, 0.3),
            orientation_xyzw=QuaternionXYZW(x=0.0, y=0.0, z=0.0, w=1.0),
        )
        frame = SensorFrame(
            producer="team5",
            sensor_id="cam_0",
            seq=1,
            frame_id="camera_optical",
            timestamps=ts,
            data_quality=dq,
            pose=pose_ok,
            is_simulated=True,
        )
        assert frame.pose is not None
        assert frame.pose.frame_id == frame.frame_id
        assert frame.is_simulated is True
        assert SensorFrame.model_validate_json(frame.model_dump_json()) == frame

        # pose=None accepted
        frame_no_pose = SensorFrame(
            producer="team5",
            sensor_id="cam_0",
            seq=2,
            frame_id="camera_optical",
            timestamps=ts,
            data_quality=dq,
            pose=None,
        )
        assert frame_no_pose.pose is None

        # pose.frame_id mismatch rejected
        pose_mismatch = Pose3D(
            frame_id="robot_base",
            position_m=(0.1, 0.2, 0.3),
            orientation_xyzw=QuaternionXYZW(x=0.0, y=0.0, z=0.0, w=1.0),
        )
        with pytest.raises(ValidationError):
            SensorFrame(
                producer="team5",
                sensor_id="cam_0",
                seq=1,
                frame_id="camera_optical",
                timestamps=ts,
                data_quality=dq,
                pose=pose_mismatch,
            )

        # Empty/whitespace producer & sensor_id, negative seq, wrong schema_version
        for bad_kwargs in (
            {"producer": ""},
            {"producer": "   "},
            {"sensor_id": ""},
            {"sensor_id": "\t"},
            {"seq": -1},
            {"schema_version": "0.2"},
        ):
            base_kw: dict[str, Any] = {
                "producer": "team5",
                "sensor_id": "cam_0",
                "seq": 1,
                "frame_id": "camera_optical",
                "timestamps": ts,
                "data_quality": dq,
            }
            base_kw.update(bad_kwargs)
            with pytest.raises(ValidationError):
                SensorFrame(**base_kw)


class TestPayloadTimestamps:
    """Verify mandatory/optional timestamps, monotonicity, UTC normalization, and JSON format."""

    def test_accepts_three_mandatory_timestamps(
        self, base_timestamps: dict[str, datetime]
    ) -> None:
        ts = _make_timestamps(base_timestamps)
        assert ts.execution_time is None
        assert ts.completion_time is None

    def test_accepts_all_five_ordered_and_equal_timestamps(
        self, base_timestamps: dict[str, datetime]
    ) -> None:
        ts = PayloadTimestamps(**base_timestamps)
        dumped = json.loads(ts.model_dump_json())
        for key in (
            "sample_time",
            "publish_time",
            "arrival_time",
            "execution_time",
            "completion_time",
        ):
            assert UTC_MILLIS_Z_RE.fullmatch(dumped[key])

        same = base_timestamps["sample_time"]
        eq_ts = PayloadTimestamps(
            sample_time=same,
            publish_time=same,
            arrival_time=same,
            execution_time=same,
            completion_time=same,
        )
        assert eq_ts.sample_time == eq_ts.completion_time

    def test_non_utc_offset_normalizes_to_utc_z(self) -> None:
        ist = timezone(timedelta(hours=5, minutes=30))
        local_dt = datetime(2026, 10, 25, 15, 31, 5, 123000, tzinfo=ist)
        ts = PayloadTimestamps(
            sample_time=local_dt,
            publish_time=local_dt,
            arrival_time=local_dt,
        )
        assert ts.sample_time.utcoffset() == timedelta(0)
        dumped = json.loads(ts.model_dump_json())
        assert dumped["sample_time"] == "2026-10-25T10:01:05.123Z"

    def test_format_utc_ms_truncates_microseconds(self) -> None:
        dt_500 = datetime(2026, 10, 25, 10, 1, 5, 500, tzinfo=timezone.utc)
        dt_999600 = datetime(2026, 10, 25, 10, 1, 5, 999600, tzinfo=timezone.utc)
        assert format_utc_ms(dt_500) == "2026-10-25T10:01:05.000Z"
        assert format_utc_ms(dt_999600) == "2026-10-25T10:01:05.999Z"

    @pytest.mark.parametrize("raw_unix", [1700000000, 1700000000.5])
    def test_rejects_raw_unix_epoch_numbers(
        self, raw_unix: int | float, base_timestamps: dict[str, datetime]
    ) -> None:
        with pytest.raises(ValidationError):
            PayloadTimestamps(
                sample_time=raw_unix,  # type: ignore[arg-type]
                publish_time=base_timestamps["publish_time"],
                arrival_time=base_timestamps["arrival_time"],
            )
        payload = json.loads(_make_timestamps(base_timestamps).model_dump_json())
        payload["sample_time"] = raw_unix
        with pytest.raises(ValidationError):
            PayloadTimestamps.model_validate_json(json.dumps(payload))

    def test_requires_three_mandatory_timestamps(
        self, base_timestamps: dict[str, datetime]
    ) -> None:
        with pytest.raises(ValidationError):
            PayloadTimestamps(  # type: ignore[call-arg]
                sample_time=base_timestamps["sample_time"],
                publish_time=base_timestamps["publish_time"],
            )

    def test_rejects_naive_datetimes(
        self, base_timestamps: dict[str, datetime]
    ) -> None:
        naive = base_timestamps["sample_time"].replace(tzinfo=None)
        with pytest.raises(ValidationError):
            PayloadTimestamps(
                sample_time=naive,
                publish_time=base_timestamps["publish_time"],
                arrival_time=base_timestamps["arrival_time"],
            )

    def test_rejects_non_monotonic_timestamps(
        self, base_timestamps: dict[str, datetime]
    ) -> None:
        with pytest.raises(ValidationError):
            PayloadTimestamps(
                sample_time=base_timestamps["publish_time"],
                publish_time=base_timestamps["sample_time"],
                arrival_time=base_timestamps["arrival_time"],
            )
        with pytest.raises(ValidationError):
            PayloadTimestamps(
                sample_time=base_timestamps["sample_time"],
                publish_time=base_timestamps["arrival_time"],
                arrival_time=base_timestamps["publish_time"],
            )
        # execution_time < arrival_time
        with pytest.raises(ValidationError):
            PayloadTimestamps(
                sample_time=base_timestamps["sample_time"],
                publish_time=base_timestamps["publish_time"],
                arrival_time=base_timestamps["execution_time"],
                execution_time=base_timestamps["arrival_time"],
            )
        with pytest.raises(ValidationError):
            PayloadTimestamps(
                sample_time=base_timestamps["sample_time"],
                publish_time=base_timestamps["publish_time"],
                arrival_time=base_timestamps["arrival_time"],
                execution_time=base_timestamps["completion_time"],
                completion_time=base_timestamps["execution_time"],
            )

    def test_rejects_completion_without_execution(
        self, base_timestamps: dict[str, datetime]
    ) -> None:
        with pytest.raises(ValidationError):
            PayloadTimestamps(
                sample_time=base_timestamps["sample_time"],
                publish_time=base_timestamps["publish_time"],
                arrival_time=base_timestamps["arrival_time"],
                execution_time=None,
                completion_time=base_timestamps["completion_time"],
            )


class TestDataQualityReport:
    """Verify data quality invariants, seq pairs, and immutability."""

    def test_reasons_is_immutable_tuple(self) -> None:
        report = DataQualityReport(
            quality=DataQuality.DEGRADED,
            reasons=("jitter elevated",),
        )
        assert isinstance(report.reasons, tuple)
        with pytest.raises(ValidationError):
            report.reasons = ("other",)  # type: ignore[misc]

    @pytest.mark.parametrize("bad_reason", ["", "   ", "\t"])
    def test_rejects_blank_reasons(self, bad_reason: str) -> None:
        with pytest.raises(ValidationError):
            DataQualityReport(quality=DataQuality.DEGRADED, reasons=(bad_reason,))

    def test_rejects_negative_age_and_seqs(self) -> None:
        with pytest.raises(ValidationError):
            DataQualityReport(age_s=-0.01)
        with pytest.raises(ValidationError):
            DataQualityReport(expected_seq=-1, actual_seq=0)
        with pytest.raises(ValidationError):
            DataQualityReport(expected_seq=0, actual_seq=-1)

    def test_rejects_one_sided_sequence_numbers(self) -> None:
        with pytest.raises(ValidationError):
            DataQualityReport(expected_seq=5, actual_seq=None)
        with pytest.raises(ValidationError):
            DataQualityReport(expected_seq=None, actual_seq=5)

    def test_sequence_gap_consistency(self) -> None:
        # expected_seq != actual_seq with OK / sequence_gap_detected=False
        with pytest.raises(ValidationError):
            DataQualityReport(
                quality=DataQuality.OK,
                sequence_gap_detected=False,
                expected_seq=2,
                actual_seq=5,
            )
        with pytest.raises(ValidationError):
            DataQualityReport(
                quality=DataQuality.DEGRADED,
                sequence_gap_detected=False,
                expected_seq=2,
                actual_seq=5,
                reasons=("mismatch",),
            )
        # expected_seq == actual_seq with sequence_gap_detected=True
        with pytest.raises(ValidationError):
            DataQualityReport(
                quality=DataQuality.DEGRADED,
                sequence_gap_detected=True,
                expected_seq=5,
                actual_seq=5,
                reasons=("spurious gap flag",),
            )

    def test_ok_rejects_stale_or_sequence_gap(self) -> None:
        with pytest.raises(ValidationError):
            DataQualityReport(
                quality=DataQuality.OK,
                is_stale=True,
                sequence_gap_detected=False,
                expected_seq=1,
                actual_seq=1,
                age_s=2.0,
                reasons=(),
            )
        with pytest.raises(ValidationError):
            DataQualityReport(
                quality=DataQuality.OK,
                is_stale=False,
                sequence_gap_detected=True,
                expected_seq=2,
                actual_seq=5,
                age_s=0.05,
                reasons=(),
            )

    @pytest.mark.parametrize("quality", [DataQuality.DEGRADED, DataQuality.INVALID])
    def test_degraded_and_invalid_require_reasons(self, quality: DataQuality) -> None:
        with pytest.raises(ValidationError):
            DataQualityReport(
                quality=quality,
                is_stale=False,
                sequence_gap_detected=False,
                expected_seq=1,
                actual_seq=1,
                age_s=0.1,
                reasons=(),
            )

    @pytest.mark.parametrize(
        ("quality", "reason"),
        [
            (DataQuality.DEGRADED, "sensor jitter elevated"),
            (DataQuality.INVALID, "stale sensor frame exceeded timeout"),
        ],
    )
    def test_degraded_and_invalid_accept_with_reasons(
        self, quality: DataQuality, reason: str
    ) -> None:
        report = DataQualityReport(
            quality=quality,
            is_stale=(quality == DataQuality.INVALID),
            sequence_gap_detected=(quality == DataQuality.DEGRADED),
            expected_seq=1,
            actual_seq=2 if quality == DataQuality.DEGRADED else 1,
            age_s=1.5 if quality == DataQuality.INVALID else 0.2,
            reasons=(reason,),
        )
        assert report.quality == quality
        assert report.reasons == (reason,)


class TestRobotStateAndCommands:
    """Verify RobotStatePayload and CellCommand cross-field constraints."""

    def test_robot_state_rejects_mismatched_joint_lengths(self) -> None:
        with pytest.raises(ValidationError):
            RobotStatePayload(
                robot_state=RobotOperationalState.IDLE,
                joint_names=("joint_1", "joint_2", "joint_3"),
                joint_positions_rad=(0.0, 0.0),
                tcp_position_m=(0.1, 0.2, 0.3),
                tcp_orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
            )

    def test_robot_state_rejects_duplicate_empty_whitespace_joint_names(self) -> None:
        with pytest.raises(ValidationError):
            RobotStatePayload(
                robot_state=RobotOperationalState.IDLE,
                joint_names=("joint_1", "joint_1"),
                joint_positions_rad=(0.0, 0.0),
                tcp_position_m=(0.1, 0.2, 0.3),
                tcp_orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
            )
        with pytest.raises(ValidationError):
            RobotStatePayload(
                robot_state=RobotOperationalState.IDLE,
                joint_names=(),
                joint_positions_rad=(),
                tcp_position_m=(0.1, 0.2, 0.3),
                tcp_orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
            )
        with pytest.raises(ValidationError):
            RobotStatePayload(
                robot_state=RobotOperationalState.IDLE,
                joint_names=("   ",),
                joint_positions_rad=(0.0,),
                tcp_position_m=(0.1, 0.2, 0.3),
                tcp_orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
            )

    @pytest.mark.parametrize(
        "bad_quat",
        [
            (0.0, 0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0, 1.0),
            (math.nan, 0.0, 0.0, 1.0),
        ],
    )
    def test_robot_state_rejects_invalid_tcp_quaternion(
        self, bad_quat: tuple[float, float, float, float]
    ) -> None:
        with pytest.raises(ValidationError):
            RobotStatePayload(
                robot_state=RobotOperationalState.IDLE,
                joint_names=("joint_1", "joint_2"),
                joint_positions_rad=(0.0, 0.0),
                tcp_position_m=(0.1, 0.2, 0.3),
                tcp_orientation_xyzw=bad_quat,
            )

    def test_cell_command_action_specific_requirements(
        self, sample_command_kwargs: dict[str, Any]
    ) -> None:
        # EXECUTE_WELD requires trajectory_ref
        with pytest.raises(ValidationError):
            CellCommand(
                **{
                    **sample_command_kwargs,
                    "action": CommandAction.EXECUTE_WELD,
                    "trajectory_ref": None,
                }
            )
        assert CellCommand(**sample_command_kwargs).trajectory_ref == "traj_0001"

        # ROTATE_FIXTURE requires target_fixture_angle_rad
        with pytest.raises(ValidationError):
            CellCommand(
                **{
                    **sample_command_kwargs,
                    "action": CommandAction.ROTATE_FIXTURE,
                    "trajectory_ref": None,
                    "target_fixture_angle_rad": None,
                }
            )
        ok_rotate = CellCommand(
            **{
                **sample_command_kwargs,
                "action": CommandAction.ROTATE_FIXTURE,
                "trajectory_ref": None,
                "target_fixture_angle_rad": 1.5708,
            }
        )
        assert ok_rotate.target_fixture_angle_rad == pytest.approx(1.5708)

        # LOAD_JOB requires job_id
        with pytest.raises(ValidationError):
            CellCommand(
                **{
                    **sample_command_kwargs,
                    "action": CommandAction.LOAD_JOB,
                    "trajectory_ref": None,
                    "job_id": None,
                }
            )
        ok_load = CellCommand(
            **{
                **sample_command_kwargs,
                "action": CommandAction.LOAD_JOB,
                "trajectory_ref": None,
                "job_id": "job_042",
            }
        )
        assert ok_load.job_id == "job_042"

    @pytest.mark.parametrize(
        "action",
        [
            CommandAction.SCAN,
            CommandAction.PAUSE,
            CommandAction.RESUME,
            CommandAction.RESET_FAULT,
            CommandAction.ABORT,
        ],
    )
    def test_cell_command_remaining_actions_accepted(
        self, sample_command_kwargs: dict[str, Any], action: CommandAction
    ) -> None:
        cmd = CellCommand(
            **{**sample_command_kwargs, "action": action, "trajectory_ref": None}
        )
        assert cmd.action == action

    @pytest.mark.parametrize("bad_timeout", [0.0, -1.0])
    def test_cell_command_rejects_non_positive_timeout(
        self, sample_command_kwargs: dict[str, Any], bad_timeout: float
    ) -> None:
        with pytest.raises(ValidationError):
            CellCommand(**{**sample_command_kwargs, "timeout_s": bad_timeout})

    def test_cell_command_rejects_negative_seq_and_whitespace_ids(
        self, sample_command_kwargs: dict[str, Any]
    ) -> None:
        with pytest.raises(ValidationError):
            CellCommand(**{**sample_command_kwargs, "seq": -1})
        for field_name in ("decision_id", "trajectory_ref", "job_id", "source"):
            with pytest.raises(ValidationError):
                CellCommand(**{**sample_command_kwargs, field_name: "   "})


class TestCellStateMessageAndV01Interop:
    """Verify CellStateMessage invariants and frozen v0.1 JSON Schema output."""

    def test_rejects_valid_true_when_data_quality_invalid(
        self, sample_cell_state_kwargs: dict[str, Any]
    ) -> None:
        bad_dq = DataQualityReport(
            quality=DataQuality.INVALID,
            is_stale=True,
            sequence_gap_detected=False,
            expected_seq=12,
            actual_seq=12,
            age_s=5.0,
            reasons=("stale payload",),
        )
        with pytest.raises(ValidationError):
            CellStateMessage(
                **{**sample_cell_state_kwargs, "valid": True, "data_quality": bad_dq}
            )

    def test_accepts_valid_false_with_invalid_data_quality(
        self,
        sample_cell_state_kwargs: dict[str, Any],
        v01_cell_state_schema: dict[str, Any],
    ) -> None:
        bad_dq = DataQualityReport(
            quality=DataQuality.INVALID,
            is_stale=True,
            sequence_gap_detected=False,
            expected_seq=12,
            actual_seq=12,
            age_s=5.0,
            reasons=("stale payload",),
        )
        msg = CellStateMessage(
            **{**sample_cell_state_kwargs, "valid": False, "data_quality": bad_dq}
        )
        payload = msg.to_v01_cell_state_dict()
        assert payload["valid"] is False
        _validate_v01_strict(payload, v01_cell_state_schema)

    @pytest.mark.parametrize(
        "non_fault_state",
        [CellState.READY, CellState.PAUSED, CellState.EXECUTING, CellState.SAFE_IDLE],
    )
    def test_rejects_estop_in_non_fault_states(
        self,
        sample_cell_state_kwargs: dict[str, Any],
        non_fault_state: CellState,
    ) -> None:
        with pytest.raises(ValidationError):
            CellStateMessage(
                **{
                    **sample_cell_state_kwargs,
                    "cell_state": non_fault_state,
                    "safety": SafetyStatePayload(
                        plc_ok=True,
                        estop_active=True,
                        faults=(FaultCode.ESTOP_ACTIVE.value,),
                    ),
                }
            )

    def test_rejects_plc_fault_in_non_fault_state(
        self, sample_cell_state_kwargs: dict[str, Any]
    ) -> None:
        with pytest.raises(ValidationError):
            CellStateMessage(
                **{
                    **sample_cell_state_kwargs,
                    "cell_state": CellState.READY,
                    "safety": SafetyStatePayload(
                        plc_ok=False,
                        estop_active=False,
                        faults=(FaultCode.PLC_SAFETY_FAULT.value,),
                    ),
                }
            )

    def test_rejects_estop_or_plc_fault_without_fault_indicator(
        self, sample_cell_state_kwargs: dict[str, Any]
    ) -> None:
        for estop, plc_ok in ((True, True), (False, False)):
            with pytest.raises(ValidationError):
                CellStateMessage(
                    **{
                        **sample_cell_state_kwargs,
                        "cell_state": CellState.FAULT,
                        "active_fault": FaultCode.NONE,
                        "safety": SafetyStatePayload(
                            plc_ok=plc_ok,
                            estop_active=estop,
                            faults=(),
                            fault_codes=(),
                        ),
                    }
                )

    def test_accepts_standalone_plc_fault_in_fault_state(
        self, sample_cell_state_kwargs: dict[str, Any]
    ) -> None:
        msg = CellStateMessage(
            **{
                **sample_cell_state_kwargs,
                "cell_state": CellState.FAULT,
                "active_fault": FaultCode.PLC_SAFETY_FAULT,
                "safety": SafetyStatePayload(
                    plc_ok=False,
                    estop_active=False,
                    faults=("PLC_SAFETY_FAULT",),
                ),
            }
        )
        assert msg.cell_state == CellState.FAULT
        assert msg.safety.plc_ok is False

    def test_rejects_bad_producer_and_negative_seq(
        self, sample_cell_state_kwargs: dict[str, Any]
    ) -> None:
        with pytest.raises(ValidationError):
            CellStateMessage(**{**sample_cell_state_kwargs, "producer": "team1"})
        with pytest.raises(ValidationError):
            CellStateMessage(**{**sample_cell_state_kwargs, "seq": -1})

    def test_to_v01_cell_state_dict_ready(
        self,
        sample_cell_state_kwargs: dict[str, Any],
        v01_cell_state_schema: dict[str, Any],
    ) -> None:
        msg = CellStateMessage(**sample_cell_state_kwargs)
        payload = msg.to_v01_cell_state_dict()
        _validate_v01_strict(payload, v01_cell_state_schema)
        assert payload["schema_version"] == "0.1"
        assert payload["producer"] == "team2"
        assert UTC_MILLIS_Z_RE.fullmatch(payload["timestamp"])
        assert payload["seq"] == 12
        assert payload["frame_id"] == "robot_base"
        assert payload["valid"] is True

    def test_to_v01_cell_state_dict_merges_fault_codes(
        self,
        sample_cell_state_kwargs: dict[str, Any],
        v01_cell_state_schema: dict[str, Any],
    ) -> None:
        msg = CellStateMessage(
            **{
                **sample_cell_state_kwargs,
                "cell_state": CellState.FAULT,
                "robot": RobotStatePayload(
                    robot_state=RobotOperationalState.FAULT,
                    joint_names=tuple(f"joint_{i}" for i in range(1, 7)),
                    joint_positions_rad=(0.0,) * 6,
                    tcp_position_m=(0.4, 0.0, 0.8),
                    tcp_orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
                ),
                "safety": SafetyStatePayload(
                    plc_ok=False,
                    estop_active=True,
                    faults=(),
                    fault_codes=(FaultCode.ESTOP_ACTIVE,),
                ),
            }
        )
        payload = msg.to_v01_cell_state_dict()
        _validate_v01_strict(payload, v01_cell_state_schema)
        assert FaultCode.ESTOP_ACTIVE.value in payload["safety"]["faults"]

    def test_to_v01_cell_state_dict_welding_active(
        self,
        sample_cell_state_kwargs: dict[str, Any],
        v01_cell_state_schema: dict[str, Any],
    ) -> None:
        msg = CellStateMessage(
            **{
                **sample_cell_state_kwargs,
                "cell_state": CellState.EXECUTING,
                "robot": RobotStatePayload(
                    robot_state=RobotOperationalState.WELDING,
                    joint_names=tuple(f"joint_{i}" for i in range(1, 7)),
                    joint_positions_rad=(0.0, -0.5, 0.8, 0.0, 0.6, 0.0),
                    tcp_position_m=(0.442, -0.0525, 0.835),
                    tcp_orientation_xyzw=(0.0, 0.7071, 0.0, 0.7071),
                ),
                "process": ProcessStatePayload(
                    welding_active=True,
                    current_A=185.0,
                    voltage_V=22.4,
                    travel_speed_m_s=0.012,
                ),
            }
        )
        payload = msg.to_v01_cell_state_dict()
        _validate_v01_strict(payload, v01_cell_state_schema)
        assert payload["process"]["welding_active"] is True
        assert payload["process"]["current_A"] == pytest.approx(185.0)
        assert payload["process"]["voltage_V"] == pytest.approx(22.4)
        assert payload["process"]["travel_speed_m_s"] == pytest.approx(0.012)


class TestSupportingModelsAndRoundTrips:
    """Verify validation and JSON round-trips for supporting Phase 1 models."""

    def test_trajectory_waypoint_validation_and_round_trip(self) -> None:
        wp = TrajectoryWaypoint(
            time_from_start_s=0.0,
            joint_positions_rad=(0.0, -0.5, 0.8, 0.0, 0.6, 0.0),
            tcp_position_m=(0.442, -0.0525, 0.835),
            tcp_orientation_xyzw=(0.0, 0.7071, 0.0, 0.7071),
            phase=WaypointPhase.WELD,
        )
        assert TrajectoryWaypoint.model_validate_json(wp.model_dump_json()) == wp

        with pytest.raises(ValidationError):
            TrajectoryWaypoint(
                time_from_start_s=-0.1,
                joint_positions_rad=(0.0,),
                tcp_position_m=(0.1, 0.2, 0.3),
                tcp_orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
                phase=WaypointPhase.WELD,
            )
        with pytest.raises(ValidationError):
            TrajectoryWaypoint(
                time_from_start_s=0.0,
                joint_positions_rad=(),
                tcp_position_m=(0.1, 0.2, 0.3),
                tcp_orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
                phase=WaypointPhase.WELD,
            )

    def test_trajectory_validation_round_trip(self) -> None:
        validation = TrajectoryValidation(
            ik=ValidationStatus.PASS,
            joint_limits=ValidationStatus.PASS,
            singularity=ValidationStatus.PASS,
            collision=ValidationStatus.PASS,
            velocity_acceleration=ValidationStatus.PASS,
            torque=ValidationStatus.NOT_RUN,
        )
        assert (
            TrajectoryValidation.model_validate_json(validation.model_dump_json())
            == validation
        )

    def test_safety_state_rejects_blank_fault(self) -> None:
        with pytest.raises(ValidationError):
            SafetyStatePayload(plc_ok=False, estop_active=False, faults=("   ",))

    def test_clamp_and_process_negative_values_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ClampStatePayload(state=ClampState.LOCKED, engaged_count=-1)
        for field_name in ("current_A", "voltage_V", "travel_speed_m_s"):
            with pytest.raises(ValidationError):
                ProcessStatePayload(welding_active=True, **{field_name: -0.1})

    def test_audit_event_validation_and_round_trip(
        self, base_timestamps: dict[str, datetime]
    ) -> None:
        event = AuditEvent(
            event_id="evt_0001",
            timestamp=base_timestamps["sample_time"] + timedelta(milliseconds=5),
            event_type="state_transition",
            cell_state=CellState.READY,
            fault_code=FaultCode.NONE,
            decision_id="cmd_0001",
            frame_id="robot_base",
            message="All safety checks passed",
            data_quality=DataQuality.OK,
        )
        assert AuditEvent.model_validate_json(event.model_dump_json()) == event

        for bad_kw in (
            {"decision_id": "   "},
            {"event_id": ""},
            {"event_type": "  "},
            {"frame_id": ""},
        ):
            kw: dict[str, Any] = {
                "event_id": "evt_0001",
                "timestamp": base_timestamps["sample_time"],
                "event_type": "state_transition",
                "cell_state": CellState.READY,
                "frame_id": "robot_base",
                "message": "ok",
            }
            kw.update(bad_kw)
            with pytest.raises(ValidationError):
                AuditEvent(**kw)

    def test_cell_state_message_round_trip(
        self, sample_cell_state_kwargs: dict[str, Any]
    ) -> None:
        msg = CellStateMessage(**sample_cell_state_kwargs)
        assert CellStateMessage.model_validate_json(msg.model_dump_json()) == msg

    def test_sub_payload_models_instantiable(self) -> None:
        assert (
            FixtureStatePayload(state=FixtureState.LOCKED, angle_rad=0.0).state
            == FixtureState.LOCKED
        )
        assert ClampStatePayload(state=ClampState.LOCKED).state == ClampState.LOCKED
        assert (
            ProcessStatePayload(
                welding_active=False,
                current_A=None,
                voltage_V=None,
                travel_speed_m_s=None,
            ).welding_active
            is False
        )
        assert (
            SafetyStatePayload(
                plc_ok=True, estop_active=False, faults=()
            ).plc_ok
            is True
        )
        assert (
            CommandAck(
                decision_id="cmd_0001", status=CommandStatus.ACCEPTED, message="queued"
            ).status
            == CommandStatus.ACCEPTED
        )
