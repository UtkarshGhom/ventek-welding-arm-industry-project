"""Phase 3 tests for adapter ABCs, stateful mocks, and nominal cell workflow."""

from __future__ import annotations

import inspect
import math
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import pytest
from pydantic import ValidationError

import ventek_cell.adapters as adapters_pkg
from ventek_cell.adapters import (
    DEFAULT_CLAMP_COUNT,
    DEFAULT_FIXTURE_ANGLE_MAX_RAD,
    DEFAULT_FIXTURE_ANGLE_MIN_RAD,
    DEFAULT_FIXTURE_ANGLE_TOL_RAD,
    DEFAULT_FRAME_ID,
    DEFAULT_HOME_POSITION_RAD,
    DEFAULT_JOINT_LIMITS_RAD,
    DEFAULT_JOINT_NAMES,
    DEFAULT_PLC_TIMEOUT_S,
    DEFAULT_SENSOR_STALE_TIMEOUT_S,
    AdapterError,
    FixtureClampAdapter,
    FixtureClampError,
    FixtureClampSnapshot,
    MockFixtureClampAdapter,
    MockPLCSafetyAdapter,
    MockRobotAdapter,
    MockSensorAggregator,
    PLCSafetyAdapter,
    PLCSafetyReadError,
    PLCSafetySnapshot,
    RobotAdapter,
    RobotAdapterError,
    SensorAdapterError,
    SensorAggregator,
    SensorSnapshot,
    TrajectoryExecutionResult,
)
from ventek_cell.core.coordinator import CellCoordinator
from ventek_cell.core.state_machine import CellStateMachine
from ventek_cell.schemas import (
    CellCommand,
    CellState,
    ClampState,
    ClampStatePayload,
    CommandAction,
    CommandStatus,
    DataQuality,
    DataQualityReport,
    FaultCode,
    FixtureState,
    FixtureStatePayload,
    PayloadTimestamps,
    Pose3D,
    QuaternionXYZW,
    RobotOperationalState,
    RobotStatePayload,
    SafetyStatePayload,
    SensorFrame,
    TrajectoryWaypoint,
    WaypointPhase,
)

UTC_ORIGIN = datetime(2026, 10, 25, 14, 0, 0, tzinfo=timezone.utc)

EXPECTED_EXPORTS: frozenset[str] = frozenset(
    {
        "DEFAULT_JOINT_NAMES",
        "DEFAULT_HOME_POSITION_RAD",
        "DEFAULT_FRAME_ID",
        "DEFAULT_CLAMP_COUNT",
        "DEFAULT_FIXTURE_ANGLE_MIN_RAD",
        "DEFAULT_FIXTURE_ANGLE_MAX_RAD",
        "DEFAULT_FIXTURE_ANGLE_TOL_RAD",
        "DEFAULT_SENSOR_STALE_TIMEOUT_S",
        "DEFAULT_PLC_TIMEOUT_S",
        "DEFAULT_JOINT_LIMITS_RAD",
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
        "ClockFn",
        "SleepFn",
        "MockRobotAdapter",
        "MockFixtureClampAdapter",
        "MockPLCSafetyAdapter",
        "MockSensorAggregator",
    }
)

FORBIDDEN_PLC_METHOD_TOKENS: tuple[str, ...] = (
    "write",
    "reset",
    "override",
    "clear",
    "force",
    "bypass",
    "unlock",
    "set",
    "enable",
    "disable",
    "acknowledge",
    "command",
)


class VirtualClock:
    """Deterministic virtual UTC clock with zero wall-clock sleeping."""

    def __init__(self, start: datetime = UTC_ORIGIN) -> None:
        self._now = start
        self.slept_s: float = 0.0
        self.sleep_calls: list[float] = []

    def now(self) -> datetime:
        """Return the current virtual UTC timestamp."""
        return self._now

    def __call__(self) -> datetime:
        """Return the current virtual UTC timestamp (callable adapter)."""
        return self._now

    def advance(self, seconds: float) -> datetime:
        """Advance virtual time forward by ``seconds`` without sleeping."""
        self._now = self._now + timedelta(seconds=seconds)
        return self._now

    def sleep(self, seconds: float) -> None:
        """Simulate latency by advancing virtual time without wall-clock sleep."""
        if seconds < 0.0:
            raise ValueError(f"Virtual sleep duration must be >= 0.0, got {seconds}.")
        self.sleep_calls.append(seconds)
        self.slept_s += seconds
        self.advance(seconds)


def _make_pose(
    position_m: tuple[float, float, float] = (0.5, 0.1, 0.7),
    frame_id: str = DEFAULT_FRAME_ID,
) -> Pose3D:
    return Pose3D(
        position_m=position_m,
        orientation_xyzw=QuaternionXYZW(x=0.0, y=0.7071, z=0.0, w=0.7071),
        frame_id=frame_id,
    )


def _make_timestamps(ts: datetime) -> PayloadTimestamps:
    return PayloadTimestamps(
        sample_time=ts,
        publish_time=ts,
        arrival_time=ts,
    )


def _make_sensor_frame(
    sensor_id: str,
    seq: int,
    sample_time: datetime,
    *,
    quality: DataQuality = DataQuality.OK,
    is_stale: bool = False,
    sequence_gap_detected: bool = False,
    expected_seq: Optional[int] = None,
    actual_seq: Optional[int] = None,
    age_s: float = 0.0,
    reasons: tuple[str, ...] = (),
    frame_id: str = DEFAULT_FRAME_ID,
    producer: str = "team3_vision",
    readings: Optional[dict[str, Any]] = None,
) -> SensorFrame:
    if (quality != DataQuality.OK or is_stale) and not reasons:
        reasons = ("sensor degraded",)
    return SensorFrame(
        producer=producer,
        sensor_id=sensor_id,
        seq=seq,
        frame_id=frame_id,
        timestamps=_make_timestamps(sample_time),
        data_quality=DataQualityReport(
            quality=quality,
            is_stale=is_stale,
            sequence_gap_detected=sequence_gap_detected,
            expected_seq=expected_seq,
            actual_seq=actual_seq,
            age_s=age_s,
            reasons=reasons,
        ),
        pose=_make_pose(frame_id=frame_id),
        readings=readings if readings is not None else {"seam_confidence": 0.99},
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
) -> CellCommand:
    if action == CommandAction.LOAD_JOB and job_id is None:
        job_id = "job_nominal_001"
    if action == CommandAction.ROTATE_FIXTURE and target_fixture_angle_rad is None:
        target_fixture_angle_rad = 0.785398
    if action == CommandAction.EXECUTE_WELD and trajectory_ref is None:
        trajectory_ref = "traj_nominal_001"
    return CellCommand(
        decision_id=decision_id,
        seq=seq,
        action=action,
        frame_id=DEFAULT_FRAME_ID,
        timestamps=_make_timestamps(now),
        timeout_s=timeout_s,
        job_id=job_id,
        target_fixture_angle_rad=target_fixture_angle_rad,
        trajectory_ref=trajectory_ref,
        human_confirmed=human_confirmed,
    )


def _make_nominal_waypoints() -> tuple[TrajectoryWaypoint, ...]:
    quat = (0.0, 0.7071, 0.0, 0.7071)
    return (
        TrajectoryWaypoint(
            time_from_start_s=0.0,
            joint_positions_rad=(0.0, -1.2, 1.3, 0.0, 0.1, 0.0),
            tcp_position_m=(0.45, -0.05, 0.75),
            tcp_orientation_xyzw=quat,
            phase=WaypointPhase.APPROACH,
        ),
        TrajectoryWaypoint(
            time_from_start_s=0.5,
            joint_positions_rad=(0.1, -1.0, 1.1, 0.0, 0.2, 0.0),
            tcp_position_m=(0.50, 0.0, 0.60),
            tcp_orientation_xyzw=quat,
            phase=WaypointPhase.WELD,
        ),
        TrajectoryWaypoint(
            time_from_start_s=1.0,
            joint_positions_rad=(0.0, -1.4, 1.5, 0.0, 0.0, 0.0),
            tcp_position_m=(0.45, -0.05, 0.80),
            tcp_orientation_xyzw=quat,
            phase=WaypointPhase.RETREAT,
        ),
    )


def _make_healthy_robot_state() -> RobotStatePayload:
    return RobotStatePayload(
        robot_state=RobotOperationalState.IDLE,
        joint_names=DEFAULT_JOINT_NAMES,
        joint_positions_rad=DEFAULT_HOME_POSITION_RAD,
        tcp_position_m=(0.442, -0.0525, 0.835),
        tcp_orientation_xyzw=(0.0, 0.7071, 0.0, 0.7071),
    )


def _make_healthy_plc_snapshot(ts: datetime, *, seq: int = 1) -> PLCSafetySnapshot:
    return PLCSafetySnapshot(
        safety=SafetyStatePayload(plc_ok=True, estop_active=False),
        estop_ok=True,
        guard_closed=True,
        safety_relay_ok=True,
        interlocks_ok=True,
        plc_heartbeat_ok=True,
        seq=seq,
        timestamp=ts,
    )


def _public_class_members(cls: type[Any]) -> set[str]:
    """Return non-underscore public attribute names declared on ``cls`` or its bases."""
    return {
        name
        for name in dir(cls)
        if not name.startswith("_")
    }


# ---------------------------------------------------------------------------
# 1. ABC & Read-Only Contract Tests
# ---------------------------------------------------------------------------


class TestAdapterContracts:
    """Verify ABC enforcement, exports, read-only PLC contract, and snapshots."""

    def test_exports_exact_phase3_symbols(self) -> None:
        assert set(adapters_pkg.__all__) == EXPECTED_EXPORTS
        assert len(adapters_pkg.__all__) == len(EXPECTED_EXPORTS)
        for symbol in EXPECTED_EXPORTS:
            assert hasattr(adapters_pkg, symbol), f"Missing export: {symbol}"

    def test_default_constants_match_cell_config(
        self,
        cell_config: dict[str, Any],
    ) -> None:
        assert DEFAULT_JOINT_NAMES == tuple(cell_config["robot"]["joint_names"])
        assert DEFAULT_HOME_POSITION_RAD == tuple(
            cell_config["robot"]["home_position_rad"]
        )
        assert DEFAULT_FRAME_ID == cell_config["frames"]["default_state_frame"]
        assert DEFAULT_CLAMP_COUNT == cell_config["clamps"]["count"]
        assert DEFAULT_FIXTURE_ANGLE_MIN_RAD == pytest.approx(
            cell_config["fixture"]["angle_min_rad"]
        )
        assert DEFAULT_FIXTURE_ANGLE_MAX_RAD == pytest.approx(
            cell_config["fixture"]["angle_max_rad"]
        )
        assert DEFAULT_FIXTURE_ANGLE_TOL_RAD > 0.0
        assert DEFAULT_SENSOR_STALE_TIMEOUT_S == pytest.approx(
            cell_config["timeouts_s"]["sensor_stale_timeout_s"]
        )
        assert DEFAULT_PLC_TIMEOUT_S == pytest.approx(
            cell_config["timeouts_s"]["plc_timeout_s"]
        )
        expected_limits = {
            name: (bounds["min"], bounds["max"])
            for name, bounds in cell_config["robot"]["joint_limits_rad"].items()
        }
        assert dict(DEFAULT_JOINT_LIMITS_RAD) == expected_limits

    def test_exception_hierarchy(self) -> None:
        for exc_cls in (
            RobotAdapterError,
            FixtureClampError,
            PLCSafetyReadError,
            SensorAdapterError,
        ):
            err = exc_cls("boom")
            assert isinstance(err, AdapterError)
            assert err.message == "boom"

    @pytest.mark.parametrize(
        "abc_cls",
        [RobotAdapter, FixtureClampAdapter, PLCSafetyAdapter, SensorAggregator],
    )
    def test_abcs_cannot_be_instantiated(self, abc_cls: type[Any]) -> None:
        with pytest.raises(TypeError):
            abc_cls()

    def test_mocks_implement_abcs(self) -> None:
        clock = VirtualClock()
        assert isinstance(
            MockRobotAdapter(clock=clock.now, sleep_fn=clock.sleep), RobotAdapter
        )
        assert isinstance(
            MockFixtureClampAdapter(clock=clock.now, sleep_fn=clock.sleep),
            FixtureClampAdapter,
        )
        assert isinstance(
            MockPLCSafetyAdapter(clock=clock.now, sleep_fn=clock.sleep),
            PLCSafetyAdapter,
        )
        assert isinstance(MockSensorAggregator(clock=clock.now), SensorAggregator)

    def test_plc_safety_adapter_and_mock_read_only_introspection(self) -> None:
        abc_public = _public_class_members(PLCSafetyAdapter)
        assert abc_public, "PLCSafetyAdapter must declare read methods."

        offenders: list[str] = []
        for name in sorted(abc_public):
            lowered = name.lower()
            for token in FORBIDDEN_PLC_METHOD_TOKENS:
                if token in lowered:
                    offenders.append(f"{name} (contains '{token}')")
        assert not offenders, (
            f"PLCSafetyAdapter exposes non-read-only members: {offenders}"
        )

        # Also inspect MockPLCSafetyAdapter public members (methods + data descriptors/properties).
        mock_public = _public_class_members(MockPLCSafetyAdapter)
        extra_members = mock_public - abc_public
        for name in sorted(extra_members):
            assert name.startswith("inject_") or name == "clear_injections", (
                f"Unexpected extra public member on MockPLCSafetyAdapter: {name!r}"
            )
            member = inspect.getattr_static(MockPLCSafetyAdapter, name)
            assert callable(member), (
                f"Extra public member {name!r} must be a sim-only injector method."
            )

        # Confirm zero writable properties on either ABC or mock.
        for cls in (PLCSafetyAdapter, MockPLCSafetyAdapter):
            for name, attr in inspect.getmembers(cls):
                if name.startswith("_"):
                    continue
                if isinstance(attr, property):
                    assert attr.fset is None, (
                        f"{cls.__name__}.{name} must not expose a writable setter."
                    )

    def test_fixture_clamp_snapshot_immutability_and_validators(self) -> None:
        snap = FixtureClampSnapshot(
            fixture=FixtureStatePayload(state=FixtureState.LOCKED, angle_rad=0.0),
            clamps=ClampStatePayload(state=ClampState.LOCKED, engaged_count=4),
            clamp_states=(ClampState.LOCKED,) * 4,
            timestamp=UTC_ORIGIN,
        )
        with pytest.raises(ValidationError):
            snap.target_angle_rad = 1.0  # type: ignore[misc]

        # Empty clamp_states is allowed.
        empty_snap = FixtureClampSnapshot(
            fixture=FixtureStatePayload(state=FixtureState.LOCKED, angle_rad=0.0),
            clamps=ClampStatePayload(state=ClampState.LOCKED, engaged_count=4),
            clamp_states=(),
            timestamp=UTC_ORIGIN,
        )
        assert empty_snap.clamp_states == ()

        # UNLOCKED / ERROR snapshots with engaged_count=0 are valid.
        unlocked_snap = FixtureClampSnapshot(
            fixture=FixtureStatePayload(state=FixtureState.LOCKED, angle_rad=0.0),
            clamps=ClampStatePayload(state=ClampState.UNLOCKED, engaged_count=0),
            clamp_states=(ClampState.UNLOCKED,) * 4,
            timestamp=UTC_ORIGIN,
        )
        assert unlocked_snap.clamps.engaged_count == 0

        error_snap = FixtureClampSnapshot(
            fixture=FixtureStatePayload(state=FixtureState.ERROR, angle_rad=0.0),
            clamps=ClampStatePayload(state=ClampState.ERROR, engaged_count=0),
            clamp_states=(ClampState.ERROR,) * 4,
            timestamp=UTC_ORIGIN,
        )
        assert error_snap.clamps.engaged_count == 0

        # Mismatched engaged_count rejected.
        with pytest.raises(ValidationError, match="engaged_count"):
            FixtureClampSnapshot(
                fixture=FixtureStatePayload(state=FixtureState.LOCKED, angle_rad=0.0),
                clamps=ClampStatePayload(state=ClampState.LOCKED, engaged_count=3),
                clamp_states=(ClampState.LOCKED,) * 4,
                timestamp=UTC_ORIGIN,
            )

        # Mismatched aggregate clamps.state vs clamp_states rejected.
        mismatched_cases = [
            (ClampState.UNLOCKED, (ClampState.LOCKED,) * 4, 4),
            (ClampState.ERROR, (ClampState.LOCKED,) * 4, 4),
            (
                ClampState.LOCKED,
                (ClampState.LOCKED, ClampState.UNLOCKED, ClampState.LOCKED, ClampState.LOCKED),
                3,
            ),
            (
                ClampState.LOCKED,
                (ClampState.ERROR, ClampState.LOCKED, ClampState.LOCKED, ClampState.LOCKED),
                3,
            ),
            (
                ClampState.UNLOCKED,
                (ClampState.ERROR, ClampState.UNLOCKED, ClampState.UNLOCKED, ClampState.UNLOCKED),
                0,
            ),
        ]
        for agg_state, per_clamp, count in mismatched_cases:
            with pytest.raises(ValidationError):
                FixtureClampSnapshot(
                    fixture=FixtureStatePayload(state=FixtureState.LOCKED, angle_rad=0.0),
                    clamps=ClampStatePayload(state=agg_state, engaged_count=count),
                    clamp_states=per_clamp,
                    timestamp=UTC_ORIGIN,
                )

    @pytest.mark.parametrize(
        ("estop_active", "estop_ok", "guard_closed", "relay_ok", "interlocks_ok", "heartbeat_ok"),
        [
            (True, False, True, True, True, True),
            (False, True, False, True, True, True),
            (False, True, True, False, True, True),
            (False, True, True, True, False, True),
            (False, True, True, True, True, False),
        ],
    )
    def test_plc_safety_snapshot_rejects_plc_ok_when_unhealthy(
        self,
        estop_active: bool,
        estop_ok: bool,
        guard_closed: bool,
        relay_ok: bool,
        interlocks_ok: bool,
        heartbeat_ok: bool,
    ) -> None:
        with pytest.raises(ValidationError, match="plc_ok"):
            PLCSafetySnapshot(
                safety=SafetyStatePayload(plc_ok=True, estop_active=estop_active),
                estop_ok=estop_ok,
                guard_closed=guard_closed,
                safety_relay_ok=relay_ok,
                interlocks_ok=interlocks_ok,
                plc_heartbeat_ok=heartbeat_ok,
                timestamp=UTC_ORIGIN,
            )

    def test_plc_safety_snapshot_immutability_required_fields_and_is_healthy(self) -> None:
        healthy = _make_healthy_plc_snapshot(UTC_ORIGIN)
        assert healthy.is_healthy is True

        with pytest.raises(ValidationError):
            healthy.seq = 99  # type: ignore[misc]

        # plc_heartbeat_ok is strictly required (no silent healthy default).
        with pytest.raises(ValidationError):
            PLCSafetySnapshot(  # type: ignore[call-arg]
                safety=SafetyStatePayload(plc_ok=True, estop_active=False),
                estop_ok=True,
                guard_closed=True,
                safety_relay_ok=True,
                interlocks_ok=True,
                timestamp=UTC_ORIGIN,
            )

        # estop_ok must be inverse of estop_active.
        with pytest.raises(ValidationError, match="estop_ok"):
            PLCSafetySnapshot(
                safety=SafetyStatePayload(plc_ok=True, estop_active=True),
                estop_ok=True,
                guard_closed=True,
                safety_relay_ok=True,
                interlocks_ok=True,
                plc_heartbeat_ok=True,
                timestamp=UTC_ORIGIN,
            )

        # plc_ok=False with all individual flags True is allowed and reports unhealthy.
        plc_down = PLCSafetySnapshot(
            safety=SafetyStatePayload(plc_ok=False, estop_active=False),
            estop_ok=True,
            guard_closed=True,
            safety_relay_ok=True,
            interlocks_ok=True,
            plc_heartbeat_ok=True,
            timestamp=UTC_ORIGIN,
        )
        assert plc_down.is_healthy is False

        # Active faults/fault_codes force is_healthy to False even if flags are True.
        with_fault_text = PLCSafetySnapshot(
            safety=SafetyStatePayload(
                plc_ok=True,
                estop_active=False,
                faults=("minor plc warning",),
            ),
            estop_ok=True,
            guard_closed=True,
            safety_relay_ok=True,
            interlocks_ok=True,
            plc_heartbeat_ok=True,
            timestamp=UTC_ORIGIN,
        )
        assert with_fault_text.is_healthy is False

        with_fault_code = PLCSafetySnapshot(
            safety=SafetyStatePayload(
                plc_ok=True,
                estop_active=False,
                fault_codes=(FaultCode.PLC_SAFETY_FAULT,),
            ),
            estop_ok=True,
            guard_closed=True,
            safety_relay_ok=True,
            interlocks_ok=True,
            plc_heartbeat_ok=True,
            timestamp=UTC_ORIGIN,
        )
        assert with_fault_code.is_healthy is False

    def test_trajectory_result_and_sensor_snapshot_validators(self) -> None:
        result = TrajectoryExecutionResult(
            trajectory_ref="traj_001",
            waypoints_executed=3,
            final_state=_make_healthy_robot_state(),
            duration_s=1.0,
            timestamp=UTC_ORIGIN,
        )
        with pytest.raises(ValidationError):
            result.completed = False  # type: ignore[misc]

        failed_result = TrajectoryExecutionResult(
            trajectory_ref="traj_fail",
            waypoints_executed=1,
            final_state=_make_healthy_robot_state(),
            duration_s=0.2,
            completed=False,
            timestamp=UTC_ORIGIN,
        )
        assert failed_result.message == ""

        frame = _make_sensor_frame("cam_0", 7, UTC_ORIGIN, age_s=0.05)
        ok_report = DataQualityReport(
            quality=DataQuality.OK,
            is_stale=False,
            age_s=0.05,
        )
        sensor_snap = SensorSnapshot(
            sensor_id="cam_0",
            frame=frame,
            data_quality=ok_report,
            last_seq=7,
            last_sample_time=UTC_ORIGIN,
            age_s=0.05,
            timestamp=UTC_ORIGIN,
        )
        with pytest.raises(ValidationError):
            sensor_snap.sensor_id = "other"  # type: ignore[misc]

        # frame=None with quality=OK must fail closed.
        with pytest.raises(ValidationError):
            SensorSnapshot(
                sensor_id="cam_0",
                frame=None,
                data_quality=DataQualityReport(quality=DataQuality.OK),
                timestamp=UTC_ORIGIN,
            )

        # sensor_id mismatch.
        with pytest.raises(ValidationError):
            SensorSnapshot(
                sensor_id="cam_other",
                frame=frame,
                data_quality=ok_report,
                last_seq=7,
                last_sample_time=UTC_ORIGIN,
                age_s=0.05,
                timestamp=UTC_ORIGIN,
            )

        # last_seq mismatch.
        with pytest.raises(ValidationError):
            SensorSnapshot(
                sensor_id="cam_0",
                frame=frame,
                data_quality=ok_report,
                last_seq=8,
                last_sample_time=UTC_ORIGIN,
                age_s=0.05,
                timestamp=UTC_ORIGIN,
            )

        # last_sample_time mismatch.
        with pytest.raises(ValidationError):
            SensorSnapshot(
                sensor_id="cam_0",
                frame=frame,
                data_quality=ok_report,
                last_seq=7,
                last_sample_time=UTC_ORIGIN + timedelta(seconds=1),
                age_s=0.05,
                timestamp=UTC_ORIGIN,
            )

        # age_s != data_quality.age_s mismatch.
        with pytest.raises(ValidationError):
            SensorSnapshot(
                sensor_id="cam_0",
                frame=frame,
                data_quality=ok_report,
                last_seq=7,
                last_sample_time=UTC_ORIGIN,
                age_s=0.25,
                timestamp=UTC_ORIGIN,
            )


# ---------------------------------------------------------------------------
# 2. Stateful Mock Adapter Unit Tests (VirtualClock, zero real sleep)
# ---------------------------------------------------------------------------


class TestMockRobotAdapter:
    """Exercise motion, validation, latency, and fault injection on MockRobotAdapter."""

    def test_joint_and_tcp_moves_clearance_and_sleep_calls(self) -> None:
        clock = VirtualClock()
        robot = MockRobotAdapter(latency_s=0.02, clock=clock.now, sleep_fn=clock.sleep)

        assert robot.is_ready() is True
        assert robot.is_at_safe_clearance() is True
        assert robot.command_count == 0

        target_joints = (0.2, -1.0, 1.1, 0.1, 0.3, -0.2)
        state = robot.move_joints(target_joints, velocity_scale=0.8)
        assert state.joint_positions_rad == target_joints
        assert state.robot_state == RobotOperationalState.IDLE
        assert clock.sleep_calls == [0.02]
        assert robot.command_count == 1
        assert robot.is_at_safe_clearance() is False

        pose = _make_pose((0.6, 0.2, 0.65))
        tcp_state = robot.move_tcp(pose, velocity_scale=0.5)
        assert tcp_state.tcp_position_m == pose.position_m
        assert tcp_state.tcp_orientation_xyzw == pytest.approx(
            pose.orientation_xyzw.as_list()
        )
        assert clock.sleep_calls == [0.02, 0.02]
        assert robot.command_count == 2

        home_state = robot.move_joints(DEFAULT_HOME_POSITION_RAD)
        assert home_state.joint_positions_rad == DEFAULT_HOME_POSITION_RAD
        assert clock.sleep_calls == [0.02, 0.02, 0.02]
        assert robot.command_count == 3
        assert robot.is_at_safe_clearance() is True

    def test_move_tcp_validation_and_interlocks(self) -> None:
        clock = VirtualClock()
        robot = MockRobotAdapter(latency_s=0.02, clock=clock.now, sleep_fn=clock.sleep)

        # Cross-frame pose rejected.
        with pytest.raises(RobotAdapterError) as frame_exc:
            robot.move_tcp(_make_pose(frame_id="camera_optical"))
        assert frame_exc.value.fault_code == FaultCode.SCHEMA_VALIDATION_ERROR

        # Non-Pose3D rejected.
        with pytest.raises(RobotAdapterError) as type_exc:
            robot.move_tcp("not_a_pose")  # type: ignore[arg-type]
        assert type_exc.value.fault_code == FaultCode.SCHEMA_VALIDATION_ERROR

        # Invalid velocity_scale and timeout_s.
        with pytest.raises(RobotAdapterError) as vel_exc:
            robot.move_tcp(_make_pose(), velocity_scale=0.0)
        assert vel_exc.value.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS

        with pytest.raises(RobotAdapterError) as bad_to_exc:
            robot.move_tcp(_make_pose(), timeout_s=-1.0)
        assert bad_to_exc.value.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS

        # Timeout exceeded.
        with pytest.raises(RobotAdapterError) as to_exc:
            robot.move_tcp(_make_pose(), timeout_s=0.005)
        assert to_exc.value.fault_code == FaultCode.COMMAND_TIMEOUT
        assert clock.sleep_calls == [0.02]

        # Safe stop blocks move_tcp until cleared.
        robot.safe_stop("guard check")
        with pytest.raises(RobotAdapterError) as pause_exc:
            robot.move_tcp(_make_pose())
        assert pause_exc.value.fault_code == FaultCode.ROBOT_NOT_READY
        assert clock.sleep_calls == [0.02, 0.02]

    def test_execute_trajectory_validation_duration_and_interlocks(self) -> None:
        clock = VirtualClock()
        robot = MockRobotAdapter(latency_s=0.05, clock=clock.now, sleep_fn=clock.sleep)
        waypoints = _make_nominal_waypoints()

        result = robot.execute_trajectory("traj_001", waypoints, timeout_s=5.0)
        assert result.completed is True
        assert result.trajectory_ref == "traj_001"
        assert result.waypoints_executed == len(waypoints)
        assert result.duration_s == pytest.approx(max(waypoints[-1].time_from_start_s, 0.05))
        assert result.final_state.joint_positions_rad == waypoints[-1].joint_positions_rad
        assert result.final_state.tcp_position_m == waypoints[-1].tcp_position_m
        assert result.final_state.tcp_orientation_xyzw == pytest.approx(
            waypoints[-1].tcp_orientation_xyzw
        )
        assert robot.command_count == 1
        assert clock.sleep_calls == [0.05]

        # Equal consecutive timestamps (0.5, 0.5) are allowed; duration_s >= latency_s.
        quat = (0.0, 0.7071, 0.0, 0.7071)
        equal_wps = (
            TrajectoryWaypoint(
                time_from_start_s=0.5,
                joint_positions_rad=DEFAULT_HOME_POSITION_RAD,
                tcp_position_m=(0.45, 0.0, 0.75),
                tcp_orientation_xyzw=quat,
                phase=WaypointPhase.APPROACH,
            ),
            TrajectoryWaypoint(
                time_from_start_s=0.5,
                joint_positions_rad=(0.1, -1.2, 1.3, 0.0, 0.0, 0.0),
                tcp_position_m=(0.48, 0.0, 0.72),
                tcp_orientation_xyzw=quat,
                phase=WaypointPhase.WELD,
            ),
        )
        eq_res = robot.execute_trajectory("traj_eq", equal_wps)
        assert eq_res.duration_s == pytest.approx(0.5)
        assert robot.command_count == 2

        # When latency_s > last_time_s, duration_s equals latency_s.
        slow_robot = MockRobotAdapter(latency_s=0.2, clock=clock.now, sleep_fn=clock.sleep)
        short_wp = (
            TrajectoryWaypoint(
                time_from_start_s=0.05,
                joint_positions_rad=DEFAULT_HOME_POSITION_RAD,
                tcp_position_m=(0.45, 0.0, 0.75),
                tcp_orientation_xyzw=quat,
                phase=WaypointPhase.APPROACH,
            ),
        )
        slow_res = slow_robot.execute_trajectory("traj_slow", short_wp)
        assert slow_res.duration_s == pytest.approx(0.2)

        # Empty waypoints.
        with pytest.raises(RobotAdapterError) as empty_exc:
            robot.execute_trajectory("traj_empty", ())
        assert empty_exc.value.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS

        # Blank trajectory_ref.
        with pytest.raises(RobotAdapterError) as ref_exc:
            robot.execute_trajectory("   ", waypoints)
        assert ref_exc.value.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS

        # Non-monotonic waypoint times.
        with pytest.raises(RobotAdapterError) as non_mono_exc:
            robot.execute_trajectory("traj_non_mono", (waypoints[1], waypoints[0]))
        assert non_mono_exc.value.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS

        # Out-of-bounds waypoint joint.
        oob_wp = (
            TrajectoryWaypoint(
                time_from_start_s=0.0,
                joint_positions_rad=(9.9, 0.0, 0.0, 0.0, 0.0, 0.0),
                tcp_position_m=(0.45, 0.0, 0.75),
                tcp_orientation_xyzw=quat,
                phase=WaypointPhase.APPROACH,
            ),
        )
        with pytest.raises(RobotAdapterError) as oob_exc:
            robot.execute_trajectory("traj_oob", oob_wp)
        assert oob_exc.value.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS

        # Wrong waypoint joint length.
        short_joints_wp = (
            TrajectoryWaypoint(
                time_from_start_s=0.0,
                joint_positions_rad=(0.0, 0.0, 0.0),
                tcp_position_m=(0.45, 0.0, 0.75),
                tcp_orientation_xyzw=quat,
                phase=WaypointPhase.APPROACH,
            ),
        )
        with pytest.raises(RobotAdapterError) as len_exc:
            robot.execute_trajectory("traj_short", short_joints_wp)
        assert len_exc.value.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS

        # Non-TrajectoryWaypoint element.
        with pytest.raises(RobotAdapterError) as elem_exc:
            robot.execute_trajectory("traj_bad_elem", ("bad",))  # type: ignore[arg-type]
        assert elem_exc.value.fault_code == FaultCode.SCHEMA_VALIDATION_ERROR

        # Timeout exceeded.
        with pytest.raises(RobotAdapterError) as to_exc:
            robot.execute_trajectory("traj_to", waypoints, timeout_s=0.01)
        assert to_exc.value.fault_code == FaultCode.COMMAND_TIMEOUT

        # Paused and faulted states block trajectory execution.
        robot.safe_stop("pause before weld")
        with pytest.raises(RobotAdapterError) as paused_exc:
            robot.execute_trajectory("traj_paused", waypoints)
        assert paused_exc.value.fault_code == FaultCode.ROBOT_NOT_READY

        robot.inject_fault(FaultCode.COLLISION_DETECTED, "bumped part")
        with pytest.raises(RobotAdapterError) as fault_exc:
            robot.execute_trajectory("traj_fault", waypoints)
        assert fault_exc.value.fault_code == FaultCode.COLLISION_DETECTED

    def test_move_joints_safe_stop_and_numeric_validation(self) -> None:
        clock = VirtualClock()
        robot = MockRobotAdapter(latency_s=0.01, clock=clock.now, sleep_fn=clock.sleep)

        stopped = robot.safe_stop("operator pause")
        assert stopped.robot_state == RobotOperationalState.PAUSED
        assert robot.is_ready() is False

        # PAUSED must block move_joints BEFORE clear_fault_injection().
        with pytest.raises(RobotAdapterError) as pause_exc:
            robot.move_joints(DEFAULT_HOME_POSITION_RAD)
        assert pause_exc.value.fault_code == FaultCode.ROBOT_NOT_READY
        assert clock.sleep_calls == [0.01]

        # safe_stop() preserves FAULT state.
        robot.inject_fault(FaultCode.ROBOT_NOT_READY, "servo fault")
        after_stop = robot.safe_stop("secondary stop")
        assert after_stop.robot_state == RobotOperationalState.FAULT

        robot.clear_fault_injection()
        assert robot.is_ready() is True

        # velocity_scale rejections (incl. bool/NaN/inf).
        for bad_vel in (0.0, 1.5, True, float("nan"), float("inf")):
            with pytest.raises(RobotAdapterError) as vel_exc:
                robot.move_joints(DEFAULT_HOME_POSITION_RAD, velocity_scale=bad_vel)
            assert vel_exc.value.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS

        # Joint count mismatch & out-of-limit target.
        with pytest.raises(RobotAdapterError) as len_exc:
            robot.move_joints((0.0, 0.0, 0.0))
        assert len_exc.value.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS

        with pytest.raises(RobotAdapterError) as oob_exc:
            robot.move_joints((10.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        assert oob_exc.value.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS

        # bool / NaN / inf in joint vector rejected.
        for bad_val in (True, float("nan"), float("inf"), float("-inf")):
            with pytest.raises(RobotAdapterError) as bad_j_exc:
                robot.move_joints((bad_val, 0.0, 0.0, 0.0, 0.0, 0.0))
            assert bad_j_exc.value.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS

        # Invalid timeout_s & latency > timeout_s.
        for bad_to in (0.0, -1.0, True, float("nan"), float("inf")):
            with pytest.raises(RobotAdapterError) as bad_to_exc:
                robot.move_joints(DEFAULT_HOME_POSITION_RAD, timeout_s=bad_to)
            assert bad_to_exc.value.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS

        with pytest.raises(RobotAdapterError) as to_exc:
            robot.move_joints(DEFAULT_HOME_POSITION_RAD, timeout_s=0.001)
        assert to_exc.value.fault_code == FaultCode.COMMAND_TIMEOUT

    def test_fault_collision_timeout_injection_and_clear(self) -> None:
        clock = VirtualClock()
        robot = MockRobotAdapter(latency_s=0.01, clock=clock.now, sleep_fn=clock.sleep)

        robot.inject_fault(FaultCode.ROBOT_NOT_READY, "servo fault")
        assert robot.is_ready() is False
        with pytest.raises(RobotAdapterError) as exc_info:
            robot.move_joints(DEFAULT_HOME_POSITION_RAD)
        assert exc_info.value.fault_code == FaultCode.ROBOT_NOT_READY

        robot.clear_fault_injection()
        assert robot.is_ready() is True

        robot.inject_collision("fixture contact")
        assert robot.is_ready() is False
        with pytest.raises(RobotAdapterError) as col_exc:
            robot.move_tcp(_make_pose())
        assert col_exc.value.fault_code == FaultCode.COLLISION_DETECTED

        robot.clear_fault_injection()
        robot.inject_next_call_timeout()
        with pytest.raises(RobotAdapterError) as to_exc:
            robot.move_joints(DEFAULT_HOME_POSITION_RAD)
        assert to_exc.value.fault_code == FaultCode.COMMAND_TIMEOUT

        # One-shot timeout clears automatically on subsequent call.
        recovered = robot.move_joints(DEFAULT_HOME_POSITION_RAD)
        assert recovered.joint_positions_rad == DEFAULT_HOME_POSITION_RAD


class TestMockFixtureClampAdapter:
    """Exercise fixture indexing, clamp interlocks, and fault injection."""

    def test_defaults_rotate_verify_clamps_and_sleep_calls(self) -> None:
        clock = VirtualClock()
        fixture = MockFixtureClampAdapter(
            latency_s=0.02, clock=clock.now, sleep_fn=clock.sleep
        )

        snap = fixture.get_snapshot()
        assert len(snap.clamp_states) == DEFAULT_CLAMP_COUNT
        assert snap.clamps.engaged_count == DEFAULT_CLAMP_COUNT
        assert fixture.are_clamps_locked() is True
        assert fixture.verify_angle(0.0) is True
        assert clock.sleep_calls == [0.02]

        state = fixture.rotate_to(1.5708, speed_rad_s=0.5)
        assert state.state == FixtureState.LOCKED
        assert fixture.verify_angle(1.5708) is True
        # Exact tolerance boundary.
        assert (
            fixture.verify_angle(
                1.5708 + DEFAULT_FIXTURE_ANGLE_TOL_RAD,
                tolerance_rad=DEFAULT_FIXTURE_ANGLE_TOL_RAD,
            )
            is True
        )
        assert (
            fixture.verify_angle(
                1.5708 + DEFAULT_FIXTURE_ANGLE_TOL_RAD + 1e-6,
                tolerance_rad=DEFAULT_FIXTURE_ANGLE_TOL_RAD,
            )
            is False
        )
        assert fixture.verify_angle(0.0) is False
        assert clock.sleep_calls == [0.02, 0.02]

        # Negative tolerance rejected.
        with pytest.raises(FixtureClampError) as tol_exc:
            fixture.verify_angle(1.5708, tolerance_rad=-0.01)
        assert tol_exc.value.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS

        unlocked = fixture.unlock_clamps()
        assert unlocked.state == ClampState.UNLOCKED
        assert unlocked.engaged_count == 0
        assert fixture.are_clamps_locked() is False
        assert clock.sleep_calls == [0.02, 0.02, 0.02]

        # Clamp interlock blocks rotate_to while unlocked.
        with pytest.raises(FixtureClampError) as exc_info:
            fixture.rotate_to(0.0)
        assert exc_info.value.fault_code == FaultCode.CLAMP_INTERLOCK_OPEN

        locked = fixture.lock_clamps()
        assert locked.state == ClampState.LOCKED
        assert locked.engaged_count == DEFAULT_CLAMP_COUNT
        assert fixture.are_clamps_locked() is True
        assert clock.sleep_calls == [0.02, 0.02, 0.02, 0.02, 0.02]

    def test_bounds_timeouts_and_error_guards(self) -> None:
        clock = VirtualClock()
        fixture = MockFixtureClampAdapter(
            latency_s=0.02, clock=clock.now, sleep_fn=clock.sleep
        )

        # Out-of-bounds angle and speed validations with fault codes.
        with pytest.raises(FixtureClampError) as max_exc:
            fixture.rotate_to(DEFAULT_FIXTURE_ANGLE_MAX_RAD + 0.5)
        assert max_exc.value.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS

        with pytest.raises(FixtureClampError) as min_exc:
            fixture.rotate_to(DEFAULT_FIXTURE_ANGLE_MIN_RAD - 0.5)
        assert min_exc.value.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS

        with pytest.raises(FixtureClampError) as zero_spd_exc:
            fixture.rotate_to(0.5, speed_rad_s=0.0)
        assert zero_spd_exc.value.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS

        with pytest.raises(FixtureClampError) as over_spd_exc:
            fixture.rotate_to(0.5, speed_rad_s=1.0)
        assert over_spd_exc.value.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS

        # Timeouts on rotate_to, lock_clamps, unlock_clamps.
        with pytest.raises(FixtureClampError) as rot_to_exc:
            fixture.rotate_to(0.5, timeout_s=0.005)
        assert rot_to_exc.value.fault_code == FaultCode.COMMAND_TIMEOUT

        with pytest.raises(FixtureClampError) as lock_to_exc:
            fixture.lock_clamps(timeout_s=0.005)
        assert lock_to_exc.value.fault_code == FaultCode.COMMAND_TIMEOUT

        with pytest.raises(FixtureClampError) as unlock_to_exc:
            fixture.unlock_clamps(timeout_s=0.005)
        assert unlock_to_exc.value.fault_code == FaultCode.COMMAND_TIMEOUT

        # Jam injection blocks rotate_to AND unlock_clamps, and verify_angle returns False.
        fixture.inject_jam("rotary bearing jam")
        assert fixture.verify_angle(0.0) is False
        with pytest.raises(FixtureClampError) as jam_rot_exc:
            fixture.rotate_to(0.5)
        assert jam_rot_exc.value.fault_code == FaultCode.FIXTURE_NOT_LOCKED

        with pytest.raises(FixtureClampError) as jam_unlock_exc:
            fixture.unlock_clamps()
        assert jam_unlock_exc.value.fault_code == FaultCode.FIXTURE_NOT_LOCKED
        fixture.clear_fault_injection()

        # Angle error makes verify_angle fail.
        fixture.inject_angle_error(0.05)
        fixture.rotate_to(0.5)
        assert (
            fixture.verify_angle(0.5, tolerance_rad=DEFAULT_FIXTURE_ANGLE_TOL_RAD)
            is False
        )
        fixture.clear_fault_injection()

        # Clamp index validation strictly raises ValueError.
        with pytest.raises(ValueError):
            fixture.inject_clamp_fault(DEFAULT_CLAMP_COUNT)
        with pytest.raises(ValueError):
            fixture.inject_clamp_fault(-1)

        # Single-clamp UNLOCKED reports engaged_count == count - 1.
        fixture.inject_clamp_fault(2, ClampState.UNLOCKED)
        single_unlocked = fixture.get_clamp_state()
        assert single_unlocked.state == ClampState.UNLOCKED
        assert single_unlocked.engaged_count == DEFAULT_CLAMP_COUNT - 1
        assert fixture.are_clamps_locked() is False
        fixture.clear_fault_injection()

        # Single-clamp ERROR reports engaged_count == count - 1 and blocks lock/unlock/rotate.
        fixture.inject_clamp_fault(1, ClampState.ERROR)
        err_state = fixture.get_clamp_state()
        assert err_state.state == ClampState.ERROR
        assert err_state.engaged_count == DEFAULT_CLAMP_COUNT - 1
        assert fixture.are_clamps_locked() is False

        with pytest.raises(FixtureClampError) as err_rot_exc:
            fixture.rotate_to(0.0)
        assert err_rot_exc.value.fault_code == FaultCode.CLAMP_INTERLOCK_OPEN

        with pytest.raises(FixtureClampError) as err_unlock_exc:
            fixture.unlock_clamps()
        assert err_unlock_exc.value.fault_code == FaultCode.CLAMP_INTERLOCK_OPEN

        with pytest.raises(FixtureClampError) as err_lock_exc:
            fixture.lock_clamps()
        assert err_lock_exc.value.fault_code == FaultCode.CLAMP_INTERLOCK_OPEN

        fixture.clear_fault_injection()
        assert fixture.are_clamps_locked() is True

    def test_overshoot_and_overflow_atomicity(self) -> None:
        clock = VirtualClock()
        big_fixture = MockFixtureClampAdapter(
            initial_angle_rad=1.0,
            angle_min_rad=-1e308,
            angle_max_rad=1e308,
            clock=clock.now,
            sleep_fn=clock.sleep,
        )
        big_fixture.inject_angle_error(1e308)
        with pytest.raises(FixtureClampError) as ovf_exc:
            big_fixture.rotate_to(1e308)
        assert ovf_exc.value.fault_code == FaultCode.TRAJECTORY_OUT_OF_BOUNDS
        # Previous angle preserved atomically.
        state_after = big_fixture.get_fixture_state()
        assert math.isfinite(state_after.angle_rad)
        assert state_after.angle_rad == pytest.approx(1.0)

        # Overshoot at max bound with smaller angle error.
        bound_fixture = MockFixtureClampAdapter(
            initial_angle_rad=0.0,
            clock=clock.now,
            sleep_fn=clock.sleep,
        )
        bound_fixture.inject_angle_error(0.1)
        bound_fixture.rotate_to(DEFAULT_FIXTURE_ANGLE_MAX_RAD)
        assert bound_fixture.verify_angle(DEFAULT_FIXTURE_ANGLE_MAX_RAD) is False


class TestMockPLCSafetyAdapter:
    """Exercise read-only PLC telemetry snapshots and safety fault injections."""

    def test_seq_discipline_and_sleep_calls(self) -> None:
        clock = VirtualClock()
        plc = MockPLCSafetyAdapter(latency_s=0.01, clock=clock.now, sleep_fn=clock.sleep)

        snap1 = plc.read_safety_state()
        assert snap1.is_healthy is True
        assert snap1.seq == 1

        # Boolean telemetry getters must NOT advance seq.
        assert plc.is_estop_active() is False
        assert plc.is_guard_closed() is True
        assert plc.is_safety_relay_ok() is True
        assert plc.are_interlocks_ok() is True
        assert plc.is_plc_healthy() is True

        # read_safety_payload() advances seq by 1.
        payload = plc.read_safety_payload()
        assert payload.plc_ok is True
        assert payload.estop_active is False

        snap2 = plc.read_safety_state()
        assert snap2.seq == 3
        assert len(clock.sleep_calls) == 8
        assert all(call == 0.01 for call in clock.sleep_calls)

    def test_natural_timeout_multi_fault_dedup_and_reversible_injections(self) -> None:
        clock = VirtualClock()

        # Natural latency_s > timeout_s triggers COMMAND_TIMEOUT.
        slow_plc = MockPLCSafetyAdapter(
            latency_s=0.6,
            timeout_s=0.5,
            clock=clock.now,
            sleep_fn=clock.sleep,
        )
        with pytest.raises(PLCSafetyReadError) as nat_to_exc:
            slow_plc.read_safety_state()
        assert nat_to_exc.value.fault_code == FaultCode.COMMAND_TIMEOUT

        plc = MockPLCSafetyAdapter(latency_s=0.01, clock=clock.now, sleep_fn=clock.sleep)

        # Multi-fault deduplication in fault_codes.
        plc.inject_guard_open(True, reason="door open")
        plc.inject_relay_trip(True, reason="relay tripped")
        plc.inject_interlock_fault(True, reason="curtain tripped")
        plc.inject_heartbeat_loss(True, reason="heartbeat missed")
        payload = plc.read_safety_payload()
        assert payload.plc_ok is False
        assert payload.fault_codes == (FaultCode.PLC_SAFETY_FAULT,)
        assert payload.faults == (
            "door open",
            "relay tripped",
            "curtain tripped",
            "heartbeat missed",
        )

        # Reversible inject_*(False) restores each signal individually.
        plc.inject_guard_open(False)
        assert plc.is_guard_closed() is True
        assert plc.is_plc_healthy() is False

        plc.inject_relay_trip(False)
        assert plc.is_safety_relay_ok() is True
        assert plc.is_plc_healthy() is False

        plc.inject_interlock_fault(False)
        assert plc.are_interlocks_ok() is True
        assert plc.is_plc_healthy() is False

        plc.inject_heartbeat_loss(False)
        assert plc.is_plc_healthy() is True

        # E-stop and timeout injections + clear_injections().
        plc.inject_estop(True, reason="panel E-stop pressed")
        estop_payload = plc.read_safety_payload()
        assert estop_payload.estop_active is True
        assert estop_payload.fault_codes == (FaultCode.ESTOP_ACTIVE,)
        plc.inject_estop(False)
        assert plc.is_plc_healthy() is True

        plc.inject_timeout(True, reason="PLC read timeout")
        with pytest.raises(PLCSafetyReadError) as exc_info:
            plc.read_safety_state()
        assert exc_info.value.fault_code == FaultCode.COMMAND_TIMEOUT
        plc.clear_injections()
        assert plc.read_safety_state().is_healthy is True


class TestMockSensorAggregator:
    """Exercise sequence tracking, virtual-clock staleness, and quality rollups."""

    def test_unknown_sensor_empty_overall_and_blank_id(self) -> None:
        clock = VirtualClock()
        sensors = MockSensorAggregator(
            latency_s=0.01, clock=clock.now, sleep_fn=clock.sleep
        )

        # Empty overall quality fails closed.
        empty_overall = sensors.get_overall_quality()
        assert empty_overall.quality == DataQuality.INVALID
        assert empty_overall.is_stale is True

        # Unknown sensor report and snapshot.
        report = sensors.get_data_quality("unknown_cam")
        assert report.quality == DataQuality.INVALID
        assert report.is_stale is True
        assert sensors.is_fresh("unknown_cam") is False
        assert sensors.get_latest_frame("unknown_cam") is None

        snap = sensors.get_snapshot("unknown_cam")
        assert snap.sensor_id == "unknown_cam"
        assert snap.frame is None
        assert snap.last_seq is None
        assert snap.last_sample_time is None
        assert snap.age_s is None
        assert snap.data_quality.quality == DataQuality.INVALID

        # Blank sensor_id raises SensorAdapterError uniformly.
        for bad_id in ("", "   "):
            with pytest.raises(SensorAdapterError):
                sensors.get_latest_frame(bad_id)
            with pytest.raises(SensorAdapterError):
                sensors.get_data_quality(bad_id)
            with pytest.raises(SensorAdapterError):
                sensors.is_fresh(bad_id)
            with pytest.raises(SensorAdapterError):
                sensors.get_snapshot(bad_id)

        assert clock.sleep_calls

    def test_sequence_gap_duplicate_backward_and_staleness(self) -> None:
        clock = VirtualClock()
        sensors = MockSensorAggregator(
            stale_timeout_s=DEFAULT_SENSOR_STALE_TIMEOUT_S,
            latency_s=0.01,
            clock=clock.now,
            sleep_fn=clock.sleep,
        )

        f1 = _make_sensor_frame("seam_cam", 10, clock.now())
        r1 = sensors.record_frame(f1)
        assert r1.quality == DataQuality.OK
        assert r1.is_stale is False
        assert r1.sequence_gap_detected is False
        assert sensors.is_fresh("seam_cam") is True
        assert sensors.get_latest_frame("seam_cam") == f1

        snap = sensors.get_snapshot("seam_cam")
        assert snap.frame == f1
        assert snap.last_seq == 10
        assert snap.last_sample_time == f1.timestamps.sample_time
        assert snap.age_s == snap.data_quality.age_s

        clock.advance(0.1)
        f2 = _make_sensor_frame("seam_cam", 11, clock.now())
        assert sensors.record_frame(f2).quality == DataQuality.OK

        # Duplicate sequence: 11 -> 11 => DEGRADED gap.
        clock.advance(0.05)
        f_dup = _make_sensor_frame("seam_cam", 11, clock.now())
        r_dup = sensors.record_frame(f_dup)
        assert r_dup.quality == DataQuality.DEGRADED
        assert r_dup.sequence_gap_detected is True
        assert r_dup.expected_seq == 12
        assert r_dup.actual_seq == 11

        # Forward gap: 11 -> 14 => DEGRADED.
        clock.advance(0.05)
        f_gap = _make_sensor_frame("seam_cam", 14, clock.now())
        r_gap = sensors.record_frame(f_gap)
        assert r_gap.quality == DataQuality.DEGRADED
        assert r_gap.sequence_gap_detected is True
        assert r_gap.expected_seq == 12
        assert r_gap.actual_seq == 14

        # Backward sequence: 14 -> 12 => DEGRADED gap.
        clock.advance(0.05)
        sample_ts = clock.now()
        f_back = _make_sensor_frame("seam_cam", 12, sample_ts)
        r_back = sensors.record_frame(f_back)
        assert r_back.quality == DataQuality.DEGRADED
        assert r_back.sequence_gap_detected is True
        assert r_back.expected_seq == 15
        assert r_back.actual_seq == 12

        # Exact freshness boundary with explicit max_age_s and now.
        assert (
            sensors.is_fresh(
                "seam_cam",
                max_age_s=0.2,
                now=sample_ts + timedelta(seconds=0.2),
            )
            is True
        )
        assert (
            sensors.is_fresh(
                "seam_cam",
                max_age_s=0.2,
                now=sample_ts + timedelta(seconds=0.201),
            )
            is False
        )

        # Invalid max_age_s and naive now raise SensorAdapterError.
        for bad_age in (0.0, -0.5, True, float("nan"), float("inf")):
            with pytest.raises(SensorAdapterError):
                sensors.is_fresh("seam_cam", max_age_s=bad_age)
        with pytest.raises(SensorAdapterError):
            sensors.is_fresh("seam_cam", now=datetime(2026, 10, 25, 14, 0, 0))

        # Advance past default stale timeout => DEGRADED stale.
        clock.advance(DEFAULT_SENSOR_STALE_TIMEOUT_S + 0.1)
        r_stale = sensors.get_data_quality("seam_cam")
        assert r_stale.quality == DataQuality.DEGRADED
        assert r_stale.is_stale is True
        assert sensors.is_fresh("seam_cam") is False

    def test_injections_unseen_sensors_embedded_quality_and_selective_clear(self) -> None:
        clock = VirtualClock()
        sensors = MockSensorAggregator(clock=clock.now)

        with pytest.raises(SensorAdapterError) as non_frame_exc:
            sensors.record_frame("not_a_sensor_frame")  # type: ignore[arg-type]
        assert non_frame_exc.value.fault_code == FaultCode.SCHEMA_VALIDATION_ERROR

        sensors.record_frame(_make_sensor_frame("cam_b", 1, clock.now()))
        sensors.record_frame(_make_sensor_frame("cam_a", 1, clock.now()))
        assert sensors.list_sensor_ids() == ("cam_a", "cam_b")
        assert sensors.get_overall_quality().quality == DataQuality.OK

        # Unknown sensor injections appear in quality report & fail closed.
        sensors.inject_stale("unseen_stale", reason="no link")
        unseen_stale_report = sensors.get_data_quality("unseen_stale")
        assert unseen_stale_report.quality == DataQuality.INVALID
        assert unseen_stale_report.is_stale is True
        assert "no link" in unseen_stale_report.reasons

        sensors.inject_invalid("unseen_bad", reason="corrupt config")
        unseen_bad_report = sensors.get_data_quality("unseen_bad")
        assert unseen_bad_report.quality == DataQuality.INVALID
        assert "corrupt config" in unseen_bad_report.reasons

        # Mixed healthy + unseen injected fails closed on get_overall_quality().
        assert sensors.get_overall_quality().quality == DataQuality.INVALID

        sensors.clear_fault_injection()
        assert sensors.get_overall_quality().quality == DataQuality.OK

        # Selective clear removes only cam_a injection.
        sensors.inject_stale("cam_a", reason="stale a")
        sensors.inject_invalid("cam_b", reason="invalid b")
        sensors.clear_fault_injection(sensor_id="cam_a")
        assert sensors.get_data_quality("cam_a").quality == DataQuality.OK
        assert sensors.get_data_quality("cam_b").quality == DataQuality.INVALID
        assert sensors.get_overall_quality().quality == DataQuality.INVALID
        sensors.clear_fault_injection()

        # Embedded frame INVALID and is_stale=True propagate faithfully.
        emb_stale = _make_sensor_frame(
            "cam_emb_stale",
            1,
            clock.now(),
            quality=DataQuality.DEGRADED,
            is_stale=True,
            reasons=("upstream stale",),
        )
        assert sensors.record_frame(emb_stale).is_stale is True
        assert sensors.is_fresh("cam_emb_stale") is False

        emb_invalid = _make_sensor_frame(
            "cam_emb_invalid",
            1,
            clock.now(),
            quality=DataQuality.INVALID,
            reasons=("upstream invalid",),
        )
        assert sensors.record_frame(emb_invalid).quality == DataQuality.INVALID
        assert sensors.get_data_quality("cam_emb_invalid").quality == DataQuality.INVALID


class TestMockThreadSafetySmoke:
    """Concurrent readers and writers sharing each mock adapter instance."""

    def test_concurrent_readers_and_writers_without_errors(self) -> None:
        clock = VirtualClock()
        robot = MockRobotAdapter(clock=clock.now, sleep_fn=lambda _s: None)
        fixture = MockFixtureClampAdapter(clock=clock.now, sleep_fn=lambda _s: None)
        plc = MockPLCSafetyAdapter(clock=clock.now, sleep_fn=lambda _s: None)
        sensors = MockSensorAggregator(clock=clock.now)

        errors: list[BaseException] = []
        stop_event = threading.Event()

        def robot_writer() -> None:
            try:
                for idx in range(30):
                    joints = (
                        DEFAULT_HOME_POSITION_RAD
                        if idx % 2 == 0
                        else (0.1, -1.2, 1.2, 0.0, 0.1, 0.0)
                    )
                    robot.move_joints(joints)
            except BaseException as exc:
                errors.append(exc)

        def robot_reader() -> None:
            try:
                while not stop_event.is_set():
                    state = robot.get_state()
                    assert len(state.joint_positions_rad) == len(DEFAULT_JOINT_NAMES)
                    _ = robot.is_at_safe_clearance()
                    _ = robot.is_ready()
            except BaseException as exc:
                errors.append(exc)

        def fixture_writer() -> None:
            try:
                for idx in range(30):
                    fixture.rotate_to(0.0 if idx % 2 == 0 else 0.5)
            except BaseException as exc:
                errors.append(exc)

        def fixture_reader() -> None:
            try:
                while not stop_event.is_set():
                    snap = fixture.get_snapshot()
                    assert snap.clamps.engaged_count == sum(
                        1 for c in snap.clamp_states if c == ClampState.LOCKED
                    )
            except BaseException as exc:
                errors.append(exc)

        def plc_writer() -> None:
            try:
                for idx in range(30):
                    plc.inject_guard_open(idx % 2 == 1)
                plc.clear_injections()
            except BaseException as exc:
                errors.append(exc)

        def plc_reader() -> None:
            try:
                prev_seq = -1
                while not stop_event.is_set():
                    snap = plc.read_safety_state()
                    assert snap.seq >= prev_seq
                    prev_seq = snap.seq
            except BaseException as exc:
                errors.append(exc)

        def sensor_writer() -> None:
            try:
                for seq in range(40):
                    sensors.record_frame(_make_sensor_frame("cam_thread", seq, clock.now()))
            except BaseException as exc:
                errors.append(exc)

        def sensor_reader() -> None:
            try:
                while not stop_event.is_set():
                    snap = sensors.get_snapshot("cam_thread")
                    assert snap.sensor_id == "cam_thread"
                    _ = sensors.get_overall_quality()
            except BaseException as exc:
                errors.append(exc)

        writers = [
            threading.Thread(target=robot_writer),
            threading.Thread(target=fixture_writer),
            threading.Thread(target=plc_writer),
            threading.Thread(target=sensor_writer),
        ]
        readers = [
            threading.Thread(target=robot_reader),
            threading.Thread(target=fixture_reader),
            threading.Thread(target=plc_reader),
            threading.Thread(target=sensor_reader),
        ]
        for t in writers + readers:
            t.start()
        for t in writers:
            t.join(timeout=5.0)
        stop_event.set()
        for t in readers:
            t.join(timeout=5.0)
        for t in writers + readers:
            assert not t.is_alive(), "Worker thread failed to terminate within timeout"

        assert not errors, f"Concurrent adapter smoke test failed: {errors}"


# ---------------------------------------------------------------------------
# 3. End-to-End Nominal Workflow Wired to CellCoordinator
# ---------------------------------------------------------------------------


def _build_wired_cell(
    clock: VirtualClock,
) -> tuple[
    CellCoordinator,
    MockRobotAdapter,
    MockFixtureClampAdapter,
    MockPLCSafetyAdapter,
    MockSensorAggregator,
    list[TrajectoryExecutionResult],
]:
    """Wire all four mock adapters into a CellCoordinator with Phase 3 test hooks."""
    robot = MockRobotAdapter(latency_s=0.01, clock=clock.now, sleep_fn=clock.sleep)
    fixture = MockFixtureClampAdapter(
        latency_s=0.01, clock=clock.now, sleep_fn=clock.sleep
    )
    plc = MockPLCSafetyAdapter(latency_s=0.005, clock=clock.now, sleep_fn=clock.sleep)
    sensors = MockSensorAggregator(clock=clock.now, sleep_fn=clock.sleep)
    weld_results: list[TrajectoryExecutionResult] = []
    scan_seq = {"value": 0}

    def safety_gate_hook(_command: CellCommand) -> Optional[tuple[FaultCode, str]]:
        try:
            plc_snap = plc.read_safety_state()
        except PLCSafetyReadError as exc:
            return (exc.fault_code, exc.message)
        if plc_snap.safety.estop_active or not plc_snap.estop_ok:
            return (FaultCode.ESTOP_ACTIVE, "E-stop is active.")
        if not plc_snap.is_healthy:
            return (FaultCode.PLC_SAFETY_FAULT, "PLC safety circuit is unhealthy.")
        if not fixture.are_clamps_locked():
            return (FaultCode.CLAMP_INTERLOCK_OPEN, "Workholding clamps are not locked.")
        if sensors.get_overall_quality().quality != DataQuality.OK:
            return (FaultCode.SENSOR_INVALID, "Sensor quality is not OK.")
        return None

    def safety_verifier(_command: CellCommand) -> bool:
        try:
            return plc.is_plc_healthy() and not plc.is_estop_active()
        except PLCSafetyReadError:
            return False

    def recovery_checker(_command: CellCommand) -> bool:
        try:
            return (
                plc.is_plc_healthy()
                and not plc.is_estop_active()
                and fixture.are_clamps_locked()
                and robot.is_ready()
                and sensors.get_overall_quality().quality == DataQuality.OK
            )
        except PLCSafetyReadError:
            return False

    def handle_scan(_command: CellCommand) -> None:
        robot.move_tcp(_make_pose((0.52, 0.0, 0.85)))
        scan_seq["value"] += 1
        frame = _make_sensor_frame("seam_cam", scan_seq["value"], clock.now())
        quality = sensors.record_frame(frame)
        assert quality.quality == DataQuality.OK
        # Return robot to safe home clearance after scanning.
        robot.move_joints(DEFAULT_HOME_POSITION_RAD)

    def handle_rotate_fixture(command: CellCommand) -> None:
        assert command.target_fixture_angle_rad is not None
        fixture.rotate_to(command.target_fixture_angle_rad)
        assert fixture.verify_angle(command.target_fixture_angle_rad) is True

    def handle_execute_weld(command: CellCommand) -> None:
        assert command.trajectory_ref is not None
        result = robot.execute_trajectory(
            command.trajectory_ref,
            _make_nominal_waypoints(),
            timeout_s=command.timeout_s,
        )
        weld_results.append(result)

    fsm = CellStateMachine(clock=clock.now)
    coordinator = CellCoordinator(
        state_machine=fsm,
        clearance_checker=robot.is_at_safe_clearance,
        safety_verifier=safety_verifier,
        recovery_checker=recovery_checker,
        safety_gate_hook=safety_gate_hook,
        action_handlers={
            CommandAction.SCAN: handle_scan,
            CommandAction.ROTATE_FIXTURE: handle_rotate_fixture,
            CommandAction.EXECUTE_WELD: handle_execute_weld,
        },
        clock=clock.now,
        monotonic_clock=lambda: (clock.now() - UTC_ORIGIN).total_seconds(),
    )
    return coordinator, robot, fixture, plc, sensors, weld_results


class TestEndToEndNominalWorkflow:
    """Verify full nominal cell orchestration workflow and fail-closed gates."""

    def test_nominal_load_scan_rotate_weld_abort_sequence(self) -> None:
        clock = VirtualClock()
        coordinator, robot, fixture, plc, sensors, weld_results = _build_wired_cell(
            clock
        )

        assert coordinator.current_state == CellState.INITIALIZING
        coordinator.mark_safe_idle("startup self-check complete")
        assert coordinator.current_state == CellState.SAFE_IDLE

        # 1. LOAD_JOB: SAFE_IDLE -> READY
        res_load = coordinator.submit_command(
            _make_command(CommandAction.LOAD_JOB, "cmd_load_1", clock.now(), seq=1)
        )
        assert res_load.ack.status == CommandStatus.COMPLETED
        assert res_load.cell_state == CellState.READY
        assert coordinator.active_job_id == "job_nominal_001"

        # 2. SCAN: READY -> SCANNING -> READY
        res_scan = coordinator.submit_command(
            _make_command(CommandAction.SCAN, "cmd_scan_1", clock.now(), seq=2)
        )
        assert res_scan.ack.status == CommandStatus.COMPLETED
        assert res_scan.cell_state == CellState.READY
        assert [(r.from_state, r.to_state) for r in res_scan.transition_records] == [
            (CellState.READY, CellState.SCANNING),
            (CellState.SCANNING, CellState.READY),
        ]
        assert sensors.is_fresh("seam_cam") is True
        assert sensors.get_data_quality("seam_cam").quality == DataQuality.OK
        assert robot.is_at_safe_clearance() is True

        # 3. ROTATE_FIXTURE: READY -> ROTATING_FIXTURE -> READY
        target_angle = 0.785398
        res_rot = coordinator.submit_command(
            _make_command(
                CommandAction.ROTATE_FIXTURE,
                "cmd_rot_1",
                clock.now(),
                seq=3,
                target_fixture_angle_rad=target_angle,
            )
        )
        assert res_rot.ack.status == CommandStatus.COMPLETED
        assert res_rot.cell_state == CellState.READY
        assert [(r.from_state, r.to_state) for r in res_rot.transition_records] == [
            (CellState.READY, CellState.ROTATING_FIXTURE),
            (CellState.ROTATING_FIXTURE, CellState.READY),
        ]
        snap = fixture.get_snapshot()
        assert snap.clamps.engaged_count == DEFAULT_CLAMP_COUNT
        assert fixture.are_clamps_locked() is True
        assert fixture.verify_angle(target_angle) is True

        # 4. EXECUTE_WELD: READY -> EXECUTING -> COMPLETE
        waypoints = _make_nominal_waypoints()
        res_weld = coordinator.submit_command(
            _make_command(
                CommandAction.EXECUTE_WELD,
                "cmd_weld_1",
                clock.now(),
                seq=4,
                trajectory_ref="traj_nominal_001",
            )
        )
        assert res_weld.ack.status == CommandStatus.COMPLETED
        assert res_weld.cell_state == CellState.COMPLETE
        assert [(r.from_state, r.to_state) for r in res_weld.transition_records] == [
            (CellState.READY, CellState.EXECUTING),
            (CellState.EXECUTING, CellState.COMPLETE),
        ]
        assert len(weld_results) == 1
        assert weld_results[0].waypoints_executed == len(waypoints)
        assert weld_results[0].completed is True
        assert (
            weld_results[0].final_state.joint_positions_rad
            == waypoints[-1].joint_positions_rad
        )
        assert weld_results[0].final_state.tcp_position_m == waypoints[-1].tcp_position_m
        assert robot.command_count == 3  # scan move_tcp + home move_joints + weld trajectory
        locks_after_weld = coordinator.locks_snapshot()
        assert locks_after_weld["robot_lock"].held is False
        assert locks_after_weld["fixture_lock"].held is False
        # Safety gate read PLC during rotate_fixture and execute_weld (seq > 0).
        assert plc.read_safety_state().seq >= 3

        # 5. ABORT: COMPLETE -> SAFE_IDLE, active_job_id cleared, both locks free
        res_abort = coordinator.submit_command(
            _make_command(CommandAction.ABORT, "cmd_abort_1", clock.now(), seq=5)
        )
        assert res_abort.ack.status == CommandStatus.COMPLETED
        assert res_abort.cell_state == CellState.SAFE_IDLE
        assert coordinator.active_job_id is None
        locks = coordinator.locks_snapshot()
        assert locks["robot_lock"].held is False
        assert locks["fixture_lock"].held is False

    def test_abort_from_ready_after_load_job_returns_safe_idle(self) -> None:
        clock = VirtualClock()
        coordinator, _robot, _fixture, _plc, _sensors, _welds = _build_wired_cell(clock)
        coordinator.mark_safe_idle("ready for job")

        res_load = coordinator.submit_command(
            _make_command(CommandAction.LOAD_JOB, "cmd_load_abort", clock.now(), seq=1)
        )
        assert res_load.cell_state == CellState.READY

        res_abort = coordinator.submit_command(
            _make_command(CommandAction.ABORT, "cmd_abort_ready", clock.now(), seq=2)
        )
        assert res_abort.ack.status == CommandStatus.COMPLETED
        assert res_abort.cell_state == CellState.SAFE_IDLE
        assert coordinator.active_job_id is None

    def test_rotate_fixture_fails_closed_when_clamps_unlocked(self) -> None:
        clock = VirtualClock()
        coordinator, _robot, fixture, _plc, _sensors, _welds = _build_wired_cell(clock)
        coordinator.mark_safe_idle("ready")
        coordinator.submit_command(
            _make_command(CommandAction.LOAD_JOB, "cmd_load_clamps", clock.now(), seq=1)
        )
        coordinator.submit_command(
            _make_command(CommandAction.SCAN, "cmd_scan_clamps", clock.now(), seq=2)
        )

        fixture.unlock_clamps()
        res_rot = coordinator.submit_command(
            _make_command(
                CommandAction.ROTATE_FIXTURE, "cmd_rot_unlocked", clock.now(), seq=3
            )
        )
        assert res_rot.ack.status == CommandStatus.FAILED
        assert res_rot.fault_code == FaultCode.CLAMP_INTERLOCK_OPEN
        assert res_rot.cell_state == CellState.READY
        assert coordinator.fixture_lock_status.held is False

    def test_rotate_fixture_fails_closed_when_robot_not_at_safe_clearance(self) -> None:
        clock = VirtualClock()
        coordinator, robot, _fixture, _plc, _sensors, _welds = _build_wired_cell(clock)
        coordinator.mark_safe_idle("ready")
        coordinator.submit_command(
            _make_command(CommandAction.LOAD_JOB, "cmd_load_clear", clock.now(), seq=1)
        )
        coordinator.submit_command(
            _make_command(CommandAction.SCAN, "cmd_scan_clear", clock.now(), seq=2)
        )

        # Move robot joints away from home clearance so safe clearance is False.
        robot.move_joints((0.5, -1.0, 1.0, 0.0, 0.2, 0.0))
        assert robot.is_at_safe_clearance() is False

        res_rot = coordinator.submit_command(
            _make_command(
                CommandAction.ROTATE_FIXTURE, "cmd_rot_unsafe", clock.now(), seq=3
            )
        )
        assert res_rot.ack.status == CommandStatus.FAILED
        assert res_rot.fault_code == FaultCode.ROBOT_NOT_READY
        assert res_rot.cell_state == CellState.READY
        assert coordinator.fixture_lock_status.held is False

    @pytest.mark.parametrize(
        ("fault_setup", "expected_code"),
        [
            ("estop", FaultCode.ESTOP_ACTIVE),
            ("plc_timeout", FaultCode.COMMAND_TIMEOUT),
            ("sensor_stale", FaultCode.SENSOR_INVALID),
            ("sensor_invalid", FaultCode.SENSOR_INVALID),
            ("clamps_unlocked", FaultCode.CLAMP_INTERLOCK_OPEN),
        ],
    )
    def test_execute_weld_fails_closed_on_safety_preconditions(
        self,
        fault_setup: str,
        expected_code: FaultCode,
    ) -> None:
        clock = VirtualClock()
        coordinator, _robot, fixture, plc, sensors, weld_results = _build_wired_cell(
            clock
        )
        coordinator.mark_safe_idle("ready")
        coordinator.submit_command(
            _make_command(
                CommandAction.LOAD_JOB, f"cmd_load_{fault_setup}", clock.now(), seq=1
            )
        )
        coordinator.submit_command(
            _make_command(
                CommandAction.SCAN, f"cmd_scan_{fault_setup}", clock.now(), seq=2
            )
        )

        if fault_setup == "estop":
            plc.inject_estop(True, reason="e-stop triggered")
        elif fault_setup == "plc_timeout":
            plc.inject_timeout(True, reason="plc offline")
        elif fault_setup == "sensor_stale":
            sensors.inject_stale("seam_cam", reason="camera frozen")
        elif fault_setup == "sensor_invalid":
            sensors.inject_invalid("seam_cam", reason="crc mismatch")
        elif fault_setup == "clamps_unlocked":
            fixture.unlock_clamps()

        res_weld = coordinator.submit_command(
            _make_command(
                CommandAction.EXECUTE_WELD,
                f"cmd_weld_{fault_setup}",
                clock.now(),
                seq=3,
            )
        )
        assert res_weld.ack.status == CommandStatus.FAILED
        assert res_weld.fault_code == expected_code
        assert res_weld.cell_state == CellState.READY
        assert weld_results == []
        assert coordinator.robot_lock_status.held is False
