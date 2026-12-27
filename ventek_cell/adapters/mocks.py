"""Deterministic thread-safe mock adapters for offline simulation and testing.

Implements the four abstract interfaces in :mod:`ventek_cell.adapters.base`:

- :class:`MockRobotAdapter`
- :class:`MockFixtureClampAdapter`
- :class:`MockPLCSafetyAdapter` (strictly read-only ABC; sim-only injectors)
- :class:`MockSensorAggregator`

All mocks accept injectable deterministic ``clock`` and ``sleep_fn`` callables,
perform zero real wall-clock sleeping by default, apply simulated latency
outside internal locks, guard mutable state with :class:`threading.RLock`,
reject booleans/NaN/infinity on numeric inputs, and return immutable Pydantic v2
models.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any, Final, Optional

from ventek_cell.adapters.base import (
    DEFAULT_CLAMP_COUNT,
    DEFAULT_FIXTURE_ANGLE_MAX_RAD,
    DEFAULT_FIXTURE_ANGLE_MIN_RAD,
    DEFAULT_FIXTURE_ANGLE_TOL_RAD,
    DEFAULT_FRAME_ID,
    DEFAULT_HOME_POSITION_RAD,
    DEFAULT_JOINT_NAMES,
    DEFAULT_PLC_TIMEOUT_S,
    DEFAULT_SENSOR_STALE_TIMEOUT_S,
    FixtureClampAdapter,
    FixtureClampError,
    FixtureClampSnapshot,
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
from ventek_cell.schemas.contracts import (
    QUATERNION_NORM_TOL,
    ClampStatePayload,
    DataQualityReport,
    FixtureStatePayload,
    Pose3D,
    RobotStatePayload,
    SafetyStatePayload,
    SensorFrame,
    TrajectoryWaypoint,
)
from ventek_cell.schemas.enums import (
    ClampState,
    DataQuality,
    FaultCode,
    FixtureState,
    RobotOperationalState,
)

ClockFn = Callable[[], datetime]
SleepFn = Callable[[float], None]

# Exact joint limits from ventek_cell/config/cell_config.yaml (KUKA KR 6 R900 baseline).
DEFAULT_JOINT_LIMITS_RAD: Final[Mapping[str, tuple[float, float]]] = MappingProxyType(
    {
        "joint_1": (-2.967, 2.967),
        "joint_2": (-2.094, 2.094),
        "joint_3": (-2.356, 2.356),
        "joint_4": (-3.491, 3.491),
        "joint_5": (-2.094, 2.094),
        "joint_6": (-6.283, 6.283),
    }
)

_DEFAULT_TCP_POSITION_M: Final[tuple[float, float, float]] = (0.4, 0.0, 0.8)
_DEFAULT_TCP_ORIENTATION_XYZW: Final[tuple[float, float, float, float]] = (
    0.0,
    0.70710678,
    0.0,
    0.70710678,
)
_QUALITY_SEVERITY: Final[Mapping[DataQuality, int]] = MappingProxyType(
    {
        DataQuality.OK: 0,
        DataQuality.DEGRADED: 1,
        DataQuality.INVALID: 2,
    }
)


def _default_clock() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def _default_sleep(_seconds: float) -> None:
    """No-op sleep function ensuring zero real wall-clock blocking by default."""


def _normalize_utc(value: Any, *, context: str = "timestamp") -> datetime:
    """Validate that ``value`` is a timezone-aware datetime and normalize to UTC."""
    if not isinstance(value, datetime):
        raise ValueError(
            f"{context} must be a datetime instance; got {type(value).__name__}."
        )
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{context} must be timezone-aware (UTC).")
    return value.astimezone(timezone.utc)


def _read_clock(clock: ClockFn, *, context: str = "clock") -> datetime:
    """Invoke ``clock`` and validate/normalize the returned UTC datetime."""
    return _normalize_utc(clock(), context=context)


def _validate_clock_and_sleep(
    clock: Optional[ClockFn],
    sleep_fn: Optional[SleepFn],
) -> tuple[ClockFn, SleepFn]:
    """Validate optional clock/sleep callables and apply deterministic defaults."""
    resolved_clock = _default_clock if clock is None else clock
    resolved_sleep = _default_sleep if sleep_fn is None else sleep_fn
    if not callable(resolved_clock):
        raise ValueError("clock must be callable.")
    if not callable(resolved_sleep):
        raise ValueError("sleep_fn must be callable.")
    return resolved_clock, resolved_sleep


def _validate_bool(value: Any, *, name: str) -> bool:
    """Validate that ``value`` is strictly a ``bool``."""
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool; got {type(value).__name__}.")
    return value


def _validate_non_bool_int(value: Any, *, name: str) -> int:
    """Validate that ``value`` is an ``int`` and not a ``bool``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a non-bool int; got {type(value).__name__}.")
    return value


def _validate_finite_float(value: Any, *, name: str) -> float:
    """Validate that ``value`` is a finite non-bool real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{name} must be a finite non-bool number; got {type(value).__name__}."
        )
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite; got {value!r}.")
    return result


def _validate_non_neg_float(value: Any, *, name: str) -> float:
    """Validate that ``value`` is a finite non-bool float ``>= 0.0``."""
    result = _validate_finite_float(value, name=name)
    if result < 0.0:
        raise ValueError(f"{name} must be >= 0.0; got {result}.")
    return result


def _validate_pos_float(value: Any, *, name: str) -> float:
    """Validate that ``value`` is a finite non-bool float ``> 0.0``."""
    result = _validate_finite_float(value, name=name)
    if result <= 0.0:
        raise ValueError(f"{name} must be > 0.0; got {result}.")
    return result


def _validate_non_empty_str(value: Any, *, name: str) -> str:
    """Validate that ``value`` is a non-empty string after stripping whitespace."""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a str; got {type(value).__name__}.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{name} must not be empty.")
    return cleaned


def _validate_vec3(
    values: Sequence[float],
    *,
    name: str,
) -> tuple[float, float, float]:
    """Validate a 3-element sequence of finite non-bool floats."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a sequence of 3 finite floats.")
    if len(values) != 3:
        raise ValueError(f"{name} must have length 3; got {len(values)}.")
    x = _validate_finite_float(values[0], name=f"{name}[0]")
    y = _validate_finite_float(values[1], name=f"{name}[1]")
    z = _validate_finite_float(values[2], name=f"{name}[2]")
    return (x, y, z)


def _validate_quaternion_xyzw(
    values: Sequence[float],
    *,
    name: str,
) -> tuple[float, float, float, float]:
    """Validate a unit-norm quaternion in ``(x, y, z, w)`` order."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a sequence of 4 finite floats.")
    if len(values) != 4:
        raise ValueError(f"{name} must have length 4; got {len(values)}.")
    x = _validate_finite_float(values[0], name=f"{name}[0]")
    y = _validate_finite_float(values[1], name=f"{name}[1]")
    z = _validate_finite_float(values[2], name=f"{name}[2]")
    w = _validate_finite_float(values[3], name=f"{name}[3]")
    norm = math.hypot(x, y, z, w)
    if not math.isfinite(norm) or abs(norm - 1.0) > QUATERNION_NORM_TOL:
        raise ValueError(
            f"{name} must be unit-norm within {QUATERNION_NORM_TOL}; got norm={norm}."
        )
    return (x, y, z, w)


def _apply_latency(latency_s: float, sleep_fn: SleepFn) -> None:
    """Invoke ``sleep_fn`` outside any lock only when ``latency_s > 0.0``."""
    if latency_s > 0.0:
        sleep_fn(latency_s)


def _validate_joint_vector(
    joint_names: tuple[str, ...],
    positions_rad: Sequence[float],
    limits_rad: Mapping[str, tuple[float, float]],
    *,
    context: str,
    error_cls: type[Exception],
) -> tuple[float, ...]:
    """Validate joint vector length, finiteness, and configured joint limits."""
    if isinstance(positions_rad, (str, bytes)) or not isinstance(
        positions_rad, Sequence
    ):
        message = f"{context} must be a sequence of {len(joint_names)} finite floats."
        if error_cls is RobotAdapterError:
            raise RobotAdapterError(message, FaultCode.TRAJECTORY_OUT_OF_BOUNDS)
        raise error_cls(message)
    if len(positions_rad) != len(joint_names):
        message = (
            f"{context} length ({len(positions_rad)}) must match "
            f"joint_names length ({len(joint_names)})."
        )
        if error_cls is RobotAdapterError:
            raise RobotAdapterError(message, FaultCode.TRAJECTORY_OUT_OF_BOUNDS)
        raise error_cls(message)

    validated: list[float] = []
    for name, raw in zip(joint_names, positions_rad):
        try:
            angle = _validate_finite_float(raw, name=f"{context}[{name}]")
        except ValueError as exc:
            if error_cls is RobotAdapterError:
                raise RobotAdapterError(
                    str(exc), FaultCode.TRAJECTORY_OUT_OF_BOUNDS
                ) from exc
            raise
        low, high = limits_rad[name]
        if angle < low or angle > high:
            message = (
                f"{context}[{name}]={angle} rad is outside configured limits "
                f"[{low}, {high}] rad."
            )
            if error_cls is RobotAdapterError:
                raise RobotAdapterError(message, FaultCode.TRAJECTORY_OUT_OF_BOUNDS)
            raise error_cls(message)
        validated.append(angle)
    return tuple(validated)


class MockRobotAdapter(RobotAdapter):
    """Stateful deterministic mock implementation of :class:`RobotAdapter`.

    Note: Without a forward/inverse kinematics model, :meth:`move_tcp` updates
    only the TCP pose and does not modify ``joint_positions_rad`` or
    :meth:`is_at_safe_clearance`.
    """

    def __init__(
        self,
        joint_names: Sequence[str] = DEFAULT_JOINT_NAMES,
        initial_joints_rad: Optional[Sequence[float]] = None,
        initial_tcp_position_m: Sequence[float] = _DEFAULT_TCP_POSITION_M,
        initial_tcp_orientation_xyzw: Sequence[float] = _DEFAULT_TCP_ORIENTATION_XYZW,
        joint_limits_rad: Optional[Mapping[str, tuple[float, float]]] = None,
        home_position_rad: Optional[Sequence[float]] = None,
        clearance_tolerance_rad: float = 0.05,
        frame_id: str = DEFAULT_FRAME_ID,
        latency_s: float = 0.0,
        clock: Optional[ClockFn] = None,
        sleep_fn: Optional[SleepFn] = None,
    ) -> None:
        if isinstance(joint_names, (str, bytes)) or not isinstance(
            joint_names, Sequence
        ):
            raise ValueError("joint_names must be a non-empty sequence of strings.")
        cleaned_names = tuple(
            _validate_non_empty_str(name, name=f"joint_names[{idx}]")
            for idx, name in enumerate(joint_names)
        )
        if not cleaned_names:
            raise ValueError("joint_names must not be empty.")
        if len(set(cleaned_names)) != len(cleaned_names):
            raise ValueError("joint_names must not contain duplicates.")

        source_limits = (
            DEFAULT_JOINT_LIMITS_RAD if joint_limits_rad is None else joint_limits_rad
        )
        if not isinstance(source_limits, Mapping):
            raise ValueError("joint_limits_rad must be a mapping.")
        validated_limits: dict[str, tuple[float, float]] = {}
        for name in cleaned_names:
            if name not in source_limits:
                raise ValueError(
                    f"Missing joint limit entry for joint {name!r} in joint_limits_rad."
                )
            bounds = source_limits[name]
            if not isinstance(bounds, Sequence) or isinstance(bounds, (str, bytes)):
                raise ValueError(
                    f"joint_limits_rad[{name!r}] must be a (min_rad, max_rad) pair."
                )
            if len(bounds) != 2:
                raise ValueError(
                    f"joint_limits_rad[{name!r}] must have length 2; got {len(bounds)}."
                )
            low = _validate_finite_float(
                bounds[0], name=f"joint_limits_rad[{name!r}][0]"
            )
            high = _validate_finite_float(
                bounds[1], name=f"joint_limits_rad[{name!r}][1]"
            )
            if low > high:
                raise ValueError(
                    f"joint_limits_rad[{name!r}] min ({low}) must be <= max ({high})."
                )
            validated_limits[name] = (low, high)

        if home_position_rad is None:
            if len(cleaned_names) != len(DEFAULT_HOME_POSITION_RAD):
                raise ValueError(
                    "home_position_rad must be provided when joint count differs "
                    f"from {len(DEFAULT_HOME_POSITION_RAD)}."
                )
            raw_home: Sequence[float] = DEFAULT_HOME_POSITION_RAD
        else:
            raw_home = home_position_rad
        validated_home = _validate_joint_vector(
            cleaned_names,
            raw_home,
            validated_limits,
            context="home_position_rad",
            error_cls=ValueError,
        )

        if initial_joints_rad is None:
            if len(cleaned_names) != len(DEFAULT_HOME_POSITION_RAD):
                raise ValueError(
                    "initial_joints_rad must be provided when joint count differs "
                    f"from {len(DEFAULT_HOME_POSITION_RAD)}."
                )
            raw_initial: Sequence[float] = DEFAULT_HOME_POSITION_RAD
        else:
            raw_initial = initial_joints_rad
        validated_initial = _validate_joint_vector(
            cleaned_names,
            raw_initial,
            validated_limits,
            context="initial_joints_rad",
            error_cls=ValueError,
        )

        validated_tcp_pos = _validate_vec3(
            initial_tcp_position_m, name="initial_tcp_position_m"
        )
        validated_tcp_ori = _validate_quaternion_xyzw(
            initial_tcp_orientation_xyzw, name="initial_tcp_orientation_xyzw"
        )
        validated_tol = _validate_non_neg_float(
            clearance_tolerance_rad, name="clearance_tolerance_rad"
        )
        validated_frame = _validate_non_empty_str(frame_id, name="frame_id")
        validated_latency = _validate_non_neg_float(latency_s, name="latency_s")
        resolved_clock, resolved_sleep = _validate_clock_and_sleep(clock, sleep_fn)

        self._lock = threading.RLock()
        self._joint_names: tuple[str, ...] = cleaned_names
        self._joint_limits_rad: dict[str, tuple[float, float]] = validated_limits
        self._home_position_rad: tuple[float, ...] = validated_home
        self._joint_positions_rad: tuple[float, ...] = validated_initial
        self._tcp_position_m: tuple[float, float, float] = validated_tcp_pos
        self._tcp_orientation_xyzw: tuple[float, float, float, float] = (
            validated_tcp_ori
        )
        self._clearance_tolerance_rad: float = validated_tol
        self._frame_id: str = validated_frame
        self._latency_s: float = validated_latency
        self._clock: ClockFn = resolved_clock
        self._sleep_fn: SleepFn = resolved_sleep

        self._robot_state: RobotOperationalState = RobotOperationalState.IDLE
        self._command_count: int = 0
        self._last_stop_reason: Optional[str] = None
        self._active_fault: FaultCode = FaultCode.NONE
        self._active_fault_reason: Optional[str] = None
        self._next_call_timeout: bool = False

    @property
    def command_count(self) -> int:
        """Number of completed motion commands executed by this mock adapter."""
        with self._lock:
            return self._command_count

    @property
    def last_stop_reason(self) -> Optional[str]:
        """Most recent reason passed to :meth:`safe_stop`, if currently latched."""
        with self._lock:
            return self._last_stop_reason

    @property
    def active_fault(self) -> FaultCode:
        """Currently injected fault code, or ``FaultCode.NONE``."""
        with self._lock:
            return self._active_fault

    @property
    def active_fault_reason(self) -> Optional[str]:
        """Human-readable reason for the active injected fault, if any."""
        with self._lock:
            return self._active_fault_reason

    def _build_state_locked(self) -> RobotStatePayload:
        return RobotStatePayload(
            robot_state=self._robot_state,
            joint_names=self._joint_names,
            joint_positions_rad=self._joint_positions_rad,
            tcp_position_m=self._tcp_position_m,
            tcp_orientation_xyzw=self._tcp_orientation_xyzw,
        )

    def _validate_velocity_scale(self, velocity_scale: float) -> float:
        try:
            scale = _validate_finite_float(velocity_scale, name="velocity_scale")
        except ValueError as exc:
            raise RobotAdapterError(
                str(exc), FaultCode.TRAJECTORY_OUT_OF_BOUNDS
            ) from exc
        if scale <= 0.0 or scale > 1.0:
            raise RobotAdapterError(
                f"velocity_scale must be in (0.0, 1.0]; got {scale}.",
                FaultCode.TRAJECTORY_OUT_OF_BOUNDS,
            )
        return scale

    def _validate_timeout(self, timeout_s: Optional[float]) -> Optional[float]:
        if timeout_s is None:
            return None
        try:
            return _validate_pos_float(timeout_s, name="timeout_s")
        except ValueError as exc:
            raise RobotAdapterError(
                str(exc), FaultCode.TRAJECTORY_OUT_OF_BOUNDS
            ) from exc

    def _check_command_ready_locked(
        self,
        *,
        timeout_s: Optional[float],
        operation: str,
    ) -> None:
        if self._next_call_timeout:
            self._next_call_timeout = False
            raise RobotAdapterError(
                f"Simulated timeout during robot {operation}.",
                FaultCode.COMMAND_TIMEOUT,
            )
        if timeout_s is not None and self._latency_s > timeout_s:
            raise RobotAdapterError(
                f"Robot {operation} exceeded timeout ({self._latency_s}s > {timeout_s}s).",
                FaultCode.COMMAND_TIMEOUT,
            )
        if self._active_fault != FaultCode.NONE:
            reason = self._active_fault_reason or (
                f"Robot fault active: {self._active_fault.value}."
            )
            raise RobotAdapterError(reason, self._active_fault)
        if self._robot_state == RobotOperationalState.FAULT:
            raise RobotAdapterError(
                self._active_fault_reason or "Robot is in FAULT state.",
                FaultCode.ROBOT_NOT_READY,
            )
        if self._robot_state == RobotOperationalState.PAUSED:
            reason = self._last_stop_reason or "Robot is paused after safe stop."
            raise RobotAdapterError(
                f"Robot is not ready ({self._robot_state.value}): {reason}",
                FaultCode.ROBOT_NOT_READY,
            )
        if self._robot_state != RobotOperationalState.IDLE:
            raise RobotAdapterError(
                f"Robot is not ready in state {self._robot_state.value}.",
                FaultCode.ROBOT_NOT_READY,
            )

    def get_state(self) -> RobotStatePayload:
        """Return the current robot kinematic and operational state."""
        _apply_latency(self._latency_s, self._sleep_fn)
        with self._lock:
            return self._build_state_locked()

    def move_joints(
        self,
        target_positions_rad: Sequence[float],
        *,
        velocity_scale: float = 1.0,
        timeout_s: Optional[float] = None,
    ) -> RobotStatePayload:
        """Move joints to ``target_positions_rad`` and return the resulting state."""
        self._validate_velocity_scale(velocity_scale)
        validated_timeout = self._validate_timeout(timeout_s)
        validated_joints = _validate_joint_vector(
            self._joint_names,
            target_positions_rad,
            self._joint_limits_rad,
            context="target_positions_rad",
            error_cls=RobotAdapterError,
        )
        _apply_latency(self._latency_s, self._sleep_fn)
        with self._lock:
            self._check_command_ready_locked(
                timeout_s=validated_timeout,
                operation="move_joints",
            )
            self._joint_positions_rad = validated_joints
            self._robot_state = RobotOperationalState.IDLE
            self._command_count += 1
            return self._build_state_locked()

    def move_tcp(
        self,
        target_pose: Pose3D,
        *,
        velocity_scale: float = 1.0,
        timeout_s: Optional[float] = None,
    ) -> RobotStatePayload:
        """Move the tool center point to ``target_pose`` and return the resulting state.

        Without FK/IK, this method updates only TCP position/orientation and does
        not alter ``joint_positions_rad`` or :meth:`is_at_safe_clearance`.
        """
        self._validate_velocity_scale(velocity_scale)
        validated_timeout = self._validate_timeout(timeout_s)
        if not isinstance(target_pose, Pose3D):
            raise RobotAdapterError(
                f"target_pose must be a Pose3D instance; got {type(target_pose).__name__}.",
                FaultCode.SCHEMA_VALIDATION_ERROR,
            )
        if target_pose.frame_id != self._frame_id:
            raise RobotAdapterError(
                f"target_pose.frame_id ({target_pose.frame_id!r}) does not match "
                f"configured frame_id ({self._frame_id!r}).",
                FaultCode.SCHEMA_VALIDATION_ERROR,
            )
        _apply_latency(self._latency_s, self._sleep_fn)
        with self._lock:
            self._check_command_ready_locked(
                timeout_s=validated_timeout,
                operation="move_tcp",
            )
            next_tcp_pos = (
                float(target_pose.position_m[0]),
                float(target_pose.position_m[1]),
                float(target_pose.position_m[2]),
            )
            next_tcp_ori = (
                float(target_pose.orientation_xyzw.x),
                float(target_pose.orientation_xyzw.y),
                float(target_pose.orientation_xyzw.z),
                float(target_pose.orientation_xyzw.w),
            )
            result = RobotStatePayload(
                robot_state=RobotOperationalState.IDLE,
                joint_names=self._joint_names,
                joint_positions_rad=self._joint_positions_rad,
                tcp_position_m=next_tcp_pos,
                tcp_orientation_xyzw=next_tcp_ori,
            )
            self._tcp_position_m = next_tcp_pos
            self._tcp_orientation_xyzw = next_tcp_ori
            self._robot_state = RobotOperationalState.IDLE
            self._command_count += 1
            return result

    def execute_trajectory(
        self,
        trajectory_ref: str,
        waypoints: Sequence[TrajectoryWaypoint],
        *,
        timeout_s: Optional[float] = None,
    ) -> TrajectoryExecutionResult:
        """Execute a validated sequence of waypoints and return the outcome record."""
        try:
            clean_ref = _validate_non_empty_str(trajectory_ref, name="trajectory_ref")
        except ValueError as exc:
            raise RobotAdapterError(
                str(exc), FaultCode.TRAJECTORY_OUT_OF_BOUNDS
            ) from exc

        validated_timeout = self._validate_timeout(timeout_s)
        if isinstance(waypoints, (str, bytes)) or not isinstance(waypoints, Sequence):
            raise RobotAdapterError(
                "waypoints must be a non-empty sequence of TrajectoryWaypoint.",
                FaultCode.TRAJECTORY_OUT_OF_BOUNDS,
            )
        if not waypoints:
            raise RobotAdapterError(
                "waypoints must not be empty.",
                FaultCode.TRAJECTORY_OUT_OF_BOUNDS,
            )

        validated_joints_list: list[tuple[float, ...]] = []
        prev_time_s: Optional[float] = None
        for idx, wp in enumerate(waypoints):
            if not isinstance(wp, TrajectoryWaypoint):
                raise RobotAdapterError(
                    f"waypoints[{idx}] must be a TrajectoryWaypoint; "
                    f"got {type(wp).__name__}.",
                    FaultCode.SCHEMA_VALIDATION_ERROR,
                )
            try:
                wp_time = _validate_non_neg_float(
                    wp.time_from_start_s,
                    name=f"waypoints[{idx}].time_from_start_s",
                )
            except ValueError as exc:
                raise RobotAdapterError(
                    str(exc), FaultCode.TRAJECTORY_OUT_OF_BOUNDS
                ) from exc
            if prev_time_s is not None and wp_time < prev_time_s:
                raise RobotAdapterError(
                    f"waypoints[{idx}].time_from_start_s ({wp_time}) must be "
                    f"monotonically non-decreasing (>= {prev_time_s}).",
                    FaultCode.TRAJECTORY_OUT_OF_BOUNDS,
                )
            prev_time_s = wp_time
            validated_joints_list.append(
                _validate_joint_vector(
                    self._joint_names,
                    wp.joint_positions_rad,
                    self._joint_limits_rad,
                    context=f"waypoints[{idx}].joint_positions_rad",
                    error_cls=RobotAdapterError,
                )
            )

        last_wp = waypoints[-1]
        last_joints = validated_joints_list[-1]
        last_time_s = prev_time_s if prev_time_s is not None else 0.0

        _apply_latency(self._latency_s, self._sleep_fn)
        with self._lock:
            self._check_command_ready_locked(
                timeout_s=validated_timeout,
                operation="execute_trajectory",
            )
            now_utc = _read_clock(self._clock)
            next_tcp_pos = (
                float(last_wp.tcp_position_m[0]),
                float(last_wp.tcp_position_m[1]),
                float(last_wp.tcp_position_m[2]),
            )
            next_tcp_ori = (
                float(last_wp.tcp_orientation_xyzw[0]),
                float(last_wp.tcp_orientation_xyzw[1]),
                float(last_wp.tcp_orientation_xyzw[2]),
                float(last_wp.tcp_orientation_xyzw[3]),
            )
            final_state = RobotStatePayload(
                robot_state=RobotOperationalState.IDLE,
                joint_names=self._joint_names,
                joint_positions_rad=last_joints,
                tcp_position_m=next_tcp_pos,
                tcp_orientation_xyzw=next_tcp_ori,
            )
            duration_s = max(float(last_time_s), self._latency_s)
            result = TrajectoryExecutionResult(
                trajectory_ref=clean_ref,
                waypoints_executed=len(waypoints),
                final_state=final_state,
                duration_s=duration_s,
                completed=True,
                message="trajectory completed",
                timestamp=now_utc,
            )
            self._joint_positions_rad = last_joints
            self._tcp_position_m = next_tcp_pos
            self._tcp_orientation_xyzw = next_tcp_ori
            self._robot_state = RobotOperationalState.IDLE
            self._command_count += 1
            return result

    def safe_stop(
        self,
        reason: str = "safe stop requested",
    ) -> RobotStatePayload:
        """Halt robot motion safely and return the resulting state without raising."""
        if isinstance(reason, str) and reason.strip():
            clean_reason = reason.strip()
        else:
            clean_reason = "safe stop requested"
        with self._lock:
            if self._robot_state != RobotOperationalState.FAULT:
                self._robot_state = RobotOperationalState.PAUSED
            self._last_stop_reason = clean_reason
            return self._build_state_locked()

    def is_at_safe_clearance(self) -> bool:
        """Return ``True`` iff robot is ``IDLE``, unfaulted, and within home tolerance."""
        with self._lock:
            if (
                self._robot_state != RobotOperationalState.IDLE
                or self._active_fault != FaultCode.NONE
            ):
                return False
            return all(
                abs(pos - home) <= self._clearance_tolerance_rad
                for pos, home in zip(self._joint_positions_rad, self._home_position_rad)
            )

    def is_ready(self) -> bool:
        """Return ``True`` iff robot is ``IDLE`` with no fault or safe-stop latch."""
        with self._lock:
            return (
                self._robot_state == RobotOperationalState.IDLE
                and self._active_fault == FaultCode.NONE
                and self._last_stop_reason is None
            )

    def inject_fault(
        self,
        fault_code: FaultCode = FaultCode.ROBOT_NOT_READY,
        reason: str = "injected robot fault",
    ) -> None:
        """Inject a simulated robot fault and transition the mock to ``FAULT``."""
        if not isinstance(fault_code, FaultCode) or fault_code == FaultCode.NONE:
            raise ValueError("fault_code must be a FaultCode member other than NONE.")
        clean_reason = _validate_non_empty_str(reason, name="reason")
        with self._lock:
            self._active_fault = fault_code
            self._active_fault_reason = clean_reason
            self._robot_state = RobotOperationalState.FAULT

    def inject_collision(
        self,
        reason: str = "injected collision detected",
    ) -> None:
        """Inject a simulated collision fault."""
        self.inject_fault(FaultCode.COLLISION_DETECTED, reason=reason)

    def inject_next_call_timeout(self) -> None:
        """Force the next motion command to raise ``COMMAND_TIMEOUT`` once."""
        with self._lock:
            self._next_call_timeout = True

    def clear_fault_injection(self) -> None:
        """Clear all injected faults, safe-stop latches, and timeout triggers."""
        with self._lock:
            self._active_fault = FaultCode.NONE
            self._active_fault_reason = None
            self._next_call_timeout = False
            self._last_stop_reason = None
            self._robot_state = RobotOperationalState.IDLE


class MockFixtureClampAdapter(FixtureClampAdapter):
    """Stateful deterministic mock implementation of :class:`FixtureClampAdapter`."""

    def __init__(
        self,
        clamp_count: int = DEFAULT_CLAMP_COUNT,
        initial_angle_rad: float = 0.0,
        initial_clamps_locked: bool = True,
        angle_min_rad: float = DEFAULT_FIXTURE_ANGLE_MIN_RAD,
        angle_max_rad: float = DEFAULT_FIXTURE_ANGLE_MAX_RAD,
        max_speed_rad_s: float = 0.523599,
        default_speed_rad_s: float = 0.174533,
        angle_tolerance_rad: float = DEFAULT_FIXTURE_ANGLE_TOL_RAD,
        require_clamps_locked_for_rotate: bool = True,
        latency_s: float = 0.0,
        clock: Optional[ClockFn] = None,
        sleep_fn: Optional[SleepFn] = None,
    ) -> None:
        validated_count = _validate_non_bool_int(clamp_count, name="clamp_count")
        if validated_count < 1:
            raise ValueError(f"clamp_count must be >= 1; got {validated_count}.")

        validated_min = _validate_finite_float(angle_min_rad, name="angle_min_rad")
        validated_max = _validate_finite_float(angle_max_rad, name="angle_max_rad")
        if validated_min >= validated_max:
            raise ValueError(
                f"angle_min_rad ({validated_min}) must be < angle_max_rad ({validated_max})."
            )

        validated_angle = _validate_finite_float(
            initial_angle_rad, name="initial_angle_rad"
        )
        if validated_angle < validated_min or validated_angle > validated_max:
            raise ValueError(
                f"initial_angle_rad ({validated_angle}) must be within "
                f"[{validated_min}, {validated_max}]."
            )

        validated_locked = _validate_bool(
            initial_clamps_locked, name="initial_clamps_locked"
        )
        validated_max_speed = _validate_pos_float(
            max_speed_rad_s, name="max_speed_rad_s"
        )
        validated_default_speed = _validate_pos_float(
            default_speed_rad_s, name="default_speed_rad_s"
        )
        if validated_default_speed > validated_max_speed:
            raise ValueError(
                f"default_speed_rad_s ({validated_default_speed}) must be <= "
                f"max_speed_rad_s ({validated_max_speed})."
            )
        validated_tol = _validate_pos_float(
            angle_tolerance_rad, name="angle_tolerance_rad"
        )
        validated_interlock = _validate_bool(
            require_clamps_locked_for_rotate, name="require_clamps_locked_for_rotate"
        )
        validated_latency = _validate_non_neg_float(latency_s, name="latency_s")
        resolved_clock, resolved_sleep = _validate_clock_and_sleep(clock, sleep_fn)

        self._lock = threading.RLock()
        self._clamp_count: int = validated_count
        self._angle_min_rad: float = validated_min
        self._angle_max_rad: float = validated_max
        self._max_speed_rad_s: float = validated_max_speed
        self._default_speed_rad_s: float = validated_default_speed
        self._angle_tolerance_rad: float = validated_tol
        self._require_clamps_locked_for_rotate: bool = validated_interlock
        self._latency_s: float = validated_latency
        self._clock: ClockFn = resolved_clock
        self._sleep_fn: SleepFn = resolved_sleep

        self._fixture_state: FixtureState = FixtureState.LOCKED
        self._angle_rad: float = validated_angle
        self._target_angle_rad: Optional[float] = None
        initial_state = ClampState.LOCKED if validated_locked else ClampState.UNLOCKED
        self._clamp_states: list[ClampState] = [initial_state] * validated_count

        self._jammed: bool = False
        self._jam_reason: Optional[str] = None
        self._angle_error_rad: float = 0.0

    def _validate_timeout(self, timeout_s: Optional[float]) -> Optional[float]:
        if timeout_s is None:
            return None
        try:
            return _validate_pos_float(timeout_s, name="timeout_s")
        except ValueError as exc:
            raise FixtureClampError(
                str(exc), FaultCode.TRAJECTORY_OUT_OF_BOUNDS
            ) from exc

    def _check_timeout_locked(
        self,
        *,
        timeout_s: Optional[float],
        operation: str,
    ) -> None:
        if timeout_s is not None and self._latency_s > timeout_s:
            raise FixtureClampError(
                f"Fixture {operation} exceeded timeout "
                f"({self._latency_s}s > {timeout_s}s).",
                FaultCode.COMMAND_TIMEOUT,
            )

    def _aggregate_clamp_payload_locked(self) -> ClampStatePayload:
        if any(state == ClampState.ERROR for state in self._clamp_states):
            aggregate = ClampState.ERROR
        elif all(state == ClampState.LOCKED for state in self._clamp_states):
            aggregate = ClampState.LOCKED
        else:
            aggregate = ClampState.UNLOCKED
        engaged_count = sum(
            1 for state in self._clamp_states if state == ClampState.LOCKED
        )
        return ClampStatePayload(state=aggregate, engaged_count=engaged_count)

    def get_fixture_state(self) -> FixtureStatePayload:
        """Return the current rotary fixture state and angle."""
        _apply_latency(self._latency_s, self._sleep_fn)
        with self._lock:
            return FixtureStatePayload(
                state=self._fixture_state,
                angle_rad=self._angle_rad,
            )

    def get_clamp_state(self) -> ClampStatePayload:
        """Return the current aggregate workholding clamp state."""
        _apply_latency(self._latency_s, self._sleep_fn)
        with self._lock:
            return self._aggregate_clamp_payload_locked()

    def get_snapshot(self) -> FixtureClampSnapshot:
        """Return an atomic snapshot of fixture and clamp state."""
        _apply_latency(self._latency_s, self._sleep_fn)
        with self._lock:
            now_utc = _read_clock(self._clock)
            return FixtureClampSnapshot(
                fixture=FixtureStatePayload(
                    state=self._fixture_state,
                    angle_rad=self._angle_rad,
                ),
                clamps=self._aggregate_clamp_payload_locked(),
                clamp_states=tuple(self._clamp_states),
                angle_tolerance_rad=self._angle_tolerance_rad,
                target_angle_rad=self._target_angle_rad,
                timestamp=now_utc,
            )

    def rotate_to(
        self,
        target_angle_rad: float,
        *,
        speed_rad_s: Optional[float] = None,
        timeout_s: Optional[float] = None,
    ) -> FixtureStatePayload:
        """Rotate the fixture to ``target_angle_rad`` and return the resulting state."""
        try:
            target = _validate_finite_float(target_angle_rad, name="target_angle_rad")
        except ValueError as exc:
            raise FixtureClampError(
                str(exc), FaultCode.TRAJECTORY_OUT_OF_BOUNDS
            ) from exc
        if target < self._angle_min_rad or target > self._angle_max_rad:
            raise FixtureClampError(
                f"target_angle_rad ({target}) is outside bounds "
                f"[{self._angle_min_rad}, {self._angle_max_rad}].",
                FaultCode.TRAJECTORY_OUT_OF_BOUNDS,
            )

        if speed_rad_s is None:
            speed = self._default_speed_rad_s
        else:
            try:
                speed = _validate_pos_float(speed_rad_s, name="speed_rad_s")
            except ValueError as exc:
                raise FixtureClampError(
                    str(exc), FaultCode.TRAJECTORY_OUT_OF_BOUNDS
                ) from exc
            if speed > self._max_speed_rad_s:
                raise FixtureClampError(
                    f"speed_rad_s ({speed}) exceeds max_speed_rad_s "
                    f"({self._max_speed_rad_s}).",
                    FaultCode.TRAJECTORY_OUT_OF_BOUNDS,
                )

        validated_timeout = self._validate_timeout(timeout_s)
        _apply_latency(self._latency_s, self._sleep_fn)
        with self._lock:
            self._check_timeout_locked(
                timeout_s=validated_timeout,
                operation="rotate_to",
            )
            if self._jammed or self._fixture_state == FixtureState.ERROR:
                raise FixtureClampError(
                    self._jam_reason or "Fixture is jammed or in ERROR state.",
                    FaultCode.FIXTURE_NOT_LOCKED,
                )
            if self._require_clamps_locked_for_rotate and not all(
                state == ClampState.LOCKED for state in self._clamp_states
            ):
                raise FixtureClampError(
                    "Cannot rotate fixture while one or more clamps are not LOCKED.",
                    FaultCode.CLAMP_INTERLOCK_OPEN,
                )
            landing_angle = target + self._angle_error_rad
            if not math.isfinite(landing_angle):
                raise FixtureClampError(
                    f"Computed fixture landing angle is non-finite ({landing_angle!r}).",
                    FaultCode.TRAJECTORY_OUT_OF_BOUNDS,
                )
            result = FixtureStatePayload(
                state=FixtureState.LOCKED,
                angle_rad=landing_angle,
            )
            self._target_angle_rad = target
            self._angle_rad = landing_angle
            self._fixture_state = FixtureState.LOCKED
            return result

    def verify_angle(
        self,
        expected_angle_rad: float,
        *,
        tolerance_rad: float = DEFAULT_FIXTURE_ANGLE_TOL_RAD,
    ) -> bool:
        """Return ``True`` iff fixture is ``LOCKED`` within ``tolerance_rad``."""
        try:
            expected = _validate_finite_float(
                expected_angle_rad, name="expected_angle_rad"
            )
            tol = _validate_non_neg_float(tolerance_rad, name="tolerance_rad")
        except ValueError as exc:
            raise FixtureClampError(
                str(exc), FaultCode.TRAJECTORY_OUT_OF_BOUNDS
            ) from exc
        with self._lock:
            if self._fixture_state != FixtureState.LOCKED:
                return False
            return abs(self._angle_rad - expected) <= tol

    def lock_clamps(
        self,
        *,
        timeout_s: Optional[float] = None,
    ) -> ClampStatePayload:
        """Engage all workholding clamps and return the resulting state."""
        validated_timeout = self._validate_timeout(timeout_s)
        _apply_latency(self._latency_s, self._sleep_fn)
        with self._lock:
            self._check_timeout_locked(
                timeout_s=validated_timeout,
                operation="lock_clamps",
            )
            if any(state == ClampState.ERROR for state in self._clamp_states):
                raise FixtureClampError(
                    "Cannot lock clamps while one or more clamps are in ERROR state.",
                    FaultCode.CLAMP_INTERLOCK_OPEN,
                )
            self._clamp_states = [ClampState.LOCKED] * self._clamp_count
            return self._aggregate_clamp_payload_locked()

    def unlock_clamps(
        self,
        *,
        timeout_s: Optional[float] = None,
    ) -> ClampStatePayload:
        """Release all workholding clamps and return the resulting state."""
        validated_timeout = self._validate_timeout(timeout_s)
        _apply_latency(self._latency_s, self._sleep_fn)
        with self._lock:
            self._check_timeout_locked(
                timeout_s=validated_timeout,
                operation="unlock_clamps",
            )
            if self._jammed or self._fixture_state in (
                FixtureState.MOVING,
                FixtureState.ERROR,
            ):
                raise FixtureClampError(
                    self._jam_reason
                    or (
                        f"Cannot unlock clamps while fixture is in "
                        f"{self._fixture_state.value} state."
                    ),
                    FaultCode.FIXTURE_NOT_LOCKED,
                )
            if any(state == ClampState.ERROR for state in self._clamp_states):
                raise FixtureClampError(
                    "Cannot unlock clamps while one or more clamps are in ERROR state.",
                    FaultCode.CLAMP_INTERLOCK_OPEN,
                )
            self._clamp_states = [ClampState.UNLOCKED] * self._clamp_count
            return self._aggregate_clamp_payload_locked()

    def are_clamps_locked(self) -> bool:
        """Return ``True`` iff all configured workholding clamps are ``LOCKED``."""
        with self._lock:
            return all(state == ClampState.LOCKED for state in self._clamp_states)

    def inject_jam(self, reason: str = "injected fixture jam") -> None:
        """Inject a fixture jam and latch the fixture state to ``ERROR``."""
        clean_reason = _validate_non_empty_str(reason, name="reason")
        with self._lock:
            self._jammed = True
            self._jam_reason = clean_reason
            self._fixture_state = FixtureState.ERROR

    def inject_angle_error(self, offset_rad: float) -> None:
        """Inject a deterministic landing angle offset applied by :meth:`rotate_to`."""
        offset = _validate_finite_float(offset_rad, name="offset_rad")
        with self._lock:
            self._angle_error_rad = offset

    def inject_clamp_fault(
        self,
        clamp_index: int = 0,
        state: ClampState = ClampState.UNLOCKED,
    ) -> None:
        """Override the state of a specific clamp for fault-injection testing."""
        idx = _validate_non_bool_int(clamp_index, name="clamp_index")
        if idx < 0 or idx >= self._clamp_count:
            raise ValueError(
                f"clamp_index ({idx}) must be in [0, {self._clamp_count - 1}]."
            )
        if not isinstance(state, ClampState):
            raise ValueError(
                f"state must be a ClampState member; got {type(state).__name__}."
            )
        with self._lock:
            self._clamp_states[idx] = state

    def clear_fault_injection(self) -> None:
        """Clear jam, angle error, and clamp faults and restore nominal locked state."""
        with self._lock:
            self._jammed = False
            self._jam_reason = None
            self._angle_error_rad = 0.0
            self._fixture_state = FixtureState.LOCKED
            self._clamp_states = [ClampState.LOCKED] * self._clamp_count


class MockPLCSafetyAdapter(PLCSafetyAdapter):
    """Strictly read-only mock implementation of :class:`PLCSafetyAdapter`.

    Simulation-only fault injectors are provided for offline testing and are
    deliberately absent from the :class:`PLCSafetyAdapter` ABC.
    """

    def __init__(
        self,
        estop_active: bool = False,
        guard_closed: bool = True,
        safety_relay_ok: bool = True,
        interlocks_ok: bool = True,
        plc_heartbeat_ok: bool = True,
        latency_s: float = 0.0,
        timeout_s: float = DEFAULT_PLC_TIMEOUT_S,
        clock: Optional[ClockFn] = None,
        sleep_fn: Optional[SleepFn] = None,
    ) -> None:
        validated_estop = _validate_bool(estop_active, name="estop_active")
        validated_guard = _validate_bool(guard_closed, name="guard_closed")
        validated_relay = _validate_bool(safety_relay_ok, name="safety_relay_ok")
        validated_interlocks = _validate_bool(interlocks_ok, name="interlocks_ok")
        validated_heartbeat = _validate_bool(plc_heartbeat_ok, name="plc_heartbeat_ok")
        validated_latency = _validate_non_neg_float(latency_s, name="latency_s")
        validated_timeout = _validate_pos_float(timeout_s, name="timeout_s")
        resolved_clock, resolved_sleep = _validate_clock_and_sleep(clock, sleep_fn)

        self._lock = threading.RLock()
        self._latency_s: float = validated_latency
        self._timeout_s: float = validated_timeout
        self._clock: ClockFn = resolved_clock
        self._sleep_fn: SleepFn = resolved_sleep

        self._estop_active: bool = validated_estop
        self._guard_closed: bool = validated_guard
        self._safety_relay_ok: bool = validated_relay
        self._interlocks_ok: bool = validated_interlocks
        self._plc_heartbeat_ok: bool = validated_heartbeat

        self._estop_reason: str = "Emergency stop active"
        self._guard_reason: str = "Safety guard open"
        self._relay_reason: str = "Safety relay tripped"
        self._interlock_reason: str = "Safety interlock fault"
        self._heartbeat_reason: str = "PLC heartbeat lost"

        self._timeout_injected: bool = False
        self._timeout_reason: str = "PLC safety read timeout"
        self._seq: int = 0

    def _read_snapshot(self, *, advance_seq: bool) -> PLCSafetySnapshot:
        _apply_latency(self._latency_s, self._sleep_fn)
        with self._lock:
            if self._timeout_injected:
                raise PLCSafetyReadError(
                    self._timeout_reason,
                    FaultCode.COMMAND_TIMEOUT,
                )
            if self._latency_s > self._timeout_s:
                raise PLCSafetyReadError(
                    f"PLC safety read exceeded timeout "
                    f"({self._latency_s}s > {self._timeout_s}s).",
                    FaultCode.COMMAND_TIMEOUT,
                )
            now_utc = _read_clock(self._clock)
            if advance_seq:
                self._seq += 1

            faults: list[str] = []
            fault_codes: list[FaultCode] = []
            if self._estop_active:
                faults.append(self._estop_reason)
                fault_codes.append(FaultCode.ESTOP_ACTIVE)
            if not self._guard_closed:
                faults.append(self._guard_reason)
                fault_codes.append(FaultCode.PLC_SAFETY_FAULT)
            if not self._safety_relay_ok:
                faults.append(self._relay_reason)
                fault_codes.append(FaultCode.PLC_SAFETY_FAULT)
            if not self._interlocks_ok:
                faults.append(self._interlock_reason)
                fault_codes.append(FaultCode.PLC_SAFETY_FAULT)
            if not self._plc_heartbeat_ok:
                faults.append(self._heartbeat_reason)
                fault_codes.append(FaultCode.PLC_SAFETY_FAULT)

            plc_ok = (
                not self._estop_active
                and self._guard_closed
                and self._safety_relay_ok
                and self._interlocks_ok
                and self._plc_heartbeat_ok
            )
            payload = SafetyStatePayload(
                plc_ok=plc_ok,
                estop_active=self._estop_active,
                faults=tuple(dict.fromkeys(faults)),
                fault_codes=tuple(dict.fromkeys(fault_codes)),
            )
            return PLCSafetySnapshot(
                safety=payload,
                estop_ok=not self._estop_active,
                guard_closed=self._guard_closed,
                safety_relay_ok=self._safety_relay_ok,
                interlocks_ok=self._interlocks_ok,
                plc_heartbeat_ok=self._plc_heartbeat_ok,
                seq=self._seq,
                timestamp=now_utc,
            )

    def read_safety_state(self) -> PLCSafetySnapshot:
        """Read and return a full immutable snapshot of PLC safety status."""
        return self._read_snapshot(advance_seq=True)

    def read_safety_payload(self) -> SafetyStatePayload:
        """Read and return the canonical :class:`SafetyStatePayload`."""
        return self._read_snapshot(advance_seq=True).safety

    def is_estop_active(self) -> bool:
        """Return ``True`` if the emergency stop circuit is currently active."""
        return self._read_snapshot(advance_seq=False).safety.estop_active

    def is_guard_closed(self) -> bool:
        """Return ``True`` if the safety guard interlock reports closed."""
        return self._read_snapshot(advance_seq=False).guard_closed

    def is_safety_relay_ok(self) -> bool:
        """Return ``True`` if the safety relay circuit reports healthy."""
        return self._read_snapshot(advance_seq=False).safety_relay_ok

    def are_interlocks_ok(self) -> bool:
        """Return ``True`` if all monitored safety interlocks report healthy."""
        return self._read_snapshot(advance_seq=False).interlocks_ok

    def is_plc_healthy(self) -> bool:
        """Return ``True`` if the PLC reports healthy with no active safety faults."""
        return self._read_snapshot(advance_seq=False).is_healthy

    def inject_estop(
        self,
        active: bool = True,
        reason: str = "Emergency stop active",
    ) -> None:
        """Simulate an E-stop state change."""
        flag = _validate_bool(active, name="active")
        clean_reason = _validate_non_empty_str(reason, name="reason")
        with self._lock:
            self._estop_active = flag
            self._estop_reason = clean_reason

    def inject_guard_open(
        self,
        open_state: bool = True,
        reason: str = "Safety guard open",
    ) -> None:
        """Simulate an open or closed safety guard interlock."""
        flag = _validate_bool(open_state, name="open_state")
        clean_reason = _validate_non_empty_str(reason, name="reason")
        with self._lock:
            self._guard_closed = not flag
            self._guard_reason = clean_reason

    def inject_relay_trip(
        self,
        tripped: bool = True,
        reason: str = "Safety relay tripped",
    ) -> None:
        """Simulate a safety relay trip or restoration."""
        flag = _validate_bool(tripped, name="tripped")
        clean_reason = _validate_non_empty_str(reason, name="reason")
        with self._lock:
            self._safety_relay_ok = not flag
            self._relay_reason = clean_reason

    def inject_interlock_fault(
        self,
        faulted: bool = True,
        reason: str = "Safety interlock fault",
    ) -> None:
        """Simulate a safety interlock fault or restoration."""
        flag = _validate_bool(faulted, name="faulted")
        clean_reason = _validate_non_empty_str(reason, name="reason")
        with self._lock:
            self._interlocks_ok = not flag
            self._interlock_reason = clean_reason

    def inject_heartbeat_loss(
        self,
        lost: bool = True,
        reason: str = "PLC heartbeat lost",
    ) -> None:
        """Simulate PLC heartbeat loss or restoration."""
        flag = _validate_bool(lost, name="lost")
        clean_reason = _validate_non_empty_str(reason, name="reason")
        with self._lock:
            self._plc_heartbeat_ok = not flag
            self._heartbeat_reason = clean_reason

    def inject_timeout(
        self,
        active: bool = True,
        reason: str = "PLC safety read timeout",
    ) -> None:
        """Simulate PLC safety read timeout errors."""
        flag = _validate_bool(active, name="active")
        clean_reason = _validate_non_empty_str(reason, name="reason")
        with self._lock:
            self._timeout_injected = flag
            self._timeout_reason = clean_reason

    def clear_injections(self) -> None:
        """Clear all simulated PLC faults and restore healthy default signals."""
        with self._lock:
            self._estop_active = False
            self._guard_closed = True
            self._safety_relay_ok = True
            self._interlocks_ok = True
            self._plc_heartbeat_ok = True
            self._estop_reason = "Emergency stop active"
            self._guard_reason = "Safety guard open"
            self._relay_reason = "Safety relay tripped"
            self._interlock_reason = "Safety interlock fault"
            self._heartbeat_reason = "PLC heartbeat lost"
            self._timeout_injected = False
            self._timeout_reason = "PLC safety read timeout"


@dataclass
class _SensorRecord:
    """Internal mutable tracking record for the latest frame of a sensor."""

    frame: SensorFrame
    expected_seq: int
    actual_seq: int
    sequence_gap_detected: bool


class MockSensorAggregator(SensorAggregator):
    """Stateful deterministic mock implementation of :class:`SensorAggregator`."""

    def __init__(
        self,
        stale_timeout_s: float = DEFAULT_SENSOR_STALE_TIMEOUT_S,
        latency_s: float = 0.0,
        clock: Optional[ClockFn] = None,
        sleep_fn: Optional[SleepFn] = None,
    ) -> None:
        validated_stale = _validate_pos_float(stale_timeout_s, name="stale_timeout_s")
        validated_latency = _validate_non_neg_float(latency_s, name="latency_s")
        resolved_clock, resolved_sleep = _validate_clock_and_sleep(clock, sleep_fn)

        self._lock = threading.RLock()
        self._stale_timeout_s: float = validated_stale
        self._latency_s: float = validated_latency
        self._clock: ClockFn = resolved_clock
        self._sleep_fn: SleepFn = resolved_sleep

        self._records: dict[str, _SensorRecord] = {}
        self._injected_stale: dict[str, str] = {}
        self._injected_invalid: dict[str, str] = {}

    def _validate_optional_now(self, now: Optional[datetime]) -> Optional[datetime]:
        if now is None:
            return None
        try:
            return _normalize_utc(now, context="now")
        except ValueError as exc:
            raise SensorAdapterError(str(exc), FaultCode.SENSOR_INVALID) from exc

    def _resolve_now_locked(self, now: Optional[datetime]) -> datetime:
        if now is not None:
            return now
        return _read_clock(self._clock)

    def _evaluate_report_locked(
        self,
        *,
        sensor_id: str,
        frame: SensorFrame,
        expected_seq: int,
        actual_seq: int,
        gap: bool,
        now_utc: datetime,
    ) -> DataQualityReport:
        age_s = max(0.0, (now_utc - frame.timestamps.sample_time).total_seconds())
        injected_stale_reason = self._injected_stale.get(sensor_id)
        injected_invalid_reason = self._injected_invalid.get(sensor_id)
        timed_out = age_s > self._stale_timeout_s
        is_stale = (
            frame.data_quality.is_stale
            or (injected_stale_reason is not None)
            or timed_out
        )

        reasons: list[str] = list(frame.data_quality.reasons)
        if injected_invalid_reason is not None:
            quality = DataQuality.INVALID
            reasons.append(injected_invalid_reason)
        elif frame.data_quality.quality == DataQuality.INVALID:
            quality = DataQuality.INVALID
        elif (
            frame.data_quality.quality == DataQuality.DEGRADED
            or is_stale
            or gap
        ):
            quality = DataQuality.DEGRADED
        else:
            quality = DataQuality.OK

        if injected_stale_reason is not None:
            reasons.append(injected_stale_reason)
        if timed_out:
            reasons.append(
                f"Sensor frame is stale (age={age_s:.3f}s > {self._stale_timeout_s:.3f}s)."
            )
        if gap:
            reasons.append(
                f"Sequence gap detected (expected_seq={expected_seq}, "
                f"actual_seq={actual_seq})."
            )

        deduped_reasons = tuple(
            dict.fromkeys(reason.strip() for reason in reasons if reason.strip())
        )
        if quality != DataQuality.OK and not deduped_reasons:
            deduped_reasons = (f"Sensor quality is {quality.value}.",)

        return DataQualityReport(
            quality=quality,
            is_stale=is_stale,
            sequence_gap_detected=gap,
            expected_seq=expected_seq,
            actual_seq=actual_seq,
            age_s=age_s,
            reasons=deduped_reasons,
        )

    def _unknown_sensor_report_locked(self, sensor_id: str) -> DataQualityReport:
        reasons: list[str] = [f"Unknown sensor {sensor_id!r}; no frames recorded."]
        if sensor_id in self._injected_invalid:
            reasons.append(self._injected_invalid[sensor_id])
        if sensor_id in self._injected_stale:
            reasons.append(self._injected_stale[sensor_id])
        return DataQualityReport(
            quality=DataQuality.INVALID,
            is_stale=True,
            sequence_gap_detected=False,
            expected_seq=None,
            actual_seq=None,
            age_s=None,
            reasons=tuple(dict.fromkeys(reasons)),
        )

    def record_frame(self, frame: SensorFrame) -> DataQualityReport:
        """Ingest ``frame``, update sequence/freshness tracking, and return quality."""
        if not isinstance(frame, SensorFrame):
            raise SensorAdapterError(
                f"frame must be a SensorFrame instance; got {type(frame).__name__}.",
                FaultCode.SCHEMA_VALIDATION_ERROR,
            )
        _apply_latency(self._latency_s, self._sleep_fn)
        with self._lock:
            now_utc = _read_clock(self._clock)
            sensor_id = frame.sensor_id
            prev = self._records.get(sensor_id)
            if prev is None:
                expected_seq = frame.seq
                actual_seq = frame.seq
                gap = False
            else:
                expected_seq = prev.actual_seq + 1
                actual_seq = frame.seq
                gap = actual_seq != expected_seq

            report = self._evaluate_report_locked(
                sensor_id=sensor_id,
                frame=frame,
                expected_seq=expected_seq,
                actual_seq=actual_seq,
                gap=gap,
                now_utc=now_utc,
            )
            self._records[sensor_id] = _SensorRecord(
                frame=frame,
                expected_seq=expected_seq,
                actual_seq=actual_seq,
                sequence_gap_detected=gap,
            )
            return report

    def get_latest_frame(self, sensor_id: str) -> Optional[SensorFrame]:
        """Return the most recent frame recorded for ``sensor_id``, if any."""
        try:
            clean_id = _validate_non_empty_str(sensor_id, name="sensor_id")
        except ValueError as exc:
            raise SensorAdapterError(str(exc), FaultCode.SENSOR_INVALID) from exc
        _apply_latency(self._latency_s, self._sleep_fn)
        with self._lock:
            record = self._records.get(clean_id)
            return None if record is None else record.frame

    def get_data_quality(
        self,
        sensor_id: str,
        *,
        now: Optional[datetime] = None,
    ) -> DataQualityReport:
        """Return the current :class:`DataQualityReport` for ``sensor_id``."""
        try:
            clean_id = _validate_non_empty_str(sensor_id, name="sensor_id")
        except ValueError as exc:
            raise SensorAdapterError(str(exc), FaultCode.SENSOR_INVALID) from exc
        validated_now = self._validate_optional_now(now)
        _apply_latency(self._latency_s, self._sleep_fn)
        with self._lock:
            now_utc = self._resolve_now_locked(validated_now)
            record = self._records.get(clean_id)
            if record is None:
                return self._unknown_sensor_report_locked(clean_id)
            return self._evaluate_report_locked(
                sensor_id=clean_id,
                frame=record.frame,
                expected_seq=record.expected_seq,
                actual_seq=record.actual_seq,
                gap=record.sequence_gap_detected,
                now_utc=now_utc,
            )

    def is_fresh(
        self,
        sensor_id: str,
        *,
        max_age_s: Optional[float] = None,
        now: Optional[datetime] = None,
    ) -> bool:
        """Return ``True`` if ``sensor_id`` has a fresh, non-stale frame.

        Note: This checks freshness/staleness only and does not evaluate
        ``DataQuality.INVALID`` or sequence gaps; callers should also inspect
        :meth:`get_data_quality`.
        """
        try:
            clean_id = _validate_non_empty_str(sensor_id, name="sensor_id")
        except ValueError as exc:
            raise SensorAdapterError(str(exc), FaultCode.SENSOR_INVALID) from exc
        if max_age_s is None:
            threshold = self._stale_timeout_s
        else:
            try:
                threshold = _validate_pos_float(max_age_s, name="max_age_s")
            except ValueError as exc:
                raise SensorAdapterError(str(exc), FaultCode.SENSOR_INVALID) from exc
        validated_now = self._validate_optional_now(now)
        _apply_latency(self._latency_s, self._sleep_fn)
        with self._lock:
            record = self._records.get(clean_id)
            if record is None:
                return False
            now_utc = self._resolve_now_locked(validated_now)
            age_s = max(
                0.0, (now_utc - record.frame.timestamps.sample_time).total_seconds()
            )
            return (
                age_s <= threshold
                and not record.frame.data_quality.is_stale
                and clean_id not in self._injected_stale
            )

    def get_snapshot(
        self,
        sensor_id: str,
        *,
        now: Optional[datetime] = None,
    ) -> SensorSnapshot:
        """Return an immutable snapshot of ``sensor_id`` and its quality status."""
        try:
            clean_id = _validate_non_empty_str(sensor_id, name="sensor_id")
        except ValueError as exc:
            raise SensorAdapterError(str(exc), FaultCode.SENSOR_INVALID) from exc
        validated_now = self._validate_optional_now(now)
        _apply_latency(self._latency_s, self._sleep_fn)
        with self._lock:
            now_utc = self._resolve_now_locked(validated_now)
            record = self._records.get(clean_id)
            if record is None:
                return SensorSnapshot(
                    sensor_id=clean_id,
                    frame=None,
                    data_quality=self._unknown_sensor_report_locked(clean_id),
                    last_seq=None,
                    last_sample_time=None,
                    age_s=None,
                    timestamp=now_utc,
                )
            report = self._evaluate_report_locked(
                sensor_id=clean_id,
                frame=record.frame,
                expected_seq=record.expected_seq,
                actual_seq=record.actual_seq,
                gap=record.sequence_gap_detected,
                now_utc=now_utc,
            )
            return SensorSnapshot(
                sensor_id=clean_id,
                frame=record.frame,
                data_quality=report,
                last_seq=record.actual_seq,
                last_sample_time=record.frame.timestamps.sample_time,
                age_s=report.age_s,
                timestamp=now_utc,
            )

    def get_overall_quality(
        self,
        *,
        now: Optional[datetime] = None,
    ) -> DataQualityReport:
        """Return aggregated worst-case data quality across all registered sensors."""
        validated_now = self._validate_optional_now(now)
        _apply_latency(self._latency_s, self._sleep_fn)
        with self._lock:
            now_utc = self._resolve_now_locked(validated_now)
            all_sensor_ids = sorted(
                set(self._records)
                | set(self._injected_invalid)
                | set(self._injected_stale)
            )
            if not all_sensor_ids:
                return DataQualityReport(
                    quality=DataQuality.INVALID,
                    is_stale=True,
                    sequence_gap_detected=False,
                    expected_seq=None,
                    actual_seq=None,
                    age_s=None,
                    reasons=("No sensor frames recorded.",),
                )

            worst_quality = DataQuality.OK
            any_stale = False
            any_gap = False
            ages: list[float] = []
            prefixed_reasons: list[str] = []

            for sensor_id in all_sensor_ids:
                record = self._records.get(sensor_id)
                if record is None:
                    report = self._unknown_sensor_report_locked(sensor_id)
                else:
                    report = self._evaluate_report_locked(
                        sensor_id=sensor_id,
                        frame=record.frame,
                        expected_seq=record.expected_seq,
                        actual_seq=record.actual_seq,
                        gap=record.sequence_gap_detected,
                        now_utc=now_utc,
                    )
                if _QUALITY_SEVERITY[report.quality] > _QUALITY_SEVERITY[worst_quality]:
                    worst_quality = report.quality
                any_stale = any_stale or report.is_stale
                any_gap = any_gap or report.sequence_gap_detected
                if report.age_s is not None:
                    ages.append(report.age_s)
                for reason in report.reasons:
                    prefixed_reasons.append(f"{sensor_id}: {reason}")

            deduped_reasons = tuple(dict.fromkeys(prefixed_reasons))
            if worst_quality != DataQuality.OK and not deduped_reasons:
                deduped_reasons = (f"Overall sensor quality is {worst_quality.value}.",)

            return DataQualityReport(
                quality=worst_quality,
                is_stale=any_stale,
                sequence_gap_detected=any_gap,
                expected_seq=None,
                actual_seq=None,
                age_s=max(ages) if ages else None,
                reasons=deduped_reasons,
            )

    def list_sensor_ids(self) -> tuple[str, ...]:
        """Return the tuple of known sensor identifiers in deterministic sorted order."""
        with self._lock:
            return tuple(sorted(self._records))

    def inject_stale(
        self,
        sensor_id: str,
        reason: str = "injected stale sensor",
    ) -> None:
        """Mark ``sensor_id`` as stale for subsequent quality and freshness checks."""
        clean_id = _validate_non_empty_str(sensor_id, name="sensor_id")
        clean_reason = _validate_non_empty_str(reason, name="reason")
        with self._lock:
            self._injected_stale[clean_id] = clean_reason

    def inject_invalid(
        self,
        sensor_id: str,
        reason: str = "injected invalid sensor",
    ) -> None:
        """Mark ``sensor_id`` as ``INVALID`` for subsequent quality checks."""
        clean_id = _validate_non_empty_str(sensor_id, name="sensor_id")
        clean_reason = _validate_non_empty_str(reason, name="reason")
        with self._lock:
            self._injected_invalid[clean_id] = clean_reason

    def clear_fault_injection(self, sensor_id: Optional[str] = None) -> None:
        """Clear injected sensor faults for one sensor, or all sensors when ``None``."""
        if sensor_id is not None:
            clean_id = _validate_non_empty_str(sensor_id, name="sensor_id")
            with self._lock:
                self._injected_stale.pop(clean_id, None)
                self._injected_invalid.pop(clean_id, None)
        else:
            with self._lock:
                self._injected_stale.clear()
                self._injected_invalid.clear()


__all__ = [
    "ClockFn",
    "SleepFn",
    "DEFAULT_JOINT_LIMITS_RAD",
    "MockRobotAdapter",
    "MockFixtureClampAdapter",
    "MockPLCSafetyAdapter",
    "MockSensorAggregator",
]
