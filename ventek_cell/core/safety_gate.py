"""Synchronous fail-closed safety gate for Team 2 cell orchestration.

Evaluates all 10 deterministic safety checks in fixed non-short-circuiting order
before permitting high-risk actions (``ROTATE_FIXTURE``, ``EXECUTE_WELD``) or any
command submitted via :meth:`SafetyGate.verify`.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Optional, Union

import yaml  # type: ignore[import-untyped]
from pydantic import Field, StrictBool, field_validator, model_validator

from ventek_cell.adapters.base import (
    DEFAULT_CLAMP_COUNT,
    DEFAULT_FIXTURE_ANGLE_MAX_RAD,
    DEFAULT_FIXTURE_ANGLE_MIN_RAD,
    DEFAULT_JOINT_NAMES,
    FixtureClampAdapter,
    FixtureClampSnapshot,
    PLCSafetyAdapter,
    PLCSafetyReadError,
    PLCSafetySnapshot,
    RobotAdapter,
    SensorAggregator,
)
from ventek_cell.adapters.mocks import DEFAULT_JOINT_LIMITS_RAD
from ventek_cell.core.coordinator import SafetyGateHook
from ventek_cell.schemas.contracts import (
    QUATERNION_NORM_TOL,
    CellCommand,
    ContractBase,
    DataQualityReport,
    FiniteFloat,
    NonBoolInt,
    NonEmptyStr,
    NonNegFloat,
    PosFloat,
    TrajectoryValidation,
    TrajectoryWaypoint,
    UtcDatetime,
)
from ventek_cell.schemas.enums import (
    ClampState,
    CommandAction,
    DataQuality,
    FaultCode,
    FixtureState,
    ValidationStatus,
)

_logger = logging.getLogger(__name__)

DEFAULT_AI_SOURCES: Final[tuple[str, ...]] = ("ai", "ai_planner", "llm")

DEFAULT_SAFETY_FAULT_PRECEDENCE: Final[tuple[FaultCode, ...]] = (
    FaultCode.ESTOP_ACTIVE,
    FaultCode.COLLISION_DETECTED,
    FaultCode.PLC_SAFETY_FAULT,
    FaultCode.COMMAND_TIMEOUT,
    FaultCode.CLAMP_INTERLOCK_OPEN,
    FaultCode.FIXTURE_NOT_LOCKED,
    FaultCode.ROBOT_NOT_READY,
    FaultCode.TRAJECTORY_OUT_OF_BOUNDS,
    FaultCode.SENSOR_INVALID,
    FaultCode.SENSOR_STALE,
    FaultCode.SEQUENCE_GAP,
    FaultCode.DUPLICATE_COMMAND,
    FaultCode.COMMAND_EXPIRED,
    FaultCode.SCHEMA_VALIDATION_ERROR,
    FaultCode.UNKNOWN_FAULT,
)

_FAULT_PRECEDENCE_RANK: Final[Mapping[FaultCode, int]] = MappingProxyType(
    {code: idx for idx, code in enumerate(DEFAULT_SAFETY_FAULT_PRECEDENCE)}
)
_FALLBACK_FAULT_RANK: Final[int] = len(DEFAULT_SAFETY_FAULT_PRECEDENCE)

_VALIDATION_CHECK_FIELDS: Final[tuple[str, ...]] = (
    "ik",
    "joint_limits",
    "singularity",
    "collision",
    "velocity_acceleration",
    "torque",
)


def _default_clock() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def _normalize_utc(value: Any, *, context: str = "now") -> datetime:
    """Validate that ``value`` is a timezone-aware datetime and normalize to UTC."""
    if not isinstance(value, datetime):
        raise ValueError(
            f"{context} must be a timezone-aware datetime; got {type(value).__name__}."
        )
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{context} must be timezone-aware (UTC).")
    return value.astimezone(timezone.utc)


def _is_finite_real(value: Any) -> bool:
    """Return ``True`` iff ``value`` is a finite non-bool ``int`` or ``float``."""
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _validate_non_empty_str(value: Any, *, name: str) -> str:
    """Validate that ``value`` is a non-empty string after stripping whitespace."""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a str; got {type(value).__name__}.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{name} must not be empty.")
    return cleaned


def _require_mapping_section(
    config: Mapping[str, Any],
    key: str,
) -> Optional[Mapping[str, Any]]:
    """Return ``config[key]`` if present, validating that it is a mapping."""
    if key not in config or config[key] is None:
        return None
    section = config[key]
    if not isinstance(section, Mapping):
        raise ValueError(
            f"Configuration section {key!r} must be a mapping; "
            f"got {type(section).__name__}."
        )
    return section


class WorkspaceBox(ContractBase):
    """Axis-aligned Cartesian workspace bounding box in meters."""

    x_min: FiniteFloat = -1.5
    x_max: FiniteFloat = 1.5
    y_min: FiniteFloat = -1.5
    y_max: FiniteFloat = 1.5
    z_min: FiniteFloat = 0.0
    z_max: FiniteFloat = 2.0

    @model_validator(mode="after")
    def _check_bounds(self) -> WorkspaceBox:
        if self.x_min > self.x_max:
            raise ValueError(
                f"x_min ({self.x_min}) must be <= x_max ({self.x_max})."
            )
        if self.y_min > self.y_max:
            raise ValueError(
                f"y_min ({self.y_min}) must be <= y_max ({self.y_max})."
            )
        if self.z_min > self.z_max:
            raise ValueError(
                f"z_min ({self.z_min}) must be <= z_max ({self.z_max})."
            )
        return self

    def contains(self, x: float, y: float, z: float) -> bool:
        """Return ``True`` if finite point ``(x, y, z)`` lies inside this box."""
        if not (_is_finite_real(x) and _is_finite_real(y) and _is_finite_real(z)):
            return False
        xf, yf, zf = float(x), float(y), float(z)
        return (
            self.x_min <= xf <= self.x_max
            and self.y_min <= yf <= self.y_max
            and self.z_min <= zf <= self.z_max
        )


class WorkspaceCylinder(ContractBase):
    """Vertical cylindrical workspace envelope centered on the Z axis (meters)."""

    radius_m: PosFloat = 0.9
    height_m: PosFloat = 1.5
    base_height_m: FiniteFloat = 0.0

    def contains(self, x: float, y: float, z: float) -> bool:
        """Return ``True`` if finite point ``(x, y, z)`` lies inside this cylinder."""
        if not (_is_finite_real(x) and _is_finite_real(y) and _is_finite_real(z)):
            return False
        xf, yf, zf = float(x), float(y), float(z)
        radial = math.hypot(xf, yf)
        top_z = self.base_height_m + self.height_m
        if not (math.isfinite(radial) and math.isfinite(top_z)):
            return False
        return radial <= self.radius_m and self.base_height_m <= zf <= top_z


class SafetyCheckResult(ContractBase):
    """Immutable outcome of a single deterministic safety gate check."""

    name: NonEmptyStr
    passed: StrictBool
    fault_code: FaultCode = FaultCode.NONE
    reason: NonEmptyStr

    @model_validator(mode="after")
    def _check_consistency(self) -> SafetyCheckResult:
        if self.passed and self.fault_code != FaultCode.NONE:
            raise ValueError(
                f"fault_code must be {FaultCode.NONE.value} when passed is True."
            )
        if not self.passed and self.fault_code == FaultCode.NONE:
            raise ValueError(
                f"fault_code must not be {FaultCode.NONE.value} when passed is False."
            )
        return self


class SafetyGateVerdict(ContractBase):
    """Immutable aggregate verdict produced by :meth:`SafetyGate.verify`."""

    allowed: StrictBool
    fault_code: FaultCode = FaultCode.NONE
    reason: NonEmptyStr
    checks: tuple[SafetyCheckResult, ...]
    command_id: NonEmptyStr
    action: CommandAction
    timestamp: UtcDatetime

    @model_validator(mode="after")
    def _check_consistency(self) -> SafetyGateVerdict:
        if self.allowed and self.fault_code != FaultCode.NONE:
            raise ValueError(
                f"fault_code must be {FaultCode.NONE.value} when allowed is True."
            )
        if not self.allowed and self.fault_code == FaultCode.NONE:
            raise ValueError(
                f"fault_code must not be {FaultCode.NONE.value} when allowed is False."
            )
        return self

    def to_hook_result(self) -> Optional[tuple[FaultCode, str]]:
        """Return ``None`` when allowed, or ``(fault_code, reason)`` when rejected."""
        if self.allowed:
            return None
        return (self.fault_code, self.reason)


class SafetyGateConfig(ContractBase):
    """Validated configuration governing :class:`SafetyGate` policy and bounds."""

    command_freshness_max_age_s: PosFloat = 2.0
    max_future_skew_s: NonNegFloat = 0.0
    joint_names: tuple[NonEmptyStr, ...] = DEFAULT_JOINT_NAMES
    joint_limits_rad: dict[str, tuple[FiniteFloat, FiniteFloat]] = Field(
        default_factory=lambda: dict(DEFAULT_JOINT_LIMITS_RAD)
    )
    fixture_angle_min_rad: FiniteFloat = DEFAULT_FIXTURE_ANGLE_MIN_RAD
    fixture_angle_max_rad: FiniteFloat = DEFAULT_FIXTURE_ANGLE_MAX_RAD
    expected_clamp_count: NonBoolInt = DEFAULT_CLAMP_COUNT
    max_clamp_count: NonBoolInt = DEFAULT_CLAMP_COUNT
    require_clamps_locked_for_rotate: StrictBool = True
    require_clamps_locked_for_weld: StrictBool = True
    workspace_box_m: WorkspaceBox = Field(default_factory=WorkspaceBox)
    workspace_cylinder: WorkspaceCylinder = Field(default_factory=WorkspaceCylinder)
    reject_unvalidated_ai_commands: StrictBool = True
    ai_sources: tuple[NonEmptyStr, ...] = DEFAULT_AI_SOURCES
    require_trajectory_for_weld: StrictBool = True
    allow_degraded_sensors: StrictBool = False
    fail_on_sequence_gap: StrictBool = True

    @field_validator("joint_names", mode="after")
    @classmethod
    def _check_joint_names(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("joint_names must not be empty.")
        if len(set(value)) != len(value):
            raise ValueError("joint_names must not contain duplicates.")
        return value

    @model_validator(mode="after")
    def _check_config_invariants(self) -> SafetyGateConfig:
        expected_keys = set(self.joint_names)
        actual_keys = set(self.joint_limits_rad.keys())
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(actual_keys - expected_keys)
            raise ValueError(
                f"joint_limits_rad keys must exactly match joint_names "
                f"(missing={missing}, extra={extra})."
            )
        for name in self.joint_names:
            low, high = self.joint_limits_rad[name]
            if low > high:
                raise ValueError(
                    f"joint_limits_rad[{name!r}] min ({low}) must be <= max ({high})."
                )
        if self.fixture_angle_min_rad >= self.fixture_angle_max_rad:
            raise ValueError(
                f"fixture_angle_min_rad ({self.fixture_angle_min_rad}) must be "
                f"< fixture_angle_max_rad ({self.fixture_angle_max_rad})."
            )
        if self.max_clamp_count < 1:
            raise ValueError(
                f"max_clamp_count must be >= 1; got {self.max_clamp_count}."
            )
        if self.expected_clamp_count < 1:
            raise ValueError(
                f"expected_clamp_count must be >= 1; got {self.expected_clamp_count}."
            )
        if self.expected_clamp_count > self.max_clamp_count:
            raise ValueError(
                f"expected_clamp_count ({self.expected_clamp_count}) must be "
                f"<= max_clamp_count ({self.max_clamp_count})."
            )
        return self

    @classmethod
    def from_cell_config(cls, config: Mapping[str, Any]) -> SafetyGateConfig:
        """Build a :class:`SafetyGateConfig` from a parsed ``cell_config.yaml`` mapping."""
        if not isinstance(config, Mapping):
            raise ValueError(
                f"config must be a mapping; got {type(config).__name__}."
            )

        kwargs: dict[str, Any] = {}

        timeouts = _require_mapping_section(config, "timeouts_s")
        if timeouts is not None:
            if "command_freshness_max_age_s" in timeouts:
                kwargs["command_freshness_max_age_s"] = timeouts[
                    "command_freshness_max_age_s"
                ]
            if "max_future_skew_s" in timeouts:
                kwargs["max_future_skew_s"] = timeouts["max_future_skew_s"]

        robot = _require_mapping_section(config, "robot")
        if robot is not None:
            if "joint_names" in robot:
                raw_names = robot["joint_names"]
                if isinstance(raw_names, (str, bytes)) or not isinstance(
                    raw_names, Sequence
                ):
                    raise ValueError(
                        "robot.joint_names must be a sequence of strings."
                    )
                kwargs["joint_names"] = tuple(raw_names)
            if "joint_limits_rad" in robot:
                raw_limits = robot["joint_limits_rad"]
                if not isinstance(raw_limits, Mapping):
                    raise ValueError("robot.joint_limits_rad must be a mapping.")
                parsed_limits: dict[str, tuple[Any, Any]] = {}
                for joint_name, bounds in raw_limits.items():
                    if not isinstance(joint_name, str):
                        raise ValueError(
                            "robot.joint_limits_rad keys must be strings."
                        )
                    if isinstance(bounds, Mapping):
                        if "min" not in bounds or "max" not in bounds:
                            raise ValueError(
                                f"robot.joint_limits_rad[{joint_name!r}] must contain "
                                "'min' and 'max' keys."
                            )
                        parsed_limits[joint_name] = (bounds["min"], bounds["max"])
                    elif (
                        not isinstance(bounds, (str, bytes))
                        and isinstance(bounds, Sequence)
                        and len(bounds) == 2
                    ):
                        parsed_limits[joint_name] = (bounds[0], bounds[1])
                    else:
                        raise ValueError(
                            f"robot.joint_limits_rad[{joint_name!r}] must be a "
                            "{{min, max}} mapping or 2-element sequence."
                        )
                kwargs["joint_limits_rad"] = parsed_limits

        fixture = _require_mapping_section(config, "fixture")
        if fixture is not None:
            if "angle_min_rad" in fixture:
                kwargs["fixture_angle_min_rad"] = fixture["angle_min_rad"]
            if "angle_max_rad" in fixture:
                kwargs["fixture_angle_max_rad"] = fixture["angle_max_rad"]

        clamps = _require_mapping_section(config, "clamps")
        if clamps is not None:
            if "count" in clamps:
                kwargs["expected_clamp_count"] = clamps["count"]
                kwargs["max_clamp_count"] = clamps["count"]
            if "require_all_locked_for_rotate" in clamps:
                kwargs["require_clamps_locked_for_rotate"] = clamps[
                    "require_all_locked_for_rotate"
                ]
            if "require_all_locked_for_weld" in clamps:
                kwargs["require_clamps_locked_for_weld"] = clamps[
                    "require_all_locked_for_weld"
                ]

        safety = _require_mapping_section(config, "safety")
        if safety is not None:
            if "reject_unvalidated_ai_commands" in safety:
                kwargs["reject_unvalidated_ai_commands"] = safety[
                    "reject_unvalidated_ai_commands"
                ]
            if "workspace_box_m" in safety:
                kwargs["workspace_box_m"] = WorkspaceBox.model_validate(
                    safety["workspace_box_m"]
                )
            if "workspace_cylinder" in safety:
                kwargs["workspace_cylinder"] = WorkspaceCylinder.model_validate(
                    safety["workspace_cylinder"]
                )
            if "ai_sources" in safety:
                raw_sources = safety["ai_sources"]
                if isinstance(raw_sources, (str, bytes)) or not isinstance(
                    raw_sources, Sequence
                ):
                    raise ValueError(
                        "safety.ai_sources must be a sequence of strings."
                    )
                kwargs["ai_sources"] = tuple(raw_sources)
            if "require_trajectory_for_weld" in safety:
                kwargs["require_trajectory_for_weld"] = safety[
                    "require_trajectory_for_weld"
                ]
            if "allow_degraded_sensors" in safety:
                kwargs["allow_degraded_sensors"] = safety["allow_degraded_sensors"]
            if "fail_on_sequence_gap" in safety:
                kwargs["fail_on_sequence_gap"] = safety["fail_on_sequence_gap"]

        return cls(**kwargs)

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> SafetyGateConfig:
        """Load and validate a :class:`SafetyGateConfig` from a YAML file path."""
        config_path = Path(path)
        raw_text = config_path.read_text(encoding="utf-8")
        data = yaml.safe_load(raw_text)
        if not isinstance(data, Mapping):
            raise ValueError(
                f"YAML config at {config_path} must contain a top-level mapping."
            )
        return cls.from_cell_config(data)


VerdictListener = Callable[[SafetyGateVerdict], None]
IdempotencyChecker = Callable[[str], bool]
TrajectoryProvider = Callable[[str], Optional[Sequence[TrajectoryWaypoint]]]
TrajectoryValidationProvider = Callable[[str], Optional[TrajectoryValidation]]


class SafetyGate:
    """Synchronous, thread-safe, fail-closed safety gate for cell commands.

    All 10 safety checks are evaluated on every :meth:`verify` call without
    short-circuiting. Adapter reads, external callbacks, and verdict listeners
    run outside the internal lock to avoid lock-order inversions and deadlocks.
    """

    def __init__(
        self,
        *,
        robot: RobotAdapter,
        fixture: FixtureClampAdapter,
        plc: PLCSafetyAdapter,
        sensors: SensorAggregator,
        config: Optional[SafetyGateConfig] = None,
        clock: Optional[Callable[[], datetime]] = None,
        seen_command_ids: Optional[AbstractSet[str]] = None,
        idempotency_checker: Optional[IdempotencyChecker] = None,
        trajectory_provider: Optional[TrajectoryProvider] = None,
        trajectory_lookup: Optional[Mapping[str, Sequence[TrajectoryWaypoint]]] = None,
        validation_provider: Optional[TrajectoryValidationProvider] = None,
        validation_lookup: Optional[Mapping[str, TrajectoryValidation]] = None,
        on_verdict: Optional[VerdictListener] = None,
    ) -> None:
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
        if not isinstance(sensors, SensorAggregator):
            raise TypeError(
                f"sensors must be a SensorAggregator; got {type(sensors).__name__}."
            )
        if config is not None and not isinstance(config, SafetyGateConfig):
            raise TypeError(
                f"config must be a SafetyGateConfig or None; got {type(config).__name__}."
            )
        if clock is not None and not callable(clock):
            raise TypeError("clock must be callable or None.")
        if seen_command_ids is not None and not isinstance(
            seen_command_ids, AbstractSet
        ):
            raise TypeError(
                "seen_command_ids must be an AbstractSet[str] or None; "
                f"got {type(seen_command_ids).__name__}."
            )
        if idempotency_checker is not None and not callable(idempotency_checker):
            raise TypeError("idempotency_checker must be callable or None.")
        if trajectory_provider is not None and not callable(trajectory_provider):
            raise TypeError("trajectory_provider must be callable or None.")
        if trajectory_lookup is not None and not isinstance(trajectory_lookup, Mapping):
            raise TypeError("trajectory_lookup must be a Mapping or None.")
        if validation_provider is not None and not callable(validation_provider):
            raise TypeError("validation_provider must be callable or None.")
        if validation_lookup is not None and not isinstance(validation_lookup, Mapping):
            raise TypeError("validation_lookup must be a Mapping or None.")
        if on_verdict is not None and not callable(on_verdict):
            raise TypeError("on_verdict must be callable or None.")

        resolved_config = SafetyGateConfig() if config is None else config
        self._robot: RobotAdapter = robot
        self._fixture: FixtureClampAdapter = fixture
        self._plc: PLCSafetyAdapter = plc
        self._sensors: SensorAggregator = sensors
        self._config: SafetyGateConfig = resolved_config
        self._joint_names: tuple[str, ...] = resolved_config.joint_names
        # Private immutable snapshot so external dict mutation cannot alter bounds.
        self._joint_limits_rad: Mapping[str, tuple[float, float]] = MappingProxyType(
            {
                name: (
                    float(resolved_config.joint_limits_rad[name][0]),
                    float(resolved_config.joint_limits_rad[name][1]),
                )
                for name in resolved_config.joint_names
            }
        )
        self._ai_sources_lower: frozenset[str] = frozenset(
            src.strip().lower() for src in resolved_config.ai_sources
        )
        self._clock: Callable[[], datetime] = _default_clock if clock is None else clock
        self._external_seen_command_ids: Optional[AbstractSet[str]] = seen_command_ids
        self._idempotency_checker: Optional[IdempotencyChecker] = idempotency_checker
        self._trajectory_provider: Optional[TrajectoryProvider] = trajectory_provider
        self._trajectory_lookup: Optional[Mapping[str, Sequence[TrajectoryWaypoint]]] = (
            trajectory_lookup
        )
        self._validation_provider: Optional[TrajectoryValidationProvider] = (
            validation_provider
        )
        self._validation_lookup: Optional[Mapping[str, TrajectoryValidation]] = (
            validation_lookup
        )
        self._on_verdict: Optional[VerdictListener] = on_verdict

        self._lock: threading.RLock = threading.RLock()
        self._seen_command_ids: set[str] = set()
        self._listeners: list[VerdictListener] = []

    @property
    def config(self) -> SafetyGateConfig:
        """Return the active :class:`SafetyGateConfig`."""
        return self._config

    def add_listener(self, listener: VerdictListener) -> None:
        """Register a verdict listener (duplicate registrations are ignored)."""
        if not callable(listener):
            raise TypeError("listener must be callable.")
        with self._lock:
            if listener not in self._listeners:
                self._listeners.append(listener)

    def remove_listener(self, listener: VerdictListener) -> None:
        """Unregister a verdict listener (absent listeners are ignored)."""
        with self._lock:
            try:
                self._listeners.remove(listener)
            except ValueError:
                pass

    def mark_command_seen(self, command_id: str) -> None:
        """Record ``command_id`` in the internal idempotency seen set."""
        clean_id = _validate_non_empty_str(command_id, name="command_id")
        with self._lock:
            self._seen_command_ids.add(clean_id)

    def is_command_seen(self, command_id: str) -> bool:
        """Return ``True`` if ``command_id`` is in the internal or caller seen set."""
        clean_id = _validate_non_empty_str(command_id, name="command_id")
        with self._lock:
            if clean_id in self._seen_command_ids:
                return True
        return (
            self._external_seen_command_ids is not None
            and clean_id in self._external_seen_command_ids
        )

    def as_coordinator_hook(self) -> SafetyGateHook:
        """Return a :data:`SafetyGateHook` compatible with ``CellCoordinator``."""
        return lambda command: self.verify(command).to_hook_result()

    def verify(
        self,
        command: CellCommand,
        *,
        waypoints: Optional[Sequence[TrajectoryWaypoint]] = None,
        trajectory_validation: Optional[TrajectoryValidation] = None,
        now: Optional[datetime] = None,
    ) -> SafetyGateVerdict:
        """Evaluate all 10 safety checks without short-circuiting and return a verdict."""
        if not isinstance(command, CellCommand):
            raise TypeError(
                f"Expected CellCommand, got {type(command).__name__}."
            )

        if now is None:
            now_utc = _normalize_utc(self._clock(), context="clock()")
        else:
            now_utc = _normalize_utc(now, context="now")

        checks: list[SafetyCheckResult] = []

        # 1. command_freshness
        checks.append(self._check_command_freshness(command, now_utc))

        # 2. idempotency (strictly read-only check)
        checks.append(self._check_idempotency(command))

        # 3. robot_readiness
        checks.append(self._check_robot_readiness(command))

        # 4. fixture_readiness_bounds (single fixture.get_snapshot() shared with check 5)
        fixture_snapshot, fixture_read_error, fixture_check = (
            self._check_fixture_readiness_bounds(command)
        )
        checks.append(fixture_check)

        # 5. clamp_interlocks (reuses fixture_snapshot)
        checks.append(
            self._check_clamp_interlocks(
                command,
                fixture_snapshot=fixture_snapshot,
                fixture_read_error=fixture_read_error,
            )
        )

        # 6. plc_health (single plc.read_safety_state() shared with check 7)
        plc_snapshot, plc_read_error, plc_check = self._check_plc_health()
        checks.append(plc_check)

        # 7. estop_inactive (reuses plc_snapshot)
        checks.append(
            self._check_estop_inactive(
                plc_snapshot=plc_snapshot,
                plc_read_error=plc_read_error,
            )
        )

        # 8. trajectory_bounds
        checks.append(
            self._check_trajectory_bounds(
                command,
                waypoints=waypoints,
                trajectory_validation=trajectory_validation,
            )
        )

        # 9. ai_command_validation
        checks.append(self._check_ai_command_validation(command))

        # 10. sensor_quality
        checks.append(self._check_sensor_quality(now_utc))

        failed = [check for check in checks if not check.passed]
        if not failed:
            verdict = SafetyGateVerdict(
                allowed=True,
                fault_code=FaultCode.NONE,
                reason=f"All {len(checks)} safety checks passed.",
                checks=tuple(checks),
                command_id=command.decision_id,
                action=command.action,
                timestamp=now_utc,
            )
        else:
            primary = min(
                failed,
                key=lambda check: _FAULT_PRECEDENCE_RANK.get(
                    check.fault_code, _FALLBACK_FAULT_RANK
                ),
            )
            if len(failed) == 1:
                reason = f"{primary.name}: {primary.reason}"
            else:
                failed_names = ", ".join(check.name for check in failed)
                reason = (
                    f"{primary.name}: {primary.reason} "
                    f"(failed checks: {failed_names})"
                )
            verdict = SafetyGateVerdict(
                allowed=False,
                fault_code=primary.fault_code,
                reason=reason,
                checks=tuple(checks),
                command_id=command.decision_id,
                action=command.action,
                timestamp=now_utc,
            )

        with self._lock:
            listeners: list[VerdictListener] = []
            if self._on_verdict is not None:
                listeners.append(self._on_verdict)
            for listener in self._listeners:
                if listener not in listeners:
                    listeners.append(listener)
            listener_snapshot = tuple(listeners)

        self._notify_listeners(verdict, listener_snapshot)
        return verdict

    @staticmethod
    def _notify_listeners(
        verdict: SafetyGateVerdict,
        listeners: tuple[VerdictListener, ...],
    ) -> None:
        for listener in listeners:
            try:
                listener(verdict)
            except Exception:
                _logger.exception(
                    "SafetyGate verdict listener %r failed for command %r "
                    "(allowed=%s, fault_code=%s).",
                    listener,
                    verdict.command_id,
                    verdict.allowed,
                    verdict.fault_code.value,
                )

    def _check_command_freshness(
        self,
        command: CellCommand,
        now_utc: datetime,
    ) -> SafetyCheckResult:
        sample_time = _normalize_utc(
            command.timestamps.sample_time,
            context="command.timestamps.sample_time",
        )
        age_s = (now_utc - sample_time).total_seconds()
        if command.data_quality.is_stale:
            return SafetyCheckResult(
                name="command_freshness",
                passed=False,
                fault_code=FaultCode.COMMAND_EXPIRED,
                reason="Command data_quality reports is_stale=True.",
            )
        if command.data_quality.quality == DataQuality.INVALID:
            return SafetyCheckResult(
                name="command_freshness",
                passed=False,
                fault_code=FaultCode.COMMAND_EXPIRED,
                reason=(
                    f"Command data_quality.quality is "
                    f"{DataQuality.INVALID.value}."
                ),
            )
        if not math.isfinite(age_s):
            return SafetyCheckResult(
                name="command_freshness",
                passed=False,
                fault_code=FaultCode.COMMAND_EXPIRED,
                reason="Computed command age is not finite.",
            )
        if age_s > self._config.command_freshness_max_age_s:
            return SafetyCheckResult(
                name="command_freshness",
                passed=False,
                fault_code=FaultCode.COMMAND_EXPIRED,
                reason=(
                    f"Command age {age_s:.3f}s exceeds "
                    f"command_freshness_max_age_s "
                    f"({self._config.command_freshness_max_age_s:.3f}s)."
                ),
            )
        if age_s < -self._config.max_future_skew_s:
            return SafetyCheckResult(
                name="command_freshness",
                passed=False,
                fault_code=FaultCode.COMMAND_EXPIRED,
                reason=(
                    f"Command sample_time is {-age_s:.3f}s in the future, "
                    f"exceeding max_future_skew_s "
                    f"({self._config.max_future_skew_s:.3f}s)."
                ),
            )
        return SafetyCheckResult(
            name="command_freshness",
            passed=True,
            reason=f"Command age {age_s:.3f}s is within freshness limits.",
        )

    def _check_idempotency(self, command: CellCommand) -> SafetyCheckResult:
        command_id = command.decision_id
        with self._lock:
            seen_internally = command_id in self._seen_command_ids
        if seen_internally:
            return SafetyCheckResult(
                name="idempotency",
                passed=False,
                fault_code=FaultCode.DUPLICATE_COMMAND,
                reason=f"Command {command_id!r} was already recorded as seen.",
            )
        if self._external_seen_command_ids is not None:
            try:
                seen_externally = command_id in self._external_seen_command_ids
            except Exception as exc:
                return SafetyCheckResult(
                    name="idempotency",
                    passed=False,
                    fault_code=FaultCode.DUPLICATE_COMMAND,
                    reason=(
                        f"Failed to check external seen_command_ids for "
                        f"{command_id!r}: {type(exc).__name__}: {exc}"
                    ),
                )
            if seen_externally:
                return SafetyCheckResult(
                    name="idempotency",
                    passed=False,
                    fault_code=FaultCode.DUPLICATE_COMMAND,
                    reason=f"Command {command_id!r} is present in seen_command_ids.",
                )
        if self._idempotency_checker is not None:
            try:
                is_dup = self._idempotency_checker(command_id)
            except Exception as exc:
                return SafetyCheckResult(
                    name="idempotency",
                    passed=False,
                    fault_code=FaultCode.DUPLICATE_COMMAND,
                    reason=(
                        f"idempotency_checker raised {type(exc).__name__} "
                        f"for {command_id!r}: {exc}"
                    ),
                )
            if type(is_dup) is not bool:
                return SafetyCheckResult(
                    name="idempotency",
                    passed=False,
                    fault_code=FaultCode.DUPLICATE_COMMAND,
                    reason=(
                        f"idempotency_checker must return strict bool; "
                        f"got {type(is_dup).__name__}."
                    ),
                )
            if is_dup is not False:
                return SafetyCheckResult(
                    name="idempotency",
                    passed=False,
                    fault_code=FaultCode.DUPLICATE_COMMAND,
                    reason=(
                        f"Command {command_id!r} rejected as duplicate by "
                        "idempotency_checker."
                    ),
                )
        return SafetyCheckResult(
            name="idempotency",
            passed=True,
            reason=f"Command {command_id!r} has not been seen before.",
        )

    def _check_robot_readiness(self, command: CellCommand) -> SafetyCheckResult:
        try:
            ready = self._robot.is_ready()
        except Exception as exc:
            return SafetyCheckResult(
                name="robot_readiness",
                passed=False,
                fault_code=FaultCode.ROBOT_NOT_READY,
                reason=f"robot.is_ready() raised {type(exc).__name__}: {exc}",
            )
        if type(ready) is not bool or ready is not True:
            return SafetyCheckResult(
                name="robot_readiness",
                passed=False,
                fault_code=FaultCode.ROBOT_NOT_READY,
                reason=f"Robot is not ready (is_ready() returned {ready!r}).",
            )
        if command.action == CommandAction.ROTATE_FIXTURE:
            try:
                at_clearance = self._robot.is_at_safe_clearance()
            except Exception as exc:
                return SafetyCheckResult(
                    name="robot_readiness",
                    passed=False,
                    fault_code=FaultCode.ROBOT_NOT_READY,
                    reason=(
                        f"robot.is_at_safe_clearance() raised "
                        f"{type(exc).__name__}: {exc}"
                    ),
                )
            if type(at_clearance) is not bool or at_clearance is not True:
                return SafetyCheckResult(
                    name="robot_readiness",
                    passed=False,
                    fault_code=FaultCode.ROBOT_NOT_READY,
                    reason=(
                        "Robot is not verified at safe clearance for "
                        f"{CommandAction.ROTATE_FIXTURE.value} "
                        f"(is_at_safe_clearance() returned {at_clearance!r})."
                    ),
                )
        return SafetyCheckResult(
            name="robot_readiness",
            passed=True,
            reason="Robot is ready"
            + (
                " and at safe clearance."
                if command.action == CommandAction.ROTATE_FIXTURE
                else "."
            ),
        )

    def _check_fixture_readiness_bounds(
        self,
        command: CellCommand,
    ) -> tuple[Optional[FixtureClampSnapshot], Optional[str], SafetyCheckResult]:
        try:
            raw_snapshot = self._fixture.get_snapshot()
        except Exception as exc:
            err = f"fixture.get_snapshot() raised {type(exc).__name__}: {exc}"
            return (
                None,
                err,
                SafetyCheckResult(
                    name="fixture_readiness_bounds",
                    passed=False,
                    fault_code=FaultCode.FIXTURE_NOT_LOCKED,
                    reason=err,
                ),
            )
        if not isinstance(raw_snapshot, FixtureClampSnapshot):
            err = (
                f"fixture.get_snapshot() returned invalid type "
                f"{type(raw_snapshot).__name__}."
            )
            return (
                None,
                err,
                SafetyCheckResult(
                    name="fixture_readiness_bounds",
                    passed=False,
                    fault_code=FaultCode.FIXTURE_NOT_LOCKED,
                    reason=err,
                ),
            )

        fixture_state = raw_snapshot.fixture.state
        if fixture_state in (FixtureState.ERROR, FixtureState.MOVING):
            return (
                raw_snapshot,
                None,
                SafetyCheckResult(
                    name="fixture_readiness_bounds",
                    passed=False,
                    fault_code=FaultCode.FIXTURE_NOT_LOCKED,
                    reason=f"Fixture is in non-ready state {fixture_state.value!r}.",
                ),
            )
        if (
            command.action == CommandAction.EXECUTE_WELD
            and fixture_state != FixtureState.LOCKED
        ):
            return (
                raw_snapshot,
                None,
                SafetyCheckResult(
                    name="fixture_readiness_bounds",
                    passed=False,
                    fault_code=FaultCode.FIXTURE_NOT_LOCKED,
                    reason=(
                        f"Fixture must be {FixtureState.LOCKED.value!r} for "
                        f"{CommandAction.EXECUTE_WELD.value}; got "
                        f"{fixture_state.value!r}."
                    ),
                ),
            )

        min_angle = self._config.fixture_angle_min_rad
        max_angle = self._config.fixture_angle_max_rad
        current_angle = raw_snapshot.fixture.angle_rad
        if not _is_finite_real(current_angle):
            return (
                raw_snapshot,
                None,
                SafetyCheckResult(
                    name="fixture_readiness_bounds",
                    passed=False,
                    fault_code=FaultCode.TRAJECTORY_OUT_OF_BOUNDS,
                    reason=(
                        f"Current fixture angle is not a finite number: "
                        f"{current_angle!r}."
                    ),
                ),
            )
        current_angle_f = float(current_angle)
        if current_angle_f < min_angle or current_angle_f > max_angle:
            return (
                raw_snapshot,
                None,
                SafetyCheckResult(
                    name="fixture_readiness_bounds",
                    passed=False,
                    fault_code=FaultCode.TRAJECTORY_OUT_OF_BOUNDS,
                    reason=(
                        f"Current fixture angle {current_angle_f} rad is outside "
                        f"[{min_angle}, {max_angle}] rad."
                    ),
                ),
            )

        if command.action == CommandAction.ROTATE_FIXTURE:
            target = command.target_fixture_angle_rad
            if target is None or not _is_finite_real(target):
                return (
                    raw_snapshot,
                    None,
                    SafetyCheckResult(
                        name="fixture_readiness_bounds",
                        passed=False,
                        fault_code=FaultCode.TRAJECTORY_OUT_OF_BOUNDS,
                        reason=(
                            "ROTATE_FIXTURE requires a finite non-bool "
                            f"target_fixture_angle_rad; got {target!r}."
                        ),
                    ),
                )
            target_f = float(target)
            if target_f < min_angle or target_f > max_angle:
                return (
                    raw_snapshot,
                    None,
                    SafetyCheckResult(
                        name="fixture_readiness_bounds",
                        passed=False,
                        fault_code=FaultCode.TRAJECTORY_OUT_OF_BOUNDS,
                        reason=(
                            f"target_fixture_angle_rad ({target_f} rad) is outside "
                            f"[{min_angle}, {max_angle}] rad."
                        ),
                    ),
                )

        return (
            raw_snapshot,
            None,
            SafetyCheckResult(
                name="fixture_readiness_bounds",
                passed=True,
                reason=(
                    f"Fixture state {fixture_state.value!r} and angle "
                    f"{current_angle_f:.4f} rad are within bounds."
                ),
            ),
        )

    def _check_clamp_interlocks(
        self,
        command: CellCommand,
        *,
        fixture_snapshot: Optional[FixtureClampSnapshot],
        fixture_read_error: Optional[str],
    ) -> SafetyCheckResult:
        require_clamps = (
            command.action == CommandAction.ROTATE_FIXTURE
            and self._config.require_clamps_locked_for_rotate
        ) or (
            command.action == CommandAction.EXECUTE_WELD
            and self._config.require_clamps_locked_for_weld
        )
        if not require_clamps:
            return SafetyCheckResult(
                name="clamp_interlocks",
                passed=True,
                reason=(
                    f"Clamp interlock check not required for action "
                    f"{command.action.value}."
                ),
            )

        if fixture_snapshot is None:
            return SafetyCheckResult(
                name="clamp_interlocks",
                passed=False,
                fault_code=FaultCode.CLAMP_INTERLOCK_OPEN,
                reason=(
                    "Clamp interlock snapshot unavailable: "
                    f"{fixture_read_error or 'fixture snapshot missing'}."
                ),
            )

        try:
            clamps_locked = self._fixture.are_clamps_locked()
        except Exception as exc:
            return SafetyCheckResult(
                name="clamp_interlocks",
                passed=False,
                fault_code=FaultCode.CLAMP_INTERLOCK_OPEN,
                reason=(
                    f"fixture.are_clamps_locked() raised "
                    f"{type(exc).__name__}: {exc}"
                ),
            )
        if type(clamps_locked) is not bool or clamps_locked is not True:
            return SafetyCheckResult(
                name="clamp_interlocks",
                passed=False,
                fault_code=FaultCode.CLAMP_INTERLOCK_OPEN,
                reason=(
                    "Workholding clamps report unlocked "
                    f"(are_clamps_locked() returned {clamps_locked!r})."
                ),
            )

        clamp_state = fixture_snapshot.clamps.state
        if clamp_state != ClampState.LOCKED:
            return SafetyCheckResult(
                name="clamp_interlocks",
                passed=False,
                fault_code=FaultCode.CLAMP_INTERLOCK_OPEN,
                reason=(
                    f"Aggregate clamp state is {clamp_state.value!r}; "
                    f"expected {ClampState.LOCKED.value!r}."
                ),
            )

        engaged = fixture_snapshot.clamps.engaged_count
        if engaged is None or isinstance(engaged, bool) or not isinstance(engaged, int):
            return SafetyCheckResult(
                name="clamp_interlocks",
                passed=False,
                fault_code=FaultCode.CLAMP_INTERLOCK_OPEN,
                reason=(
                    "clamps.engaged_count must be an integer matching "
                    f"expected_clamp_count ({self._config.expected_clamp_count}); "
                    f"got {engaged!r}."
                ),
            )
        if engaged > self._config.max_clamp_count:
            return SafetyCheckResult(
                name="clamp_interlocks",
                passed=False,
                fault_code=FaultCode.CLAMP_INTERLOCK_OPEN,
                reason=(
                    f"clamps.engaged_count ({engaged}) exceeds "
                    f"max_clamp_count ({self._config.max_clamp_count})."
                ),
            )
        if engaged != self._config.expected_clamp_count:
            return SafetyCheckResult(
                name="clamp_interlocks",
                passed=False,
                fault_code=FaultCode.CLAMP_INTERLOCK_OPEN,
                reason=(
                    f"clamps.engaged_count ({engaged}) does not match "
                    f"expected_clamp_count ({self._config.expected_clamp_count})."
                ),
            )

        clamp_states = fixture_snapshot.clamp_states
        if clamp_states:
            if len(clamp_states) != self._config.expected_clamp_count:
                return SafetyCheckResult(
                    name="clamp_interlocks",
                    passed=False,
                    fault_code=FaultCode.CLAMP_INTERLOCK_OPEN,
                    reason=(
                        f"clamp_states length ({len(clamp_states)}) does not match "
                        f"expected_clamp_count ({self._config.expected_clamp_count})."
                    ),
                )
            unlocked = [
                idx
                for idx, state in enumerate(clamp_states)
                if state != ClampState.LOCKED
            ]
            if unlocked:
                return SafetyCheckResult(
                    name="clamp_interlocks",
                    passed=False,
                    fault_code=FaultCode.CLAMP_INTERLOCK_OPEN,
                    reason=(
                        f"Clamp interlocks not locked at indices {unlocked}."
                    ),
                )

        return SafetyCheckResult(
            name="clamp_interlocks",
            passed=True,
            reason=(
                f"All {engaged}/{self._config.expected_clamp_count} clamps are locked."
            ),
        )

    def _check_plc_health(
        self,
    ) -> tuple[Optional[PLCSafetySnapshot], Optional[str], SafetyCheckResult]:
        try:
            raw_plc = self._plc.read_safety_state()
        except PLCSafetyReadError as exc:
            fault = (
                exc.fault_code
                if isinstance(exc.fault_code, FaultCode)
                and exc.fault_code != FaultCode.NONE
                else FaultCode.PLC_SAFETY_FAULT
            )
            err = f"PLC safety read failed: {exc.message}"
            return (
                None,
                err,
                SafetyCheckResult(
                    name="plc_health",
                    passed=False,
                    fault_code=fault,
                    reason=err,
                ),
            )
        except Exception as exc:
            err = f"plc.read_safety_state() raised {type(exc).__name__}: {exc}"
            return (
                None,
                err,
                SafetyCheckResult(
                    name="plc_health",
                    passed=False,
                    fault_code=FaultCode.PLC_SAFETY_FAULT,
                    reason=err,
                ),
            )

        if not isinstance(raw_plc, PLCSafetySnapshot):
            err = (
                f"plc.read_safety_state() returned invalid type "
                f"{type(raw_plc).__name__}."
            )
            return (
                None,
                err,
                SafetyCheckResult(
                    name="plc_health",
                    passed=False,
                    fault_code=FaultCode.PLC_SAFETY_FAULT,
                    reason=err,
                ),
            )

        is_healthy = raw_plc.is_healthy
        if type(is_healthy) is not bool or is_healthy is not True:
            reasons: list[str] = []
            if not raw_plc.safety.plc_ok:
                reasons.append("plc_ok=False")
            if raw_plc.safety.estop_active or not raw_plc.estop_ok:
                reasons.append("estop_active")
            if not raw_plc.guard_closed:
                reasons.append("guard_open")
            if not raw_plc.safety_relay_ok:
                reasons.append("safety_relay_fault")
            if not raw_plc.interlocks_ok:
                reasons.append("interlocks_open")
            if not raw_plc.plc_heartbeat_ok:
                reasons.append("plc_heartbeat_lost")
            if raw_plc.safety.faults:
                reasons.append(f"faults={list(raw_plc.safety.faults)}")
            if raw_plc.safety.fault_codes:
                reasons.append(
                    f"fault_codes={[code.value for code in raw_plc.safety.fault_codes]}"
                )
            detail = ", ".join(reasons) if reasons else "PLC reported unhealthy"
            return (
                raw_plc,
                None,
                SafetyCheckResult(
                    name="plc_health",
                    passed=False,
                    fault_code=FaultCode.PLC_SAFETY_FAULT,
                    reason=f"PLC safety state is unhealthy ({detail}).",
                ),
            )

        return (
            raw_plc,
            None,
            SafetyCheckResult(
                name="plc_health",
                passed=True,
                reason="PLC safety state reports healthy.",
            ),
        )

    @staticmethod
    def _check_estop_inactive(
        *,
        plc_snapshot: Optional[PLCSafetySnapshot],
        plc_read_error: Optional[str],
    ) -> SafetyCheckResult:
        if plc_snapshot is None:
            return SafetyCheckResult(
                name="estop_inactive",
                passed=False,
                fault_code=FaultCode.PLC_SAFETY_FAULT,
                reason=(
                    "Cannot verify E-stop state because PLC safety read failed: "
                    f"{plc_read_error or 'PLC snapshot unavailable'}."
                ),
            )
        if plc_snapshot.safety.estop_active or not plc_snapshot.estop_ok:
            return SafetyCheckResult(
                name="estop_inactive",
                passed=False,
                fault_code=FaultCode.ESTOP_ACTIVE,
                reason=(
                    f"Emergency stop is active "
                    f"(estop_active={plc_snapshot.safety.estop_active}, "
                    f"estop_ok={plc_snapshot.estop_ok})."
                ),
            )
        return SafetyCheckResult(
            name="estop_inactive",
            passed=True,
            reason="Emergency stop circuit is inactive and healthy.",
        )

    def _resolve_waypoints(
        self,
        trajectory_ref: str,
        explicit_waypoints: Optional[Sequence[TrajectoryWaypoint]],
    ) -> tuple[Optional[Sequence[TrajectoryWaypoint]], Optional[str]]:
        if explicit_waypoints is not None:
            return explicit_waypoints, None
        if self._trajectory_provider is not None:
            try:
                provided = self._trajectory_provider(trajectory_ref)
            except Exception as exc:
                return (
                    None,
                    f"trajectory_provider raised {type(exc).__name__} "
                    f"for {trajectory_ref!r}: {exc}",
                )
            if provided is not None:
                return provided, None
        if self._trajectory_lookup is not None:
            try:
                looked_up = self._trajectory_lookup.get(trajectory_ref)
            except Exception as exc:
                return (
                    None,
                    f"trajectory_lookup raised {type(exc).__name__} "
                    f"for {trajectory_ref!r}: {exc}",
                )
            if looked_up is not None:
                return looked_up, None
        return None, None

    def _resolve_trajectory_validation(
        self,
        trajectory_ref: str,
        explicit_validation: Optional[TrajectoryValidation],
    ) -> tuple[Optional[TrajectoryValidation], Optional[str]]:
        if explicit_validation is not None:
            return explicit_validation, None
        if self._validation_provider is not None:
            try:
                provided = self._validation_provider(trajectory_ref)
            except Exception as exc:
                return (
                    None,
                    f"validation_provider raised {type(exc).__name__} "
                    f"for {trajectory_ref!r}: {exc}",
                )
            if provided is not None:
                return provided, None
        if self._validation_lookup is not None:
            try:
                looked_up = self._validation_lookup.get(trajectory_ref)
            except Exception as exc:
                return (
                    None,
                    f"validation_lookup raised {type(exc).__name__} "
                    f"for {trajectory_ref!r}: {exc}",
                )
            if looked_up is not None:
                return looked_up, None
        return None, None

    def _validate_waypoint(
        self,
        idx: int,
        wp: Any,
        prev_time_s: Optional[float],
    ) -> tuple[Optional[float], Optional[str]]:
        if not isinstance(wp, TrajectoryWaypoint):
            return (
                None,
                f"waypoints[{idx}] must be a TrajectoryWaypoint; "
                f"got {type(wp).__name__}.",
            )

        raw_t = wp.time_from_start_s
        if not _is_finite_real(raw_t):
            return (
                None,
                f"waypoints[{idx}].time_from_start_s must be finite non-bool; "
                f"got {raw_t!r}.",
            )
        t_val = float(raw_t)
        if t_val < 0.0:
            return (
                None,
                f"waypoints[{idx}].time_from_start_s ({t_val}) must be >= 0.0.",
            )
        if prev_time_s is not None and t_val < prev_time_s:
            return (
                None,
                f"waypoints[{idx}].time_from_start_s ({t_val}) must be "
                f"monotonically non-decreasing (>= {prev_time_s}).",
            )

        joints = wp.joint_positions_rad
        if isinstance(joints, (str, bytes)) or not isinstance(joints, Sequence):
            return (
                None,
                f"waypoints[{idx}].joint_positions_rad must be a sequence.",
            )
        if len(joints) != len(self._joint_names):
            return (
                None,
                f"waypoints[{idx}].joint_positions_rad length ({len(joints)}) "
                f"must match joint count ({len(self._joint_names)}).",
            )
        for joint_name, raw_angle in zip(self._joint_names, joints):
            if not _is_finite_real(raw_angle):
                return (
                    None,
                    f"waypoints[{idx}].joint_positions_rad[{joint_name}] must be "
                    f"finite non-bool; got {raw_angle!r}.",
                )
            angle = float(raw_angle)
            low, high = self._joint_limits_rad[joint_name]
            if angle < low or angle > high:
                return (
                    None,
                    f"waypoints[{idx}].joint_positions_rad[{joint_name}]={angle} "
                    f"rad is outside [{low}, {high}] rad.",
                )

        tcp_pos = wp.tcp_position_m
        if (
            isinstance(tcp_pos, (str, bytes))
            or not isinstance(tcp_pos, Sequence)
            or len(tcp_pos) != 3
        ):
            return (
                None,
                f"waypoints[{idx}].tcp_position_m must be a length-3 sequence.",
            )
        if not all(_is_finite_real(coord) for coord in tcp_pos):
            return (
                None,
                f"waypoints[{idx}].tcp_position_m must contain finite non-bool "
                f"numbers; got {tcp_pos!r}.",
            )
        x, y, z = float(tcp_pos[0]), float(tcp_pos[1]), float(tcp_pos[2])
        if not self._config.workspace_box_m.contains(x, y, z):
            return (
                None,
                f"waypoints[{idx}].tcp_position_m ({x}, {y}, {z}) is outside "
                "workspace_box_m.",
            )
        if not self._config.workspace_cylinder.contains(x, y, z):
            return (
                None,
                f"waypoints[{idx}].tcp_position_m ({x}, {y}, {z}) is outside "
                "workspace_cylinder.",
            )

        ori = wp.tcp_orientation_xyzw
        if (
            isinstance(ori, (str, bytes))
            or not isinstance(ori, Sequence)
            or len(ori) != 4
        ):
            return (
                None,
                f"waypoints[{idx}].tcp_orientation_xyzw must be a length-4 sequence.",
            )
        if not all(_is_finite_real(comp) for comp in ori):
            return (
                None,
                f"waypoints[{idx}].tcp_orientation_xyzw must contain finite "
                f"non-bool numbers; got {ori!r}.",
            )
        norm = math.hypot(float(ori[0]), float(ori[1]), float(ori[2]), float(ori[3]))
        if not math.isfinite(norm) or abs(norm - 1.0) > QUATERNION_NORM_TOL:
            return (
                None,
                f"waypoints[{idx}].tcp_orientation_xyzw must be unit-norm within "
                f"{QUATERNION_NORM_TOL}; got norm={norm}.",
            )

        return t_val, None

    def _check_trajectory_bounds(
        self,
        command: CellCommand,
        *,
        waypoints: Optional[Sequence[TrajectoryWaypoint]],
        trajectory_validation: Optional[TrajectoryValidation],
    ) -> SafetyCheckResult:
        if command.action != CommandAction.EXECUTE_WELD:
            return SafetyCheckResult(
                name="trajectory_bounds",
                passed=True,
                reason=(
                    f"Trajectory bounds check N/A for action "
                    f"{command.action.value}."
                ),
            )

        ref = command.trajectory_ref
        if not isinstance(ref, str) or not ref.strip():
            return SafetyCheckResult(
                name="trajectory_bounds",
                passed=False,
                fault_code=FaultCode.TRAJECTORY_OUT_OF_BOUNDS,
                reason="EXECUTE_WELD command is missing a valid trajectory_ref.",
            )

        resolved_wps, wp_err = self._resolve_waypoints(ref, waypoints)
        if wp_err is not None:
            return SafetyCheckResult(
                name="trajectory_bounds",
                passed=False,
                fault_code=FaultCode.TRAJECTORY_OUT_OF_BOUNDS,
                reason=wp_err,
            )

        wp_count = 0
        if resolved_wps is None:
            if self._config.require_trajectory_for_weld:
                return SafetyCheckResult(
                    name="trajectory_bounds",
                    passed=False,
                    fault_code=FaultCode.TRAJECTORY_OUT_OF_BOUNDS,
                    reason=(
                        f"Trajectory waypoints required for {ref!r} but none "
                        "were provided."
                    ),
                )
        else:
            if isinstance(resolved_wps, (str, bytes)) or not isinstance(
                resolved_wps, Sequence
            ):
                return SafetyCheckResult(
                    name="trajectory_bounds",
                    passed=False,
                    fault_code=FaultCode.TRAJECTORY_OUT_OF_BOUNDS,
                    reason=(
                        "Trajectory waypoints must be a sequence of "
                        "TrajectoryWaypoint."
                    ),
                )
            if not resolved_wps:
                return SafetyCheckResult(
                    name="trajectory_bounds",
                    passed=False,
                    fault_code=FaultCode.TRAJECTORY_OUT_OF_BOUNDS,
                    reason=f"Trajectory {ref!r} contains no waypoints.",
                )
            prev_time_s: Optional[float] = None
            for idx, wp in enumerate(resolved_wps):
                prev_time_s, err = self._validate_waypoint(idx, wp, prev_time_s)
                if err is not None:
                    return SafetyCheckResult(
                        name="trajectory_bounds",
                        passed=False,
                        fault_code=FaultCode.TRAJECTORY_OUT_OF_BOUNDS,
                        reason=err,
                    )
            wp_count = len(resolved_wps)

        resolved_val, val_err = self._resolve_trajectory_validation(
            ref, trajectory_validation
        )
        if val_err is not None:
            return SafetyCheckResult(
                name="trajectory_bounds",
                passed=False,
                fault_code=FaultCode.TRAJECTORY_OUT_OF_BOUNDS,
                reason=val_err,
            )
        if resolved_val is not None:
            if not isinstance(resolved_val, TrajectoryValidation):
                return SafetyCheckResult(
                    name="trajectory_bounds",
                    passed=False,
                    fault_code=FaultCode.TRAJECTORY_OUT_OF_BOUNDS,
                    reason=(
                        "trajectory_validation must be a TrajectoryValidation "
                        f"instance; got {type(resolved_val).__name__}."
                    ),
                )
            failing_fields: list[str] = []
            for field_name in _VALIDATION_CHECK_FIELDS:
                status = getattr(resolved_val, field_name)
                if status != ValidationStatus.PASS:
                    status_label = (
                        status.value if isinstance(status, ValidationStatus) else repr(status)
                    )
                    failing_fields.append(f"{field_name}={status_label}")
            if failing_fields:
                return SafetyCheckResult(
                    name="trajectory_bounds",
                    passed=False,
                    fault_code=FaultCode.TRAJECTORY_OUT_OF_BOUNDS,
                    reason=(
                        f"Trajectory validation failed for {ref!r}: "
                        f"{', '.join(failing_fields)}."
                    ),
                )

        if wp_count == 0:
            return SafetyCheckResult(
                name="trajectory_bounds",
                passed=True,
                reason=(
                    f"Trajectory waypoints optional for {ref!r} and no "
                    "validation failures found."
                ),
            )
        return SafetyCheckResult(
            name="trajectory_bounds",
            passed=True,
            reason=(
                f"Validated {wp_count} waypoint(s) for trajectory {ref!r} "
                "within joint and workspace bounds."
            ),
        )

    def _check_ai_command_validation(self, command: CellCommand) -> SafetyCheckResult:
        if not self._config.reject_unvalidated_ai_commands:
            return SafetyCheckResult(
                name="ai_command_validation",
                passed=True,
                reason="AI command validation enforcement is disabled.",
            )

        meta = command.metadata
        if "unvalidated_ai" in meta:
            raw_unvalidated = meta["unvalidated_ai"]
            if type(raw_unvalidated) is not bool or raw_unvalidated is not False:
                return SafetyCheckResult(
                    name="ai_command_validation",
                    passed=False,
                    fault_code=FaultCode.SCHEMA_VALIDATION_ERROR,
                    reason=(
                        "metadata['unvalidated_ai'] must be strictly False; "
                        f"got {raw_unvalidated!r}."
                    ),
                )
        if "validated" in meta:
            raw_validated = meta["validated"]
            if type(raw_validated) is not bool or raw_validated is not True:
                return SafetyCheckResult(
                    name="ai_command_validation",
                    passed=False,
                    fault_code=FaultCode.SCHEMA_VALIDATION_ERROR,
                    reason=(
                        "metadata['validated'] must be strictly True; "
                        f"got {raw_validated!r}."
                    ),
                )
        if "ai_validated" in meta:
            raw_ai_validated = meta["ai_validated"]
            if type(raw_ai_validated) is not bool or raw_ai_validated is not True:
                return SafetyCheckResult(
                    name="ai_command_validation",
                    passed=False,
                    fault_code=FaultCode.SCHEMA_VALIDATION_ERROR,
                    reason=(
                        "metadata['ai_validated'] must be strictly True; "
                        f"got {raw_ai_validated!r}."
                    ),
                )
        if "validation_status" in meta:
            raw_status = meta["validation_status"]
            if (
                not isinstance(raw_status, str)
                or raw_status != ValidationStatus.PASS.value
            ):
                return SafetyCheckResult(
                    name="ai_command_validation",
                    passed=False,
                    fault_code=FaultCode.SCHEMA_VALIDATION_ERROR,
                    reason=(
                        f"metadata['validation_status'] must be "
                        f"{ValidationStatus.PASS.value!r}; got {raw_status!r}."
                    ),
                )
        if "ai_generated" in meta:
            raw_ai_gen = meta["ai_generated"]
            if type(raw_ai_gen) is not bool:
                return SafetyCheckResult(
                    name="ai_command_validation",
                    passed=False,
                    fault_code=FaultCode.SCHEMA_VALIDATION_ERROR,
                    reason=(
                        "metadata['ai_generated'] must be a strict bool; "
                        f"got {raw_ai_gen!r}."
                    ),
                )

        origin_val = meta.get("origin")
        is_ai = (
            meta.get("ai_generated") is True
            or (isinstance(origin_val, str) and origin_val.strip().lower() == "ai")
            or (
                isinstance(command.source, str)
                and command.source.strip().lower() in self._ai_sources_lower
            )
        )
        if is_ai:
            has_validated = (
                "validated" in meta
                and type(meta["validated"]) is bool
                and meta["validated"] is True
            )
            has_ai_validated = (
                "ai_validated" in meta
                and type(meta["ai_validated"]) is bool
                and meta["ai_validated"] is True
            )
            has_pass_status = (
                "validation_status" in meta
                and isinstance(meta["validation_status"], str)
                and meta["validation_status"] == ValidationStatus.PASS.value
            )
            if not (has_validated or has_ai_validated or has_pass_status):
                return SafetyCheckResult(
                    name="ai_command_validation",
                    passed=False,
                    fault_code=FaultCode.SCHEMA_VALIDATION_ERROR,
                    reason=(
                        f"AI-originated command (source={command.source!r}) "
                        "lacks explicit validation approval (validated=True, "
                        "ai_validated=True, or validation_status='PASS')."
                    ),
                )

        return SafetyCheckResult(
            name="ai_command_validation",
            passed=True,
            reason=(
                "AI-originated command passed validation metadata checks."
                if is_ai
                else "Command passed AI validation metadata checks."
            ),
        )

    def _check_sensor_quality(self, now_utc: datetime) -> SafetyCheckResult:
        try:
            report = self._sensors.get_overall_quality(now=now_utc)
        except Exception as exc:
            return SafetyCheckResult(
                name="sensor_quality",
                passed=False,
                fault_code=FaultCode.SENSOR_INVALID,
                reason=(
                    f"sensors.get_overall_quality() raised "
                    f"{type(exc).__name__}: {exc}"
                ),
            )
        if not isinstance(report, DataQualityReport):
            return SafetyCheckResult(
                name="sensor_quality",
                passed=False,
                fault_code=FaultCode.SENSOR_INVALID,
                reason=(
                    "sensors.get_overall_quality() returned invalid type "
                    f"{type(report).__name__}."
                ),
            )

        reason_suffix = (
            f" ({'; '.join(report.reasons)})" if report.reasons else ""
        )
        if report.quality == DataQuality.INVALID:
            return SafetyCheckResult(
                name="sensor_quality",
                passed=False,
                fault_code=FaultCode.SENSOR_INVALID,
                reason=f"Overall sensor quality is {DataQuality.INVALID.value}{reason_suffix}.",
            )
        if report.is_stale:
            return SafetyCheckResult(
                name="sensor_quality",
                passed=False,
                fault_code=FaultCode.SENSOR_STALE,
                reason=f"Overall sensor data is stale{reason_suffix}.",
            )
        if report.sequence_gap_detected and self._config.fail_on_sequence_gap:
            return SafetyCheckResult(
                name="sensor_quality",
                passed=False,
                fault_code=FaultCode.SEQUENCE_GAP,
                reason=f"Sensor sequence gap detected{reason_suffix}.",
            )
        if (
            report.quality == DataQuality.DEGRADED
            and not self._config.allow_degraded_sensors
        ):
            return SafetyCheckResult(
                name="sensor_quality",
                passed=False,
                fault_code=FaultCode.SENSOR_INVALID,
                reason=(
                    f"Overall sensor quality is {DataQuality.DEGRADED.value} "
                    f"and degraded sensors are disallowed{reason_suffix}."
                ),
            )
        return SafetyCheckResult(
            name="sensor_quality",
            passed=True,
            reason=f"Overall sensor quality is {report.quality.value}{reason_suffix}.",
        )


__all__ = [
    "DEFAULT_AI_SOURCES",
    "DEFAULT_SAFETY_FAULT_PRECEDENCE",
    "WorkspaceBox",
    "WorkspaceCylinder",
    "SafetyCheckResult",
    "SafetyGateVerdict",
    "SafetyGateConfig",
    "VerdictListener",
    "IdempotencyChecker",
    "TrajectoryProvider",
    "TrajectoryValidationProvider",
    "SafetyGate",
]
