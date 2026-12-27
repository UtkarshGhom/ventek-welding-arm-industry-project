"""Heartbeat, PLC safety, and sensor freshness watchdog for Team 2 cell orchestration.

Runs three independent, non-short-circuiting safety monitors outside all internal
and coordinator locks:

1. ``heartbeat`` — verifies expected and recorded supervisory/subsystem heartbeats.
2. ``plc_safety`` — polls read-only :class:`PLCSafetyAdapter` with monotonic latency timing.
3. ``sensor_freshness`` — inspects :class:`SensorAggregator` overall and expected sensor quality.

On any failure the watchdog immediately transitions the cell FSM to ``FAULT`` (or
escalates via ``enter_fault`` / ``trigger_fault`` when a new unlatched fault code
appears) while suppressing duplicate ``FAULT -> FAULT`` spam. It **never** calls
``clear_fault``, ``acknowledge_fault``, or ``transition_to(SAFE_IDLE)``.

Lock ordering invariant:
    When locking multiple objects, acquire ``watchdog._trip_lock`` before
    ``coordinator._lock`` before ``state_machine._lock``. ``watchdog._lock``
    is a leaf lock used only to guard heartbeat/baseline/listener/thread
    bookkeeping and is never held while invoking adapters, FSM transitions,
    or report listeners.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType
from typing import Any, Final, Optional, Union

import yaml  # type: ignore[import-untyped]
from pydantic import StrictBool, field_validator, model_validator

from ventek_cell.adapters.base import (
    PLCSafetyAdapter,
    PLCSafetyReadError,
    PLCSafetySnapshot,
    SensorAdapterError,
    SensorAggregator,
)
from ventek_cell.core.coordinator import CellCoordinator
from ventek_cell.core.state_machine import CellStateMachine
from ventek_cell.schemas.contracts import (
    ContractBase,
    DataQualityReport,
    NonEmptyStr,
    NonNegFloat,
    PosFloat,
    UtcDatetime,
)
from ventek_cell.schemas.enums import CellState, DataQuality, FaultCode

_logger = logging.getLogger(__name__)

DEFAULT_WATCHDOG_FAULT_PRECEDENCE: Final[tuple[FaultCode, ...]] = (
    FaultCode.ESTOP_ACTIVE,
    FaultCode.COLLISION_DETECTED,
    FaultCode.PLC_SAFETY_FAULT,
    FaultCode.COMMAND_TIMEOUT,
    FaultCode.HEARTBEAT_LOST,
    FaultCode.SENSOR_INVALID,
    FaultCode.SENSOR_STALE,
    FaultCode.SEQUENCE_GAP,
    FaultCode.UNKNOWN_FAULT,
)

_FAULT_RANK: Final[dict[FaultCode, int]] = {
    code: idx for idx, code in enumerate(DEFAULT_WATCHDOG_FAULT_PRECEDENCE)
}


class WatchdogCheckResult(ContractBase):
    """Outcome of a single watchdog monitor evaluation."""

    name: NonEmptyStr
    healthy: StrictBool
    fault_code: FaultCode = FaultCode.NONE
    reason: NonEmptyStr
    detail_source: Optional[NonEmptyStr] = None

    @model_validator(mode="after")
    def _check_fault_consistency(self) -> WatchdogCheckResult:
        if self.healthy and self.fault_code != FaultCode.NONE:
            raise ValueError(
                f"healthy check {self.name!r} must have fault_code=NONE, "
                f"got {self.fault_code.value}."
            )
        if not self.healthy and self.fault_code == FaultCode.NONE:
            raise ValueError(
                f"unhealthy check {self.name!r} must specify a fault_code other than NONE."
            )
        return self


class WatchdogReport(ContractBase):
    """Aggregated report emitted after each watchdog poll cycle."""

    timestamp: UtcDatetime
    healthy: StrictBool
    fault_code: FaultCode = FaultCode.NONE
    reason: NonEmptyStr
    checks: tuple[WatchdogCheckResult, ...]
    cell_state_after: CellState
    triggered_fault: StrictBool = False

    @model_validator(mode="after")
    def _check_report_consistency(self) -> WatchdogReport:
        if self.healthy and self.fault_code != FaultCode.NONE:
            raise ValueError(
                f"healthy WatchdogReport must have fault_code=NONE, "
                f"got {self.fault_code.value}."
            )
        if not self.healthy and self.fault_code == FaultCode.NONE:
            raise ValueError(
                "unhealthy WatchdogReport must specify a fault_code other than NONE."
            )
        if self.healthy and self.triggered_fault:
            raise ValueError(
                "triggered_fault cannot be True when WatchdogReport.healthy is True."
            )
        return self


def _validate_unique_str_tuple(
    values: Iterable[str],
    field_name: str,
) -> tuple[str, ...]:
    if isinstance(values, (str, bytes, Mapping)):
        raise ValueError(f"{field_name} must be a sequence of non-empty strings.")
    result: list[str] = []
    seen: set[str] = set()
    for item in values:
        clean = _require_non_empty_str(item, field_name)
        if clean in seen:
            raise ValueError(f"{field_name} must not contain duplicate entry {clean!r}.")
        seen.add(clean)
        result.append(clean)
    return tuple(result)


class WatchdogConfig(ContractBase):
    """Immutable configuration for :class:`Watchdog`."""

    heartbeat_timeout_s: PosFloat = 1.0
    plc_timeout_s: PosFloat = 0.5
    sensor_stale_timeout_s: PosFloat = 0.5
    poll_interval_s: PosFloat = 0.05
    max_future_skew_s: NonNegFloat = 0.0
    expected_heartbeat_sources: tuple[NonEmptyStr, ...] = ()
    expected_sensor_ids: tuple[NonEmptyStr, ...] = ()
    require_sensors_registered: StrictBool = True
    fail_on_degraded_sensor: StrictBool = False
    fail_on_sequence_gap: StrictBool = True

    @field_validator("expected_heartbeat_sources", mode="after")
    @classmethod
    def _check_unique_heartbeat_sources(
        cls,
        value: tuple[str, ...],
    ) -> tuple[str, ...]:
        return _validate_unique_str_tuple(value, "expected_heartbeat_sources")

    @field_validator("expected_sensor_ids", mode="after")
    @classmethod
    def _check_unique_sensor_ids(
        cls,
        value: tuple[str, ...],
    ) -> tuple[str, ...]:
        return _validate_unique_str_tuple(value, "expected_sensor_ids")

    @classmethod
    def from_cell_config(cls, config: Mapping[str, Any]) -> WatchdogConfig:
        """Build a :class:`WatchdogConfig` from a parsed ``cell_config.yaml`` mapping."""
        if not isinstance(config, Mapping):
            raise TypeError(
                f"config must be a Mapping, got {type(config).__name__}."
            )
        timeouts_raw = config.get("timeouts_s", {})
        if not isinstance(timeouts_raw, Mapping):
            raise ValueError("config['timeouts_s'] must be a mapping when provided.")

        kwargs: dict[str, Any] = {}
        for key in (
            "heartbeat_timeout_s",
            "plc_timeout_s",
            "sensor_stale_timeout_s",
        ):
            if key in timeouts_raw:
                kwargs[key] = timeouts_raw[key]
        return cls(**kwargs)

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> WatchdogConfig:
        """Load a :class:`WatchdogConfig` from a YAML configuration file."""
        if not isinstance(path, (str, Path)):
            raise TypeError(f"path must be a str or Path, got {type(path).__name__}.")
        yaml_path = Path(path)
        with yaml_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        if not isinstance(data, Mapping):
            raise ValueError(
                f"YAML configuration at {yaml_path} must deserialize to a mapping."
            )
        return cls.from_cell_config(data)


WatchdogListener = Callable[[WatchdogReport], None]


def _default_clock() -> datetime:
    return datetime.now(timezone.utc)


def _require_non_empty_str(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a non-empty string.")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must be a non-empty string.")
    return stripped


def _validate_positive_float(value: object, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or float(value) <= 0.0
    ):
        raise ValueError(
            f"{field_name} must be a finite float > 0.0 (bool not allowed)."
        )
    return float(value)


def _validate_non_negative_float(value: object, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or float(value) < 0.0
    ):
        raise ValueError(
            f"{field_name} must be a finite float >= 0.0 (bool not allowed)."
        )
    return float(value)


def _normalize_utc(value: object, field_name: str = "timestamp") -> datetime:
    if not isinstance(value, datetime):
        raise ValueError(
            f"{field_name} must be a timezone-aware datetime, got {type(value).__name__}."
        )
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(
            f"{field_name} must be a timezone-aware datetime, got naive."
        )
    return value.astimezone(timezone.utc)


def _fault_precedence_key(code: FaultCode) -> int:
    return _FAULT_RANK.get(code, len(DEFAULT_WATCHDOG_FAULT_PRECEDENCE))


def _select_primary_fault(checks: Sequence[WatchdogCheckResult]) -> FaultCode:
    unhealthy_codes = [c.fault_code for c in checks if not c.healthy]
    if not unhealthy_codes:
        return FaultCode.NONE
    return min(unhealthy_codes, key=_fault_precedence_key)


class Watchdog:
    """Thread-safe watchdog monitoring heartbeats, PLC safety, and sensor freshness."""

    def __init__(
        self,
        *,
        coordinator: Optional[CellCoordinator] = None,
        state_machine: Optional[CellStateMachine] = None,
        plc: Optional[PLCSafetyAdapter] = None,
        sensors: Optional[SensorAggregator] = None,
        config: Optional[WatchdogConfig] = None,
        heartbeat_timeout_s: Optional[float] = None,
        plc_timeout_s: Optional[float] = None,
        sensor_stale_timeout_s: Optional[float] = None,
        poll_interval_s: Optional[float] = None,
        expected_heartbeat_sources: Optional[Sequence[str]] = None,
        clock: Optional[Callable[[], datetime]] = None,
        monotonic_clock: Optional[Callable[[], float]] = None,
        on_report: Optional[WatchdogListener] = None,
    ) -> None:
        if coordinator is None and state_machine is None:
            raise ValueError(
                "At least one of 'coordinator' or 'state_machine' must be provided."
            )
        if coordinator is not None and not isinstance(coordinator, CellCoordinator):
            raise TypeError(
                f"coordinator must be a CellCoordinator or None, "
                f"got {type(coordinator).__name__}."
            )
        if state_machine is not None and not isinstance(state_machine, CellStateMachine):
            raise TypeError(
                f"state_machine must be a CellStateMachine or None, "
                f"got {type(state_machine).__name__}."
            )
        if (
            coordinator is not None
            and state_machine is not None
            and coordinator.state_machine is not state_machine
        ):
            raise ValueError(
                "coordinator.state_machine must be the exact same instance as state_machine."
            )
        if config is not None and not isinstance(config, WatchdogConfig):
            raise TypeError(
                f"config must be a WatchdogConfig or None, got {type(config).__name__}."
            )
        if clock is not None and not callable(clock):
            raise TypeError("clock must be callable or None.")
        if monotonic_clock is not None and not callable(monotonic_clock):
            raise TypeError("monotonic_clock must be callable or None.")
        if on_report is not None and not callable(on_report):
            raise TypeError("on_report must be callable or None.")

        base_config = config if config is not None else WatchdogConfig()
        resolved_heartbeat_timeout_s = (
            base_config.heartbeat_timeout_s
            if heartbeat_timeout_s is None
            else _validate_positive_float(heartbeat_timeout_s, "heartbeat_timeout_s")
        )
        resolved_plc_timeout_s = (
            base_config.plc_timeout_s
            if plc_timeout_s is None
            else _validate_positive_float(plc_timeout_s, "plc_timeout_s")
        )
        resolved_sensor_stale_timeout_s = (
            base_config.sensor_stale_timeout_s
            if sensor_stale_timeout_s is None
            else _validate_positive_float(
                sensor_stale_timeout_s, "sensor_stale_timeout_s"
            )
        )
        resolved_poll_interval_s = (
            base_config.poll_interval_s
            if poll_interval_s is None
            else _validate_positive_float(poll_interval_s, "poll_interval_s")
        )
        resolved_expected_hb = (
            base_config.expected_heartbeat_sources
            if expected_heartbeat_sources is None
            else _validate_unique_str_tuple(
                expected_heartbeat_sources, "expected_heartbeat_sources"
            )
        )

        self._config: WatchdogConfig = WatchdogConfig(
            heartbeat_timeout_s=resolved_heartbeat_timeout_s,
            plc_timeout_s=resolved_plc_timeout_s,
            sensor_stale_timeout_s=resolved_sensor_stale_timeout_s,
            poll_interval_s=resolved_poll_interval_s,
            max_future_skew_s=base_config.max_future_skew_s,
            expected_heartbeat_sources=resolved_expected_hb,
            expected_sensor_ids=base_config.expected_sensor_ids,
            require_sensors_registered=base_config.require_sensors_registered,
            fail_on_degraded_sensor=base_config.fail_on_degraded_sensor,
            fail_on_sequence_gap=base_config.fail_on_sequence_gap,
        )

        self._coordinator: Optional[CellCoordinator] = coordinator
        self._state_machine: CellStateMachine = (
            state_machine
            if state_machine is not None
            else coordinator.state_machine  # type: ignore[union-attr]
        )
        self._plc: Optional[PLCSafetyAdapter] = plc
        self._sensors: Optional[SensorAggregator] = sensors
        self._clock: Callable[[], datetime] = (
            _default_clock if clock is None else clock
        )
        self._monotonic_clock: Callable[[], float] = (
            time.monotonic if monotonic_clock is None else monotonic_clock
        )
        self._on_report: Optional[WatchdogListener] = on_report

        self._lock: threading.RLock = threading.RLock()
        self._trip_lock: threading.Lock = threading.Lock()
        self._heartbeats: dict[str, datetime] = {}
        self._armed_at: datetime = _normalize_utc(self._clock(), "clock()")
        self._listeners: list[WatchdogListener] = []
        self._last_report: Optional[WatchdogReport] = None
        self._stop_event: threading.Event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def config(self) -> WatchdogConfig:
        """Return the resolved immutable :class:`WatchdogConfig`."""
        return self._config

    @property
    def is_running(self) -> bool:
        """Return ``True`` while the background polling thread is alive."""
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    @property
    def last_report(self) -> Optional[WatchdogReport]:
        """Return the most recently emitted :class:`WatchdogReport`, if any."""
        with self._lock:
            return self._last_report

    def record_heartbeat(
        self,
        source: str,
        timestamp: Optional[datetime] = None,
    ) -> None:
        """Record a heartbeat for ``source``. Never clears ``FAULT``."""
        clean_source = _require_non_empty_str(source, "source")
        ts = (
            _normalize_utc(self._clock(), "clock()")
            if timestamp is None
            else _normalize_utc(timestamp, "timestamp")
        )
        with self._lock:
            self._heartbeats[clean_source] = ts

    def reset_heartbeat_baseline(self, now: Optional[datetime] = None) -> None:
        """Update the missing-heartbeat grace baseline. Never clears ``FAULT``."""
        ts = (
            _normalize_utc(self._clock(), "clock()")
            if now is None
            else _normalize_utc(now, "now")
        )
        with self._lock:
            self._armed_at = ts

    def add_listener(self, listener: WatchdogListener) -> None:
        """Register a report listener (duplicate registrations are ignored)."""
        if not callable(listener):
            raise TypeError("listener must be callable.")
        with self._lock:
            if listener not in self._listeners:
                self._listeners.append(listener)

    def remove_listener(self, listener: WatchdogListener) -> None:
        """Unregister a report listener (absent listeners are ignored)."""
        with self._lock:
            try:
                self._listeners.remove(listener)
            except ValueError:
                pass

    def poll_once(self, now: Optional[datetime] = None) -> WatchdogReport:
        """Execute all three monitors once, trip/escalate ``FAULT`` if needed, and notify."""
        now_utc = (
            _normalize_utc(self._clock(), "clock()")
            if now is None
            else _normalize_utc(now, "now")
        )

        # Non-short-circuiting monitor evaluations outside all locks.
        heartbeat_check = self._check_heartbeat(now_utc)
        plc_check = self._check_plc_safety()
        sensor_check = self._check_sensor_freshness(now_utc)
        checks = (heartbeat_check, plc_check, sensor_check)

        unhealthy = [check for check in checks if not check.healthy]
        if not unhealthy:
            report = WatchdogReport(
                timestamp=now_utc,
                healthy=True,
                fault_code=FaultCode.NONE,
                reason="All watchdog checks passed.",
                checks=checks,
                cell_state_after=self._state_machine.state,
                triggered_fault=False,
            )
        else:
            primary_fault = _select_primary_fault(unhealthy)
            reason = "; ".join(f"{check.name}: {check.reason}" for check in unhealthy)
            triggered, state_after = self._trip_fault_if_needed(primary_fault, reason)
            report = WatchdogReport(
                timestamp=now_utc,
                healthy=False,
                fault_code=primary_fault,
                reason=reason,
                checks=checks,
                cell_state_after=state_after,
                triggered_fault=triggered,
            )

        self._publish_report(report)
        return report

    def start(self) -> None:
        """Start the background watchdog daemon thread (idempotent)."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            thread = threading.Thread(
                target=self._run_loop,
                name="ventek-watchdog",
                daemon=True,
            )
            self._thread = thread
            thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        """Signal the background polling thread to stop and join it (idempotent)."""
        timeout = _validate_non_negative_float(timeout_s, "timeout_s")
        with self._lock:
            self._stop_event.set()
            thread = self._thread
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=timeout)
        with self._lock:
            if self._thread is thread and (thread is None or not thread.is_alive()):
                self._thread = None

    def __enter__(self) -> Watchdog:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        self.stop()

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.poll_once()
            except Exception as exc:
                _logger.exception("Watchdog poll_once() failed unexpectedly.")
                self._handle_loop_exception(exc)
            if self._stop_event.wait(self._config.poll_interval_s):
                break

    def _handle_loop_exception(self, exc: Exception) -> None:
        reason = f"Watchdog internal error: {exc}"
        try:
            now_utc = _normalize_utc(self._clock(), "clock()")
        except Exception:
            now_utc = _default_clock()

        triggered = False
        try:
            triggered, state_after = self._trip_fault_if_needed(
                FaultCode.UNKNOWN_FAULT,
                reason,
            )
        except Exception:
            _logger.exception("Watchdog failed to trip UNKNOWN_FAULT after loop error.")
            try:
                state_after = self._state_machine.state
            except Exception:
                state_after = CellState.FAULT

        report = WatchdogReport(
            timestamp=now_utc,
            healthy=False,
            fault_code=FaultCode.UNKNOWN_FAULT,
            reason=reason,
            checks=(),
            cell_state_after=state_after,
            triggered_fault=triggered,
        )
        self._publish_report(report)

    def _trip_fault_if_needed(
        self,
        fault_code: FaultCode,
        reason: str,
    ) -> tuple[bool, CellState]:
        """Trip or escalate ``FAULT`` without flooding duplicate ``FAULT -> FAULT`` records."""
        with self._trip_lock:
            current_state = self._state_machine.state
            should_trip = (
                current_state != CellState.FAULT
                or fault_code not in self._state_machine.latched_faults
            )
            if should_trip:
                if self._coordinator is not None:
                    self._coordinator.trigger_fault(fault_code, reason)
                else:
                    self._state_machine.enter_fault(fault_code, reason=reason)
            return should_trip, self._state_machine.state

    def _publish_report(self, report: WatchdogReport) -> None:
        with self._lock:
            self._last_report = report
            listeners: list[WatchdogListener] = []
            if self._on_report is not None:
                listeners.append(self._on_report)
            for listener in self._listeners:
                if listener not in listeners:
                    listeners.append(listener)

        for listener in listeners:
            try:
                listener(report)
            except Exception:
                _logger.exception(
                    "Watchdog report listener %r failed for fault_code=%s.",
                    listener,
                    report.fault_code.value,
                )

    def _check_heartbeat(self, now_utc: datetime) -> WatchdogCheckResult:
        with self._lock:
            armed_at = self._armed_at
            heartbeats = dict(self._heartbeats)
            expected = self._config.expected_heartbeat_sources

        if not expected and not heartbeats:
            return WatchdogCheckResult(
                name="heartbeat",
                healthy=True,
                reason="No heartbeat sources expected or recorded.",
            )

        timeout_s = self._config.heartbeat_timeout_s
        max_future_skew_s = self._config.max_future_skew_s
        failures: list[tuple[str, str]] = []

        for source in expected:
            if source not in heartbeats:
                elapsed_s = (now_utc - armed_at).total_seconds()
                if elapsed_s > timeout_s:
                    failures.append(
                        (
                            source,
                            f"Missing heartbeat from {source!r} "
                            f"(elapsed={elapsed_s:.3f}s > {timeout_s:.3f}s since baseline).",
                        )
                    )

        for source in sorted(heartbeats):
            last_ts = heartbeats[source]
            age_s = (now_utc - last_ts).total_seconds()
            if age_s > timeout_s:
                failures.append(
                    (
                        source,
                        f"Heartbeat stale for {source!r} "
                        f"(age={age_s:.3f}s > {timeout_s:.3f}s).",
                    )
                )
            elif -age_s > max_future_skew_s:
                skew_s = -age_s
                failures.append(
                    (
                        source,
                        f"Heartbeat timestamp in the future for {source!r} "
                        f"(skew={skew_s:.3f}s > {max_future_skew_s:.3f}s).",
                    )
                )

        if failures:
            return WatchdogCheckResult(
                name="heartbeat",
                healthy=False,
                fault_code=FaultCode.HEARTBEAT_LOST,
                reason="; ".join(msg for _, msg in failures),
                detail_source=failures[0][0],
            )

        checked_count = len(set(expected) | set(heartbeats))
        return WatchdogCheckResult(
            name="heartbeat",
            healthy=True,
            reason=f"Heartbeat checks passed ({checked_count} source(s) monitored).",
        )

    def _check_plc_safety(self) -> WatchdogCheckResult:
        if self._plc is None:
            return WatchdogCheckResult(
                name="plc_safety",
                healthy=True,
                reason="No PLC safety adapter configured.",
            )

        try:
            start_mono = float(self._monotonic_clock())
            snapshot = self._plc.read_safety_state()
            end_mono = float(self._monotonic_clock())
        except PLCSafetyReadError as exc:
            code = (
                exc.fault_code
                if isinstance(exc.fault_code, FaultCode)
                and exc.fault_code != FaultCode.NONE
                else FaultCode.PLC_SAFETY_FAULT
            )
            detail = exc.message or str(exc) or "PLC safety read error."
            return WatchdogCheckResult(
                name="plc_safety",
                healthy=False,
                fault_code=code,
                reason=f"PLC safety read failed: {detail}",
                detail_source="plc_safety",
            )
        except Exception as exc:
            return WatchdogCheckResult(
                name="plc_safety",
                healthy=False,
                fault_code=FaultCode.PLC_SAFETY_FAULT,
                reason=f"Unexpected PLC safety read error: {exc}",
                detail_source="plc_safety",
            )

        if not isinstance(snapshot, PLCSafetySnapshot):
            return WatchdogCheckResult(
                name="plc_safety",
                healthy=False,
                fault_code=FaultCode.PLC_SAFETY_FAULT,
                reason=(
                    f"PLC safety adapter returned invalid snapshot type: "
                    f"{type(snapshot).__name__}."
                ),
                detail_source="plc_safety",
            )

        elapsed_s = end_mono - start_mono
        if not math.isfinite(elapsed_s):
            return WatchdogCheckResult(
                name="plc_safety",
                healthy=False,
                fault_code=FaultCode.PLC_SAFETY_FAULT,
                reason="Monotonic clock returned a non-finite PLC read duration.",
                detail_source="plc_safety",
            )

        timeout_s = self._config.plc_timeout_s
        timed_out = elapsed_s > timeout_s
        timeout_note = (
            f" (read elapsed={elapsed_s:.3f}s > {timeout_s:.3f}s)"
            if timed_out
            else ""
        )

        if snapshot.safety.estop_active or not snapshot.estop_ok:
            fault_details = "; ".join(snapshot.safety.faults)
            suffix = f": {fault_details}" if fault_details else ""
            return WatchdogCheckResult(
                name="plc_safety",
                healthy=False,
                fault_code=FaultCode.ESTOP_ACTIVE,
                reason=f"PLC E-stop active{suffix}{timeout_note}.",
                detail_source="plc_safety",
            )

        if not snapshot.is_healthy:
            details: list[str] = list(snapshot.safety.faults)
            if not snapshot.guard_closed:
                details.append("guard_closed=False")
            if not snapshot.safety_relay_ok:
                details.append("safety_relay_ok=False")
            if not snapshot.interlocks_ok:
                details.append("interlocks_ok=False")
            if not snapshot.plc_heartbeat_ok:
                details.append("plc_heartbeat_ok=False")
            if not snapshot.safety.plc_ok:
                details.append("plc_ok=False")
            for fc in snapshot.safety.fault_codes:
                if fc != FaultCode.NONE:
                    details.append(fc.value)
            summary = "; ".join(dict.fromkeys(details)) or "PLC reported unhealthy state"
            return WatchdogCheckResult(
                name="plc_safety",
                healthy=False,
                fault_code=FaultCode.PLC_SAFETY_FAULT,
                reason=f"PLC safety unhealthy: {summary}{timeout_note}.",
                detail_source="plc_safety",
            )

        if timed_out:
            return WatchdogCheckResult(
                name="plc_safety",
                healthy=False,
                fault_code=FaultCode.COMMAND_TIMEOUT,
                reason=(
                    f"PLC safety read exceeded timeout "
                    f"(elapsed={elapsed_s:.3f}s > {timeout_s:.3f}s)."
                ),
                detail_source="plc_safety",
            )

        return WatchdogCheckResult(
            name="plc_safety",
            healthy=True,
            reason=f"PLC safety healthy (elapsed={elapsed_s:.3f}s).",
            detail_source="plc_safety",
        )

    def _classify_quality_report(
        self,
        report: DataQualityReport,
        *,
        label: str,
    ) -> Optional[tuple[FaultCode, str]]:
        reason_text = "; ".join(report.reasons)
        suffix = f": {reason_text}" if reason_text else ""

        if report.quality == DataQuality.INVALID:
            return (
                FaultCode.SENSOR_INVALID,
                f"{label} data quality is INVALID{suffix}.",
            )
        if report.is_stale:
            return (
                FaultCode.SENSOR_STALE,
                f"{label} data is stale{suffix}.",
            )
        if (
            report.age_s is not None
            and report.age_s > self._config.sensor_stale_timeout_s
        ):
            return (
                FaultCode.SENSOR_STALE,
                f"{label} data exceeded stale timeout "
                f"(age={report.age_s:.3f}s > {self._config.sensor_stale_timeout_s:.3f}s).",
            )
        if report.sequence_gap_detected and self._config.fail_on_sequence_gap:
            return (
                FaultCode.SEQUENCE_GAP,
                f"{label} sequence gap detected{suffix}.",
            )
        if (
            report.quality == DataQuality.DEGRADED
            and self._config.fail_on_degraded_sensor
        ):
            return (
                FaultCode.SENSOR_INVALID,
                f"{label} data quality is DEGRADED{suffix}.",
            )
        return None

    def _check_sensor_freshness(self, now_utc: datetime) -> WatchdogCheckResult:
        if self._sensors is None:
            return WatchdogCheckResult(
                name="sensor_freshness",
                healthy=True,
                reason="No sensor aggregator configured.",
            )

        try:
            registered_ids = tuple(self._sensors.list_sensor_ids())
            overall = self._sensors.get_overall_quality(now=now_utc)
        except SensorAdapterError as exc:
            code = (
                exc.fault_code
                if isinstance(exc.fault_code, FaultCode)
                and exc.fault_code != FaultCode.NONE
                else FaultCode.SENSOR_INVALID
            )
            detail = exc.message or str(exc) or "Sensor adapter error."
            return WatchdogCheckResult(
                name="sensor_freshness",
                healthy=False,
                fault_code=code,
                reason=f"Sensor freshness check failed: {detail}",
                detail_source="sensors",
            )
        except Exception as exc:
            return WatchdogCheckResult(
                name="sensor_freshness",
                healthy=False,
                fault_code=FaultCode.SENSOR_INVALID,
                reason=f"Unexpected sensor adapter error: {exc}",
                detail_source="sensors",
            )

        if not isinstance(overall, DataQualityReport):
            return WatchdogCheckResult(
                name="sensor_freshness",
                healthy=False,
                fault_code=FaultCode.SENSOR_INVALID,
                reason=(
                    f"Sensor aggregator returned invalid overall quality type: "
                    f"{type(overall).__name__}."
                ),
                detail_source="sensors",
            )

        if (
            not self._config.require_sensors_registered
            and not registered_ids
            and not self._config.expected_sensor_ids
            and overall.reasons == ("No sensor frames recorded.",)
        ):
            return WatchdogCheckResult(
                name="sensor_freshness",
                healthy=True,
                reason="No sensors registered or required.",
            )

        findings: list[tuple[FaultCode, str, Optional[str]]] = []
        registered_set = set(registered_ids)

        for sensor_id in self._config.expected_sensor_ids:
            if sensor_id not in registered_set:
                findings.append(
                    (
                        FaultCode.SENSOR_INVALID,
                        f"Expected sensor {sensor_id!r} is not registered.",
                        sensor_id,
                    )
                )
            try:
                sensor_report = self._sensors.get_data_quality(sensor_id, now=now_utc)
            except SensorAdapterError as exc:
                code = (
                    exc.fault_code
                    if isinstance(exc.fault_code, FaultCode)
                    and exc.fault_code != FaultCode.NONE
                    else FaultCode.SENSOR_INVALID
                )
                detail = exc.message or str(exc) or "Sensor adapter error."
                findings.append(
                    (
                        code,
                        f"Sensor {sensor_id!r} quality read failed: {detail}",
                        sensor_id,
                    )
                )
                continue
            except Exception as exc:
                findings.append(
                    (
                        FaultCode.SENSOR_INVALID,
                        f"Unexpected error reading sensor {sensor_id!r}: {exc}",
                        sensor_id,
                    )
                )
                continue

            if not isinstance(sensor_report, DataQualityReport):
                findings.append(
                    (
                        FaultCode.SENSOR_INVALID,
                        f"Sensor {sensor_id!r} returned invalid quality type: "
                        f"{type(sensor_report).__name__}.",
                        sensor_id,
                    )
                )
                continue

            classification = self._classify_quality_report(
                sensor_report,
                label=f"Sensor {sensor_id!r}",
            )
            if classification is not None:
                findings.append((classification[0], classification[1], sensor_id))

        overall_classification = self._classify_quality_report(
            overall,
            label="Overall sensor",
        )
        if overall_classification is not None:
            findings.append(
                (overall_classification[0], overall_classification[1], "sensors")
            )

        if findings:
            best_code = min(
                (code for code, _, _ in findings),
                key=_fault_precedence_key,
            )
            best_source = next(
                src for code, _, src in findings if code == best_code
            )
            combined_reason = "; ".join(
                dict.fromkeys(msg for _, msg, _ in findings)
            )
            return WatchdogCheckResult(
                name="sensor_freshness",
                healthy=False,
                fault_code=best_code,
                reason=combined_reason,
                detail_source=best_source,
            )

        return WatchdogCheckResult(
            name="sensor_freshness",
            healthy=True,
            reason=f"Sensor freshness checks passed ({len(registered_ids)} registered).",
        )


__all__ = [
    "DEFAULT_WATCHDOG_FAULT_PRECEDENCE",
    "WatchdogCheckResult",
    "WatchdogReport",
    "WatchdogConfig",
    "WatchdogListener",
    "Watchdog",
]
