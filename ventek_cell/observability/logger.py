"""Structured JSONL audit logger for Team 2 cell orchestration.

Every record is written as a single newline-terminated JSON object conforming
to the immutable :class:`ventek_cell.schemas.contracts.AuditEvent` contract
(frozen v0.1 field set, UTC millisecond timestamp with ``Z`` suffix).

Supported audit event types:

- ``state_transition`` -- accepted/rejected FSM transitions
- ``safety_gate_verdict`` -- allowed/rejected SafetyGate pre-flight verdicts
- ``fault_event`` -- fault triggers, watchdog trips, and explicit fault logs

The default output path resolves to
``<repo_root>/data/logs/ventek_cell/cell_events.jsonl`` (matching
``cell_config.yaml`` ``observability`` settings). Observability must never
crack the safety-critical control path: all listener registration helpers rely
on the already-isolated FSM / SafetyGate / Watchdog listener dispatch.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Optional, Union

from ventek_cell.core.safety_gate import SafetyGate, SafetyGateVerdict
from ventek_cell.core.state_machine import CellStateMachine, StateTransitionRecord
from ventek_cell.core.watchdog import Watchdog, WatchdogReport
from ventek_cell.schemas import (
    AuditEvent,
    CellState,
    DataQuality,
    FaultCode,
)

EVENT_TYPE_STATE_TRANSITION: Final[str] = "state_transition"
EVENT_TYPE_SAFETY_GATE_VERDICT: Final[str] = "safety_gate_verdict"
EVENT_TYPE_FAULT: Final[str] = "fault_event"

DEFAULT_LOG_DIRECTORY: Final[str] = "data/logs/ventek_cell"
DEFAULT_LOG_FILENAME: Final[str] = "cell_events.jsonl"
DEFAULT_FRAME_ID: Final[str] = "robot_base"

PathLike = Union[str, Path]
ClockFn = Callable[[], datetime]
StateProvider = Callable[[], CellState]


class AuditLoggerError(Exception):
    """Raised when an audit log file cannot be read or written safely."""


def _default_clock() -> datetime:
    """Return the current timezone-aware UTC datetime."""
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


def _coerce_path(value: Any, *, name: str = "path") -> Path:
    if isinstance(value, Path):
        return value
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"{name} must not be blank.")
        return Path(value)
    raise TypeError(f"{name} must be a str, Path, or None; got {type(value).__name__}.")


def default_log_path(*, repo_root: Optional[PathLike] = None) -> Path:
    """Return the default ``cell_events.jsonl`` path under ``data/logs``.

    This helper does not create any directory or file.
    """
    if repo_root is None:
        root = Path(__file__).resolve().parents[2]
    else:
        root = _coerce_path(repo_root, name="repo_root")
        if not str(repo_root).strip():
            raise ValueError("repo_root must not be blank.")
    return root / DEFAULT_LOG_DIRECTORY / DEFAULT_LOG_FILENAME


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


class AuditLogger:
    """Thread-safe append-only JSONL writer for Team 2 audit events."""

    def __init__(
        self,
        path: Optional[PathLike] = None,
        *,
        clock: Optional[ClockFn] = None,
        state_provider: Optional[StateProvider] = None,
        frame_id: str = DEFAULT_FRAME_ID,
        repo_root: Optional[PathLike] = None,
    ) -> None:
        if path is None:
            resolved = default_log_path(repo_root=repo_root)
        else:
            resolved = _coerce_path(path)
        if resolved.exists() and resolved.is_dir():
            raise ValueError(f"Audit log path {str(resolved)!r} is a directory.")
        if clock is not None and not callable(clock):
            raise TypeError("clock must be callable or None.")
        if state_provider is not None and not callable(state_provider):
            raise TypeError("state_provider must be callable or None.")

        self._path: Path = resolved
        self._frame_id: str = _require_non_empty_str(frame_id, name="frame_id")
        self._clock: ClockFn = _default_clock if clock is None else clock
        self._state_provider: Optional[StateProvider] = state_provider
        self._lock: threading.RLock = threading.RLock()

        # Validate the clock eagerly (caller may hand us a naive clock).
        _normalize_utc(self._clock(), context="clock()")

        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise AuditLoggerError(
                f"Failed to create audit log directory "
                f"{str(self._path.parent)!r}: {exc}"
            ) from exc
        if self._path.exists() and self._path.is_dir():
            raise ValueError(f"Audit log path {str(self._path)!r} is a directory.")

        self._next_event_number: int = self._count_existing_events() + 1

    @classmethod
    def from_cell_config(
        cls,
        config: Mapping[str, Any],
        *,
        repo_root: Optional[PathLike] = None,
        path: Optional[PathLike] = None,
        clock: Optional[ClockFn] = None,
        state_provider: Optional[StateProvider] = None,
        frame_id: Optional[str] = None,
    ) -> AuditLogger:
        """Build an :class:`AuditLogger` from a parsed ``cell_config.yaml`` mapping."""
        if not isinstance(config, Mapping):
            raise TypeError(
                f"config must be a mapping; got {type(config).__name__}."
            )
        log_directory = DEFAULT_LOG_DIRECTORY
        filename = DEFAULT_LOG_FILENAME
        observability = _require_mapping_section(config, "observability")
        if observability is not None:
            if "log_directory" in observability:
                log_directory = _require_non_empty_str(
                    observability["log_directory"],
                    name="observability.log_directory",
                )
            if "jsonl_filename" in observability:
                filename = _require_non_empty_str(
                    observability["jsonl_filename"],
                    name="observability.jsonl_filename",
                )
        resolved_frame = DEFAULT_FRAME_ID
        frames = _require_mapping_section(config, "frames")
        if frames is not None and "default_state_frame" in frames:
            resolved_frame = _require_non_empty_str(
                frames["default_state_frame"],
                name="frames.default_state_frame",
            )
        if frame_id is not None:
            resolved_frame = _require_non_empty_str(frame_id, name="frame_id")

        if path is None:
            root = (
                Path(__file__).resolve().parents[2]
                if repo_root is None
                else _coerce_path(repo_root, name="repo_root")
            )
            resolved_path = root / log_directory / filename
        else:
            resolved_path = _coerce_path(path)

        return cls(
            resolved_path,
            clock=clock,
            state_provider=state_provider,
            frame_id=resolved_frame,
        )

    @property
    def path(self) -> Path:
        """Return the resolved JSONL audit log path."""
        return self._path

    @property
    def frame_id(self) -> str:
        """Return the default frame id stamped on events without one."""
        return self._frame_id

    @property
    def event_count(self) -> int:
        """Return the number of audit events written to the file so far."""
        with self._lock:
            return self._next_event_number - 1

    def set_state_provider(self, provider: StateProvider) -> None:
        """Configure a callable returning the current :class:`CellState`."""
        if not callable(provider):
            raise TypeError("provider must be callable.")
        with self._lock:
            self._state_provider = provider

    def _count_existing_events(self) -> int:
        if not self._path.exists():
            return 0
        try:
            with self._path.open("r", encoding="utf-8") as handle:
                return sum(1 for line in handle if line.strip())
        except OSError as exc:
            raise AuditLoggerError(
                f"Failed to read existing audit log {str(self._path)!r}: {exc}"
            ) from exc

    def log_event(
        self,
        *,
        event_type: str,
        cell_state: CellState,
        message: str,
        fault_code: FaultCode = FaultCode.NONE,
        decision_id: Optional[str] = None,
        data_quality: DataQuality = DataQuality.OK,
        frame_id: Optional[str] = None,
        timestamp: Optional[datetime] = None,
    ) -> AuditEvent:
        """Validate, append, and return a single :class:`AuditEvent` record."""
        clean_event_type = _require_non_empty_str(event_type, name="event_type")
        if not isinstance(cell_state, CellState):
            raise TypeError(
                f"cell_state must be a CellState; got {type(cell_state).__name__}."
            )
        if not isinstance(fault_code, FaultCode):
            raise TypeError(
                f"fault_code must be a FaultCode; got {type(fault_code).__name__}."
            )
        if not isinstance(data_quality, DataQuality):
            raise TypeError(
                f"data_quality must be a DataQuality; got {type(data_quality).__name__}."
            )
        if not isinstance(message, str):
            raise TypeError(f"message must be a str; got {type(message).__name__}.")
        if decision_id is not None:
            decision_id = _require_non_empty_str(decision_id, name="decision_id")
        resolved_frame = (
            self._frame_id
            if frame_id is None
            else _require_non_empty_str(frame_id, name="frame_id")
        )
        if timestamp is None:
            resolved_timestamp = _normalize_utc(self._clock(), context="clock()")
        else:
            resolved_timestamp = _normalize_utc(timestamp, context="timestamp")

        with self._lock:
            event_number = self._next_event_number
            event = AuditEvent(
                event_id=f"evt_{event_number:06d}",
                timestamp=resolved_timestamp,
                event_type=clean_event_type,
                cell_state=cell_state,
                fault_code=fault_code,
                decision_id=decision_id,
                frame_id=resolved_frame,
                message=message,
                data_quality=data_quality,
            )
            line = event.model_dump_json()
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8", newline="\n") as handle:
                    handle.write(line + "\n")
                    handle.flush()
            except OSError as exc:
                raise AuditLoggerError(
                    f"Failed to append audit event to {str(self._path)!r}: {exc}"
                ) from exc
            self._next_event_number = event_number + 1
            return event

    def log_transition(self, record: StateTransitionRecord) -> AuditEvent:
        """Persist an accepted or rejected FSM state transition record."""
        if not isinstance(record, StateTransitionRecord):
            raise TypeError(
                f"record must be a StateTransitionRecord; "
                f"got {type(record).__name__}."
            )
        status = "accepted" if record.accepted else "rejected"
        message = (
            f"Transition {status}: {record.from_state.value} -> "
            f"{record.to_state.value}: {record.reason}"
        )
        if record.command_id is not None:
            message += f" [command={record.command_id}]"
        if record.operator_id is not None:
            message += f" [operator={record.operator_id}]"
        return self.log_event(
            event_type=EVENT_TYPE_STATE_TRANSITION,
            cell_state=record.to_state if record.accepted else record.from_state,
            fault_code=record.fault_code,
            decision_id=record.command_id,
            message=message,
            data_quality=DataQuality.OK,
            timestamp=record.timestamp,
        )

    def log_verdict(
        self,
        verdict: SafetyGateVerdict,
        *,
        cell_state: Optional[CellState] = None,
        frame_id: Optional[str] = None,
    ) -> AuditEvent:
        """Persist a SafetyGate verdict with failed-check details in the message."""
        if not isinstance(verdict, SafetyGateVerdict):
            raise TypeError(
                f"verdict must be a SafetyGateVerdict; got {type(verdict).__name__}."
            )
        resolved_state = self._resolve_verdict_state(cell_state)
        total = len(verdict.checks)
        passed = sum(1 for check in verdict.checks if check.passed)
        failed = [check for check in verdict.checks if not check.passed]
        if verdict.allowed:
            message = (
                f"Safety gate allowed {verdict.action.value} for "
                f"{verdict.command_id} ({passed}/{total} checks passed): "
                f"{verdict.reason}"
            )
        else:
            failed_summary = "; ".join(
                f"{check.name}: {check.reason}" for check in failed
            )
            message = (
                f"Safety gate rejected {verdict.action.value} for "
                f"{verdict.command_id} with {verdict.fault_code.value} "
                f"({passed}/{total} checks passed): {verdict.reason}"
            )
            if failed_summary:
                message += f" | failed checks: {failed_summary}"
        return self.log_event(
            event_type=EVENT_TYPE_SAFETY_GATE_VERDICT,
            cell_state=resolved_state,
            fault_code=verdict.fault_code,
            decision_id=verdict.command_id,
            message=message,
            data_quality=DataQuality.OK,
            frame_id=frame_id,
            timestamp=verdict.timestamp,
        )

    def _resolve_verdict_state(self, cell_state: Optional[CellState]) -> CellState:
        if cell_state is not None:
            if not isinstance(cell_state, CellState):
                raise TypeError(
                    f"cell_state must be a CellState or None; "
                    f"got {type(cell_state).__name__}."
                )
            return cell_state
        provider = self._state_provider
        if provider is None:
            raise ValueError(
                "cell_state is required when no state_provider is configured "
                "(pass cell_state or call set_state_provider())."
            )
        resolved = provider()
        if not isinstance(resolved, CellState):
            raise TypeError(
                f"state_provider() must return a CellState; "
                f"got {type(resolved).__name__}."
            )
        return resolved

    def log_watchdog_report(self, report: WatchdogReport) -> Optional[AuditEvent]:
        """Persist a newly triggered watchdog fault; ignore healthy/duplicate polls.

        Returns the written :class:`AuditEvent`, or ``None`` when the report was
        healthy or represented a duplicate (``triggered_fault=False``) fault
        observation that must not spam the audit log.
        """
        if not isinstance(report, WatchdogReport):
            raise TypeError(
                f"report must be a WatchdogReport; got {type(report).__name__}."
            )
        if report.healthy or not report.triggered_fault:
            return None
        failed_checks = [check for check in report.checks if not check.healthy]
        message = (
            f"Watchdog fault {report.fault_code.value}: {report.reason}"
        )
        if failed_checks:
            details = "; ".join(
                f"{check.name}: {check.reason}" for check in failed_checks
            )
            message += f" | failed checks: {details}"
        return self.log_event(
            event_type=EVENT_TYPE_FAULT,
            cell_state=report.cell_state_after,
            fault_code=report.fault_code,
            decision_id=None,
            message=message,
            data_quality=DataQuality.OK,
            timestamp=report.timestamp,
        )

    def log_fault(
        self,
        fault_code: FaultCode,
        reason: str,
        *,
        cell_state: CellState = CellState.FAULT,
        decision_id: Optional[str] = None,
        data_quality: DataQuality = DataQuality.OK,
        timestamp: Optional[datetime] = None,
        frame_id: Optional[str] = None,
    ) -> AuditEvent:
        """Persist an explicit fault event (never ``FaultCode.NONE``)."""
        if not isinstance(fault_code, FaultCode):
            raise TypeError(
                f"fault_code must be a FaultCode; got {type(fault_code).__name__}."
            )
        if fault_code == FaultCode.NONE:
            raise ValueError("fault_code must not be FaultCode.NONE for a fault event.")
        clean_reason = _require_non_empty_str(reason, name="reason")
        return self.log_event(
            event_type=EVENT_TYPE_FAULT,
            cell_state=cell_state,
            fault_code=fault_code,
            decision_id=decision_id,
            message=clean_reason,
            data_quality=data_quality,
            frame_id=frame_id,
            timestamp=timestamp,
        )

    # -- Listener wiring helpers ------------------------------------------------

    def _on_transition(self, record: StateTransitionRecord) -> None:
        """Void FSM transition listener delegating to :meth:`log_transition`."""
        self.log_transition(record)

    def _on_verdict(self, verdict: SafetyGateVerdict) -> None:
        """Void SafetyGate verdict listener delegating to :meth:`log_verdict`."""
        self.log_verdict(verdict)

    def _on_watchdog_report(self, report: WatchdogReport) -> None:
        """Void Watchdog report listener delegating to :meth:`log_watchdog_report`."""
        self.log_watchdog_report(report)

    def attach_state_machine(self, state_machine: CellStateMachine) -> None:
        """Register :meth:`log_transition` as an FSM transition listener."""
        if not isinstance(state_machine, CellStateMachine):
            raise TypeError(
                f"state_machine must be a CellStateMachine; "
                f"got {type(state_machine).__name__}."
            )
        state_machine.add_listener(self._on_transition)

    def detach_state_machine(self, state_machine: CellStateMachine) -> None:
        """Unregister :meth:`log_transition` from the FSM."""
        if not isinstance(state_machine, CellStateMachine):
            raise TypeError(
                f"state_machine must be a CellStateMachine; "
                f"got {type(state_machine).__name__}."
            )
        state_machine.remove_listener(self._on_transition)

    def attach_safety_gate(
        self,
        safety_gate: SafetyGate,
        *,
        state_machine: Optional[CellStateMachine] = None,
    ) -> None:
        """Register :meth:`log_verdict` as a SafetyGate verdict listener."""
        if not isinstance(safety_gate, SafetyGate):
            raise TypeError(
                f"safety_gate must be a SafetyGate; "
                f"got {type(safety_gate).__name__}."
            )
        if state_machine is not None:
            if not isinstance(state_machine, CellStateMachine):
                raise TypeError(
                    f"state_machine must be a CellStateMachine or None; "
                    f"got {type(state_machine).__name__}."
                )
            if self._state_provider is None:
                self.set_state_provider(lambda: state_machine.state)
        if self._state_provider is None:
            raise ValueError(
                "state_provider must be configured before attaching a safety gate "
                "(or pass state_machine=...)."
            )
        safety_gate.add_listener(self._on_verdict)

    def detach_safety_gate(self, safety_gate: SafetyGate) -> None:
        """Unregister :meth:`log_verdict` from the SafetyGate."""
        if not isinstance(safety_gate, SafetyGate):
            raise TypeError(
                f"safety_gate must be a SafetyGate; "
                f"got {type(safety_gate).__name__}."
            )
        safety_gate.remove_listener(self._on_verdict)

    def attach_watchdog(self, watchdog: Watchdog) -> None:
        """Register :meth:`log_watchdog_report` as a Watchdog report listener."""
        if not isinstance(watchdog, Watchdog):
            raise TypeError(
                f"watchdog must be a Watchdog; got {type(watchdog).__name__}."
            )
        watchdog.add_listener(self._on_watchdog_report)

    def detach_watchdog(self, watchdog: Watchdog) -> None:
        """Unregister :meth:`log_watchdog_report` from the Watchdog."""
        if not isinstance(watchdog, Watchdog):
            raise TypeError(
                f"watchdog must be a Watchdog; got {type(watchdog).__name__}."
            )
        watchdog.remove_listener(self._on_watchdog_report)

    def read_events(self) -> list[AuditEvent]:
        """Read and validate every event currently stored in this logger's file."""
        return read_audit_events(self._path)


def read_audit_events(path: PathLike) -> list[AuditEvent]:
    """Parse and validate a JSONL audit log into :class:`AuditEvent` records."""
    resolved = _coerce_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Audit log file not found: {str(resolved)!r}.")
    if resolved.is_dir():
        raise ValueError(f"Audit log path {str(resolved)!r} is a directory.")
    events: list[AuditEvent] = []
    try:
        with resolved.open("r", encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    events.append(AuditEvent.model_validate_json(stripped))
                except (json.JSONDecodeError, ValueError) as exc:
                    raise AuditLoggerError(
                        f"Invalid audit event at line {lineno} in "
                        f"{str(resolved)!r}: {exc}"
                    ) from exc
    except OSError as exc:
        raise AuditLoggerError(
            f"Failed to read audit log {str(resolved)!r}: {exc}"
        ) from exc
    return events


__all__ = [
    "EVENT_TYPE_STATE_TRANSITION",
    "EVENT_TYPE_SAFETY_GATE_VERDICT",
    "EVENT_TYPE_FAULT",
    "DEFAULT_LOG_DIRECTORY",
    "DEFAULT_LOG_FILENAME",
    "DEFAULT_FRAME_ID",
    "AuditLoggerError",
    "default_log_path",
    "AuditLogger",
    "read_audit_events",
]
