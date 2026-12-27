"""Deterministic thread-safe 9-state finite state machine for Team 2 cell orchestration."""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Final, Optional

from pydantic import StrictBool

from ventek_cell.schemas.contracts import ContractBase, NonEmptyStr, UtcDatetime
from ventek_cell.schemas.enums import CellState, FaultCode

_logger = logging.getLogger(__name__)

# Complete 9x9 transition table (strictly no self-transitions).
ALLOWED_TRANSITIONS: Final[Mapping[CellState, frozenset[CellState]]] = MappingProxyType(
    {
        CellState.INITIALIZING: frozenset({CellState.SAFE_IDLE, CellState.FAULT}),
        CellState.SAFE_IDLE: frozenset({CellState.READY, CellState.FAULT}),
        CellState.READY: frozenset(
            {
                CellState.SAFE_IDLE,
                CellState.SCANNING,
                CellState.ROTATING_FIXTURE,
                CellState.EXECUTING,
                CellState.PAUSED,
                CellState.FAULT,
            }
        ),
        CellState.SCANNING: frozenset(
            {
                CellState.READY,
                CellState.COMPLETE,
                CellState.PAUSED,
                CellState.SAFE_IDLE,
                CellState.FAULT,
            }
        ),
        CellState.ROTATING_FIXTURE: frozenset(
            {
                CellState.READY,
                CellState.COMPLETE,
                CellState.PAUSED,
                CellState.SAFE_IDLE,
                CellState.FAULT,
            }
        ),
        CellState.EXECUTING: frozenset(
            {
                CellState.COMPLETE,
                CellState.PAUSED,
                CellState.SAFE_IDLE,
                CellState.FAULT,
            }
        ),
        CellState.COMPLETE: frozenset({CellState.SAFE_IDLE, CellState.FAULT}),
        CellState.PAUSED: frozenset(
            {
                CellState.READY,
                CellState.SCANNING,
                CellState.ROTATING_FIXTURE,
                CellState.EXECUTING,
                CellState.SAFE_IDLE,
                CellState.FAULT,
            }
        ),
        CellState.FAULT: frozenset({CellState.SAFE_IDLE}),
    }
)

LATCHING_FAULT_CODES: Final[frozenset[FaultCode]] = frozenset(
    {
        FaultCode.ESTOP_ACTIVE,
        FaultCode.COLLISION_DETECTED,
        FaultCode.PLC_SAFETY_FAULT,
    }
)

PAUSABLE_STATES: Final[frozenset[CellState]] = frozenset(
    {
        CellState.READY,
        CellState.SCANNING,
        CellState.ROTATING_FIXTURE,
        CellState.EXECUTING,
    }
)


class StateTransitionRecord(ContractBase):
    """Immutable audit record capturing an accepted or rejected FSM transition."""

    from_state: CellState
    to_state: CellState
    timestamp: UtcDatetime
    reason: NonEmptyStr
    fault_code: FaultCode = FaultCode.NONE
    command_id: Optional[NonEmptyStr] = None
    operator_id: Optional[NonEmptyStr] = None
    accepted: StrictBool = True

    @property
    def decision_id(self) -> Optional[str]:
        """Alias for ``command_id`` matching v0.1 supervisory contract terminology."""
        return self.command_id


TransitionListener = Callable[[StateTransitionRecord], None]


class StateMachineError(Exception):
    """Base exception for deterministic cell state machine violations."""

    def __init__(
        self,
        message: str,
        fault_code: FaultCode = FaultCode.ILLEGAL_TRANSITION,
    ) -> None:
        super().__init__(message)
        self.message: str = message
        self.fault_code: FaultCode = fault_code


class InvalidTransitionError(StateMachineError):
    """Raised when a requested state transition violates the FSM rules."""

    def __init__(
        self,
        from_state: CellState,
        to_state: CellState,
        reason: str,
        *,
        fault_code: FaultCode = FaultCode.ILLEGAL_TRANSITION,
        command_id: Optional[str] = None,
    ) -> None:
        self.from_state: CellState = from_state
        self.to_state: CellState = to_state
        self.reason: str = reason
        self.command_id: Optional[str] = command_id
        message = (
            f"Invalid transition {from_state.value} -> {to_state.value}: {reason}"
        )
        super().__init__(message, fault_code=fault_code)


class FaultRecoveryError(InvalidTransitionError):
    """Raised when attempting an unauthorized, premature, or replayed fault recovery."""


class ResumeCheckError(InvalidTransitionError):
    """Raised when resuming from PAUSED without passing required safety checks."""


def _default_clock() -> datetime:
    return datetime.now(timezone.utc)


def _require_cell_state(value: object, name: str) -> CellState:
    if not isinstance(value, CellState):
        raise ValueError(f"{name} must be a CellState, got {type(value).__name__}.")
    return value


def _require_fault_code(value: object, name: str = "fault_code") -> FaultCode:
    if not isinstance(value, FaultCode):
        raise ValueError(f"{name} must be a FaultCode, got {type(value).__name__}.")
    return value


def _require_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a non-empty string.")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{name} must be a non-empty string.")
    return stripped


def _require_optional_non_empty_str(value: object, name: str) -> Optional[str]:
    if value is None:
        return None
    return _require_non_empty_str(value, name)


def _normalize_utc_timestamp(value: object) -> datetime:
    if not isinstance(value, datetime):
        raise ValueError(
            f"clock must return a timezone-aware datetime, got {type(value).__name__}."
        )
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("clock must return a timezone-aware datetime, got naive.")
    return value.astimezone(timezone.utc)


class CellStateMachine:
    """Thread-safe deterministic FSM controlling the Ventek welding cell lifecycle."""

    def __init__(
        self,
        initial_state: CellState = CellState.INITIALIZING,
        *,
        max_history: int = 1000,
        clock: Optional[Callable[[], datetime]] = None,
    ) -> None:
        """Initialize the FSM.

        Note: Initializing directly with ``initial_state=CellState.FAULT`` is
        accepted and starts with ``active_fault=FaultCode.NONE`` until a fault
        code is recorded via ``enter_fault()`` (manual ack + safety check +
        fresh command are still required to exit ``FAULT``).
        """
        self._state: CellState = _require_cell_state(initial_state, "initial_state")
        if isinstance(max_history, bool) or not isinstance(max_history, int) or max_history < 1:
            raise ValueError("max_history must be an integer >= 1 (not bool).")
        if clock is not None and not callable(clock):
            raise ValueError("clock must be callable or None.")

        self._max_history: int = max_history
        self._clock: Callable[[], datetime] = _default_clock if clock is None else clock
        self._lock: threading.RLock = threading.RLock()

        self._active_fault: FaultCode = FaultCode.NONE
        self._latched_faults: list[FaultCode] = []
        self._paused_from_state: Optional[CellState] = None
        self._fault_acknowledged: bool = False
        self._fault_ack_operator: Optional[str] = None
        self._fault_ack_command_id: Optional[str] = None
        self._fault_trigger_command_id: Optional[str] = None
        # Intentionally unbounded for the lifetime of the FSM instance so historical
        # fault-triggering and consumed recovery command IDs can never be replayed.
        self._blocked_recovery_command_ids: set[str] = set()

        self._history: deque[StateTransitionRecord] = deque(maxlen=max_history)
        self._listeners: list[TransitionListener] = []

    @property
    def state(self) -> CellState:
        """Current cell FSM state."""
        with self._lock:
            return self._state

    @property
    def active_fault(self) -> FaultCode:
        """Primary latched fault code while in FAULT, or FaultCode.NONE otherwise."""
        with self._lock:
            return self._active_fault

    @property
    def latched_faults(self) -> tuple[FaultCode, ...]:
        """All distinct fault codes recorded since entering the current FAULT latch."""
        with self._lock:
            return tuple(self._latched_faults)

    @property
    def paused_from_state(self) -> Optional[CellState]:
        """Pausable state captured when entering PAUSED, or None if not paused."""
        with self._lock:
            return self._paused_from_state

    @property
    def fault_acknowledged(self) -> bool:
        """Whether the active fault has received a valid manual acknowledgement."""
        with self._lock:
            return self._fault_acknowledged

    @property
    def last_transition(self) -> Optional[StateTransitionRecord]:
        """Most recent recorded transition (accepted or rejected), or None."""
        with self._lock:
            return self._history[-1] if self._history else None

    @property
    def history(self) -> tuple[StateTransitionRecord, ...]:
        """Immutable snapshot of bounded transition history (oldest to newest)."""
        with self._lock:
            return tuple(self._history)

    def is_transition_allowed(
        self,
        target_state: CellState,
        from_state: Optional[CellState] = None,
    ) -> bool:
        """Return whether ``from_state -> target_state`` is in the allowed matrix."""
        target = _require_cell_state(target_state, "target_state")
        if from_state is not None:
            source = _require_cell_state(from_state, "from_state")
            return target in ALLOWED_TRANSITIONS[source]
        with self._lock:
            return target in ALLOWED_TRANSITIONS[self._state]

    def add_listener(self, listener: TransitionListener) -> None:
        """Register a transition listener (duplicate registrations are ignored).

        Listeners are snapshotted under ``self._lock`` and invoked *outside*
        ``self._lock`` so listeners may safely inspect FSM properties without
        deadlocking on the internal lock. However, callers holding an outer lock
        (for example, ``CellCoordinator._lock``) while invoking FSM transition
        methods must still avoid lock-order inversions inside listeners.
        """
        if not callable(listener):
            raise ValueError("listener must be callable.")
        with self._lock:
            if listener not in self._listeners:
                self._listeners.append(listener)

    def remove_listener(self, listener: TransitionListener) -> None:
        """Unregister a transition listener (absent listeners are ignored)."""
        with self._lock:
            try:
                self._listeners.remove(listener)
            except ValueError:
                pass

    def _append_record_locked(
        self,
        *,
        from_state: CellState,
        to_state: CellState,
        timestamp: datetime,
        reason: str,
        fault_code: FaultCode = FaultCode.NONE,
        command_id: Optional[str] = None,
        operator_id: Optional[str] = None,
        accepted: bool = True,
    ) -> tuple[StateTransitionRecord, tuple[TransitionListener, ...]]:
        record = StateTransitionRecord(
            from_state=from_state,
            to_state=to_state,
            timestamp=timestamp,
            reason=reason,
            fault_code=fault_code,
            command_id=command_id,
            operator_id=operator_id,
            accepted=accepted,
        )
        self._history.append(record)
        return record, tuple(self._listeners)

    @staticmethod
    def _notify_listeners(
        record: StateTransitionRecord,
        listeners: tuple[TransitionListener, ...],
    ) -> None:
        for listener in listeners:
            try:
                listener(record)
            except Exception:
                _logger.exception(
                    "Transition listener %r failed for %s -> %s (accepted=%s).",
                    listener,
                    record.from_state.value,
                    record.to_state.value,
                    record.accepted,
                )

    def transition_to(
        self,
        target_state: CellState,
        *,
        reason: str,
        command_id: Optional[str] = None,
        fault_code: FaultCode = FaultCode.NONE,
        operator_id: Optional[str] = None,
        recovery_checks_passed: bool = False,
    ) -> StateTransitionRecord:
        """Attempt a deterministic transition to ``target_state``.

        When ``target_state == CellState.FAULT``, delegates to ``enter_fault()``
        even if the FSM is already in ``FAULT`` (secondary faults re-latch cleanly
        without clearing existing latching priority).
        """
        target = _require_cell_state(target_state, "target_state")
        clean_reason = _require_non_empty_str(reason, "reason")
        clean_command_id = _require_optional_non_empty_str(command_id, "command_id")
        code = _require_fault_code(fault_code, "fault_code")
        clean_operator_id = _require_optional_non_empty_str(operator_id, "operator_id")

        if target == CellState.FAULT:
            return self.enter_fault(
                fault_code=code,
                reason=clean_reason,
                command_id=clean_command_id,
                operator_id=clean_operator_id,
            )

        error_to_raise: Optional[InvalidTransitionError] = None
        with self._lock:
            timestamp = _normalize_utc_timestamp(self._clock())
            current = self._state

            if current == CellState.FAULT:
                reject_reason = (
                    f"Direct transition from {CellState.FAULT.value} to "
                    f"{target.value} is forbidden; use manual acknowledge_fault() "
                    f"and clear_fault(). Requested reason: {clean_reason}"
                )
                record, listeners = self._append_record_locked(
                    from_state=current,
                    to_state=target,
                    timestamp=timestamp,
                    reason=reject_reason,
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                    command_id=clean_command_id,
                    operator_id=clean_operator_id,
                    accepted=False,
                )
                err_cls = (
                    FaultRecoveryError
                    if target == CellState.SAFE_IDLE
                    else InvalidTransitionError
                )
                error_to_raise = err_cls(
                    current,
                    target,
                    reject_reason,
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                    command_id=clean_command_id,
                )
            elif target not in ALLOWED_TRANSITIONS[current]:
                reject_reason = (
                    f"Transition {current.value} -> {target.value} is not permitted "
                    f"by ALLOWED_TRANSITIONS. Requested reason: {clean_reason}"
                )
                record, listeners = self._append_record_locked(
                    from_state=current,
                    to_state=target,
                    timestamp=timestamp,
                    reason=reject_reason,
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                    command_id=clean_command_id,
                    operator_id=clean_operator_id,
                    accepted=False,
                )
                error_to_raise = InvalidTransitionError(
                    current,
                    target,
                    reject_reason,
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                    command_id=clean_command_id,
                )
            elif current == CellState.PAUSED and target in PAUSABLE_STATES:
                if type(recovery_checks_passed) is not bool or recovery_checks_passed is not True:
                    reject_reason = (
                        f"Cannot transition {current.value} -> {target.value}: "
                        f"recovery_checks_passed must be strictly True. "
                        f"Requested reason: {clean_reason}"
                    )
                    record, listeners = self._append_record_locked(
                        from_state=current,
                        to_state=target,
                        timestamp=timestamp,
                        reason=reject_reason,
                        fault_code=FaultCode.ILLEGAL_TRANSITION,
                        command_id=clean_command_id,
                        operator_id=clean_operator_id,
                        accepted=False,
                    )
                    error_to_raise = ResumeCheckError(
                        current,
                        target,
                        reject_reason,
                        fault_code=FaultCode.ILLEGAL_TRANSITION,
                        command_id=clean_command_id,
                    )
                elif self._paused_from_state is None:
                    reject_reason = (
                        f"Cannot resume {current.value} -> {target.value}: "
                        f"no origin state recorded. Requested reason: {clean_reason}"
                    )
                    record, listeners = self._append_record_locked(
                        from_state=current,
                        to_state=target,
                        timestamp=timestamp,
                        reason=reject_reason,
                        fault_code=FaultCode.ILLEGAL_TRANSITION,
                        command_id=clean_command_id,
                        operator_id=clean_operator_id,
                        accepted=False,
                    )
                    error_to_raise = ResumeCheckError(
                        current,
                        target,
                        reject_reason,
                        fault_code=FaultCode.ILLEGAL_TRANSITION,
                        command_id=clean_command_id,
                    )
                elif target != self._paused_from_state:
                    reject_reason = (
                        f"Cannot resume {current.value} -> {target.value}: "
                        f"cell was paused from {self._paused_from_state.value}. "
                        f"Requested reason: {clean_reason}"
                    )
                    record, listeners = self._append_record_locked(
                        from_state=current,
                        to_state=target,
                        timestamp=timestamp,
                        reason=reject_reason,
                        fault_code=FaultCode.ILLEGAL_TRANSITION,
                        command_id=clean_command_id,
                        operator_id=clean_operator_id,
                        accepted=False,
                    )
                    error_to_raise = ResumeCheckError(
                        current,
                        target,
                        reject_reason,
                        fault_code=FaultCode.ILLEGAL_TRANSITION,
                        command_id=clean_command_id,
                    )
                else:
                    self._paused_from_state = None
                    self._state = target
                    record, listeners = self._append_record_locked(
                        from_state=current,
                        to_state=target,
                        timestamp=timestamp,
                        reason=clean_reason,
                        fault_code=code,
                        command_id=clean_command_id,
                        operator_id=clean_operator_id,
                        accepted=True,
                    )
            else:
                if target == CellState.PAUSED:
                    self._paused_from_state = current
                elif current == CellState.PAUSED:
                    self._paused_from_state = None
                self._state = target
                record, listeners = self._append_record_locked(
                    from_state=current,
                    to_state=target,
                    timestamp=timestamp,
                    reason=clean_reason,
                    fault_code=code,
                    command_id=clean_command_id,
                    operator_id=clean_operator_id,
                    accepted=True,
                )

        self._notify_listeners(record, listeners)
        if error_to_raise is not None:
            raise error_to_raise
        return record

    def enter_fault(
        self,
        fault_code: FaultCode,
        *,
        reason: str,
        command_id: Optional[str] = None,
        operator_id: Optional[str] = None,
    ) -> StateTransitionRecord:
        """Enter or re-latch FAULT from any state, preserving latching priority."""
        code = _require_fault_code(fault_code, "fault_code")
        if code == FaultCode.NONE:
            raise ValueError(
                f"fault_code must not be {FaultCode.NONE.value} when entering "
                f"{CellState.FAULT.value}."
            )
        clean_reason = _require_non_empty_str(reason, "reason")
        clean_command_id = _require_optional_non_empty_str(command_id, "command_id")
        clean_operator_id = _require_optional_non_empty_str(operator_id, "operator_id")

        with self._lock:
            timestamp = _normalize_utc_timestamp(self._clock())
            current = self._state
            if self._active_fault == FaultCode.NONE or (
                code in LATCHING_FAULT_CODES
                and self._active_fault not in LATCHING_FAULT_CODES
            ):
                self._active_fault = code
            if code not in self._latched_faults:
                self._latched_faults.append(code)
            if clean_command_id is not None:
                if self._fault_trigger_command_id is None:
                    self._fault_trigger_command_id = clean_command_id
                self._blocked_recovery_command_ids.add(clean_command_id)
            if self._fault_ack_command_id is not None:
                self._blocked_recovery_command_ids.add(self._fault_ack_command_id)

            self._fault_acknowledged = False
            self._fault_ack_operator = None
            self._fault_ack_command_id = None
            self._paused_from_state = None
            self._state = CellState.FAULT

            record, listeners = self._append_record_locked(
                from_state=current,
                to_state=CellState.FAULT,
                timestamp=timestamp,
                reason=clean_reason,
                fault_code=code,
                command_id=clean_command_id,
                operator_id=clean_operator_id,
                accepted=True,
            )

        self._notify_listeners(record, listeners)
        return record

    def pause(
        self,
        *,
        reason: str,
        command_id: Optional[str] = None,
    ) -> StateTransitionRecord:
        """Transition from a pausable state into PAUSED, recording the origin state."""
        return self.transition_to(
            CellState.PAUSED,
            reason=reason,
            command_id=command_id,
        )

    def resume(
        self,
        *,
        recovery_checks_passed: bool,
        reason: str,
        command_id: Optional[str] = None,
    ) -> StateTransitionRecord:
        """Resume from PAUSED back to the exact origin state after safety checks pass."""
        clean_reason = _require_non_empty_str(reason, "reason")
        clean_command_id = _require_optional_non_empty_str(command_id, "command_id")

        error_to_raise: Optional[InvalidTransitionError] = None
        with self._lock:
            timestamp = _normalize_utc_timestamp(self._clock())
            current = self._state
            if current != CellState.PAUSED:
                reject_reason = (
                    f"Cannot resume while in state {current.value}. "
                    f"Requested reason: {clean_reason}"
                )
                record, listeners = self._append_record_locked(
                    from_state=current,
                    to_state=current,
                    timestamp=timestamp,
                    reason=reject_reason,
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                    command_id=clean_command_id,
                    accepted=False,
                )
                err_cls = (
                    FaultRecoveryError
                    if current == CellState.FAULT
                    else InvalidTransitionError
                )
                error_to_raise = err_cls(
                    current,
                    current,
                    reject_reason,
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                    command_id=clean_command_id,
                )
            elif self._paused_from_state is None:
                reject_reason = (
                    f"Cannot resume from {CellState.PAUSED.value}: "
                    f"no origin state recorded. Requested reason: {clean_reason}"
                )
                record, listeners = self._append_record_locked(
                    from_state=current,
                    to_state=current,
                    timestamp=timestamp,
                    reason=reject_reason,
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                    command_id=clean_command_id,
                    accepted=False,
                )
                error_to_raise = ResumeCheckError(
                    current,
                    current,
                    reject_reason,
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                    command_id=clean_command_id,
                )
            elif type(recovery_checks_passed) is not bool or recovery_checks_passed is not True:
                target = self._paused_from_state
                reject_reason = (
                    f"Cannot resume {current.value} -> {target.value}: "
                    f"recovery_checks_passed must be strictly True. "
                    f"Requested reason: {clean_reason}"
                )
                record, listeners = self._append_record_locked(
                    from_state=current,
                    to_state=target,
                    timestamp=timestamp,
                    reason=reject_reason,
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                    command_id=clean_command_id,
                    accepted=False,
                )
                error_to_raise = ResumeCheckError(
                    current,
                    target,
                    reject_reason,
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                    command_id=clean_command_id,
                )
            else:
                target = self._paused_from_state
                self._paused_from_state = None
                self._state = target
                record, listeners = self._append_record_locked(
                    from_state=current,
                    to_state=target,
                    timestamp=timestamp,
                    reason=clean_reason,
                    fault_code=FaultCode.NONE,
                    command_id=clean_command_id,
                    accepted=True,
                )

        self._notify_listeners(record, listeners)
        if error_to_raise is not None:
            raise error_to_raise
        return record

    def acknowledge_fault(
        self,
        *,
        operator_id: str,
        reason: str,
        command_id: str,
        human_confirmed: bool = True,
    ) -> None:
        """Record explicit manual operator acknowledgement for the active fault."""
        clean_operator_id = _require_non_empty_str(operator_id, "operator_id")
        _require_non_empty_str(reason, "reason")
        clean_command_id = _require_non_empty_str(command_id, "command_id")

        with self._lock:
            current = self._state
            if current != CellState.FAULT:
                raise InvalidTransitionError(
                    current,
                    CellState.FAULT,
                    f"Cannot acknowledge fault while in state {current.value}.",
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                    command_id=clean_command_id,
                )
            if type(human_confirmed) is not bool or human_confirmed is not True:
                raise FaultRecoveryError(
                    current,
                    CellState.SAFE_IDLE,
                    "Fault acknowledgement requires human_confirmed to be strictly True.",
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                    command_id=clean_command_id,
                )
            if clean_command_id in self._blocked_recovery_command_ids:
                raise FaultRecoveryError(
                    current,
                    CellState.SAFE_IDLE,
                    f"Command {clean_command_id!r} cannot be reused to acknowledge a fault.",
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                    command_id=clean_command_id,
                )

            if (
                self._fault_ack_command_id is not None
                and self._fault_ack_command_id != clean_command_id
            ):
                self._blocked_recovery_command_ids.add(self._fault_ack_command_id)

            self._fault_acknowledged = True
            self._fault_ack_operator = clean_operator_id
            self._fault_ack_command_id = clean_command_id

    def clear_fault(
        self,
        *,
        safety_verified: bool,
        command_id: str,
        reason: str = "fault cleared after safety verification",
    ) -> StateTransitionRecord:
        """Clear an acknowledged fault after safety verification and return to SAFE_IDLE."""
        clean_command_id = _require_non_empty_str(command_id, "command_id")
        clean_reason = _require_non_empty_str(reason, "reason")

        error_to_raise: Optional[FaultRecoveryError] = None
        with self._lock:
            current = self._state
            if current != CellState.FAULT:
                raise InvalidTransitionError(
                    current,
                    CellState.SAFE_IDLE,
                    f"Cannot clear fault while in state {current.value}.",
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                    command_id=clean_command_id,
                )

            timestamp = _normalize_utc_timestamp(self._clock())

            if not self._fault_acknowledged:
                reject_reason = (
                    f"Cannot clear {CellState.FAULT.value}: manual acknowledgement "
                    f"is required first. Requested reason: {clean_reason}"
                )
                record, listeners = self._append_record_locked(
                    from_state=current,
                    to_state=CellState.SAFE_IDLE,
                    timestamp=timestamp,
                    reason=reject_reason,
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                    command_id=clean_command_id,
                    accepted=False,
                )
                error_to_raise = FaultRecoveryError(
                    current,
                    CellState.SAFE_IDLE,
                    reject_reason,
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                    command_id=clean_command_id,
                )
            elif type(safety_verified) is not bool or safety_verified is not True:
                reject_reason = (
                    f"Cannot clear {CellState.FAULT.value}: safety_verified must be "
                    f"strictly True. Requested reason: {clean_reason}"
                )
                record, listeners = self._append_record_locked(
                    from_state=current,
                    to_state=CellState.SAFE_IDLE,
                    timestamp=timestamp,
                    reason=reject_reason,
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                    command_id=clean_command_id,
                    operator_id=self._fault_ack_operator,
                    accepted=False,
                )
                error_to_raise = FaultRecoveryError(
                    current,
                    CellState.SAFE_IDLE,
                    reject_reason,
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                    command_id=clean_command_id,
                )
            elif clean_command_id in self._blocked_recovery_command_ids:
                reject_reason = (
                    f"Cannot clear {CellState.FAULT.value}: command "
                    f"{clean_command_id!r} cannot be reused for fault recovery."
                )
                record, listeners = self._append_record_locked(
                    from_state=current,
                    to_state=CellState.SAFE_IDLE,
                    timestamp=timestamp,
                    reason=reject_reason,
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                    command_id=clean_command_id,
                    operator_id=self._fault_ack_operator,
                    accepted=False,
                )
                error_to_raise = FaultRecoveryError(
                    current,
                    CellState.SAFE_IDLE,
                    reject_reason,
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                    command_id=clean_command_id,
                )
            else:
                ack_operator = self._fault_ack_operator
                ack_command_id = self._fault_ack_command_id
                self._blocked_recovery_command_ids.add(clean_command_id)
                if ack_command_id is not None:
                    self._blocked_recovery_command_ids.add(ack_command_id)

                self._active_fault = FaultCode.NONE
                self._latched_faults.clear()
                self._fault_acknowledged = False
                self._fault_ack_operator = None
                self._fault_ack_command_id = None
                self._fault_trigger_command_id = None
                self._paused_from_state = None
                self._state = CellState.SAFE_IDLE

                record, listeners = self._append_record_locked(
                    from_state=current,
                    to_state=CellState.SAFE_IDLE,
                    timestamp=timestamp,
                    reason=clean_reason,
                    fault_code=FaultCode.NONE,
                    command_id=clean_command_id,
                    operator_id=ack_operator,
                    accepted=True,
                )

        self._notify_listeners(record, listeners)
        if error_to_raise is not None:
            raise error_to_raise
        return record


__all__ = [
    "ALLOWED_TRANSITIONS",
    "LATCHING_FAULT_CODES",
    "PAUSABLE_STATES",
    "TransitionListener",
    "StateMachineError",
    "InvalidTransitionError",
    "FaultRecoveryError",
    "ResumeCheckError",
    "StateTransitionRecord",
    "CellStateMachine",
]
