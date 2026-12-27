"""Cell coordinator managing locks, idempotency cache, and command dispatch.

Lock ordering invariant:
    Whenever both locks are held simultaneously, acquire ``coordinator._lock``
    before ``state_machine._lock`` (never invert this order). External hooks
    (``clearance_checker``, ``recovery_checker``, ``safety_verifier``,
    ``safety_gate_hook``) and ``action_handlers`` are always invoked outside
    ``coordinator._lock`` to prevent deadlocks and preserve true mutual
    exclusion under concurrency. Transition listeners registered directly on
    :class:`CellStateMachine` run during FSM calls and must not block on
    another thread acquiring ``coordinator._lock``.

Cancellation note:
    ``PAUSE`` and ``ABORT`` are rejected while an exclusive action handler
    holds ``robot_lock`` or ``fixture_lock``. Cooperative handler cancellation
    is deferred to Phases 3/4; use :meth:`CellCoordinator.trigger_fault` for
    immediate emergency stops.
"""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import StrictBool

from ventek_cell.core.state_machine import (
    CellStateMachine,
    FaultRecoveryError,
    InvalidTransitionError,
    StateMachineError,
    StateTransitionRecord,
)
from ventek_cell.schemas.contracts import (
    CellCommand,
    CommandAck,
    ContractBase,
    NonEmptyStr,
    UtcDatetime,
)
from ventek_cell.schemas.enums import (
    CellState,
    CommandAction,
    CommandStatus,
    FaultCode,
)

ActionHandler = Callable[[CellCommand], None]
ClearanceChecker = Callable[[], bool]
RecoveryChecker = Callable[[CellCommand], bool]
SafetyVerifier = Callable[[CellCommand], bool]
SafetyGateHook = Callable[[CellCommand], Optional[tuple[FaultCode, str]]]


class CoordinatorError(Exception):
    """Base exception raised by :class:`CellCoordinator`."""

    def __init__(
        self,
        message: str,
        fault_code: FaultCode = FaultCode.UNKNOWN_FAULT,
    ) -> None:
        self.message = message
        self.fault_code = fault_code
        super().__init__(message)


class ResourceLockError(CoordinatorError):
    """Raised when resource mutual-exclusion or clearance rules are violated."""

    def __init__(
        self,
        lock_name: str,
        fault_code: FaultCode,
        message: str,
    ) -> None:
        self.lock_name = lock_name
        super().__init__(message=message, fault_code=fault_code)


class ResourceLockStatus(ContractBase):
    """Immutable snapshot of a cell mutual-exclusion resource lock."""

    name: NonEmptyStr
    held: bool
    owner_command_id: Optional[NonEmptyStr] = None
    operation: Optional[NonEmptyStr] = None
    acquired_at: Optional[UtcDatetime] = None


class CommandResult(ContractBase):
    """Structured result returned for every submitted :class:`CellCommand`."""

    ack: CommandAck
    cell_state: CellState
    idempotent_replay: StrictBool = False
    fault_code: FaultCode = FaultCode.NONE
    transition_records: tuple[StateTransitionRecord, ...] = ()

    @property
    def decision_id(self) -> str:
        """Return the ``decision_id`` carried by ``ack``."""
        return self.ack.decision_id


@dataclass
class _LockState:
    """Mutable internal representation of a single resource lock."""

    name: str
    held: bool = False
    owner_command_id: Optional[str] = None
    operation: Optional[str] = None
    acquired_at: Optional[datetime] = None

    def acquire(
        self,
        command_id: str,
        operation: str,
        acquired_at: datetime,
    ) -> ResourceLockStatus:
        """Mark the lock as held by ``command_id`` and return its snapshot."""
        self.held = True
        self.owner_command_id = command_id
        self.operation = operation
        self.acquired_at = acquired_at
        return self.to_status()

    def release_if_owner(self, command_id: str) -> bool:
        """Release the lock only if it is currently owned by ``command_id``."""
        if self.held and self.owner_command_id == command_id:
            self.force_release()
            return True
        return False

    def force_release(self) -> None:
        """Unconditionally clear lock ownership."""
        self.held = False
        self.owner_command_id = None
        self.operation = None
        self.acquired_at = None

    def to_status(self) -> ResourceLockStatus:
        """Return an immutable snapshot of this lock's current state."""
        return ResourceLockStatus(
            name=self.name,
            held=self.held,
            owner_command_id=self.owner_command_id,
            operation=self.operation,
            acquired_at=self.acquired_at,
        )


@dataclass(frozen=True)
class _CacheEntry:
    """Stored idempotency cache record for a processed ``decision_id``."""

    payload_fingerprint: tuple[Any, ...]
    ack: CommandAck
    fault_code: FaultCode
    stored_at_mono: float


def _validate_non_empty_str(value: str, field_name: str) -> str:
    """Ensure ``value`` is a non-empty string after stripping whitespace."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must be a non-empty string.")
    return stripped


def _validate_optional_callable(value: object, field_name: str) -> None:
    """Reject non-callable hook/clock arguments."""
    if value is not None and not callable(value):
        raise TypeError(f"{field_name} must be callable or None.")


def _payload_fingerprint(command: CellCommand) -> tuple[Any, ...]:
    """Compute the canonical idempotency payload fingerprint for ``command``."""
    return (
        command.action.value,
        command.frame_id,
        command.source,
        command.timeout_s,
        command.job_id,
        command.trajectory_ref,
        command.target_fixture_angle_rad,
        command.human_confirmed,
        tuple(
            sorted(
                (key, type(val).__name__, val)
                for key, val in command.metadata.items()
            )
        ),
    )


class CellCoordinator:
    """Thread-safe coordinator orchestrating commands, locks, and FSM transitions.

    Acquires ``self._lock`` before ``self._state_machine._lock`` whenever both
    are held. External action handlers and callback hooks (clearance, recovery,
    safety verification, and safety gate) execute outside ``self._lock``.
    """

    def __init__(
        self,
        state_machine: Optional[CellStateMachine] = None,
        *,
        max_cache_size: int = 1024,
        cache_ttl_s: Optional[float] = 300.0,
        action_handlers: Optional[Mapping[CommandAction, ActionHandler]] = None,
        clearance_checker: Optional[ClearanceChecker] = None,
        recovery_checker: Optional[RecoveryChecker] = None,
        safety_verifier: Optional[SafetyVerifier] = None,
        safety_gate_hook: Optional[SafetyGateHook] = None,
        clock: Optional[Callable[[], datetime]] = None,
        monotonic_clock: Optional[Callable[[], float]] = None,
    ) -> None:
        if state_machine is not None and not isinstance(state_machine, CellStateMachine):
            raise TypeError(
                f"state_machine must be a CellStateMachine or None, got {type(state_machine).__name__}."
            )
        if (
            isinstance(max_cache_size, bool)
            or not isinstance(max_cache_size, int)
            or max_cache_size < 1
        ):
            raise ValueError("max_cache_size must be an integer >= 1 (bool not allowed).")
        if cache_ttl_s is not None:
            if (
                isinstance(cache_ttl_s, bool)
                or not isinstance(cache_ttl_s, (int, float))
                or not math.isfinite(cache_ttl_s)
                or float(cache_ttl_s) <= 0.0
            ):
                raise ValueError(
                    "cache_ttl_s must be None or a finite float > 0.0 (bool not allowed)."
                )
            normalized_ttl: Optional[float] = float(cache_ttl_s)
        else:
            normalized_ttl = None

        validated_handlers: dict[CommandAction, ActionHandler] = {}
        if action_handlers is not None:
            if not isinstance(action_handlers, Mapping):
                raise TypeError("action_handlers must be a Mapping or None.")
            for action, handler in action_handlers.items():
                if not isinstance(action, CommandAction):
                    raise TypeError(
                        f"action_handlers keys must be CommandAction, got {type(action).__name__}."
                    )
                if not callable(handler):
                    raise TypeError(
                        f"action_handlers[{action.value!r}] must be callable."
                    )
                validated_handlers[action] = handler

        _validate_optional_callable(clearance_checker, "clearance_checker")
        _validate_optional_callable(recovery_checker, "recovery_checker")
        _validate_optional_callable(safety_verifier, "safety_verifier")
        _validate_optional_callable(safety_gate_hook, "safety_gate_hook")
        _validate_optional_callable(clock, "clock")
        _validate_optional_callable(monotonic_clock, "monotonic_clock")

        self._state_machine = (
            state_machine if state_machine is not None else CellStateMachine()
        )
        self._max_cache_size = max_cache_size
        self._cache_ttl_s = normalized_ttl
        self._action_handlers = validated_handlers
        self._clearance_checker = clearance_checker
        self._recovery_checker = recovery_checker
        self._safety_verifier = safety_verifier
        self._safety_gate_hook = safety_gate_hook
        self._clock: Callable[[], datetime] = (
            clock if clock is not None else (lambda: datetime.now(timezone.utc))
        )
        self._monotonic_clock: Callable[[], float] = (
            monotonic_clock if monotonic_clock is not None else time.monotonic
        )

        self._lock = threading.RLock()
        self._robot_lock = _LockState(name="robot_lock")
        self._fixture_lock = _LockState(name="fixture_lock")
        self._robot_safe_clearance: bool = False
        self._clearance_epoch: int = 0
        self._active_job_id: Optional[str] = None
        self._cache: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._in_flight_commands: set[str] = set()

    @property
    def state_machine(self) -> CellStateMachine:
        """Return the underlying :class:`CellStateMachine`."""
        return self._state_machine

    @property
    def current_state(self) -> CellState:
        """Return the current cell FSM state."""
        with self._lock:
            return self._state_machine.state

    @property
    def active_job_id(self) -> Optional[str]:
        """Return the currently loaded job identifier, if any."""
        with self._lock:
            return self._active_job_id

    @property
    def robot_lock_status(self) -> ResourceLockStatus:
        """Return an immutable snapshot of ``robot_lock``."""
        with self._lock:
            return self._robot_lock.to_status()

    @property
    def fixture_lock_status(self) -> ResourceLockStatus:
        """Return an immutable snapshot of ``fixture_lock``."""
        with self._lock:
            return self._fixture_lock.to_status()

    @property
    def cache_size(self) -> int:
        """Return the number of non-expired entries in the idempotency cache."""
        with self._lock:
            self._prune_expired_locked()
            return len(self._cache)

    def locks_snapshot(self) -> dict[str, ResourceLockStatus]:
        """Return an atomic snapshot of both resource locks."""
        with self._lock:
            return {
                "robot_lock": self._robot_lock.to_status(),
                "fixture_lock": self._fixture_lock.to_status(),
            }

    def set_robot_safe_clearance(self, cleared: bool) -> None:
        """Update the fallback robot safe-clearance flag (strict ``bool``)."""
        if not isinstance(cleared, bool):
            raise TypeError("cleared must be a strict bool.")
        with self._lock:
            self._robot_safe_clearance = cleared
            self._clearance_epoch += 1

    def is_robot_at_safe_clearance(self) -> bool:
        """Return ``True`` only when the robot is verified at safe clearance.

        Always returns ``False`` if ``robot_lock`` is held. When a
        ``clearance_checker`` is configured, it is invoked outside ``_lock``
        and guarded by ``_clearance_epoch`` to prevent TOCTOU races. Fails
        closed to ``False`` on exception, non-``True`` return, or epoch drift.
        """
        with self._lock:
            if self._robot_lock.held:
                return False
            checker = self._clearance_checker
            if checker is None:
                return self._robot_safe_clearance
            epoch = self._clearance_epoch

        if not self._eval_clearance_checker(checker):
            return False

        with self._lock:
            return (not self._robot_lock.held) and (self._clearance_epoch == epoch)

    @contextmanager
    def acquire_robot_lock(
        self,
        command_id: str,
        operation: str = "robot_motion",
    ) -> Iterator[ResourceLockStatus]:
        """Context manager acquiring exclusive ownership of ``robot_lock``."""
        cmd_id = _validate_non_empty_str(command_id, "command_id")
        op = _validate_non_empty_str(operation, "operation")
        with self._lock:
            self._check_robot_lock_available_locked()
            status = self._acquire_robot_lock_locked(cmd_id, op)
        try:
            yield status
        finally:
            with self._lock:
                self._release_robot_lock_if_owner_locked(cmd_id)

    @contextmanager
    def acquire_fixture_lock(
        self,
        command_id: str,
        operation: str = "rotate_fixture",
    ) -> Iterator[ResourceLockStatus]:
        """Context manager acquiring exclusive ownership of ``fixture_lock``."""
        cmd_id = _validate_non_empty_str(command_id, "command_id")
        op = _validate_non_empty_str(operation, "operation")
        status: Optional[ResourceLockStatus] = None
        checker: Optional[ClearanceChecker] = None
        epoch = 0

        with self._lock:
            self._check_fixture_lock_available_locked()
            checker = self._clearance_checker
            if checker is None:
                if not self._robot_safe_clearance:
                    raise ResourceLockError(
                        lock_name="fixture_lock",
                        fault_code=FaultCode.ROBOT_NOT_READY,
                        message="Cannot acquire fixture_lock: robot is not at safe clearance.",
                    )
                status = self._fixture_lock.acquire(cmd_id, op, self._now_utc())
            else:
                epoch = self._clearance_epoch

        if status is None:
            assert checker is not None
            if not self._eval_clearance_checker(checker):
                raise ResourceLockError(
                    lock_name="fixture_lock",
                    fault_code=FaultCode.ROBOT_NOT_READY,
                    message="Cannot acquire fixture_lock: robot is not at safe clearance.",
                )
            with self._lock:
                self._check_fixture_lock_available_locked()
                if self._clearance_epoch != epoch:
                    raise ResourceLockError(
                        lock_name="fixture_lock",
                        fault_code=FaultCode.ROBOT_NOT_READY,
                        message=(
                            "Cannot acquire fixture_lock: clearance state changed "
                            "during verification."
                        ),
                    )
                status = self._fixture_lock.acquire(cmd_id, op, self._now_utc())

        try:
            yield status
        finally:
            with self._lock:
                self._fixture_lock.release_if_owner(cmd_id)

    def mark_safe_idle(
        self,
        reason: str = "initialization complete",
        command_id: Optional[str] = None,
    ) -> StateTransitionRecord:
        """Transition the FSM into ``SAFE_IDLE``."""
        with self._lock:
            return self._state_machine.transition_to(
                CellState.SAFE_IDLE,
                reason=reason,
                command_id=command_id,
            )

    def trigger_fault(
        self,
        fault_code: FaultCode,
        reason: str,
        command_id: Optional[str] = None,
    ) -> StateTransitionRecord:
        """Force the FSM into ``FAULT``, release both locks, and clear safe clearance."""
        with self._lock:
            record = self._state_machine.enter_fault(
                fault_code,
                reason=reason,
                command_id=command_id,
            )
            self._robot_lock.force_release()
            self._fixture_lock.force_release()
            self._robot_safe_clearance = False
            self._clearance_epoch += 1
            return record

    def submit_command(self, command: CellCommand) -> CommandResult:
        """Validate, deduplicate, and dispatch a :class:`CellCommand`."""
        if not isinstance(command, CellCommand):
            raise TypeError(f"Expected CellCommand, got {type(command).__name__}.")

        command_id = command.decision_id
        fingerprint = _payload_fingerprint(command)

        with self._lock:
            self._prune_expired_locked()
            cached = self._cache.get(command_id)
            if cached is not None:
                if cached.payload_fingerprint == fingerprint:
                    self._cache.move_to_end(command_id)
                    return CommandResult(
                        ack=cached.ack,
                        cell_state=self._state_machine.state,
                        idempotent_replay=True,
                        fault_code=FaultCode.DUPLICATE_COMMAND,
                        transition_records=(),
                    )
                return self._build_result(
                    command_id=command_id,
                    status=CommandStatus.FAILED,
                    message=f"Duplicate decision_id {command_id!r} with conflicting payload.",
                    fault_code=FaultCode.DUPLICATE_COMMAND,
                    idempotent_replay=False,
                    transition_records=(),
                )

            if command_id in self._in_flight_commands:
                return self._build_result(
                    command_id=command_id,
                    status=CommandStatus.FAILED,
                    message=f"Command {command_id!r} is already in flight.",
                    fault_code=FaultCode.DUPLICATE_COMMAND,
                    idempotent_replay=False,
                    transition_records=(),
                )

            self._in_flight_commands.add(command_id)

        result: Optional[CommandResult] = None
        try:
            result = self._dispatch_command(command)
            return result
        finally:
            with self._lock:
                self._in_flight_commands.discard(command_id)
                if result is not None:
                    self._store_cache_locked(
                        command_id=command_id,
                        fingerprint=fingerprint,
                        ack=result.ack,
                        fault_code=result.fault_code,
                    )

    def _dispatch_command(self, command: CellCommand) -> CommandResult:
        """Route ``command`` to the appropriate action handler."""
        try:
            action = command.action
            if action == CommandAction.LOAD_JOB:
                return self._handle_load_job(command)
            if action == CommandAction.SCAN:
                return self._handle_exclusive_action(
                    command=command,
                    lock_state=self._robot_lock,
                    operation="scan",
                    active_state=CellState.SCANNING,
                    completion_state=CellState.READY,
                    run_safety_gate=False,
                    require_clearance=False,
                )
            if action == CommandAction.ROTATE_FIXTURE:
                return self._handle_exclusive_action(
                    command=command,
                    lock_state=self._fixture_lock,
                    operation="rotate_fixture",
                    active_state=CellState.ROTATING_FIXTURE,
                    completion_state=CellState.READY,
                    run_safety_gate=True,
                    require_clearance=True,
                )
            if action == CommandAction.EXECUTE_WELD:
                return self._handle_exclusive_action(
                    command=command,
                    lock_state=self._robot_lock,
                    operation="execute_weld",
                    active_state=CellState.EXECUTING,
                    completion_state=CellState.COMPLETE,
                    run_safety_gate=True,
                    require_clearance=False,
                )
            if action == CommandAction.PAUSE:
                return self._handle_pause(command)
            if action == CommandAction.RESUME:
                return self._handle_resume(command)
            if action == CommandAction.RESET_FAULT:
                return self._handle_reset_fault(command)
            if action == CommandAction.ABORT:
                return self._handle_abort(command)
            return self._build_result(
                command_id=command.decision_id,
                status=CommandStatus.FAILED,
                message=f"Unsupported command action: {action!r}.",
                fault_code=FaultCode.ILLEGAL_TRANSITION,
            )
        except ResourceLockError as exc:
            return self._build_result(
                command_id=command.decision_id,
                status=CommandStatus.FAILED,
                message=exc.message,
                fault_code=exc.fault_code,
            )
        except StateMachineError as exc:
            return self._build_result(
                command_id=command.decision_id,
                status=CommandStatus.FAILED,
                message=str(exc),
                fault_code=FaultCode.ILLEGAL_TRANSITION,
            )

    def _handle_load_job(self, command: CellCommand) -> CommandResult:
        with self._lock:
            current = self._state_machine.state
            if (
                current != CellState.SAFE_IDLE
                or self._robot_lock.held
                or self._fixture_lock.held
            ):
                return self._build_result(
                    command_id=command.decision_id,
                    status=CommandStatus.FAILED,
                    message=(
                        f"Cannot load job from state {current.value} "
                        f"(robot_lock_held={self._robot_lock.held}, "
                        f"fixture_lock_held={self._fixture_lock.held}); "
                        f"requires SAFE_IDLE with no locks held."
                    ),
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                )
            record = self._state_machine.transition_to(
                CellState.READY,
                reason=f"loaded job {command.job_id}",
                command_id=command.decision_id,
            )
            self._active_job_id = command.job_id
            return self._build_result(
                command_id=command.decision_id,
                status=CommandStatus.COMPLETED,
                message=f"Loaded job {command.job_id!r}.",
                transition_records=(record,),
            )

    def _handle_exclusive_action(
        self,
        *,
        command: CellCommand,
        lock_state: _LockState,
        operation: str,
        active_state: CellState,
        completion_state: CellState,
        run_safety_gate: bool,
        require_clearance: bool,
    ) -> CommandResult:
        command_id = command.decision_id
        transitions: list[StateTransitionRecord] = []
        is_robot_op = lock_state is self._robot_lock

        # 1. Pre-check lock availability and FSM transition legality BEFORE safety_gate_hook.
        with self._lock:
            if is_robot_op:
                self._check_robot_lock_available_locked()
            else:
                self._check_fixture_lock_available_locked()

            if not self._state_machine.is_transition_allowed(active_state):
                return self._build_result(
                    command_id=command_id,
                    status=CommandStatus.FAILED,
                    message=(
                        f"Cannot transition from {self._state_machine.state.value} "
                        f"to {active_state.value} for {command.action.value}."
                    ),
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                )

        # 2. Run safety gate hook outside _lock.
        if run_safety_gate:
            verdict = self._run_safety_gate_hook(command)
            if verdict is not None:
                return self._build_result(
                    command_id=command_id,
                    status=CommandStatus.FAILED,
                    message=verdict[1],
                    fault_code=verdict[0],
                )

        # 3. If clearance check is required and an external checker exists, run outside _lock with epoch snapshot.
        checked_clearance: Optional[bool] = None
        clearance_checker: Optional[ClearanceChecker] = None
        clearance_epoch = 0
        if require_clearance:
            with self._lock:
                clearance_checker = self._clearance_checker
                clearance_epoch = self._clearance_epoch
            if clearance_checker is not None:
                checked_clearance = self._eval_clearance_checker(clearance_checker)

        # 4. Re-check locks, clearance (with epoch), and FSM legality atomically, then acquire lock + transition.
        with self._lock:
            if is_robot_op:
                self._check_robot_lock_available_locked()
            else:
                self._check_fixture_lock_available_locked()
                if require_clearance:
                    if clearance_checker is None:
                        cleared = self._robot_safe_clearance
                    else:
                        cleared = (
                            checked_clearance is True
                            and self._clearance_epoch == clearance_epoch
                        )
                    if not cleared:
                        raise ResourceLockError(
                            lock_name="fixture_lock",
                            fault_code=FaultCode.ROBOT_NOT_READY,
                            message="Cannot acquire fixture_lock: robot is not at safe clearance.",
                        )

            if not self._state_machine.is_transition_allowed(active_state):
                return self._build_result(
                    command_id=command_id,
                    status=CommandStatus.FAILED,
                    message=(
                        f"Cannot transition from {self._state_machine.state.value} "
                        f"to {active_state.value} for {command.action.value}."
                    ),
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                )

            if is_robot_op:
                self._acquire_robot_lock_locked(command_id, operation)
            else:
                self._fixture_lock.acquire(command_id, operation, self._now_utc())

            try:
                enter_record = self._state_machine.transition_to(
                    active_state,
                    reason=f"starting {command.action.value}",
                    command_id=command_id,
                )
            except StateMachineError:
                if is_robot_op:
                    self._release_robot_lock_if_owner_locked(command_id)
                else:
                    self._fixture_lock.release_if_owner(command_id)
                raise
            transitions.append(enter_record)

        # 5. Execute external action handler outside _lock.
        handler = self._action_handlers.get(command.action)
        try:
            if handler is not None:
                try:
                    handler(command)
                except Exception as exc:
                    reason = f"Action handler failed for {command.action.value}: {exc}"
                    with self._lock:
                        if self._state_machine.state == CellState.FAULT:
                            active_fault = self._state_machine.active_fault
                            fault_code = (
                                active_fault
                                if active_fault != FaultCode.NONE
                                else FaultCode.UNKNOWN_FAULT
                            )
                            return self._build_result(
                                command_id=command_id,
                                status=CommandStatus.FAILED,
                                message=(
                                    f"{reason} (cell already in FAULT: "
                                    f"{fault_code.value})."
                                ),
                                fault_code=fault_code,
                                transition_records=tuple(transitions),
                            )
                        try:
                            fault_record = self.trigger_fault(
                                FaultCode.UNKNOWN_FAULT,
                                reason=reason,
                                command_id=command_id,
                            )
                            transitions.append(fault_record)
                        except StateMachineError:
                            pass
                        return self._build_result(
                            command_id=command_id,
                            status=CommandStatus.FAILED,
                            message=reason,
                            fault_code=FaultCode.UNKNOWN_FAULT,
                            transition_records=tuple(transitions),
                        )

            with self._lock:
                current = self._state_machine.state
                if current != active_state:
                    if current == CellState.FAULT:
                        active_fault = self._state_machine.active_fault
                        fault_code = (
                            active_fault
                            if active_fault != FaultCode.NONE
                            else FaultCode.UNKNOWN_FAULT
                        )
                    else:
                        fault_code = FaultCode.ILLEGAL_TRANSITION
                    return self._build_result(
                        command_id=command_id,
                        status=CommandStatus.FAILED,
                        message=(
                            f"State changed to {current.value} during "
                            f"{command.action.value}; expected {active_state.value}."
                        ),
                        fault_code=fault_code,
                        transition_records=tuple(transitions),
                    )

                done_record = self._state_machine.transition_to(
                    completion_state,
                    reason=f"completed {command.action.value}",
                    command_id=command_id,
                )
                transitions.append(done_record)
                return self._build_result(
                    command_id=command_id,
                    status=CommandStatus.COMPLETED,
                    message=f"Completed {command.action.value}.",
                    transition_records=tuple(transitions),
                )
        finally:
            with self._lock:
                if is_robot_op:
                    self._release_robot_lock_if_owner_locked(command_id)
                else:
                    self._fixture_lock.release_if_owner(command_id)

    def _handle_pause(self, command: CellCommand) -> CommandResult:
        """Pause the cell when no exclusive handler holds a resource lock.

        Cooperative cancellation of in-flight handlers is planned for Phases 3/4;
        use :meth:`trigger_fault` for emergency stops.
        """
        with self._lock:
            if self._robot_lock.held or self._fixture_lock.held:
                return self._build_result(
                    command_id=command.decision_id,
                    status=CommandStatus.FAILED,
                    message=(
                        "Cannot pause while an exclusive operation holds a resource lock "
                        "(use cooperative cancellation in Phases 3/4 or trigger_fault() "
                        "for emergency stop)."
                    ),
                    fault_code=FaultCode.ROBOT_NOT_READY,
                )
            record = self._state_machine.pause(
                reason=f"pause command {command.decision_id}",
                command_id=command.decision_id,
            )
            return self._build_result(
                command_id=command.decision_id,
                status=CommandStatus.COMPLETED,
                message="Cell paused.",
                transition_records=(record,),
            )

    def _handle_resume(self, command: CellCommand) -> CommandResult:
        with self._lock:
            if self._state_machine.state != CellState.PAUSED:
                return self._build_result(
                    command_id=command.decision_id,
                    status=CommandStatus.FAILED,
                    message=(
                        f"Cannot resume from state {self._state_machine.state.value}; "
                        f"expected PAUSED."
                    ),
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                )
            paused_from = self._state_machine.paused_from_state
            recovery_checker = self._recovery_checker

        if recovery_checker is None:
            return self._build_result(
                command_id=command.decision_id,
                status=CommandStatus.FAILED,
                message="Cannot resume: no recovery_checker configured (fail-closed).",
                fault_code=FaultCode.ILLEGAL_TRANSITION,
            )

        try:
            recovery_ok = recovery_checker(command)
        except Exception as exc:
            return self._build_result(
                command_id=command.decision_id,
                status=CommandStatus.FAILED,
                message=f"Recovery check raised an exception: {exc}",
                fault_code=FaultCode.ILLEGAL_TRANSITION,
            )
        if recovery_ok is not True:
            return self._build_result(
                command_id=command.decision_id,
                status=CommandStatus.FAILED,
                message="Recovery checks did not pass.",
                fault_code=FaultCode.ILLEGAL_TRANSITION,
            )

        checked_clearance: Optional[bool] = None
        clearance_checker: Optional[ClearanceChecker] = None
        clearance_epoch = 0
        if paused_from == CellState.ROTATING_FIXTURE:
            with self._lock:
                clearance_checker = self._clearance_checker
                clearance_epoch = self._clearance_epoch
            if clearance_checker is not None:
                checked_clearance = self._eval_clearance_checker(clearance_checker)

        with self._lock:
            if self._state_machine.state != CellState.PAUSED:
                return self._build_result(
                    command_id=command.decision_id,
                    status=CommandStatus.FAILED,
                    message=(
                        f"Cannot resume from state {self._state_machine.state.value}; "
                        f"expected PAUSED."
                    ),
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                )
            if self._state_machine.paused_from_state != paused_from:
                return self._build_result(
                    command_id=command.decision_id,
                    status=CommandStatus.FAILED,
                    message=(
                        "Cannot resume: paused origin state changed during "
                        "recovery verification."
                    ),
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                )
            if paused_from == CellState.ROTATING_FIXTURE:
                if self._robot_lock.held:
                    return self._build_result(
                        command_id=command.decision_id,
                        status=CommandStatus.FAILED,
                        message="Cannot resume ROTATING_FIXTURE while robot_lock is held.",
                        fault_code=FaultCode.ROBOT_NOT_READY,
                    )
                if clearance_checker is None:
                    cleared = self._robot_safe_clearance
                else:
                    cleared = (
                        checked_clearance is True
                        and self._clearance_epoch == clearance_epoch
                    )
                if not cleared:
                    return self._build_result(
                        command_id=command.decision_id,
                        status=CommandStatus.FAILED,
                        message=(
                            "Cannot resume ROTATING_FIXTURE: robot is not at "
                            "safe clearance."
                        ),
                        fault_code=FaultCode.ROBOT_NOT_READY,
                    )
            record = self._state_machine.resume(
                recovery_checks_passed=True,
                reason=f"resume command {command.decision_id}",
                command_id=command.decision_id,
            )
            return self._build_result(
                command_id=command.decision_id,
                status=CommandStatus.COMPLETED,
                message=f"Resumed to {record.to_state.value}.",
                transition_records=(record,),
            )

    def _handle_reset_fault(self, command: CellCommand) -> CommandResult:
        with self._lock:
            if self._state_machine.state != CellState.FAULT:
                return self._build_result(
                    command_id=command.decision_id,
                    status=CommandStatus.FAILED,
                    message=(
                        f"Cannot reset fault from state {self._state_machine.state.value}; "
                        f"expected FAULT."
                    ),
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                )
            if command.human_confirmed is not True:
                return self._build_result(
                    command_id=command.decision_id,
                    status=CommandStatus.FAILED,
                    message="Fault reset requires human_confirmed=True.",
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                )
            safety_verifier = self._safety_verifier

        if safety_verifier is None:
            return self._build_result(
                command_id=command.decision_id,
                status=CommandStatus.FAILED,
                message="Cannot reset fault: no safety_verifier configured (fail-closed).",
                fault_code=FaultCode.PLC_SAFETY_FAULT,
            )

        try:
            safety_ok = safety_verifier(command)
        except Exception as exc:
            return self._build_result(
                command_id=command.decision_id,
                status=CommandStatus.FAILED,
                message=f"Safety verifier raised an exception: {exc}",
                fault_code=FaultCode.PLC_SAFETY_FAULT,
            )
        if safety_ok is not True:
            return self._build_result(
                command_id=command.decision_id,
                status=CommandStatus.FAILED,
                message="Safety verification did not pass for fault reset.",
                fault_code=FaultCode.PLC_SAFETY_FAULT,
            )

        with self._lock:
            if self._state_machine.state != CellState.FAULT:
                return self._build_result(
                    command_id=command.decision_id,
                    status=CommandStatus.FAILED,
                    message=(
                        f"Cannot reset fault from state {self._state_machine.state.value}; "
                        f"expected FAULT."
                    ),
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                )
            try:
                self._state_machine.acknowledge_fault(
                    operator_id=command.source,
                    reason=f"fault acknowledged by {command.source}",
                    command_id=command.decision_id,
                    human_confirmed=True,
                )
                clear_record = self._state_machine.clear_fault(
                    safety_verified=True,
                    command_id=command.decision_id,
                    reason=(
                        f"fault cleared after safety verification for "
                        f"{command.decision_id}"
                    ),
                )
                self._active_job_id = None
            except (FaultRecoveryError, InvalidTransitionError, StateMachineError) as exc:
                return self._build_result(
                    command_id=command.decision_id,
                    status=CommandStatus.FAILED,
                    message=str(exc),
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                    transition_records=(),
                )
            return self._build_result(
                command_id=command.decision_id,
                status=CommandStatus.COMPLETED,
                message="Fault acknowledged and cleared.",
                transition_records=(clear_record,),
            )

    def _handle_abort(self, command: CellCommand) -> CommandResult:
        """Abort to ``SAFE_IDLE`` when no exclusive handler holds a resource lock.

        Cooperative cancellation of in-flight handlers is planned for Phases 3/4;
        use :meth:`trigger_fault` for emergency stops.
        """
        with self._lock:
            current = self._state_machine.state
            if current == CellState.FAULT:
                return self._build_result(
                    command_id=command.decision_id,
                    status=CommandStatus.FAILED,
                    message="Cannot abort from FAULT; acknowledge and clear fault first.",
                    fault_code=FaultCode.ILLEGAL_TRANSITION,
                )
            if self._robot_lock.held or self._fixture_lock.held:
                return self._build_result(
                    command_id=command.decision_id,
                    status=CommandStatus.FAILED,
                    message=(
                        "Cannot abort while an exclusive operation holds a resource lock "
                        "(use cooperative cancellation in Phases 3/4 or trigger_fault() "
                        "for emergency stop)."
                    ),
                    fault_code=FaultCode.ROBOT_NOT_READY,
                )
            if current != CellState.INITIALIZING and self._state_machine.is_transition_allowed(
                CellState.SAFE_IDLE
            ):
                record = self._state_machine.transition_to(
                    CellState.SAFE_IDLE,
                    reason=f"abort command {command.decision_id}",
                    command_id=command.decision_id,
                )
                self._active_job_id = None
                return self._build_result(
                    command_id=command.decision_id,
                    status=CommandStatus.COMPLETED,
                    message="Cell aborted to SAFE_IDLE.",
                    transition_records=(record,),
                )
            return self._build_result(
                command_id=command.decision_id,
                status=CommandStatus.FAILED,
                message=f"Cannot abort from state {current.value}.",
                fault_code=FaultCode.ILLEGAL_TRANSITION,
            )

    def _acquire_robot_lock_locked(
        self,
        command_id: str,
        operation: str,
    ) -> ResourceLockStatus:
        """Acquire ``robot_lock`` and invalidate safe clearance atomically."""
        self._robot_safe_clearance = False
        self._clearance_epoch += 1
        return self._robot_lock.acquire(command_id, operation, self._now_utc())

    def _release_robot_lock_if_owner_locked(self, command_id: str) -> bool:
        """Release ``robot_lock`` if owned by ``command_id``, bumping clearance epoch."""
        released = self._robot_lock.release_if_owner(command_id)
        if released:
            self._clearance_epoch += 1
        return released

    def _check_robot_lock_available_locked(self) -> None:
        if self._state_machine.state == CellState.FAULT:
            raise ResourceLockError(
                lock_name="robot_lock",
                fault_code=FaultCode.ROBOT_NOT_READY,
                message="Cannot acquire robot_lock while cell is in FAULT.",
            )
        if self._robot_lock.held:
            raise ResourceLockError(
                lock_name="robot_lock",
                fault_code=FaultCode.ROBOT_NOT_READY,
                message=(
                    f"robot_lock is already held by command "
                    f"{self._robot_lock.owner_command_id!r}."
                ),
            )
        if self._fixture_lock.held:
            raise ResourceLockError(
                lock_name="robot_lock",
                fault_code=FaultCode.ROBOT_NOT_READY,
                message=(
                    f"Cannot acquire robot_lock while fixture_lock is held by "
                    f"command {self._fixture_lock.owner_command_id!r}."
                ),
            )

    def _check_fixture_lock_available_locked(self) -> None:
        if self._state_machine.state == CellState.FAULT:
            raise ResourceLockError(
                lock_name="fixture_lock",
                fault_code=FaultCode.ROBOT_NOT_READY,
                message="Cannot acquire fixture_lock while cell is in FAULT.",
            )
        if self._fixture_lock.held:
            raise ResourceLockError(
                lock_name="fixture_lock",
                fault_code=FaultCode.FIXTURE_NOT_LOCKED,
                message=(
                    f"fixture_lock is already held by command "
                    f"{self._fixture_lock.owner_command_id!r}."
                ),
            )
        if self._robot_lock.held:
            raise ResourceLockError(
                lock_name="fixture_lock",
                fault_code=FaultCode.ROBOT_NOT_READY,
                message=(
                    f"Cannot acquire fixture_lock while robot_lock is held by "
                    f"command {self._robot_lock.owner_command_id!r}."
                ),
            )

    @staticmethod
    def _eval_clearance_checker(checker: ClearanceChecker) -> bool:
        try:
            return checker() is True
        except Exception:
            return False

    def _run_safety_gate_hook(
        self,
        command: CellCommand,
    ) -> Optional[tuple[FaultCode, str]]:
        if self._safety_gate_hook is None:
            return None
        try:
            verdict = self._safety_gate_hook(command)
        except Exception as exc:
            return (
                FaultCode.PLC_SAFETY_FAULT,
                f"Safety gate hook raised an exception: {exc}",
            )
        if verdict is None:
            return None
        if (
            isinstance(verdict, tuple)
            and len(verdict) == 2
            and isinstance(verdict[0], FaultCode)
            and verdict[0] != FaultCode.NONE
            and isinstance(verdict[1], str)
        ):
            return verdict
        return (
            FaultCode.PLC_SAFETY_FAULT,
            f"Safety gate hook returned invalid verdict: {verdict!r}",
        )

    def _prune_expired_locked(self, now_mono: Optional[float] = None) -> None:
        if self._cache_ttl_s is None:
            return
        current_mono = self._monotonic_clock() if now_mono is None else now_mono
        expired = [
            key
            for key, entry in self._cache.items()
            if current_mono - entry.stored_at_mono >= self._cache_ttl_s
        ]
        for key in expired:
            del self._cache[key]

    def _store_cache_locked(
        self,
        *,
        command_id: str,
        fingerprint: tuple[Any, ...],
        ack: CommandAck,
        fault_code: FaultCode,
    ) -> None:
        now_mono = self._monotonic_clock()
        self._prune_expired_locked(now_mono)
        self._cache[command_id] = _CacheEntry(
            payload_fingerprint=fingerprint,
            ack=ack,
            fault_code=fault_code,
            stored_at_mono=now_mono,
        )
        self._cache.move_to_end(command_id)
        while len(self._cache) > self._max_cache_size:
            self._cache.popitem(last=False)

    def _now_utc(self) -> datetime:
        ts = self._clock()
        if ts.tzinfo is None or ts.utcoffset() is None:
            raise ValueError("Coordinator clock must return a timezone-aware datetime.")
        return ts.astimezone(timezone.utc)

    def _build_result(
        self,
        *,
        command_id: str,
        status: CommandStatus,
        message: str,
        fault_code: FaultCode = FaultCode.NONE,
        idempotent_replay: bool = False,
        transition_records: tuple[StateTransitionRecord, ...] = (),
    ) -> CommandResult:
        ack = CommandAck(
            decision_id=command_id,
            status=status,
            message=message,
            fault_code=fault_code,
            timestamp=self._now_utc(),
        )
        return CommandResult(
            ack=ack,
            cell_state=self._state_machine.state,
            idempotent_replay=idempotent_replay,
            fault_code=fault_code,
            transition_records=transition_records,
        )


__all__ = [
    "ActionHandler",
    "ClearanceChecker",
    "RecoveryChecker",
    "SafetyVerifier",
    "SafetyGateHook",
    "CoordinatorError",
    "ResourceLockError",
    "ResourceLockStatus",
    "CommandResult",
    "CellCoordinator",
]
