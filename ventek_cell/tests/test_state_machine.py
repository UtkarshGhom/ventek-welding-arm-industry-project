"""Unit tests for the deterministic 9-state VENTEK cell FSM."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone
import itertools
import threading
from typing import Any

from pydantic import ValidationError
import pytest

from ventek_cell.core.state_machine import (
    ALLOWED_TRANSITIONS,
    LATCHING_FAULT_CODES,
    PAUSABLE_STATES,
    CellStateMachine,
    FaultRecoveryError,
    InvalidTransitionError,
    ResumeCheckError,
    StateMachineError,
    StateTransitionRecord,
)
from ventek_cell.schemas import CellState, FaultCode

UTC_ORIGIN = datetime(2026, 10, 25, 10, 0, 0, tzinfo=timezone.utc)

# Explicit independent expected 9x9 transition table (never derived from ALLOWED_TRANSITIONS).
EXPECTED_ALLOWED_TRANSITIONS: dict[CellState, frozenset[CellState]] = {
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


class _StepClock:
    """Deterministic UTC clock that advances by 100 ms on each call."""

    def __init__(self, start: datetime = UTC_ORIGIN) -> None:
        self._current = start
        self.calls = 0

    def __call__(self) -> datetime:
        ts = self._current
        self._current = self._current + timedelta(milliseconds=100)
        self.calls += 1
        return ts


class _SwitchableClock:
    """Clock that can be switched to fail or return invalid values on demand."""

    def __init__(self, value: Any = UTC_ORIGIN) -> None:
        self.value = value
        self.error: Exception | None = None

    def __call__(self) -> Any:
        if self.error is not None:
            raise self.error
        return self.value


def _make_fsm_at(state: CellState, **kwargs: Any) -> CellStateMachine:
    """Construct a CellStateMachine positioned cleanly in ``state``."""
    if state == CellState.PAUSED:
        fsm = CellStateMachine(initial_state=CellState.READY, **kwargs)
        fsm.pause(reason="setup paused state", command_id="setup_pause")
        return fsm
    if state == CellState.FAULT:
        fsm = CellStateMachine(initial_state=CellState.SAFE_IDLE, **kwargs)
        fsm.enter_fault(
            FaultCode.PLC_SAFETY_FAULT,
            reason="setup fault state",
            command_id="setup_fault",
        )
        return fsm
    return CellStateMachine(initial_state=state, **kwargs)


class TestInitializationAndValidation:
    """Initialization defaults and constructor argument validation."""

    def test_defaults_to_initializing(self) -> None:
        fsm = CellStateMachine()
        assert fsm.state == CellState.INITIALIZING
        assert fsm.active_fault == FaultCode.NONE
        assert tuple(fsm.latched_faults) == ()
        assert fsm.paused_from_state is None
        assert fsm.fault_acknowledged is False
        assert fsm.last_transition is None
        assert tuple(fsm.history) == ()

    @pytest.mark.parametrize(
        "initial_state",
        [
            CellState.INITIALIZING,
            CellState.SAFE_IDLE,
            CellState.READY,
            CellState.SCANNING,
            CellState.ROTATING_FIXTURE,
            CellState.EXECUTING,
            CellState.COMPLETE,
            CellState.PAUSED,
            CellState.FAULT,
        ],
    )
    def test_custom_valid_initial_state(self, initial_state: CellState) -> None:
        fsm = CellStateMachine(initial_state=initial_state)
        assert fsm.state == initial_state
        assert fsm.active_fault == FaultCode.NONE

    def test_initial_state_fault_blocks_direct_exit(self) -> None:
        fsm = CellStateMachine(initial_state=CellState.FAULT)
        assert fsm.state == CellState.FAULT
        assert fsm.fault_acknowledged is False
        with pytest.raises(FaultRecoveryError):
            fsm.transition_to(CellState.SAFE_IDLE, reason="direct exit")
        with pytest.raises(InvalidTransitionError):
            fsm.transition_to(CellState.READY, reason="direct ready")
        assert fsm.state == CellState.FAULT

    def test_initial_state_paused_fails_closed_on_resume_and_transition(self) -> None:
        fsm = CellStateMachine(initial_state=CellState.PAUSED)
        assert fsm.state == CellState.PAUSED
        assert fsm.paused_from_state is None

        with pytest.raises(ResumeCheckError):
            fsm.resume(
                recovery_checks_passed=True,
                reason="attempt resume without origin",
                command_id="cmd_r_no_origin",
            )
        assert fsm.state == CellState.PAUSED

        for target in PAUSABLE_STATES:
            with pytest.raises(ResumeCheckError):
                fsm.transition_to(
                    target,
                    reason="attempt direct resume without origin",
                    command_id="cmd_tr_no_origin",
                    recovery_checks_passed=True,
                )
            assert fsm.state == CellState.PAUSED

        # Safe exit to SAFE_IDLE remains permitted.
        rec = fsm.transition_to(
            CellState.SAFE_IDLE,
            reason="abort paused unknown origin",
            command_id="cmd_abort_paused",
        )
        assert rec.accepted is True
        assert fsm.state == CellState.SAFE_IDLE

    @pytest.mark.parametrize(
        "bad_state",
        ["INITIALIZING", "SAFE_IDLE", 123, None, True, False, FaultCode.NONE],
    )
    def test_invalid_initial_state_rejected(self, bad_state: Any) -> None:
        with pytest.raises((TypeError, ValueError)):
            CellStateMachine(initial_state=bad_state)

    @pytest.mark.parametrize(
        "bad_max_history",
        [0, -1, -50, True, False, 1.5, "10", None],
    )
    def test_invalid_max_history_rejected(self, bad_max_history: Any) -> None:
        with pytest.raises((TypeError, ValueError)):
            CellStateMachine(max_history=bad_max_history)

    @pytest.mark.parametrize("bad_clock", [123, "now", object()])
    def test_non_callable_clock_rejected(self, bad_clock: Any) -> None:
        with pytest.raises((TypeError, ValueError)):
            CellStateMachine(clock=bad_clock)


class TestTransitionMatrix:
    """Exhaustive 9x9 transition table verification against explicit literal table."""

    def test_allowed_transitions_matches_explicit_table(self) -> None:
        assert len(CellState) == 9
        assert set(ALLOWED_TRANSITIONS.keys()) == set(EXPECTED_ALLOWED_TRANSITIONS.keys())
        for state, expected_targets in EXPECTED_ALLOWED_TRANSITIONS.items():
            assert ALLOWED_TRANSITIONS[state] == expected_targets
            assert state not in ALLOWED_TRANSITIONS[state]

    @pytest.mark.parametrize(
        ("src", "dst"),
        list(itertools.product(CellState, CellState)),
        ids=lambda s: s.value,
    )
    def test_full_9x9_matrix_consistency_and_illegal_rejection(
        self,
        src: CellState,
        dst: CellState,
    ) -> None:
        fsm = _make_fsm_at(src)
        expected_allowed = dst in EXPECTED_ALLOWED_TRANSITIONS[src]

        if src == dst:
            assert expected_allowed is False
            assert fsm.is_transition_allowed(dst, from_state=src) is False
            assert fsm.is_transition_allowed(dst) is False
        else:
            assert fsm.is_transition_allowed(dst, from_state=src) is expected_allowed
            assert fsm.is_transition_allowed(dst) is expected_allowed

        if (src, dst) == (CellState.FAULT, CellState.FAULT):
            # transition_to(FAULT) delegates to enter_fault(), which rejects FaultCode.NONE.
            with pytest.raises(ValueError):
                fsm.transition_to(
                    dst,
                    reason=f"illegal {src.value}->{dst.value}",
                    command_id="cmd_illegal",
                )
            assert fsm.state == CellState.FAULT
        elif not expected_allowed:
            history_before = len(fsm.history)
            with pytest.raises(InvalidTransitionError):
                fsm.transition_to(
                    dst,
                    reason=f"illegal {src.value}->{dst.value}",
                    command_id="cmd_illegal",
                )

            assert fsm.state == src
            assert len(fsm.history) == history_before + 1
            record = fsm.last_transition
            assert record is not None
            assert record.accepted is False
            assert record.from_state == src
            assert record.to_state == dst
            assert record.fault_code == FaultCode.ILLEGAL_TRANSITION
            assert record.command_id == "cmd_illegal"
            assert record.decision_id == "cmd_illegal"
        elif (src, dst) == (CellState.FAULT, CellState.SAFE_IDLE):
            with pytest.raises(FaultRecoveryError):
                fsm.transition_to(
                    dst,
                    reason="bypass recovery",
                    command_id="cmd_bypass",
                )
            assert fsm.state == CellState.FAULT
            record = fsm.last_transition
            assert record is not None
            assert record.accepted is False
            assert record.fault_code == FaultCode.ILLEGAL_TRANSITION

    @pytest.mark.parametrize(
        "origin",
        [
            CellState.READY,
            CellState.SCANNING,
            CellState.ROTATING_FIXTURE,
            CellState.EXECUTING,
        ],
    )
    def test_operational_states_can_abort_to_safe_idle(self, origin: CellState) -> None:
        fsm = CellStateMachine(initial_state=origin)
        rec = fsm.transition_to(
            CellState.SAFE_IDLE,
            reason=f"abort from {origin.value}",
            command_id=f"cmd_abort_{origin.value}",
        )
        assert rec.accepted is True
        assert rec.from_state == origin
        assert rec.to_state == CellState.SAFE_IDLE
        assert fsm.state == CellState.SAFE_IDLE

    def test_fault_reachable_from_every_non_fault_state(self) -> None:
        for state in CellState:
            if state == CellState.FAULT:
                assert CellState.FAULT not in ALLOWED_TRANSITIONS[state]
            else:
                assert CellState.FAULT in ALLOWED_TRANSITIONS[state]


class TestNominalPaths:
    """Nominal multi-step and single-step workcell cycles."""

    def test_nominal_multi_step_cycle(self) -> None:
        clock = _StepClock()
        fsm = CellStateMachine(clock=clock)
        sequence = [
            CellState.SAFE_IDLE,
            CellState.READY,
            CellState.SCANNING,
            CellState.READY,
            CellState.ROTATING_FIXTURE,
            CellState.READY,
            CellState.EXECUTING,
            CellState.COMPLETE,
            CellState.SAFE_IDLE,
        ]
        for idx, target in enumerate(sequence, start=1):
            rec = fsm.transition_to(
                target,
                reason=f"step {idx}",
                command_id=f"cmd_{idx:04d}",
            )
            assert rec.accepted is True
            assert rec.to_state == target
            assert rec.fault_code == FaultCode.NONE
            assert fsm.state == target

        assert len(fsm.history) == len(sequence)
        assert fsm.last_transition == fsm.history[-1]
        assert fsm.history[0].from_state == CellState.INITIALIZING
        assert fsm.history[-1].to_state == CellState.SAFE_IDLE

    @pytest.mark.parametrize("origin", [CellState.SCANNING, CellState.ROTATING_FIXTURE])
    def test_single_step_to_complete(self, origin: CellState) -> None:
        fsm = CellStateMachine(initial_state=origin)
        rec = fsm.transition_to(
            CellState.COMPLETE,
            reason=f"single-step complete from {origin.value}",
            command_id="cmd_complete",
        )
        assert rec.accepted is True
        assert rec.from_state == origin
        assert rec.to_state == CellState.COMPLETE
        assert fsm.state == CellState.COMPLETE


class TestPausedGating:
    """PAUSED entry, resume recovery gating, and safe exits."""

    def test_pause_and_resume_for_all_pausable_states(self) -> None:
        assert PAUSABLE_STATES == frozenset(
            {
                CellState.READY,
                CellState.SCANNING,
                CellState.ROTATING_FIXTURE,
                CellState.EXECUTING,
            }
        )
        for origin in PAUSABLE_STATES:
            fsm = CellStateMachine(initial_state=origin)
            pause_rec = fsm.pause(reason="operator pause", command_id="cmd_pause")
            assert pause_rec.accepted is True
            assert fsm.state == CellState.PAUSED
            assert fsm.paused_from_state == origin

            resume_rec = fsm.resume(
                recovery_checks_passed=True,
                reason="checks ok",
                command_id="cmd_resume",
            )
            assert resume_rec.accepted is True
            assert resume_rec.from_state == CellState.PAUSED
            assert resume_rec.to_state == origin
            assert fsm.state == origin
            assert fsm.paused_from_state is None

    @pytest.mark.parametrize(
        "non_pausable",
        [s for s in CellState if s not in PAUSABLE_STATES],
    )
    def test_pause_rejected_from_non_pausable_states(
        self,
        non_pausable: CellState,
    ) -> None:
        fsm = _make_fsm_at(non_pausable)
        with pytest.raises(InvalidTransitionError):
            fsm.pause(reason="cannot pause here", command_id="cmd_bad_pause")
        assert fsm.state == non_pausable

    @pytest.mark.parametrize(
        "bad_flag",
        [False, 1, 0, "true", "True", None, [True], {"ok": True}],
    )
    def test_resume_requires_strict_bool_true(self, bad_flag: Any) -> None:
        fsm = _make_fsm_at(CellState.PAUSED)
        with pytest.raises(ResumeCheckError):
            fsm.resume(
                recovery_checks_passed=bad_flag,
                reason="missing strict check",
                command_id="cmd_bad_resume",
            )
        assert fsm.state == CellState.PAUSED
        assert fsm.paused_from_state == CellState.READY

        with pytest.raises(ResumeCheckError):
            fsm.transition_to(
                CellState.READY,
                reason="direct resume without strict bool",
                command_id="cmd_bad_direct_resume",
                recovery_checks_passed=bad_flag,
            )
        assert fsm.state == CellState.PAUSED

    def test_resume_rejects_mismatched_target_state(self) -> None:
        fsm = CellStateMachine(initial_state=CellState.SCANNING)
        fsm.pause(reason="pause during scan", command_id="cmd_pause")

        for wrong_target in (CellState.READY, CellState.ROTATING_FIXTURE, CellState.EXECUTING):
            with pytest.raises(StateMachineError):
                fsm.transition_to(
                    wrong_target,
                    reason="resume to wrong state",
                    command_id="cmd_wrong_target",
                    recovery_checks_passed=True,
                )
            assert fsm.state == CellState.PAUSED
            assert fsm.paused_from_state == CellState.SCANNING

    @pytest.mark.parametrize(
        "state",
        [
            CellState.INITIALIZING,
            CellState.SAFE_IDLE,
            CellState.READY,
            CellState.COMPLETE,
            CellState.FAULT,
        ],
    )
    def test_resume_rejected_outside_paused(self, state: CellState) -> None:
        fsm = _make_fsm_at(state)
        with pytest.raises(StateMachineError):
            fsm.resume(
                recovery_checks_passed=True,
                reason="invalid resume outside paused",
                command_id="cmd_not_paused",
            )
        assert fsm.state == state

    def test_paused_allows_safe_idle_and_fault_without_recovery_checks(self) -> None:
        fsm = CellStateMachine(initial_state=CellState.EXECUTING)
        fsm.pause(reason="pause weld", command_id="cmd_p1")

        rec = fsm.transition_to(
            CellState.SAFE_IDLE,
            reason="abort to safe idle",
            command_id="cmd_abort",
            recovery_checks_passed=False,
        )
        assert rec.accepted is True
        assert fsm.state == CellState.SAFE_IDLE
        assert fsm.paused_from_state is None

        fsm2 = CellStateMachine(initial_state=CellState.EXECUTING)
        fsm2.pause(reason="pause weld", command_id="cmd_p2")
        f_rec = fsm2.enter_fault(
            FaultCode.ESTOP_ACTIVE,
            reason="estop while paused",
            command_id="cmd_estop",
        )
        assert f_rec.accepted is True
        assert fsm2.state == CellState.FAULT
        assert fsm2.paused_from_state is None
        assert fsm2.active_fault == FaultCode.ESTOP_ACTIVE


class TestFaultLatchingAndManualRecovery:
    """FAULT latching, escalation, anti-auto-resume, and manual recovery."""

    @pytest.mark.parametrize("bad_code", [FaultCode.NONE, "ESTOP_ACTIVE", None, 1])
    def test_enter_fault_rejects_none_and_invalid_code(self, bad_code: Any) -> None:
        fsm = CellStateMachine(initial_state=CellState.READY)
        with pytest.raises(ValueError):
            fsm.enter_fault(bad_code, reason="invalid fault", command_id="cmd_bad")
        assert fsm.state == CellState.READY
        assert fsm.active_fault == FaultCode.NONE

    @pytest.mark.parametrize("empty_reason", ["", "   ", "\t\n"])
    def test_empty_reason_rejected(self, empty_reason: str) -> None:
        fsm = CellStateMachine(initial_state=CellState.READY)
        with pytest.raises(ValueError):
            fsm.enter_fault(FaultCode.SENSOR_STALE, reason=empty_reason)
        with pytest.raises(ValueError):
            fsm.transition_to(CellState.SCANNING, reason=empty_reason)
        with pytest.raises(ValueError):
            fsm.pause(reason=empty_reason)

    @pytest.mark.parametrize(
        "origin",
        [s for s in CellState if s != CellState.FAULT],
    )
    def test_enter_fault_from_every_state(self, origin: CellState) -> None:
        fsm = _make_fsm_at(origin)
        rec = fsm.enter_fault(
            FaultCode.COLLISION_DETECTED,
            reason="collision triggered",
            command_id="cmd_col",
        )
        assert rec.accepted is True
        assert rec.from_state == origin
        assert rec.to_state == CellState.FAULT
        assert rec.fault_code == FaultCode.COLLISION_DETECTED
        assert fsm.state == CellState.FAULT
        assert fsm.active_fault == FaultCode.COLLISION_DETECTED
        assert FaultCode.COLLISION_DETECTED in fsm.latched_faults

    def test_secondary_fault_latching_matrix_and_dedup(self) -> None:
        assert LATCHING_FAULT_CODES == frozenset(
            {
                FaultCode.ESTOP_ACTIVE,
                FaultCode.COLLISION_DETECTED,
                FaultCode.PLC_SAFETY_FAULT,
            }
        )

        # 1. non-latching -> non-latching preserves primary.
        fsm1 = CellStateMachine(initial_state=CellState.READY)
        fsm1.enter_fault(FaultCode.SENSOR_STALE, reason="primary", command_id="f1")
        fsm1.enter_fault(FaultCode.COMMAND_TIMEOUT, reason="secondary", command_id="f2")
        assert fsm1.active_fault == FaultCode.SENSOR_STALE
        assert fsm1.latched_faults == (
            FaultCode.SENSOR_STALE,
            FaultCode.COMMAND_TIMEOUT,
        )

        # 2. non-latching -> latching escalates active_fault.
        fsm2 = CellStateMachine(initial_state=CellState.READY)
        fsm2.enter_fault(FaultCode.SENSOR_STALE, reason="primary", command_id="f1")
        fsm2.enter_fault(FaultCode.ESTOP_ACTIVE, reason="estop", command_id="f2")
        assert fsm2.active_fault == FaultCode.ESTOP_ACTIVE
        assert fsm2.latched_faults == (
            FaultCode.SENSOR_STALE,
            FaultCode.ESTOP_ACTIVE,
        )

        # 3. latching -> non-latching preserves latching primary.
        fsm3 = CellStateMachine(initial_state=CellState.READY)
        fsm3.enter_fault(FaultCode.ESTOP_ACTIVE, reason="estop", command_id="f1")
        fsm3.enter_fault(FaultCode.SENSOR_STALE, reason="stale", command_id="f2")
        assert fsm3.active_fault == FaultCode.ESTOP_ACTIVE
        assert fsm3.latched_faults == (
            FaultCode.ESTOP_ACTIVE,
            FaultCode.SENSOR_STALE,
        )

        # 4. latching -> latching preserves first latching primary.
        fsm4 = CellStateMachine(initial_state=CellState.READY)
        fsm4.enter_fault(FaultCode.ESTOP_ACTIVE, reason="estop", command_id="f1")
        fsm4.enter_fault(FaultCode.COLLISION_DETECTED, reason="collision", command_id="f2")
        assert fsm4.active_fault == FaultCode.ESTOP_ACTIVE
        assert fsm4.latched_faults == (
            FaultCode.ESTOP_ACTIVE,
            FaultCode.COLLISION_DETECTED,
        )

        # 5. duplicate fault code is deduplicated in latched_faults.
        fsm5 = CellStateMachine(initial_state=CellState.READY)
        fsm5.enter_fault(FaultCode.ESTOP_ACTIVE, reason="estop 1", command_id="f1")
        fsm5.enter_fault(FaultCode.ESTOP_ACTIVE, reason="estop 2", command_id="f2")
        assert fsm5.latched_faults == (FaultCode.ESTOP_ACTIVE,)

    def test_secondary_fault_and_superseded_ack_block_old_ack_ids(self) -> None:
        # Case A: ack -> secondary enter_fault resets fault_acknowledged & blocks old ack ID.
        fsm = CellStateMachine(initial_state=CellState.READY)
        fsm.enter_fault(FaultCode.SENSOR_STALE, reason="first", command_id="trig_1")
        fsm.acknowledge_fault(
            operator_id="op_1",
            reason="ack first",
            command_id="ack_old",
            human_confirmed=True,
        )
        assert fsm.fault_acknowledged is True

        fsm.enter_fault(FaultCode.ESTOP_ACTIVE, reason="second", command_id="trig_2")
        assert fsm.fault_acknowledged is False
        assert fsm.active_fault == FaultCode.ESTOP_ACTIVE

        with pytest.raises(FaultRecoveryError):
            fsm.acknowledge_fault(
                operator_id="op_1",
                reason="reuse old ack",
                command_id="ack_old",
                human_confirmed=True,
            )
        assert fsm.fault_acknowledged is False

        # Case B: overwritten ack1 -> ack2 blocks ack1 reuse.
        fsm.acknowledge_fault(
            operator_id="op_1",
            reason="ack fresh 1",
            command_id="ack_1",
            human_confirmed=True,
        )
        fsm.acknowledge_fault(
            operator_id="op_2",
            reason="ack fresh 2",
            command_id="ack_2",
            human_confirmed=True,
        )
        with pytest.raises(FaultRecoveryError):
            fsm.acknowledge_fault(
                operator_id="op_1",
                reason="reuse superseded ack_1",
                command_id="ack_1",
                human_confirmed=True,
            )
        with pytest.raises(FaultRecoveryError):
            fsm.clear_fault(
                safety_verified=True,
                command_id="ack_1",
                reason="clear with superseded ack_1",
            )
        assert fsm.state == CellState.FAULT

        # clear_fault() with the currently active ack_command_id succeeds.
        rec = fsm.clear_fault(
            safety_verified=True,
            command_id="ack_2",
            reason="clear with active ack_2",
        )
        assert rec.accepted is True
        assert rec.operator_id == "op_2"
        assert fsm.state == CellState.SAFE_IDLE

    @pytest.mark.parametrize(
        "state",
        [s for s in CellState if s != CellState.FAULT],
    )
    def test_acknowledge_and_clear_fault_rejected_outside_fault(
        self,
        state: CellState,
    ) -> None:
        fsm = _make_fsm_at(state)
        with pytest.raises(InvalidTransitionError):
            fsm.acknowledge_fault(
                operator_id="op_1",
                reason="not in fault",
                command_id="cmd_ack_nf",
                human_confirmed=True,
            )
        with pytest.raises(InvalidTransitionError):
            fsm.clear_fault(
                safety_verified=True,
                command_id="cmd_clr_nf",
                reason="not in fault",
            )
        assert fsm.state == state

    def test_no_auto_resume_from_fault(self) -> None:
        fsm = _make_fsm_at(CellState.FAULT)
        with pytest.raises(FaultRecoveryError):
            fsm.transition_to(CellState.SAFE_IDLE, reason="auto idle")
        with pytest.raises(InvalidTransitionError):
            fsm.transition_to(CellState.READY, reason="auto ready")
        with pytest.raises(FaultRecoveryError):
            fsm.resume(recovery_checks_passed=True, reason="auto resume")
        assert fsm.state == CellState.FAULT

    @pytest.mark.parametrize("bad_confirm", [False, 1, 0, "true", None])
    def test_acknowledge_fault_requires_strict_human_confirmed(
        self,
        bad_confirm: Any,
    ) -> None:
        fsm = CellStateMachine(initial_state=CellState.READY)
        fsm.enter_fault(
            FaultCode.ESTOP_ACTIVE,
            reason="estop pressed",
            command_id="cmd_trig",
        )
        with pytest.raises(FaultRecoveryError):
            fsm.acknowledge_fault(
                operator_id="op_1",
                reason="ack attempt",
                command_id="cmd_ack",
                human_confirmed=bad_confirm,
            )
        assert fsm.fault_acknowledged is False
        assert fsm.state == CellState.FAULT

    @pytest.mark.parametrize(
        ("operator_id", "reason", "command_id"),
        [
            ("", "ok reason", "cmd_ack"),
            ("   ", "ok reason", "cmd_ack"),
            ("op_1", "", "cmd_ack"),
            ("op_1", "   ", "cmd_ack"),
            ("op_1", "ok reason", ""),
            ("op_1", "ok reason", "   "),
        ],
    )
    def test_acknowledge_fault_rejects_blank_fields(
        self,
        operator_id: str,
        reason: str,
        command_id: str,
    ) -> None:
        fsm = _make_fsm_at(CellState.FAULT)
        with pytest.raises(ValueError):
            fsm.acknowledge_fault(
                operator_id=operator_id,
                reason=reason,
                command_id=command_id,
                human_confirmed=True,
            )
        assert fsm.fault_acknowledged is False

    def test_clear_fault_rejects_unacknowledged_and_non_strict_safety(self) -> None:
        fsm = CellStateMachine(initial_state=CellState.READY)
        fsm.enter_fault(
            FaultCode.PLC_SAFETY_FAULT,
            reason="plc trip",
            command_id="cmd_trig_1",
        )

        with pytest.raises(FaultRecoveryError):
            fsm.clear_fault(
                safety_verified=True,
                command_id="cmd_clear_early",
                reason="clear without ack",
            )
        assert fsm.state == CellState.FAULT

        with pytest.raises(FaultRecoveryError):
            fsm.acknowledge_fault(
                operator_id="op_1",
                reason="stale ack",
                command_id="cmd_trig_1",
                human_confirmed=True,
            )
        assert fsm.fault_acknowledged is False

        fsm.acknowledge_fault(
            operator_id="op_1",
            reason="operator inspected cell",
            command_id="cmd_ack_1",
            human_confirmed=True,
        )
        assert fsm.fault_acknowledged is True

        for bad_verified in (False, 1, 0, "true", None):
            with pytest.raises(FaultRecoveryError):
                fsm.clear_fault(
                    safety_verified=bad_verified,
                    command_id="cmd_clear_bad",
                    reason="bad safety flag",
                )
            assert fsm.state == CellState.FAULT

        with pytest.raises(FaultRecoveryError):
            fsm.clear_fault(
                safety_verified=True,
                command_id="cmd_trig_1",
                reason="stale trigger cmd",
            )
        assert fsm.state == CellState.FAULT

        clear_rec = fsm.clear_fault(
            safety_verified=True,
            command_id="cmd_clear_fresh_1",
            reason="all safety checks green",
        )
        assert clear_rec.accepted is True
        assert clear_rec.to_state == CellState.SAFE_IDLE
        assert clear_rec.operator_id == "op_1"
        assert fsm.state == CellState.SAFE_IDLE
        assert fsm.active_fault == FaultCode.NONE
        assert tuple(fsm.latched_faults) == ()
        assert fsm.fault_acknowledged is False

        # Subsequent fault must reject reusing prior recovery command IDs.
        fsm.enter_fault(
            FaultCode.ESTOP_ACTIVE,
            reason="second fault",
            command_id="cmd_trig_2",
        )
        with pytest.raises(FaultRecoveryError):
            fsm.acknowledge_fault(
                operator_id="op_1",
                reason="reusing old ack",
                command_id="cmd_ack_1",
                human_confirmed=True,
            )
        with pytest.raises(FaultRecoveryError):
            fsm.acknowledge_fault(
                operator_id="op_1",
                reason="reusing old clear id",
                command_id="cmd_clear_fresh_1",
                human_confirmed=True,
            )
        assert fsm.fault_acknowledged is False

        fsm.acknowledge_fault(
            operator_id="op_1",
            reason="second ack fresh",
            command_id="cmd_ack_2",
            human_confirmed=True,
        )
        with pytest.raises(FaultRecoveryError):
            fsm.clear_fault(
                safety_verified=True,
                command_id="cmd_clear_fresh_1",
                reason="reusing old clear id",
            )
        assert fsm.state == CellState.FAULT

        fsm.clear_fault(
            safety_verified=True,
            command_id="cmd_clear_fresh_2",
            reason="second clear fresh",
        )
        assert fsm.state == CellState.SAFE_IDLE


class TestClockAtomicityRecordsListenersAndHistory:
    """Clock validation/atomicity, immutability, listener lifecycle, bounded FIFO."""

    def test_non_utc_aware_clock_normalized_to_utc(self) -> None:
        plus_two = datetime(2026, 10, 25, 12, 0, 0, tzinfo=timezone(timedelta(hours=2)))
        clock = _SwitchableClock(plus_two)
        fsm = CellStateMachine(clock=clock)
        rec = fsm.transition_to(CellState.SAFE_IDLE, reason="tz norm", command_id="c1")
        assert rec.timestamp == UTC_ORIGIN
        assert rec.timestamp.utcoffset() == timedelta(0)

    @pytest.mark.parametrize(
        "bad_value",
        [
            datetime(2026, 10, 25, 10, 0, 0),  # naive
            123456.0,  # non-datetime float
            "2026-10-25T10:00:00Z",  # string
            None,
        ],
    )
    def test_invalid_clock_return_leaves_state_and_history_unchanged(
        self,
        bad_value: Any,
    ) -> None:
        clock = _SwitchableClock(bad_value)
        fsm = CellStateMachine(initial_state=CellState.READY, clock=clock)
        with pytest.raises(ValueError):
            fsm.transition_to(CellState.SCANNING, reason="bad clock", command_id="c1")
        assert fsm.state == CellState.READY
        assert fsm.history == ()

        with pytest.raises(ValueError):
            fsm.enter_fault(FaultCode.ESTOP_ACTIVE, reason="bad clock", command_id="c2")
        assert fsm.state == CellState.READY
        assert fsm.active_fault == FaultCode.NONE
        assert fsm.history == ()

    def test_raising_clock_is_atomic_across_all_mutating_methods(self) -> None:
        clock = _SwitchableClock(UTC_ORIGIN)
        fsm = CellStateMachine(initial_state=CellState.READY, clock=clock)

        # 1. transition_to
        clock.error = RuntimeError("clock boom transition")
        with pytest.raises(RuntimeError, match="clock boom transition"):
            fsm.transition_to(CellState.SCANNING, reason="t", command_id="c1")
        assert fsm.state == CellState.READY
        assert fsm.history == ()

        # 2. enter_fault
        clock.error = RuntimeError("clock boom fault")
        with pytest.raises(RuntimeError, match="clock boom fault"):
            fsm.enter_fault(FaultCode.ESTOP_ACTIVE, reason="f", command_id="c2")
        assert fsm.state == CellState.READY
        assert fsm.active_fault == FaultCode.NONE
        assert fsm.latched_faults == ()
        assert fsm.history == ()

        # 3. resume
        clock.error = None
        fsm.pause(reason="pause ok", command_id="cp")
        hist_len = len(fsm.history)
        clock.error = RuntimeError("clock boom resume")
        with pytest.raises(RuntimeError, match="clock boom resume"):
            fsm.resume(recovery_checks_passed=True, reason="r", command_id="c3")
        assert fsm.state == CellState.PAUSED
        assert fsm.paused_from_state == CellState.READY
        assert len(fsm.history) == hist_len

        # 4. clear_fault
        clock.error = None
        fsm.enter_fault(FaultCode.ESTOP_ACTIVE, reason="estop", command_id="cf")
        fsm.acknowledge_fault(
            operator_id="op_1",
            reason="ack",
            command_id="c_ack",
            human_confirmed=True,
        )
        hist_len = len(fsm.history)
        clock.error = RuntimeError("clock boom clear")
        with pytest.raises(RuntimeError, match="clock boom clear"):
            fsm.clear_fault(safety_verified=True, command_id="c_clr", reason="clr")
        assert fsm.state == CellState.FAULT
        assert fsm.active_fault == FaultCode.ESTOP_ACTIVE
        assert fsm.fault_acknowledged is True
        assert len(fsm.history) == hist_len

    def test_record_immutability_clock_and_enum_values(self) -> None:
        clock = _StepClock(UTC_ORIGIN)
        fsm = CellStateMachine(clock=clock)
        rec = fsm.transition_to(
            CellState.SAFE_IDLE,
            reason="init complete",
            command_id="cmd_init",
            operator_id="system",
        )
        assert isinstance(rec, StateTransitionRecord)
        assert rec.timestamp == UTC_ORIGIN
        assert rec.timestamp.tzinfo is not None
        assert rec.timestamp.utcoffset() == timedelta(0)
        assert rec.decision_id == "cmd_init"
        assert rec.operator_id == "system"
        assert rec.from_state.value == "INITIALIZING"
        assert rec.to_state.value == "SAFE_IDLE"
        assert rec.fault_code.value == "NONE"

        with pytest.raises((ValidationError, FrozenInstanceError, AttributeError, TypeError)):
            rec.reason = "mutated"  # type: ignore[misc]

    def test_listener_add_dedup_remove_and_error_isolation(self) -> None:
        fsm = CellStateMachine()
        seen: list[StateTransitionRecord] = []

        def recorder(record: StateTransitionRecord) -> None:
            seen.append(record)

        def exploding(_record: StateTransitionRecord) -> None:
            raise RuntimeError("listener boom")

        fsm.add_listener(exploding)
        fsm.add_listener(recorder)
        fsm.add_listener(recorder)

        fsm.transition_to(CellState.SAFE_IDLE, reason="to idle", command_id="c1")
        assert fsm.state == CellState.SAFE_IDLE
        assert len(seen) == 1
        assert seen[0].to_state == CellState.SAFE_IDLE

        with pytest.raises(InvalidTransitionError):
            fsm.transition_to(CellState.EXECUTING, reason="bad", command_id="c2")
        assert len(seen) == 2
        assert seen[1].accepted is False

        fsm.remove_listener(recorder)
        fsm.remove_listener(recorder)
        fsm.transition_to(CellState.READY, reason="to ready", command_id="c3")
        assert len(seen) == 2

    def test_bounded_max_history_fifo(self) -> None:
        fsm = CellStateMachine(max_history=3)
        targets = [
            CellState.SAFE_IDLE,
            CellState.READY,
            CellState.SCANNING,
            CellState.READY,
            CellState.EXECUTING,
        ]
        for idx, target in enumerate(targets, start=1):
            fsm.transition_to(target, reason=f"t{idx}", command_id=f"c{idx}")

        history = list(fsm.history)
        assert len(history) == 3
        assert [r.reason for r in history] == ["t3", "t4", "t5"]
        assert fsm.last_transition == history[-1]


class TestThreadSafety:
    """Concurrency sanity checks for CellStateMachine."""

    def test_concurrent_transitions_and_faults_remain_consistent(self) -> None:
        fsm = CellStateMachine(initial_state=CellState.READY, max_history=500)
        barrier = threading.Barrier(6)
        unexpected_errors: list[BaseException] = []
        valid_states = set(CellState)

        def worker(worker_id: int) -> None:
            try:
                barrier.wait(timeout=5.0)
                for step in range(25):
                    try:
                        if step % 5 == 0:
                            fsm.pause(
                                reason=f"w{worker_id}_p{step}",
                                command_id=f"p_{worker_id}_{step}",
                            )
                        elif step % 5 == 1:
                            fsm.resume(
                                recovery_checks_passed=True,
                                reason=f"w{worker_id}_r{step}",
                                command_id=f"r_{worker_id}_{step}",
                            )
                        else:
                            target = (
                                CellState.SCANNING
                                if step % 2 == 0
                                else CellState.READY
                            )
                            fsm.transition_to(
                                target,
                                reason=f"w{worker_id}_t{step}",
                                command_id=f"t_{worker_id}_{step}",
                            )
                    except StateMachineError:
                        pass
            except BaseException as exc:  # pragma: no cover - diagnostic capture
                unexpected_errors.append(exc)

        def fault_injector() -> None:
            try:
                barrier.wait(timeout=5.0)
                for i in range(10):
                    fsm.enter_fault(
                        FaultCode.HEARTBEAT_LOST,
                        reason=f"hb_lost_{i}",
                        command_id=f"hb_{i}",
                    )
            except BaseException as exc:  # pragma: no cover - diagnostic capture
                unexpected_errors.append(exc)

        threads = [
            threading.Thread(target=worker, args=(idx,)) for idx in range(5)
        ] + [threading.Thread(target=fault_injector)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5.0)
            assert not thread.is_alive()

        assert unexpected_errors == []
        assert fsm.state in valid_states
        assert fsm.state == CellState.FAULT
        assert fsm.active_fault == FaultCode.HEARTBEAT_LOST
        for record in fsm.history:
            assert record.from_state in valid_states
            assert record.to_state in valid_states
            if record.accepted:
                if (record.from_state, record.to_state) == (
                    CellState.FAULT,
                    CellState.FAULT,
                ):
                    assert record.fault_code != FaultCode.NONE
                else:
                    assert record.to_state in EXPECTED_ALLOWED_TRANSITIONS[record.from_state]
