"""Unit tests for CellCoordinator orchestration, idempotency, and locks."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import threading
import time
from typing import Any

import pytest

import ventek_cell.core as core_pkg
from ventek_cell.core.coordinator import (
    CellCoordinator,
    CommandResult,
    ResourceLockError,
    ResourceLockStatus,
)
from ventek_cell.core.state_machine import (
    CellStateMachine,
    FaultRecoveryError,
)
from ventek_cell.schemas import (
    CellCommand,
    CellState,
    CommandAction,
    CommandStatus,
    FaultCode,
    PayloadTimestamps,
)

UTC_ORIGIN = datetime(2026, 10, 25, 12, 0, 0, tzinfo=timezone.utc)


class _FakeClock:
    """Deterministic UTC wall clock."""

    def __init__(self, start: datetime = UTC_ORIGIN) -> None:
        self._now = start

    def __call__(self) -> datetime:
        ts = self._now
        self._now = self._now + timedelta(milliseconds=10)
        return ts


class _FakeMonotonic:
    """Manually controllable monotonic clock in seconds."""

    def __init__(self, start: float = 100.0) -> None:
        self.value = start

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


def _make_command(
    action: CommandAction,
    decision_id: str,
    *,
    seq: int = 1,
    frame_id: str = "robot_base",
    timeout_s: float = 5.0,
    target_fixture_angle_rad: float | None = None,
    trajectory_ref: str | None = None,
    job_id: str | None = None,
    human_confirmed: bool = False,
    source: str = "team1",
    metadata: dict[str, Any] | None = None,
) -> CellCommand:
    """Build a schema-valid CellCommand with deterministic UTC timestamps."""
    if action == CommandAction.ROTATE_FIXTURE and target_fixture_angle_rad is None:
        target_fixture_angle_rad = 1.5708
    if action == CommandAction.EXECUTE_WELD and trajectory_ref is None:
        trajectory_ref = "traj_0001"
    if action == CommandAction.LOAD_JOB and job_id is None:
        job_id = "job_0001"

    return CellCommand(
        schema_version="0.1",
        decision_id=decision_id,
        seq=seq,
        action=action,
        frame_id=frame_id,
        timeout_s=timeout_s,
        timestamps=PayloadTimestamps(
            sample_time=UTC_ORIGIN,
            publish_time=UTC_ORIGIN + timedelta(milliseconds=5),
            arrival_time=UTC_ORIGIN + timedelta(milliseconds=10),
        ),
        target_fixture_angle_rad=target_fixture_angle_rad,
        trajectory_ref=trajectory_ref,
        job_id=job_id,
        human_confirmed=human_confirmed,
        source=source,
        metadata=metadata or {},
    )


def _setup_ready_coordinator(
    **kwargs: Any,
) -> tuple[CellCoordinator, list[tuple[CommandAction, str]]]:
    """Create a coordinator moved through INITIALIZING -> SAFE_IDLE -> READY."""
    calls: list[tuple[CommandAction, str]] = []

    def default_handler(cmd: CellCommand) -> None:
        calls.append((cmd.action, cmd.decision_id))

    kwargs.setdefault(
        "action_handlers",
        {
            CommandAction.SCAN: default_handler,
            CommandAction.ROTATE_FIXTURE: default_handler,
            CommandAction.EXECUTE_WELD: default_handler,
        },
    )
    coord = CellCoordinator(**kwargs)
    coord.mark_safe_idle(reason="boot ok", command_id="boot_idle")
    res = coord.submit_command(
        _make_command(CommandAction.LOAD_JOB, "cmd_load_init", seq=1, job_id="job_1")
    )
    assert res.ack.status == CommandStatus.COMPLETED
    assert coord.current_state == CellState.READY
    return coord, calls


class TestCoreExportsAndValidation:
    """Exact Phase 2 export surface and input validation."""

    def test_core_all_exports_exact_phase2_symbols(self) -> None:
        expected_symbols = {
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
        }
        assert expected_symbols.issubset(set(core_pkg.__all__))

    @pytest.mark.parametrize("bad_size", [0, -1, True, False, 1.5, "10", None])
    def test_invalid_max_cache_size_rejected(self, bad_size: Any) -> None:
        with pytest.raises((TypeError, ValueError)):
            CellCoordinator(max_cache_size=bad_size)

    @pytest.mark.parametrize("bad_ttl", [0.0, -5.0, float("nan"), float("inf"), True, "10"])
    def test_invalid_cache_ttl_rejected(self, bad_ttl: Any) -> None:
        with pytest.raises((TypeError, ValueError)):
            CellCoordinator(cache_ttl_s=bad_ttl)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"clearance_checker": "not_callable"},
            {"recovery_checker": 123},
            {"safety_verifier": object()},
            {"safety_gate_hook": True},
            {"clock": "not_callable"},
            {"monotonic_clock": 42},
            {"action_handlers": {CommandAction.SCAN: "not_callable"}},
        ],
    )
    def test_non_callable_hooks_and_clocks_rejected(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises((TypeError, ValueError)):
            CellCoordinator(**kwargs)

    def test_submit_command_and_lock_arg_validation(self) -> None:
        coord = CellCoordinator()
        with pytest.raises(TypeError):
            coord.submit_command("not_a_command")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            coord.set_robot_safe_clearance(1)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            with coord.acquire_robot_lock(""):
                pass
        with pytest.raises(ValueError):
            with coord.acquire_robot_lock("cmd_1", operation="   "):
                pass
        with pytest.raises(ValueError):
            with coord.acquire_fixture_lock("   "):
                pass
        with pytest.raises(ValueError):
            with coord.acquire_fixture_lock("cmd_1", operation=""):
                pass

    def test_injected_clock_populates_ack_timestamp_and_lock_acquired_at(self) -> None:
        coord, _ = _setup_ready_coordinator(clock=_FakeClock(UTC_ORIGIN))
        with coord.acquire_robot_lock("cmd_clk_r", operation="probe") as status:
            assert status.acquired_at is not None
            assert status.acquired_at.utcoffset() == timedelta(0)
            assert status.acquired_at >= UTC_ORIGIN

        res = coord.submit_command(_make_command(CommandAction.SCAN, "cmd_clk_scan", seq=2))
        assert res.ack.timestamp is not None
        assert res.ack.timestamp.utcoffset() == timedelta(0)
        assert res.ack.timestamp >= UTC_ORIGIN

    def test_naive_or_raising_clock_surfaces_error(self) -> None:
        coord_naive = CellCoordinator(clock=lambda: datetime(2026, 10, 25, 12, 0, 0))
        coord_naive.mark_safe_idle()
        with pytest.raises(ValueError):
            coord_naive.submit_command(
                _make_command(CommandAction.LOAD_JOB, "c_naive", seq=1)
            )

        def boom_clock() -> datetime:
            raise RuntimeError("wall clock boom")

        coord_boom = CellCoordinator(clock=boom_clock)
        coord_boom.mark_safe_idle()
        with pytest.raises(RuntimeError, match="wall clock boom"):
            coord_boom.submit_command(
                _make_command(CommandAction.LOAD_JOB, "c_boom", seq=1)
            )


class TestNominalWorkflow:
    """Nominal command orchestration sequence through submit_command."""

    def test_full_nominal_workflow(self) -> None:
        executed: list[tuple[CommandAction, str]] = []

        def handler(cmd: CellCommand) -> None:
            executed.append((cmd.action, cmd.decision_id))

        coord = CellCoordinator(
            action_handlers={
                CommandAction.SCAN: handler,
                CommandAction.ROTATE_FIXTURE: handler,
                CommandAction.EXECUTE_WELD: handler,
            },
            clock=_FakeClock(),
        )
        assert isinstance(coord.state_machine, CellStateMachine)
        assert coord.current_state == CellState.INITIALIZING
        assert coord.active_job_id is None
        assert coord.cache_size == 0

        coord.mark_safe_idle(reason="self-test passed", command_id="cmd_boot")
        assert coord.current_state == CellState.SAFE_IDLE

        load_res = coord.submit_command(
            _make_command(CommandAction.LOAD_JOB, "cmd_load", seq=1, job_id="job_42")
        )
        assert isinstance(load_res, CommandResult)
        assert load_res.ack.status == CommandStatus.COMPLETED
        assert load_res.decision_id == "cmd_load"
        assert load_res.idempotent_replay is False
        assert load_res.fault_code == FaultCode.NONE
        assert load_res.cell_state == CellState.READY
        assert coord.active_job_id == "job_42"
        assert len(load_res.transition_records) == 1

        scan_res = coord.submit_command(
            _make_command(CommandAction.SCAN, "cmd_scan", seq=2)
        )
        assert scan_res.ack.status == CommandStatus.COMPLETED
        assert scan_res.cell_state == CellState.READY
        assert scan_res.idempotent_replay is False

        coord.set_robot_safe_clearance(True)
        assert coord.is_robot_at_safe_clearance() is True
        rot_res = coord.submit_command(
            _make_command(
                CommandAction.ROTATE_FIXTURE,
                "cmd_rotate",
                seq=3,
                target_fixture_angle_rad=1.57,
            )
        )
        assert rot_res.ack.status == CommandStatus.COMPLETED
        assert rot_res.cell_state == CellState.READY
        assert rot_res.idempotent_replay is False

        weld_res = coord.submit_command(
            _make_command(
                CommandAction.EXECUTE_WELD,
                "cmd_weld",
                seq=4,
                trajectory_ref="traj_seam_01",
            )
        )
        assert weld_res.ack.status == CommandStatus.COMPLETED
        assert weld_res.cell_state == CellState.COMPLETE
        assert weld_res.idempotent_replay is False

        assert executed == [
            (CommandAction.SCAN, "cmd_scan"),
            (CommandAction.ROTATE_FIXTURE, "cmd_rotate"),
            (CommandAction.EXECUTE_WELD, "cmd_weld"),
        ]
        assert coord.robot_lock_status.held is False
        assert coord.fixture_lock_status.held is False


class TestIdempotencyCache:
    """Idempotent replay, conflict detection across all fingerprint fields, LRU & TTL."""

    def test_duplicate_command_replays_cached_ack_without_side_effects(self) -> None:
        coord, calls = _setup_ready_coordinator()
        cmd = _make_command(CommandAction.SCAN, "cmd_scan_dup", seq=2)

        first = coord.submit_command(cmd)
        history_len_after_first = len(coord.state_machine.history)
        assert first.ack.status == CommandStatus.COMPLETED
        assert first.idempotent_replay is False
        assert len(calls) == 1

        replay = coord.submit_command(cmd)
        assert replay.idempotent_replay is True
        assert replay.fault_code == FaultCode.DUPLICATE_COMMAND
        assert replay.transition_records == ()
        assert replay.ack.decision_id == first.ack.decision_id
        assert replay.ack.status == first.ack.status
        assert replay.ack.message == first.ack.message
        assert len(calls) == 1
        assert len(coord.state_machine.history) == history_len_after_first

    @pytest.mark.parametrize(
        ("base_kwargs", "conflict_kwargs"),
        [
            (
                {"action": CommandAction.LOAD_JOB, "job_id": "job_a"},
                {"action": CommandAction.LOAD_JOB, "job_id": "job_b"},
            ),
            (
                {"action": CommandAction.EXECUTE_WELD, "trajectory_ref": "traj_a"},
                {"action": CommandAction.EXECUTE_WELD, "trajectory_ref": "traj_b"},
            ),
            (
                {"action": CommandAction.ROTATE_FIXTURE, "target_fixture_angle_rad": 0.5},
                {"action": CommandAction.ROTATE_FIXTURE, "target_fixture_angle_rad": 1.0},
            ),
            (
                {"action": CommandAction.RESET_FAULT, "human_confirmed": False},
                {"action": CommandAction.RESET_FAULT, "human_confirmed": True},
            ),
            (
                {"action": CommandAction.SCAN, "source": "team1"},
                {"action": CommandAction.SCAN, "source": "team2"},
            ),
            (
                {"action": CommandAction.SCAN, "frame_id": "robot_base"},
                {"action": CommandAction.SCAN, "frame_id": "world"},
            ),
            (
                {"action": CommandAction.SCAN, "timeout_s": 5.0},
                {"action": CommandAction.SCAN, "timeout_s": 10.0},
            ),
            (
                {"action": CommandAction.SCAN, "metadata": {"flag": True}},
                {"action": CommandAction.SCAN, "metadata": {"flag": 1}},
            ),
        ],
    )
    def test_conflicting_payload_same_decision_id_rejected_without_overwriting(
        self,
        base_kwargs: dict[str, Any],
        conflict_kwargs: dict[str, Any],
    ) -> None:
        coord, _ = _setup_ready_coordinator()
        original = _make_command(decision_id="cmd_shared", seq=2, **base_kwargs)
        first = coord.submit_command(original)
        assert first.idempotent_replay is False

        conflicting = _make_command(decision_id="cmd_shared", seq=2, **conflict_kwargs)
        conflict_res = coord.submit_command(conflicting)
        assert conflict_res.ack.status == CommandStatus.FAILED
        assert conflict_res.fault_code == FaultCode.DUPLICATE_COMMAND
        assert conflict_res.idempotent_replay is False
        assert conflict_res.transition_records == ()

        replay = coord.submit_command(original)
        assert replay.idempotent_replay is True
        assert replay.fault_code == FaultCode.DUPLICATE_COMMAND
        assert replay.ack.status == first.ack.status

    def test_failed_command_replay_returns_cached_failure(self) -> None:
        coord, calls = _setup_ready_coordinator()
        bad_rot = _make_command(
            CommandAction.ROTATE_FIXTURE,
            "cmd_rot_fail",
            seq=2,
            target_fixture_angle_rad=0.5,
        )
        first = coord.submit_command(bad_rot)
        assert first.ack.status == CommandStatus.FAILED
        assert first.fault_code == FaultCode.ROBOT_NOT_READY
        assert first.idempotent_replay is False
        assert len(calls) == 0

        coord.set_robot_safe_clearance(True)
        replay = coord.submit_command(bad_rot)
        assert replay.idempotent_replay is True
        assert replay.ack.status == CommandStatus.FAILED
        assert replay.fault_code == FaultCode.DUPLICATE_COMMAND
        assert replay.ack.fault_code == first.ack.fault_code
        assert replay.transition_records == ()
        assert len(calls) == 0

    def test_lru_eviction_by_max_cache_size(self) -> None:
        calls: list[str] = []
        coord = CellCoordinator(
            max_cache_size=2,
            action_handlers={
                CommandAction.SCAN: lambda c: calls.append(c.decision_id),
            },
        )
        coord.mark_safe_idle()
        coord.submit_command(
            _make_command(CommandAction.LOAD_JOB, "id_load", seq=1, job_id="j1")
        )
        scan_a = _make_command(CommandAction.SCAN, "id_scan_a", seq=2)
        coord.submit_command(scan_a)
        assert coord.cache_size == 2

        scan_b = _make_command(CommandAction.SCAN, "id_scan_b", seq=3)
        coord.submit_command(scan_b)
        assert coord.cache_size == 2

        rep_a = coord.submit_command(scan_a)
        assert rep_a.idempotent_replay is True

        scan_c = _make_command(CommandAction.SCAN, "id_scan_c", seq=4)
        coord.submit_command(scan_c)
        assert coord.cache_size == 2

        assert coord.submit_command(scan_a).idempotent_replay is True

        before = len(calls)
        fresh_b = coord.submit_command(scan_b)
        assert fresh_b.idempotent_replay is False
        assert len(calls) == before + 1

    def test_ttl_expiration_exact_boundary_and_cache_size_pruning(self) -> None:
        mono = _FakeMonotonic(100.0)
        coord, calls = _setup_ready_coordinator(
            cache_ttl_s=10.0,
            monotonic_clock=mono,
        )
        scan = _make_command(CommandAction.SCAN, "id_ttl", seq=2)
        assert coord.submit_command(scan).idempotent_replay is False
        assert coord.cache_size == 2
        assert len(calls) == 1

        mono.advance(9.99)
        assert coord.submit_command(scan).idempotent_replay is True
        assert len(calls) == 1

        mono.advance(0.01)  # exact elapsed == 10.0s TTL -> expired
        assert coord.cache_size == 0
        expired = coord.submit_command(scan)
        assert expired.idempotent_replay is False
        assert expired.ack.status == CommandStatus.COMPLETED
        assert len(calls) == 2

    def test_cache_ttl_none_never_expires(self) -> None:
        mono = _FakeMonotonic(100.0)
        coord, calls = _setup_ready_coordinator(
            cache_ttl_s=None,
            monotonic_clock=mono,
        )
        scan = _make_command(CommandAction.SCAN, "id_forever", seq=2)
        assert coord.submit_command(scan).idempotent_replay is False
        mono.advance(1_000_000.0)
        assert coord.cache_size == 2
        assert coord.submit_command(scan).idempotent_replay is True
        assert len(calls) == 1


class TestResourceLocksAndClearance:
    """Safe clearance fail-closed semantics, TOCTOU defenses, and lock exclusion."""

    def test_default_clearance_is_false_and_blocks_rotate_fixture(self) -> None:
        coord, calls = _setup_ready_coordinator()
        assert coord.is_robot_at_safe_clearance() is False

        res = coord.submit_command(
            _make_command(
                CommandAction.ROTATE_FIXTURE,
                "cmd_rot_blocked",
                seq=2,
                target_fixture_angle_rad=1.0,
            )
        )
        assert res.ack.status == CommandStatus.FAILED
        assert res.fault_code == FaultCode.ROBOT_NOT_READY
        assert coord.current_state == CellState.READY
        assert calls == []
        assert coord.fixture_lock_status.held is False

    def test_scan_clears_prior_safe_clearance_until_reconfirmed(self) -> None:
        coord, _ = _setup_ready_coordinator()
        coord.set_robot_safe_clearance(True)
        assert coord.is_robot_at_safe_clearance() is True

        scan_res = coord.submit_command(
            _make_command(CommandAction.SCAN, "cmd_scan_reset_clr", seq=2)
        )
        assert scan_res.ack.status == CommandStatus.COMPLETED
        assert coord.is_robot_at_safe_clearance() is False

        rot_blocked = coord.submit_command(
            _make_command(CommandAction.ROTATE_FIXTURE, "cmd_rot_needs_reconfirm", seq=3)
        )
        assert rot_blocked.ack.status == CommandStatus.FAILED
        assert rot_blocked.fault_code == FaultCode.ROBOT_NOT_READY

        coord.set_robot_safe_clearance(True)
        rot_ok = coord.submit_command(
            _make_command(CommandAction.ROTATE_FIXTURE, "cmd_rot_reconfirmed", seq=4)
        )
        assert rot_ok.ack.status == CommandStatus.COMPLETED

    @pytest.mark.parametrize(
        "checker",
        [
            lambda: False,
            lambda: 1,
            lambda: "true",
            lambda: None,
            lambda: (_ for _ in ()).throw(RuntimeError("checker failed")),
        ],
    )
    def test_clearance_checker_non_true_or_exception_fails_closed(
        self,
        checker: Any,
    ) -> None:
        coord, calls = _setup_ready_coordinator(clearance_checker=checker)
        coord.set_robot_safe_clearance(True)
        assert coord.is_robot_at_safe_clearance() is False

        res = coord.submit_command(
            _make_command(
                CommandAction.ROTATE_FIXTURE,
                "cmd_rot_checker_fail",
                seq=2,
                target_fixture_angle_rad=1.0,
            )
        )
        assert res.ack.status == CommandStatus.FAILED
        assert res.fault_code == FaultCode.ROBOT_NOT_READY
        assert calls == []

    def test_direct_acquire_fixture_lock_with_raising_and_reentrant_checker(
        self,
    ) -> None:
        coord_err = CellCoordinator(
            clearance_checker=lambda: (_ for _ in ()).throw(RuntimeError("boom"))
        )
        coord_err.mark_safe_idle()
        with pytest.raises(ResourceLockError) as exc_info:
            with coord_err.acquire_fixture_lock("cmd_f_err"):
                pass
        assert exc_info.value.fault_code == FaultCode.ROBOT_NOT_READY
        assert coord_err.fixture_lock_status.held is False

        # Re-entrant clearance checker calling coordinator public API.
        holder: dict[str, CellCoordinator] = {}

        def reentrant_checker() -> bool:
            _ = holder["coord"].robot_lock_status
            holder["coord"].set_robot_safe_clearance(False)
            return True

        coord_re = CellCoordinator(clearance_checker=reentrant_checker)
        holder["coord"] = coord_re
        coord_re.mark_safe_idle()
        with pytest.raises(ResourceLockError):
            with coord_re.acquire_fixture_lock("cmd_f_re"):
                pass
        assert coord_re.fixture_lock_status.held is False

    def test_clearance_toctou_race_on_rotate_and_resume(self) -> None:
        # TOCTOU during ROTATE_FIXTURE: clearance changes inside checker.
        coord_holder: dict[str, CellCoordinator] = {}

        def mutating_checker() -> bool:
            coord_holder["coord"].set_robot_safe_clearance(False)
            return True

        coord, calls = _setup_ready_coordinator(clearance_checker=mutating_checker)
        coord_holder["coord"] = coord
        coord.set_robot_safe_clearance(True)
        res = coord.submit_command(
            _make_command(CommandAction.ROTATE_FIXTURE, "cmd_toctou_rot", seq=2)
        )
        assert res.ack.status == CommandStatus.FAILED
        assert res.fault_code == FaultCode.ROBOT_NOT_READY
        assert calls == []

        # TOCTOU during RESUME of ROTATING_FIXTURE with clearance_checker is None.
        fsm = CellStateMachine(initial_state=CellState.ROTATING_FIXTURE)
        fsm.pause(reason="pause mid rot", command_id="cmd_p_toctou")
        res_coord_holder: dict[str, CellCoordinator] = {}

        def drop_clearance_on_recovery(_cmd: CellCommand) -> bool:
            res_coord_holder["coord"].set_robot_safe_clearance(False)
            return True

        res_coord = CellCoordinator(
            state_machine=fsm,
            recovery_checker=drop_clearance_on_recovery,
        )
        res_coord_holder["coord"] = res_coord
        res_coord.set_robot_safe_clearance(True)
        blocked = res_coord.submit_command(
            _make_command(CommandAction.RESUME, "cmd_r_toctou", seq=1)
        )
        assert blocked.ack.status == CommandStatus.FAILED
        assert blocked.fault_code == FaultCode.ROBOT_NOT_READY
        assert res_coord.current_state == CellState.PAUSED

    def test_locks_rejected_in_fault_state(self) -> None:
        coord, _ = _setup_ready_coordinator()
        coord.set_robot_safe_clearance(True)
        coord.trigger_fault(FaultCode.ESTOP_ACTIVE, "estop", command_id="cmd_estop")
        assert coord.current_state == CellState.FAULT

        with pytest.raises(ResourceLockError):
            with coord.acquire_robot_lock("cmd_r_fault"):
                pass
        with pytest.raises(ResourceLockError):
            with coord.acquire_fixture_lock("cmd_f_fault"):
                pass
        assert coord.robot_lock_status.held is False
        assert coord.fixture_lock_status.held is False

    def test_robot_and_fixture_locks_mutual_exclusion_and_snapshot(self) -> None:
        coord, _ = _setup_ready_coordinator(clearance_checker=lambda: True)
        coord.set_robot_safe_clearance(True)
        assert coord.is_robot_at_safe_clearance() is True

        with coord.acquire_robot_lock("cmd_r1", operation="scan_motion"):
            r_status = coord.robot_lock_status
            assert isinstance(r_status, ResourceLockStatus)
            assert r_status.held is True
            assert r_status.owner_command_id == "cmd_r1"
            assert r_status.operation == "scan_motion"
            assert r_status.acquired_at is not None

            assert coord.is_robot_at_safe_clearance() is False
            with pytest.raises(ResourceLockError):
                with coord.acquire_robot_lock("cmd_r2"):
                    pass
            with pytest.raises(ResourceLockError):
                with coord.acquire_fixture_lock("cmd_f1"):
                    pass

            rot_res = coord.submit_command(
                _make_command(
                    CommandAction.ROTATE_FIXTURE,
                    "cmd_rot_while_robot_locked",
                    seq=2,
                )
            )
            assert rot_res.ack.status == CommandStatus.FAILED
            assert rot_res.fault_code == FaultCode.ROBOT_NOT_READY

            snap = coord.locks_snapshot()
            assert "robot_lock" in snap
            assert "fixture_lock" in snap
            assert snap["robot_lock"].held is True
            assert snap["fixture_lock"].held is False

        assert coord.robot_lock_status.held is False
        assert coord.robot_lock_status.owner_command_id is None
        # Releasing robot_lock leaves _robot_safe_clearance cleared; clearance_checker=lambda: True overrides.
        assert coord.is_robot_at_safe_clearance() is True

        with coord.acquire_fixture_lock("cmd_f2", operation="index_180"):
            f_status = coord.fixture_lock_status
            assert f_status.held is True
            assert f_status.owner_command_id == "cmd_f2"
            assert f_status.operation == "index_180"
            assert f_status.acquired_at is not None

            with pytest.raises(ResourceLockError):
                with coord.acquire_robot_lock("cmd_r3"):
                    pass
            with pytest.raises(ResourceLockError):
                with coord.acquire_fixture_lock("cmd_f3"):
                    pass

        assert coord.fixture_lock_status.held is False
        assert coord.fixture_lock_status.owner_command_id is None


class TestIllegalStatesAndLockCleanup:
    """Illegal-state rejections for all commands and lock release guarantees."""

    @pytest.mark.parametrize(
        "state",
        [s for s in CellState if s != CellState.SAFE_IDLE],
    )
    def test_load_job_rejected_from_all_non_safe_idle_states(
        self,
        state: CellState,
    ) -> None:
        if state == CellState.PAUSED:
            fsm = CellStateMachine(initial_state=CellState.READY)
            fsm.pause(reason="p", command_id="cp")
        elif state == CellState.FAULT:
            fsm = CellStateMachine(initial_state=CellState.SAFE_IDLE)
            fsm.enter_fault(FaultCode.ESTOP_ACTIVE, reason="f", command_id="cf")
        else:
            fsm = CellStateMachine(initial_state=state)
        coord = CellCoordinator(state_machine=fsm)
        res = coord.submit_command(
            _make_command(CommandAction.LOAD_JOB, f"cmd_lj_{state.value}", job_id="job_bad")
        )
        assert res.ack.status == CommandStatus.FAILED
        assert res.fault_code == FaultCode.ILLEGAL_TRANSITION
        assert coord.current_state == state
        assert coord.active_job_id is None

    def test_load_job_rejected_mid_scan_and_mid_rotate_preserves_active_job(
        self,
    ) -> None:
        for action in (CommandAction.SCAN, CommandAction.ROTATE_FIXTURE):
            coord_holder: dict[str, CellCoordinator] = {}
            mid_results: list[CommandResult] = []

            def mid_handler(_cmd: CellCommand) -> None:
                c = coord_holder["coord"]
                mid_results.append(
                    c.submit_command(
                        _make_command(
                            CommandAction.LOAD_JOB,
                            f"cmd_mid_lj_{action.value}",
                            seq=99,
                            job_id="job_intruder",
                        )
                    )
                )

            coord, _ = _setup_ready_coordinator(
                action_handlers={action: mid_handler},
            )
            coord_holder["coord"] = coord
            coord.set_robot_safe_clearance(True)
            res = coord.submit_command(_make_command(action, f"cmd_op_{action.value}", seq=2))
            assert res.ack.status == CommandStatus.COMPLETED
            assert len(mid_results) == 1
            assert mid_results[0].ack.status == CommandStatus.FAILED
            assert coord.active_job_id == "job_1"

    def test_pause_and_abort_rejected_while_exclusive_lock_held(self) -> None:
        coord_holder: dict[str, CellCoordinator] = {}
        mid_pause: list[CommandResult] = []
        mid_abort: list[CommandResult] = []

        def slow_scan(_cmd: CellCommand) -> None:
            c = coord_holder["coord"]
            mid_pause.append(
                c.submit_command(_make_command(CommandAction.PAUSE, "cmd_p_mid", seq=10))
            )
            mid_abort.append(
                c.submit_command(_make_command(CommandAction.ABORT, "cmd_a_mid", seq=11))
            )

        coord, _ = _setup_ready_coordinator(
            action_handlers={CommandAction.SCAN: slow_scan},
        )
        coord_holder["coord"] = coord
        res = coord.submit_command(_make_command(CommandAction.SCAN, "cmd_scan_ok", seq=2))
        assert res.ack.status == CommandStatus.COMPLETED
        assert mid_pause[0].ack.status == CommandStatus.FAILED
        assert mid_pause[0].fault_code == FaultCode.ROBOT_NOT_READY
        assert mid_abort[0].ack.status == CommandStatus.FAILED
        assert mid_abort[0].fault_code == FaultCode.ROBOT_NOT_READY
        assert coord.active_job_id == "job_1"

    @pytest.mark.parametrize(
        "action",
        [
            CommandAction.SCAN,
            CommandAction.ROTATE_FIXTURE,
            CommandAction.EXECUTE_WELD,
            CommandAction.PAUSE,
            CommandAction.RESUME,
            CommandAction.RESET_FAULT,
            CommandAction.ABORT,
        ],
    )
    def test_actions_rejected_in_initializing_state(self, action: CommandAction) -> None:
        coord = CellCoordinator()
        coord.set_robot_safe_clearance(True)
        res = coord.submit_command(_make_command(action, f"cmd_init_{action.value}"))
        assert res.ack.status == CommandStatus.FAILED
        assert res.fault_code == FaultCode.ILLEGAL_TRANSITION
        assert coord.current_state == CellState.INITIALIZING

    def test_context_manager_releases_locks_on_exception(self) -> None:
        coord, _ = _setup_ready_coordinator()
        with pytest.raises(RuntimeError, match="robot boom"):
            with coord.acquire_robot_lock("cmd_err_r"):
                raise RuntimeError("robot boom")
        assert coord.robot_lock_status.held is False

        coord.set_robot_safe_clearance(True)
        with pytest.raises(RuntimeError, match="fixture boom"):
            with coord.acquire_fixture_lock("cmd_err_f"):
                raise RuntimeError("fixture boom")
        assert coord.fixture_lock_status.held is False

    def test_action_handler_exception_releases_lock_faults_and_caches_failure(
        self,
    ) -> None:
        attempts = 0

        def failing_scan(_cmd: CellCommand) -> None:
            nonlocal attempts
            attempts += 1
            raise RuntimeError("scanner hw failure")

        coord, _ = _setup_ready_coordinator(
            action_handlers={CommandAction.SCAN: failing_scan},
        )
        cmd = _make_command(CommandAction.SCAN, "cmd_scan_boom", seq=2)
        res = coord.submit_command(cmd)
        assert res.ack.status == CommandStatus.FAILED
        assert res.cell_state == CellState.FAULT
        assert coord.current_state == CellState.FAULT
        assert coord.robot_lock_status.held is False
        assert coord.fixture_lock_status.held is False
        assert attempts == 1

        replay = coord.submit_command(cmd)
        assert replay.idempotent_replay is True
        assert replay.ack.status == CommandStatus.FAILED
        assert attempts == 1

    def test_trigger_fault_resets_clearance_and_enters_fault(self) -> None:
        coord, _ = _setup_ready_coordinator()
        coord.set_robot_safe_clearance(True)
        assert coord.is_robot_at_safe_clearance() is True

        coord.trigger_fault(
            FaultCode.ESTOP_ACTIVE,
            "estop tripped",
            command_id="cmd_estop_src",
        )
        assert coord.current_state == CellState.FAULT
        assert coord.state_machine.active_fault == FaultCode.ESTOP_ACTIVE
        assert coord.is_robot_at_safe_clearance() is False
        assert coord.robot_lock_status.held is False
        assert coord.fixture_lock_status.held is False


class TestPauseResumeResetAndAbort:
    """PAUSE, RESUME, RESET_FAULT, and ABORT coordination rules."""

    @pytest.mark.parametrize(
        "recovery_checker",
        [
            None,
            lambda _cmd: False,
            lambda _cmd: 1,
            lambda _cmd: "yes",
            lambda _cmd: [True],
            lambda _cmd: (_ for _ in ()).throw(RuntimeError("check exploded")),
        ],
    )
    def test_resume_fails_closed_without_strict_true_checker(
        self,
        recovery_checker: Any,
    ) -> None:
        coord, _ = _setup_ready_coordinator(recovery_checker=recovery_checker)
        p_res = coord.submit_command(
            _make_command(CommandAction.PAUSE, "cmd_pause", seq=2)
        )
        assert p_res.ack.status == CommandStatus.COMPLETED
        assert coord.current_state == CellState.PAUSED

        r_res = coord.submit_command(
            _make_command(CommandAction.RESUME, "cmd_resume", seq=3)
        )
        assert r_res.ack.status == CommandStatus.FAILED
        assert coord.current_state == CellState.PAUSED

    def test_resume_succeeds_with_true_recovery_checker(self) -> None:
        coord, _ = _setup_ready_coordinator(recovery_checker=lambda _cmd: True)
        coord.submit_command(_make_command(CommandAction.PAUSE, "cmd_p", seq=2))
        assert coord.current_state == CellState.PAUSED

        res = coord.submit_command(_make_command(CommandAction.RESUME, "cmd_r", seq=3))
        assert res.ack.status == CommandStatus.COMPLETED
        assert coord.current_state == CellState.READY

    def test_resume_from_rotating_fixture_checks_safe_clearance(self) -> None:
        fsm = CellStateMachine(initial_state=CellState.ROTATING_FIXTURE)
        fsm.pause(reason="paused mid-rotation", command_id="cmd_p_rot")
        coord = CellCoordinator(
            state_machine=fsm,
            recovery_checker=lambda _cmd: True,
        )
        blocked = coord.submit_command(
            _make_command(CommandAction.RESUME, "cmd_r_rot_blocked", seq=1)
        )
        assert blocked.ack.status == CommandStatus.FAILED
        assert blocked.fault_code == FaultCode.ROBOT_NOT_READY
        assert coord.current_state == CellState.PAUSED

        coord.set_robot_safe_clearance(True)
        allowed = coord.submit_command(
            _make_command(CommandAction.RESUME, "cmd_r_rot_ok", seq=2)
        )
        assert allowed.ack.status == CommandStatus.COMPLETED
        assert coord.current_state == CellState.ROTATING_FIXTURE

    def test_reset_fault_enforces_human_confirm_verifier_and_fresh_command(
        self,
    ) -> None:
        coord, _ = _setup_ready_coordinator(
            max_cache_size=2,
            safety_verifier=lambda _cmd: True,
        )
        assert coord.active_job_id == "job_1"

        # Trigger fault via a real submitted command that fails mid-handler so its ID enters _cache.
        def fault_scan(cmd: CellCommand) -> None:
            coord.trigger_fault(
                FaultCode.ESTOP_ACTIVE,
                "estop hit",
                command_id=cmd.decision_id,
            )

        coord._action_handlers[CommandAction.SCAN] = fault_scan
        trig_res = coord.submit_command(
            _make_command(CommandAction.SCAN, "cmd_stale_trigger", seq=2)
        )
        assert trig_res.ack.status == CommandStatus.FAILED
        assert trig_res.fault_code == FaultCode.ESTOP_ACTIVE
        assert coord.current_state == CellState.FAULT

        # Reject without human_confirmed=True.
        res_no_confirm = coord.submit_command(
            _make_command(
                CommandAction.RESET_FAULT,
                "cmd_reset_no_confirm",
                seq=3,
                human_confirmed=False,
                source="operator_1",
            )
        )
        assert res_no_confirm.ack.status == CommandStatus.FAILED
        assert res_no_confirm.fault_code == FaultCode.ILLEGAL_TRANSITION
        assert coord.current_state == CellState.FAULT

        # Evict cmd_stale_trigger from coordinator's bounded LRU cache.
        coord.submit_command(_make_command(CommandAction.ABORT, "cmd_evict_1", seq=4))
        coord.submit_command(_make_command(CommandAction.ABORT, "cmd_evict_2", seq=5))
        assert coord.cache_size == 2

        # FSM-level blocked set must still reject the evicted stale trigger command_id.
        res_stale = coord.submit_command(
            _make_command(
                CommandAction.RESET_FAULT,
                "cmd_stale_trigger",
                seq=6,
                human_confirmed=True,
                source="operator_1",
            )
        )
        assert res_stale.ack.status == CommandStatus.FAILED
        assert res_stale.fault_code == FaultCode.ILLEGAL_TRANSITION
        assert coord.current_state == CellState.FAULT

        # Fresh command succeeds, attributes operator from command.source, and clears active_job_id.
        res_ok = coord.submit_command(
            _make_command(
                CommandAction.RESET_FAULT,
                "cmd_reset_fresh",
                seq=7,
                human_confirmed=True,
                source="operator_1",
            )
        )
        assert res_ok.ack.status == CommandStatus.COMPLETED
        assert coord.current_state == CellState.SAFE_IDLE
        assert coord.state_machine.active_fault == FaultCode.NONE
        assert coord.active_job_id is None
        assert res_ok.transition_records[-1].operator_id == "operator_1"

    @pytest.mark.parametrize(
        "verifier",
        [
            None,
            lambda _cmd: False,
            lambda _cmd: 1,
            lambda _cmd: "yes",
            lambda _cmd: [True],
            lambda _cmd: (_ for _ in ()).throw(RuntimeError("verifier crash")),
        ],
    )
    def test_reset_fault_fails_closed_on_bad_safety_verifier(
        self,
        verifier: Any,
    ) -> None:
        coord, _ = _setup_ready_coordinator(safety_verifier=verifier)
        coord.trigger_fault(
            FaultCode.PLC_SAFETY_FAULT,
            "plc trip",
            command_id="cmd_plc_trip",
        )
        res = coord.submit_command(
            _make_command(
                CommandAction.RESET_FAULT,
                "cmd_reset_bad_verifier",
                seq=2,
                human_confirmed=True,
                source="operator_1",
            )
        )
        assert res.ack.status == CommandStatus.FAILED
        assert res.fault_code == FaultCode.PLC_SAFETY_FAULT
        assert coord.current_state == CellState.FAULT

    def test_abort_blocked_from_fault_and_clears_active_job_from_valid_states(
        self,
    ) -> None:
        coord_fault, _ = _setup_ready_coordinator()
        coord_fault.trigger_fault(FaultCode.ESTOP_ACTIVE, "estop", command_id="f1")
        abort_fault = coord_fault.submit_command(
            _make_command(CommandAction.ABORT, "cmd_abort_fault", seq=2)
        )
        assert abort_fault.ack.status == CommandStatus.FAILED
        assert abort_fault.fault_code == FaultCode.ILLEGAL_TRANSITION
        assert coord_fault.current_state == CellState.FAULT
        with pytest.raises(FaultRecoveryError):
            coord_fault.state_machine.transition_to(
                CellState.SAFE_IDLE,
                reason="must remain blocked",
            )

        coord_ready, _ = _setup_ready_coordinator()
        assert coord_ready.active_job_id == "job_1"
        res_ready = coord_ready.submit_command(
            _make_command(CommandAction.ABORT, "cmd_abort_ready", seq=2)
        )
        assert res_ready.ack.status == CommandStatus.COMPLETED
        assert coord_ready.current_state == CellState.SAFE_IDLE
        assert coord_ready.active_job_id is None

        coord_paused, _ = _setup_ready_coordinator()
        coord_paused.submit_command(
            _make_command(CommandAction.PAUSE, "cmd_pause_for_abort", seq=2)
        )
        res_paused = coord_paused.submit_command(
            _make_command(CommandAction.ABORT, "cmd_abort_paused", seq=3)
        )
        assert res_paused.ack.status == CommandStatus.COMPLETED
        assert coord_paused.current_state == CellState.SAFE_IDLE
        assert coord_paused.active_job_id is None

        coord_complete, _ = _setup_ready_coordinator()
        weld_res = coord_complete.submit_command(
            _make_command(
                CommandAction.EXECUTE_WELD,
                "cmd_weld_done",
                seq=2,
                trajectory_ref="traj_ok",
            )
        )
        assert weld_res.cell_state == CellState.COMPLETE
        res_complete = coord_complete.submit_command(
            _make_command(CommandAction.ABORT, "cmd_abort_complete", seq=3)
        )
        assert res_complete.ack.status == CommandStatus.COMPLETED
        assert coord_complete.current_state == CellState.SAFE_IDLE
        assert coord_complete.active_job_id is None


class TestSafetyGateHook:
    """Phase 4 safety_gate_hook extension point."""

    def test_safety_gate_hook_none_allows_command(self) -> None:
        coord, calls = _setup_ready_coordinator(safety_gate_hook=lambda _cmd: None)
        coord.set_robot_safe_clearance(True)
        res = coord.submit_command(
            _make_command(CommandAction.ROTATE_FIXTURE, "cmd_gate_pass", seq=2)
        )
        assert res.ack.status == CommandStatus.COMPLETED
        assert len(calls) == 1

    @pytest.mark.parametrize(
        "action",
        [CommandAction.ROTATE_FIXTURE, CommandAction.EXECUTE_WELD],
    )
    @pytest.mark.parametrize(
        "hook",
        [
            lambda _cmd: False,
            lambda _cmd: "bad_verdict",
            lambda _cmd: (FaultCode.NONE, "invalid none code"),
            lambda _cmd: (FaultCode.CLAMP_INTERLOCK_OPEN,),
            lambda _cmd: (_ for _ in ()).throw(RuntimeError("gate error")),
        ],
    )
    def test_safety_gate_hook_invalid_or_raising_fails_closed(
        self,
        action: CommandAction,
        hook: Any,
    ) -> None:
        coord, calls = _setup_ready_coordinator(safety_gate_hook=hook)
        coord.set_robot_safe_clearance(True)
        history_before = len(coord.state_machine.history)

        res = coord.submit_command(
            _make_command(action, f"cmd_gated_{action.value}", seq=2)
        )
        assert res.ack.status == CommandStatus.FAILED
        assert res.fault_code == FaultCode.PLC_SAFETY_FAULT
        assert coord.current_state == CellState.READY
        assert coord.robot_lock_status.held is False
        assert coord.fixture_lock_status.held is False
        assert len(coord.state_machine.history) == history_before
        assert calls == []

    def test_safety_gate_hook_propagates_fault_code_tuple(self) -> None:
        coord, calls = _setup_ready_coordinator(
            safety_gate_hook=lambda _cmd: (
                FaultCode.CLAMP_INTERLOCK_OPEN,
                "clamp interlock open",
            )
        )
        coord.set_robot_safe_clearance(True)
        res = coord.submit_command(
            _make_command(CommandAction.ROTATE_FIXTURE, "cmd_gate_tuple", seq=2)
        )
        assert res.ack.status == CommandStatus.FAILED
        assert res.fault_code == FaultCode.CLAMP_INTERLOCK_OPEN
        assert calls == []


class TestCoordinatorConcurrency:
    """Concurrency tests for duplicate idempotency, faults, and lock overlap."""

    def test_concurrent_fault_during_action_handler(self) -> None:
        entered = threading.Event()
        proceed = threading.Event()
        coord_ref: dict[str, CellCoordinator] = {}

        def slow_weld(_cmd: CellCommand) -> None:
            entered.set()
            proceed.wait(timeout=5.0)

        coord, _ = _setup_ready_coordinator(
            action_handlers={CommandAction.EXECUTE_WELD: slow_weld},
        )
        coord_ref["coord"] = coord

        results: list[CommandResult] = []

        def run_weld() -> None:
            results.append(
                coord_ref["coord"].submit_command(
                    _make_command(
                        CommandAction.EXECUTE_WELD,
                        "cmd_weld_interrupted",
                        seq=2,
                        trajectory_ref="traj_slow",
                    )
                )
            )

        weld_thread = threading.Thread(target=run_weld)
        weld_thread.start()
        assert entered.wait(timeout=5.0)

        coord.trigger_fault(
            FaultCode.ESTOP_ACTIVE,
            "estop during weld",
            command_id="cmd_estop_mid_weld",
        )
        coord.state_machine.acknowledge_fault(
            operator_id="op_1",
            reason="ack mid handler",
            command_id="cmd_ack_mid",
            human_confirmed=True,
        )
        proceed.set()
        weld_thread.join(timeout=5.0)
        assert not weld_thread.is_alive()

        assert coord.current_state == CellState.FAULT
        assert coord.state_machine.active_fault == FaultCode.ESTOP_ACTIVE
        assert coord.state_machine.fault_acknowledged is True
        assert coord.robot_lock_status.held is False
        assert coord.fixture_lock_status.held is False
        assert coord.is_robot_at_safe_clearance() is False
        assert len(results) == 1
        assert results[0].ack.status == CommandStatus.FAILED
        assert results[0].fault_code == FaultCode.ESTOP_ACTIVE

    def test_concurrent_duplicate_decision_id_executes_exactly_once(self) -> None:
        counter_lock = threading.Lock()
        exec_count = 0

        def slow_scan(_cmd: CellCommand) -> None:
            nonlocal exec_count
            time.sleep(0.05)
            with counter_lock:
                exec_count += 1

        coord, _ = _setup_ready_coordinator(
            action_handlers={CommandAction.SCAN: slow_scan},
        )
        cmd = _make_command(CommandAction.SCAN, "cmd_concurrent_dup", seq=2)
        num_threads = 8
        barrier = threading.Barrier(num_threads)
        results: list[CommandResult] = []
        results_lock = threading.Lock()

        def worker() -> None:
            barrier.wait(timeout=5.0)
            res = coord.submit_command(cmd)
            with results_lock:
                results.append(res)

        threads = [threading.Thread(target=worker) for _ in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
            assert not t.is_alive()

        assert exec_count == 1
        assert len(results) == num_threads
        completed = [r for r in results if r.ack.status == CommandStatus.COMPLETED]
        failed_dups = [r for r in results if r.ack.status == CommandStatus.FAILED]
        assert len(completed) == 1
        assert completed[0].idempotent_replay is False
        assert len(failed_dups) == num_threads - 1
        assert all(
            r.fault_code == FaultCode.DUPLICATE_COMMAND and r.idempotent_replay is False
            for r in failed_dups
        )
        assert coord.robot_lock_status.held is False
        assert coord.fixture_lock_status.held is False

        post_replay = coord.submit_command(cmd)
        assert post_replay.idempotent_replay is True
        assert post_replay.ack.status == CommandStatus.COMPLETED
        assert post_replay.fault_code == FaultCode.DUPLICATE_COMMAND
        assert exec_count == 1

    def test_concurrent_robot_and_fixture_ops_never_overlap_locks(self) -> None:
        state_lock = threading.Lock()
        overlap_detected = False
        active_handlers = 0
        max_concurrent_handlers = 0
        coord_holder: dict[str, CellCoordinator] = {}

        def check_no_overlap(expect_robot: bool) -> None:
            nonlocal overlap_detected, active_handlers, max_concurrent_handlers
            c = coord_holder["coord"]
            with state_lock:
                active_handlers += 1
                max_concurrent_handlers = max(max_concurrent_handlers, active_handlers)
                r_held = c.robot_lock_status.held
                f_held = c.fixture_lock_status.held
                if r_held and f_held:
                    overlap_detected = True
                if expect_robot and not r_held:
                    overlap_detected = True
                if not expect_robot and not f_held:
                    overlap_detected = True
            try:
                time.sleep(0.05)
            finally:
                with state_lock:
                    active_handlers -= 1

        coord, _ = _setup_ready_coordinator(
            action_handlers={
                CommandAction.SCAN: lambda _c: check_no_overlap(expect_robot=True),
                CommandAction.ROTATE_FIXTURE: lambda _c: check_no_overlap(
                    expect_robot=False
                ),
            },
        )
        coord_holder["coord"] = coord
        coord.set_robot_safe_clearance(True)

        barrier = threading.Barrier(4)
        results: list[CommandResult] = []
        results_lock = threading.Lock()
        errors: list[BaseException] = []

        def worker(idx: int) -> None:
            try:
                barrier.wait(timeout=5.0)
                if idx % 2 == 0:
                    cmd = _make_command(
                        CommandAction.SCAN,
                        f"cmd_par_scan_{idx}",
                        seq=idx + 10,
                    )
                else:
                    cmd = _make_command(
                        CommandAction.ROTATE_FIXTURE,
                        f"cmd_par_rot_{idx}",
                        seq=idx + 10,
                        target_fixture_angle_rad=0.75,
                    )
                res = coord.submit_command(cmd)
                with results_lock:
                    results.append(res)
            except BaseException as exc:  # pragma: no cover - diagnostic capture
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
            assert not t.is_alive()

        assert errors == []
        assert overlap_detected is False
        assert max_concurrent_handlers == 1
        assert len(results) == 4
        completed = [r for r in results if r.ack.status == CommandStatus.COMPLETED]
        failed = [r for r in results if r.ack.status == CommandStatus.FAILED]
        assert len(completed) == 1
        assert len(failed) == 3
        assert all(
            r.fault_code in {FaultCode.ROBOT_NOT_READY, FaultCode.FIXTURE_NOT_LOCKED}
            for r in failed
        )
        assert coord.robot_lock_status.held is False
        assert coord.fixture_lock_status.held is False
