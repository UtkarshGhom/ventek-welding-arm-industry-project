"""Phase 5 observability tests: JSONL audit logger and rich TUI dashboard."""

from __future__ import annotations

import io
import json
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import pytest
from rich.console import Console

from ventek_cell.adapters import (
    MockFixtureClampAdapter,
    MockPLCSafetyAdapter,
    MockRobotAdapter,
    MockSensorAggregator,
)
from ventek_cell.core.safety_gate import SafetyCheckResult, SafetyGate
from ventek_cell.core.state_machine import CellStateMachine, StateTransitionRecord
from ventek_cell.core.watchdog import (
    Watchdog,
    WatchdogCheckResult,
    WatchdogReport,
)
from ventek_cell.observability import (
    DEFAULT_FRAME_ID,
    DEFAULT_LOG_DIRECTORY,
    DEFAULT_LOG_FILENAME,
    EVENT_TYPE_FAULT,
    EVENT_TYPE_SAFETY_GATE_VERDICT,
    EVENT_TYPE_STATE_TRANSITION,
    AuditLogger,
    AuditLoggerError,
    CellDashboard,
    DashboardSnapshot,
    LockView,
    default_log_path,
    read_audit_events,
)
from ventek_cell.observability.logger import (
    DEFAULT_LOG_DIRECTORY as LOGGER_LOG_DIR,
    DEFAULT_LOG_FILENAME as LOGGER_LOG_FILE,
)
from ventek_cell.schemas import (
    AuditEvent,
    CellCommand,
    CellState,
    CellStateMessage,
    ClampState,
    CommandAck,
    CommandAction,
    CommandStatus,
    DataQuality,
    FaultCode,
    FixtureState,
    PayloadTimestamps,
    RobotOperationalState,
)

UTC_T0 = datetime(2026, 10, 25, 17, 0, 0, tzinfo=timezone.utc)


class MutableClock:
    """Deterministic timezone-aware UTC clock for observability tests."""

    def __init__(self, start: datetime = UTC_T0) -> None:
        self._now = start

    def now(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> datetime:
        self._now = self._now + timedelta(seconds=seconds)
        return self._now


def _make_transition(
    *,
    from_state: CellState = CellState.SAFE_IDLE,
    to_state: CellState = CellState.READY,
    accepted: bool = True,
    reason: str = "unit test transition",
    fault_code: FaultCode = FaultCode.NONE,
    command_id: Optional[str] = "cmd_transition_1",
    operator_id: Optional[str] = None,
    timestamp: datetime = UTC_T0,
) -> StateTransitionRecord:
    return StateTransitionRecord(
        from_state=from_state,
        to_state=to_state,
        timestamp=timestamp,
        reason=reason,
        fault_code=fault_code,
        command_id=command_id,
        operator_id=operator_id,
        accepted=accepted,
    )


def _make_verdict(
    *,
    allowed: bool = True,
    command_id: str = "cmd_gate_1",
    action: CommandAction = CommandAction.ROTATE_FIXTURE,
    timestamp: datetime = UTC_T0,
) -> Any:
    from ventek_cell.core.safety_gate import SafetyGateVerdict

    checks: tuple[SafetyCheckResult, ...]
    if allowed:
        checks = (
            SafetyCheckResult(name="safety_state", passed=True, reason="ok"),
            SafetyCheckResult(name="trajectory", passed=True, reason="ok"),
        )
        return SafetyGateVerdict(
            allowed=True,
            fault_code=FaultCode.NONE,
            reason="All checks passed.",
            checks=checks,
            command_id=command_id,
            action=action,
            timestamp=timestamp,
        )
    checks = (
        SafetyCheckResult(name="safety_state", passed=True, reason="ok"),
        SafetyCheckResult(
            name="plc_safety",
            passed=False,
            fault_code=FaultCode.ESTOP_ACTIVE,
            reason="E-stop active on PLC.",
        ),
        SafetyCheckResult(
            name="clamp_interlock",
            passed=False,
            fault_code=FaultCode.CLAMP_INTERLOCK_OPEN,
            reason="Clamp 2 open.",
        ),
    )
    return SafetyGateVerdict(
        allowed=False,
        fault_code=FaultCode.ESTOP_ACTIVE,
        reason="Pre-flight safety checks failed.",
        checks=checks,
        command_id=command_id,
        action=action,
        timestamp=timestamp,
    )


def _make_watchdog_report(
    *,
    healthy: bool = True,
    triggered_fault: bool = False,
    fault_code: FaultCode = FaultCode.NONE,
    reason: str = "All watchdog checks passed.",
    cell_state_after: CellState = CellState.SAFE_IDLE,
    timestamp: datetime = UTC_T0,
) -> WatchdogReport:
    if healthy:
        checks = (
            WatchdogCheckResult(name="heartbeat", healthy=True, reason="ok"),
            WatchdogCheckResult(name="plc_safety", healthy=True, reason="ok"),
        )
    else:
        checks = (
            WatchdogCheckResult(name="heartbeat", healthy=True, reason="ok"),
            WatchdogCheckResult(
                name="plc_safety",
                healthy=False,
                fault_code=fault_code,
                reason="PLC heartbeat lost.",
                detail_source="plc_safety",
            ),
        )
    return WatchdogReport(
        timestamp=timestamp,
        healthy=healthy,
        fault_code=fault_code,
        reason=reason,
        checks=checks,
        cell_state_after=cell_state_after,
        triggered_fault=triggered_fault,
    )


# ---------------------------------------------------------------------------
# 1. Audit logger path resolution and construction
# ---------------------------------------------------------------------------


class TestAuditLoggerPathAndConstruction:
    def test_exported_defaults_match_logger(self) -> None:
        assert DEFAULT_LOG_DIRECTORY == LOGGER_LOG_DIR == "data/logs/ventek_cell"
        assert DEFAULT_LOG_FILENAME == LOGGER_LOG_FILE == "cell_events.jsonl"
        assert DEFAULT_FRAME_ID == "robot_base"

    def test_default_log_path_uses_repo_root(self, repo_root: Path) -> None:
        path = default_log_path(repo_root=repo_root)
        assert path == repo_root / "data/logs/ventek_cell/cell_events.jsonl"
        assert not path.exists()

    def test_default_log_path_defaults_to_module_repo_root(
        self, repo_root: Path
    ) -> None:
        assert default_log_path() == (
            repo_root / "data/logs/ventek_cell/cell_events.jsonl"
        )

    @pytest.mark.parametrize("bad_root", ["", "   "])
    def test_default_log_path_rejects_blank_root(self, bad_root: str) -> None:
        with pytest.raises(ValueError):
            default_log_path(repo_root=bad_root)

    def test_default_log_path_rejects_wrong_root_type(self) -> None:
        with pytest.raises(TypeError):
            default_log_path(repo_root=123)  # type: ignore[arg-type]

    def test_logger_creates_parent_directories(self, tmp_path: Path) -> None:
        target = tmp_path / "nested" / "deeper" / "audit.jsonl"
        logger = AuditLogger(target, clock=lambda: UTC_T0)
        assert logger.path == target
        assert target.parent.is_dir()
        assert not target.exists()
        assert logger.event_count == 0
        assert logger.frame_id == "robot_base"

    def test_logger_rejects_directory_path(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            AuditLogger(tmp_path, clock=lambda: UTC_T0)

    def test_logger_rejects_blank_path_and_bad_types(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(ValueError):
            AuditLogger("   ", clock=lambda: UTC_T0)
        with pytest.raises(TypeError):
            AuditLogger(123, clock=lambda: UTC_T0)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            AuditLogger(tmp_path / "a.jsonl", clock=42)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            AuditLogger(tmp_path / "a.jsonl", state_provider=42)  # type: ignore[arg-type]

    def test_logger_rejects_blank_frame_id(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            AuditLogger(tmp_path / "a.jsonl", frame_id="  ")

    def test_logger_rejects_naive_clock_eagerly(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            AuditLogger(tmp_path / "a.jsonl", clock=lambda: datetime(2026, 1, 1))

    def test_from_cell_config_uses_observability_paths(
        self, cell_config: dict[str, Any], tmp_path: Path
    ) -> None:
        logger = AuditLogger.from_cell_config(
            cell_config, repo_root=tmp_path, clock=lambda: UTC_T0
        )
        assert logger.path == (
            tmp_path / "data/logs/ventek_cell/cell_events.jsonl"
        )
        assert logger.frame_id == cell_config["frames"]["default_state_frame"]

    def test_from_cell_config_custom_observability_values(
        self, cell_config: dict[str, Any], tmp_path: Path
    ) -> None:
        config = {
            **cell_config,
            "observability": {
                "log_directory": "custom/logs",
                "jsonl_filename": "events.jsonl",
            },
        }
        logger = AuditLogger.from_cell_config(
            config, repo_root=tmp_path, clock=lambda: UTC_T0
        )
        assert logger.path == tmp_path / "custom/logs/events.jsonl"

    def test_from_cell_config_path_override_and_frame_override(
        self, cell_config: dict[str, Any], tmp_path: Path
    ) -> None:
        target = tmp_path / "override.jsonl"
        logger = AuditLogger.from_cell_config(
            cell_config,
            repo_root=tmp_path,
            path=target,
            frame_id="custom_frame",
            clock=lambda: UTC_T0,
        )
        assert logger.path == target
        assert logger.frame_id == "custom_frame"

    def test_from_cell_config_missing_sections_uses_defaults(
        self, tmp_path: Path
    ) -> None:
        logger = AuditLogger.from_cell_config(
            {}, repo_root=tmp_path, clock=lambda: UTC_T0
        )
        assert logger.path == tmp_path / "data/logs/ventek_cell/cell_events.jsonl"
        assert logger.frame_id == "robot_base"

    def test_from_cell_config_validation_errors(
        self, cell_config: dict[str, Any], tmp_path: Path
    ) -> None:
        with pytest.raises(TypeError):
            AuditLogger.from_cell_config([])  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            AuditLogger.from_cell_config({"observability": []}, repo_root=tmp_path)
        with pytest.raises(ValueError):
            AuditLogger.from_cell_config(
                {"observability": {"log_directory": "  "}}, repo_root=tmp_path
            )
        with pytest.raises(ValueError):
            AuditLogger.from_cell_config(
                {"observability": {"jsonl_filename": ""}}, repo_root=tmp_path
            )
        with pytest.raises(ValueError):
            AuditLogger.from_cell_config(
                {"frames": {"default_state_frame": " "}}, repo_root=tmp_path
            )
        with pytest.raises(ValueError):
            AuditLogger.from_cell_config(
                cell_config, repo_root=tmp_path, frame_id=" "
            )
        with pytest.raises(ValueError):
            AuditLogger.from_cell_config(
                {"frames": []}, repo_root=tmp_path
            )


# ---------------------------------------------------------------------------
# 2. Audit event writing, schema strictness, and reading
# ---------------------------------------------------------------------------


class TestAuditEventPersistence:
    def test_log_event_writes_strict_audit_event_jsonl(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "audit.jsonl"
        logger = AuditLogger(path, clock=lambda: UTC_T0)
        event = logger.log_event(
            event_type="custom_event",
            cell_state=CellState.READY,
            message="hello audit",
            decision_id="cmd_1",
        )
        assert event.schema_version == "0.1"
        assert event.event_id == "evt_000001"
        assert event.timestamp == UTC_T0
        assert event.event_type == "custom_event"
        assert event.cell_state == CellState.READY
        assert event.fault_code == FaultCode.NONE
        assert event.decision_id == "cmd_1"
        assert event.frame_id == "robot_base"
        assert event.message == "hello audit"
        assert event.data_quality == DataQuality.OK
        assert logger.event_count == 1

        raw_lines = path.read_text(encoding="utf-8").splitlines()
        assert len(raw_lines) == 1
        raw = json.loads(raw_lines[0])
        assert set(raw.keys()) == set(AuditEvent.model_fields.keys())
        assert raw["timestamp"].endswith("Z")
        assert raw["event_id"] == "evt_000001"
        parsed = AuditEvent.model_validate_json(raw_lines[0])
        assert parsed == event
        assert logger.read_events() == [event]

    def test_event_ids_and_timestamps_are_monotonic(self, tmp_path: Path) -> None:
        clock = MutableClock()
        logger = AuditLogger(tmp_path / "audit.jsonl", clock=clock.now)
        first = logger.log_event(
            event_type="one", cell_state=CellState.SAFE_IDLE, message="first"
        )
        clock.advance(1.25)
        second = logger.log_event(
            event_type="two", cell_state=CellState.READY, message="second"
        )
        assert first.event_id == "evt_000001"
        assert second.event_id == "evt_000002"
        assert first.timestamp < second.timestamp
        assert logger.event_count == 2

    def test_appends_to_existing_file_and_continues_numbering(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "audit.jsonl"
        logger = AuditLogger(path, clock=lambda: UTC_T0)
        logger.log_event(
            event_type="one", cell_state=CellState.SAFE_IDLE, message="first"
        )
        logger.log_event(
            event_type="two", cell_state=CellState.SAFE_IDLE, message="second"
        )
        reopened = AuditLogger(path, clock=lambda: UTC_T0)
        assert reopened.event_count == 2
        third = reopened.log_event(
            event_type="three", cell_state=CellState.READY, message="third"
        )
        assert third.event_id == "evt_000003"
        events = reopened.read_events()
        assert [event.event_id for event in events] == [
            "evt_000001",
            "evt_000002",
            "evt_000003",
        ]
        assert len(path.read_text(encoding="utf-8").splitlines()) == 3

    def test_read_skips_blank_lines(self, tmp_path: Path) -> None:
        path = tmp_path / "audit.jsonl"
        logger = AuditLogger(path, clock=lambda: UTC_T0)
        event = logger.log_event(
            event_type="one", cell_state=CellState.SAFE_IDLE, message="first"
        )
        with path.open("a", encoding="utf-8") as handle:
            handle.write("\n   \n")
        assert logger.read_events() == [event]

    def test_read_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            read_audit_events(tmp_path / "missing.jsonl")

    def test_read_directory_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            read_audit_events(tmp_path)

    def test_read_blank_path_raises(self) -> None:
        with pytest.raises(ValueError):
            read_audit_events("  ")

    def test_read_wrong_type_raises(self) -> None:
        with pytest.raises(TypeError):
            read_audit_events(123)  # type: ignore[arg-type]

    def test_read_corrupt_json_line_raises_with_line_number(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "audit.jsonl"
        path.write_text("{not json}\n", encoding="utf-8")
        with pytest.raises(AuditLoggerError) as exc_info:
            read_audit_events(path)
        assert "line 1" in str(exc_info.value)

    def test_read_non_strict_extra_field_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "audit.jsonl"
        logger = AuditLogger(path, clock=lambda: UTC_T0)
        event = logger.log_event(
            event_type="one", cell_state=CellState.SAFE_IDLE, message="first"
        )
        raw = json.loads(event.model_dump_json())
        raw["extra_detail"] = "not allowed"
        path.write_text(json.dumps(raw) + "\n", encoding="utf-8")
        with pytest.raises(AuditLoggerError):
            read_audit_events(path)

    def test_log_event_validation_errors(self, tmp_path: Path) -> None:
        logger = AuditLogger(tmp_path / "audit.jsonl", clock=lambda: UTC_T0)
        with pytest.raises(ValueError):
            logger.log_event(
                event_type=" ", cell_state=CellState.SAFE_IDLE, message="x"
            )
        with pytest.raises(TypeError):
            logger.log_event(
                event_type=123, cell_state=CellState.SAFE_IDLE, message="x"  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError):
            logger.log_event(
                event_type="x", cell_state="READY", message="m"  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError):
            logger.log_event(
                event_type="x",
                cell_state=CellState.READY,
                message="m",
                fault_code="NONE",  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError):
            logger.log_event(
                event_type="x",
                cell_state=CellState.READY,
                message="m",
                data_quality="OK",  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError):
            logger.log_event(
                event_type="x", cell_state=CellState.READY, message=123  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError):
            logger.log_event(
                event_type="x",
                cell_state=CellState.READY,
                message="m",
                decision_id=" ",
            )
        with pytest.raises(ValueError):
            logger.log_event(
                event_type="x",
                cell_state=CellState.READY,
                message="m",
                frame_id=" ",
            )
        with pytest.raises(ValueError):
            logger.log_event(
                event_type="x",
                cell_state=CellState.READY,
                message="m",
                timestamp=datetime(2026, 1, 1),
            )
        with pytest.raises(TypeError):
            logger.log_event(
                event_type="x",
                cell_state=CellState.READY,
                message="m",
                timestamp="2026-01-01T00:00:00Z",  # type: ignore[arg-type]
            )
        assert logger.event_count == 0

    def test_log_event_custom_timestamp_frame_and_quality(
        self, tmp_path: Path
    ) -> None:
        logger = AuditLogger(tmp_path / "audit.jsonl", clock=lambda: UTC_T0)
        later = UTC_T0 + timedelta(seconds=5)
        event = logger.log_event(
            event_type="x",
            cell_state=CellState.FAULT,
            message="degraded",
            fault_code=FaultCode.SENSOR_STALE,
            data_quality=DataQuality.DEGRADED,
            frame_id="custom_frame",
            timestamp=later,
        )
        assert event.timestamp == later
        assert event.frame_id == "custom_frame"
        assert event.data_quality == DataQuality.DEGRADED
        assert event.fault_code == FaultCode.SENSOR_STALE

    def test_thread_safe_concurrent_writes(self, tmp_path: Path) -> None:
        path = tmp_path / "threaded.jsonl"
        logger = AuditLogger(path, clock=lambda: UTC_T0)
        workers = 8
        per_worker = 25
        barrier = threading.Barrier(workers)

        def work(worker_id: int) -> None:
            barrier.wait()
            for index in range(per_worker):
                logger.log_event(
                    event_type="concurrent",
                    cell_state=CellState.SAFE_IDLE,
                    message=f"worker={worker_id} index={index}",
                )

        threads = [
            threading.Thread(target=work, args=(worker_id,))
            for worker_id in range(workers)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        events = logger.read_events()
        assert len(events) == workers * per_worker
        assert len({event.event_id for event in events}) == workers * per_worker
        assert [event.event_id for event in events] == [
            f"evt_{index:06d}" for index in range(1, workers * per_worker + 1)
        ]
        raw_lines = path.read_text(encoding="utf-8").splitlines()
        assert len(raw_lines) == workers * per_worker
        for line in raw_lines:
            AuditEvent.model_validate_json(line)


# ---------------------------------------------------------------------------
# 3. Structured log helpers: transitions, verdicts, faults, watchdog reports
# ---------------------------------------------------------------------------


class TestStructuredLogHelpers:
    def test_log_transition_accepted(self, tmp_path: Path) -> None:
        logger = AuditLogger(tmp_path / "audit.jsonl", clock=lambda: UTC_T0)
        event = logger.log_transition(_make_transition())
        assert event.event_type == EVENT_TYPE_STATE_TRANSITION
        assert event.cell_state == CellState.READY
        assert event.decision_id == "cmd_transition_1"
        assert event.fault_code == FaultCode.NONE
        assert event.data_quality == DataQuality.OK
        assert "accepted" in event.message
        assert "SAFE_IDLE -> READY" in event.message
        assert "[command=cmd_transition_1]" in event.message

    def test_log_transition_rejected_keeps_from_state_and_extras(
        self, tmp_path: Path
    ) -> None:
        logger = AuditLogger(tmp_path / "audit.jsonl", clock=lambda: UTC_T0)
        record = _make_transition(
            from_state=CellState.FAULT,
            to_state=CellState.READY,
            accepted=False,
            reason="manual reset required",
            fault_code=FaultCode.ESTOP_ACTIVE,
            command_id=None,
            operator_id="op_42",
        )
        event = logger.log_transition(record)
        assert event.cell_state == CellState.FAULT
        assert event.fault_code == FaultCode.ESTOP_ACTIVE
        assert event.decision_id is None
        assert "rejected" in event.message
        assert "[operator=op_42]" in event.message

    def test_log_transition_rejects_wrong_type(self, tmp_path: Path) -> None:
        logger = AuditLogger(tmp_path / "audit.jsonl", clock=lambda: UTC_T0)
        with pytest.raises(TypeError):
            logger.log_transition("not a record")  # type: ignore[arg-type]

    def test_log_verdict_allowed(self, tmp_path: Path) -> None:
        logger = AuditLogger(tmp_path / "audit.jsonl", clock=lambda: UTC_T0)
        verdict = _make_verdict(allowed=True)
        event = logger.log_verdict(verdict, cell_state=CellState.READY)
        assert event.event_type == EVENT_TYPE_SAFETY_GATE_VERDICT
        assert event.cell_state == CellState.READY
        assert event.fault_code == FaultCode.NONE
        assert event.decision_id == "cmd_gate_1"
        assert "allowed" in event.message
        assert "2/2 checks passed" in event.message

    def test_log_verdict_rejected_includes_failed_checks(
        self, tmp_path: Path
    ) -> None:
        logger = AuditLogger(tmp_path / "audit.jsonl", clock=lambda: UTC_T0)
        event = logger.log_verdict(
            _make_verdict(allowed=False), cell_state=CellState.READY
        )
        assert event.fault_code == FaultCode.ESTOP_ACTIVE
        assert "rejected" in event.message
        assert "1/3 checks passed" in event.message
        assert "plc_safety: E-stop active on PLC." in event.message
        assert "clamp_interlock: Clamp 2 open." in event.message

    def test_log_verdict_uses_state_provider(self, tmp_path: Path) -> None:
        logger = AuditLogger(
            tmp_path / "audit.jsonl",
            clock=lambda: UTC_T0,
            state_provider=lambda: CellState.EXECUTING,
        )
        event = logger.log_verdict(_make_verdict())
        assert event.cell_state == CellState.EXECUTING
        assert event.frame_id == "robot_base"

    def test_log_verdict_requires_state_or_provider(self, tmp_path: Path) -> None:
        logger = AuditLogger(tmp_path / "audit.jsonl", clock=lambda: UTC_T0)
        with pytest.raises(ValueError):
            logger.log_verdict(_make_verdict())

    def test_log_verdict_validates_inputs(self, tmp_path: Path) -> None:
        logger = AuditLogger(tmp_path / "audit.jsonl", clock=lambda: UTC_T0)
        with pytest.raises(TypeError):
            logger.log_verdict("bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            logger.log_verdict(_make_verdict(), cell_state="READY")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            logger.log_verdict(_make_verdict(), frame_id=" ")
        assert logger.event_count == 0

    def test_state_provider_wrong_return_type_raises(
        self, tmp_path: Path
    ) -> None:
        logger = AuditLogger(
            tmp_path / "audit.jsonl",
            clock=lambda: UTC_T0,
            state_provider=lambda: "READY",  # type: ignore[return-value]
        )
        with pytest.raises(TypeError):
            logger.log_verdict(_make_verdict())
        with pytest.raises(TypeError):
            logger.set_state_provider(42)  # type: ignore[arg-type]

    def test_log_fault_and_validation(self, tmp_path: Path) -> None:
        logger = AuditLogger(tmp_path / "audit.jsonl", clock=lambda: UTC_T0)
        event = logger.log_fault(
            FaultCode.COLLISION_DETECTED,
            "collision detected during scan",
            cell_state=CellState.FAULT,
            decision_id="cmd_col",
            data_quality=DataQuality.DEGRADED,
            frame_id="world",
        )
        assert event.event_type == EVENT_TYPE_FAULT
        assert event.fault_code == FaultCode.COLLISION_DETECTED
        assert event.cell_state == CellState.FAULT
        assert event.decision_id == "cmd_col"
        assert event.data_quality == DataQuality.DEGRADED
        assert event.frame_id == "world"
        assert event.message == "collision detected during scan"

        with pytest.raises(TypeError):
            logger.log_fault("NONE", "x")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            logger.log_fault(FaultCode.NONE, "x")
        with pytest.raises(ValueError):
            logger.log_fault(FaultCode.UNKNOWN_FAULT, "  ")
        assert logger.event_count == 1

    def test_log_watchdog_report_healthy_or_duplicate_is_ignored(
        self, tmp_path: Path
    ) -> None:
        logger = AuditLogger(tmp_path / "audit.jsonl", clock=lambda: UTC_T0)
        healthy = _make_watchdog_report(healthy=True)
        duplicate = _make_watchdog_report(
            healthy=False,
            triggered_fault=False,
            fault_code=FaultCode.HEARTBEAT_LOST,
            reason="still latched",
            cell_state_after=CellState.FAULT,
        )
        assert logger.log_watchdog_report(healthy) is None
        assert logger.log_watchdog_report(duplicate) is None
        assert logger.event_count == 0

    def test_log_watchdog_report_triggered_fault(self, tmp_path: Path) -> None:
        logger = AuditLogger(tmp_path / "audit.jsonl", clock=lambda: UTC_T0)
        report = _make_watchdog_report(
            healthy=False,
            triggered_fault=True,
            fault_code=FaultCode.HEARTBEAT_LOST,
            reason="PLC heartbeat lost.",
            cell_state_after=CellState.FAULT,
        )
        event = logger.log_watchdog_report(report)
        assert event is not None
        assert event.event_type == EVENT_TYPE_FAULT
        assert event.cell_state == CellState.FAULT
        assert event.fault_code == FaultCode.HEARTBEAT_LOST
        assert event.decision_id is None
        assert "Watchdog fault HEARTBEAT_LOST" in event.message
        assert "plc_safety: PLC heartbeat lost." in event.message
        with pytest.raises(TypeError):
            logger.log_watchdog_report("bad")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. Listener wiring to FSM, SafetyGate, and Watchdog
# ---------------------------------------------------------------------------


class TestListenerWiring:
    def test_attach_and_detach_state_machine(self, tmp_path: Path) -> None:
        clock = MutableClock()
        fsm = CellStateMachine(clock=clock.now)
        logger = AuditLogger(tmp_path / "audit.jsonl", clock=clock.now)
        logger.attach_state_machine(fsm)
        fsm.transition_to(CellState.SAFE_IDLE, reason="boot self-check")
        fsm.transition_to(CellState.READY, reason="job loaded", command_id="cmd_load")
        events = logger.read_events()
        assert len(events) == 2
        assert [event.event_type for event in events] == [
            EVENT_TYPE_STATE_TRANSITION,
            EVENT_TYPE_STATE_TRANSITION,
        ]
        assert events[0].cell_state == CellState.SAFE_IDLE
        assert events[1].cell_state == CellState.READY
        assert events[1].decision_id == "cmd_load"

        logger.detach_state_machine(fsm)
        fsm.transition_to(CellState.SCANNING, reason="scan started")
        assert len(logger.read_events()) == 2

    def test_attach_state_machine_validation(self, tmp_path: Path) -> None:
        logger = AuditLogger(tmp_path / "audit.jsonl", clock=lambda: UTC_T0)
        with pytest.raises(TypeError):
            logger.attach_state_machine("bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            logger.detach_state_machine("bad")  # type: ignore[arg-type]

    def test_attach_safety_gate_requires_provider_or_state_machine(
        self, tmp_path: Path
    ) -> None:
        clock = MutableClock()
        robot = MockRobotAdapter(latency_s=0.0, clock=clock.now)
        fixture = MockFixtureClampAdapter(latency_s=0.0, clock=clock.now)
        plc = MockPLCSafetyAdapter(latency_s=0.0, clock=clock.now)
        sensors = MockSensorAggregator(clock=clock.now)
        gate = SafetyGate(
            robot=robot,
            fixture=fixture,
            plc=plc,
            sensors=sensors,
            clock=clock.now,
        )
        logger = AuditLogger(tmp_path / "audit.jsonl", clock=clock.now)
        with pytest.raises(ValueError):
            logger.attach_safety_gate(gate)
        with pytest.raises(TypeError):
            logger.attach_safety_gate("bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            logger.attach_safety_gate(gate, state_machine="bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            logger.detach_safety_gate("bad")  # type: ignore[arg-type]

    def test_attach_and_detach_safety_gate_logs_verdicts(
        self, tmp_path: Path
    ) -> None:
        clock = MutableClock()
        robot = MockRobotAdapter(latency_s=0.0, clock=clock.now)
        fixture = MockFixtureClampAdapter(latency_s=0.0, clock=clock.now)
        plc = MockPLCSafetyAdapter(latency_s=0.0, clock=clock.now)
        sensors = MockSensorAggregator(clock=clock.now)
        gate = SafetyGate(
            robot=robot,
            fixture=fixture,
            plc=plc,
            sensors=sensors,
            clock=clock.now,
        )
        fsm = CellStateMachine(initial_state=CellState.SAFE_IDLE, clock=clock.now)
        logger = AuditLogger(tmp_path / "audit.jsonl", clock=clock.now)
        logger.attach_safety_gate(gate, state_machine=fsm)

        now = clock.now()
        command = CellCommand(
            decision_id="cmd_gate_listener",
            seq=1,
            action=CommandAction.SCAN,
            frame_id="robot_base",
            timestamps=PayloadTimestamps(
                sample_time=now, publish_time=now, arrival_time=now
            ),
            timeout_s=5.0,
        )
        gate.verify(command)
        events = logger.read_events()
        assert len(events) == 1
        assert events[0].event_type == EVENT_TYPE_SAFETY_GATE_VERDICT
        assert events[0].decision_id == "cmd_gate_listener"
        assert events[0].cell_state == CellState.SAFE_IDLE

        logger.detach_safety_gate(gate)
        gate.verify(command)
        assert len(logger.read_events()) == 1

    def test_attach_and_detach_watchdog_logs_only_triggered_faults(
        self, tmp_path: Path
    ) -> None:
        clock = MutableClock()
        plc = MockPLCSafetyAdapter(latency_s=0.0, clock=clock.now)
        fsm = CellStateMachine(initial_state=CellState.SAFE_IDLE, clock=clock.now)
        watchdog = Watchdog(
            state_machine=fsm,
            plc=plc,
            clock=clock.now,
            monotonic_clock=lambda: (clock.now() - UTC_T0).total_seconds(),
        )
        logger = AuditLogger(tmp_path / "audit.jsonl", clock=clock.now)
        logger.attach_watchdog(watchdog)

        healthy = watchdog.poll_once()
        assert healthy.healthy is True
        assert logger.event_count == 0

        plc.inject_heartbeat_loss(True, reason="plc hb lost")
        first = watchdog.poll_once()
        assert first.healthy is False
        assert first.triggered_fault is True
        events = logger.read_events()
        assert len(events) == 1
        assert events[0].event_type == EVENT_TYPE_FAULT
        assert events[0].cell_state == CellState.FAULT
        assert events[0].fault_code == first.fault_code

        second = watchdog.poll_once()
        assert second.healthy is False
        assert second.triggered_fault is False
        assert len(logger.read_events()) == 1

        logger.detach_watchdog(watchdog)
        plc.inject_estop(True, reason="operator pressed e-stop")
        watchdog.poll_once()
        assert len(logger.read_events()) == 1

    def test_watchdog_wiring_validation(self, tmp_path: Path) -> None:
        logger = AuditLogger(tmp_path / "audit.jsonl", clock=lambda: UTC_T0)
        with pytest.raises(TypeError):
            logger.attach_watchdog("bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            logger.detach_watchdog("bad")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 5. Dashboard snapshot and lock views
# ---------------------------------------------------------------------------


def _make_sample_state_message(
    *,
    cell_state: CellState = CellState.READY,
    plc_ok: bool = True,
    estop_active: bool = False,
    faults: tuple[str, ...] = (),
    fault_codes: tuple[FaultCode, ...] = (),
    active_fault: FaultCode = FaultCode.NONE,
    valid: bool = True,
    quality: DataQuality = DataQuality.OK,
    robot_state: RobotOperationalState = RobotOperationalState.IDLE,
    fixture_state: FixtureState = FixtureState.LOCKED,
    clamp_state: ClampState = ClampState.LOCKED,
    last_command: Optional[CommandAck] = None,
) -> CellStateMessage:
    report_reasons: tuple[str, ...] = () if quality == DataQuality.OK else ("bad",)
    return CellStateMessage(
        timestamp=UTC_T0,
        seq=7,
        frame_id="robot_base",
        valid=valid,
        cell_state=cell_state,
        timestamps=PayloadTimestamps(
            sample_time=UTC_T0, publish_time=UTC_T0, arrival_time=UTC_T0
        ),
        data_quality=(
            {"quality": quality, "reasons": report_reasons}
        ),  # type: ignore[arg-type]
        robot={
            "robot_state": robot_state,
            "joint_names": [f"joint_{index}" for index in range(1, 7)],
            "joint_positions_rad": [0.0] * 6,
            "tcp_position_m": [0.4, 0.0, 0.8],
            "tcp_orientation_xyzw": [0.0, 0.7071, 0.0, 0.7071],
        },  # type: ignore[arg-type]
        fixture={"state": fixture_state, "angle_rad": 0.25},  # type: ignore[arg-type]
        clamps={"state": clamp_state},  # type: ignore[arg-type]
        process={"welding_active": False},  # type: ignore[arg-type]
        safety={
            "plc_ok": plc_ok,
            "estop_active": estop_active,
            "faults": faults,
            "fault_codes": fault_codes,
        },  # type: ignore[arg-type]
        last_command=last_command
        or CommandAck(
            decision_id="cmd_render",
            status=CommandStatus.COMPLETED,
            message="done",
            timestamp=UTC_T0,
        ),
        active_fault=active_fault,
    )


class TestDashboardModels:
    def test_lock_view_from_status(self) -> None:
        from ventek_cell.core.coordinator import ResourceLockStatus

        held = ResourceLockStatus(
            name="robot_lock",
            held=True,
            owner_command_id="cmd_1",
            operation="scan",
            acquired_at=UTC_T0,
        )
        view = LockView.from_status(held)
        assert view.name == "robot_lock"
        assert view.held is True
        assert view.owner_command_id == "cmd_1"
        assert view.operation == "scan"

        free = ResourceLockStatus(name="fixture_lock", held=False)
        free_view = LockView.from_status(free)
        assert free_view.held is False
        assert free_view.owner_command_id is None
        with pytest.raises(TypeError):
            LockView.from_status("bad")  # type: ignore[arg-type]

    def test_lock_view_consistency_validation(self) -> None:
        with pytest.raises(ValueError):
            LockView(name="robot_lock", held=True)
        with pytest.raises(ValueError):
            LockView(
                name="robot_lock", held=False, owner_command_id="cmd_1"
            )
        with pytest.raises(ValueError):
            LockView(name="robot_lock", held=False, operation="scan")

    def test_dashboard_snapshot_from_state_message(self) -> None:
        from ventek_cell.core.coordinator import ResourceLockStatus

        message = _make_sample_state_message(
            faults=("custom safety fault", "ESTOP_ACTIVE"),
            fault_codes=(FaultCode.ESTOP_ACTIVE,),
            cell_state=CellState.FAULT,
            active_fault=FaultCode.ESTOP_ACTIVE,
        )
        locks = {
            "robot_lock": ResourceLockStatus(
                name="robot_lock",
                held=True,
                owner_command_id="cmd_lock",
                operation="weld",
            ),
            "fixture_lock": ResourceLockStatus(name="fixture_lock", held=False),
        }
        snapshot = DashboardSnapshot.from_state_message(
            message,
            locks=locks,
            latched_faults=[FaultCode.ESTOP_ACTIVE, FaultCode.ESTOP_ACTIVE],
            active_job_id=" job_1 ",
        )
        assert snapshot.timestamp == UTC_T0
        assert snapshot.seq == 7
        assert snapshot.cell_state == CellState.FAULT
        assert snapshot.active_fault == FaultCode.ESTOP_ACTIVE
        assert snapshot.latched_faults == (FaultCode.ESTOP_ACTIVE,)
        assert snapshot.safety_faults == (
            "custom safety fault",
            "ESTOP_ACTIVE",
        )
        assert snapshot.active_job_id == "job_1"
        assert [lock.name for lock in snapshot.locks] == [
            "robot_lock",
            "fixture_lock",
        ]
        assert snapshot.locks[0].held is True
        assert snapshot.plc_ok is True
        assert snapshot.estop_active is False

    def test_dashboard_snapshot_accepts_iterable_locks(self) -> None:
        from ventek_cell.core.coordinator import ResourceLockStatus

        message = _make_sample_state_message()
        locks = [ResourceLockStatus(name="robot_lock", held=False)]
        snapshot = DashboardSnapshot.from_state_message(message, locks=locks)
        assert len(snapshot.locks) == 1
        assert snapshot.latched_faults == ()

    def test_dashboard_snapshot_validation_errors(self) -> None:
        from ventek_cell.core.coordinator import ResourceLockStatus

        message = _make_sample_state_message()
        with pytest.raises(TypeError):
            DashboardSnapshot.from_state_message("bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            DashboardSnapshot.from_state_message(message, locks="bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            DashboardSnapshot.from_state_message(
                message, locks={" ": ResourceLockStatus(name="x", held=False)}
            )
        with pytest.raises(ValueError):
            DashboardSnapshot.from_state_message(
                message,
                locks={"wrong": ResourceLockStatus(name="x", held=False)},
            )
        with pytest.raises(TypeError):
            DashboardSnapshot.from_state_message(message, latched_faults="NONE")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            DashboardSnapshot.from_state_message(
                message, latched_faults=["ESTOP_ACTIVE"]  # type: ignore[list-item]
            )
        with pytest.raises(ValueError):
            DashboardSnapshot.from_state_message(message, active_job_id=" ")
        with pytest.raises(ValueError):
            DashboardSnapshot.from_state_message(message, active_job_id=123)  # type: ignore[arg-type]

    def test_dashboard_snapshot_model_invariants(self) -> None:
        base = DashboardSnapshot(
            timestamp=UTC_T0,
            seq=1,
            cell_state=CellState.READY,
            robot_state=RobotOperationalState.IDLE,
            fixture_state=FixtureState.LOCKED,
            fixture_angle_rad=0.0,
            clamps_state=ClampState.LOCKED,
            plc_ok=True,
            estop_active=False,
            last_command=CommandAck(
                decision_id="cmd_1",
                status=CommandStatus.ACCEPTED,
                message="ok",
            ),
        )
        assert base.data_quality == DataQuality.OK
        with pytest.raises(ValueError):
            DashboardSnapshot(
                **{
                    **base.model_dump(),
                    "estop_active": True,
                    "cell_state": CellState.READY,
                }
            )
        with pytest.raises(ValueError):
            DashboardSnapshot(
                **{
                    **base.model_dump(),
                    "latched_faults": (FaultCode.ESTOP_ACTIVE, FaultCode.ESTOP_ACTIVE),
                }
            )
        with pytest.raises(ValueError):
            DashboardSnapshot(
                **{
                    **base.model_dump(),
                    "latched_faults": (FaultCode.NONE,),
                }
            )
        with pytest.raises(ValueError):
            DashboardSnapshot(
                **{
                    **base.model_dump(),
                    "safety_faults": ("a", "a"),
                }
            )
        with pytest.raises(ValueError):
            DashboardSnapshot(
                **{
                    **base.model_dump(),
                    "locks": (
                        LockView(name="robot_lock", held=False),
                        LockView(name="robot_lock", held=False),
                    ),
                }
            )


# ---------------------------------------------------------------------------
# 6. Rich TUI dashboard rendering and lifecycle
# ---------------------------------------------------------------------------


def _make_snapshot(
    *,
    cell_state: CellState = CellState.READY,
    active_fault: FaultCode = FaultCode.NONE,
    latched_faults: tuple[FaultCode, ...] = (),
    plc_ok: bool = True,
    estop_active: bool = False,
    safety_faults: tuple[str, ...] = (),
    locks: tuple[LockView, ...] = (),
    active_job_id: Optional[str] = None,
) -> DashboardSnapshot:
    return DashboardSnapshot(
        timestamp=UTC_T0,
        seq=42,
        cell_state=cell_state,
        active_fault=active_fault,
        latched_faults=latched_faults,
        robot_state=RobotOperationalState.IDLE,
        fixture_state=FixtureState.LOCKED,
        fixture_angle_rad=0.5,
        clamps_state=ClampState.LOCKED,
        plc_ok=plc_ok,
        estop_active=estop_active,
        safety_faults=safety_faults,
        active_job_id=active_job_id,
        last_command=CommandAck(
            decision_id="cmd_dash",
            status=CommandStatus.COMPLETED,
            message="nominal complete",
            timestamp=UTC_T0,
        ),
        locks=locks,
    )


class TestCellDashboard:
    def test_render_text_nominal_contains_expected_sections(self) -> None:
        snapshot = _make_snapshot(active_job_id="job_42")
        dashboard = CellDashboard(lambda: snapshot)
        text = dashboard.render_text(width=120)
        for fragment in (
            "VENTEK Team 2 Cell Status | /cell/state",
            "Cell state",
            "READY",
            "Active fault",
            "NONE",
            "Latched faults",
            "none",
            "Robot state",
            "idle",
            "Fixture",
            "locked",
            "angle=0.500 rad",
            "Clamps",
            "PLC",
            "OK",
            "E-stop",
            "clear",
            "Active job",
            "job_42",
            "Last command",
            "cmd_dash",
            "completed",
            "Data quality",
            "Active Locks",
            "(none)",
            "FREE",
            "Fault Status",
            "No active faults",
        ):
            assert fragment in text, f"Missing fragment: {fragment!r}"

    def test_render_text_held_locks_and_fault_status(self) -> None:
        snapshot = _make_snapshot(
            cell_state=CellState.FAULT,
            active_fault=FaultCode.ESTOP_ACTIVE,
            latched_faults=(FaultCode.ESTOP_ACTIVE, FaultCode.COLLISION_DETECTED),
            plc_ok=False,
            estop_active=True,
            safety_faults=("ESTOP_ACTIVE", "PLC heartbeat lost"),
            locks=(
                LockView(
                    name="robot_lock",
                    held=True,
                    owner_command_id="cmd_weld",
                    operation="execute_weld",
                ),
                LockView(name="fixture_lock", held=False),
            ),
        )
        dashboard = CellDashboard(lambda: snapshot)
        text = dashboard.render_text(width=130)
        for fragment in (
            "FAULT",
            "ESTOP_ACTIVE",
            "Latched faults",
            "COLLISION_DETECTED",
            "NOT OK",
            "ACTIVE",
            "Safety faults",
            "PLC heartbeat lost",
            "robot_lock",
            "HELD",
            "cmd_weld",
            "execute_weld",
            "fixture_lock",
            "FREE",
        ):
            assert fragment in text, f"Missing fragment: {fragment!r}"

    def test_render_snapshot_argument_does_not_call_provider(self) -> None:
        calls = 0

        def provider() -> DashboardSnapshot:
            nonlocal calls
            calls += 1
            raise RuntimeError("should not be called")

        dashboard = CellDashboard(provider)
        text = dashboard.render_text(_make_snapshot(), width=110)
        assert calls == 0
        assert "READY" in text

    def test_provider_called_on_each_render(self) -> None:
        calls = 0
        snapshot = _make_snapshot()

        def provider() -> DashboardSnapshot:
            nonlocal calls
            calls += 1
            return snapshot

        dashboard = CellDashboard(provider)
        dashboard.render_text()
        dashboard.render_text()
        assert calls == 2

    def test_provider_exception_renders_error_panel(self) -> None:
        def provider() -> DashboardSnapshot:
            raise RuntimeError("adapter offline")

        dashboard = CellDashboard(provider)
        text = dashboard.render_text(width=110)
        assert "Dashboard snapshot error" in text
        assert "RuntimeError: adapter offline" in text

    def test_provider_wrong_return_type_renders_error_panel(self) -> None:
        dashboard = CellDashboard(lambda: "oops")  # type: ignore[return-value,arg-type]
        text = dashboard.render_text(width=110)
        assert "Dashboard snapshot error" in text
        assert "expected DashboardSnapshot" in text

    def test_explicit_snapshot_wrong_type_renders_error_panel(self) -> None:
        dashboard = CellDashboard(lambda: _make_snapshot())
        text = dashboard.render_text("wrong")  # type: ignore[arg-type]
        assert "expected DashboardSnapshot" in text

    def test_custom_title_and_constructor_validation(self) -> None:
        dashboard = CellDashboard(lambda: _make_snapshot(), title=" Custom Cell ")
        assert dashboard.title == "Custom Cell"
        text = dashboard.render_text()
        assert "Custom Cell" in text
        assert "VENTEK Team 2 Cell Status" not in text

        error_dashboard = CellDashboard(
            lambda: (_ for _ in ()).throw(RuntimeError("boom")),
            title="Custom Error Title",
        )
        assert "Custom Error Title" in error_dashboard.render_text()

        with pytest.raises(TypeError):
            CellDashboard("bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            CellDashboard(lambda: _make_snapshot(), console="bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            CellDashboard(lambda: _make_snapshot(), title="  ")

    def test_render_text_width_validation(self) -> None:
        dashboard = CellDashboard(lambda: _make_snapshot())
        with pytest.raises(ValueError):
            dashboard.render_text(width=0)
        with pytest.raises(ValueError):
            dashboard.render_text(width=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            dashboard.render_text(width=10.5)  # type: ignore[arg-type]

    def test_render_with_record_console(self) -> None:
        console = Console(record=True, width=120, force_terminal=False, color_system=None)
        dashboard = CellDashboard(lambda: _make_snapshot(), console=console)
        console.print(dashboard.render())
        exported = console.export_text()
        assert "READY" in exported
        assert "No active faults" in exported
        assert dashboard.console is console

    def test_from_bridge_builds_provider(self) -> None:
        snapshot = _make_snapshot()

        class FakeBridge:
            def dashboard_snapshot(self) -> DashboardSnapshot:
                return snapshot

        dashboard = CellDashboard.from_bridge(FakeBridge())
        assert "READY" in dashboard.render_text()
        with pytest.raises(TypeError):
            CellDashboard.from_bridge(object())
        with pytest.raises(TypeError):
            CellDashboard.from_bridge(object(), console="bad")  # type: ignore[arg-type]

    def test_run_validates_arguments(self) -> None:
        dashboard = CellDashboard(lambda: _make_snapshot())
        with pytest.raises(ValueError):
            dashboard.run(refresh_hz=0.0)
        with pytest.raises(ValueError):
            dashboard.run(refresh_hz=-1.0)
        with pytest.raises(ValueError):
            dashboard.run(refresh_hz=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            dashboard.run(refresh_hz=float("nan"))
        with pytest.raises(ValueError):
            dashboard.run(refresh_hz=2.0, duration_s=-0.1)
        with pytest.raises(ValueError):
            dashboard.run(refresh_hz=2.0, duration_s=True)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            dashboard.run(stop_event="bad")  # type: ignore[arg-type]

    def test_run_renders_and_stops_via_event(self) -> None:
        stream = io.StringIO()
        console = Console(
            file=stream,
            width=120,
            force_terminal=False,
            color_system=None,
            legacy_windows=False,
        )
        stop = threading.Event()
        stop.set()
        dashboard = CellDashboard(lambda: _make_snapshot(), console=console)
        dashboard.run(refresh_hz=20.0, stop_event=stop)
        output = stream.getvalue()
        assert "VENTEK Team 2 Cell Status" in output
        assert "READY" in output

    def test_run_zero_duration_renders_once(self) -> None:
        stream = io.StringIO()
        console = Console(
            file=stream,
            width=120,
            force_terminal=False,
            color_system=None,
            legacy_windows=False,
        )
        dashboard = CellDashboard(lambda: _make_snapshot(), console=console)
        dashboard.run(refresh_hz=10.0, duration_s=0.0)
        assert "READY" in stream.getvalue()

    def test_run_short_duration_with_sleep(self) -> None:
        stream = io.StringIO()
        console = Console(
            file=stream,
            width=120,
            force_terminal=False,
            color_system=None,
            legacy_windows=False,
        )
        dashboard = CellDashboard(lambda: _make_snapshot(), console=console)
        dashboard.run(refresh_hz=50.0, duration_s=0.01)
        assert "READY" in stream.getvalue()
