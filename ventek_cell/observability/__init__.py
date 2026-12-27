"""Observability package: structured JSONL audit logging and ``rich`` TUI dashboard."""

from __future__ import annotations

from ventek_cell.observability.dashboard import (
    DEFAULT_REFRESH_HZ,
    DEFAULT_TITLE,
    DEFAULT_WIDTH,
    CellDashboard,
    DashboardSnapshot,
    LockView,
    SnapshotProvider,
)
from ventek_cell.observability.logger import (
    DEFAULT_FRAME_ID,
    DEFAULT_LOG_DIRECTORY,
    DEFAULT_LOG_FILENAME,
    EVENT_TYPE_FAULT,
    EVENT_TYPE_SAFETY_GATE_VERDICT,
    EVENT_TYPE_STATE_TRANSITION,
    AuditLogger,
    AuditLoggerError,
    default_log_path,
    read_audit_events,
)

__all__ = [
    # Logger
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
    # Dashboard
    "DEFAULT_TITLE",
    "DEFAULT_WIDTH",
    "DEFAULT_REFRESH_HZ",
    "LockView",
    "DashboardSnapshot",
    "SnapshotProvider",
    "CellDashboard",
]
