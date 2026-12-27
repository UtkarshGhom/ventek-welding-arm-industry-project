"""Minimal zero-bloat ``rich`` TUI dashboard for live Team 2 cell status.

Renders the canonical cell state (``/cell/state`` projection), active
``robot_lock`` / ``fixture_lock`` ownership, and active/latched fault status.
The dashboard is pure-Python and offline-testable: rendering uses an injectable
``rich.console.Console`` and snapshots come from a callable provider, so no
ROS 2 runtime is required.
"""

from __future__ import annotations

import io
import math
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Final, Optional, Union

from pydantic import StrictBool, model_validator
from rich import box
from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ventek_cell.core.coordinator import ResourceLockStatus
from ventek_cell.schemas import (
    CellState,
    CellStateMessage,
    ClampState,
    CommandAck,
    ContractBase,
    DataQuality,
    FaultCode,
    FiniteFloat,
    FixtureState,
    NonEmptyStr,
    NonNegInt,
    RobotOperationalState,
    UtcDatetime,
    format_utc_ms,
)

DEFAULT_TITLE: Final[str] = "VENTEK Team 2 Cell Status | /cell/state"
DEFAULT_WIDTH: Final[int] = 100
DEFAULT_REFRESH_HZ: Final[float] = 2.0


class LockView(ContractBase):
    """Immutable display view of a single cell mutual-exclusion lock."""

    name: NonEmptyStr
    held: StrictBool
    owner_command_id: Optional[NonEmptyStr] = None
    operation: Optional[NonEmptyStr] = None

    @model_validator(mode="after")
    def _check_lock_consistency(self) -> LockView:
        if not self.held:
            if self.owner_command_id is not None or self.operation is not None:
                raise ValueError(
                    "owner_command_id and operation must be None when held is False."
                )
        elif self.owner_command_id is None:
            raise ValueError("owner_command_id is required when held is True.")
        return self

    @classmethod
    def from_status(cls, status: ResourceLockStatus) -> LockView:
        """Build a :class:`LockView` from a coordinator ``ResourceLockStatus``."""
        if not isinstance(status, ResourceLockStatus):
            raise TypeError(
                f"status must be a ResourceLockStatus; "
                f"got {type(status).__name__}."
            )
        return cls(
            name=status.name,
            held=status.held,
            owner_command_id=status.owner_command_id,
            operation=status.operation,
        )


class DashboardSnapshot(ContractBase):
    """Immutable point-in-time view consumed by :class:`CellDashboard`."""

    timestamp: UtcDatetime
    seq: NonNegInt
    cell_state: CellState
    active_fault: FaultCode = FaultCode.NONE
    latched_faults: tuple[FaultCode, ...] = ()
    robot_state: RobotOperationalState
    fixture_state: FixtureState
    fixture_angle_rad: FiniteFloat
    clamps_state: ClampState
    plc_ok: StrictBool
    estop_active: StrictBool
    safety_faults: tuple[NonEmptyStr, ...] = ()
    active_job_id: Optional[NonEmptyStr] = None
    last_command: CommandAck
    locks: tuple[LockView, ...] = ()
    data_quality: DataQuality = DataQuality.OK

    @model_validator(mode="after")
    def _check_snapshot_consistency(self) -> DashboardSnapshot:
        if len(set(self.latched_faults)) != len(self.latched_faults):
            raise ValueError("latched_faults must not contain duplicates.")
        if FaultCode.NONE in self.latched_faults:
            raise ValueError("latched_faults must not contain FaultCode.NONE.")
        if len(set(self.safety_faults)) != len(self.safety_faults):
            raise ValueError("safety_faults must not contain duplicates.")
        names = [lock.name for lock in self.locks]
        if len(set(names)) != len(names):
            raise ValueError("locks must not contain duplicate lock names.")
        if (self.estop_active or not self.plc_ok) and self.cell_state != CellState.FAULT:
            raise ValueError(
                "cell_state must be FAULT when estop_active is True or plc_ok is False."
            )
        return self

    @classmethod
    def from_state_message(
        cls,
        message: CellStateMessage,
        *,
        locks: Union[Mapping[str, ResourceLockStatus], Iterable[ResourceLockStatus]] = (),
        latched_faults: Iterable[FaultCode] = (),
        active_job_id: Optional[str] = None,
    ) -> DashboardSnapshot:
        """Create a dashboard snapshot from a canonical :class:`CellStateMessage`."""
        if not isinstance(message, CellStateMessage):
            raise TypeError(
                f"message must be a CellStateMessage; got {type(message).__name__}."
            )
        lock_views: list[LockView] = []
        if isinstance(locks, Mapping):
            for name, status in locks.items():
                if not isinstance(name, str) or not name.strip():
                    raise TypeError("lock mapping keys must be non-empty strings.")
                view = LockView.from_status(status)
                if view.name != name.strip():
                    raise ValueError(
                        f"lock mapping key {name!r} does not match lock name "
                        f"{view.name!r}."
                    )
                lock_views.append(view)
        elif isinstance(locks, (str, bytes)) or not isinstance(locks, Iterable):
            raise TypeError(
                "locks must be a mapping or iterable of ResourceLockStatus."
            )
        else:
            for status in locks:
                if not isinstance(status, ResourceLockStatus):
                    raise TypeError(
                        "locks entries must be ResourceLockStatus; "
                        f"got {type(status).__name__}."
                    )
                lock_views.append(LockView.from_status(status))

        if isinstance(latched_faults, (str, bytes)) or not isinstance(
            latched_faults, Iterable
        ):
            raise TypeError("latched_faults must be an iterable of FaultCode.")
        latched_list: list[FaultCode] = []
        for code in latched_faults:
            if not isinstance(code, FaultCode):
                raise TypeError(
                    f"latched_faults entries must be FaultCode; "
                    f"got {type(code).__name__}."
                )
            latched_list.append(code)

        if active_job_id is not None:
            if not isinstance(active_job_id, str) or not active_job_id.strip():
                raise ValueError("active_job_id must be a non-empty string or None.")
            active_job_id = active_job_id.strip()

        merged_faults = list(
            dict.fromkeys(
                [
                    *message.safety.faults,
                    *(code.value for code in message.safety.fault_codes),
                ]
            )
        )
        return cls(
            timestamp=message.timestamp,
            seq=message.seq,
            cell_state=message.cell_state,
            active_fault=message.active_fault,
            latched_faults=tuple(dict.fromkeys(latched_list)),
            robot_state=message.robot.robot_state,
            fixture_state=message.fixture.state,
            fixture_angle_rad=message.fixture.angle_rad,
            clamps_state=message.clamps.state,
            plc_ok=message.safety.plc_ok,
            estop_active=message.safety.estop_active,
            safety_faults=tuple(merged_faults),
            active_job_id=active_job_id,
            last_command=message.last_command,
            locks=tuple(lock_views),
            data_quality=message.data_quality.quality,
        )


SnapshotProvider = Callable[[], DashboardSnapshot]


class CellDashboard:
    """Rich TUI renderer and live refresh loop for cell status snapshots."""

    def __init__(
        self,
        snapshot_provider: SnapshotProvider,
        *,
        console: Optional[Console] = None,
        title: str = DEFAULT_TITLE,
    ) -> None:
        if not callable(snapshot_provider):
            raise TypeError("snapshot_provider must be callable.")
        if console is not None and not isinstance(console, Console):
            raise TypeError("console must be a rich Console or None.")
        if not isinstance(title, str) or not title.strip():
            raise ValueError("title must be a non-empty string.")
        self._snapshot_provider: SnapshotProvider = snapshot_provider
        self._console: Console = Console() if console is None else console
        self._title: str = title.strip()

    @classmethod
    def from_bridge(
        cls,
        bridge: Any,
        *,
        console: Optional[Console] = None,
        title: str = DEFAULT_TITLE,
    ) -> CellDashboard:
        """Build a dashboard backed by ``bridge.dashboard_snapshot()``."""
        provider = getattr(bridge, "dashboard_snapshot", None)
        if not callable(provider):
            raise TypeError(
                "bridge must expose a callable dashboard_snapshot() method."
            )
        return cls(provider, console=console, title=title)

    @property
    def title(self) -> str:
        """Return the dashboard title text."""
        return self._title

    @property
    def console(self) -> Console:
        """Return the active rich console."""
        return self._console

    def _resolve_snapshot(
        self,
        snapshot: Optional[DashboardSnapshot],
    ) -> tuple[Optional[DashboardSnapshot], Optional[str]]:
        if snapshot is not None:
            if not isinstance(snapshot, DashboardSnapshot):
                return (
                    None,
                    f"Dashboard snapshot error: expected DashboardSnapshot, "
                    f"got {type(snapshot).__name__}.",
                )
            return snapshot, None
        try:
            produced = self._snapshot_provider()
        except Exception as exc:
            return (
                None,
                f"Dashboard snapshot error: {type(exc).__name__}: {exc}",
            )
        if not isinstance(produced, DashboardSnapshot):
            return (
                None,
                "Dashboard snapshot error: provider returned "
                f"{type(produced).__name__}, expected DashboardSnapshot.",
            )
        return produced, None

    def _render_error(self, message: str) -> RenderableType:
        return Panel(
            Text(message, style="bold red"),
            title=Text(self._title),
            border_style="red",
            box=box.ASCII,
        )

    def _render_snapshot(self, snapshot: DashboardSnapshot) -> RenderableType:
        if snapshot.cell_state == CellState.FAULT:
            state_style = "bold red"
        elif snapshot.cell_state in (CellState.READY, CellState.COMPLETE):
            state_style = "bold green"
        else:
            state_style = "bold yellow"

        header = Panel(
            Group(
                Text(self._title, style="bold"),
                Text(
                    f"seq={snapshot.seq} timestamp={format_utc_ms(snapshot.timestamp)}"
                ),
            ),
            border_style="cyan",
            box=box.ASCII,
        )

        summary = Table.grid(padding=(0, 2))
        summary.add_column(style="bold")
        summary.add_column()
        summary.add_row(Text("Cell state"), Text(snapshot.cell_state.value, style=state_style))
        summary.add_row(
            Text("Active fault"),
            Text(
                snapshot.active_fault.value,
                style="bold red" if snapshot.active_fault != FaultCode.NONE else "green",
            ),
        )
        summary.add_row(
            Text("Latched faults"),
            Text(
                ", ".join(code.value for code in snapshot.latched_faults) or "none"
            ),
        )
        summary.add_row(Text("Robot state"), Text(snapshot.robot_state.value))
        summary.add_row(
            Text("Fixture"),
            Text(
                f"{snapshot.fixture_state.value} "
                f"(angle={snapshot.fixture_angle_rad:.3f} rad)"
            ),
        )
        summary.add_row(Text("Clamps"), Text(snapshot.clamps_state.value))
        summary.add_row(
            Text("PLC"),
            Text("OK" if snapshot.plc_ok else "NOT OK", style="green" if snapshot.plc_ok else "bold red"),
        )
        summary.add_row(
            Text("E-stop"),
            Text(
                "ACTIVE" if snapshot.estop_active else "clear",
                style="bold red" if snapshot.estop_active else "green",
            ),
        )
        summary.add_row(Text("Active job"), Text(snapshot.active_job_id or "-"))
        summary.add_row(
            Text("Last command"),
            Text(
                f"{snapshot.last_command.decision_id} "
                f"[{snapshot.last_command.status.value}] "
                f"{snapshot.last_command.message}"
            ),
        )
        summary.add_row(Text("Data quality"), Text(snapshot.data_quality.value))
        summary_panel = Panel(
            summary,
            title=Text("Cell State"),
            border_style="blue",
            box=box.ASCII,
        )

        locks_table = Table(box=box.ASCII, expand=True)
        locks_table.add_column("Lock", style="bold")
        locks_table.add_column("Status")
        locks_table.add_column("Owner")
        locks_table.add_column("Operation")
        if snapshot.locks:
            for lock in snapshot.locks:
                locks_table.add_row(
                    Text(lock.name),
                    Text(
                        "HELD" if lock.held else "FREE",
                        style="bold yellow" if lock.held else "green",
                    ),
                    Text(lock.owner_command_id or "-"),
                    Text(lock.operation or "-"),
                )
        else:
            locks_table.add_row(Text("(none)"), Text("FREE"), Text("-"), Text("-"))
        locks_panel = Panel(
            locks_table,
            title=Text("Active Locks"),
            border_style="magenta",
            box=box.ASCII,
        )

        has_fault = (
            snapshot.active_fault != FaultCode.NONE
            or snapshot.estop_active
            or not snapshot.plc_ok
            or bool(snapshot.safety_faults)
            or bool(snapshot.latched_faults)
        )
        if not has_fault:
            fault_body: RenderableType = Text("No active faults", style="bold green")
        else:
            fault_lines = [
                Text(
                    f"Active fault: {snapshot.active_fault.value}",
                    style="bold red",
                ),
                Text(
                    f"E-stop: {'ACTIVE' if snapshot.estop_active else 'clear'}",
                    style="bold red" if snapshot.estop_active else "green",
                ),
                Text(
                    f"PLC: {'OK' if snapshot.plc_ok else 'FAULT'}",
                    style="green" if snapshot.plc_ok else "bold red",
                ),
            ]
            if snapshot.latched_faults:
                fault_lines.append(
                    Text(
                        "Latched faults: "
                        + ", ".join(code.value for code in snapshot.latched_faults)
                    )
                )
            if snapshot.safety_faults:
                fault_lines.append(
                    Text("Safety faults: " + "; ".join(snapshot.safety_faults))
                )
            fault_body = Group(*fault_lines)
        faults_panel = Panel(
            fault_body,
            title=Text("Fault Status"),
            border_style="red" if has_fault else "green",
            box=box.ASCII,
        )

        return Group(header, summary_panel, locks_panel, faults_panel)

    def render(self, snapshot: Optional[DashboardSnapshot] = None) -> RenderableType:
        """Return a rich renderable; provider errors render an error panel."""
        resolved, error = self._resolve_snapshot(snapshot)
        if error is not None or resolved is None:
            return self._render_error(error or "Dashboard snapshot error: no snapshot.")
        return self._render_snapshot(resolved)

    def render_text(
        self,
        snapshot: Optional[DashboardSnapshot] = None,
        *,
        width: int = DEFAULT_WIDTH,
    ) -> str:
        """Render to plain text without ANSI escapes (for logs/tests/headless use)."""
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise ValueError("width must be a positive integer.")
        stream = io.StringIO()
        console = Console(
            file=stream,
            width=width,
            force_terminal=False,
            color_system=None,
            legacy_windows=False,
            highlight=False,
            markup=False,
        )
        console.print(self.render(snapshot))
        return stream.getvalue()

    def run(
        self,
        *,
        refresh_hz: float = DEFAULT_REFRESH_HZ,
        duration_s: Optional[float] = None,
        stop_event: Optional[threading.Event] = None,
        screen: bool = False,
    ) -> None:
        """Run the live refresh loop until ``duration_s`` elapses or stop_event is set."""
        if (
            isinstance(refresh_hz, bool)
            or not isinstance(refresh_hz, (int, float))
            or not math.isfinite(float(refresh_hz))
            or float(refresh_hz) <= 0.0
        ):
            raise ValueError("refresh_hz must be a finite positive number.")
        if duration_s is not None:
            if (
                isinstance(duration_s, bool)
                or not isinstance(duration_s, (int, float))
                or not math.isfinite(float(duration_s))
                or float(duration_s) < 0.0
            ):
                raise ValueError("duration_s must be a finite non-negative number or None.")
        if stop_event is not None and not isinstance(stop_event, threading.Event):
            raise TypeError("stop_event must be a threading.Event or None.")

        interval_s = 1.0 / float(refresh_hz)
        started = time.monotonic()
        try:
            with Live(
                self.render(),
                console=self._console,
                refresh_per_second=float(refresh_hz),
                screen=screen,
            ) as live:
                while True:
                    live.update(self.render())
                    if stop_event is not None and stop_event.is_set():
                        break
                    if duration_s is not None:
                        elapsed = time.monotonic() - started
                        remaining = float(duration_s) - elapsed
                        if remaining <= 0.0:
                            break
                        wait_s = min(interval_s, remaining)
                    else:
                        wait_s = interval_s
                    if stop_event is not None:
                        if stop_event.wait(wait_s):
                            live.update(self.render())
                            break
                    else:
                        time.sleep(wait_s)
        except KeyboardInterrupt:  # pragma: no cover - interactive path
            return


__all__ = [
    "DEFAULT_TITLE",
    "DEFAULT_WIDTH",
    "DEFAULT_REFRESH_HZ",
    "LockView",
    "DashboardSnapshot",
    "SnapshotProvider",
    "CellDashboard",
]
