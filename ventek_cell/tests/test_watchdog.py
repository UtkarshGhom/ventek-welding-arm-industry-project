"""Phase 4 tests for the heartbeat, PLC-safety, and sensor-freshness Watchdog."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import pytest
from pydantic import ValidationError

import ventek_cell.core as core_pkg
from ventek_cell.adapters import (
    MockPLCSafetyAdapter,
    MockSensorAggregator,
    PLCSafetyReadError,
    PLCSafetySnapshot,
    SensorAdapterError,
)
from ventek_cell.core.coordinator import CellCoordinator
from ventek_cell.core.state_machine import CellStateMachine
from ventek_cell.core.watchdog import (
    DEFAULT_WATCHDOG_FAULT_PRECEDENCE,
    Watchdog,
    WatchdogCheckResult,
    WatchdogConfig,
    WatchdogReport,
)
from ventek_cell.schemas import (
    CellState,
    DataQuality,
    DataQualityReport,
    FaultCode,
    PayloadTimestamps,
    SensorFrame,
)

UTC_ORIGIN = datetime(2026, 10, 25, 16, 0, 0, tzinfo=timezone.utc)

CHECK_NAMES: tuple[str, ...] = ("heartbeat", "plc_safety", "sensor_freshness")


class VirtualClock:
    """Deterministic virtual UTC clock with zero wall-clock sleeping."""

    def __init__(self, start: datetime = UTC_ORIGIN) -> None:
        self._now = start
        self.slept_s: float = 0.0

    def now(self) -> datetime:
        return self._now

    def __call__(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> datetime:
        self._now = self._now + timedelta(seconds=seconds)
        return self._now

    def sleep(self, seconds: float) -> None:
        if seconds < 0.0:
            raise ValueError(f"Virtual sleep duration must be >= 0.0, got {seconds}.")
        self.slept_s += seconds
        self.advance(seconds)


def _make_timestamps(ts: datetime) -> PayloadTimestamps:
    return PayloadTimestamps(sample_time=ts, publish_time=ts, arrival_time=ts)


def _make_sensor_frame(
    sensor_id: str,
    seq: int,
    sample_time: datetime,
    *,
    quality: DataQuality = DataQuality.OK,
    is_stale: bool = False,
    reasons: tuple[str, ...] = (),
) -> SensorFrame:
    if (quality != DataQuality.OK or is_stale) and not reasons:
        reasons = ("injected frame quality issue",)
    return SensorFrame(
        producer="team3_vision",
        sensor_id=sensor_id,
        seq=seq,
        frame_id="robot_base",
        timestamps=_make_timestamps(sample_time),
        data_quality=DataQualityReport(
            quality=quality,
            is_stale=is_stale,
            reasons=reasons,
        ),
        readings={"seam_confidence": 0.99},
        is_simulated=True,
    )


class StepMonotonic:
    """Deterministic monotonic clock returning a sequence of values."""

    def __init__(self, values: Sequence[float]) -> None:
        self._values = list(values)
        self._idx = 0

    def __call__(self) -> float:
        value = self._values[min(self._idx, len(self._values) - 1)]
        self._idx += 1
        return value


class _ErrorPlc(MockPLCSafetyAdapter):
    def __init__(self, exc: Exception) -> None:
        super().__init__()
        self._exc = exc

    def read_safety_state(self) -> PLCSafetySnapshot:
        raise self._exc


class _WrongTypePlc(MockPLCSafetyAdapter):
    def read_safety_state(self) -> PLCSafetySnapshot:
        return None  # type: ignore[return-value]


class _StaticSensors(MockSensorAggregator):
    def __init__(self, report: DataQualityReport) -> None:
        super().__init__()
        self._report = report

    def list_sensor_ids(self) -> tuple[str, ...]:
        return ()

    def get_overall_quality(
        self,
        *,
        now: Optional[datetime] = None,
    ) -> DataQualityReport:
        return self._report


class _RaisingSensors(MockSensorAggregator):
    def __init__(self, exc: Exception) -> None:
        super().__init__()
        self._exc = exc

    def get_overall_quality(
        self,
        *,
        now: Optional[datetime] = None,
    ) -> DataQualityReport:
        raise self._exc


class _WrongTypeSensors(MockSensorAggregator):
    def get_overall_quality(
        self,
        *,
        now: Optional[datetime] = None,
    ) -> DataQualityReport:
        return None  # type: ignore[return-value]


class _ExpectedRaisingSensors(MockSensorAggregator):
    def __init__(self, exc: Exception) -> None:
        super().__init__()
        self._exc = exc

    def list_sensor_ids(self) -> tuple[str, ...]:
        return ("seam_cam",)

    def get_overall_quality(
        self,
        *,
        now: Optional[datetime] = None,
    ) -> DataQualityReport:
        return DataQualityReport(
            quality=DataQuality.OK,
            is_stale=False,
            sequence_gap_detected=False,
            reasons=(),
        )

    def get_data_quality(
        self,
        sensor_id: str,
        *,
        now: Optional[datetime] = None,
    ) -> DataQualityReport:
        raise self._exc


@dataclass
class WatchdogHarness:
    clock: VirtualClock
    fsm: CellStateMachine
    coordinator: CellCoordinator
    plc: MockPLCSafetyAdapter
    sensors: MockSensorAggregator
    watchdog: Watchdog
    reports: list[WatchdogReport]


def _build_harness(
    *,
    config: Optional[WatchdogConfig] = None,
    plc: Optional[MockPLCSafetyAdapter] = None,
    sensors: Optional[MockSensorAggregator] = None,
    record_sensor_frame: bool = True,
    sensor_stale_timeout_s: Optional[float] = None,
    watchdog_kwargs: Optional[dict[str, Any]] = None,
) -> WatchdogHarness:
    clock = VirtualClock()
    resolved_plc = (
        plc
        if plc is not None
        else MockPLCSafetyAdapter(latency_s=0.0, clock=clock.now, sleep_fn=clock.sleep)
    )
    if sensors is not None:
        resolved_sensors = sensors
    else:
        sensor_kwargs: dict[str, Any] = {}
        if sensor_stale_timeout_s is not None:
            sensor_kwargs["stale_timeout_s"] = sensor_stale_timeout_s
        resolved_sensors = MockSensorAggregator(
            clock=clock.now, sleep_fn=clock.sleep, **sensor_kwargs
        )
    if record_sensor_frame:
        report = resolved_sensors.record_frame(
            _make_sensor_frame("seam_cam", 1, clock.now())
        )
        assert report.quality == DataQuality.OK

    fsm = CellStateMachine(initial_state=CellState.SAFE_IDLE, clock=clock.now)

    def monotonic() -> float:
        return (clock.now() - UTC_ORIGIN).total_seconds()

    coordinator = CellCoordinator(
        state_machine=fsm,
        clock=clock.now,
        monotonic_clock=monotonic,
    )
    reports: list[WatchdogReport] = []
    kwargs: dict[str, Any] = {
        "coordinator": coordinator,
        "state_machine": fsm,
        "plc": resolved_plc,
        "sensors": resolved_sensors,
        "config": config,
        "clock": clock.now,
        "monotonic_clock": monotonic,
        "on_report": reports.append,
    }
    if watchdog_kwargs:
        kwargs.update(watchdog_kwargs)
    watchdog = Watchdog(**kwargs)
    return WatchdogHarness(
        clock=clock,
        fsm=fsm,
        coordinator=coordinator,
        plc=resolved_plc,
        sensors=resolved_sensors,
        watchdog=watchdog,
        reports=reports,
    )


def _minimal_watchdog(
    *,
    config: Optional[WatchdogConfig] = None,
    plc: Optional[MockPLCSafetyAdapter] = None,
    sensors: Optional[MockSensorAggregator] = None,
    **kwargs: Any,
) -> tuple[VirtualClock, CellStateMachine, Watchdog]:
    clock = VirtualClock()
    fsm = CellStateMachine(initial_state=CellState.SAFE_IDLE, clock=clock.now)

    def monotonic() -> float:
        return (clock.now() - UTC_ORIGIN).total_seconds()

    wd_kwargs: dict[str, Any] = {
        "state_machine": fsm,
        "plc": plc,
        "sensors": sensors,
        "config": config,
        "clock": clock.now,
        "monotonic_clock": monotonic,
    }
    wd_kwargs.update(kwargs)
    return clock, fsm, Watchdog(**wd_kwargs)


def _check_by_name(report: WatchdogReport, name: str) -> WatchdogCheckResult:
    matches = [check for check in report.checks if check.name == name]
    assert len(matches) == 1, f"expected exactly one {name!r} check"
    return matches[0]


def _failed_names(report: WatchdogReport) -> set[str]:
    return {check.name for check in report.checks if not check.healthy}


# ---------------------------------------------------------------------------
# 1. Exports & configuration
# ---------------------------------------------------------------------------


class TestWatchdogExportsAndConfig:
    def test_exports_and_core_package_reexports(self) -> None:
        for name in (
            "DEFAULT_WATCHDOG_FAULT_PRECEDENCE",
            "WatchdogCheckResult",
            "WatchdogReport",
            "WatchdogConfig",
            "WatchdogListener",
            "Watchdog",
        ):
            assert hasattr(core_pkg, name), f"ventek_cell.core missing export {name}"
        assert DEFAULT_WATCHDOG_FAULT_PRECEDENCE[0] == FaultCode.ESTOP_ACTIVE
        assert FaultCode.NONE not in DEFAULT_WATCHDOG_FAULT_PRECEDENCE

    def test_default_config_is_fail_closed(self) -> None:
        cfg = WatchdogConfig()
        assert cfg.heartbeat_timeout_s == 1.0
        assert cfg.plc_timeout_s == 0.5
        assert cfg.sensor_stale_timeout_s == 0.5
        assert cfg.poll_interval_s == 0.05
        assert cfg.max_future_skew_s == 0.0
        assert cfg.expected_heartbeat_sources == ()
        assert cfg.expected_sensor_ids == ()
        assert cfg.require_sensors_registered is True
        assert cfg.fail_on_degraded_sensor is False
        assert cfg.fail_on_sequence_gap is True

    def test_config_from_cell_config_matches_yaml(
        self,
        cell_config: dict[str, Any],
    ) -> None:
        cfg = WatchdogConfig.from_cell_config(cell_config)
        timeouts = cell_config["timeouts_s"]
        assert cfg.heartbeat_timeout_s == timeouts["heartbeat_timeout_s"]
        assert cfg.plc_timeout_s == timeouts["plc_timeout_s"]
        assert cfg.sensor_stale_timeout_s == timeouts["sensor_stale_timeout_s"]

    def test_config_from_yaml_matches_cell_config_path(self, repo_root: Path) -> None:
        config_path = repo_root / "ventek_cell" / "config" / "cell_config.yaml"
        from_yaml = WatchdogConfig.from_yaml(config_path)
        from_str = WatchdogConfig.from_yaml(str(config_path))
        assert from_yaml == from_str
        assert from_yaml.heartbeat_timeout_s == 1.0
        assert from_yaml.plc_timeout_s == 0.5
        assert from_yaml.sensor_stale_timeout_s == 0.5

    def test_from_cell_config_partial_overrides(self) -> None:
        cfg = WatchdogConfig.from_cell_config(
            {"timeouts_s": {"heartbeat_timeout_s": 2.0, "plc_timeout_s": 0.25}}
        )
        assert cfg.heartbeat_timeout_s == 2.0
        assert cfg.plc_timeout_s == 0.25
        assert cfg.sensor_stale_timeout_s == 0.5
        assert WatchdogConfig.from_cell_config({}).heartbeat_timeout_s == 1.0

    def test_config_loaders_reject_malformed_inputs(self, tmp_path: Path) -> None:
        with pytest.raises(TypeError, match="Mapping"):
            WatchdogConfig.from_cell_config([])  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="timeouts_s"):
            WatchdogConfig.from_cell_config({"timeouts_s": []})
        with pytest.raises(TypeError, match="str or Path"):
            WatchdogConfig.from_yaml(123)  # type: ignore[arg-type]
        bad = tmp_path / "bad.yaml"
        bad.write_text("- just\n- a\n- list\n", encoding="utf-8")
        with pytest.raises(ValueError, match="mapping"):
            WatchdogConfig.from_yaml(bad)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"heartbeat_timeout_s": 0.0},
            {"heartbeat_timeout_s": -1.0},
            {"heartbeat_timeout_s": True},
            {"heartbeat_timeout_s": float("nan")},
            {"plc_timeout_s": 0.0},
            {"sensor_stale_timeout_s": -0.5},
            {"poll_interval_s": 0.0},
            {"max_future_skew_s": -0.1},
            {"expected_heartbeat_sources": ["team1", "team1"]},
            {"expected_sensor_ids": ["seam_cam", "seam_cam"]},
            {"expected_sensor_ids": ["   "]},
            {"fail_on_sequence_gap": "yes"},
        ],
    )
    def test_config_rejects_invalid_invariants(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValidationError):
            WatchdogConfig(**kwargs)

    def test_check_result_and_report_validators(self) -> None:
        good_check = WatchdogCheckResult(name="heartbeat", healthy=True, reason="ok")
        assert good_check.fault_code == FaultCode.NONE
        with pytest.raises(ValidationError):
            WatchdogCheckResult(
                name="heartbeat",
                healthy=True,
                fault_code=FaultCode.HEARTBEAT_LOST,
                reason="bad",
            )
        with pytest.raises(ValidationError):
            WatchdogCheckResult(name="heartbeat", healthy=False, reason="bad")

        healthy_report = WatchdogReport(
            timestamp=UTC_ORIGIN,
            healthy=True,
            reason="ok",
            checks=(good_check,),
            cell_state_after=CellState.SAFE_IDLE,
        )
        assert healthy_report.triggered_fault is False
        with pytest.raises(ValidationError):
            WatchdogReport(
                timestamp=UTC_ORIGIN,
                healthy=True,
                fault_code=FaultCode.ESTOP_ACTIVE,
                reason="bad",
                checks=(good_check,),
                cell_state_after=CellState.FAULT,
            )
        with pytest.raises(ValidationError):
            WatchdogReport(
                timestamp=UTC_ORIGIN,
                healthy=True,
                reason="bad",
                checks=(good_check,),
                cell_state_after=CellState.FAULT,
                triggered_fault=True,
            )
        with pytest.raises(ValidationError):
            WatchdogReport(
                timestamp=UTC_ORIGIN,
                healthy=False,
                reason="bad",
                checks=(good_check,),
                cell_state_after=CellState.FAULT,
            )


# ---------------------------------------------------------------------------
# 2. Construction & validation
# ---------------------------------------------------------------------------


class TestWatchdogConstruction:
    def test_requires_coordinator_or_state_machine(self) -> None:
        with pytest.raises(ValueError, match="coordinator.*state_machine"):
            Watchdog()

    def test_rejects_wrong_types(self) -> None:
        fsm = CellStateMachine()
        coord = CellCoordinator(state_machine=fsm)
        with pytest.raises(TypeError, match="coordinator"):
            Watchdog(coordinator="nope")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="state_machine"):
            Watchdog(state_machine="nope")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="config"):
            Watchdog(state_machine=fsm, config="nope")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="clock"):
            Watchdog(state_machine=fsm, clock="nope")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="monotonic_clock"):
            Watchdog(state_machine=fsm, monotonic_clock="nope")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="on_report"):
            Watchdog(state_machine=fsm, on_report="nope")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="coordinator"):
            Watchdog(coordinator=object())  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="exact same instance"):
            Watchdog(coordinator=coord, state_machine=CellStateMachine())

    def test_timeout_overrides_and_expected_sources(self) -> None:
        clock, _fsm, wd = _minimal_watchdog(
            config=WatchdogConfig(heartbeat_timeout_s=3.0, poll_interval_s=0.2),
            heartbeat_timeout_s=0.75,
            plc_timeout_s=0.25,
            sensor_stale_timeout_s=0.4,
            poll_interval_s=0.01,
            expected_heartbeat_sources=["team1", " team2 "],
        )
        assert wd.config.heartbeat_timeout_s == 0.75
        assert wd.config.plc_timeout_s == 0.25
        assert wd.config.sensor_stale_timeout_s == 0.4
        assert wd.config.poll_interval_s == 0.01
        assert wd.config.expected_heartbeat_sources == ("team1", "team2")
        assert wd.last_report is None
        assert wd.is_running is False
        assert clock.now() == UTC_ORIGIN

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"heartbeat_timeout_s": 0.0},
            {"plc_timeout_s": -1.0},
            {"sensor_stale_timeout_s": True},
            {"poll_interval_s": float("inf")},
            {"expected_heartbeat_sources": ["team1", "team1"]},
            {"expected_heartbeat_sources": "team1"},
        ],
    )
    def test_rejects_invalid_overrides(self, kwargs: dict[str, Any]) -> None:
        fsm = CellStateMachine()
        with pytest.raises(ValueError):
            Watchdog(state_machine=fsm, **kwargs)

    def test_coordinator_only_uses_its_state_machine(self) -> None:
        fsm = CellStateMachine(initial_state=CellState.SAFE_IDLE)
        coord = CellCoordinator(state_machine=fsm)
        wd = Watchdog(coordinator=coord)
        with pytest.raises(ValueError, match="exact same instance"):
            Watchdog(coordinator=coord, state_machine=CellStateMachine())
        report = wd.poll_once()
        assert report.healthy is True
        assert report.cell_state_after == CellState.SAFE_IDLE

    def test_naive_clock_rejected(self) -> None:
        fsm = CellStateMachine(initial_state=CellState.SAFE_IDLE)
        with pytest.raises(ValueError, match="timezone-aware"):
            Watchdog(state_machine=fsm, clock=lambda: datetime(2026, 10, 25, 16, 0, 0))


# ---------------------------------------------------------------------------
# 3. Heartbeat monitoring
# ---------------------------------------------------------------------------


class TestHeartbeatMonitoring:
    def test_default_healthy_poll(self) -> None:
        h = _build_harness()
        report = h.watchdog.poll_once()
        assert report.healthy is True
        assert report.fault_code == FaultCode.NONE
        assert report.triggered_fault is False
        assert report.timestamp == h.clock.now()
        assert report.cell_state_after == CellState.SAFE_IDLE
        assert report.reason == "All watchdog checks passed."
        assert tuple(check.name for check in report.checks) == CHECK_NAMES
        assert all(check.healthy for check in report.checks)
        assert _check_by_name(report, "heartbeat").reason == (
            "No heartbeat sources expected or recorded."
        )
        assert h.reports == [report]
        assert h.watchdog.last_report == report
        assert h.fsm.state == CellState.SAFE_IDLE
        assert len(h.fsm.history) == 0

    def test_poll_normalizes_non_utc_aware_now(self) -> None:
        h = _build_harness()
        plus_five = timezone(timedelta(hours=5))
        report = h.watchdog.poll_once(now=h.clock.now().astimezone(plus_five))
        assert report.timestamp == h.clock.now()
        assert report.timestamp.tzinfo == timezone.utc

    def test_poll_rejects_naive_now(self) -> None:
        h = _build_harness()
        with pytest.raises(ValueError, match="timezone-aware"):
            h.watchdog.poll_once(now=datetime(2026, 10, 25, 16, 0, 0))

    def test_missing_expected_heartbeat_has_grace_then_trips(self) -> None:
        h = _build_harness(
            watchdog_kwargs={
                "expected_heartbeat_sources": ["team1"],
                "sensors": None,
            }
        )
        # Exactly at the timeout boundary is still allowed (strict > check).
        h.clock.advance(1.0)
        ok_report = h.watchdog.poll_once()
        assert ok_report.healthy is True
        assert _check_by_name(ok_report, "heartbeat").reason == (
            "Heartbeat checks passed (1 source(s) monitored)."
        )

        h.clock.advance(0.01)
        report = h.watchdog.poll_once()
        assert report.healthy is False
        assert report.fault_code == FaultCode.HEARTBEAT_LOST
        assert report.triggered_fault is True
        assert report.cell_state_after == CellState.FAULT
        assert _failed_names(report) == {"heartbeat"}
        heartbeat = _check_by_name(report, "heartbeat")
        assert heartbeat.fault_code == FaultCode.HEARTBEAT_LOST
        assert heartbeat.detail_source == "team1"
        assert "Missing heartbeat from 'team1'" in heartbeat.reason
        assert h.fsm.state == CellState.FAULT
        assert h.fsm.active_fault == FaultCode.HEARTBEAT_LOST
        assert [(r.from_state, r.to_state) for r in h.fsm.history] == [
            (CellState.SAFE_IDLE, CellState.FAULT)
        ]

    def test_recorded_heartbeat_stale_then_recovered_does_not_clear_fault(self) -> None:
        h = _build_harness(
            watchdog_kwargs={
                "expected_heartbeat_sources": ["team1"],
                "sensors": None,
            }
        )
        h.watchdog.record_heartbeat("team1")
        h.clock.advance(0.9)
        assert h.watchdog.poll_once().healthy is True

        h.clock.advance(0.2)
        report = h.watchdog.poll_once()
        assert report.healthy is False
        assert report.fault_code == FaultCode.HEARTBEAT_LOST
        assert "Heartbeat stale for 'team1'" in _check_by_name(
            report, "heartbeat"
        ).reason
        assert h.fsm.state == CellState.FAULT

        h.watchdog.record_heartbeat("team1")
        recovered = h.watchdog.poll_once()
        assert recovered.healthy is True
        assert recovered.triggered_fault is False
        assert recovered.cell_state_after == CellState.FAULT
        assert h.fsm.state == CellState.FAULT
        assert h.fsm.active_fault == FaultCode.HEARTBEAT_LOST

    def test_future_heartbeat_skew_is_rejected(self) -> None:
        h = _build_harness(
            watchdog_kwargs={"expected_heartbeat_sources": ["team1"]}
        )
        h.watchdog.record_heartbeat("team1", h.clock.now() + timedelta(seconds=0.5))
        report = h.watchdog.poll_once()
        assert report.healthy is False
        assert report.fault_code == FaultCode.HEARTBEAT_LOST
        check = _check_by_name(report, "heartbeat")
        assert "future" in check.reason
        assert check.detail_source == "team1"

        h2 = _build_harness(
            config=WatchdogConfig(max_future_skew_s=0.5),
            watchdog_kwargs={"expected_heartbeat_sources": ["team1"]},
        )
        h2.watchdog.record_heartbeat(
            "team1", h2.clock.now() + timedelta(seconds=0.4)
        )
        assert h2.watchdog.poll_once().healthy is True
        h2.watchdog.record_heartbeat(
            "team1", h2.clock.now() + timedelta(seconds=0.6)
        )
        assert h2.watchdog.poll_once().fault_code == FaultCode.HEARTBEAT_LOST

    def test_reset_heartbeat_baseline(self) -> None:
        h = _build_harness(
            watchdog_kwargs={
                "expected_heartbeat_sources": ["team1"],
                "sensors": None,
            }
        )
        h.clock.advance(0.8)
        h.watchdog.reset_heartbeat_baseline()
        assert h.watchdog.poll_once().healthy is True
        h.clock.advance(0.5)
        assert h.watchdog.poll_once().healthy is True
        h.clock.advance(0.51)
        assert h.watchdog.poll_once().fault_code == FaultCode.HEARTBEAT_LOST

        # Baseline reset after a fault must not clear the fault.
        baseline_now = h.clock.now()
        h.watchdog.reset_heartbeat_baseline(baseline_now)
        report = h.watchdog.poll_once()
        assert report.healthy is True
        assert h.fsm.state == CellState.FAULT

    def test_explicit_poll_now_uses_override(self) -> None:
        h = _build_harness(
            watchdog_kwargs={
                "expected_heartbeat_sources": ["team1"],
                "sensors": None,
            }
        )
        h.watchdog.record_heartbeat("team1")
        future = h.clock.now() + timedelta(seconds=2.0)
        report = h.watchdog.poll_once(now=future)
        assert report.healthy is False
        assert report.fault_code == FaultCode.HEARTBEAT_LOST
        assert report.timestamp == future

    def test_invalid_heartbeat_inputs(self) -> None:
        h = _build_harness()
        with pytest.raises(ValueError, match="source"):
            h.watchdog.record_heartbeat("   ")
        with pytest.raises(ValueError, match="source"):
            h.watchdog.record_heartbeat(1)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="timezone-aware"):
            h.watchdog.record_heartbeat("team1", datetime(2026, 10, 25, 16, 0, 0))
        with pytest.raises(ValueError, match="datetime"):
            h.watchdog.record_heartbeat("team1", "now")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="timezone-aware"):
            h.watchdog.reset_heartbeat_baseline(datetime(2026, 10, 25, 16, 0, 0))


# ---------------------------------------------------------------------------
# 4. PLC safety monitoring
# ---------------------------------------------------------------------------


class TestPlcMonitoring:
    def test_healthy_plc_check(self) -> None:
        h = _build_harness()
        report = h.watchdog.poll_once()
        plc_check = _check_by_name(report, "plc_safety")
        assert plc_check.healthy is True
        assert plc_check.detail_source == "plc_safety"
        assert "PLC safety healthy" in plc_check.reason

    def test_no_plc_configured(self) -> None:
        _clock, _fsm, wd = _minimal_watchdog()
        report = wd.poll_once()
        assert report.healthy is True
        assert _check_by_name(report, "plc_safety").reason == (
            "No PLC safety adapter configured."
        )
        assert _check_by_name(report, "sensor_freshness").reason == (
            "No sensor aggregator configured."
        )

    @pytest.mark.parametrize(
        ("injector", "expected_fault", "reason_fragments"),
        [
            (
                lambda plc: plc.inject_estop(True, reason="operator e-stop"),
                FaultCode.ESTOP_ACTIVE,
                ("PLC E-stop active", "operator e-stop"),
            ),
            (
                lambda plc: plc.inject_guard_open(True, reason="guard ajar"),
                FaultCode.PLC_SAFETY_FAULT,
                ("guard ajar", "guard_closed=False"),
            ),
            (
                lambda plc: plc.inject_relay_trip(True, reason="relay stuck"),
                FaultCode.PLC_SAFETY_FAULT,
                ("relay stuck", "safety_relay_ok=False"),
            ),
            (
                lambda plc: plc.inject_interlock_fault(True, reason="gate open"),
                FaultCode.PLC_SAFETY_FAULT,
                ("gate open", "interlocks_ok=False"),
            ),
            (
                lambda plc: plc.inject_heartbeat_loss(True, reason="plc hb lost"),
                FaultCode.PLC_SAFETY_FAULT,
                ("plc hb lost", "plc_heartbeat_ok=False"),
            ),
            (
                lambda plc: plc.inject_timeout(True, reason="plc read timeout"),
                FaultCode.COMMAND_TIMEOUT,
                ("PLC safety read failed", "plc read timeout"),
            ),
        ],
    )
    def test_plc_fault_injections_are_reported_and_trip_fault(
        self,
        injector: Any,
        expected_fault: FaultCode,
        reason_fragments: tuple[str, ...],
    ) -> None:
        h = _build_harness()
        injector(h.plc)
        report = h.watchdog.poll_once()
        assert report.healthy is False
        assert report.fault_code == expected_fault
        assert report.triggered_fault is True
        assert report.cell_state_after == CellState.FAULT
        assert _failed_names(report) == {"plc_safety"}
        plc_check = _check_by_name(report, "plc_safety")
        assert plc_check.fault_code == expected_fault
        assert plc_check.detail_source == "plc_safety"
        for fragment in reason_fragments:
            assert fragment in plc_check.reason
        assert h.fsm.state == CellState.FAULT
        assert h.fsm.active_fault == expected_fault

    def test_clearing_plc_injection_does_not_clear_fault(self) -> None:
        h = _build_harness()
        h.plc.inject_guard_open(True)
        assert h.watchdog.poll_once().fault_code == FaultCode.PLC_SAFETY_FAULT
        h.plc.clear_injections()
        report = h.watchdog.poll_once()
        assert report.healthy is True
        assert report.triggered_fault is False
        assert report.cell_state_after == CellState.FAULT
        assert h.fsm.state == CellState.FAULT
        assert h.fsm.active_fault == FaultCode.PLC_SAFETY_FAULT

    def test_plc_read_latency_beyond_timeout_fails(self) -> None:
        clock = VirtualClock()
        plc = MockPLCSafetyAdapter(
            latency_s=0.6,
            timeout_s=1.0,
            clock=clock.now,
            sleep_fn=clock.sleep,
        )
        fsm = CellStateMachine(initial_state=CellState.SAFE_IDLE, clock=clock.now)
        wd = Watchdog(
            state_machine=fsm,
            plc=plc,
            config=WatchdogConfig(plc_timeout_s=0.5),
            clock=clock.now,
            monotonic_clock=lambda: (clock.now() - UTC_ORIGIN).total_seconds(),
        )
        report = wd.poll_once()
        assert report.healthy is False
        assert report.fault_code == FaultCode.COMMAND_TIMEOUT
        check = _check_by_name(report, "plc_safety")
        assert check.fault_code == FaultCode.COMMAND_TIMEOUT
        assert "exceeded timeout" in check.reason
        assert "elapsed=0.600s" in check.reason

    def test_plc_estop_outranks_latency_timeout(self) -> None:
        clock = VirtualClock()
        plc = MockPLCSafetyAdapter(
            latency_s=0.6,
            timeout_s=1.0,
            clock=clock.now,
            sleep_fn=clock.sleep,
        )
        plc.inject_estop(True, reason="e-stop during slow read")
        fsm = CellStateMachine(initial_state=CellState.SAFE_IDLE, clock=clock.now)
        wd = Watchdog(
            state_machine=fsm,
            plc=plc,
            config=WatchdogConfig(plc_timeout_s=0.5),
            clock=clock.now,
            monotonic_clock=lambda: (clock.now() - UTC_ORIGIN).total_seconds(),
        )
        report = wd.poll_once()
        assert report.fault_code == FaultCode.ESTOP_ACTIVE
        check = _check_by_name(report, "plc_safety")
        assert "elapsed=0.600s" in check.reason

    def test_non_finite_monotonic_duration_fails_closed(self) -> None:
        h = _build_harness(
            watchdog_kwargs={"monotonic_clock": StepMonotonic([0.0, float("nan")])}
        )
        report = h.watchdog.poll_once()
        assert report.healthy is False
        assert report.fault_code == FaultCode.PLC_SAFETY_FAULT
        assert "non-finite" in _check_by_name(report, "plc_safety").reason

    def test_custom_plc_read_errors(self) -> None:
        h_custom = _build_harness(
            plc=_ErrorPlc(PLCSafetyReadError("custom plc trip", FaultCode.ESTOP_ACTIVE))
        )
        report = h_custom.watchdog.poll_once()
        assert report.fault_code == FaultCode.ESTOP_ACTIVE
        check = _check_by_name(report, "plc_safety")
        assert check.fault_code == FaultCode.ESTOP_ACTIVE
        assert "custom plc trip" in check.reason

        h_generic = _build_harness(plc=_ErrorPlc(RuntimeError("driver exploded")))
        report_generic = h_generic.watchdog.poll_once()
        assert report_generic.fault_code == FaultCode.PLC_SAFETY_FAULT
        assert "Unexpected PLC safety read error" in _check_by_name(
            report_generic, "plc_safety"
        ).reason

        h_wrong = _build_harness(plc=_WrongTypePlc())
        report_wrong = h_wrong.watchdog.poll_once()
        assert report_wrong.fault_code == FaultCode.PLC_SAFETY_FAULT
        assert "invalid snapshot type" in _check_by_name(
            report_wrong, "plc_safety"
        ).reason

        h_bad_code = _build_harness(
            plc=_ErrorPlc(PLCSafetyReadError("no code", FaultCode.NONE))
        )
        report_bad_code = h_bad_code.watchdog.poll_once()
        assert report_bad_code.fault_code == FaultCode.PLC_SAFETY_FAULT

    def test_non_short_circuit_and_fault_precedence(self) -> None:
        h = _build_harness(
            watchdog_kwargs={"expected_heartbeat_sources": ["team1"]}
        )
        h.clock.advance(1.5)
        h.plc.inject_estop(True, reason="operator e-stop")
        h.sensors.inject_stale("seam_cam", reason="camera frozen")
        report = h.watchdog.poll_once()
        assert report.healthy is False
        assert report.fault_code == FaultCode.ESTOP_ACTIVE
        assert tuple(check.name for check in report.checks) == CHECK_NAMES
        assert _failed_names(report) == {
            "heartbeat",
            "plc_safety",
            "sensor_freshness",
        }
        assert _check_by_name(report, "heartbeat").fault_code == (
            FaultCode.HEARTBEAT_LOST
        )
        assert _check_by_name(report, "sensor_freshness").fault_code == (
            FaultCode.SENSOR_STALE
        )
        assert report.triggered_fault is True
        assert h.fsm.active_fault == FaultCode.ESTOP_ACTIVE
        assert h.fsm.latched_faults == (FaultCode.ESTOP_ACTIVE,)

    def test_duplicate_fault_is_suppressed_and_new_fault_escalates(self) -> None:
        h = _build_harness()
        h.plc.inject_estop(True, reason="operator e-stop")
        first = h.watchdog.poll_once()
        assert first.triggered_fault is True
        history_len = len(h.fsm.history)
        assert history_len == 1

        second = h.watchdog.poll_once()
        assert second.healthy is False
        assert second.fault_code == FaultCode.ESTOP_ACTIVE
        assert second.triggered_fault is False
        assert len(h.fsm.history) == history_len

        h.plc.clear_injections()
        h.plc.inject_guard_open(True, reason="guard opened")
        third = h.watchdog.poll_once()
        assert third.fault_code == FaultCode.PLC_SAFETY_FAULT
        assert third.triggered_fault is True
        assert len(h.fsm.history) == history_len + 1
        assert h.fsm.latched_faults == (
            FaultCode.ESTOP_ACTIVE,
            FaultCode.PLC_SAFETY_FAULT,
        )
        # The first latching fault retains active priority.
        assert h.fsm.active_fault == FaultCode.ESTOP_ACTIVE


# ---------------------------------------------------------------------------
# 5. Sensor freshness monitoring
# ---------------------------------------------------------------------------


class TestSensorMonitoring:
    def test_fresh_ok_sensor_passes(self) -> None:
        h = _build_harness()
        report = h.watchdog.poll_once()
        check = _check_by_name(report, "sensor_freshness")
        assert check.healthy is True
        assert check.reason == "Sensor freshness checks passed (1 registered)."

    def test_no_sensor_frames_fails_closed(self) -> None:
        _clock, _fsm, wd = _minimal_watchdog(
            sensors=MockSensorAggregator(clock=lambda: UTC_ORIGIN)
        )
        report = wd.poll_once(now=UTC_ORIGIN)
        assert report.healthy is False
        assert report.fault_code == FaultCode.SENSOR_INVALID
        assert _failed_names(report) == {"sensor_freshness"}
        check = _check_by_name(report, "sensor_freshness")
        assert check.fault_code == FaultCode.SENSOR_INVALID
        assert "INVALID" in check.reason
        assert check.detail_source == "sensors"

    def test_require_sensors_registered_false_allows_no_frames(self) -> None:
        sensors = MockSensorAggregator(clock=lambda: UTC_ORIGIN)
        _clock, _fsm, wd = _minimal_watchdog(
            config=WatchdogConfig(require_sensors_registered=False),
            sensors=sensors,
        )
        report = wd.poll_once(now=UTC_ORIGIN)
        assert report.healthy is True
        assert _check_by_name(report, "sensor_freshness").reason == (
            "No sensors registered or required."
        )

    def test_expected_sensor_missing_is_reported(self) -> None:
        h = _build_harness(
            config=WatchdogConfig(expected_sensor_ids=("weld_cam",))
        )
        report = h.watchdog.poll_once()
        assert report.healthy is False
        assert report.fault_code == FaultCode.SENSOR_INVALID
        check = _check_by_name(report, "sensor_freshness")
        assert check.fault_code == FaultCode.SENSOR_INVALID
        assert "Expected sensor 'weld_cam' is not registered" in check.reason
        assert check.detail_source == "weld_cam"

        h2 = _build_harness(
            config=WatchdogConfig(expected_sensor_ids=("seam_cam",))
        )
        assert h2.watchdog.poll_once().healthy is True

    def test_require_sensors_registered_false_still_enforces_expected_ids(
        self,
    ) -> None:
        sensors = MockSensorAggregator(clock=lambda: UTC_ORIGIN)
        _clock, _fsm, wd = _minimal_watchdog(
            config=WatchdogConfig(
                require_sensors_registered=False,
                expected_sensor_ids=("seam_cam",),
            ),
            sensors=sensors,
        )
        report = wd.poll_once(now=UTC_ORIGIN)
        assert report.healthy is False
        assert report.fault_code == FaultCode.SENSOR_INVALID

    def test_injected_stale_sensor_trips_fault(self) -> None:
        h = _build_harness()
        h.sensors.inject_stale("seam_cam", reason="camera frozen")
        report = h.watchdog.poll_once()
        assert report.healthy is False
        assert report.fault_code == FaultCode.SENSOR_STALE
        assert report.triggered_fault is True
        check = _check_by_name(report, "sensor_freshness")
        assert check.fault_code == FaultCode.SENSOR_STALE
        assert "stale" in check.reason.lower()
        assert check.detail_source == "sensors"
        assert h.fsm.state == CellState.FAULT

    def test_expected_sensor_injected_stale_reports_sensor_source(self) -> None:
        h = _build_harness(
            config=WatchdogConfig(expected_sensor_ids=("seam_cam",))
        )
        h.sensors.inject_stale("seam_cam", reason="lens fogged")
        report = h.watchdog.poll_once()
        assert report.fault_code == FaultCode.SENSOR_STALE
        check = _check_by_name(report, "sensor_freshness")
        assert check.detail_source == "seam_cam"
        assert "Sensor 'seam_cam' data is stale" in check.reason
        assert "lens fogged" in check.reason

    def test_injected_invalid_sensor_trips_fault(self) -> None:
        h = _build_harness()
        h.sensors.inject_invalid("seam_cam", reason="crc mismatch")
        report = h.watchdog.poll_once()
        assert report.healthy is False
        assert report.fault_code == FaultCode.SENSOR_INVALID
        check = _check_by_name(report, "sensor_freshness")
        assert check.fault_code == FaultCode.SENSOR_INVALID
        assert "INVALID" in check.reason
        assert "crc mismatch" in check.reason

    def test_aged_frame_trips_stale_fault(self) -> None:
        h = _build_harness()
        h.clock.advance(0.6)
        report = h.watchdog.poll_once()
        assert report.healthy is False
        assert report.fault_code == FaultCode.SENSOR_STALE
        assert "camera" not in report.fault_code.value.lower()

    def test_watchdog_stale_timeout_applies_below_mock_timeout(self) -> None:
        h = _build_harness(
            config=WatchdogConfig(sensor_stale_timeout_s=0.5),
            sensor_stale_timeout_s=5.0,
        )
        h.clock.advance(0.6)
        report = h.watchdog.poll_once()
        assert report.healthy is False
        assert report.fault_code == FaultCode.SENSOR_STALE
        assert "exceeded stale timeout" in _check_by_name(
            report, "sensor_freshness"
        ).reason

    def test_degraded_frame_requires_opt_in(self) -> None:
        h = _build_harness()
        quality = h.sensors.record_frame(
            _make_sensor_frame(
                "seam_cam",
                2,
                h.clock.now(),
                quality=DataQuality.DEGRADED,
                reasons=("low seam confidence",),
            )
        )
        assert quality.quality == DataQuality.DEGRADED
        report = h.watchdog.poll_once()
        assert report.healthy is True
        assert "DEGRADED" not in report.reason

        h2 = _build_harness(
            config=WatchdogConfig(fail_on_degraded_sensor=True)
        )
        h2.sensors.record_frame(
            _make_sensor_frame(
                "seam_cam",
                2,
                h2.clock.now(),
                quality=DataQuality.DEGRADED,
                reasons=("low seam confidence",),
            )
        )
        report2 = h2.watchdog.poll_once()
        assert report2.healthy is False
        assert report2.fault_code == FaultCode.SENSOR_INVALID
        check = _check_by_name(report2, "sensor_freshness")
        assert "DEGRADED" in check.reason
        assert "low seam confidence" in check.reason

    def test_sequence_gap_trips_fault_by_default(self) -> None:
        h = _build_harness()
        h.sensors.record_frame(_make_sensor_frame("seam_cam", 2, h.clock.now()))
        quality = h.sensors.record_frame(
            _make_sensor_frame("seam_cam", 4, h.clock.now())
        )
        assert quality.sequence_gap_detected is True
        report = h.watchdog.poll_once()
        assert report.healthy is False
        assert report.fault_code == FaultCode.SEQUENCE_GAP
        check = _check_by_name(report, "sensor_freshness")
        assert check.fault_code == FaultCode.SEQUENCE_GAP
        assert "sequence gap" in check.reason.lower()
        assert "expected_seq=3" in check.reason
        assert "actual_seq=4" in check.reason
        assert report.triggered_fault is True

    def test_sequence_gap_can_be_disabled(self) -> None:
        h = _build_harness(config=WatchdogConfig(fail_on_sequence_gap=False))
        h.sensors.record_frame(_make_sensor_frame("seam_cam", 2, h.clock.now()))
        h.sensors.record_frame(_make_sensor_frame("seam_cam", 4, h.clock.now()))
        report = h.watchdog.poll_once()
        assert report.healthy is True

    @pytest.mark.parametrize(
        ("report_model", "expected_fault", "expected_fragment"),
        [
            (
                DataQualityReport(
                    quality=DataQuality.INVALID,
                    is_stale=True,
                    sequence_gap_detected=True,
                    reasons=("corrupt",),
                ),
                FaultCode.SENSOR_INVALID,
                "INVALID",
            ),
            (
                DataQualityReport(
                    quality=DataQuality.DEGRADED,
                    is_stale=True,
                    sequence_gap_detected=False,
                    reasons=("late",),
                ),
                FaultCode.SENSOR_STALE,
                "stale",
            ),
            (
                DataQualityReport(
                    quality=DataQuality.DEGRADED,
                    is_stale=False,
                    sequence_gap_detected=True,
                    reasons=("gap",),
                ),
                FaultCode.SEQUENCE_GAP,
                "sequence gap",
            ),
            (
                DataQualityReport(
                    quality=DataQuality.OK,
                    is_stale=False,
                    sequence_gap_detected=False,
                    age_s=1.0,
                    reasons=(),
                ),
                FaultCode.SENSOR_STALE,
                "exceeded stale timeout",
            ),
        ],
    )
    def test_overall_quality_classification(
        self,
        report_model: DataQualityReport,
        expected_fault: FaultCode,
        expected_fragment: str,
    ) -> None:
        sensors = _StaticSensors(report_model)
        _clock, _fsm, wd = _minimal_watchdog(sensors=sensors)
        report = wd.poll_once(now=UTC_ORIGIN)
        assert report.healthy is False
        assert report.fault_code == expected_fault
        check = _check_by_name(report, "sensor_freshness")
        assert expected_fragment.lower() in check.reason.lower()

    def test_sensor_errors_fail_closed(self) -> None:
        _c1, _f1, wd_custom = _minimal_watchdog(
            sensors=_RaisingSensors(
                SensorAdapterError("sensor bus offline", FaultCode.SENSOR_STALE)
            )
        )
        report_custom = wd_custom.poll_once(now=UTC_ORIGIN)
        assert report_custom.fault_code == FaultCode.SENSOR_STALE
        assert "Sensor freshness check failed: sensor bus offline" in (
            _check_by_name(report_custom, "sensor_freshness").reason
        )

        _c2, _f2, wd_generic = _minimal_watchdog(
            sensors=_RaisingSensors(RuntimeError("driver crashed"))
        )
        report_generic = wd_generic.poll_once(now=UTC_ORIGIN)
        assert report_generic.fault_code == FaultCode.SENSOR_INVALID
        assert "Unexpected sensor adapter error" in _check_by_name(
            report_generic, "sensor_freshness"
        ).reason

        _c3, _f3, wd_wrong = _minimal_watchdog(sensors=_WrongTypeSensors())
        report_wrong = wd_wrong.poll_once(now=UTC_ORIGIN)
        assert report_wrong.fault_code == FaultCode.SENSOR_INVALID
        assert "invalid overall quality type" in _check_by_name(
            report_wrong, "sensor_freshness"
        ).reason

        _c4, _f4, wd_none = _minimal_watchdog(
            sensors=_RaisingSensors(
                SensorAdapterError("unknown code", FaultCode.NONE)
            )
        )
        assert wd_none.poll_once(now=UTC_ORIGIN).fault_code == (
            FaultCode.SENSOR_INVALID
        )

    def test_expected_sensor_quality_read_error_fails_closed(self) -> None:
        sensors = _ExpectedRaisingSensors(
            SensorAdapterError("cam link down", FaultCode.SENSOR_STALE)
        )
        _clock, _fsm, wd = _minimal_watchdog(
            config=WatchdogConfig(expected_sensor_ids=("seam_cam",)),
            sensors=sensors,
        )
        report = wd.poll_once(now=UTC_ORIGIN)
        assert report.healthy is False
        assert report.fault_code == FaultCode.SENSOR_STALE
        check = _check_by_name(report, "sensor_freshness")
        assert check.detail_source == "seam_cam"
        assert "quality read failed: cam link down" in check.reason

    def test_sensor_fault_precedence_invalid_over_stale_over_gap(self) -> None:
        # Mock aggregate: one sensor invalid, another stale, another gap.
        h = _build_harness()
        h.sensors.record_frame(
            _make_sensor_frame("weld_cam", 1, h.clock.now())
        )
        h.sensors.record_frame(
            _make_sensor_frame("gap_cam", 3, h.clock.now())
        )
        h.sensors.record_frame(
            _make_sensor_frame("gap_cam", 5, h.clock.now())
        )
        h.sensors.inject_stale("weld_cam", reason="weld cam frozen")
        h.sensors.inject_invalid("seam_cam", reason="seam cam corrupt")
        report = h.watchdog.poll_once()
        assert report.fault_code == FaultCode.SENSOR_INVALID
        check = _check_by_name(report, "sensor_freshness")
        assert "weld_cam" in check.reason
        assert "gap_cam" in check.reason
        assert "seam_cam" in check.reason


# ---------------------------------------------------------------------------
# 6. Coordinator integration, listeners, background thread
# ---------------------------------------------------------------------------


class TestCoordinatorIntegrationAndLifecycle:
    def test_coordinator_path_clears_safe_clearance(self) -> None:
        h = _build_harness()
        h.coordinator.set_robot_safe_clearance(True)
        h.plc.inject_estop(True, reason="operator e-stop")
        report = h.watchdog.poll_once()
        assert report.fault_code == FaultCode.ESTOP_ACTIVE
        assert h.coordinator.current_state == CellState.FAULT
        assert h.coordinator.is_robot_at_safe_clearance() is False

    def test_state_machine_only_path_trips_fault(self) -> None:
        clock = VirtualClock()
        fsm = CellStateMachine(initial_state=CellState.SAFE_IDLE, clock=clock.now)
        plc = MockPLCSafetyAdapter(clock=clock.now, sleep_fn=clock.sleep)
        plc.inject_guard_open(True, reason="guard open")
        wd = Watchdog(state_machine=fsm, plc=plc, clock=clock.now)
        report = wd.poll_once()
        assert report.fault_code == FaultCode.PLC_SAFETY_FAULT
        assert report.triggered_fault is True
        assert fsm.state == CellState.FAULT
        assert fsm.active_fault == FaultCode.PLC_SAFETY_FAULT

    def test_listeners_deduplicate_and_isolate_failures(self) -> None:
        added: list[WatchdogReport] = []
        h = _build_harness()
        h.watchdog.add_listener(added.append)
        h.watchdog.add_listener(added.append)
        report = h.watchdog.poll_once()
        assert added == [report]
        assert h.reports == [report]

        h.watchdog.remove_listener(added.append)
        h.watchdog.poll_once()
        assert len(added) == 1
        assert len(h.reports) == 2

        def broken(_report: WatchdogReport) -> None:
            raise RuntimeError("listener exploded")

        h2 = _build_harness(watchdog_kwargs={"on_report": broken})
        survivor: list[WatchdogReport] = []
        h2.watchdog.add_listener(survivor.append)
        report2 = h2.watchdog.poll_once()
        assert report2.healthy is True
        assert survivor == [report2]

        same: list[WatchdogReport] = []
        h3 = _build_harness(watchdog_kwargs={"on_report": same.append})
        h3.watchdog.add_listener(same.append)
        h3.watchdog.poll_once()
        assert len(same) == 1

        with pytest.raises(TypeError, match="callable"):
            h3.watchdog.add_listener("nope")  # type: ignore[arg-type]
        h3.watchdog.remove_listener(lambda _report: None)

    def test_background_thread_start_poll_stop_and_context_manager(self) -> None:
        h = _build_harness()
        fired = threading.Event()
        received: list[WatchdogReport] = []
        lock = threading.Lock()

        def listener(report: WatchdogReport) -> None:
            with lock:
                received.append(report)
            fired.set()

        h.watchdog.add_listener(listener)
        h.watchdog.start()
        try:
            assert h.watchdog.is_running is True
            assert fired.wait(timeout=3.0)
            h.watchdog.start()  # idempotent
            assert h.watchdog.is_running is True
        finally:
            h.watchdog.stop()
        assert h.watchdog.is_running is False
        h.watchdog.stop()  # idempotent
        with lock:
            assert received
            assert all(report.healthy for report in received)
        assert h.watchdog.last_report == received[-1]

        with h.watchdog as entered:
            assert entered is h.watchdog
            assert h.watchdog.is_running is True
        assert h.watchdog.is_running is False

        with pytest.raises(ValueError, match="timeout_s"):
            h.watchdog.stop(timeout_s=-1.0)

    def test_background_loop_handles_unexpected_poll_exception(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        h = _build_harness(
            config=WatchdogConfig(poll_interval_s=0.01)
        )

        def boom(now: Optional[datetime] = None) -> WatchdogReport:
            raise RuntimeError("kaboom")

        monkeypatch.setattr(h.watchdog, "poll_once", boom)
        h.watchdog.start()
        try:
            deadline = time.monotonic() + 3.0
            while h.fsm.state != CellState.FAULT and time.monotonic() < deadline:
                time.sleep(0.01)
        finally:
            h.watchdog.stop()
        assert h.fsm.state == CellState.FAULT
        assert h.fsm.active_fault == FaultCode.UNKNOWN_FAULT
        assert len(h.fsm.history) == 1
        assert h.reports
        assert h.reports[0].triggered_fault is True
        assert all(report.fault_code == FaultCode.UNKNOWN_FAULT for report in h.reports)
        report = h.watchdog.last_report
        assert report is not None
        assert report.healthy is False
        assert report.fault_code == FaultCode.UNKNOWN_FAULT
        assert report.checks == ()
        assert "kaboom" in report.reason

    def test_handle_loop_exception_is_duplicate_suppressed(self) -> None:
        h = _build_harness()
        h.watchdog._handle_loop_exception(RuntimeError("first"))
        first = h.watchdog.last_report
        assert first is not None
        assert first.fault_code == FaultCode.UNKNOWN_FAULT
        assert first.triggered_fault is True
        history_len = len(h.fsm.history)

        h.watchdog._handle_loop_exception(RuntimeError("second"))
        second = h.watchdog.last_report
        assert second is not None
        assert second.fault_code == FaultCode.UNKNOWN_FAULT
        assert second.triggered_fault is False
        assert len(h.fsm.history) == history_len
        assert len(h.reports) == 2

    def test_concurrent_poll_once_is_thread_safe(self) -> None:
        h = _build_harness()
        received: list[WatchdogReport] = []
        guard = threading.Lock()
        errors: list[BaseException] = []

        def listener(report: WatchdogReport) -> None:
            with guard:
                received.append(report)

        h.watchdog.add_listener(listener)
        h.watchdog.remove_listener(h.reports.append)  # isolate from on_report

        def worker() -> None:
            try:
                for _ in range(10):
                    report = h.watchdog.poll_once()
                    if not report.healthy:
                        errors.append(AssertionError(report.reason))
            except BaseException as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10.0)
        assert not errors
        assert all(not thread.is_alive() for thread in threads)
        with guard:
            assert len(received) == 40
            assert all(report.healthy for report in received)
        assert h.fsm.state == CellState.SAFE_IDLE
