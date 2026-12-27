# VENTEK Team 2 (`ventek_cell/`) Implementation Plan

> **Strict Phase Gate Rule:** Work progresses one atomic phase at a time. **Wait for explicit user confirmation between phases before starting the next phase.**

## Hard Boundaries

- All Team 2 code lives exclusively inside `ventek_cell/`.
- Zero mutation to existing monorepo files outside `ventek_cell/`.
- Preserve compatibility with frozen v0.1 JSON contracts in `integration/schemas/`.
- Reject unvalidated AI commands; PLC interface is strictly read-only in software.
- No `rclpy` dependency in Phases 1–4; core logic remains pure Python and testable offline. Phase 5 isolates `rclpy` behind lazy, dependency-guarded imports in `ros_node/cell_bridge.py` (ROS 2 is not installed; simulation-first offline tests).
- Do not bypass manual reset requirements after E-stop, collision, or PLC fault.

---

## Phase 1: Project Scaffold, Config & Contract Schemas — `[x]` Complete

- **Deliverables:**
  - Project scaffold: `ventek_cell/__init__.py`, `pyproject.toml`, `plan.md`, `memory.md`, placeholder subpackage `__init__.py` files (`core/`, `adapters/`, `ros_node/`, `observability/`).
  - Centralized cell configuration: `ventek_cell/config/cell_config.yaml`.
  - Contract schemas: `ventek_cell/schemas/enums.py` and `ventek_cell/schemas/contracts.py`.
  - Schema and config unit tests in `ventek_cell/tests/`.
- **Acceptance Criteria:**
  - `[x]` All `.py` files compile cleanly via `python -m py_compile`.
  - `[x]` `config/cell_config.yaml` loads cleanly via `yaml.safe_load` with exact values reconciled against source configs.
  - `[x]` `pytest` passes **141 passed** from both repo root (`0.45–0.51s`) and `ventek_cell/` (`0.45–0.50s`) without requiring ROS 2 / `rclpy`.
  - `[x]` All 3 auditors returned `RE-AUDIT: PASS` (0 CRITICAL, 0 MAJOR).
  - `[x]` Zero edits to files outside `ventek_cell/`.
  - `[x]` Confirmed before starting Phase 2.

## Phase 2: State Machine, Coordinator & Unit Tests — `[x]` Complete

- **Deliverables:**
  - `ventek_cell/core/state_machine.py` — 9-state deterministic FSM with explicit `ALLOWED_TRANSITIONS` (`MappingProxyType`, zero self-transitions), latching fault precedence, secondary `FAULT -> FAULT` handling, clock-before-mutation atomicity, and manual ack + safety check + fresh command fault recovery.
  - `ventek_cell/core/coordinator.py` — thread-safe command arbitration, idempotency cache keyed by `command_id` (`CellCommand.decision_id`), `robot_lock` / `fixture_lock` resource locking with `_clearance_epoch` TOCTOU protection, and injectable safety/clearance/recovery/verifier hooks.
  - `ventek_cell/core/__init__.py` — public package exports for Phase 2 core orchestration.
  - `ventek_cell/tests/test_state_machine.py` and `ventek_cell/tests/test_coordinator.py` — comprehensive unit tests covering nominal transitions, forbidden transitions, idempotent replay, conflicts, `robot_lock`/`fixture_lock` enforcement, concurrency, and fault recovery.
- **Acceptance Criteria:**
  - `[x]` Explicit transition table deterministically rejects illegal transitions (zero self-transitions).
  - `[x]` Duplicate `command_id` / `CellCommand.decision_id` submissions are handled idempotently without re-executing motion (`idempotent_replay=True` only on exact cache hit).
  - `[x]` `rotate_fixture` is blocked unless `robot_lock` / safe clearance is confirmed with matching `_clearance_epoch`.
  - `[x]` `pytest` passes **430 passed** from both repo root and `ventek_cell/` without requiring ROS 2 / `rclpy`.
  - `[x]` `py_compile`, `ruff check`, and `mypy --python-version 3.10` pass (0 errors across Phase 2 modules; 0 errors in tests via native `mypy`).
  - `[x]` **3/3 auditor `RE-AUDIT: PASS` (0 CRITICAL, 0 MAJOR)**.
  - `[x]` Confirmed before starting Phase 3.

## Phase 3: Adapter Interfaces, Mocks & End-to-End Nominal Workflow — `[x]` Complete

- **Deliverables:**
  - `ventek_cell/adapters/base.py` — exact 4 ABCs (`RobotAdapter`, `FixtureClampAdapter`, strictly read-only `PLCSafetyAdapter`, `SensorAggregator`), constants aligned with `cell_config.yaml`, adapter exception hierarchy, and strict immutable snapshot models (`FixtureClampSnapshot`, `PLCSafetySnapshot`, `TrajectoryExecutionResult`, `SensorSnapshot`).
  - `ventek_cell/adapters/mocks.py` — stateful deterministic mock implementations (`MockRobotAdapter`, `MockFixtureClampAdapter`, `MockPLCSafetyAdapter`, `MockSensorAggregator`) with virtual-clock latency simulation and fault-injection hooks.
  - `ventek_cell/adapters/__init__.py` — public package exports for Phase 3 adapter interfaces, mocks, and constants (including `DEFAULT_JOINT_LIMITS_RAD`).
  - `ventek_cell/tests/test_adapters_workflow.py` — adapter contract tests, fault-injection tests, and nominal end-to-end workflow test (`load_job -> scan -> rotate_fixture -> execute_weld -> COMPLETE`).
- **Acceptance Criteria:**
  - `[x]` All mock adapters conform strictly to the 4 ABCs, including strictly read-only `PLCSafetyAdapter`.
  - `[x]` Latency simulation and fault-injection hooks run deterministically offline (virtual-clock `ClockFn`/`SleepFn`, zero wall-clock blocking).
  - `[x]` Normal end-to-end workflow test (`load_job -> scan -> rotate_fixture -> execute_weld -> COMPLETE`) passes cleanly.
  - `[x]` `pytest` passes **470 passed** (`1.15–1.20s` from both repo root and `ventek_cell/`).
  - `[x]` `py_compile`, `ruff check`, and `mypy --python-version 3.10` pass with 0 errors on `adapters/` and `test_adapters_workflow.py`.
  - `[x]` **3/3 auditor `RE-AUDIT: PASS` (0 CRITICAL, 0 MAJOR)**.
  - `[x]` Confirmed before starting Phase 4.

## Phase 4: Safety Gate, Watchdog & Fault Injection Tests — `[x]` Complete

- **Deliverables:**
  - `ventek_cell/core/safety_gate.py` — synchronous `SafetyGate.verify()` before `rotate_fixture` / `execute_weld`: command freshness, idempotency, robot/fixture readiness, clamp lock interlocks (including `engaged_count <= cell_config["clamps"]["count"]`), PLC health, E-stop inactivity, trajectory bounds, AI validation status, and sensor quality. Returns an immutable `SafetyGateVerdict` with 10 non-short-circuiting `SafetyCheckResult`s and exposes `as_coordinator_hook()`.
  - `ventek_cell/core/watchdog.py` — heartbeat, PLC-safety, and sensor-freshness monitors transitioning FSM immediately to `FAULT` on timeout/safety trip; duplicate `FAULT -> FAULT` suppression; optional background monitor thread; never clears or auto-resumes faults.
  - `ventek_cell/tests/test_safety_gate.py` (135 tests), `ventek_cell/tests/test_watchdog.py` (81 tests), and `ventek_cell/tests/test_fault_injection.py` (13 tests) — **229 new Phase 4 tests**.
  - **Fault injection tests**: `E-stop trip`, `stale sensor`, `sequence gap`, `PLC guard open`, `illegal transition`, `auto-resume rejection`, and `manual recovery` (requiring explicit human `acknowledge_fault` + safety re-verification + fresh command).
- **Acceptance Criteria:**
  - `[x]` `SafetyGate.verify()` fails closed on any failed precondition before `rotate_fixture` / `execute_weld` (all 10 checks evaluated, fault precedence deterministic, hook failures reject the command without executing handlers).
  - `[x]` Watchdog immediately transitions FSM to `FAULT` on heartbeat, PLC, or sensor freshness timeout (plus latency timeout, non-finite duration, and loop exceptions).
  - `[x]` No auto-resume from `FAULT`; manual recovery strictly requires explicit human confirmation, safety re-verification, and a fresh command id (replay of fault-trigger or consumed reset ids rejected).
  - `[x]` All fault injection tests pass deterministically offline (virtual clock, zero wall-clock blocking).
  - `[x]` `pytest` passes **699 passed** (470 baseline + 229 Phase 4) from both repo root and `ventek_cell/`.
  - `[x]` `python -m compileall -q ventek_cell`, `ruff check ventek_cell`, and `mypy --python-version 3.10` pass (0 errors on Phase 4 core modules; 0 errors on Phase 4 test files via `--follow-imports=skip` to avoid the Python 3.13 `numpy` stub syntax issue under `--python-version 3.10`).
  - `[x]` Confirmed before starting Phase 5.

## Phase 5: ROS 2 Bridge, Observability & Final Validation — `[x]` Complete

- **Resolved Decisions:**
  - Target ROS 2 environment: **ROS 2 not installed / simulation-first** — `rclpy` is lazily imported and dependency-guarded; all pure-Python logic and tests run offline.
  - Dashboard stack: **TUI with `rich`** (minimal zero-bloat live status panels).
- **Deliverables:**
  - `ventek_cell/observability/logger.py` — thread-safe append-only JSONL `AuditLogger` writing strict `AuditEvent` lines (UTC `Z` millisecond timestamps, monotonic `evt_NNNNNN` ids) for `state_transition`, `safety_gate_verdict`, and `fault_event`; default path resolves to `data/logs/ventek_cell/cell_events.jsonl` from `cell_config.yaml` `observability` settings; listener wiring helpers for `CellStateMachine`, `SafetyGate`, and `Watchdog` (healthy/duplicate watchdog polls ignored); `read_audit_events()` validating parser.
  - `ventek_cell/observability/dashboard.py` — `rich` TUI for canonical `/cell/state` projection (cell state, active/latched faults, PLC/E-stop, robot/fixture/clamp state, last command), active `robot_lock` / `fixture_lock` ownership, and fault status; pure `DashboardSnapshot.from_state_message()` + `CellDashboard.render_text()` offline-testable and live `run()` loop.
  - `ventek_cell/observability/__init__.py` — public observability exports.
  - `ventek_cell/ros_node/cell_bridge.py` — pure-Python `CellBridge` reconciling `/cell/state` (frozen v0.1 `cell_state.schema.json` via `CellStateMessage.to_v01_cell_state_dict()`) with `/ventek/cell/robot_state`, `/ventek/cell/fixture_state`, and `/ventek/cell/execution_status` per `ros2_topics.yaml`; fail-closed snapshot builder (PLC E-stop/guard fault forces `FAULT`, invalid sensor quality sets `valid=False`); inbound routing for `/ventek/autonomy/command` (Team 1) and 11 telemetry channels from Teams 3/4/5/6; Team 2 service name constants reconciled against `ros2_topics.yaml`; `RclpyCellNode` thin `rclpy` wrapper using lazily loaded bindings and JSON `std_msgs/String` simulation-first transport.
  - `ventek_cell/ros_node/__init__.py` — public bridge exports.
  - `ventek_cell/tests/test_observability.py` (68 tests), `ventek_cell/tests/test_ros_bridge.py` (66 tests), and `ventek_cell/tests/test_phase5_e2e.py` (4 end-to-end validation tests) — **138 new Phase 5 tests**.
  - **Final end-to-end validation** across nominal `load_job -> rotate_fixture -> scan -> execute_weld -> COMPLETE` audit/bridge/dashboard flow, E-stop/watchdog fault capture + manual-reset recovery, invalid/unvalidated AI command rejection without hardware trigger, and `RclpyCellNode` fake-bindings publish/command/telemetry flow.
- **Acceptance Criteria:**
  - `[x]` JSONL audit logs are strict valid `AuditEvent` lines, UTC millisecond-timestamped, and capture state transitions, safety gate verdicts, and fault events (listener-wired offline tests + E2E).
  - `[x]` Thin `rclpy` bridge isolates ROS 2 dependencies from pure-Python core modules (no import-time `rclpy`; lazy `_load_rclpy()` with helpful `Ros2UnavailableError`; all 138 Phase 5 tests run offline without ROS 2).
  - `[x]` Topic/service contract constants match `ventek_autonomous_welding/config/ros2_topics.yaml` and `cell_config.yaml` (verified by tests); bridge `/cell/state` payloads validate against frozen v0.1 `integration/schemas/cell_state.schema.json`.
  - `[x]` Final end-to-end validation passes with `rich` dashboard rendering `/cell/state`, active locks, and fault status.
  - `[x]` `pytest` passes **837 passed** (699 baseline + 138 Phase 5) from both repo root and `ventek_cell/` without ROS 2.
  - `[x]` `python -m compileall -q ventek_cell`, `ruff check ventek_cell`, and `mypy --python-version 3.10` pass (0 errors on `observability/` and `ros_node/`; 0 errors on Phase 5 test files via `--follow-imports=skip`).
  - `[x]` **Explicit user sign-off received — Phase 5 complete. All 5 phases implemented.**
