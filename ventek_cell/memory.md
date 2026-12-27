# VENTEK Team 2 (`ventek_cell/`) Architectural Memory & Decision Log

## Environment & Runtime Baseline

- **Python runtime:** `3.13.12` (package declares `requires-python = ">=3.10"`).
- **Verified core/dev dependencies:**
  - `pydantic`: `2.9.2` (`pyproject.toml`: `>=2.0`)
  - `PyYAML`: `6.0.2` (`pyproject.toml`: `>=6.0`)
  - `pytest`: `9.1.1` (`pyproject.toml` optional `dev`: `>=7.0`)
  - `jsonschema`: `4.26.0` (`pyproject.toml` optional `dev`: `>=4.0`)
- **ROS 2 (`rclpy`):** Not required and deliberately **not imported** in Phases 1–4.

## Repository Isolation Guarantee

- **Zero mutation to existing monorepo files:** All Team 2 v0.1 rebuild artifacts live strictly inside `ventek_cell/`. Existing files under `src/`, `integration/`, `ventek_autonomous_welding/`, and `ventek_cell_description/` remain untouched.

## Contract & Configuration Discrepancies Recorded

### 1. `DataQuality` Status Enum
- **Source schema:** `integration/schemas/process_feedback.schema.json` defines `data_quality.status` as `["OK", "DEGRADED", "STALE", "INVALID"]`.
- **Team 2 design choice:** The `DataQuality` enum uses `{OK, DEGRADED, INVALID}`. Staleness and sequence gaps are represented explicitly via boolean fields `is_stale` and `sequence_gap_detected` on `DataQualityReport` rather than collapsing them into a single status string.

### 2. Joint Naming (`joint_1..joint_6` vs. `joint_a1..joint_a6`)
- **Standardized on:** `["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]`.
- **Observed split across existing repo:**
  - `ventek_autonomous_welding/config/robot_config.yaml` uses `joint_1..joint_6`.
  - `ventek_cell_description/config/fanuc_controllers.yaml` uses `joint_1..joint_6`.
  - `integration/schemas/trajectory.schema.json` defines `joint_names` as an unconstrained array of strings (compatible with `joint_1..joint_6`).
  - `src/team2_orchestration/orchestrator.py` and `integration/examples/cell_state_ready.json` use `joint_a1..joint_a6`.
- **Note on robot model metadata:** `robot_config.yaml` lists `manufacturer: "KUKA"`, `model: "KR 6 R900"` (comment: `# Update based on actual robot`), whereas `ventek_cell_description/config/fanuc_controllers.yaml` configures `fanuc_arm_controller`. Both use `joint_1..joint_6`.

### 3. Coordinate Frame ID Mapping
- **Consolidated baseline chain:** `camera_optical -> assembly_world -> robot_base -> robot_flange -> welding_tcp`
- **Default state frame:** `"robot_base"` (matches `integration/examples/cell_state_ready.json`).
- **Mapping to `ventek_autonomous_welding/config/system_config.yaml`:**

| `cell_config.yaml` key | Consolidated baseline (`ventek_cell`) | `system_config.yaml` |
|---|---|---|
| `frames.world` | `assembly_world` | `world` |
| `frames.robot_base` | `robot_base` | `robot_base_link` |
| `frames.robot_flange` | `robot_flange` | *(not listed)* |
| `frames.tcp` | `welding_tcp` | `welding_torch_tip` |
| `frames.camera` | `camera_optical` | `camera_link` |
| `frames.fixture_base` | `fixture_base` | `fixture_base_link` |

### 4. Workspace Envelope Shapes
- `ventek_autonomous_welding/config/safety_limits.yaml` defines a **cylinder** (`radius_m: 0.9`, `height_m: 1.5`, `base_height_m: 0.0`).
- `ventek_autonomous_welding/config/system_config.yaml` defines a **box** (`x: [-1.5, 1.5]`, `y: [-1.5, 1.5]`, `z: [0.0, 2.0]`).
- Both are retained explicitly in `cell_config.yaml` under `safety.workspace_cylinder` and `safety.workspace_box_m`.

### 5. Fixture Unit Conversions
- `robot_config.yaml` specifies `fixture.rotation_range_deg: 360` → mapped to symmetric radians and **floored** to `angle_min_rad: -3.141592`, `angle_max_rad: 3.141592` so limits remain strictly inside `[-π, +π]` (avoiding rounding overshoot past `math.pi`).
- `robot_config.yaml` specifies `fixture.max_rotation_speed_deg_s: 30` → `max_rotation_speed_rad_s: 0.523599`.
- `system_config.yaml` specifies `execution.fixture_rotation_speed: 10.0` (deg/s) → `default_rotation_speed_rad_s: 0.174533`.
- Source robot/fixture/safety fields reconciled into `cell_config.yaml`: `robot.tool_weight_kg: 3.5`, `fixture.position_relative_to_robot_m: {x: 0.8, y: 0.0, z: 0.3}`, `safety.max_joint_velocity_scale: 0.8`, `safety.collision_check_rate_hz: 100`, `safety.hold_position_after_stop: true`, `safety.check_self_collision: true`, `safety.check_environment_collision: true`, and `safety.fault_response`.

### 6. ROS 2 Topic Naming, QoS & Services
- `ventek_cell/config/cell_config.yaml` stores `ros_bridge.state_topic: "/cell/state"` as configuration metadata only (no `rclpy` usage in Phase 1).
- `ventek_autonomous_welding/config/ros2_topics.yaml` defines namespaced topics under `/ventek/cell/*` with QoS and rates for Phase 5 reconciliation:
  - `/ventek/cell/robot_state` (`best_effort`, 100 Hz)
  - `/ventek/cell/fixture_state` (`best_effort`, 10 Hz)
  - `/ventek/cell/execution_status` (`reliable`, 10 Hz)
- Team 2 ROS 2 services defined in `ros2_topics.yaml` (Phase 5):
  - `/ventek/cell/execute_weld` (`ventek_srvs/srv/ExecuteWeld`)
  - `/ventek/cell/move_fixture` (`ventek_srvs/srv/MoveFixture`)
  - `/ventek/cell/emergency_stop` (`std_srvs/srv/Trigger`)

### 7. Additional Schema, Enum & Legacy Discrepancies
- **`CommandAction.PAUSE` vs. legacy action string:** `ventek_cell.schemas.enums.CommandAction.PAUSE` uses `"pause"`, whereas legacy `src/team2_orchestration/orchestrator.py` and `integration/examples/decision_pause.json` use `"pause_execution"`. Adapters/translators must map legacy decision payloads explicitly.
- **`UnitsSpec` vs. config & `trajectory.schema.json`:** `ventek_cell.schemas.contracts.UnitsSpec` models `{position, angle, time}` (all SI), whereas `cell_config.yaml` additionally records `units.quaternion_order: "xyzw"`, and `integration/schemas/trajectory.schema.json` uses `units.joint_position: "rad"` instead of `units.angle: "rad"`.
- **`CellState` (9 states) vs. `decision.schema.json`:** Team 2's canonical `CellState` enum defines `INITIALIZING`, `SAFE_IDLE`, `READY`, `SCANNING`, `ROTATING_FIXTURE`, `EXECUTING`, `COMPLETE`, `PAUSED`, `FAULT` (with E-stop represented as `FAULT` + `FaultCode.ESTOP_ACTIVE` / `safety.estop_active=True`, and `moving`/`welding` in `RobotOperationalState`). Team 1's `integration/schemas/decision.schema.json` defines `SCANNING`, `PLANNING`, `VALIDATING`, `READY`, `EXECUTING`, `PAUSED`, `REPLANNING`, `FAULT`, `COMPLETE`.
- **External repo observation (untouched):** `integration/examples/cell_state_fault.json` sets `"valid": true` alongside `"plc_ok": false` and `"estop_active": true` (zero-mutation rule: file left unmodified).
- **Phase 2 idempotency key mapping (`command_id` vs. `decision_id`):** `CellCommand.decision_id` (matching frozen v0.1 `integration/schemas/decision.schema.json` and `integration/schemas/cell_state.schema.json`'s `last_command.decision_id`) serves as the wire/v0.1 equivalent of the `command_id` idempotency key for Phase 2's `core/coordinator.py`.
- **Phase 4 `safety_gate.py` constraint:** `ClampStatePayload.engaged_count` is unbounded above (`ge=0`), so `core/safety_gate.py` must explicitly enforce `engaged_count <= cell_config["clamps"]["count"]` (4).
- **Python 3.10–3.13 `(str, Enum)` discipline:** Always access `.value` explicitly when serializing or formatting `(str, Enum)` members rather than relying on `str(member)` (whose formatting differs between Python 3.10 and Python 3.11+).

## Resolved Phase 5 Decisions (Confirmed by User)

1. **ROS 2 distribution:** ROS 2 is **not installed / simulation-first**. `rclpy` stays isolated behind lazy, dependency-guarded imports (`_load_rclpy()`), and all logic/tests run offline without ROS 2.
2. **Dashboard implementation choice:** **TUI with `rich`** (minimal zero-bloat live status panel).

## Phase 2 Architectural Decisions (`ventek_cell/core/`)

- **Exact 9×9 Transition Matrix & Secondary Faults:** `ALLOWED_TRANSITIONS` is wrapped in `MappingProxyType` with strictly zero self-transitions (`is_transition_allowed(s, s) is False`). Secondary faults enter via `enter_fault()`, emitting accepted `FAULT -> FAULT` records while preserving latching fault priority (`ESTOP_ACTIVE`, `COLLISION_DETECTED`, `PLC_SAFETY_FAULT`) and resetting fault acknowledgement.
- **Clock Atomicity & Lock Ordering:** `CellStateMachine` evaluates and normalizes `_clock()` timestamps inside `state_machine._lock` **before** mutating any FSM field (raising/naive/non-`datetime` clocks cause zero state mutation). Transition listeners are snapshotted under lock and invoked **outside** `state_machine._lock`. Strict lock ordering rule: `coordinator._lock -> state_machine._lock` (never invert inside listeners).
- **Fault Acknowledgement & Recovery Replay Blocking:** Superseded `ack_command_id` values are added to `_blocked_recovery_command_ids` on secondary `enter_fault()` or when overwritten by a different ID in `acknowledge_fault()`. The active `ack_command_id` remains allowed in `clear_fault()` so a single fresh `RESET_FAULT` command can both acknowledge and clear; both are blocked upon clear. `_blocked_recovery_command_ids` is intentionally unbounded for the lifetime of the FSM instance to prevent replay of historical fault-triggering and consumed recovery command IDs.
- **Coordinator Resource Locking & State Arbitration:**
  - `_clearance_epoch` guards safe-clearance checks against TOCTOU races; acquiring `robot_lock` invalidates `_robot_safe_clearance`.
  - Public lock acquisitions are rejected while in `FAULT`.
  - `LOAD_JOB` is restricted strictly to `SAFE_IDLE` with exclusive locks free.
  - `PAUSE` / `ABORT` are rejected while exclusive locks are held (emergency stops go through `trigger_fault()`; cooperative cancellation is deferred to Phases 3/4).
  - Concurrent `FAULT` handling preserves `active_fault` and `fault_acknowledged` on handler exceptions.
  - `RESET_FAULT` clears `_active_job_id`.
- **Idempotency Semantics:** `idempotent_replay=True` is returned **only** on an exact idempotency cache hit; `False` is returned on payload conflict and on concurrent in-flight duplicate (`DUPLICATE_COMMAND`).
- **Injectable Safety Hooks:** `SafetyGateHook`, `ClearanceChecker`, `RecoveryChecker`, and `SafetyVerifier` callback hooks are wired in `core/coordinator.py` ready for Phase 3 adapters and Phase 4 `SafetyGate` / `Watchdog`.

## Phase 3 Architectural Decisions (`ventek_cell/adapters/`)

- **Exact 4 ABCs & Virtual-Clock Deterministic Mocks:** `adapters/base.py` defines exactly 4 ABCs (`RobotAdapter`, `FixtureClampAdapter`, strictly read-only `PLCSafetyAdapter`, `SensorAggregator`). `adapters/mocks.py` provides 4 stateful deterministic mock implementations driven by injectable virtual-clock `ClockFn`/`SleepFn` (zero wall-clock blocking; latency simulation invoked outside `RLock`).
- **Joint Limits Constant Export:** Exact `cell_config.yaml` `joint_limits_rad` values are used in `DEFAULT_JOINT_LIMITS_RAD` and exported from `adapters/__init__.py`.
- **Construct-Before-Mutate Atomicity:** Both `MockRobotAdapter` (`move_tcp`, `execute_trajectory`) and `MockFixtureClampAdapter` (`rotate_to` overflow guard) validate and construct new immutable states before mutating internal state.
- **`MockRobotAdapter.move_tcp()` Scope:** Validates `frame_id == self._frame_id` without FK/IK, leaving joint positions and safe-clearance state unchanged.
- **`MockFixtureClampAdapter` Semantics:** Applies un-clamped `angle_error_rad` offset; `lock_clamps()` and `unlock_clamps()` preserve `ClampState.ERROR` and `_jammed` fault state; `DEFAULT_FIXTURE_ANGLE_TOL_RAD = 1e-3` is a local software default (no matching key in `cell_config.yaml`).
- **`MockPLCSafetyAdapter` Isolation & Required Heartbeat:** Conforms strictly to the read-only `PLCSafetyAdapter` ABC while exposing simulation-only `inject_*`/`clear_injections` helpers. `PLCSafetySnapshot.plc_heartbeat_ok` is a required `StrictBool` with no fail-open default.
- **`MockSensorAggregator` Fail-Closed Quality & Validation:** Returns fail-closed `INVALID` with `is_stale=True` for unknown sensors or empty overall quality; includes unseen fault-injected sensors in `get_overall_quality()`; `is_fresh()` checks freshness only; `SensorSnapshot` enforces cross-field consistency (`frame is None => quality != OK`, matching `sensor_id`/`last_seq`/`last_sample_time`, and `age_s` vs. `data_quality.age_s` within `1e-9`); raises uniform `SensorAdapterError` on adapter errors.
- **`TrajectoryExecutionResult.message` Default:** Defaults to `""` rather than `"trajectory completed"` so failed/incomplete results do not carry a misleading success message.

## Phase 4 Architectural Decisions (`ventek_cell/core/safety_gate.py`, `watchdog.py`)

- **SafetyGate Check Matrix & Fail-Closed Semantics:** `SafetyGate.verify()` evaluates exactly 10 checks in fixed order: `command_freshness`, `idempotency`, `robot_readiness`, `fixture_readiness_bounds`, `clamp_interlocks`, `plc_health`, `estop_inactive`, `trajectory_bounds`, `ai_command_validation`, and `sensor_quality`. All checks are non-short-circuiting so every failure is reported. Any exception, non-`bool` return, or malformed adapter snapshot fails closed.
- **`SafetyGateConfig` Validation:** `joint_limits_rad` keys must exactly match `joint_names` (partial override is rejected). `SafetyGateVerdict.to_hook_result()` returns `None` when allowed or `(fault_code, reason)` for `coordinator.safety_gate_hook`.
- **Coordinator Hook Distinction:** A SafetyGate hook rejection returns `FAILED` on the command result **without** entering FSM `FAULT` (pre-flight rejection, no handler executed). State-changing events (watchdog polls, runtime E-stop) latch `FAULT`. Completed and failed command results are both cached by `decision_id`; replay returns `idempotent_replay=True` with `DUPLICATE_COMMAND` and never re-executes.
- **Watchdog Three-Monitor Design:** Non-short-circuiting monitors `heartbeat`, `plc_safety`, `sensor_freshness` run in fixed order. On unhealthy report calls `coordinator.trigger_fault(code, reason)` when a coordinator is wired (releases both locks, clears safe clearance) or `state_machine.enter_fault` in state-machine-only mode. Duplicate `FAULT -> FAULT` emissions are suppressed via `should_trip = current_state != FAULT or fault_code not in latched_faults`; escalation with a new fault code still records a transition. Never clears, acknowledges, or resumes faults; a healthy poll after hardware recovery leaves the FSM in `FAULT`.
- **Watchdog Config & Fault Precedence:** `WatchdogConfig` reads `timeouts_s` (`heartbeat_timeout_s`, `plc_timeout_s`, `sensor_stale_timeout_s`) from `cell_config.yaml`. Fault precedence is `DEFAULT_WATCHDOG_FAULT_PRECEDENCE` (E-stop first). `_handle_loop_exception` trips `UNKNOWN_FAULT` and is duplicate-suppressed.
- **Python 3.13 Import Fix:** `core/safety_gate.py` imports `Set as AbstractSet` from `collections.abc` (the direct `AbstractSet` import removed in Python 3.13). `import yaml` carries `# type: ignore[import-untyped]` in `safety_gate.py` and `watchdog.py`.
- **Coordinator `RESET_FAULT` Requirements:** Requires `FAULT` state, `human_confirmed=True`, a non-`None` `safety_verifier` returning strictly `True`, and rejects blocked/reused command ids (including the command id passed to `trigger_fault(..., command_id=...)` and both ack/clear command ids). Clears `latched_faults` and blocks the consumed recovery ids.

## Phase 5 Architectural Decisions (`ventek_cell/observability/`, `ventek_cell/ros_node/`)

- **Strict JSONL Audit Trail:** `AuditLogger` appends one strict `AuditEvent` JSON line per event (`extra="forbid"`, no extra fields), UTC timestamps formatted to millisecond precision with trailing `Z`, and sequential `evt_000001` ids continuing from the existing line count on reopen. Writes are thread-safe (lock + flush). Default log path resolves `observability.*` from `cell_config.yaml` to `data/logs/ventek_cell/cell_events.jsonl` relative to the repo root; `read_audit_events()` validates every line back into `AuditEvent`.
- **Listener Wiring & Noise Suppression:** `AuditLogger` exposes void adapter listeners (`_on_transition`, `_on_verdict`, `_on_watchdog_report`) with attach/detach helpers for `CellStateMachine`, `SafetyGate` (requires a state provider or `state_machine=`), and `Watchdog`. Watchdog events are logged only when `not report.healthy and report.triggered_fault`, so healthy polls and duplicate latched faults do not spam fault events.
- **Dashboard Snapshot Convergence:** `DashboardSnapshot.from_state_message()` merges `safety.faults` strings with `safety.fault_codes` and deduplicates `latched_faults` while preserving order. `CellDashboard` renders offline via `render_text(width=...)` (injectable `rich.console.Console`) and supports a live `run()` loop; `locks` entries accept either a mapping name→`ResourceLockStatus` or an iterable of `ResourceLockStatus`.
- **Pure-Python Bridge Core + Lazy ROS Wrapper:** `CellBridge` holds all snapshot building, outbound serialization, inbound routing, and dashboard snapshot logic with zero ROS imports. `RclpyCellNode` accepts injectable `Ros2Bindings` (`rclpy`, `Node`, `String`, `QoSProfile`, `ReliabilityPolicy`, `HistoryPolicy`); when `rclpy` is absent, construction raises `Ros2UnavailableError` explaining ROS 2/simulation-first mode. Node wiring creates 4 publishers (`/cell/state` RELIABLE; `/ventek/cell/robot_state` and `fixture_state` BEST_EFFORT; `/ventek/cell/execution_status` RELIABLE, depth 10/KEEP_LAST), 13 subscriptions (`/ventek/autonomy/command` + 11 telemetry topics, depth 10), and a `1 / publish_rate_hz` timer. Callback/timer exceptions are caught and logged rather than crashing the executor.
- **Contract Reconciliation:** `/cell/state` carries the frozen v0.1 projection (`CellStateMessage.to_v01_cell_state_dict()`); `/ventek/cell/robot_state`, `/fixture_state`, and `/execution_status` carry namespaced JSON payloads over `std_msgs/String` (execution status adds `active_fault`, `latched_faults`, `active_job_id`, and coordinator `locks`). Team 2 service names (`/ventek/cell/execute_weld`, `/move_fixture`, `/emergency_stop`) are exported as constants reconciled against `ros2_topics.yaml`; custom `.srv` types are intentionally not instantiated in simulation-first mode. `BridgeConfig.from_cell_config()` reads `ros_bridge` + `frames.default_state_frame` and rejects invalid/duplicate/outbound-vs-inbound-colliding topics.
- **Fail-Closed Bridge Semantics (No FSM Mutation):** Snapshot building never mutates the FSM. PLC E-stop/PLC-not-ok overrides an otherwise non-FAULT FSM state to effective `FAULT` (`ESTOP_ACTIVE` or `PLC_SAFETY_FAULT`); if the FSM is already `FAULT`, its active fault and latched faults are preserved and merged with PLC faults/codes (deduplicated). A `FAULT` projection without an active fault indicator falls back to `UNKNOWN_FAULT`. PLC read failures raise `BridgeSnapshotError` without advancing `seq`/`last_message`. Sensor `INVALID` sets `CellStateMessage.valid=False`; stale sensors are `DEGRADED` and remain valid; absent sensors default to `OK`; a custom `process_provider` exception/mistype raises `BridgeSnapshotError`.
- **Inbound Routing Fail-Closed:** `handle_autonomy_command()` accepts JSON text/bytes or a mapping, rejects invalid JSON/non-object/non-text payloads and schema failures with `FAILED` acks (`SCHEMA_VALIDATION_ERROR`, `invalid_command_N` decision ids when no valid id is recoverable) without touching hardware or the FSM; valid commands are submitted through the coordinator (so safety gate/hook/unvalidated-AI rejection still applies). Telemetry (`record_inbound` / `handle_topic`) covers the 11 non-command channels with team labels matching `ros2_topics.yaml`, normalizes payloads via deep copy, tracks per-record sequence/timestamps/latest snapshot, rejects `autonomy_command` as telemetry, and raises `UnknownTopicError` for unmapped topics. Inbound telemetry never affects outbound state.
- **Phase 5 End-to-End Validation:** `test_phase5_e2e.py` wires real mocks + coordinator + safety gate + watchdog + `AuditLogger` + `CellBridge` + `CellDashboard` + `RclpyCellNode` (fake bindings) through nominal workflow, fault capture/manual-reset/no-auto-resume, invalid/unvalidated AI rejection, and ROS callback/timer paths.

## Phase Log

- **Phase 1 (Scaffold, Config, Schemas & Tests) — COMPLETE:** All 3 auditors returned `RE-AUDIT: PASS` (0 CRITICAL, 0 MAJOR). Final verification: `pytest` **141 passed** from both repo root (`0.45–0.51s`) and `ventek_cell/` (`0.45–0.50s`); zero mutation to files outside `ventek_cell/`.
- **Phase 2 (State Machine, Coordinator & Unit Tests) — COMPLETE:** Delivered `core/state_machine.py`, `core/coordinator.py`, `core/__init__.py`, `tests/test_state_machine.py`, and `tests/test_coordinator.py`. **3/3 auditor `RE-AUDIT: PASS` (0 CRITICAL, 0 MAJOR)**. Final verification: `pytest` **430 passed** from both repo root and `ventek_cell/`, `py_compile` clean, `ruff check` clean, and `mypy --python-version 3.10` clean (0 errors across Phase 2 modules; 0 errors in tests via native `mypy`). Confirmed before starting Phase 3.
- **Phase 3 (Adapter Interfaces, Mocks & End-to-End Nominal Workflow) — COMPLETE:** Delivered `adapters/base.py`, `adapters/mocks.py`, `adapters/__init__.py`, and `tests/test_adapters_workflow.py`. **3/3 auditor `RE-AUDIT: PASS` (0 CRITICAL, 0 MAJOR)**. Final verification: `pytest` **470 passed** (`1.15–1.20s` from both repo root and `ventek_cell/`), `py_compile`, `ruff check`, and `mypy --python-version 3.10` (0 errors on `adapters/` and `test_adapters_workflow.py`). Confirmed before starting Phase 4.
- **Phase 4 (Safety Gate, Watchdog & Fault Injection Tests) — COMPLETE:** Delivered Phase 4 implementation in `core/safety_gate.py` and `core/watchdog.py` (already present), fixed the Python 3.13 `AbstractSet` import in `safety_gate.py` and yaml mypy typing, and added `tests/test_safety_gate.py` (135 tests), `tests/test_watchdog.py` (81 tests), and `tests/test_fault_injection.py` (13 tests) — **229 new tests**. Final verification: `pytest` **699 passed** from both repo root and `ventek_cell/`, `compileall` clean, `ruff check ventek_cell` clean, `mypy --python-version 3.10` clean (0 errors on `core/safety_gate.py`, `core/watchdog.py`, `core/__init__.py`; 0 errors on Phase 4 test files with `--follow-imports=skip`). Confirmed before starting Phase 5.
- **Phase 5 (ROS 2 Bridge, Observability & Final Validation) — COMPLETE (awaiting user sign-off):** Delivered `observability/logger.py`, `observability/dashboard.py`, `observability/__init__.py`, `ros_node/cell_bridge.py`, and `ros_node/__init__.py`, plus tests: `tests/test_observability.py` (68), `tests/test_ros_bridge.py` (66), and `tests/test_phase5_e2e.py` (4) — **138 new Phase 5 tests**. Final verification: `pytest` **837 passed** (~3.0s) from both repo root and `ventek_cell/` without ROS 2; `python -m compileall -q ventek_cell` clean; `ruff check ventek_cell` clean; `mypy --python-version 3.10 ventek_cell/observability ventek_cell/ros_node` 0 errors; Phase 5 test files clean via `--follow-imports=skip` (missing third-party stubs for `yaml`/`jsonschema` annotated with `# type: ignore[import-untyped]`). No files mutated outside `ventek_cell/` (`git status --short` shows only pre-existing untracked `.vscode/` and `ventek_cell/`). **User sign-off received — Phase 5 complete; all 5 phases implemented and documented.**
