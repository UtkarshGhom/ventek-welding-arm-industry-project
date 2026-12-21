# Team 1 — Cognitive Autonomy and Supervisory Decisions

## 1. Product Role
The supervisory brain of the VENTEK cell. Coordinates the overall job lifecycle, evaluates deterministic guards, sequences candidate seams, manages human confirmations, and maintains the decision audit log. It coordinates—rather than replaces—perception, motion planning, execution, adaptation, and independent safety logic.

## 2. Core Responsibilities
- **Deterministic State Machine**: Manages transitions across `SCANNING`, `PLANNING`, `VALIDATING`, `READY`, `EXECUTING`, `PAUSED`, `REPLANNING`, `FAULT`, and `COMPLETE`.
- **Command Lifecycle**: Issues commands with unique `decision_id`s (e.g., `cmd_0001`) and waits for Team 2's command completion or fault acknowledgement before advancing.
- **Safety & Calibration Gates**:
  - Rejects planning if camera calibration is not `VERIFIED`.
  - Rejects execution if weld intent is not confirmed.
  - Halts execution and transitions to `FAULT` if PLC interlock or E-stop trips.
  - Halts motion and requests replan or safe pause if Team 4 signals an out-of-bounds deviation.
- **Decision Audit Log**: Records every state transition, evaluated input sequence numbers, and rationale codes.

## 3. Technology Stack
- **Language**: Python 3.10+
- **Framework**: ROS 2 Humble (`rclpy`), Python standard `enum`, `jsonschema`
- **Location**: `src/team1_autonomy/` (`SupervisorStateMachine`)

## 4. Interface Contracts
- **Produces**: `decision.json` conforming to [`docs/interfaces/decision_schema.json`](../interfaces/decision_schema.json)
- **Consumes**:
  - Team 5 `scene.json` ([`scene_schema.json`](../interfaces/scene_schema.json))
  - Team 6 `trajectory.json` ([`trajectory_schema.json`](../interfaces/trajectory_schema.json))
  - Team 2 `cell_state.json` ([`cell_state_schema.json`](../interfaces/cell_state_schema.json))
  - Team 3 `process_feedback.json` ([`process_feedback_schema.json`](../interfaces/process_feedback_schema.json))
  - Team 4 `correction.json` ([`correction_schema.json`](../interfaces/correction_schema.json))

## 4. States and transitions
States: SCANNING (initial), PLANNING, VALIDATING, READY, EXECUTING, REPLANNING, PAUSED, FAULT, COMPLETE.
The table has 44 rows. T6 (`PLANNING→PLANNING`, plan the next joint) is the one row added to the brief's table,
approved by the user: it plans every scene-eligible joint one at a time before `VALIDATING`.
Hold rows are `no_op` decisions with `state == next_state`.

| Row | Transition | Guard | Action |
|---|---|---|---|
| T1 | SCANNING→SCANNING | scan_request | request_scan |
| T2 | SCANNING→PLANNING | scene_accepted | request_plan |
| T3 | SCANNING→PAUSED | scan_unrecoverable | request_human |
| T4 | SCANNING→FAULT | safety_fault | stop |
| T5 | SCANNING hold | awaiting_scene | no_op |
| T6 | PLANNING→PLANNING | plan_next_joint | request_plan |
| T7 | PLANNING→VALIDATING | plan_set_complete | no_op |
| T8 | PLANNING→REPLANNING | scene_geometry_changed | replan |
| T9 | PLANNING→PAUSED | plan_unrecoverable | request_human |
| T10 | PLANNING→FAULT | safety_fault | stop |
| T11 | PLANNING hold | awaiting_trajectory | no_op |
| T12 | VALIDATING→READY | joint_selected | no_op |
| T13 | VALIDATING→REPLANNING | scene_geometry_changed | replan |
| T14 | VALIDATING→PAUSED | no_eligible_joint | request_human |
| T15 | VALIDATING→FAULT | safety_fault | stop |
| T16 | READY→EXECUTING | gates_passed | execute_weld |
| T17 | READY→EXECUTING | gates_passed_rotate (flag off by default) | rotate_fixture |
| T18 | READY→COMPLETE | all_joints_welded | complete_job |
| T19 | READY→PAUSED | gate_failed | request_human |
| T20 | READY→FAULT | safety_fault | stop |
| T21 | EXECUTING→READY | command_completed_joints_remain | no_op |
| T22 | EXECUTING→COMPLETE | command_completed_all_welded | complete_job |
| T23 | EXECUTING→REPLANNING | replan_requested | replan |
| T24–T28 | EXECUTING→PAUSED | command_failed, command_timeout, input_unusable, process_anomaly, correction_pause | pause_execution |
| T29, T30 | EXECUTING→FAULT | safety_fault, repeated_timeout | stop |
| T31 | EXECUTING hold | awaiting_command | no_op |
| T32 | REPLANNING→PLANNING | replan_issue | request_plan |
| T33 | REPLANNING→PAUSED | nothing_to_replan | request_human |
| T34 | REPLANNING→FAULT | safety_fault | stop |
| T35–T39 | PAUSED→SCANNING / PLANNING / VALIDATING / READY / REPLANNING | human_resume | resume |
| T40 | PAUSED→FAULT | safety_fault | stop |
| T41 | PAUSED hold | awaiting_human | no_op |
| T42 | FAULT→SCANNING | human_reset | request_scan |
| T43 | FAULT hold | fault_latched | no_op |
| T44 | COMPLETE hold | job_complete | no_op |

COMPLETE is terminal: no row leaves it. A safety fault seen while COMPLETE is written to the log as a note
(nothing is pending and Team 1 has no motion to stop).

## 5. Gates before `execute_weld` (all must pass; the first failure gives the reason code, all are logged)
E1 calibration `VERIFIED` and scene valid · E2 fresh accepted `cell_state` · E3 weld intent confirmed
(Team 5 flag or a logged operator confirmation) · E4 trajectory validated (`ik`, `joint_limits`, `collision`,
`velocity_acceleration` = PASS; `singularity`/`torque` PASS or NOT_AVAILABLE if listed in
`allow_not_available_checks`) and bound to the joint · E5 cell ready (robot `idle`, clamps and fixture `locked`,
PLC ok, no E-stop, no faults) · E6 no unresolved pending command · E7 no active Team 4 pause/replan request or
Team 3 alert pause.
The chooser already refuses a joint that fails E3 (and a joint with no cached or an ineligible trajectory) in the same
cycle, so the E3 branch inside `_gates`, and E4's "no cached trajectory" and "trajectory ineligible" branches, are
defence in depth. E4's "bound to a different joint" and "geometry changed" branches are reachable and tested; the
others are tested by corrupting the per-step copy of the state after the chooser ran. E3 itself is not exercised.
Known latent bug in that defence: if E4's "no cached trajectory" branch were ever reached, `_ready` would raise
`KeyError` before reporting it (strict xfail test `test_A2a_...`; see `team1_open_questions.md`).

## 6. Joint chooser
Pure function. Rule 1: do not weld a joint that shares an endpoint (tolerance `adjacent_endpoint_tolerance_m`)
with the joint just welded. Rule 2: lowest estimated time (last waypoint `time_from_start_s`). Rule 3: joint id
alphabetically. Joints Team 5 marked `REJECTED` are dismissed and do not block completion. Low-confidence or
invalid joints are not eligible but count as unresolved (so the job is never reported complete over them).
Joints whose trajectory failed validation are blocked. The reason text lists every candidate and the criterion used.

## 7. Team 3 and Team 4 (advisory only)
- Team 3 absent or `NOT_AVAILABLE` is logged as `process: NOT_AVAILABLE`, never as normal. STALE / INVALID /
  DEGRADED data is ignored unless `pause_on_process_data_degraded` is true. An anomaly with `alert` pauses unless
  `anomaly_pause_enabled` is false.
- Team 4 corrections are matched on `trajectory_id`, `trajectory_revision` and `joint_id`; a mismatch is ignored and
  logged. `REQUEST_REPLAN` → REPLANNING; `REQUEST_PAUSE` or `within_limits=false` → PAUSED; a deviation norm above
  `d_replan_m` → REPLANNING (backstop); `CORRECT_WITH_REVALIDATION` and `NO_CORRECTION` are logged only.
  A correction is never forwarded as a motion command.
  **Known gap:** `REQUEST_REPLAN` and the deviation backstop go `EXECUTING -> REPLANNING` in one cycle (row T23, action
  `replan`). `docs/architecture/system_architecture.md` and the brief expect `pause_execution` first. See FINDING E1
  in `team1_open_questions.md`; nothing was changed.

## 8. Commands, restart and persistence
- Every decision consumes a `cmd_NNNN` id and a `seq`. Only `execute_weld` and `rotate_fixture` are tracked as
  pending commands; Team 2's `last_command` must match the id and status (`accepted`, `in_progress`, `completed`,
  `failed`, `timed_out`). Two consecutive timeouts (`timeouts_before_fault`) → FAULT.
- State is saved atomically (temp file, fsync, replace) and the counter is the maximum of the state file and the log.
  After a restart: FAULT and COMPLETE stay latched; SCANNING with nothing pending stays; otherwise PAUSED (resume
  target SCANNING). A pending command is resolved from the next `cell_state` or cancelled; **never replayed**.
- Resume from PAUSED and reset from FAULT need explicit operator input and a fresh, safe `cell_state`.
  Reset clears plans, blocked joints and timeouts and keeps the welded set.

## 9. Outputs
`decision.json` (schema `decision.schema.json`, validated before it leaves `step`): `inputs_used` holds only real
fields (`scene_seq`, `trajectory_id`, `cell_state_seq`, `process_feedback_seq`, `correction_seq`). The JSONL log
adds, per decision: gate results, advisory status, notes, thresholds in force, chooser candidates and criterion,
transition row id. Rejected inputs are logged separately with stream and reason code.

## 10. Config
`config/team1_supervisor.yaml` — every key commented, every guess marked `ASSUMPTION`. Keys beyond the brief:
`request_timeout_s`, `replans_before_block`, `initial_trajectory_revision`, `fixture_angle_tolerance_rad`.

## 11. Tests
`tests/team1/` — config, input gate, table, tracker, chooser, the scenario suite (N1, N3, F1–F17 and more), property
tests (safety invariant including loop stalls, determinism, schema validity, latency, random parts), the round 2 gap
tests (`test_round2_gaps.py`), decision-time freshness (`test_decision_time_freshness.py`), the large-deviation
check (`test_e1_large_deviation.py`) and a test that fails if any transition row T1..T44 is never exercised by a
deterministic test. Run with `python -m pytest tests/team1/ integration/tests/ -v`.
Four tests are **strict xfail** on purpose: they describe behaviour that is wrong today (A2a latent KeyError, A8b
log-recovery crash on a wrong-typed record, E1 twice). They pass the suite while the bug exists and fail the suite as
soon as someone fixes it, which is the signal to remove the marker.
Coverage of `src/team1_autonomy` (`pytest-cov`, statements and branches, whole package run): statements 99.87 %,
branches 99.07 %, combined 99.66 % (2 statements and 5 partial branches uncovered). Uncovered, each commented in the
code as defence in depth that is unreachable today: the E3 line inside `_gates`; the "joint already welded" arc in
`_completed`; the "replan target already welded or blocked" line in `_replanning`; the "unknown operation kind" arc in
`apply`; one fall-through arc in `config.validate_mapping`. `node.py` shows 100 % only because it is excluded (above).
`report-only`: `scripts/compare_chooser_to_exhaustive.py` compares the chooser with exhaustive search (not part of the suite).

### node.py is UNTESTED on ROS 2
`src/team1_autonomy/node.py` has never run against a ROS 2 install. `test_node_import.py` only checks that the module
imports without `rclpy`. The coverage report shows `node.py` at 100 % only because its ROS-dependent code (about 70
lines: the `SupervisorNode` class, `main()` and the import guard) is excluded from measurement with `pragma: no cover`.
That figure says nothing about whether the node works. This is the only file allowed to use that pragma.

## 12. Upgrade gate

- **Baseline target: 25 October.**
- **Baseline:** Deterministic state machine + rule-based sequencing + schema/freshness gates.
- **Upgrade to RL/Advanced Search:** Only when deterministic rules reveal measured sequencing limitations in held-out physical/simulated trials. LLMs and unconstrained RL policies are strictly forbidden from issuing direct industrial motion commands.

## 13. Round 2 — Verification results

**Run:** 21 December 2026 · Ubuntu · Python 3.11.18 · pytest 9.2.0 · pytest-cov 7.1.0 · coverage.py 7.18.0.  
**Scope:** Team 1 software and six-team mock integration; no ROS 2 or physical welding validation.

### 13.1 Test and integration results

| Test suite | Collected | Passed | Expected failures | Runtime |
|---|---:|---:|---:|---:|
| Team 1 | 361 | 357 | 4 | 15.39 s |
| Team 1 + integration | 388 | 384 | 4 | 15.84 s |
| All teams + integration | 407 | 403 | 4 | 15.45 s |

**Zero unexpected failures; 87 additional test cases versus the previous 320-test version.** The four strict `xfail` cases are not passes: two E1 pause-before-replan cases, one A2a missing-trajectory-cache `KeyError`, and one A8b malformed-log recovery `AttributeError`. See `team1_open_questions.md`.

The mock pipeline completed all 12 events, generated six supervisory decisions, and returned exit code **0**:

```text
SCANNING → PLANNING → VALIDATING → READY → EXECUTING → COMPLETE
BASELINE SLICE COMPLETED SUCCESSFULLY: Supervisor state is COMPLETE
```

Simulated operator confirmation: `candidate_001`; executed trajectory: `traj_001`; matching completed command: `cmd_0005`.

### 13.2 Property testing and performance

| Metric | Observed result |
|---|---|
| Seeded fault injection | 1,000 cycles; 0 observed invariant violations |
| Supervisory decisions | 20 execute_weld; 0 rotate_fixture; 309 FAULT; 295 PAUSED |
| States and transitions exercised | 9/9 states; 44/44 rows (100%) |
| Loop-stall property | 300/300 cases; 170 executed within limit, 130 paused when stale |
| Fault-injection stalls | 32 stalls; 13 READY decisions with stale held cell state; 12 fresh stalled executions |
| Deterministic replay | 500/500 byte-identical |
| JSON Schema compliance | 600/600 valid; FormatChecker enabled |

**Decision latency — 1,000 `step()` calls, EXECUTING with three joints:**

| P50 | P95 | P99 | Mean | Maximum |
|---:|---:|---:|---:|---:|
| 0.533 ms | **0.586 ms** | 0.617 ms | 0.538 ms | 0.674 ms |

P95 is below the assumed 50 ms target (ASSUMPTION); excludes ROS transport, sensor acquisition and robot motion. FAULT and PAUSED counts include hold decisions, not test failures or unique incidents. Large-deviation tests confirm T23 → T32 (direct replanning); the pause-first policy remains unimplemented.

### 13.3 Joint sequencing evaluation

100 seeded mock parts, 535 joints (3–8 per part); adjacency tolerance 10 mm (ASSUMPTION).

| Ordering | Adjacent weld pairs ↓ | Mean estimated flow time ↓ |
|---|---:|---:|
| Original list | 154 | 303.1 s |
| Team 1 greedy chooser | **68** | **251.1 s** |
| Exhaustive minimum adjacency, then flow time | 39 | 251.6 s |
| Exhaustive minimum flow time, ignoring adjacency | — | 245.5 s |

**55.84% fewer adjacent pairs** and **17.16% lower mean estimated flow time** versus list order (using displayed rounded means). The chooser achieves optimal adjacency in 74/100 parts; 59 better, 38 equal, 3 worse than list order (seeds 65, 83, 95). Flow time is the sum of joint completion times; total estimated weld duration is unchanged. Physical heat/distortion reduction is not verified.

### 13.4 HTML coverage dashboard

Source: `ventek_team1_round2_coverage.zip` → `ventek_team1_round2_coverage/index.html`, generated 21 December 2026, 14:42 IST. All file-index data columns are reproduced below; filenames are relative to `src/team1_autonomy/`. Percentages retain the HTML display precision.

| File | Statement coverage | Statements | Missing | Excluded | Branch coverage | Branches | Partial | Combined coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `__init__.py` | 100% | 3 | 0 | 0 | 100% | 0 | 0 | 100% |
| `command_tracker.py` | 100% | 179 | 0 | 0 | 100% | 48 | 0 | 100% |
| `config.py` | 100% | 110 | 0 | 0 | 98% | 44 | 1 | 99% |
| `constants.py` | 100% | 113 | 0 | 0 | 100% | 0 | 0 | 100% |
| `decision_log.py` | 100% | 31 | 0 | 0 | 100% | 8 | 0 | 100% |
| `node.py` | 100% | 6 | 0 | 70 | 100% | 0 | 0 | 100% |
| `sequencer.py` | 100% | 153 | 0 | 0 | 100% | 58 | 0 | 100% |
| `states.py` | 100% | 11 | 0 | 0 | 100% | 0 | 0 | 100% |
| `supervisor.py` | 99% | 778 | 2 | 0 | 99% | 320 | 4 | 99% |
| `transitions.py` | 100% | 41 | 0 | 0 | 100% | 8 | 0 | 100% |
| `validation.py` | 100% | 126 | 0 | 0 | 100% | 52 | 0 | 100% |
| **Total** | **99%** | **1551** | **2** | **70** | **99%** | **538** | **5** | **99%** |

| Exact coverage metric | Covered / total | Coverage |
|---|---:|---:|
| Independent statements | 1,547 / 1,551 | 99.74% |
| Integrated statements | 1,549 / 1,551 | **99.87%** |
| Integrated branch outcomes | 533 / 538 | **99.07%** |
| Integrated combined coverage | 2,082 / 2,089 | **99.66%** |

**Remaining gaps:** `supervisor.py` statements 711, 933; additional arcs 337→327, 909→911; `config.py` arc 124→92. Two statements and five branch outcomes remain uncovered (including branches to missing statements). See Section 11 for the defence-in-depth classification. The HTML excludes 70 ROS-dependent statements in `node.py`; 100% of its six counted statements is not ROS 2 validation. Files with zero measured branches display 100% by convention.

### 13.5 Reproduce results

From `ventek_autonomous_welding/` with the Python 3.11 environment activated:

```bash
python -m pytest tests/team1/ -q -s
python -m pytest tests/ integration/tests/ -q -ra
python scripts/run_integration_pipeline.py
python scripts/compare_chooser_to_exhaustive.py
python -m pytest tests/team1/ integration/tests/ --cov=src/team1_autonomy --cov-branch --cov-report=term-missing
python -m coverage html -d "$HOME/Downloads/ventek_team1_round2_coverage"
xdg-open "$HOME/Downloads/ventek_team1_round2_coverage/index.html"
```

**Open verification items:** four expected failures; partial-weld and human-dismissal policies; scene/trajectory age at decision time; Python 3.10, ROS 2, hardware and independent safety review. High coverage and zero observed invariant violations are not industrial safety certification.
