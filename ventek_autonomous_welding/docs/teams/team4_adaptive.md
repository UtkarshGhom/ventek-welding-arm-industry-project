# Team 4 adaptive seam tracking

Team 4 compares a measured seam position with the nominal weld waypoint and emits a v0.1 `correction.json` proposal. Team 6 revalidates the geometry. Team 1 owns the decision to pause, replan or authorize execution. The baseline runs with synthetic observations and fixed process settings. [Architecture baseline, §4.5](../../VENTEK_Consolidated_Architecture_Baseline_and_JSON_Contracts.md) · [Product acceptance criteria](../../VENTEK_Final_Product_Approach_Review_Teams_1_3_4_5_6.md) · [Correction schema](../../integration/schemas/correction.schema.json)

## Run and test

From the clone root or the `ventek_autonomous_welding` package directory, use Python 3.10 or later.

```sh
python -m pip install numpy jsonschema pytest
python -m src.team4_adaptive.replay
python -m pytest -q tests/team4
python -m pytest -q tests integration/tests
python scripts/run_integration_pipeline.py --demo
```

The replay prints seven JSON Lines packets. At the nominal waypoint the proposal is zero. A +0.4 mm step produces successive +0.025, +0.050 and +0.075 mm absolute Y offsets. Redelivery repeats the third proposal with the same sequence number. A +1.1 mm measurement requests a replan. A 0.4 s old observation requests a pause. The replay clock comes from the input, so successive runs produce identical output.

The shared integration demo passes the Team 4 proposal through the repository's Team 6 straight-segment mock using the original weld endpoints. The mock checks reach and sampled clamp clearance and rounds its output waypoints to 0.1 mm. The demo logs the result after nominal simulated execution. The Team 4 suite also places a clamp just outside nominal clearance and verifies the supervisor reaches `PAUSED` when the proposed shift fails revalidation. [Implementation](../../src/team4_adaptive/) · [Team 4 tests](../../tests/team4/) · [Integration demo](../../integration/pipeline.py)

## Inputs

Construct a `SeamTracker` with the selected Team 6 trajectory, calibrated Team 5 scene, job-selected joint ID and revision. v0.1 carries the trajectory ID in the trajectory file. The coordinating caller supplies the revision and joint binding. The tracker validates the static contracts at setup and snapshots the nominal `WELD` stations. An unusable plan or scene stops setup. For a new plan, construct a new tracker and pass the same controller to preserve stream sequence and reject superseded revisions.

The scene establishes calibration and candidate identity. A fresh observation supplies the seam coordinates, already expressed in `robot_base` after verified upstream registration. The baseline measures Y and Z at a known X station. The scene's `assembly_world` coordinates cannot serve as a live observation. The station index is zero-based in the original waypoint list, including its approach and retreat points. The execution or replay caller selects the expected station independently of the sensor. Between adjacent weld waypoints, supply the left waypoint index and matching `time_from_start_s` in both the event and its observation. The tracker linearly interpolates the nominal TCP at that time and rejects samples outside the selected weld segment.

For a custom replay, save one event per line in `events.jsonl`. This example matches the repository's default scene and trajectory.

```json
{"received_at":"2026-10-25T10:01:05.050Z","waypoint_index":1,"observation":{"trajectory_id":"traj_001","trajectory_revision":1,"joint_id":"candidate_001","waypoint_index":1,"timestamp":"2026-10-25T10:01:05.000Z","valid":true,"frame_id":"robot_base","position_unit":"m","position_m":[0.442,-0.0521,0.785]}}
```

```sh
python -m src.team4_adaptive.replay --events events.jsonl --scene integration/examples/scene_ok.json --trajectory integration/examples/trajectory_ok.json --joint candidate_001 --revision 1
```

A stream adapter calls `tracker.update(expected_waypoint_index, observation, received_at=..., process_feedback=...)` once per sample or monitoring tick. Pass `None` for a missing observation. Optional Team 3 `process_feedback` contributes a recorded advisory when its schema, validity, data quality and time window pass. The tracker leaves current, voltage, speed and torch orientation under their existing owners. The original five-argument `AdaptiveController.process_deviation` entry point supports already synchronized local point pairs and timestamps them at receipt. Use the tracker for transported samples.

## Proposal and rejection rules

| Simulation setting | Default | Use |
| --- | --- | --- |
| Deadband | 0.05 mm | Target zero offset for observed jitter at or below this magnitude. |
| Raw deviation envelope | 1.0 mm | Request replan when the vector norm exceeds the limit, before smoothing. |
| Filter weight | 0.8 at 0.1 s | Blend the signed measurement with the previous estimate using the elapsed sample interval. |
| Maximum change | 0.25 mm/s | Limit the Euclidean step between successive absolute proposals, including the return to nominal. |
| Maximum sample age | 0.3 s | Pause on an expired sample. A dropout cannot accumulate unused rate budget. |

All five settings can be changed on `AdaptiveController` for a simulation experiment. The first proposal starts from zero with one nominal interval of rate budget. These values are simulation assumptions. PINN, MPC and process-speed adaptation are subject to the project lead's upgrade gate.

Compute the signed error as observed position minus the original planned position, in metres. For a usable proposal, the target is the **original nominal waypoint plus the latest absolute offset**. Match the trajectory ID, revision, joint and waypoint. Use `tracker.ready_for_revalidation(correction)` to check validity, action, sequence and expiry before handing the target to Team 6. A duplicate sample retains its sequence, timestamp and expiry. Invalid, mismatched, stale, future or out-of-order observations request a pause. An excessive valid measurement requests replanning and carries zero proposed offset. A transition from a nonzero proposal back to zero also requires revalidation.

Consumers must discard the measurement when `measurement_status` is `UNUSABLE`. The frozen schema requires numeric triplets, so unavailable vectors in invalid packets contain zero padding. `source_timestamp` records capture time and `timestamp` records initial publication. `speed_proposal_m_s` and uncalibrated confidence are null.

## Tracking evidence

The deterministic 100-sample test advances along the nominal 216 mm weld segment at 10 Hz, applies a lateral step and ramp up to 0.5 mm, and adds 0.015 mm amplitude sinusoidal measurement noise. It compares each proposed target against the separately generated noise-free seam. The nominal path has **0.38981 mm RMS error** and the proposed target has **0.03352 mm RMS error**. These figures measure simulated target geometry. Physical execution error, camera accuracy and weld quality require cell measurements. [Reproducible scenario](../../tests/team4/test_tracking.py)
