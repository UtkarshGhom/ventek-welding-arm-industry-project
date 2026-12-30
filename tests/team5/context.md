# VENTEK — Team 5 Computer Vision & Weld Intelligence
## Repository-grounded project context and implementation guide

**Purpose:** Give an engineer or coding agent enough accurate context to begin implementing Team 5 without rebuilding the other teams' modules, confusing mock behavior with real perception, or breaking the shared interfaces.

**Repository:** https://github.com/UtkarshGhom/ventek-welding-arm-industry-project

**Audited baseline:** main, commit `a36277dd17130c40f90524cb0cac4c1992e0d75d` (GitHub ZIP snapshot; commit dated 26 October 2026).

> **Read section 18 first.** It corrects parts of this document after the Phase 0 audit and takes precedence where they differ.

**Context prepared:** 27 December 2026. This document describes the inspected snapshot, not a guarantee of the newest remote state at future checkout. The default branch was fully downloaded as a source archive and examined; the other visible branch names were inspected but their contents were not fetched. No repository changes were made.

---

## 1. Executive understanding

VENTEK is an adaptive robotic welding project. The challenge is to move beyond a conventional teach-and-repeat robot that follows a fixed programmed path regardless of the actual position, geometry, and condition of a workpiece. The solution is a coordinated robotic cell where sensing, planning, control, process monitoring, and cell supervision work together.

The current software baseline defines six cooperating teams. Team 5 owns **Computer Vision and Weld Intelligence**, i.e. the pre-weld perception capability that converts actual observations of a workcell into a trustworthy, machine-readable representation of the workpiece, its pose, visible fixtures/clamps, and candidate welding seams.

Team 5 is not simply a camera viewer, an image classifier, a YOLO model, or a 2D edge detector. Its main engineering deliverable is a **calibrated 3D scene-understanding pipeline with a contract-compatible output that another team can use to plan welding motion**.

The intended system behavior is:

1. The cell is made ready and the workpiece is positioned.
2. The robot or camera acquires pre-weld observations.
3. Team 5 reconstructs the scene in a shared coordinate system, identifies geometry, proposes plausible seam candidates, and describes uncertainty.
4. Team 1 evaluates the scene, readiness, confidence, approvals, and safety conditions.
5. Team 6 converts an accepted candidate into a feasible, verified robot trajectory.
6. Team 2 orchestrates robot/cell execution under the approved control path.
7. Teams 3 and 4 provide process monitoring and bounded adaptation; Team 1 controls escalation, pause, or replanning.

A geometric seam candidate is not automatically a weld instruction. A robot trajectory is not automatically safe to execute. This separation is fundamental.

### The main gap

The repository already contains a robotic simulation, a depth-camera viewer, STL assets, shared JSON schemas, a mock integration pipeline, and a small Team 5 module. **The Team 5 module currently generates synthetic geometry from constants; it does not consume sensor data.**

The Team 5 build should preserve that reproducible mock baseline while introducing a separate, real observation-driven path that supports simulated RGB-D capture, offline replay, and eventually calibrated physical RGB-D hardware.

---

## 2. Authoritative context and source hierarchy

Read the repository documents in this order when starting development. Prefer the frozen integration contract over illustrative examples in earlier design reports.

| Priority | Repository source | What it governs |
|---|---|---|
| 1 | `VENTEK_Consolidated_Architecture_Baseline_and_JSON_Contracts.md` | Frozen cross-team architecture, canonical fields, state ownership, integration baseline |
| 2 | `ventek_autonomous_welding/integration/schemas/scene.schema.json` | Actual machine-validated Team 5 JSON v0.1 interface |
| 3 | `VENTEK_Final_Product_Approach_Review_Teams_1_3_4_5_6.md` | Review decisions, practical scope, product expectations and risks |
| 4 | `README.md` and `ventek_autonomous_welding/README.md` | Repository architecture, simulation and run commands |
| 5 | `ventek_team_reports/VENTEK_Team5_Computer_Vision_Weld_Intelligence.pdf` | Detailed Team 5 proposal: scanning, calibration, point clouds, seams, phased evaluation |
| 6 | `ventek_autonomous_welding/docs/teams/team5_vision.md`, `docs/architecture/`, `docs/SIMULATION_GUIDE.md` inside that package | Team details and simulation guidance |
| 7 | `reference_document.md` | Project motivation and original/reference design |
| 8 | Actual source, tests, URDF/Xacro, launch files and running topic evidence | What is genuinely implemented and what actually operates |

The Team 5 report is a design proposal, not evidence of an already implemented vision system. Its illustrative scene fields (e.g. alternative timestamp conventions and status spellings) must not override v0.1. Where a diagram or written coordinate-frame description conflicts with actual URDF, running TF, or calibrated measurement, investigate the discrepancy rather than silently selecting whichever is convenient.

## 3. The two workcells — do not conflate them

The repository has evolved beyond a single-cell demonstration.

| | Autonomous continuous-arc workcell | Resistance spot-welding workcell |
|---|---|---|
| Package | `ventek_autonomous_welding/` | `ventek_cell_description/` |
| Robot | KUKA KR6 R900 sixx | FANUC R-2000iA/165F |
| Process | MIG/GMAW continuous arc welding | Resistance spot welding |
| Camera design | OAK-D Lite RGB-D mounted eye-in-hand | Intel RealSense D435 on tool0 |
| Primary Team 5 geometry | Candidate continuous seams, endpoints, directions, normal information | Potential future point/spot targets with different process semantics |

**Recommended initial scope:** the KUKA continuous-seam autonomous workcell. This is where the six-team integration baseline and Team 5 scene schema are implemented. Build and validate this integration first. Do not change the FANUC workcell or force a seam-based schema onto resistance spot welding without a separately agreed adapter and contract.

The planned OAK-D hardware is not proof that a particular camera is physically available or calibrated. Confirm with the team before purchasing or integrating devices. The simulated camera is an independent observation source.

## 4. Ownership and boundaries

| Team | Responsibility | Team 5 dependency/interface |
|---|---|---|
| Team 1 — Autonomy | Supervisory decisions, guards, approval gates, state machine, fault handling | Consumes Team 5 scene; decides whether it can proceed, pause or request review/re-scan |
| Team 2 — Orchestration | Cell readiness, robot/process execution, acknowledgments, execution status | Coordinates scan poses/readiness; provides actual fixture/cell state where applicable |
| Team 3 — Multimodal | Process signals, multimodal analytics, process feedback | Provides process evidence; separate from static pre-weld geometry perception |
| Team 4 — Adaptive control | Bounded correction or replan recommendations | May consume pose/seam observations or subsequent changes, subject to agreed timing/precision contracts |
| **Team 5 — Vision** | **Acquire observations, calibrate/localize, reconstruct scene, identify and characterize seam candidates, communicate scene confidence and uncertainty** | Produces shared scene v0.1 |
| Team 6 — Planning | Robot kinematics, feasible motion, collision checks, trajectory generation | Consumes candidate seam plus transforms, workpiece/fixture/clamp context and planning constraints |

### Team 5 owns

- Source adapters for simulated RGB-D, recorded/replayed data and eventually real sensor observations.
- Calibration verification and transform provenance for camera-to-world geometry.
- Robust depth handling, 3D point clouds, preprocessing and scene segmentation.
- Part identification/pose estimation to the extent supported by evidence; no fabricated pose.
- Geometric weld-joint candidate extraction and characterization.
- Confidence/quality assessment, explicit failure states and diagnostics.
- Scene contract creation and semantic validation.
- Perception-specific tests, reproducible captures, evidence and integration handoff.

### Team 5 does not own

- Robot hardware bring-up, autonomous motion execution, welding power source control or PLC safety.
- Final authorization of weld intent, robot motion safety, production weld quality certification.
- Inverse kinematics, trajectory planning, collision-free path guarantees or robot controller writes.
- Adaptive control policy and process-feedback fusion owned by Teams 3 and 4.
- A new shared schema, ROS interface package, or state machine invented unilaterally.
- A general-purpose AI assistant, dashboard, web backend or ML training pipeline unless a measured need and scope are agreed.

---

## 5. Actual repository state and navigation

The archive contains duplicated root-level and nested implementations. At the inspected commit, the corresponding root and nested source, tests, integration, docs, config, launch, scripts, simulation and URDF directories matched by directory comparison before local test artifacts were produced.

The README points toward the nested `ventek_autonomous_welding/` package. Use that package as the proposed development reference and explicitly coordinate the duplicate-tree strategy with the lead before modifying both copies. Root Docker workflows and root-level tests may still reference the duplicate paths. Both locations contain package metadata; unrestricted ROS workspace discovery could encounter duplicate package names.

### Key paths (relative to repository root)

| Path | Purpose/current state |
|---|---|
| `ventek_autonomous_welding/src/team5_vision/perception.py` | Existing mock VisionPerception class |
| `ventek_autonomous_welding/src/team5_vision/__init__.py` | Exports VisionPerception |
| `ventek_autonomous_welding/tests/team5/test_team5_vision.py` | Four existing Team 5 tests |
| `ventek_autonomous_welding/integration/pipeline.py` | All-team nominal mock orchestration |
| `ventek_autonomous_welding/integration/schemas/scene.schema.json` | Canonical scene schema |
| `ventek_autonomous_welding/integration/examples/scene_ok.json` / `scene_invalid.json` | Valid/invalid reference scene |
| `ventek_autonomous_welding/integration/tests/` | Mock pipeline and schema tests |
| `ventek_autonomous_welding/src/team1_autonomy/supervisor.py` | Current scene/readiness checks |
| `ventek_autonomous_welding/src/team6_planning/planner.py` | Current mock planner |
| `ventek_autonomous_welding/config/camera_config.yaml` | Initial camera/point-cloud parameters, including uncalibrated placeholders |
| `ventek_autonomous_welding/config/ros2_topics.yaml` | Proposed ROS topics and interfaces |
| `ventek_autonomous_welding/launch/simulation.launch.py` | Existing Gazebo bring-up and camera bridge |
| `ventek_autonomous_welding/scripts/view_depth_feed.py` | Existing live depth/RGB viewer |
| `ventek_autonomous_welding/launch/perception.launch.py` | Empty placeholder at inspected commit |
| `ventek_autonomous_welding/launch/full_system.launch.py` | Empty placeholder at inspected commit |
| `ventek_autonomous_welding/urdf/tool/welding_torch.urdf.xacro` | Eye-in-hand camera/torch transforms |
| `ventek_autonomous_welding/simulation/cell/meshes/` | Nominal, butt, T-joint workpiece, fixture and clamp STL geometry |
| `ventek_autonomous_welding/simulation/scenarios/` | Five named nominal/adversarial scenarios |
| `ventek_autonomous_welding/data/` | Sparse mock examples and mostly empty data directories |
| `ventek_autonomous_welding/setup.py`, `package.xml` | Python/ROS packaging; no Team 5 perception-node entry point yet |
| `ventek_cell_description/` | Separate FANUC workcell |
| `reference_models/` | Reference CAD/model assets |

### What the existing Team 5 code actually does

The existing API is:

~~~python
VisionPerception(calibration_status="VERIFIED")
scan_scene(
    part_type="workpiece_nominal",
    part_offset=None,
    inject_no_seam=False,
) -> dict
~~~

The class emits a synthetic scene in assembly_world coordinates. The nominal workpiece is centered at (0.55, 0.0, 0.775) metres, with a candidate from (0.442, -0.0525, 0.785) to (0.658, -0.0525, 0.785) metres, corresponding to a 216 mm seam. The candidate tangent, normal, confidence (0.88) and part confidence (0.95) are hardcoded. The nominal fixture and one clamp are also hardcoded.

- The offset argument translates the synthetic part and seam, not the fixture.
- The part_type argument changes the mesh URI, but not the generated seam geometry.
- inject_no_seam removes the candidate list and emits a warning.
- Calibration status is a constructor-supplied string; it is not computed.
- The scene is marked valid even in the no-seam and unverified-calibration cases.
- There is no RGB-D input, camera calibration validation, point cloud, segmentation, pose registration or seam extraction.
- The mock describes one clamp even though the KUKA model has four clamp contexts.

**Keep this class working as a mock/test source.** Do not change its public API in a way that breaks the integration suite, and do not present its output as sensor-derived evidence. Create an explicit observation-driven mode or separate engine behind a compatible interface.

### Implementation status matrix

| Capability | Present? | Team 5 next action |
|---|---|---|
| Shared scene JSON v0.1 | Yes | Adopt unchanged and add semantic validation |
| Synthetic scene generation | Yes | Retain clearly labeled mock |
| Basic mock failure injection | Yes | Extend tests; keep deterministic baseline |
| Simulated RGB-D feed + viewer | Yes, source/launch present | Validate topics, timing, transforms and capture |
| Raw RGB-D dataset/replay system | No usable pipeline found | Build |
| Verified intrinsics/extrinsics | No | Build verification and calibration workflow |
| Real point-cloud reconstruction | No | Build |
| Segmentation and part pose estimation | No | Build |
| Actual seam candidate detection | No | Build |
| Geometric confidence derived from observations | No | Build |
| Complete observed/known obstacle context | No | Integrate CAD, visibility and Team 2 state |
| Production ROS perception node | No | Build after offline engine is tested |
| Integration mock test suite | Yes | Preserve and augment with real perception fixtures |
| Physical robot/camera validation | Not demonstrated by inspected code | Joint team validation later |

---

## 6. System architecture to implement

This is a recommended implementation architecture, not a description of already-existing files.

~~~mermaid
flowchart TD
    S[Sim RGB-D / recorded capture / physical RGB-D] --> A[Source adapter and synchronized capture]
    A --> V[Calibration and transform validation]
    V --> C[Metric point cloud in assembly_world]
    C --> P[ROI, filtering, normals, segmentation]
    P --> G[Workpiece identity and pose estimation]
    P --> J[Geometric seam candidate detection]
    G --> J
    J --> Q[Geometry and evidence quality checks]
    V --> Q
    F[Known fixture/clamp context and verified cell state] --> E[Scene assembler]
    G --> E
    Q --> E
    E --> K[JSON Schema v0.1 plus semantic validation]
    K --> T[Scene contract to Team 1 and Team 6]
    A --> D[Capture manifest and diagnostics]
    J --> D
    K --> D
~~~

Keep RGB-D capture, geometry, and scene serialization decoupled. An offline point-cloud or RGB-D replay should exercise exactly the same algorithm as the ROS or hardware adapter. Avoid requiring ROS to run unit tests of core geometry.

### Proposed module organization

Under the canonical package's `src/team5_vision/`:

~~~text
team5_vision/
    __init__.py
    perception.py             # preserve existing mock facade
    contracts.py              # observation models / semantic validation
    config.py                 # source and algorithm settings
    sources/
        base.py               # capture interface
        replay.py             # deterministic recorded observations
        simulation.py         # simulated observations / ROS adapter boundary
        oakd.py               # optional later; physical DepthAI source
    calibration.py            # intrinsics, extrinsics, validity and provenance
    point_cloud.py            # depth projection and coordinate transforms
    preprocessing.py          # mask, ROI, filtering, normals
    segmentation.py           # planes, clustering, known-interest masks
    registration.py           # optional CAD alignment / pose estimation
    seam_detection.py         # candidate generation and geometric fitting
    quality.py                # evidence, residual/confidence, failure handling
    scene_builder.py          # canonical v0.1 scene assembly
    engine.py                 # end-to-end non-ROS orchestration
    diagnostics.py            # captures, overlays, evidence
    ros_node.py               # optional later; transport only
~~~

This naming is a design recommendation. Adapt to the current checkout without adding unnecessary modules or duplicate imports. Use small, testable contracts; do not introduce an elaborate framework before establishing a working vertical slice.

### Internal observation representation

A capture should contain source type, capture ID, sensor timestamp and clock domain, RGB (optional for geometry-only mode), metric depth or point cloud, intrinsics, sensor frame, required transformation provenance, calibration ID/status, and any quality flags. If RGB and depth are not aligned, treat them as different geometric observations until alignment is verified.

Use integer/float arrays internally, convert to JSON-compatible Python values only at the contract boundary. Keep raw observations and diagnostics as separate artifacts. Avoid transmitting dense point clouds inside the scene JSON.

---

## 7. Acquisition, camera geometry and calibration

### 7.1 Existing simulated input interface

The simulation launch includes a Gazebo bridge, robot state publisher, TF/joint-state plumbing, ROS clock, optional depth viewer and RViz configuration.

| Actual bridged topic | Expected data |
|---|---|
| /ventek/vision/camera/image | sensor_msgs/Image; simulated RGB, nominal 640x480 at 30 Hz |
| /ventek/vision/camera/depth_image | sensor_msgs/Image; 32FC1 metric depth in simulation |
| /ventek/vision/camera/points | sensor_msgs/PointCloud2 |
| /ventek/vision/camera/camera_info | sensor_msgs/CameraInfo |
| /clock | Simulation time |
| /tf, /tf_static, /joint_states | Coordinate transformations / robot state |

Verify actual topic types, encoding, rate, frame_id, synchronization, frame convention, and publisher QoS after launch. The docs describe point cloud at 10 Hz, but this was not measured in a running Gazebo session. The viewer merely renders streams and reports depth under the crosshair; it does not generate 3D scene understanding.

The proposed application-level interfaces in config include /ventek/vision/point_cloud, /ventek/vision/weld_joints, /ventek/vision/segmentation and /ventek/vision/scan_setup. Some specify custom messages/services that are not defined by an included ventek_msgs/ventek_srvs package. Do not claim those endpoints are live. Agree the transport with the integration team; JSON v0.1 remains the frozen data contract.

### 7.2 Calibration is a dependency, not a boolean override

- Use verified intrinsics for exactly the image geometry (resolution, crop, distortion model, alignment). Read simulation CameraInfo or manufacturer calibration for the physical device.
- The current camera config includes placeholder focal lengths, zero distortion and identity extrinsics explicitly marked for calibration. These values must not be promoted to VERIFIED hardware calibration.
- The KUKA camera is attached to the welding torch, i.e. eye-in-hand. There is a camera body link and an optical-frame convention in the modeled Xacro. The configured simulation transform is not physical hand-eye calibration.
- Obtain the camera optical frame from the actual observation header, transform through TF at capture time, then express geometry in assembly_world.
- The optical convention is +X right, +Y down, +Z forward; do not equate a body frame and optical frame.
- A coordinate-frame document refers to an earlier fixed camera pose; reconcile it with running TF and the actual Xacro rather than using it blindly.
- Simulated joint-state/TF wiring must be checked against actual simulated robot pose instead of assuming commanded joint positions equal measured pose.
- In physical integration, require calibrated intrinsics, rigid mounting, hand-eye extrinsics, independently checked reprojection/3D residuals, calibration ID/date, and repeatability evidence before marking VERIFIED.

For a valid rectified pixel (u,v), known depth Z in metres, and matching intrinsics:

~~~text
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
P_world = T_world_from_camera_optical * [X, Y, Z, 1]^T
~~~

Use this projection only if depth semantics correspond to optical-axis Z. Independently confirm against the bridged point cloud and known simulation geometry. Avoid a second metres-to-millimetres conversion or projecting range values as Z without conversion.

### 7.3 Timing and data validity

Synchronize depth, CameraInfo, RGB if used, and pose/TF using a configured, measured tolerance. Reject frames with invalid depth coverage, stale or missing transforms, invalid intrinsics, or inconsistent clock domains. Record ROS/sim capture timestamp in local evidence while maintaining the canonical UTC date-time envelope timestamp. Do not compare simulation time directly with wall-clock UTC to infer age. The agreed consumer must be able to determine freshness; if v0.1 cannot support a needed capture-time field, request an agreed extension rather than silently redefining timestamp.

Physical RGB-D depth performance on reflective welding metals, with occlusion, shadows, low texture or changing lighting, must be measured under the actual conditions. Static pre-weld capture is the first target; active-arc capture is not promised.

---

## 8. Point cloud, segmentation and weld intelligence

### 8.1 Geometry preprocessing

1. Preserve raw acquisition and calibration metadata for reproducibility.
2. Validate encoding, depth units, dimensions and useful valid-pixel fraction.
3. Remove missing depth, non-finite values, non-positive values and measurements outside verified sensor range.
4. Project depth to metric 3D or consume a correctly framed PointCloud2.
5. Transform to assembly_world using the valid capture-time transform.
6. Crop using a configuration-defined workspace ROI in the correct frame.
7. Apply configurable voxel downsampling and statistical/radius outlier filtering.
8. Estimate normals when warranted, keep support and uncertainty metadata.
9. Preserve raw/high-resolution local data for final seam refinement.

The existing config proposes 2 mm voxels, 20-neighbor statistical filtering, four views and 30% overlap for ICP. These are initial parameters, not measured accuracy or mandatory thresholds. A 2 mm voxel setting is especially important to evaluate before claiming sub-millimetre precision. Tune based on measured sensor noise, view angle, joint type, coverage and required tolerance.

### 8.2 Segmentation and pose estimation

- Segment dominant planes with RANSAC and separate table/support/fixture geometries from workpiece surfaces. Use known fixture geometry as a prior rather than removing every large plane indiscriminately.
- Cluster connected point-cloud regions (e.g. DBSCAN) to identify relevant surfaces or parts. Normalize thresholds to observed point density and noise.
- Compare against the available workpiece CAD when approved. Registration may start from a known approximate pose, then refine through ICP; evaluate residual, overlap, fitness, consistency and symmetry ambiguity.
- Preserve distinct identifiers for workpieces/parts and their pose. The scene requires each reported part pose; do not fabricate an identity quaternion or zero translation for an unknown pose.
- Known fixture/clamp geometry may come from CAD and measured state, not only visible image pixels. Track provenance. An occluded clamp is not absent, and a clamp's locked state is not implied by its visual appearance.

Multi-view fusion is an improvement after single-view reliability. Each view requires valid capture-time transformation, overlapping evidence and registration quality checks. Do not average misaligned clouds or use the CAD ground truth as a hidden test-time answer.

### 8.3 Candidate joint extraction

For the initial straight fillet/T-joint use case:

1. Estimate plausible adjacent workpiece surfaces, including their fitted plane normals and finite support.
2. Assess whether the surfaces form a meaningful potential joint using angle, spatial adjacency, observed boundaries, and workpiece context.
3. Derive a potential intersection line, clip to actual overlapping support, and reject isolated intersections/extrapolation without evidence.
4. Find supporting 3D points near the line; robustly fit a line/PCA direction and estimate endpoints using supported extents (e.g. robust quantiles plus evidence-based refinement).
5. Calculate length from endpoints, normalized direction, and a reliable local normal when supported.
6. Check that the seam satisfies scan coverage, geometric fit, workpiece ownership, endpoint plausibility, and configurable uncertainty criteria.
7. Emit a candidate requiring weld-intent confirmation.

For butt joints, near-coplanar surfaces may not provide a stable plane intersection. Use visible gap/edge/boundary evidence and a suitable geometric method; if evidence is inadequate, return review-required or no reliable candidate. Do not fake seams because a known mesh name says butt or T-joint.

Start with straight seams, one nominal joint and controlled perturbations. Add multiple candidates, additional joint geometries, curved seams and multi-view occlusions only after baseline evidence and contract compatibility.

### 8.4 Confidence and diagnostics

Confidence is a documented engineering score, not a statistically calibrated probability unless later validated. Derive it from evidence such as valid depth coverage, geometric support, line/plane residual, visibility, part pose/registration reliability and consistency across views. Define how these factors combine, log the components and threshold provenance, and keep the score deterministic for identical observations/configuration.

Use the nullable local_normal field when orientation cannot be determined reliably. Do not supply arbitrary normals just to satisfy a planner. Use a documented candidate ordering/ID policy; preserve stable association across observations only if the team agrees how re-scans and revisions work. Export optional overlays and local evidence: raw vs processed cloud, segmentation, candidate support/endpoints, quality metrics and failure reason.

**AI positioning:** classical geometry, calibration and robust fitting are the first deliverable. A learned detector/segmenter may be added later if a labeled dataset and measured regression tests demonstrate improvement. YOLO alone cannot provide accurate 3D seams or prove weld intent. No LLM, external AI API or GPU training is necessary for the initial baseline.

## 9. Frozen cross-team scene contract (v0.1)

The contract is not optional. Validate against `ventek_autonomous_welding/integration/schemas/scene.schema.json` (JSON Schema Draft-07). The copy in docs/interfaces is identical in the snapshot. Do not alter the schema, endpoint semantics, version or required field names unilaterally.

### Envelope and payload fields

| Field | Required | Meaning |
|---|---|---|
| schema_version | Yes | Constant string "0.1" |
| producer | Yes | Constant string "team5" |
| timestamp | Yes | ISO-8601 date-time; shared baseline expects UTC with millisecond precision |
| seq | Yes | Integer >= 0, monotonically increasing per producer stream/session |
| frame_id | Yes | String; use shared assembly_world for this contract |
| units | Yes | position: "m", angle: "rad" |
| valid | Yes | Whether the scene is fit for its declared use; distinguish from a positive detection |
| calibration_status | Yes | VERIFIED, UNVERIFIED, CALIBRATING or FAILED |
| parts | Yes | List of part_id, type, pose, confidence; optional mesh_uri |
| fixtures | Optional | Fixture context; include known obstacles when available, do not infer a clear cell from missing entries |
| clamps | Optional | Clamp context and known state, coordinate with Team 2 |
| candidate_joints | Yes | List of candidate geometry and status |
| warnings | Optional | Human/inter-machine readable warnings; include useful diagnostic reasons for failures |

Each part pose has position_m (3 numbers) and orientation_xyzw (4 numbers). The part confidence must be within [0,1].

| Candidate field | Required | Meaning |
|---|---|---|
| joint_id | Yes | Unique candidate identifier |
| part_ids | Yes | Identifiers of related reported parts |
| start_point_m / end_point_m | Yes | 3D world-space endpoints, in metres |
| length_m | Yes | Length in metres; geometry-consistent |
| confidence | Yes | Evidence-derived score within [0,1] |
| valid | Yes | Whether candidate geometry is sufficiently reliable |
| weld_intent_confirmed | Yes | Whether an authorized process has confirmed intent; default false |
| status | Yes | CANDIDATE_REQUIRES_CONFIRMATION, CONFIRMED, REJECTED, REVIEW_REQUIRED |
| joint_type | Optional | Classification where supported |
| direction_unit | Optional | Normalized 3D seam tangent or null |
| local_normal | Optional | Normalized 3D local surface/joint normal or null |

See the actual schema for exact types and allowed values. Do not assume every useful semantic constraint is enforced by the JSON Schema.

### Example of the repository's nominal mock output

This is a schema-compatible **illustration of existing synthetic values**, not an actual scanned workpiece or a physical calibration record. It deliberately carries an unconfirmed candidate. The mock's single clamp is not full real-cell obstacle coverage.

~~~json
{
  "schema_version": "0.1",
  "producer": "team5",
  "timestamp": "2026-10-25T10:00:00.000Z",
  "seq": 1,
  "frame_id": "assembly_world",
  "units": {"position": "m", "angle": "rad"},
  "valid": true,
  "calibration_status": "VERIFIED",
  "parts": [
    {
      "part_id": "part_001",
      "type": "workpiece",
      "mesh_uri": "simulation/cell/meshes/workpiece_nominal.stl",
      "pose": {
        "position_m": [0.55, 0.0, 0.775],
        "orientation_xyzw": [0.0, 0.0, 0.0, 1.0]
      },
      "confidence": 0.95
    }
  ],
  "fixtures": [
    {
      "fixture_id": "fixture_base_01",
      "type": "modular_table",
      "pose": {
        "position_m": [0.55, 0.0, 0.75],
        "orientation_xyzw": [0.0, 0.0, 0.0, 1.0]
      }
    }
  ],
  "clamps": [
    {
      "clamp_id": "clamp_01",
      "state": "locked",
      "pose": {
        "position_m": [0.41, -0.13, 0.775],
        "orientation_xyzw": [0.0, 0.0, 0.0, 1.0]
      }
    }
  ],
  "candidate_joints": [
    {
      "joint_id": "candidate_001",
      "part_ids": ["part_001"],
      "joint_type": "fillet",
      "start_point_m": [0.442, -0.0525, 0.785],
      "end_point_m": [0.658, -0.0525, 0.785],
      "direction_unit": [1.0, 0.0, 0.0],
      "length_m": 0.216,
      "local_normal": [0.0, 0.7071, 0.7071],
      "confidence": 0.88,
      "valid": true,
      "weld_intent_confirmed": false,
      "status": "CANDIDATE_REQUIRES_CONFIRMATION"
    }
  ],
  "warnings": []
}
~~~

### Semantic checks beyond schema

Implement these checks before delivering a sensor-derived scene:

- Strictly valid JSON without non-finite values, version/producer/frame/units correct; date-time validated with a JSON Schema format checker.
- Unique part and joint IDs, all candidate part_ids refer to real reported parts.
- All pose coordinates finite; quaternion normalized within numerical tolerance.
- Nonzero positive seam length consistent with endpoint distance; normalized tangent consistent with endpoint ordering when present.
- Normal vectors finite and normalized when present; unknown normals represented as null or omitted.
- Confidence within bounds and computed from actual evidence, not fixed constants.
- Missing, stale, failed or unverified calibration/TF cannot become an actionable physical scene.
- Candidate validity, confidence and status must be consistent; do not mark REJECTED as actionable.
- Weld intent confirmation must come from the approved authority. Team 5 must never confirm it merely because geometry looks like a seam.
- Scene and candidate freshness, verification provenance, obstacle coverage and source mode recorded through agreed interfaces and diagnostics.

Do not rely on a schema-valid object being safe or semantically correct.

### Recommended failure semantics for the real pipeline

Agree this behavior with Team 1/6 while preserving legacy mock behavior.

| Situation | Real-mode response |
|---|---|
| Verified perception, strong supported candidate | valid scene, candidate valid, status CANDIDATE_REQUIRES_CONFIRMATION, intent false |
| Adequate observation, reliably no joint | valid scene, empty candidate_joints, explanatory warning |
| Low visibility/ambiguous seam | Review-required or invalid candidate / invalid scene depending on coverage; do not treat uncertainty as reliable absence |
| Missing/stale TF, invalid intrinsics, failed calibration | valid=false, appropriate calibration status, no actionable candidates, warning |
| Bad sensor data or processing failure | valid=false, no actionable candidates, warning and diagnostic record |
| Clamp occludes area or obstacle context incomplete | Explicit uncertainty; do not infer a collision-free path |
| Confirmed intent is unavailable | Candidate remains unconfirmed; planning for review in simulation may be permissible under the agreed gate, not physical welding |

Never silently fall back from real/replay mode to the hardcoded mock when a camera or algorithm fails. Fail clearly and retain evidence. A mock mode can be run explicitly for demos and integration tests.

---

## 10. Downstream integration and audit findings

### 10.1 Current all-team mock execution

The existing integration pipeline creates a VisionPerception object, scans the mock scene, passes it to Team 1, picks the first candidate, asks Team 6 to plan, checks readiness, and performs mock execution. It also constructs a synthetic perturbation and a Team 4 correction proposal, but the correction is not evidence of a fully applied and revalidated real feedback loop.

Team 5 must keep the existing mock integration green while adding a path that accepts a scene produced by the observation engine.

### 10.2 Critical contract and integration gaps

These are repository-audit findings to discuss with the other teams, not authorization to rewrite their modules.

| Finding | Risk | Required coordination |
|---|---|---|
| Team 1 checks scene valid, VERIFIED calibration, nonempty candidate list and first candidate confidence >= 0.60, but does not enforce candidate.valid | An invalid candidate can be accepted if other fields pass. This was reproduced in a local smoke check. | Team 1 must enforce semantic validity and the appropriate guards. |
| Team 1 mock path does not enforce weld_intent_confirmed/status, and mock execution can proceed with an unconfirmed candidate | A mock shortcut must never become a live execution gate. | Team 1/2 establish separate planning-for-review and execution approval. |
| Supervisor does not itself verify complete scene schema, exact frame, age or candidate references in its current mock guard | Schema-validity/semantic defects may reach planner | Agree validation boundary and redundant safety-relevant checks. |
| Integration picks only the first candidate | Wrong candidate can be chosen when multiple are emitted | Agree deterministic candidate selection and approval; no automatic weld authority based on order. |
| Team 6 mock planner output is labeled robot_base while consuming raw assembly_world endpoints without a demonstrated frame conversion | Wrong motion geometry if treated as physical trajectory | Team 6 performs verified transform, checks output frame, and tests frame mismatch. |
| Team 6 clamp checks require clamp_positions, but nominal integration does not pass them | Incomplete obstacle-aware planning | Pass complete validated geometry/state through agreed interfaces; check real collisions in planner. |
| Team 6 mock reachability/collision tests use simplified geometry and hardcoded pose/joint values | No true robot kinematics or collision guarantees | Team 6 must validate real IK, robot constraints and scene collision checks. |
| Team 4's proposed 0.05 mm deadband / 1 mm correction cap are control parameters, not vision accuracy specifications | False precision if used as claimed perception capability | Agree uncertainty/timing requirements, measure sensor limitations, and gate adaptation accordingly. |

Treat Team 5 output and Team 6 planning as cooperating but separate trust domains. Real-mode safety needs guard behavior outside vision and independent system validation; this project guide is not an industrial safety certification.

### 10.3 Integration sequence

1. Establish Team 5 offline unit and contract test suite.
2. Produce a valid scene from one genuine simulated RGB-D or recorded observation set.
3. Replace the synthetic scene input in a separate integration test or add an injected scene source, without deleting mock support.
4. Validate frame conversion and full fixture/clamp context with Team 6.
5. Send valid, invalid, low-confidence, no-seam, stale, and unverified-calibration scenarios to Team 1 with agreed expected decisions.
6. Add ROS transport only after the core works offline.
7. Demonstrate closed-loop data flow using simulation and no real weld execution. Any physical integration is a coordinated, independently approved activity with the responsible engineers.

---

## 11. Recommended technical stack and reproducibility

| Layer | Initial choice |
|---|---|
| Language | Python compatible with ROS 2 Humble's environment (normally Python 3.10 for its packaged runtime); verify actual host/container version |
| Numerical/geometry | NumPy, Open3D (or minimal NumPy/SciPy baseline where practical) |
| Image handling | OpenCV and ROS cv_bridge at ROS boundary where appropriate |
| Validation | jsonschema Draft7Validator + FormatChecker, explicit domain checks |
| Simulation | Existing ROS 2 Humble/Gazebo/ros_gz_bridge/robot_state_publisher/RViz environment |
| Real camera | DepthAI/OAK-D SDK only after physical device and driver version are confirmed |
| Recording | RGB/depth/point-cloud files plus source, calibration, pose, frame and timestamp manifest |
| Tests | pytest, deterministic synthetic-cloud fixtures and recorded-observation regression set |
| Visualization | Existing viewer, Open3D/offline geometry plots, RViz for visualization |
| Packaging | Existing ROS Python package and a documented/pinned reproducible dependency environment |

The Team 5 design report references Python 3.11; the shared runtime is Humble-oriented. Avoid choosing an incompatible Python interpreter for ROS-bound packages. A separate offline environment is fine if interfaces and dependencies are explicit. Do not install multiple incompatible camera SDKs just because a second workcell exists.

At this snapshot, setup.py lists setuptools and jsonschema, while the Docker environment supplies other dependencies, including NumPy and pytest. The additional real-perception libraries are not guaranteed installed. Add only necessary dependencies, smoke-test imports, pin compatible versions, and agree the packaging changes. Keep the base mock integration usable without a physical camera or GPU.

### Dataset and evidence layout (proposed)

~~~text
data/
    captures/
        <capture_id>/
            manifest.json
            depth.npy
            rgb.png                  # if applicable
            camera_info.json
            transforms.json
            cloud.ply                # optional
    ground_truth/                    # test-only CAD/annotated reference
    processed/
        <capture_id>/
            scene.json
            quality.json
            artifacts/               # segmented clouds / optional overlays
~~~

Keep large raw captures out of normal Git history unless the repository lead agrees an appropriate dataset storage policy. Commit small deterministic fixtures and their provenance. Keep reference truth isolated from inference. A depth image alone is insufficient to reproduce metric world-space output unless calibration and transform provenance are preserved.

---

## 12. Development phases and measurable milestones

This is a proposed implementation sequence, not a report of completed work. Keep each phase small and mergeable.

### Phase 0 — Confirm the current baseline

- Fetch current remote refs, compare current main HEAD to the audited commit, read new AGENTS.md/README/architecture guidance if present.
- Coordinate branch naming and duplicate root/nested package strategy.
- Verify local host/ROS/Docker availability and dependencies.
- Run existing Team 5 tests, integration schema tests, all-team mock and inspect results.
- Confirm camera, cell and transport assumptions with other teams.
- Do not change the shared schema or replace working mock code.

**Exit:** baseline report with exact commit, dependency/status checks, test results and unresolved decisions.

### Phase 1 — Observation contracts, replay and deterministic fixtures

- Define typed capture/config models and source interface.
- Implement offline source replay (metric depth/point cloud, intrinsics, frame, timestamps and transform).
- Create deterministic synthetic surfaces/straight-joint point clouds with separate ground truth.
- Validate malformed, missing, mismatched or non-finite input.

**Exit:** same recorded input can be repeatedly loaded, validated and reproduced without ROS, hardware or fabricated pose.

### Phase 2 — Calibration and coordinate transformations

- Implement intrinsics and distortion/encoding verification.
- Implement metric projection and capture-time camera-to-world transforms.
- Add calibration status, source distinction and transform provenance.
- Test identity, known translations/rotations, missing TF, clock mismatch and unit conversion.
- Reconcile simulated CameraInfo/point cloud/TF with known scene reference.

**Exit:** measured transformation and projection errors within agreed test limits; bad calibration cannot yield an actionable scene.

### Phase 3 — Preprocessing and segmentation

- Implement depth validity filtering, workspace cropping, voxel/outlier filters, normal estimation.
- Fit/segment relevant surfaces and remove known irrelevant geometry safely.
- Add deterministic parameter configuration and diagnostic visuals.
- Test noise, missing depth, density change and clutter.

**Exit:** reproducible geometry pipeline preserves joint evidence and rejects obviously unusable observations.

### Phase 4 — Workpiece pose and scene context

- Identify or register the nominal workpiece using observation evidence.
- Validate pose robustness and report ambiguity explicitly.
- Supply known fixture/clamp context from modeled geometry and agreed state, include obstacle coverage limitations.
- Test shifted/rotated parts and incomplete views.

**Exit:** actual observed pose evidence and obstacle context, not hardcoded nominal world positions.

### Phase 5 — Geometry-based seam candidate extraction

- First detect one straight nominal fillet/T-joint from finite observed surfaces.
- Fit candidate line, estimate supported endpoints and length, calculate tangent and normal when justified.
- Compute confidence from recorded evidence and implement rejection/review logic.
- Extend to butt seams only with the appropriate geometry method.

**Exit:** nominal and transformed scenes produce measured candidate geometry; noise/occlusion/no-seam conditions yield honest failures, not nominal fallback.

### Phase 6 — Canonical scene builder and end-to-end offline pipeline

- Assemble v0.1 scenes, validate JSON Schema and semantic rules.
- Persist results, diagnostics, capture/config/calibration provenance.
- Preserve mock API and explicitly distinguish mock, replay and simulation sources internally.
- Test valid and invalid scenes; unconfirmed candidates cannot bypass approval semantics.

**Exit:** end-to-end real-data-derived scene artifact compatible with existing cross-team contract.

### Phase 7 — ROS simulation and cross-team integration

- Implement ROS adapter/node, console entry and perception launch after agreement.
- Capture synchronized topics and TF from KUKA Gazebo simulation; verify the actual frame/clock data.
- Exercise API with Team 1 and Team 6; resolve guard/frame/obstacle gaps.
- Run nominal, shift, obstruction, unreachable and sensor-failure scenarios; use simulation only for motion-dependent demonstration.

**Exit:** observation-to-scene-to-supervisor/planner integration demonstrable using actual Gazebo data, not constant-output mock.

### Phase 8 — Evaluation, demo and documentation

- Build representative repeatable dataset across geometries, poses and visibility.
- Measure accuracy, availability, false candidates, timing, robustness and calibration drift.
- Provide per-case evidence, config and reproducible commands.
- Document real-world unknowns and handoff requirements.

**Exit:** credible demo, regression tests, documented measured limitations and next steps. Physical-device validation and near-arc tracking are separate follow-on stages.

### Priority order

First ship an honest single-view, straight-seam, measured offline baseline. Then connect it to the simulated cell. Only after that consider multi-view ICP, learned segmentation, real camera capture, curved/multiple seam handling and dynamic updates. Do not start with UI, ML training or a full-cell rewrite.

---

## 13. Testing and acceptance criteria

The following are **recommended test cases and evaluation gates**. Exact numerical performance tolerances, camera-to-workpiece range, latency budgets, and industrial accuracy requirements must be agreed with the lead based on requirements and measured device capability. Do not invent a validated accuracy claim, uptime or real-time throughput.

### Core tests

| Test | Expected result |
|---|---|
| Projection with known intrinsics/depth | Correct 3D optical coordinates |
| Known rigid transform | Analytically expected world points |
| Invalid depth values/units/encoding | Mask or rejection with reason; no hidden implicit units |
| Missing/stale/wrong-frame TF | Invalid/non-actionable real scene |
| UNVERIFIED/FAILED calibration | No actionable candidate |
| Nominal synthetic two-surface joint | Endpoint, length and orientation errors measured against isolated truth |
| Shifted/rotated object | Candidate and part move with actual observations, not just nominal offset input |
| No seam | Reliable empty result if coverage adequate |
| Occluded or sparse scene | Explicit review/failure rather than false reliable seam or false clear cell |
| Nonadjacent planes | Reject infinite line intersection without supporting physical geometry |
| Butt joint | Appropriate method or explicitly unsupported/review; no fillet guess |
| Noise/outliers | Quantify robustness; reject high residual or low support |
| Pose symmetry/ambiguous CAD match | Report uncertainty; no invented pose |
| Incomplete clamp coverage | Preserve known obstacle context or block/review |
| Duplicate/missing part IDs | Semantic validation failure |
| Inconsistent length/unit tangent/quaternion | Semantic validation failure |
| Schema-version mismatch | Reject cleanly |
| Mock API compatibility | Existing Team 5 and all-team tests retained |
| Invalid candidate valid=false / status rejected | Expected supervisor non-actionable behavior after coordinated guard fix |
| Unconfirmed weld intent | No physical execution authorization |
| Frame mismatch at planner | Refuse or use verified conversion, never silently relabel |

### Existing scenario assets

- simulation/scenarios/scenario_001_nominal.yaml
- simulation/scenarios/scenario_002_clamp_obstruction.yaml
- simulation/scenarios/scenario_003_part_shift.yaml
- simulation/scenarios/scenario_004_unreachable_joint.yaml
- simulation/scenarios/scenario_005_sensor_failure.yaml

These are supplied scenario definitions; verify how to apply them in the current simulation. Their presence is not evidence that each is wired into a functioning perception or launch workflow.

### Report actual metrics

- Endpoint position error (mm), with endpoint-order ambiguity handled consistently.
- Seam length error (mm), angular direction error (degrees), perpendicular line-to-reference distance (mm).
- Workpiece translation/rotation error, calibration/reprojection residual and repeatability.
- Candidate precision/recall against annotated joints; false positives and false negatives separately.
- Valid-depth coverage, segmentation/registration residual, candidate availability and failure categories.
- Time per capture, preprocessing, segmentation, seam fit and end-to-end scene production; median and tail latency.
- Repeated captures at different views/positions, degradation across material/light/occlusion, and source provenance.

Measure error against independent known geometry, not the same fitted plane used to infer the output. Include sample counts and conditions. A 30 FPS camera does not establish 30 FPS end-to-end vision. Accurate seam endpoints in simulation do not establish a sensor's physical accuracy.

### Minimum demo definition of done

- The detector accepts actual observation data and produces scene.json; it is visibly distinct from mock mode.
- A nominal and transformed workpiece demonstration shows geometric changes derived from the captured points.
- A no-seam/unreliable-frame demo shows an honest non-actionable response.
- The shared schema passes, semantic checks pass, and the team can trace the result to raw evidence.
- A supervisor/planner integration demonstration consumes the scene with frame/obstacle/approval limitations clearly documented.
- The mock regression suite still passes in the intended environment.
- No unvalidated hardware readiness, industrial accuracy or safety certification is claimed.

---

## 14. Getting started with the codebase

These commands are a development guide; do not run checkout-changing commands against an existing dirty repository. Review git status and local changes first.

~~~bash
git clone https://github.com/UtkarshGhom/ventek-welding-arm-industry-project.git
cd ventek-welding-arm-industry-project
git status
git branch -a
git log -1 --oneline
~~~

If starting from an existing clone, fetch refs and compare the latest main with the audited baseline. Once the lead confirms the branch approach:

~~~bash
git switch main
git pull --ff-only
git switch -c team5/perception-baseline
~~~

The audit saw main, Team3, team1, team4 and team6 as visible branches, but no dedicated Team 5 branch. This proposed new branch is not created by this document; confirm it does not conflict with current team work. Branch names can change.

### Baseline Python tests

Run from the nested autonomous package to avoid ambiguous imports and duplicate paths:

~~~bash
cd ventek_autonomous_welding

python3 -m pytest tests/team5/ -q
python3 -m pytest tests/ integration/tests/ -q
PYTHONPATH=. python3 scripts/run_integration_pipeline.py
~~~

Use the existing Docker/ROS environment or a clean compatible local environment to install the documented dependencies if missing. Root-level Docker commands described in the repo include:

~~~bash
docker compose run --rm dev
docker compose run --rm test
docker compose up desktop
~~~

The GUI desktop uses the noVNC setup described by the README. Check the actual root compose configuration and ROS workspace discovery if running through Docker, given duplicated package trees.

### Simulation and capture checks

After the ROS workspace is built correctly and sourced:

~~~bash
ros2 launch ventek_autonomous_welding simulation.launch.py depth_viewer:=true
# In another sourced ROS shell:
ros2 topic list
ros2 topic info /ventek/vision/camera/depth_image
ros2 topic info /ventek/vision/camera/points
ros2 topic echo /ventek/vision/camera/camera_info --once
ros2 run ventek_autonomous_welding view_depth_feed
~~~

Use the existing verify_cell_setup script as appropriate and inspect the current simulation guide. Confirm topic/frame consistency and real message data before writing a ROS perception subscriber. These are simulation inspection commands, not commands for moving a physical robot or enabling welding.

---

## 15. Questions to settle with the team before implementation diverges

1. Is KUKA continuous arc welding the first approved production-oriented Team 5 target? Is FANUC spot welding out of scope for the initial implementation?
2. Which duplicate tree is canonical, and how is the other synchronized/removed? Are there new changes on other team branches?
3. Is OAK-D Lite physically available, who owns mounting/calibration, and what are real working distances and materials?
4. What joint geometry is required for the first milestone: nominal straight fillet, T-joint, butt, or multiple types?
5. What tolerance and latency requirements does Team 6 actually need? Can the selected sensor meet them?
6. Who provides approved weld intent and fixture/clamp-state authority? How are revisions of a candidate confirmed?
7. How will Team 5 pass capture-time freshness, source provenance, uncertainty and obstacle coverage to Teams 1/6 within the frozen v0.1 interface?
8. Which ROS transport or JSON handoff is agreed? Who owns any custom message/service packages?
9. What is the authoritative assembly_world-to-robot_base transform and how will planner conversion be tested?
10. What independent ground truth, capture dataset, review process and physical safety constraints will the team use?

Do not block all software development on every question: build the offline contracts and nominal geometry with explicit, clearly marked provisional assumptions. Do block claims of verified physical calibration, industrial accuracy and real execution until the relevant questions are settled.

---

## 16. First coding-agent prompt

Use this prompt after placing context.md in the development workspace. This first step requests an audit rather than a premature rewrite, so newer commits and team work are not overwritten.

> You are implementing Team 5 Computer Vision and Weld Intelligence for the VENTEK adaptive robotic welding project.
>
> Read context.md first, then inspect the current repository and its instructions. Read the consolidated architecture/JSON contract, product approach review, Team 5 docs, canonical integration/schemas/scene.schema.json, existing team5_vision/perception.py, Team 5 tests, integration pipeline, camera config, simulation launch, camera/torch Xacro, Team 1 supervisor and Team 6 planner.
>
> We must build actual observation-driven 3D perception for the KUKA autonomous MIG/GMAW workcell, while preserving the existing synthetic VisionPerception mock API and the frozen scene v0.1 contract. Start with offline/replay and deterministic tests, not a live robot or ML model. Do not make changes to other teams or modify shared schemas without approval.
>
> In this step perform Phase 0 only. Identify current branch/HEAD and working-tree changes; inspect the duplicated package structure and any newer files or branch evidence; verify Python/ROS/dependency availability; run existing feasible tests and the nominal mock integration; report exact outcomes and blockers. Compare the findings to context.md and provide a proposed canonical package strategy, a concrete Phase 1 file-by-file plan and a small acceptance test matrix. Do not install uncontrolled packages, commit, push, overwrite local changes, or start implementing Phase 2 onward. Clearly distinguish observed facts, recommendations and unverified assumptions.

Once Phase 0 has been reviewed, implement Phase 1 as a bounded task with tests. A good prompting pattern for every phase is: state objective, list required files and contract invariants, define out-of-scope changes, set acceptance tests, request precise build/test evidence, and review changes before continuing.

---

## 17. Audit evidence and limitations

The findings were established from the repository source archive at the pinned commit. The repository was not edited, branched, committed or pushed.

| Check | Actual result during audit |
|---|---|
| Source archive and main commit | Retrieved and extracted; commit a36277dd17130c40f90524cb0cac4c1992e0d75d |
| Other remote branches | Names visible: main, Team3, team1, team4, team6; their contents were not fetched |
| Issues / pull requests | GitHub showed zero open/closed issues and zero open/closed PRs at inspection |
| Duplicate trees | Corresponding source/test/integration/docs/config/launch/scripts/simulation/URDF files matched on snapshot |
| Team 5 source and tests | Existing synthetic scanner and four specific Team 5 tests inspected |
| Test inventory | 46 test methods counted across package/integration tests; not a passing test count |
| Full pytest run | Attempted; pytest was not installed in this audit environment. No claim of a full passing suite. |
| Mock end-to-end | Executed nested package scripts/run_integration_pipeline.py with PYTHONPATH=.; printed Supervisor state is COMPLETE with nine logged events. This is mock-only. |
| Manual schema/guard smoke | Nominal, injected no-seam, unverified and shifted mock scenes validated JSON structure; supervisor accepted nominal/shifted and rejected no-seam/unverified. Canonical valid example passed and invalid example failed schema validation. |
| Candidate validity bug | Reproduced: a candidate with valid=false still accepted by supervisor when scene/calibration/confidence otherwise passed. |
| CI | Workflow/template/CODEOWNERS placeholders examined; no reliable CI run evidence established |
| Live Gazebo, ROS, camera, hardware | Not run in the audit environment; vision libraries/ROS unavailable there. No physical-performance verification. |

### Primary repository references

Pinned base:
https://github.com/UtkarshGhom/ventek-welding-arm-industry-project/tree/a36277dd17130c40f90524cb0cac4c1992e0d75d

- README and shared architecture: https://github.com/UtkarshGhom/ventek-welding-arm-industry-project/blob/a36277dd17130c40f90524cb0cac4c1992e0d75d/VENTEK_Consolidated_Architecture_Baseline_and_JSON_Contracts.md
- Team 5 report: https://github.com/UtkarshGhom/ventek-welding-arm-industry-project/blob/a36277dd17130c40f90524cb0cac4c1992e0d75d/ventek_team_reports/VENTEK_Team5_Computer_Vision_Weld_Intelligence.pdf
- Team 5 source: https://github.com/UtkarshGhom/ventek-welding-arm-industry-project/blob/a36277dd17130c40f90524cb0cac4c1992e0d75d/ventek_autonomous_welding/src/team5_vision/perception.py
- Frozen schema: https://github.com/UtkarshGhom/ventek-welding-arm-industry-project/blob/a36277dd17130c40f90524cb0cac4c1992e0d75d/ventek_autonomous_welding/integration/schemas/scene.schema.json
- Team 5 tests: https://github.com/UtkarshGhom/ventek-welding-arm-industry-project/blob/a36277dd17130c40f90524cb0cac4c1992e0d75d/ventek_autonomous_welding/tests/team5/test_team5_vision.py
- Integration pipeline: https://github.com/UtkarshGhom/ventek-welding-arm-industry-project/blob/a36277dd17130c40f90524cb0cac4c1992e0d75d/ventek_autonomous_welding/integration/pipeline.py

Use the files in the actual checkout when developing; links and names describe the pinned snapshot, and repository contents may change.

---

## Final project objective

Turn Team 5 from a deterministic scene simulator into a trustworthy vision subsystem that converts calibrated RGB-D observations into measured, reproducible, uncertainty-aware, contract-compatible 3D workpiece and weld-joint candidates. It must support the other five teams without overclaiming accuracy, silently inventing geometry, replacing safety gates, or disrupting the existing integration baseline.

**Start with Phase 0, then Phase 1. The first genuinely useful milestone is a seam measured from observation data — not a more elaborate synthetic JSON generator.**

---

## 18. Phase 0 correction addendum (27 December 2026)

The Phase 0 audit ran on commit `a36277d`. The sections above are kept as written; where they differ, this section applies. ROS, Gazebo and Docker were not available, so nothing here was observed on a live system.

### Decisions

- **Root-first package.** Write Team 5 code in the repository root (`src/`, `tests/`), then mirror it unchanged into `ventek_autonomous_welding/`. This replaces the nested-first advice above. Docker builds and tests the root tree, and all four other team branches have work there. Mirroring is temporary until the lead retires one tree. Run pytest separately in each tree; collecting both in one run fails because test file names clash.
- **T-joint first.** The first perception target is `workpiece_t_joint`: two 240 mm seams at y = ±5 mm, z = 10 mm in the part frame. The nominal box comes later. It is a walled box whose mock seam is an inside corner, 220 mm long in the mesh but 216 mm in the mock, and it has several similar corners.

### Corrections

- **Camera visibility.** A ray-casting calculation from the URDF and meshes found 0 of 25 points on the nominal box seam visible with all joints at zero (blocked by the torch and the part), and the seam out of view in the `scenario_001` home pose. A free camera 0.45 m overhead saw all 25. A scan pose is needed from Teams 2 and 6. This has not been checked in Gazebo.
- **Placeholder intrinsics.** `config/camera_config.yaml` has fx = fy = 860. The simulated camera's 1.204 rad field of view at 640 px gives about 466. Using 860 would shrink X and Y by about 46%. Use the CameraInfo that belongs to the image.
- **Optical frame.** Do not trust the image header's `frame_id` alone, as section 7.2 suggests. The Xacro gives the Gazebo sensor frame aliases the body axes of `camera_link` (+X forward), while depth projection needs `camera_optical_frame` (+Z forward). `config/system_config.yaml` also names `camera_link` as the camera frame. Check the axes against known geometry in Phase 7.
- **Timestamps.** `format: date-time` is not enforced unless the optional `rfc3339-validator` package is installed; without it, `"garbage"` passes. Team 5 observations use their own strict parser and never compare different clock domains.
- **Null fields in scene v0.1.** `local_normal` may be null or omitted. `direction_unit` may be omitted but must not be null.
- **Docker.** The compose file is in `docker/`; run compose commands from there.

### Outstanding cross-team defects

These belong to other teams and were not changed.

| Area | Defect |
|---|---|
| Team 1 supervisor | Accepts candidates with `valid: false` or status `REJECTED`, NaN endpoints, unknown part IDs and a wrong `frame_id` |
| Team 1 supervisor | Judges only the first candidate, so a weak first candidate hides a good second one |
| Integration pipeline | Plans only the first candidate and does not pass scene clamps to the planner (`main`) |
| Team 6 planner | Labels `assembly_world` points as `robot_base`, a 0.55 m height error; also on the `team6` branch, which still accepts `valid: false` |
| Frame names | JSON uses `assembly_world`; the URDF and `system_config.yaml` use `world`. The mapping is not defined |
| Launch | `perception.launch.py` and `full_system.launch.py` are empty |

### Phase 1 status

Observation types, limits and offline replay are in `src/team5_vision/observation.py`, `config.py` and `sources/`. Synthetic T-joint captures are in `tests/team5/fixtures/`. True seams are kept apart in `fixtures/ground_truth/` and must only be read by evaluation code. No seam is measured yet: projection is Phase 2 and seam extraction is Phase 5.

---

## 19. Phase 2 addendum: metric 3D reconstruction

`src/team5_vision/reconstruction.py` turns a validated `DepthObservation` into a `PointCloud` (`pointcloud.py`) in the camera optical frame and in `assembly_world`. `ply_export.py` writes either cloud as PLY. No segmentation, pose estimation or seam extraction exists yet.

### Conventions

- Pixel (u, v) is column, row; integers are pixel centres. Depth is Z along the optical axis, not ray length.
- `X = (u - cx) * Z / fx`, `Y = (v - cy) * Z / fy`, then `p_world = world_from_sensor @ p_optical`. Everything is in metres.
- A cloud records the pose applied to it. A second transformation is refused.
- Intrinsics or poses with `placeholder` provenance are refused, which covers the values in `config/camera_config.yaml`.
- `numerically_valid` means the arithmetic is self-consistent. `physically_verified` also needs a physical capture with both calibrations `VERIFIED`. Synthetic and simulated captures can never have it.

### Commands

Run from the package root with that root on `PYTHONPATH`.

~~~text
python -m src.team5_vision.ply_export tests/team5/fixtures/tjoint_nominal <output_dir>
python tests/team5/geometry_evaluation.py
~~~

`geometry_evaluation.py` compares reconstructions with the T-joint STL. It and the ground truth are for evaluation only; production code must not use them. Its errors describe synthetic data, not a physical sensor.

### Open conflict with Team 1: calibration status

The supervisor's `evaluate_scene` rejects every scene whose `calibration_status` is not `VERIFIED` (`CALIBRATION_UNVERIFIED`). Team 5 reports synthetic and simulated captures as `UNVERIFIED`, so scenes built from them in Phase 6 will be rejected, although the pipeline works. The existing mock passes only because it declares `VERIFIED` by default.

Rejecting them is correct for real welding. Do not solve this by labelling synthetic data `VERIFIED`. Teams 1 and 5 need to agree on one of these before Phase 6:

1. An explicit simulation mode in the supervisor that accepts `UNVERIFIED` scenes and can never command hardware (recommended; no schema change).
2. A schema extension that carries calibration provenance, approved by all teams.
3. No change: observation-driven scenes stop at the supervisor until physical calibration exists.

---

## 20. Phase 3 addendum: first seam detection prototype

`segmentation.py` cleans the world cloud and finds planes; `seam_detection.py` finds straight inside corners between them. Input is one reconstructed capture. Output is a diagnostic report, not a scene v0.1 payload: every candidate keeps `weld_intent_confirmed: false` and the report has `actionable: false`.

### Method

1. Crop to the workspace, drop points with abnormally wide neighbour spacing, average into 3 mm voxels.
2. Measure noise from local roughness and set the plane threshold to three times that, between 3 and 6 mm.
3. Find planes with seeded RANSAC, split them into connected surfaces, then refit each on raw points.
4. Mark the lowest horizontal surface, with everything else above it, as the support.
5. For each pair of surfaces, intersect the planes and keep only stretches where both have measured points beside the line. Reject outside corners, separated surfaces and edges against the support.
6. Take the ends from the outermost samples on both surfaces, and state why the seam ends there: `SURFACE_END`, `OCCLUDED`, `IMAGE_BORDER` or `NO_DEPTH`.

### Commands

Run from the package root with that root on `PYTHONPATH`.

~~~text
python tests/team5/synthetic_scenes.py <captures> --size 640 480 --challenges
python scripts/team5_seam_demo.py <captures>/tjoint_rotated --output <results> --ground-truth <captures>/ground_truth
python tests/team5/seam_sweep.py 16
~~~

### Known limits

- Every inside corner between touching objects is a candidate, including a clamp on the plate. Telling them apart needs the known fixture layout or CAD matching.
- The view must include some of the table. Otherwise the lowest part face is taken as the support and its seams are lost.
- Only planar surfaces and straight seams. Curved parts, butt joints and real weld gaps are not handled.
- Steps below about twice the plane threshold (6 to 12 mm) cannot be separated reliably. With depth noise of 2 mm or more, false and missed candidates occur.
- `score` ranks candidates. It is not a probability.
- SciPy is now needed by these two modules and Matplotlib by the demo. Neither is declared in `setup.py` or the Dockerfile; that change needs the lead's approval.

---

## 21. Phase 4A addendum: ROS 2 and Gazebo capture

**Status: written and tested offline; not yet run against ROS 2 or Gazebo.** No statement here about the live simulation has been observed. The development PC has no ROS, so captures come from another machine.

### Parts

- `src/team5_vision/sources/ros_messages.py`: all conversion and refusal rules, without importing ROS.
- `src/team5_vision/sources/ros_live.py`: subscriptions and TF. The only module that needs ROS. It publishes nothing.
- `src/team5_vision/capture_writer.py`: stores `team5-capture/1` and checks that it replays identically. `rgb.npy`, `points.npy` and `recording.json` beside it are not read by perception.
- `scripts/team5_simulation_capture.py`: `check` measures the interfaces, `record` saves captures.
- `launch/team5_scan.launch.py`: the same world, Xacro and topics as `simulation.launch.py`, with sim-time joint states, a fixed scan pose, a T-joint option and headless rendering.
- `tests/team5/evaluate_simulation.py` and `gazebo_cell.py`: comparison with meshes, Gazebo's cloud and Gazebo's link poses. Evaluation only.

### Commands

On the ROS machine (ROS 2 Humble, Gazebo Harmonic, packages of `docker/Dockerfile`), from the package root:

~~~text
ros2 launch launch/team5_scan.launch.py workpiece:=t_joint
PYTHONPATH=.:$PYTHONPATH python3 scripts/team5_simulation_capture.py check --output <recording>
PYTHONPATH=.:$PYTHONPATH python3 scripts/team5_simulation_capture.py record --output <recording> --count 5
~~~

Anywhere with NumPy, SciPy and Matplotlib:

~~~text
PYTHONPATH=. python tests/team5/evaluate_simulation.py <recording> --output <results>
~~~

### Findings from the source files

- `simulation.launch.py` starts the joint slider without `use_sim_time`. TF would then carry wall-clock stamps and images simulation stamps, so no pose matches an image. With that launch file, run `ros2 param set /joint_state_publisher_gui use_sim_time true` first.
- Gazebo's joint positions are not published. TF repeats commanded joints, so it is wrong while the arm moves, sags or is blocked. The evaluation measures the difference from Gazebo's link poses.
- Its `headless` argument is declared but not used.
- The image `frame_id` depends on how Gazebo merges fixed links. Only the sensor name is required to match; poses always use `camera_optical_frame`, whose axes are checked in TF.
- TF `world` is taken as `assembly_world` (same origin). No document defines this mapping.

### To check with the first real recording

1. Principal point: if CameraInfo says 320, 240 instead of 319.5, 239.5, points shift by half a pixel, about 0.5 mm at 0.45 m. `depth_vs_mesh` and `implied_intrinsics` show which is right. No correction is applied.
2. The torch hides a quarter to a third of the image in the poses tried. Many poses fail the 50 % coverage limit.
3. In the cell model the fixture blocks and clamps form real inside corners, so expect several false candidates per capture.
