#!/usr/bin/env python3
"""
Team 6 - Robotic Path Planning, IK and Motion
Nominal motion generation, real 6-DOF KUKA KR 6 R900 IK, torch orientation,
singularity & joint-limit checks, collision validation, and Team 4 revalidation.
Follows VENTEK Consolidated Architecture Baseline v0.1.
"""

import datetime
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .kinematics import (
    DEFAULT_SEED_RAD,
    JOINT_NAMES,
    JOINT_VELOCITY_LIMITS_RAD_S,
    build_torch_rotation,
    check_singularity,
    forward_kinematics_chain,
    rotation_matrix_to_quaternion_xyzw,
    solve_ik,
    within_joint_limits,
)


class TrajectoryPlanner:
    """
    Nominal trajectory planner and motion feasibility validator for KUKA KR 6 R900 sixx.
    Validates 6-DOF IK reachability, joint limits, Jacobian/wrist singularity,
    joint velocities, and cell collisions. Revalidates modified paths from Team 4.
    """

    def __init__(
        self,
        max_reach_m: float = 0.901,
        robot_base_z: float = 0.55,
        weld_speed_m_s: float = 0.008,
        approach_speed_m_s: float = 0.05,
        retreat_speed_m_s: float = 0.05,
        approach_clearance_m: float = 0.050,
        seam_step_m: float = 0.055,
        torch_radius_m: float = 0.020,
        clamp_radius_m: float = 0.030,
        clamp_height_clearance_m: float = 0.100,
    ):
        self.max_reach_m = max_reach_m
        self.robot_base_z = robot_base_z
        self.robot_base_pos = np.array([0.0, 0.0, robot_base_z], dtype=float)
        self.weld_speed_m_s = weld_speed_m_s
        self.approach_speed_m_s = approach_speed_m_s
        self.retreat_speed_m_s = retreat_speed_m_s
        self.approach_clearance_m = approach_clearance_m
        self.seam_step_m = seam_step_m
        self.torch_radius_m = torch_radius_m
        self.clamp_radius_m = clamp_radius_m
        self.clamp_height_clearance_m = clamp_height_clearance_m
        self.trajectory_counter = 0

    def get_timestamp_utc(self) -> str:
        return (
            datetime.datetime.now(datetime.timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )

    def _build_rejected(
        self,
        traj_id: str,
        failure_reason: str,
        validation: Dict[str, str],
        next_action: str = "REJECTED",
    ) -> Dict[str, Any]:
        return {
            "schema_version": "0.1",
            "producer": "team6",
            "timestamp": self.get_timestamp_utc(),
            "trajectory_id": traj_id,
            "robot_id": "kuka_kr6_r900",
            "coordinate_frame": "robot_base",
            "units": {
                "position": "m",
                "joint_position": "rad",
                "time": "s",
            },
            "status": "FAILED_VALIDATION",
            "joint_names": list(JOINT_NAMES),
            "waypoints": [],
            "validation": validation,
            "next_action": next_action,
            "failure_reason": failure_reason,
        }

    def _check_segment_collisions(
        self,
        waypoints_xyz: List[np.ndarray],
        clamp_positions: Optional[List[List[float]]],
        table_z_m: Optional[float] = None,
    ) -> Tuple[bool, Optional[str]]:
        if table_z_m is not None:
            for pt in waypoints_xyz:
                if pt[2] < table_z_m - 0.002:
                    return (
                        False,
                        f"Worktable interference at Z={pt[2]:.3f}m (< table top {table_z_m:.3f}m)",
                    )

        # Check robot pedestal column clearance (radius 0.18m below z=robot_base_z)
        for pt in waypoints_xyz:
            if pt[2] < self.robot_base_z + 0.10:
                pedestal_xy = float(np.linalg.norm(pt[:2] - self.robot_base_pos[:2]))
                if pedestal_xy < 0.18 + self.torch_radius_m:
                    return (
                        False,
                        f"Pedestal interference detected at ({pt[0]:.3f}, {pt[1]:.3f}): "
                        f"clearance {pedestal_xy*1000:.1f}mm",
                    )

        if not clamp_positions:
            return True, None

        thresh = self.torch_radius_m + self.clamp_radius_m
        for seg_idx in range(len(waypoints_xyz) - 1):
            p0 = waypoints_xyz[seg_idx]
            p1 = waypoints_xyz[seg_idx + 1]
            for alpha in np.linspace(0.0, 1.0, 10):
                pt = (1.0 - alpha) * p0 + alpha * p1
                for clamp_pos in clamp_positions:
                    c_pt = np.asarray(clamp_pos, dtype=float)
                    if pt[2] <= c_pt[2] + self.clamp_height_clearance_m:
                        dist_xy = float(np.linalg.norm(pt[:2] - c_pt[:2]))
                        if dist_xy < thresh:
                            return (
                                False,
                                f"Clamp interference detected at ({pt[0]:.3f}, {pt[1]:.3f}): "
                                f"clearance {dist_xy*1000:.1f}mm < {thresh*1000:.1f}mm",
                            )
        return True, None

    def _solve_cartesian_path(
        self,
        cartesian_points_world: List[Tuple[np.ndarray, str]],
        direction_unit: List[float],
        local_normal: Optional[List[float]],
        joint_type: str,
    ) -> Tuple[bool, List[np.ndarray], np.ndarray, str, Dict[str, str]]:
        """
        Try deterministic axisymmetric torch roll candidates around z_tcp to find
        a continuous, singularity-free, limit-compliant 6-DOF joint trajectory.
        """
        roll_candidates_deg = [-90.0, 180.0, 135.0, 90.0, 45.0, 0.0]
        last_failure_reason = "Inverse kinematics failed to converge"
        last_validation = {
            "ik": "FAIL",
            "joint_limits": "FAIL",
            "singularity": "NOT_RUN",
            "collision": "NOT_RUN",
            "velocity_acceleration": "NOT_RUN",
            "torque": "NOT_AVAILABLE",
        }

        for roll_deg in roll_candidates_deg:
            rot_tcp = build_torch_rotation(
                direction_unit=direction_unit,
                local_normal=local_normal,
                joint_type=joint_type,
                roll_deg=roll_deg,
            )
            q_solutions: List[np.ndarray] = []
            q_seed: Optional[np.ndarray] = None
            ik_failed = False
            limit_failed = False
            singularity_failed = False
            fail_msg = ""

            for pt_world, _ in cartesian_points_world:
                pt_base = pt_world - self.robot_base_pos
                ok, q_sol, ep, eo = solve_ik(pt_base, rot_tcp, q_seed=q_seed)
                if not ok:
                    ik_failed = True
                    fail_msg = (
                        f"Pose ({pt_world[0]:.3f}, {pt_world[1]:.3f}, {pt_world[2]:.3f}) "
                        f"exceeds kinematic limit or failed IK convergence (pos_err={ep*1000:.2f}mm)"
                    )
                    break

                # Check physical wrist reach against configured max_reach_m
                chain = forward_kinematics_chain(q_sol)
                shoulder_pos = chain["shoulder"][:3, 3]
                wrist_pos = chain["wrist"][:3, 3]
                wrist_reach = float(np.linalg.norm(wrist_pos - shoulder_pos))
                if wrist_reach > self.max_reach_m + 1e-4:
                    ik_failed = True
                    fail_msg = (
                        f"Wrist extension {wrist_reach:.3f}m exceeds kinematic limit "
                        f"{self.max_reach_m:.3f}m"
                    )
                    break

                lim_ok, lim_msg = within_joint_limits(q_sol)
                if not lim_ok:
                    limit_failed = True
                    fail_msg = lim_msg or "Joint limit exceeded"
                    break

                sing_ok, _, _, sing_msg = check_singularity(q_sol)
                if not sing_ok:
                    singularity_failed = True
                    fail_msg = sing_msg or "Singularity detected"
                    break

                q_solutions.append(q_sol)
                q_seed = q_sol

            if not (ik_failed or limit_failed or singularity_failed):
                return (
                    True,
                    q_solutions,
                    rot_tcp,
                    "",
                    {
                        "ik": "PASS",
                        "joint_limits": "PASS",
                        "singularity": "PASS",
                        "collision": "NOT_RUN",
                        "velocity_acceleration": "NOT_RUN",
                        "torque": "NOT_AVAILABLE",
                    },
                )

            last_failure_reason = fail_msg
            last_validation = {
                "ik": "FAIL" if ik_failed else "PASS",
                "joint_limits": "FAIL" if (ik_failed or limit_failed) else "PASS",
                "singularity": "FAIL" if singularity_failed else ("NOT_RUN" if ik_failed or limit_failed else "PASS"),
                "collision": "NOT_RUN",
                "velocity_acceleration": "NOT_RUN",
                "torque": "NOT_AVAILABLE",
            }

        return False, [], np.eye(3), last_failure_reason, last_validation

    def plan_seam(
        self,
        candidate_joint: Dict[str, Any],
        clamp_positions: Optional[List[List[float]]] = None,
        offset_m: Optional[List[float]] = None,
        table_z_m: Optional[float] = None,
    ) -> Dict[str, Any]:
        self.trajectory_counter += 1
        traj_id = f"traj_{self.trajectory_counter:03d}"

        start_pt = np.asarray(candidate_joint["start_point_m"], dtype=float).copy()
        end_pt = np.asarray(candidate_joint["end_point_m"], dtype=float).copy()

        if offset_m is not None:
            offset_arr = np.asarray(offset_m, dtype=float)
            start_pt += offset_arr
            end_pt += offset_arr

        # 1. Quick geometric reachability screen
        start_dist = float(np.linalg.norm(start_pt - self.robot_base_pos))
        end_dist = float(np.linalg.norm(end_pt - self.robot_base_pos))
        # Physical TCP envelope = max_reach_m + ~0.29m torch offset; honor tight custom max_reach_m too
        torch_reach_ext = 0.29 if self.max_reach_m >= 0.85 else 0.0
        tcp_limit = (self.max_reach_m + torch_reach_ext) - 0.030
        if max(start_dist, end_dist) > tcp_limit:
            max_dist = max(start_dist, end_dist)
            return self._build_rejected(
                traj_id,
                f"Seam distance {max_dist:.3f}m exceeds kinematic limit {tcp_limit:.3f}m",
                {
                    "ik": "FAIL",
                    "joint_limits": "FAIL",
                    "singularity": "NOT_RUN",
                    "collision": "NOT_RUN",
                    "velocity_acceleration": "NOT_RUN",
                    "torque": "NOT_AVAILABLE",
                },
            )

        # 2. Construct dense Cartesian path: APPROACH -> WELD (interpolated) -> RETREAT
        seam_vec = end_pt - start_pt
        seam_length = float(np.linalg.norm(seam_vec))
        direction_unit = candidate_joint.get("direction_unit")
        if direction_unit is None:
            direction_unit = (seam_vec / seam_length).tolist() if seam_length > 1e-9 else [1.0, 0.0, 0.0]

        joint_type = candidate_joint.get("joint_type", "fillet")
        local_normal = candidate_joint.get("local_normal")

        approach_pt = start_pt + np.array([0.0, 0.0, self.approach_clearance_m], dtype=float)
        retreat_pt = end_pt + np.array([0.0, 0.0, self.approach_clearance_m], dtype=float)

        num_weld_steps = max(1, int(math.ceil(seam_length / self.seam_step_m))) if seam_length > 1e-6 else 1
        cartesian_points: List[Tuple[np.ndarray, str]] = [(approach_pt, "APPROACH")]
        for step_idx in range(num_weld_steps + 1):
            alpha = step_idx / num_weld_steps
            wp_pos = (1.0 - alpha) * start_pt + alpha * end_pt
            cartesian_points.append((wp_pos, "WELD"))
        cartesian_points.append((retreat_pt, "RETREAT"))

        # 3. Solve real 6-DOF IK + joint limits + Jacobian/wrist singularity
        ik_ok, q_solutions, rot_tcp, ik_err_msg, val = self._solve_cartesian_path(
            cartesian_points,
            direction_unit=direction_unit,
            local_normal=local_normal,
            joint_type=joint_type,
        )
        if not ik_ok:
            return self._build_rejected(traj_id, ik_err_msg, val)

        # 4. Collision validation across approach, weld, and retreat segments
        col_ok, col_msg = self._check_segment_collisions(
            [pt for pt, _ in cartesian_points],
            clamp_positions=clamp_positions,
            table_z_m=table_z_m,
        )
        if not col_ok:
            val["collision"] = "FAIL"
            return self._build_rejected(traj_id, col_msg or "Collision detected", val)
        val["collision"] = "PASS"

        # 5. Time parameterization & joint velocity validation
        quat_xyzw = rotation_matrix_to_quaternion_xyzw(rot_tcp)
        quat_rounded = [round(float(v), 4) for v in quat_xyzw.tolist()]

        times_s: List[float] = [0.0]
        for idx in range(1, len(cartesian_points)):
            p_prev, _ = cartesian_points[idx - 1]
            p_curr, phase_curr = cartesian_points[idx]
            prev_phase = cartesian_points[idx - 1][1]
            seg_dist = float(np.linalg.norm(p_curr - p_prev))
            if prev_phase == "APPROACH" and phase_curr == "WELD":
                speed = self.approach_speed_m_s
            elif phase_curr == "RETREAT":
                speed = self.retreat_speed_m_s
            else:
                speed = self.weld_speed_m_s
            dt = max(0.25, seg_dist / max(speed, 1e-4))
            times_s.append(times_s[-1] + dt)

        for idx in range(1, len(q_solutions)):
            dt = times_s[idx] - times_s[idx - 1]
            dq = np.abs(q_solutions[idx] - q_solutions[idx - 1])
            q_dot = dq / max(dt, 1e-6)
            for j_idx, j_name in enumerate(JOINT_NAMES):
                if q_dot[j_idx] > JOINT_VELOCITY_LIMITS_RAD_S[j_idx]:
                    val["velocity_acceleration"] = "FAIL"
                    return self._build_rejected(
                        traj_id,
                        f"Joint {j_name} velocity {q_dot[j_idx]:.2f} rad/s exceeds limit "
                        f"{JOINT_VELOCITY_LIMITS_RAD_S[j_idx]:.2f} rad/s",
                        val,
                    )
        val["velocity_acceleration"] = "PASS"

        waypoints = []
        for (pt_world, phase), q_sol, t_s in zip(cartesian_points, q_solutions, times_s):
            waypoints.append({
                "time_from_start_s": round(float(t_s), 3),
                "joint_positions_rad": [round(float(v), 5) for v in q_sol.tolist()],
                "tcp_position_m": [round(float(v), 4) for v in pt_world.tolist()],
                "tcp_orientation_xyzw": quat_rounded,
                "phase": phase,
            })

        return {
            "schema_version": "0.1",
            "producer": "team6",
            "timestamp": self.get_timestamp_utc(),
            "trajectory_id": traj_id,
            "robot_id": "kuka_kr6_r900",
            "coordinate_frame": "robot_base",
            "units": {
                "position": "m",
                "joint_position": "rad",
                "time": "s",
            },
            "status": "VALIDATED_CANDIDATE",
            "joint_names": list(JOINT_NAMES),
            "waypoints": waypoints,
            "validation": val,
            "next_action": "READY_FOR_SIMULATION",
            "failure_reason": None,
        }

    def plan_from_scene(
        self,
        scene: Dict[str, Any],
        joint_id: Optional[str] = None,
        offset_m: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """Plan directly from a Team 5 scene.json payload including fixtures and clamps."""
        self.trajectory_counter += 1
        traj_id = f"traj_{self.trajectory_counter:03d}"
        base_val = {
            "ik": "NOT_RUN",
            "joint_limits": "NOT_RUN",
            "singularity": "NOT_RUN",
            "collision": "NOT_RUN",
            "velocity_acceleration": "NOT_RUN",
            "torque": "NOT_AVAILABLE",
        }

        if not scene.get("valid", False):
            return self._build_rejected(traj_id, "Input scene marked invalid", base_val)
        if scene.get("calibration_status") != "VERIFIED":
            return self._build_rejected(
                traj_id,
                f"Scene calibration is {scene.get('calibration_status')}; verified calibration required",
                base_val,
            )

        candidates = scene.get("candidate_joints", [])
        if not candidates:
            return self._build_rejected(traj_id, "Scene contains zero candidate joints", base_val)

        selected = None
        if joint_id is not None:
            for c in candidates:
                if c.get("joint_id") == joint_id:
                    selected = c
                    break
            if selected is None:
                return self._build_rejected(
                    traj_id,
                    f"Requested joint_id '{joint_id}' not found in scene",
                    base_val,
                )
        else:
            selected = candidates[0]

        clamp_positions = [
            c["pose"]["position_m"]
            for c in scene.get("clamps", [])
            if isinstance(c, dict) and "pose" in c and "position_m" in c["pose"]
        ]
        fixture_z_vals = [
            f["pose"]["position_m"][2]
            for f in scene.get("fixtures", [])
            if isinstance(f, dict) and "pose" in f and "position_m" in f["pose"]
        ]
        table_z = max(fixture_z_vals) if fixture_z_vals else None

        # Undo pre-increment so plan_seam assigns monotonic seq cleanly
        self.trajectory_counter -= 1
        return self.plan_seam(
            selected,
            clamp_positions=clamp_positions or None,
            offset_m=offset_m,
            table_z_m=table_z,
        )

    def revalidate_correction(
        self,
        base_trajectory: Dict[str, Any],
        correction: Dict[str, Any],
        scene: Optional[Dict[str, Any]] = None,
        clamp_positions: Optional[List[List[float]]] = None,
    ) -> Dict[str, Any]:
        """
        Revalidate a Team 4 bounded correction proposal against the original nominal
        WELD segment and active workcell obstacles.
        """
        self.trajectory_counter += 1
        traj_id = f"traj_{self.trajectory_counter:03d}"
        base_val = {
            "ik": "NOT_RUN",
            "joint_limits": "NOT_RUN",
            "singularity": "NOT_RUN",
            "collision": "NOT_RUN",
            "velocity_acceleration": "NOT_RUN",
            "torque": "NOT_AVAILABLE",
        }

        if not correction.get("valid", False):
            return self._build_rejected(traj_id, "Team 4 correction marked invalid", base_val, next_action="HOLD")

        action = correction.get("action_requested")
        if action == "REQUEST_REPLAN":
            return self._build_rejected(
                traj_id,
                correction.get("reason", "Team 4 requested full replan"),
                base_val,
                next_action="REPLAN_REQUIRED",
            )
        if action == "REQUEST_PAUSE":
            return self._build_rejected(
                traj_id,
                correction.get("reason", "Team 4 requested pause"),
                base_val,
                next_action="HOLD",
            )
        if not correction.get("within_limits", False):
            return self._build_rejected(
                traj_id,
                "Team 4 correction exceeds safety limits envelope",
                base_val,
                next_action="REJECTED",
            )

        weld_wps = [wp for wp in base_trajectory.get("waypoints", []) if wp.get("phase") == "WELD"]
        if len(weld_wps) < 2:
            return self._build_rejected(
                traj_id,
                "Base trajectory lacks at least 2 WELD waypoints for revalidation",
                base_val,
            )

        segment: Dict[str, Any] = {
            "joint_id": correction.get("joint_id", "corrected_joint"),
            "start_point_m": weld_wps[0]["tcp_position_m"],
            "end_point_m": weld_wps[-1]["tcp_position_m"],
        }

        if scene is not None:
            for c in scene.get("candidate_joints", []):
                if c.get("joint_id") == correction.get("joint_id"):
                    segment["joint_type"] = c.get("joint_type", "fillet")
                    segment["local_normal"] = c.get("local_normal")
                    segment["direction_unit"] = c.get("direction_unit")
                    break
            if clamp_positions is None:
                clamp_positions = [
                    c["pose"]["position_m"]
                    for c in scene.get("clamps", [])
                    if isinstance(c, dict) and "pose" in c and "position_m" in c["pose"]
                ]

        self.trajectory_counter -= 1
        return self.plan_seam(
            segment,
            clamp_positions=clamp_positions,
            offset_m=correction.get("proposed_absolute_offset_m"),
        )
