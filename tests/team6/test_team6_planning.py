#!/usr/bin/env python3
"""
Team 6 - Path Planning, Kinematics and Motion Feasibility Tests
Validates KUKA KR 6 R900 + MIG torch FK/IK accuracy, joint continuity,
singularity checks, clamp/table collision detection, scene planning,
and Team 4 correction revalidation.
"""

import numpy as np
import pytest
from jsonschema import validate

from src.team6_planning import (
    TrajectoryPlanner,
    forward_kinematics_tcp,
    within_joint_limits,
)


class TestTeam6PlanningLogic:
    """Test suite and logic testbench for Team 6 Path Planning."""

    def test_nominal_planning_and_schema(self, load_schema, load_example):
        trajectory_schema = load_schema("trajectory")
        scene = load_example("scene_ok")
        candidate = scene["candidate_joints"][0]

        planner = TrajectoryPlanner()
        trajectory = planner.plan_seam(candidate)

        validate(instance=trajectory, schema=trajectory_schema)
        assert trajectory["schema_version"] == "0.1"
        assert trajectory["producer"] == "team6"
        assert trajectory["status"] == "VALIDATED_CANDIDATE"
        assert trajectory["validation"]["ik"] == "PASS"
        assert trajectory["validation"]["joint_limits"] == "PASS"
        assert trajectory["validation"]["singularity"] == "PASS"
        assert trajectory["validation"]["collision"] == "PASS"
        assert trajectory["validation"]["velocity_acceleration"] == "PASS"
        assert trajectory["validation"]["torque"] == "NOT_AVAILABLE"
        assert trajectory["next_action"] == "READY_FOR_SIMULATION"
        assert len(trajectory["waypoints"]) >= 5

    def test_real_fk_ik_accuracy_and_joint_continuity(self, load_example):
        scene = load_example("scene_ok")
        candidate = scene["candidate_joints"][0]
        planner = TrajectoryPlanner()
        trajectory = planner.plan_seam(candidate)

        prev_q = None
        for wp in trajectory["waypoints"]:
            q = np.array(wp["joint_positions_rad"], dtype=float)
            lim_ok, msg = within_joint_limits(q)
            assert lim_ok, msg

            fk_pos_base, _ = forward_kinematics_tcp(q)
            fk_pos_world = fk_pos_base + planner.robot_base_pos
            expected_pos = np.array(wp["tcp_position_m"], dtype=float)
            pos_error_m = float(np.linalg.norm(fk_pos_world - expected_pos))
            assert pos_error_m < 0.0005, f"FK/IK mismatch {pos_error_m*1000:.3f}mm"

            if prev_q is not None:
                # Ensure no branch/wrist flips between consecutive waypoints
                max_step_rad = float(np.max(np.abs(q - prev_q)))
                assert max_step_rad < 0.8, f"Large joint jump {max_step_rad:.3f} rad"
            prev_q = q

    def test_phases_sequence_and_weld_timing(self, load_example):
        scene = load_example("scene_ok")
        candidate = scene["candidate_joints"][0]
        planner = TrajectoryPlanner(weld_speed_m_s=0.008)
        trajectory = planner.plan_seam(candidate)

        phases = [wp["phase"] for wp in trajectory["waypoints"]]
        assert phases[0] == "APPROACH"
        assert all(p == "WELD" for p in phases[1:-1])
        assert phases[-1] == "RETREAT"

        weld_wps = [wp for wp in trajectory["waypoints"] if wp["phase"] == "WELD"]
        weld_duration_s = weld_wps[-1]["time_from_start_s"] - weld_wps[0]["time_from_start_s"]
        # 216mm seam at 8 mm/s = 27.0s
        assert weld_duration_s == pytest.approx(27.0, abs=0.2)

    def test_out_of_reach_seam_rejection(self):
        planner = TrajectoryPlanner(max_reach_m=0.901)
        out_of_reach_candidate = {
            "joint_id": "out_of_reach_joint",
            "start_point_m": [1.25, 0.0, 0.85],
            "end_point_m": [1.45, 0.0, 0.85],
        }
        trajectory = planner.plan_seam(out_of_reach_candidate)
        assert trajectory["status"] == "FAILED_VALIDATION"
        assert trajectory["validation"]["ik"] == "FAIL"
        assert trajectory["next_action"] == "REJECTED"
        assert "exceeds kinematic limit" in trajectory["failure_reason"]

    def test_clamp_collision_detection(self, load_example):
        scene = load_example("scene_ok")
        candidate = scene["candidate_joints"][0]
        planner = TrajectoryPlanner()

        # Obstructing clamp position right on the seam
        obstructing_clamp = [[0.550, -0.0525, 0.785]]
        trajectory = planner.plan_seam(candidate, clamp_positions=obstructing_clamp)
        assert trajectory["status"] == "FAILED_VALIDATION"
        assert trajectory["validation"]["collision"] == "FAIL"
        assert trajectory["next_action"] == "REJECTED"
        assert "Clamp interference detected" in trajectory["failure_reason"]

    def test_plan_from_scene_and_unverified_calibration_gate(self, load_example):
        scene = load_example("scene_ok")
        planner = TrajectoryPlanner()
        traj = planner.plan_from_scene(scene)
        assert traj["status"] == "VALIDATED_CANDIDATE"
        assert traj["validation"]["collision"] == "PASS"

        bad_scene = dict(scene)
        bad_scene["calibration_status"] = "UNVERIFIED"
        rejected = planner.plan_from_scene(bad_scene)
        assert rejected["status"] == "FAILED_VALIDATION"
        assert rejected["next_action"] == "REJECTED"
        assert "calibration" in rejected["failure_reason"].lower()

    def test_revalidate_team4_correction_and_replan_rejection(self, load_example, load_schema):
        scene = load_example("scene_ok")
        base_traj = load_example("trajectory_ok")
        corr_small = load_example("correction_small")
        corr_replan = load_example("correction_replan")
        planner = TrajectoryPlanner()

        revised = planner.revalidate_correction(base_traj, corr_small, scene=scene)
        validate(instance=revised, schema=load_schema("trajectory"))
        assert revised["status"] == "VALIDATED_CANDIDATE"
        assert revised["validation"]["ik"] == "PASS"
        assert revised["validation"]["collision"] == "PASS"

        # Deterministic output check for repeated calls
        repeated = planner.revalidate_correction(base_traj, corr_small, scene=scene)
        assert repeated["waypoints"] == revised["waypoints"]

        rejected = planner.revalidate_correction(base_traj, corr_replan, scene=scene)
        assert rejected["status"] == "FAILED_VALIDATION"
        assert rejected["next_action"] == "REPLAN_REQUIRED"

    def test_revalidate_team4_offset_via_plan_seam(self, load_example):
        scene = load_example("scene_ok")
        candidate = scene["candidate_joints"][0]
        planner = TrajectoryPlanner()

        corrected = planner.plan_seam(candidate, offset_m=[0.0, 0.0003, 0.0])
        assert corrected["status"] == "VALIDATED_CANDIDATE"
        assert corrected["waypoints"][1]["tcp_position_m"][1] == pytest.approx(-0.0522, abs=1e-4)
