#!/usr/bin/env python3
"""
Team 6 Standalone Mock Data Demonstration (21 Dec Review Meeting)
Demonstrates:
  1. Nominal seam planning from Team 5 scene_ok.json with real KUKA KR 6 R900 6-DOF IK
  2. FK verification error (< 0.1 mm), joint limits, singularity & clamp collision checks
  3. Rejection of an unreachable seam
  4. Rejection of a clamp-colliding seam
  5. Revalidation of Team 4 bounded correction vs oversized replan request
"""

import json
import os
import sys
import numpy as np

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from src.team6_planning import TrajectoryPlanner, forward_kinematics_tcp


def load_example(name: str):
    path = os.path.join(PKG_ROOT, "integration", "examples", f"{name}.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    planner = TrajectoryPlanner()
    scene = load_example("scene_ok")

    print("\n=== TEAM 6: KUKA KR 6 R900 PATH PLANNING & IK DEMO ===")
    print(f"Input Scene: frame={scene['frame_id']}, calibration={scene['calibration_status']}, "
          f"clamps={len(scene['clamps'])}")

    # 1. Nominal plan from scene.json
    traj = planner.plan_from_scene(scene)
    print(f"\n[1] Nominal Plan ({traj['trajectory_id']}): status={traj['status']}, "
          f"next_action={traj['next_action']}")
    print("    Validation:", json.dumps(traj["validation"]))
    print(f"    Waypoints ({len(traj['waypoints'])}):")
    for idx, wp in enumerate(traj["waypoints"]):
        q = np.array(wp["joint_positions_rad"])
        fk_world = forward_kinematics_tcp(q)[0] + planner.robot_base_pos
        err_mm = float(np.linalg.norm(fk_world - np.array(wp["tcp_position_m"])) * 1000.0)
        q_deg = [round(float(np.degrees(v)), 1) for v in q]
        print(
            f"      [{idx}] {wp['phase']:8s} t={wp['time_from_start_s']:5.2f}s "
            f"tcp={wp['tcp_position_m']} q_deg={q_deg} fk_err={err_mm:.3f}mm"
        )

    # 2. Out-of-reach seam rejection
    far_seam = {"joint_id": "far_001", "start_point_m": [1.25, 0.0, 0.85], "end_point_m": [1.45, 0.0, 0.85]}
    far_traj = planner.plan_seam(far_seam)
    print(f"\n[2] Unreachable Seam Check: status={far_traj['status']}, "
          f"ik={far_traj['validation']['ik']}, reason={far_traj['failure_reason']}")

    # 3. Clamp interference rejection
    blocked_traj = planner.plan_seam(
        scene["candidate_joints"][0],
        clamp_positions=[[0.550, -0.0525, 0.785]],
    )
    print(f"\n[3] Clamp Collision Check: status={blocked_traj['status']}, "
          f"collision={blocked_traj['validation']['collision']}, reason={blocked_traj['failure_reason']}")

    # 4. Team 4 correction revalidation
    corr_small = load_example("correction_small")
    reval_ok = planner.revalidate_correction(traj, corr_small, scene=scene)
    print(f"\n[4a] Team 4 Small Offset Revalidation: status={reval_ok['status']}, "
          f"next_action={reval_ok['next_action']}, first_weld_tcp={reval_ok['waypoints'][1]['tcp_position_m']}")

    corr_replan = load_example("correction_replan")
    reval_fail = planner.revalidate_correction(traj, corr_replan, scene=scene)
    print(f"[4b] Team 4 Large Offset Revalidation: status={reval_fail['status']}, "
          f"next_action={reval_fail['next_action']}, reason={reval_fail['failure_reason']}\n")


if __name__ == "__main__":
    main()
