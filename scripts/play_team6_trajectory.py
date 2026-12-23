#!/usr/bin/env python3
"""
Team 6 Trajectory Playback Node for Gazebo Sim & RViz2
Plans the weld seam from scene_ok.json using Team 6's real 6-DOF KUKA KR 6 R900
TrajectoryPlanner, interpolates joint trajectories at 30 Hz, and commands both:
  - /joint_states (for RViz2 / robot_state_publisher)
  - /model/ventek_welding_cell/joint/joint_a[1-6]/cmd_pos (for Gazebo Sim)
"""

import argparse
import json
import os
import sys
import time
from typing import List

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(SCRIPT_DIR)
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from src.team6_planning import JOINT_NAMES, TrajectoryPlanner


HOME_Q = np.array([0.0, -1.5708, 1.5708, 0.0, 0.0, 0.0], dtype=float)


class Team6TrajectoryPlayer(Node):
    def __init__(self, scene_path: str, speed_scale: float = 3.0, loop: bool = True):
        super().__init__("team6_trajectory_player")
        self.speed_scale = max(0.2, float(speed_scale))
        self.loop = loop

        with open(scene_path, "r", encoding="utf-8") as f:
            scene = json.load(f)

        planner = TrajectoryPlanner()
        self.trajectory = planner.plan_from_scene(scene)
        if self.trajectory["status"] != "VALIDATED_CANDIDATE":
            raise RuntimeError(f"Team 6 planning failed: {self.trajectory['failure_reason']}")

        self.joint_pub = self.create_publisher(JointState, "/joint_states", 10)
        self.gz_pubs = {
            name: self.create_publisher(Float64, f"/model/ventek_welding_cell/joint/{name}/cmd_pos", 10)
            for name in JOINT_NAMES
        }

        # Build timeline: HOME (2s) -> trajectory waypoints (scaled) -> HOME (2s)
        wps = self.trajectory["waypoints"]
        self.timeline_t: List[float] = [0.0, 2.0]
        self.timeline_q: List[np.ndarray] = [HOME_Q.copy(), np.array(wps[0]["joint_positions_rad"], dtype=float)]
        self.timeline_phase: List[str] = ["HOME", wps[0]["phase"]]

        t_offset = 2.0
        for wp in wps:
            t_scaled = t_offset + (wp["time_from_start_s"] / self.speed_scale)
            if t_scaled > self.timeline_t[-1] + 1e-4:
                self.timeline_t.append(t_scaled)
                self.timeline_q.append(np.array(wp["joint_positions_rad"], dtype=float))
                self.timeline_phase.append(wp["phase"])

        # Hold briefly at retreat, then return to HOME
        t_end_retreat = self.timeline_t[-1]
        self.timeline_t.append(t_end_retreat + 0.5)
        self.timeline_q.append(self.timeline_q[-1].copy())
        self.timeline_phase.append("RETREAT_HOLD")

        self.timeline_t.append(t_end_retreat + 2.5)
        self.timeline_q.append(HOME_Q.copy())
        self.timeline_phase.append("RETURN_HOME")

        self.total_duration = self.timeline_t[-1]
        self.start_wall_time = time.monotonic()
        self.last_logged_phase = ""

        self.get_logger().info(
            f"Team 6 Trajectory Ready: {self.trajectory['trajectory_id']} "
            f"({len(wps)} waypoints, preview cycle={self.total_duration:.1f}s @ {self.speed_scale:.1f}x)"
        )
        self.timer = self.create_timer(1.0 / 30.0, self._tick)

    def _interpolate_q(self, t_cycle: float) -> tuple:
        for i in range(len(self.timeline_t) - 1):
            t0, t1 = self.timeline_t[i], self.timeline_t[i + 1]
            if t0 <= t_cycle <= t1:
                alpha = (t_cycle - t0) / max(t1 - t0, 1e-6)
                # Smoothstep easing for HOME moves, linear for weld interpolation
                if self.timeline_phase[i + 1] in ("APPROACH", "RETURN_HOME"):
                    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
                q = (1.0 - alpha) * self.timeline_q[i] + alpha * self.timeline_q[i + 1]
                return q, self.timeline_phase[i + 1]
        return self.timeline_q[-1], self.timeline_phase[-1]

    def _tick(self):
        elapsed = time.monotonic() - self.start_wall_time
        if self.loop:
            t_cycle = elapsed % self.total_duration
        else:
            t_cycle = min(elapsed, self.total_duration)

        q, phase = self._interpolate_q(t_cycle)
        if phase != self.last_logged_phase:
            self.last_logged_phase = phase
            self.get_logger().info(f"Phase -> {phase} (t={t_cycle:.2f}s)")

        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = list(JOINT_NAMES)
        js.position = [float(v) for v in q]
        self.joint_pub.publish(js)

        for idx, name in enumerate(JOINT_NAMES):
            msg = Float64()
            msg.data = float(q[idx])
            self.gz_pubs[name].publish(msg)


def main():
    parser = argparse.ArgumentParser(description="Play Team 6 KUKA KR 6 R900 trajectory in Gazebo & RViz2")
    parser.add_argument(
        "--scene",
        default=os.path.join(PKG_ROOT, "integration", "examples", "scene_ok.json"),
        help="Path to Team 5 scene JSON",
    )
    parser.add_argument("--speed-scale", type=float, default=3.0, help="Playback speed multiplier (default 3.0x)")
    parser.add_argument("--once", action="store_true", help="Run once instead of looping")
    args = parser.parse_args()

    rclpy.init()
    node = Team6TrajectoryPlayer(args.scene, speed_scale=args.speed_scale, loop=not args.once)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
