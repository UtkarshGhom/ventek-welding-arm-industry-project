#!/usr/bin/env python3
"""
Team 6 - KUKA KR 6 R900 sixx + MIG Welding Torch Kinematics & Singularity Solver
Matches exact link offsets, joint axes, limits, and TCP transforms from:
  - urdf/robot/kr6r900_arm.urdf.xacro
  - urdf/tool/welding_torch.urdf.xacro
"""

import math
from typing import Dict, List, Optional, Tuple
import numpy as np


JOINT_NAMES: List[str] = [
    "joint_a1",
    "joint_a2",
    "joint_a3",
    "joint_a4",
    "joint_a5",
    "joint_a6",
]

# Joint position limits in radians from kr6r900_arm.urdf.xacro
JOINT_LIMITS_RAD: np.ndarray = np.radians([
    [-170.0, 170.0],
    [-190.0, 45.0],
    [-120.0, 156.0],
    [-185.0, 185.0],
    [-120.0, 120.0],
    [-350.0, 350.0],
])

# Joint velocity limits in rad/s from kr6r900_arm.urdf.xacro
JOINT_VELOCITY_LIMITS_RAD_S: np.ndarray = np.radians([
    360.0,
    300.0,
    360.0,
    381.0,
    388.0,
    615.0,
])

# Default joint seed oriented over the front welding table
DEFAULT_SEED_RAD: np.ndarray = np.array([0.0, -0.8, 1.2, 0.0, 0.5, 0.0], dtype=float)


def _rot_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def _rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def _rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _tf(xyz: List[float], rot: Optional[np.ndarray] = None) -> np.ndarray:
    mat = np.eye(4, dtype=float)
    mat[:3, 3] = xyz
    if rot is not None:
        mat[:3, :3] = rot
    return mat


def rotation_matrix_to_quaternion_xyzw(rot: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to unit quaternion [x, y, z, w]."""
    trace = float(np.trace(rot))
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (rot[2, 1] - rot[1, 2]) / s
        y = (rot[0, 2] - rot[2, 0]) / s
        z = (rot[1, 0] - rot[0, 1]) / s
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = 2.0 * math.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2])
        w = (rot[2, 1] - rot[1, 2]) / s
        x = 0.25 * s
        y = (rot[0, 1] + rot[1, 0]) / s
        z = (rot[0, 2] + rot[2, 0]) / s
    elif rot[1, 1] > rot[2, 2]:
        s = 2.0 * math.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2])
        w = (rot[0, 2] - rot[2, 0]) / s
        x = (rot[0, 1] + rot[1, 0]) / s
        y = 0.25 * s
        z = (rot[1, 2] + rot[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1])
        w = (rot[1, 0] - rot[0, 1]) / s
        x = (rot[0, 2] + rot[2, 0]) / s
        y = (rot[1, 2] + rot[2, 1]) / s
        z = 0.25 * s

    quat = np.array([x, y, z, w], dtype=float)
    norm = np.linalg.norm(quat)
    return quat / norm if norm > 0.0 else np.array([0.0, 0.0, 0.0, 1.0])


def forward_kinematics_chain(q_rad: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Compute 4x4 transforms in robot_base (base_link) frame for shoulder, wrist, flange, tool0, and TCP.
    """
    a1, a2, a3, a4, a5, a6 = [float(v) for v in q_rad]

    t_j1 = _tf([0.0, 0.0, 0.400], _rot_z(-a1))
    t_shoulder = t_j1 @ _tf([0.025, 0.0, 0.0], _rot_y(a2))
    t_elbow = t_shoulder @ _tf([0.455, 0.0, 0.0], _rot_y(a3))
    t_j4 = t_elbow @ _tf([0.0, 0.0, 0.035], _rot_x(-a4))
    t_wrist = t_j4 @ _tf([0.420, 0.0, 0.0], _rot_y(a5))
    t_flange = t_wrist @ _tf([0.080, 0.0, 0.0], _rot_x(-a6))
    t_tool0 = t_flange @ _tf([0.0, 0.0, 0.0], _rot_y(math.pi / 2.0))
    t_tcp = t_tool0 @ _tf([0.1344, 0.0, 0.2574], _rot_y(math.pi / 4.0))

    return {
        "shoulder": t_shoulder,
        "elbow": t_elbow,
        "wrist": t_wrist,
        "flange": t_flange,
        "tool0": t_tool0,
        "tcp": t_tcp,
    }


def forward_kinematics_tcp(q_rad: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (tcp_position_robot_base_m, tcp_rotation_matrix) for joint vector q_rad."""
    t_tcp = forward_kinematics_chain(q_rad)["tcp"]
    return t_tcp[:3, 3].copy(), t_tcp[:3, :3].copy()


def within_joint_limits(q_rad: np.ndarray, margin_rad: float = 0.0) -> Tuple[bool, Optional[str]]:
    """Check whether q_rad satisfies KUKA KR 6 R900 sixx joint limits."""
    for idx, name in enumerate(JOINT_NAMES):
        lo, hi = JOINT_LIMITS_RAD[idx]
        if q_rad[idx] < lo + margin_rad or q_rad[idx] > hi - margin_rad:
            return (
                False,
                f"Joint {name} ({math.degrees(q_rad[idx]):.1f} deg) exceeds limit "
                f"[{math.degrees(lo):.1f}, {math.degrees(hi):.1f}] deg",
            )
    return True, None


def geometric_jacobian_tcp(q_rad: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Compute the 6x6 TCP Jacobian [linear; angular] in robot_base frame."""
    q = np.asarray(q_rad, dtype=float)
    p0, r0 = forward_kinematics_tcp(q)
    jac = np.zeros((6, 6), dtype=float)
    for i in range(6):
        qp = q.copy()
        qp[i] += eps
        pp, rp = forward_kinematics_tcp(qp)
        jac[:3, i] = (pp - p0) / eps
        jac[3:, i] = 0.5 * (
            np.cross(r0[:, 0], rp[:, 0])
            + np.cross(r0[:, 1], rp[:, 1])
            + np.cross(r0[:, 2], rp[:, 2])
        ) / eps
    return jac


def check_singularity(
    q_rad: np.ndarray,
    min_wrist_angle_rad: float = math.radians(3.0),
    min_sigma: float = 1e-3,
) -> Tuple[bool, float, float, Optional[str]]:
    """
    Evaluate wrist and Jacobian singularity indicators.
    Returns (is_clear, manipulability, sigma_min, reason).
    """
    jac = geometric_jacobian_tcp(q_rad)
    singular_values = np.linalg.svd(jac, compute_uv=False)
    sigma_min = float(singular_values[-1])
    manipulability = float(np.prod(singular_values))
    wrist_a5 = abs(float(q_rad[4]))

    if wrist_a5 < min_wrist_angle_rad:
        return (
            False,
            manipulability,
            sigma_min,
            f"Wrist singularity risk: joint_a5={math.degrees(q_rad[4]):.2f} deg (< {math.degrees(min_wrist_angle_rad):.1f} deg)",
        )
    if sigma_min < min_sigma:
        return (
            False,
            manipulability,
            sigma_min,
            f"Jacobian near-singular configuration: sigma_min={sigma_min:.5f} (< {min_sigma:.5f})",
        )
    return True, manipulability, sigma_min, None


def build_torch_rotation(
    direction_unit: Optional[List[float]] = None,
    local_normal: Optional[List[float]] = None,
    joint_type: str = "fillet",
    roll_deg: float = 135.0,
) -> np.ndarray:
    """
    Build a 3x3 TCP rotation matrix [x_tcp, y_tcp, z_tcp] in robot_base/world orientation.
    - z_tcp points into the weld joint (-normal).
    - x_tcp aligns along the seam direction, orthogonalized to z_tcp.
    - roll_deg rotates around the axisymmetric MIG nozzle axis (z_tcp) to keep joint_a5 clear.
    """
    if direction_unit is not None:
        tangent = np.asarray(direction_unit, dtype=float)
    else:
        tangent = np.array([1.0, 0.0, 0.0], dtype=float)
    t_norm = np.linalg.norm(tangent)
    tangent = tangent / t_norm if t_norm > 1e-9 else np.array([1.0, 0.0, 0.0], dtype=float)

    if local_normal is not None:
        normal = np.asarray(local_normal, dtype=float)
    elif joint_type == "fillet":
        normal = np.array([0.0, 0.70710678, 0.70710678], dtype=float)
    else:
        normal = np.array([0.0, 0.0, 1.0], dtype=float)
    n_norm = np.linalg.norm(normal)
    normal = normal / n_norm if n_norm > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=float)

    z_tcp = -normal
    x_proj = tangent - np.dot(tangent, z_tcp) * z_tcp
    if np.linalg.norm(x_proj) < 1e-6:
        fallback = np.array([1.0, 0.0, 0.0]) if abs(z_tcp[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x_proj = fallback - np.dot(fallback, z_tcp) * z_tcp
    x_tcp = x_proj / np.linalg.norm(x_proj)
    y_tcp = np.cross(z_tcp, x_tcp)
    y_tcp /= np.linalg.norm(y_tcp)

    rot_nominal = np.column_stack([x_tcp, y_tcp, z_tcp])
    return rot_nominal @ _rot_z(math.radians(roll_deg))


def solve_ik(
    target_pos_base_m: np.ndarray,
    target_rot_base: np.ndarray,
    q_seed: Optional[np.ndarray] = None,
    max_iters: int = 250,
    pos_tol_m: float = 1e-4,
    ori_tol_rad: float = 1e-3,
    damping: float = 0.02,
) -> Tuple[bool, np.ndarray, float, float]:
    """
    Solve deterministic 6-DOF inverse kinematics for KUKA KR 6 R900 + welding torch TCP
    using damped least squares with joint-limit clamping.
    """
    seeds = [np.asarray(q_seed, dtype=float)] if q_seed is not None else []
    if q_seed is None:
        # Deterministic base-aimed initial seed + default fallback
        yaw = math.atan2(-float(target_pos_base_m[1]), max(float(target_pos_base_m[0]), 0.05))
        seeds.extend([
            np.array([yaw, -0.8, 1.2, 0.0, 0.5, 0.0], dtype=float),
            DEFAULT_SEED_RAD.copy(),
            np.array([yaw, -1.2, 1.4, 0.0, 0.8, 0.0], dtype=float),
        ])

    best_q = seeds[0].copy()
    best_ep = float("inf")
    best_eo = float("inf")

    for seed in seeds:
        q = np.clip(seed.copy(), JOINT_LIMITS_RAD[:, 0], JOINT_LIMITS_RAD[:, 1])
        for _ in range(max_iters):
            pos, rot = forward_kinematics_tcp(q)
            ep_vec = target_pos_base_m - pos
            eo_vec = 0.5 * (
                np.cross(rot[:, 0], target_rot_base[:, 0])
                + np.cross(rot[:, 1], target_rot_base[:, 1])
                + np.cross(rot[:, 2], target_rot_base[:, 2])
            )
            ep = float(np.linalg.norm(ep_vec))
            eo = float(np.linalg.norm(eo_vec))

            if ep < best_ep:
                best_ep, best_eo, best_q = ep, eo, q.copy()

            if ep <= pos_tol_m and eo <= ori_tol_rad:
                limits_ok, _ = within_joint_limits(q)
                if limits_ok:
                    return True, q, ep, eo

            jac = geometric_jacobian_tcp(q)
            err = np.concatenate([ep_vec, eo_vec])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + (damping ** 2) * np.eye(6), err)
            step_norm = float(np.linalg.norm(dq))
            scale = min(1.0, 0.25 / step_norm) if step_norm > 0.25 else 0.6
            q = np.clip(q + scale * dq, JOINT_LIMITS_RAD[:, 0], JOINT_LIMITS_RAD[:, 1])

    return False, best_q, best_ep, best_eo
