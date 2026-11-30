"""AgiBot G2 omnipicker kinematics (7-DoF arms + 5-DoF waist), TCP frame conversions, and collision capsules."""

from __future__ import annotations

import math
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from ...geometry import angle_between, homogeneous, rpy
from ...motion.chain import _turn
from .. import pose as B

ASSETS = Path(__file__).resolve().parents[2] / "assets"
URDF_PATH = ASSETS / "G2_omnipicker_fixed_dual.urdf"
SUBTREE_PATH = ASSETS / "G2_NO_GRIPPER.urdf"

LEFT_JOINTS = tuple(f"idx2{i}_arm_l_joint{i}" for i in range(1, 8))
RIGHT_JOINTS = tuple(f"idx6{i}_arm_r_joint{i}" for i in range(1, 8))
ARM_JOINTS = LEFT_JOINTS + RIGHT_JOINTS
BODY_JOINTS = tuple(f"idx0{i}_body_joint{i}" for i in range(1, 6))

#: TCP offset from arm_{l,r}_end_link along wrist +z (metres, from g2_omnipicker.json)
TCP_OFFSET = np.array([0.0, 0.0, 0.14845], dtype=float)
#: G2 wrist axes (+z approach, +x open/close, +y pad width) -> HexaShell tool axes (+x approach, +y open/close, +z)
C_G_P = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)

#: G2 omnipicker raw state/action is -0.785 (open) .. 0.0 (closed); max opening between pads ~0.09 m
RAW_OPEN_RAD = -0.785
MAX_OPENING_M = 0.09


def to_hexashell_opening(raw_val: float) -> float:
    """Convert G2 omnipicker raw state (-0.785 open .. 0.0 closed) to HexaShell 0 (closed) .. 1 (open)."""
    val = float(raw_val)
    if val > 0.05:  # fallback if a positive 0..0.785 convention is passed
        return min(1.0, max(0.0, val / 0.785))
    return min(1.0, max(0.0, -val / 0.785))


def from_hexashell_opening(opening: float) -> float:
    """Convert HexaShell 0 (closed) .. 1 (open) to G2 omnipicker raw action (-0.785 open .. 0.0 closed)."""
    return RAW_OPEN_RAD * min(1.0, max(0.0, float(opening)))


def quat_xyzw_to_mat(q) -> np.ndarray:
    """Convert [qx, qy, qz, qw] quaternion to a 3x3 rotation matrix."""
    qx, qy, qz, qw = (float(v) for v in q)
    n = math.hypot(qx, qy, qz, qw)
    if n < 1e-12:
        return np.eye(3)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
        [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
        [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
    ], dtype=float)


def mat_to_quat_xyzw(rot: np.ndarray) -> list[float]:
    """Convert a 3x3 rotation matrix to [qx, qy, qz, qw] with qw >= 0."""
    r = np.asarray(rot, dtype=float)
    tr = float(r[0, 0] + r[1, 1] + r[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (r[2, 1] - r[1, 2]) / s
        qy = (r[0, 2] - r[2, 0]) / s
        qz = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        qw = (r[2, 1] - r[1, 2]) / s
        qx = 0.25 * s
        qy = (r[0, 1] + r[1, 0]) / s
        qz = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        qw = (r[0, 2] - r[2, 0]) / s
        qx = (r[0, 1] + r[1, 0]) / s
        qy = 0.25 * s
        qz = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        qw = (r[1, 0] - r[0, 1]) / s
        qx = (r[0, 2] + r[2, 0]) / s
        qy = (r[1, 2] + r[2, 1]) / s
        qz = 0.25 * s
    q = [float(qx), float(qy), float(qz), float(qw)]
    norm = math.hypot(*q)
    if norm < 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    sign = -1.0 if q[3] < 0.0 else 1.0
    return [sign * v / norm for v in q]


def tcp_from_wrist(wrist_mat: np.ndarray) -> tuple[np.ndarray, tuple[float, float, float], np.ndarray]:
    """From 4x4 wrist (arm_{l,r}_end_link) matrix in base_link -> (tcp_xyz, (pitch, yaw, roll), R_tool)."""
    r_wrist = wrist_mat[:3, :3]
    tcp_xyz = wrist_mat[:3, 3] + r_wrist @ TCP_OFFSET
    r_tool = r_wrist @ C_G_P.T
    return tcp_xyz, B.shown_angles(r_tool), r_tool


def wrist_from_tcp(tcp_xyz, pitch: float, yaw: float, roll: float) -> tuple[np.ndarray, list[float]]:
    """From desired TCP xyz and (pitch, yaw, roll) in base_link -> (4x4 wrist matrix, [x,y,z,qx,qy,qz,qw])."""
    r_tool = B.rotation_of(float(pitch), float(yaw), float(roll))
    r_wrist = r_tool @ C_G_P
    wrist_xyz = np.asarray(tcp_xyz, dtype=float) - r_wrist @ TCP_OFFSET
    mat = homogeneous(r_wrist, wrist_xyz)
    quat = mat_to_quat_xyzw(r_wrist)
    return mat, [float(wrist_xyz[0]), float(wrist_xyz[1]), float(wrist_xyz[2]), *quat]


def _pose_error_6d(target_mat: np.ndarray, current_mat: np.ndarray) -> np.ndarray:
    """6-D error vector (dx, dy, dz, rx, ry, rz) between two 4x4 poses."""
    dp = target_mat[:3, 3] - current_mat[:3, 3]
    q_t = mat_to_quat_xyzw(target_mat[:3, :3])
    q_c = mat_to_quat_xyzw(current_mat[:3, :3])
    # q_err = q_t * inv(q_c)
    x, y, z, w = q_t
    u, v, t, s = -q_c[0], -q_c[1], -q_c[2], q_c[3]
    qx = w * u + x * s + y * t - z * v
    qy = w * v - x * t + y * s + z * u
    qz = w * t + x * v - y * u + z * s
    qw = w * s - x * u - y * v - z * t
    if qw < 0.0:
        qx, qy, qz, qw = -qx, -qy, -qz, -qw
    norm = math.hypot(qx, qy, qz)
    scale = 2.0 * math.atan2(norm, qw) / norm if norm > 1e-12 else 2.0
    return np.array([dp[0], dp[1], dp[2], qx * scale, qy * scale, qz * scale], dtype=float)


class G2Kinematics:
    """7-DoF dual-arm + 5-DoF waist FK, capsule self-mask geometry, and numerical IK for AgiBot G2."""

    def __init__(self, urdf_path: Path = URDF_PATH, subtree_path: Path = SUBTREE_PATH):
        root = ET.parse(urdf_path).getroot()
        parents = {j.find("child").attrib["link"]: j for j in root.findall("joint")}
        if subtree_path.exists():
            sub = ET.parse(subtree_path).getroot()
            rep = {j.find("child").attrib["link"]: j for j in sub.findall("joint")}
            for link in ("arm_l_end_link", "arm_r_end_link"):
                cur = link
                while cur != "arm_base_link":
                    parents[cur] = rep[cur]
                    cur = rep[cur].find("parent").attrib["link"]

        self.chains: dict[str, list[tuple[str, str, np.ndarray, np.ndarray]]] = {}
        self.bounds: dict[str, tuple[float, float]] = {}
        for side, end_link in (("left", "arm_l_end_link"), ("right", "arm_r_end_link")):
            cur = end_link
            chain = []
            while cur != "base_link":
                j = parents[cur]
                name, kind = j.attrib["name"], j.attrib["type"]
                orig = j.find("origin")
                xyz = [float(v) for v in (orig.get("xyz", "0 0 0") if orig is not None else "0 0 0").split()]
                angles = [float(v) for v in (orig.get("rpy", "0 0 0") if orig is not None else "0 0 0").split()]
                ax_el = j.find("axis")
                raw_ax = [float(v) for v in (ax_el.get("xyz", "1 0 0") if ax_el is not None else "1 0 0").split()]
                ax_norm = math.hypot(*raw_ax)
                axis = np.array(raw_ax, dtype=float) / (ax_norm if ax_norm > 1e-12 else 1.0)
                lim = j.find("limit")
                if lim is not None and "lower" in lim.attrib and "upper" in lim.attrib:
                    self.bounds[name] = (float(lim.attrib["lower"]), float(lim.attrib["upper"]))
                chain.append((name, kind, homogeneous(rpy(*angles), xyz), axis))
                cur = j.find("parent").attrib["link"]
            self.chains[side] = list(reversed(chain))

        self.arm_bounds = {
            "left": [self.bounds[n] for n in LEFT_JOINTS],
            "right": [self.bounds[n] for n in RIGHT_JOINTS],
        }
        self.body_bounds = [self.bounds.get(n, (-1.5, 1.5)) for n in BODY_JOINTS]

    def _qmap(self, arm_joints: list[float] | np.ndarray, body_joints: list[float] | np.ndarray) -> dict[str, float]:
        arm_list = [float(v) for v in arm_joints]
        body_list = [float(v) for v in body_joints]
        if len(body_list) < 5:
            body_list = body_list + [0.0] * (5 - len(body_list))
        return dict(zip(ARM_JOINTS + BODY_JOINTS, arm_list[:14] + body_list[:5]))

    def fk_side(self, side: str, arm_joints: list[float] | np.ndarray,
                body_joints: list[float] | np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """Return (4x4 wrist pose in base_link, list of link origin 3D positions along the chain)."""
        qmap = self._qmap(arm_joints, body_joints)
        t = np.eye(4)
        points: list[np.ndarray] = []
        for name, kind, orig, axis in self.chains[side]:
            t = t @ orig
            if kind in ("revolute", "continuous"):
                t = t @ _turn(axis, qmap[name])
            elif kind == "prismatic":
                step = np.eye(4)
                step[:3, 3] = axis * qmap[name]
                t = t @ step
            if name.startswith("idx2") or name.startswith("idx6") or name.endswith("end_link"):
                points.append(t[:3, 3].copy())
        return t, points

    def tcp_state(self, side: str, arm_joints: list[float] | np.ndarray,
                  body_joints: list[float] | np.ndarray) -> dict[str, Any]:
        """Compute wrist pose, TCP xyz, and HexaShell (pitch, yaw, roll) angles for ``side``."""
        wrist_mat, _ = self.fk_side(side, arm_joints, body_joints)
        tcp_xyz, angles, r_tool = tcp_from_wrist(wrist_mat)
        return {
            "wrist_mat": wrist_mat,
            "tcp_xyz": tcp_xyz,
            "angles": angles,
            "r_tool": r_tool,
        }

    def capsules(self, arm_joints: list[float] | np.ndarray,
                 body_joints: list[float] | np.ndarray) -> dict[str, list[dict[str, Any]]]:
        """Generate collision capsules for both arms + grippers in base_link for ray-capsule depth self-masking."""
        out: dict[str, list[dict[str, Any]]] = {"left": [], "right": []}
        for side in ("left", "right"):
            _, pts = self.fk_side(side, arm_joints, body_joints)
            for i in range(len(pts) - 1):
                a, b = pts[i], pts[i + 1]
                if float(np.linalg.norm(b - a)) > 1e-4:
                    out[side].append({"a": a.tolist(), "b": b.tolist(), "radius_m": 0.045})
        return out

    def solve_ik(
        self,
        side: str,
        target_wrist_mat: np.ndarray,
        arm_joints: list[float] | np.ndarray,
        body_joints: list[float] | np.ndarray,
        *,
        pos_tol_m: float = 0.005,
        rot_tol_rad: float = 0.025,
        restarts: int = 3,
        extra_seeds: list[list[float]] | None = None,
    ) -> tuple[bool, list[float], float, float, str]:
        """Solve 7-DoF IK for ``side`` in base_link frame.

        Returns (ok, full_14_arm_joints, pos_err_m, rot_err_deg, reason).
        """
        q_full = [float(v) for v in arm_joints[:14]]
        offset = 0 if side == "left" else 7
        bounds = self.arm_bounds[side]
        q_seed = [min(hi, max(lo, q_full[offset + i])) for i, (lo, hi) in enumerate(bounds)]
        q_mid = np.array([0.5 * (lo + hi) for lo, hi in bounds], dtype=float)
        q_span = np.array([max(1e-3, hi - lo) for lo, hi in bounds], dtype=float)

        def search(q7_init: list[float]) -> tuple[list[float], np.ndarray]:
            q7 = list(q7_init)
            for _ in range(95):
                trial_full = list(q_full)
                trial_full[offset : offset + 7] = q7
                cur_mat, _ = self.fk_side(side, trial_full, body_joints)
                err = _pose_error_6d(target_wrist_mat, cur_mat)
                if math.hypot(*err[:3]) <= 1e-4 and math.hypot(*err[3:]) <= 1e-3:
                    return q7, err
                cols = []
                for i in range(7):
                    pert = list(q7)
                    eps = 1e-5 if q7[i] + 1e-5 <= bounds[i][1] else -1e-5
                    pert[i] += eps
                    pert_full = list(q_full)
                    pert_full[offset : offset + 7] = pert
                    p_mat, _ = self.fk_side(side, pert_full, body_joints)
                    cols.append((_pose_error_6d(p_mat, cur_mat) / eps))
                j_mat = np.column_stack(cols)  # 6 x 7
                jjt = j_mat @ j_mat.T + 1e-3 * np.eye(6)
                pinv_j = j_mat.T @ np.linalg.solve(jjt, np.eye(6))
                null_proj = np.eye(7) - pinv_j @ j_mat
                grad_center = -0.12 * (np.asarray(q7, dtype=float) - q_mid) / q_span
                dq = pinv_j @ err + null_proj @ grad_center
                # Active-set box projection: if any joint is at its bound and dq pushes it further into
                # the bound, zero its Jacobian column so the remaining free joints resolve the 6D pose.
                clamped = [
                    i for i in range(7)
                    if (q7[i] <= bounds[i][0] + 1e-3 and dq[i] < 0)
                    or (q7[i] >= bounds[i][1] - 1e-3 and dq[i] > 0)
                ]
                if clamped:
                    j_free = j_mat.copy()
                    for ci in clamped:
                        j_free[:, ci] = 0.0
                    jjt_f = j_free @ j_free.T + 1e-3 * np.eye(6)
                    dq = j_free.T @ np.linalg.solve(jjt_f, err)
                step_scale = min(1.0, 0.15 / max(1e-12, float(np.max(np.abs(dq)))))
                best_cost = float(err @ err)
                improved = False
                for _ in range(8):
                    cand = [min(bounds[i][1], max(bounds[i][0], q7[i] + step_scale * float(dq[i]))) for i in range(7)]
                    cand_full = list(q_full)
                    cand_full[offset : offset + 7] = cand
                    c_mat, _ = self.fk_side(side, cand_full, body_joints)
                    c_err = _pose_error_6d(target_wrist_mat, c_mat)
                    if float(c_err @ c_err) < best_cost - 1e-12:
                        q7 = cand
                        improved = True
                        break
                    step_scale *= 0.5
                if not improved:
                    break
            final_full = list(q_full)
            final_full[offset : offset + 7] = q7
            f_mat, _ = self.fk_side(side, final_full, body_joints)
            return q7, _pose_error_6d(target_wrist_mat, f_mat)

        def _is_valid(err_vec: np.ndarray) -> bool:
            return math.hypot(*err_vec[:3]) <= pos_tol_m and math.hypot(*err_vec[3:]) <= rot_tol_rad

        def _joint_margin(q7_cand: list[float]) -> float:
            return min(min(q7_cand[i] - bounds[i][0], bounds[i][1] - q7_cand[i]) for i in range(7))

        def _joint_travel(q7_cand: list[float]) -> float:
            weights = (2.0, 2.0, 1.5, 1.0, 1.2, 1.0, 1.0)
            return sum(w * abs(q7_cand[i] - q_seed[i]) for i, w in enumerate(weights))

        def _score_valid(q7_cand: list[float]) -> float:
            # Prefer staying on the current IK branch (small joint travel from q_seed), with a penalty
            # only when a joint is within 0.08 rad of a hard joint limit.
            margin = _joint_margin(q7_cand)
            limit_pen = 3.0 * max(0.0, 0.08 - margin) / 0.08
            return _joint_travel(q7_cand) + limit_pen

        home_seed = (
            [0.739, -0.717, -1.524, -1.538, 0.278, -0.926, -0.839]
            if side == "left"
            else [-0.739, -0.717, 1.524, -1.538, -0.278, -0.926, 0.839]
        )
        candidate_seeds: list[list[float]] = [q_seed, home_seed]
        if extra_seeds:
            for es in extra_seeds:
                if len(es) >= 14:
                    candidate_seeds.append([min(bounds[i][1], max(bounds[i][0], float(es[offset + i]))) for i in range(7)])
                elif len(es) == 7:
                    candidate_seeds.append([min(bounds[i][1], max(bounds[i][0], float(es[i]))) for i in range(7)])

        best_q7, best_err = search(q_seed)
        # If q_seed already reaches the target with comfortable joint margin (>= 0.06 rad), keep it
        # immediately so consecutive moves stay on the same kinematic branch!
        if not (_is_valid(best_err) and _joint_margin(best_q7) >= 0.06):
            rng = random.Random(0)
            for s in candidate_seeds[1:]:
                cand_q7, cand_err = search(s)
                if _is_valid(cand_err) and (
                    not _is_valid(best_err) or _score_valid(cand_q7) < _score_valid(best_q7) - 0.05
                ):
                    best_q7, best_err = cand_q7, cand_err
                elif not _is_valid(best_err) and float(cand_err @ cand_err) < float(best_err @ best_err):
                    best_q7, best_err = cand_q7, cand_err

            alt_branch = [
                home_seed[0],
                home_seed[1],
                -home_seed[2],
                home_seed[3],
                -home_seed[4],
                home_seed[5],
                -home_seed[6],
            ]
            for r_idx in range(restarts):
                if _is_valid(best_err) and _joint_margin(best_q7) >= 0.08:
                    break
                if r_idx == 0:
                    seed = [min(hi, max(lo, alt_branch[i])) for i, (lo, hi) in enumerate(bounds)]
                elif not _is_valid(best_err):
                    seed = [rng.uniform(lo, hi) for lo, hi in bounds]
                else:
                    seed = [min(hi, max(lo, best_q7[i] + rng.uniform(-0.6, 0.6))) for i, (lo, hi) in enumerate(bounds)]
                cand_q7, cand_err = search(seed)
                if _is_valid(cand_err) and (
                    not _is_valid(best_err) or _score_valid(cand_q7) < _score_valid(best_q7) - 0.05
                ):
                    best_q7, best_err = cand_q7, cand_err
                elif not _is_valid(best_err) and float(cand_err @ cand_err) < float(best_err @ best_err):
                    best_q7, best_err = cand_q7, cand_err

        pos_err = float(math.hypot(*best_err[:3]))
        rot_err_rad = float(math.hypot(*best_err[3:]))
        rot_err_deg = math.degrees(rot_err_rad)
        out_full = list(q_full)
        out_full[offset : offset + 7] = best_q7
        if pos_err <= pos_tol_m and rot_err_rad <= rot_tol_rad:
            return True, out_full, pos_err, rot_err_deg, ""
        saturated = [
            LEFT_JOINTS[i] if side == "left" else RIGHT_JOINTS[i]
            for i, (lo, hi) in enumerate(bounds)
            if min(best_q7[i] - lo, hi - best_q7[i]) <= 1e-3
        ]
        reason = f"IK off by {pos_err * 1000:.1f} mm, {rot_err_deg:.1f} deg"
        if saturated:
            reason += f" (saturated joints: {', '.join(saturated)}; adjust pitch/yaw or turn waist with robot.waist)"
        else:
            reason += " (outside arm reach from current torso pose; choose closer target or turn/pitch waist)"
        return False, out_full, pos_err, rot_err_deg, reason
