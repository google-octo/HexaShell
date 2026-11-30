"""Kinematics, SwiftPicker jaw conversion, reticle detection, and IK rig for AgiBot G2 on Carrefour."""

from __future__ import annotations

import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from ...vision.cameras import Camera
from .. import pose as B
from . import protocol as P

ROOT = Path(__file__).resolve().parents[3]

SWIFTPICKER_OPEN_RAD: float = 0.0      # 94.8 mm pad-to-pad aperture
SWIFTPICKER_CLAMP_RAD: float = -0.42   # ~52-54 mm compliant carton clamp (F <= 12.0 N)
SWIFTPICKER_CLOSED_RAD: float = -0.91  # 5.7 mm full mechanical stop

SWIFTPICKER_MAX_GAP_M: float = 0.0948
SWIFTPICKER_MIN_GAP_M: float = 0.0057

# Exact SO(3) mapping from arm_{l,r}_link7 / site_ee_{l,r} (+x approach, +z horizontal jaw line)
# to HexaShell tool frame (columns: approach=+x, finger_line=+y, +z): det(SITE_TO_TOOL) == +1.0
SITE_TO_TOOL: np.ndarray = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=float,
)
TOOL_TO_SITE: np.ndarray = SITE_TO_TOOL.T

G2_VLA_JOINTS_20D: tuple[str, ...] = (
    "idx21_arm_l_joint1",
    "idx22_arm_l_joint2",
    "idx23_arm_l_joint3",
    "idx24_arm_l_joint4",
    "idx25_arm_l_joint5",
    "idx26_arm_l_joint6",
    "idx27_arm_l_joint7",
    "idx32_gripper_l_outer_joint1",
    "idx61_arm_r_joint1",
    "idx62_arm_r_joint2",
    "idx63_arm_r_joint3",
    "idx64_arm_r_joint4",
    "idx65_arm_r_joint5",
    "idx66_arm_r_joint6",
    "idx67_arm_r_joint7",
    "idx72_gripper_r_outer_joint1",
    "idx01_body_joint1",
    "idx02_body_joint2",
    "idx03_body_joint3",
    "idx05_body_joint5",
)

# Ready flank posture matching sim_twin.g2_ik_solver.build_g2_ready_pose
DEFAULT_READY_Q20: np.ndarray = np.array(
    [
        -1.05, 0.68, 1.55, -1.35, 0.0, 0.0, 0.0, 0.0,
        1.05, -0.68, -1.55, -1.35, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
    ],
    dtype=np.float32,
)


def resolve_bench_dir(bench_dir: Path | str | None = None) -> Path:
    if bench_dir:
        p = Path(bench_dir).resolve()
        if p.is_dir():
            return p
    env_dir = os.environ.get("CARREFOUR_BENCH_DIR")
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir).resolve()
    for cand in (
        ROOT / "physical-ai" / "Carrefour" / "vla-benchmarks",
        ROOT.parent / "physical-ai" / "Carrefour" / "vla-benchmarks",
    ):
        if cand.is_dir():
            return cand.resolve()
    raise FileNotFoundError("Could not locate physical-ai/Carrefour/vla-benchmarks")


def swiftpicker_from_opening(opening: float, *, gentle_clamp: bool = True) -> float:
    """Map HexaShell opening in [0.0 (closed), 1.0 (open)] to SwiftPicker outer joint radians."""
    op = float(np.clip(opening, 0.0, 1.0))
    raw_q = SWIFTPICKER_CLOSED_RAD * (1.0 - op)
    if gentle_clamp and op <= 0.55:
        return float(max(SWIFTPICKER_CLAMP_RAD, raw_q))
    return float(np.clip(raw_q, SWIFTPICKER_CLOSED_RAD, SWIFTPICKER_OPEN_RAD))


def opening_from_swiftpicker(raw_q_rad: float) -> float:
    """Map SwiftPicker outer joint [-0.91, 0.0] rad to HexaShell [0.0 (closed), 1.0 (open)]."""
    q = float(np.clip(raw_q_rad, SWIFTPICKER_CLOSED_RAD, SWIFTPICKER_OPEN_RAD))
    return float(np.clip(1.0 - (q / SWIFTPICKER_CLOSED_RAD), 0.0, 1.0))


def gap_m_from_swiftpicker(raw_q_rad: float) -> float:
    """Pad-to-pad opening in metres from SwiftPicker outer joint radians."""
    op = opening_from_swiftpicker(raw_q_rad)
    return float(SWIFTPICKER_MIN_GAP_M + (SWIFTPICKER_MAX_GAP_M - SWIFTPICKER_MIN_GAP_M) * op)


def estimate_clamp_force_n(
    raw_q_rad: float,
    *,
    holding: bool,
    contact_q_rad: float = -0.35,
) -> float:
    """Estimate tactile parallel-jaw clamp force (N) on a held grocery carton."""
    if not holding:
        return 0.0
    over = max(0.0, float(contact_q_rad) - float(raw_q_rad))
    return round(min(28.0, 8.6 + over * 40.0), 2)


def detect_emerald_reticle_uv(top_rgb: np.ndarray) -> tuple[float, float] | None:
    """Locate overlay_affordance_reticle ([0, 230, 118]) stamped onto top_head (448x448x3)."""
    arr = np.asarray(top_rgb, dtype=np.int16)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return None
    mask = (
        (np.abs(arr[:, :, 0] - 0) <= 12)
        & (np.abs(arr[:, :, 1] - 230) <= 15)
        & (np.abs(arr[:, :, 2] - 118) <= 15)
    )
    ys, xs = np.nonzero(mask)
    if len(xs) < 8:
        return None
    h, w, _ = arr.shape
    return (float(np.mean(xs)) / max(1, w - 1), float(np.mean(ys)) / max(1, h - 1))


def planar_matrix(x: float, y: float, yaw_rad: float) -> np.ndarray:
    """4x4 T_world_base transform for planar AMR base pose (base_x, base_y, base_yaw)."""
    c, s = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
    mat = np.eye(4, dtype=float)
    mat[0, 0], mat[0, 1] = c, -s
    mat[1, 0], mat[1, 1] = s, c
    mat[0, 3], mat[1, 3] = float(x), float(y)
    return mat


def tcp_from_site_base(site_mat_base: np.ndarray) -> tuple[np.ndarray, tuple[float, float, float], np.ndarray]:
    """Convert 4x4 site_ee_{l,r} pose in base_link to (xyz, shown_angles_deg, r_tool)."""
    r_tool = site_mat_base[:3, :3] @ SITE_TO_TOOL
    xyz = site_mat_base[:3, 3].copy()
    return xyz, B.shown_angles(r_tool), r_tool


# -- Pure-NumPy MJCF FK/IK fallback when mujoco is not installed locally ---------------------------
def _rot_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=float)
    n = float(np.linalg.norm(ax))
    if n < 1e-12 or abs(angle) < 1e-12:
        return np.eye(3, dtype=float)
    ax = ax / n
    x, y, z = float(ax[0]), float(ax[1]), float(ax[2])
    c, s = math.cos(float(angle)), math.sin(float(angle))
    v = 1.0 - c
    return np.array(
        [
            [x * x * v + c, x * y * v - z * s, x * z * v + y * s],
            [y * x * v + z * s, y * y * v + c, y * z * v - x * s],
            [z * x * v - y * s, z * y * v + x * s, z * z * v + c],
        ],
        dtype=float,
    )


def _euler_xyz_mat(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    # MuJoCo default euler="xyz" intrinsic: Rx * Ry * Rz
    return mx @ my @ mz


def _quat_wxyz_mat(quat: list[float] | np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=float)
    q = q / max(1e-12, float(np.linalg.norm(q)))
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _elem_static_transform(el: ET.Element) -> np.ndarray:
    t = np.eye(4, dtype=float)
    if "pos" in el.attrib:
        t[:3, 3] = [float(v) for v in el.attrib["pos"].split()]
    if "quat" in el.attrib:
        t[:3, :3] = _quat_wxyz_mat([float(v) for v in el.attrib["quat"].split()])
    elif "euler" in el.attrib:
        ex, ey, ez = [float(v) for v in el.attrib["euler"].split()]
        t[:3, :3] = _euler_xyz_mat(ex, ey, ez)
    elif "xyaxes" in el.attrib:
        vals = [float(v) for v in el.attrib["xyaxes"].split()]
        xv = np.asarray(vals[:3], dtype=float)
        xv /= max(1e-12, float(np.linalg.norm(xv)))
        yv = np.asarray(vals[3:6], dtype=float)
        yv = yv - np.dot(yv, xv) * xv
        yv /= max(1e-12, float(np.linalg.norm(yv)))
        zv = np.cross(xv, yv)
        t[:3, :3] = np.column_stack([xv, yv, zv])
    return t


class _NumpyG2Fallback:
    """Pure-NumPy MJCF kinematic chain parser used when `mujoco` is unavailable locally."""

    def __init__(self, xml_path: Path, image_size: int = 448) -> None:
        self.xml_path = Path(xml_path)
        self.image_size = int(image_size)
        tree = ET.parse(self.xml_path)
        root = tree.getroot()
        wb = root.find("worldbody")
        assert wb is not None
        base_el = wb.find("./body[@name='base_link']")
        assert base_el is not None
        self.base_el = base_el

        self.joint_ranges: dict[str, tuple[float, float]] = {}
        for jel in base_el.iter("joint"):
            jname = jel.attrib.get("name", "")
            if "range" in jel.attrib:
                lo, hi = [float(v) for v in jel.attrib["range"].split()]
                self.joint_ranges[jname] = (lo, hi)
            else:
                self.joint_ranges[jname] = (-3.14159, 3.14159)

        self.lower_limits = np.array([self.joint_ranges[j][0] for j in G2_VLA_JOINTS_20D], dtype=float)
        self.upper_limits = np.array([self.joint_ranges[j][1] for j in G2_VLA_JOINTS_20D], dtype=float)
        self.q_20d = DEFAULT_READY_Q20.astype(float).copy()
        self.head_yaw = 0.0
        self.head_pitch = 0.0
        self.base_pose = (0.0, 0.0, 0.0)

    def _joint_map(self, q_20d: np.ndarray) -> dict[str, float]:
        jm = {name: float(q_20d[i]) for i, name in enumerate(G2_VLA_JOINTS_20D)}
        jm["idx11_head_joint1"] = float(self.head_yaw)
        jm["idx12_head_joint2"] = 0.0
        jm["idx13_head_joint3"] = float(self.head_pitch)
        return jm

    def compute_fk_base(
        self, q_20d: np.ndarray | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, tuple[np.ndarray, float]]]:
        q = self.q_20d if q_20d is None else np.asarray(q_20d, dtype=float)
        jm = self._joint_map(q)
        bodies: dict[str, np.ndarray] = {"base_link": np.eye(4, dtype=float)}
        sites: dict[str, np.ndarray] = {}
        cams: dict[str, tuple[np.ndarray, float]] = {}

        def _walk(body_el: ET.Element, parent_t: np.ndarray) -> None:
            for ch in body_el:
                if ch.tag == "body":
                    bt = parent_t @ _elem_static_transform(ch)
                    for jel in ch.findall("joint"):
                        jname = jel.attrib.get("name", "")
                        jtype = jel.attrib.get("type", "hinge")
                        val = jm.get(jname, 0.0)
                        axis = [float(v) for v in jel.attrib.get("axis", "0 0 1").split()]
                        jpos = [float(v) for v in jel.attrib.get("pos", "0 0 0").split()]
                        jt = np.eye(4, dtype=float)
                        if jtype == "slide":
                            jt[:3, 3] = np.asarray(axis, dtype=float) * val
                        else:
                            rmat = _rot_axis_angle(np.asarray(axis, dtype=float), val)
                            pvec = np.asarray(jpos, dtype=float)
                            jt[:3, :3] = rmat
                            jt[:3, 3] = pvec - rmat @ pvec
                        bt = bt @ jt
                    bname = ch.attrib.get("name", "")
                    if bname:
                        bodies[bname] = bt
                    for sel in ch.findall("site"):
                        sname = sel.attrib.get("name", "")
                        if sname:
                            sites[sname] = bt @ _elem_static_transform(sel)
                    for cel in ch.findall("camera"):
                        cname = cel.attrib.get("name", "")
                        if cname:
                            fovy = float(cel.attrib.get("fovy", "60.0"))
                            cams[cname] = (bt @ _elem_static_transform(cel), fovy)
                    _walk(ch, bt)

        _walk(self.base_el, np.eye(4, dtype=float))
        return bodies, sites, cams


class CarrefourG2Rig:
    """Unified kinematic & IK wrapper supporting MuJoCo (`G2EmbodimentRig`) and pure-NumPy fallback."""

    def __init__(
        self,
        mjcf_path: Path | str | None = None,
        *,
        image_size: int = P.IMAGE_SIZE,
        bench_dir: Path | str | None = None,
        prefer_mujoco: bool = True,
    ) -> None:
        self.bench_dir = resolve_bench_dir(bench_dir)
        self.image_size = int(image_size)
        default_xml = self.bench_dir / "sim_twin" / "mjcf" / "g2_crsB_swiftpicker.xml"
        self.mjcf_path = Path(mjcf_path) if mjcf_path is not None else default_xml

        self._mj = None
        self._mj_rig = None
        self._solve_shelf_ik = None
        self._solve_wb_ik = None
        self._np_rig: _NumpyG2Fallback | None = None

        if prefer_mujoco:
            try:
                import mujoco as _mujoco  # type: ignore

                if str(self.bench_dir) not in sys.path:
                    sys.path.insert(0, str(self.bench_dir))
                from sim_twin.g2_embodiment import G2EmbodimentRig
                from sim_twin.g2_ik_solver import (
                    build_g2_ready_pose,
                    solve_g2_shelf_safe_ik,
                    solve_g2_whole_body_ik,
                )

                self._mj = _mujoco
                self._mj_rig = G2EmbodimentRig(mjcf_path=self.mjcf_path, image_size=self.image_size)
                self._solve_shelf_ik = solve_g2_shelf_safe_ik
                self._solve_wb_ik = solve_g2_whole_body_ik
                self.q_ready = build_g2_ready_pose(self._mj_rig).astype(np.float32)
                self._mj_rig.set_proprio_20d(self.q_ready)
                self.lower_limits = self._mj_rig.joint_spec.lower_limits.copy()
                self.upper_limits = self._mj_rig.joint_spec.upper_limits.copy()
            except Exception:  # noqa: BLE001
                self._mj = None
                self._mj_rig = None

        if self._mj_rig is None:
            self._np_rig = _NumpyG2Fallback(default_xml, image_size=self.image_size)
            self.q_ready = DEFAULT_READY_Q20.copy()
            self.lower_limits = self._np_rig.lower_limits.copy()
            self.upper_limits = self._np_rig.upper_limits.copy()

    @property
    def uses_mujoco(self) -> bool:
        return self._mj_rig is not None

    def close(self) -> None:
        if self._mj_rig is not None:
            self._mj_rig.close()

    def get_proprio_20d(self) -> np.ndarray:
        if self._mj_rig is not None:
            return self._mj_rig.get_proprio_20d()
        assert self._np_rig is not None
        return self._np_rig.q_20d.astype(np.float32).copy()

    def set_proprio_20d(self, q_20d: np.ndarray) -> None:
        q = np.clip(np.asarray(q_20d, dtype=float).reshape(20), self.lower_limits, self.upper_limits)
        if self._mj_rig is not None:
            self._mj_rig.set_proprio_20d(q.astype(np.float32))
        else:
            assert self._np_rig is not None
            self._np_rig.q_20d = q.copy()

    def get_planar_base(self) -> tuple[float, float, float]:
        if self._mj_rig is not None:
            m, d = self._mj_rig.model, self._mj_rig.data
            vals = []
            for jn in ("base_x", "base_y", "base_yaw"):
                jid = self._mj.mj_name2id(m, self._mj.mjtObj.mjOBJ_JOINT, jn)
                vals.append(float(d.qpos[m.jnt_qposadr[jid]]) if jid >= 0 else 0.0)
            return (vals[0], vals[1], vals[2])
        assert self._np_rig is not None
        return self._np_rig.base_pose

    def set_planar_base(self, x: float, y: float, yaw_rad: float) -> None:
        if self._mj_rig is not None:
            self._mj_rig.set_planar_base(float(x), float(y), float(yaw_rad))
        else:
            assert self._np_rig is not None
            self._np_rig.base_pose = (float(x), float(y), float(yaw_rad))

    def get_head_gaze(self) -> tuple[float, float]:
        if self._mj_rig is not None:
            m, d = self._mj_rig.model, self._mj_rig.data
            hy = self._mj.mj_name2id(m, self._mj.mjtObj.mjOBJ_JOINT, "idx11_head_joint1")
            hp = self._mj.mj_name2id(m, self._mj.mjtObj.mjOBJ_JOINT, "idx13_head_joint3")
            return (
                float(d.qpos[m.jnt_qposadr[hy]]) if hy >= 0 else 0.0,
                float(d.qpos[m.jnt_qposadr[hp]]) if hp >= 0 else 0.0,
            )
        assert self._np_rig is not None
        return (self._np_rig.head_yaw, self._np_rig.head_pitch)

    def set_head_gaze(self, yaw_rad: float, pitch_rad: float) -> None:
        yaw = float(np.clip(yaw_rad, -0.781, 0.781))
        pitch = float(np.clip(pitch_rad, -0.5236, 0.5236))
        if self._mj_rig is not None:
            self._mj_rig.set_head_gaze(yaw, pitch)
        else:
            assert self._np_rig is not None
            self._np_rig.head_yaw = yaw
            self._np_rig.head_pitch = pitch

    def base_matrix_world(self) -> np.ndarray:
        bx, by, byaw = self.get_planar_base()
        return planar_matrix(bx, by, byaw)

    def site_pose_base(self, arm: str) -> np.ndarray:
        sname = "site_ee_r" if arm == "right" else "site_ee_l"
        if self._mj_rig is not None:
            m, d = self._mj_rig.model, self._mj_rig.data
            sid = self._mj.mj_name2id(m, self._mj.mjtObj.mjOBJ_SITE, sname)
            t_w = np.eye(4, dtype=float)
            t_w[:3, :3] = d.site_xmat[sid].reshape(3, 3)
            t_w[:3, 3] = d.site_xpos[sid]
            return np.linalg.inv(self.base_matrix_world()) @ t_w
        assert self._np_rig is not None
        _, sites, _ = self._np_rig.compute_fk_base()
        return sites[sname].copy()

    def arm_tcp_base(self, arm: str) -> tuple[np.ndarray, tuple[float, float, float], np.ndarray]:
        return tcp_from_site_base(self.site_pose_base(arm))

    def gripper_gap_m(self, arm: str) -> float:
        if self._mj_rig is not None:
            return float(self._mj_rig.get_gripper_gap_mm(arm)) / 1000.0
        q = self.get_proprio_20d()
        raw_q = float(q[15] if arm == "right" else q[7])
        return gap_m_from_swiftpicker(raw_q)

    def camera_in_base(self, cam: str, width: int = P.IMAGE_SIZE, height: int = P.IMAGE_SIZE) -> Camera:
        mjcf_cam = P.CAMERA_TO_MJCF.get(cam, cam)
        if self._mj_rig is not None:
            m, d = self._mj_rig.model, self._mj_rig.data
            cid = self._mj.mj_name2id(m, self._mj.mjtObj.mjOBJ_CAMERA, mjcf_cam)
            if cid < 0:
                if mjcf_cam == "store_overview_cam":
                    t_w = np.eye(4, dtype=float)
                    xv = np.array([1.0, 0.0, 0.0], dtype=float)
                    yv = np.array([0.0, 0.56, 0.83], dtype=float)
                    yv = yv / np.linalg.norm(yv)
                    zv = np.cross(xv, yv)
                    t_w[:3, :3] = np.column_stack([xv, yv, zv])
                    t_w[:3, 3] = [0.0, -1.55, 2.15]
                    t_base_cam = np.linalg.inv(self.base_matrix_world()) @ t_w
                    focal = 0.5 * float(height) / math.tan(0.5 * math.radians(54.0))
                    return Camera(cam, focal, t_base_cam, width=int(width), height=int(height))
                raise KeyError(f"Unknown MJCF camera {mjcf_cam!r}")
            t_w = np.eye(4, dtype=float)
            t_w[:3, :3] = d.cam_xmat[cid].reshape(3, 3)
            t_w[:3, 3] = d.cam_xpos[cid]
            t_base_cam = np.linalg.inv(self.base_matrix_world()) @ t_w
            fovy = float(m.cam_fovy[cid])
            focal = 0.5 * float(height) / math.tan(0.5 * math.radians(fovy))
            return Camera(cam, focal, t_base_cam, width=int(width), height=int(height))

        assert self._np_rig is not None
        _, _, cams = self._np_rig.compute_fk_base()
        if mjcf_cam in cams:
            t_base_cam, fovy = cams[mjcf_cam]
        else:
            # store_overview_cam fallback in world -> base
            t_w = np.eye(4, dtype=float)
            t_w[:3, 3] = [0.0, -1.55, 2.15]
            t_base_cam = np.linalg.inv(self.base_matrix_world()) @ t_w
            fovy = 54.0
        focal = 0.5 * float(height) / math.tan(0.5 * math.radians(fovy))
        return Camera(cam, focal, t_base_cam, width=int(width), height=int(height))

    def robot_self_mask(self, cam: str, width: int = P.IMAGE_SIZE, height: int = P.IMAGE_SIZE) -> np.ndarray:
        """Approximate 2D robot arm self-mask for RGB-only Mode B views."""
        mask = np.zeros((int(height), int(width)), dtype=bool)
        if cam not in P.CAMERAS:
            return mask
        camera = self.camera_in_base(cam, width=width, height=height)
        for arm in P.ARMS:
            xyz, _, _ = self.arm_tcp_base(arm)
            uv = camera.pixel(xyz)
            if uv is not None:
                px, py = int(round(uv[0])), int(round(uv[1]))
                if 0 <= px < width and 0 <= py < height:
                    r = 22 if cam == "head" else 42
                    y0, y1 = max(0, py - r), min(height, py + r)
                    x0, x1 = max(0, px - r), min(width, px + r)
                    mask[y0:y1, x0:x1] = True
        return mask

    def solve_arm_ik_base(
        self,
        arm: str,
        target_xyz_base: np.ndarray | tuple[float, float, float],
        angles_deg: tuple[float, float, float] | None = None,
        *,
        q_seed_20d: np.ndarray | None = None,
        manual_squat: tuple[float, float] | None = None,
        gripper_q: float | None = None,
    ) -> tuple[bool, np.ndarray, float, str]:
        """Solve collision-aware IK in `base_link`, returning `(ok, q_sol_20d, pos_err_m, reason)`."""
        tgt_b = np.asarray(target_xyz_base, dtype=float).reshape(3)
        q_init = self.get_proprio_20d() if q_seed_20d is None else np.asarray(q_seed_20d, dtype=np.float32).copy()
        g_idx = 15 if arm == "right" else 7
        grip_val = float(q_init[g_idx]) if gripper_q is None else float(gripper_q)

        # Build approach vector in base_link
        if angles_deg is not None:
            pitch_d, yaw_d, _ = (float(v) for v in angles_deg)
            if tgt_b[0] >= 0.42 and abs(pitch_d) <= 18.0:
                fz = -abs(math.sin(math.radians(pitch_d))) if abs(pitch_d) > 0.5 else (-0.14 if tgt_b[2] < 0.40 else -0.05)
                cy = math.cos(math.asin(max(-0.99, min(0.99, fz))))
                app_b = np.array(
                    [cy * math.cos(math.radians(yaw_d)), cy * math.sin(math.radians(yaw_d)), fz],
                    dtype=float,
                )
            else:
                r_des = B.rotation_of(pitch_d, yaw_d, float(angles_deg[2]))
                app_b = r_des[:, 0].copy()
        else:
            fz = -0.14 if tgt_b[2] < 0.40 else -0.05
            app_b = np.array([1.0, 0.0, fz], dtype=float)
            app_b /= float(np.linalg.norm(app_b))

        if self._mj_rig is not None and self._solve_shelf_ik is not None and self._solve_wb_ik is not None:
            saved_q = self._mj_rig.get_proprio_20d()
            t_wb = self.base_matrix_world()
            tgt_w = (t_wb @ np.array([tgt_b[0], tgt_b[1], tgt_b[2], 1.0], dtype=float))[:3]
            app_w = t_wb[:3, :3] @ app_b
            try:
                self._mj_rig.set_proprio_20d(q_init)
                if float(tgt_b[0]) >= 0.36:
                    sq_t = manual_squat[0] if manual_squat is not None else None
                    ln_r = manual_squat[1] if manual_squat is not None else None
                    q_sol, err_m = self._solve_shelf_ik(
                        self._mj_rig,
                        (float(tgt_w[0]), float(tgt_w[1]), float(tgt_w[2])),
                        approach_dir_xyz=(float(app_w[0]), float(app_w[1]), float(app_w[2])),
                        squat_theta=sq_t,
                        lean_rad=ln_r,
                        arm=arm,
                        gripper_q=grip_val,
                        q_seed=q_init,
                    )
                else:
                    q_sol, err_m = self._solve_wb_ik(
                        self._mj_rig,
                        (float(tgt_w[0]), float(tgt_w[1]), float(tgt_w[2])),
                        arm=arm,
                        gripper_q=grip_val,
                    )
                ok = bool(err_m <= 0.035)
                reason = "" if ok else f"IK residual {err_m * 1000.0:.1f} mm exceeds 35 mm reach envelope"
                return ok, q_sol.astype(np.float32), float(err_m), reason
            finally:
                self._mj_rig.set_proprio_20d(saved_q)

        # Pure-NumPy damped least-squares IK fallback
        assert self._np_rig is not None
        q_work = q_init.astype(float).copy()
        q_work[g_idx] = grip_val
        if manual_squat is not None:
            sq_theta, ln_rad = float(manual_squat[0]), float(manual_squat[1])
            q_work[16] = float(np.clip(-abs(sq_theta), self.lower_limits[16], self.upper_limits[16]))
            q_work[17] = float(np.clip(-2.0 * q_work[16] + ln_rad, self.lower_limits[17], self.upper_limits[17]))
            q_work[18] = float(np.clip(q_work[16], self.lower_limits[18], self.upper_limits[18]))
        elif float(tgt_b[2]) < 0.38 and float(tgt_b[0]) >= 0.36:
            q_work[16] = -1.05
            q_work[17] = 2.20
            q_work[18] = -1.05

        arm_slice = list(range(8, 15)) if arm == "right" else list(range(0, 7))
        active_idx = arm_slice + [19]
        sname = "site_ee_r" if arm == "right" else "site_ee_l"
        eps = 1e-4

        for _ in range(90):
            _, sites, _ = self._np_rig.compute_fk_base(q_work)
            st = sites[sname]
            pos_err = tgt_b - st[:3, 3]
            fwd_err = np.cross(st[:3, 0], app_b) * 0.25
            up_err = np.cross(st[:3, 2], np.array([0.0, 1.0, 0.0])) * 0.15
            err6 = np.concatenate([pos_err, fwd_err + up_err])
            if float(np.linalg.norm(pos_err)) < 1.5e-3 and float(np.linalg.norm(err6[3:])) < 2e-2:
                break
            jac = np.zeros((6, len(active_idx)), dtype=float)
            for col, j_i in enumerate(active_idx):
                qp = q_work.copy()
                qp[j_i] += eps
                _, sp, _ = self._np_rig.compute_fk_base(qp)
                stp = sp[sname]
                dp = (stp[:3, 3] - st[:3, 3]) / eps
                dr = (
                    0.5
                    * (
                        np.cross(st[:3, 0], stp[:3, 0])
                        + np.cross(st[:3, 1], stp[:3, 1])
                        + np.cross(st[:3, 2], stp[:3, 2])
                    )
                    / eps
                )
                jac[:, col] = np.concatenate([dp, dr])
            jjt = jac @ jac.T + (0.04 ** 2) * np.eye(6)
            dq = jac.T @ np.linalg.solve(jjt, err6)
            dq = np.clip(dq, -0.18, 0.18)
            for col, j_i in enumerate(active_idx):
                q_work[j_i] = float(np.clip(q_work[j_i] + dq[col], self.lower_limits[j_i], self.upper_limits[j_i]))

        _, sites, _ = self._np_rig.compute_fk_base(q_work)
        final_err = float(np.linalg.norm(tgt_b - sites[sname][:3, 3]))
        ok = bool(final_err <= 0.035)
        reason = "" if ok else f"IK residual {final_err * 1000.0:.1f} mm exceeds 35 mm reach envelope"
        return ok, q_work.astype(np.float32), final_err, reason
