"""The host side of ``robot.*`` for AgiBot G2 (G2_omnipicker) in GenieSim 3.5 / 3.6."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable

import cv2
import numpy as np

from ...errors import Refused
from ...geometry import angle_between
from ...kernel.host import CallFailed, Stop
from ...real.urai.observation import robot_pixels
from ...robot import results as R
from ...vision import overlay
from ...vision.cameras import Camera
from ...vision.rgbd import DepthView, spot
from . import protocol as P
from .rig import (
    G2Kinematics,
    MAX_OPENING_M,
    from_hexashell_opening,
    quat_xyzw_to_mat,
    tcp_from_wrist,
    to_hexashell_opening,
    wrist_from_tcp,
)

PUBLIC = (
    "goto", "gripper", "home", "wait", "waist",
    "find", "measure", "to_world", "to_pixel",
    "task", "state", "image", "look", "camera", "things",
)

ALIASES = {
    "left": "left_wrist",
    "right": "right_wrist",
    "hand_left": "left_wrist",
    "hand_right": "right_wrist",
    "left_hand": "left_wrist",
    "right_hand": "right_wrist",
    "cam_head": "head",
    "cam_left_wrist": "left_wrist",
    "cam_right_wrist": "right_wrist",
}


def check_cam(cam: str) -> str:
    name = ALIASES.get(cam, cam)
    if name not in P.CAMERAS:
        raise Refused(f"camera must be one of {', '.join(P.CAMERAS)}, not {cam!r}")
    return name


def check_arm(arm: str) -> str:
    if arm not in P.ARMS:
        raise Refused(f"arm must be 'left' or 'right', not {arm!r}")
    return arm


def point_of(value: Any) -> np.ndarray:
    """A 3-D point in base_link from a tuple, array, Spot, Thing (.center) or ArmStatus (.at)."""
    if isinstance(value, R.Thing):
        value = value.center
    elif isinstance(value, R.Spot):
        if value.xyz is None:
            raise R.NotFound(f"the Spot has no world point: {value.warning}")
        value = value.xyz
    elif isinstance(value, R.ArmStatus):
        value = value.at
    try:
        p = np.asarray(value, float).reshape(-1)
    except (TypeError, ValueError):
        raise Refused("a world point is three numbers (x, y, z) in metres") from None
    if p.size != 3 or not np.all(np.isfinite(p)):
        raise Refused("a world point is three numbers (x, y, z) in metres")
    return p


def parse_opening(opening: Any) -> float:
    if isinstance(opening, str):
        word = opening.strip().lower()
        if word in ("open", "opened"):
            return 1.0
        if word in ("close", "closed", "shut"):
            return 0.0
        raise Refused(f"gripper opening must be 0..1, 'open' or 'close', not {opening!r}")
    try:
        val = float(opening)
    except (TypeError, ValueError):
        raise Refused(f"gripper opening must be 0..1, 'open' or 'close', not {opening!r}") from None
    if not 0.0 <= val <= 1.0:
        raise Refused(f"gripper opening must be between 0 (closed) and 1 (open), not {val}")
    return val


@dataclass
class WaistMove:
    """Result of ``robot.waist(...)`` on AgiBot G2."""

    reached: bool
    moved: bool
    yaw_deg: float
    pitch_deg: float
    target_yaw_deg: float
    target_pitch_deg: float
    steps: int = 0
    dry_run: bool = False
    why: str = ""
    notes: list[str] = field(default_factory=list)
    steps_left: int | None = None

    @property
    def ok(self) -> bool:
        return self.reached

    def __repr__(self) -> str:
        left = "" if self.steps_left is None else f"  [{self.steps_left} steps left]"
        if self.dry_run:
            head = (
                f"Waist (dry run): {'reachable' if self.reached else 'NOT reachable: ' + self.why}  "
                f"target yaw {self.target_yaw_deg:.1f}° pitch {self.target_pitch_deg:.1f}°"
            )
        elif not self.moved:
            head = f"Waist: NOT executed — {self.why}"
        else:
            head = f"Waist: yaw {self.yaw_deg:.1f}° pitch {self.pitch_deg:.1f}°  {self.steps} steps{left}"
        return "\n".join([head] + [f"  note: {n}" for n in self.notes])

    __str__ = __repr__


def _decode_rgb(entry: dict[str, Any]) -> np.ndarray:
    raw = entry.get("image_data") or b""
    if isinstance(raw, memoryview):
        raw = raw.tobytes()
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        h = int(entry.get("height") or 480)
        w = int(entry.get("width") or 640)
        return np.zeros((h, w, 3), dtype=np.uint8)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _decode_depth(entry: dict[str, Any] | None, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    if not entry or not entry.get("image_data"):
        return np.full((h, w), np.nan, dtype=np.float32)
    raw = entry["image_data"]
    if isinstance(raw, memoryview):
        raw = raw.tobytes()
    dh = int(entry.get("height") or h)
    dw = int(entry.get("width") or w)
    u16 = np.frombuffer(raw, dtype=np.uint16)
    if u16.size != dh * dw:
        return np.full((h, w), np.nan, dtype=np.float32)
    depth_m = u16.reshape(dh, dw).astype(np.float32) * 0.001
    depth_m[depth_m <= 0.001] = np.nan
    if (dh, dw) != (h, w):
        depth_m = cv2.resize(depth_m, (w, h), interpolation=cv2.INTER_NEAREST)
    return depth_m


class GenieSimHost:
    """Host side of ``robot.*`` for AgiBot G2 in GenieSim."""

    def __init__(
        self,
        session,
        first_params: dict[str, Any],
        *,
        scene=None,
        log: Callable[[dict], None] | None = None,
        attach: Callable[[str, np.ndarray, str], None] | None = None,
        on_step: Callable[[int, dict, Any], None] | None = None,
        speed_m_s: float = 0.22,
    ):
        self.session = session
        self.kin = G2Kinematics()
        self.scene = scene
        self.log = log or (lambda event: None)
        self.attach = attach or (lambda kind, img, cap: None)
        self.on_step = on_step or (lambda seq, proprio, action: None)
        self.speed_m_s = float(speed_m_s)
        self.seq = 0
        self.step = 0
        self.step_limit = session.step_limit
        self._views_cache: tuple[int, dict[str, DepthView]] = (-1, {})

        self.arm_joints: list[float] = [0.0] * 14
        self.waist_joints: list[float] = [0.0] * 5
        self.head_joints: list[float] = [0.0] * 3
        self.raw_grippers: list[float] = [-0.785, -0.785]
        self.end_pose: dict[str, Any] = {}
        self.last_params: dict[str, Any] = {}

        self._ingest_observation(first_params, step_delta=0)

        self.start_arm_joints = list(self.arm_joints)
        self.start_waist_joints = list(self.waist_joints)
        self.start_grippers = {
            "left": to_hexashell_opening(self.raw_grippers[0]),
            "right": to_hexashell_opening(self.raw_grippers[1]),
        }
        self.grip_goal = dict(self.start_grippers)
        self.start_tcp: dict[str, dict[str, Any]] = {
            side: self._arm_tcp(side) for side in P.ARMS
        }
        self.asked: dict[str, tuple[float, float, float]] = {
            side: self.start_tcp[side]["angles"] for side in P.ARMS
        }

        if self.scene is not None:
            self.scene.bind(
                self.views,
                hands={
                    side: (lambda s=side: self._arm_tcp(s)["tcp_mat"])
                    for side in P.ARMS
                },
            )
        self.methods = {name: getattr(self, name) for name in PUBLIC}

    # -- state ingestion -------------------------------------------------------------------------
    def _ingest_observation(self, params: dict[str, Any], *, step_delta: int) -> None:
        self.last_params = params
        self.step += int(step_delta)
        states = params.get("states") or {}
        arm = list(states.get("arm_joint_states") or [])
        if len(arm) >= 14:
            self.arm_joints = [float(v) for v in arm[:14]]
        waist = list(states.get("waist_joint_states") or [])
        if waist:
            self.waist_joints = [float(v) for v in waist[:5]] + [0.0] * max(0, 5 - len(waist))
        head = list(states.get("head_joint_states") or [])
        if head:
            self.head_joints = [float(v) for v in head[:3]]
        grip = list(states.get("gripper_states") or [])
        if len(grip) >= 2:
            self.raw_grippers = [float(grip[0]), float(grip[1])]
        self.end_pose = states.get("end_pose") or {}
        self._views_cache = (-1, {})

    def _arm_tcp(self, side: str) -> dict[str, Any]:
        """Return wrist_mat, tcp_xyz, angles, r_tool, tcp_mat in base_link for ``side``."""
        fk = self.kin.tcp_state(side, self.arm_joints, self.waist_joints)
        # Prefer simulator-reported base_link EEF pose when available & finite
        bl = (self.end_pose.get("base_link") or {}).get(f"{side}_arm")
        if isinstance(bl, dict) and bl.get("position") and bl.get("orientation"):
            pos = np.asarray(bl["position"], float)
            quat = np.asarray(bl["orientation"], float)
            if pos.size == 3 and quat.size == 4 and np.all(np.isfinite(pos)) and np.all(np.isfinite(quat)):
                wrist_mat = np.eye(4)
                wrist_mat[:3, :3] = quat_xyzw_to_mat(quat)
                wrist_mat[:3, 3] = pos
                tcp_xyz, angles, r_tool = tcp_from_wrist(wrist_mat)
                fk = {"wrist_mat": wrist_mat, "tcp_xyz": tcp_xyz, "angles": angles, "r_tool": r_tool}
        tcp_mat = np.eye(4)
        tcp_mat[:3, :3] = fk["r_tool"]
        tcp_mat[:3, 3] = fk["tcp_xyz"]
        fk["tcp_mat"] = tcp_mat
        return fk

    def proprio_record(self) -> dict[str, Any]:
        out: dict[str, Any] = {"waist": [round(float(v), 5) for v in self.waist_joints]}
        for i, side in enumerate(P.ARMS):
            tcp = self._arm_tcp(side)
            q7 = self.arm_joints[:7] if side == "left" else self.arm_joints[7:14]
            out[side] = {
                "joints": [round(float(v), 5) for v in q7],
                "tcp_xyz": [round(float(v), 5) for v in tcp["tcp_xyz"]],
                "angles": [round(float(v), 2) for v in tcp["angles"]],
                "gripper": round(to_hexashell_opening(self.raw_grippers[i]), 4),
            }
        return out

    # -- views & cameras -------------------------------------------------------------------------
    def _build_view(self, cam: str) -> DepthView:
        g_cam = P.CAMERA_TO_GENIESIM[cam]
        images = self.last_params.get("images") or {}
        entry = images.get(g_cam) or {}
        rgb = _decode_rgb(entry)
        h, w = rgb.shape[:2]
        depth_entry = images.get(f"{g_cam}_depth")
        depth = _decode_depth(depth_entry, (h, w))
        cal = entry.get("calibration") or {}
        if cal.get("available") and cal.get("optical_to_frame"):
            fx = float(cal.get("fx") or w)
            fy = float(cal.get("fy") or fx)
            cx = float(cal.get("cx") or (w - 1) / 2.0)
            cy = float(cal.get("cy") or (h - 1) / 2.0)
            k = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=float)
            t_world_cam = np.asarray(cal["optical_to_frame"], dtype=float).reshape(4, 4)
            camera = Camera.from_cv(cam, k, t_world_cam, w, h)
            capsules = self.kin.capsules(self.arm_joints, self.waist_joints)
            robot = robot_pixels(depth, k, t_world_cam, capsules)
        else:
            # Fallback camera approximation if calibration is missing (e.g. check-inference synthetic probe)
            k = np.array([[w * 0.7, 0.0, (w - 1) / 2.0], [0.0, w * 0.7, (h - 1) / 2.0], [0.0, 0.0, 1.0]], float)
            t_world_cam = np.eye(4)
            t_world_cam[:3, 3] = [0.15, 0.0, 1.35]
            camera = Camera.from_cv(cam, k, t_world_cam, w, h)
            robot = np.zeros((h, w), dtype=bool)
        snap_id = str(entry.get("snapshot_id") or f"step_{self.step}")
        return DepthView(cam, rgb, depth, camera, robot, step=self.step, frame_id=snap_id)

    def views(self, cams=None) -> dict[str, DepthView]:
        names = list(P.CAMERAS) if cams is None else [check_cam(c) for c in cams]
        if self._views_cache[0] != self.seq:
            self._views_cache = (self.seq, {})
        have = self._views_cache[1]
        for cam in names:
            if cam not in have:
                have[cam] = self._build_view(cam)
        return {c: have[c] for c in names}

    def cached_views(self) -> dict[str, DepthView]:
        return dict(self._views_cache[1]) if self._views_cache[0] == self.seq else {}

    # -- step budget & dispatch ------------------------------------------------------------------
    @property
    def steps_left(self) -> int | None:
        return None if self.step_limit is None else max(0, self.step_limit - self.step)

    @property
    def over(self) -> bool:
        return self.session.over or (self.step_limit is not None and self.step >= self.step_limit)

    def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
        if self.over:
            raise Stop(self.session.over_text())
        if name not in self.methods:
            raise CallFailed("RobotError", f"robot has no '{name}'")
        try:
            return self.methods[name](*args, **kwargs)
        except R.NotFound as exc:
            raise CallFailed("NotFound", str(exc)) from exc
        except Refused as exc:
            raise CallFailed("ValueError", str(exc)) from exc

    # -- simulator chunk execution ---------------------------------------------------------------
    def _send_chunk(
        self,
        *,
        kind: str,
        left_rows: list[list[float]],
        right_rows: list[list[float]],
        grip_rows: list[tuple[float, float]],
        waist_rows: list[list[float]] | None = None,
    ) -> int:
        if self.over:
            raise Stop(self.session.over_text())
        n = len(left_rows)
        if self.steps_left is not None and self.steps_left > 0 and n > self.steps_left:
            n = max(1, self.steps_left)
            left_rows = left_rows[:n]
            right_rows = right_rows[:n]
            grip_rows = grip_rows[:n]
            if waist_rows is not None:
                waist_rows = waist_rows[:n]
        result_inner: dict[str, Any] = {
            "left_arm": {"kind": kind, "base_link": "base_link", "values": [[float(x) for x in r] for r in left_rows]},
            "right_arm": {"kind": kind, "base_link": "base_link", "values": [[float(x) for x in r] for r in right_rows]},
            "left_effector": [[float(g[0])] for g in grip_rows],
            "right_effector": [[float(g[1])] for g in grip_rows],
            "need_depth": True,
            "history": {
                "interval": 1,
                "last_n": 1,
                "resolution": {"head": [32, 32], "hand_left": [32, 32], "hand_right": [32, 32]},
            },
        }
        if waist_rows is not None:
            result_inner["waist"] = {"kind": "JOINT_ABS", "values": [[float(x) for x in r] for r in waist_rows]}
        obs_params = self.session.step_chunk({"result": result_inner}, steps=n)
        self.seq += 1
        self._ingest_observation(obs_params, step_delta=n)
        self.on_step(self.seq, self.proprio_record(), {"kind": kind, "steps": n})
        return n

    def _hold_step(self, n: int = 1) -> int:
        left_q = self.arm_joints[:7]
        right_q = self.arm_joints[7:14]
        g_pair = (self.raw_grippers[0], self.raw_grippers[1])
        return self._send_chunk(
            kind="JOINT_ABS",
            left_rows=[left_q] * n,
            right_rows=[right_q] * n,
            grip_rows=[g_pair] * n,
            waist_rows=[self.waist_joints] * n,
        )

    # -- motion primitives -----------------------------------------------------------------------
    def holding(self, arm: str) -> bool | None:
        idx = 0 if arm == "left" else 1
        opening = to_hexashell_opening(self.raw_grippers[idx])
        goal = self.grip_goal[arm]
        if opening <= goal + 0.03:
            return False
        return None if opening >= 0.94 else True

    def goto(
        self,
        arm: str,
        xyz=None,
        *,
        by=None,
        pitch=None,
        yaw=None,
        roll=None,
        grip=None,
        path: str = "auto",
        dry_run: bool = False,
        contact: bool = False,
        gentle: bool = False,
        speed: float | None = None,
    ) -> R.Move:
        if arm == "both":
            return self._goto_both(
                xyz,
                by=by,
                pitch=pitch,
                yaw=yaw,
                roll=roll,
                grip=grip,
                path=path,
                dry_run=dry_run,
                contact=contact,
                gentle=gentle,
                speed=speed,
            )
        arm = check_arm(arm)
        if path not in ("auto", "line", "swing"):
            raise Refused("path must be 'auto', 'line' or 'swing'")
        cur = self._arm_tcp(arm)
        start_xyz = cur["tcp_xyz"].copy()
        start_angles = cur["angles"]
        target = start_xyz.copy() if xyz is None else point_of(xyz)
        if by is not None:
            target = target + point_of(by)
        req_angles = (pitch, yaw, roll)
        angles_list = [
            old if new is None else float(new)
            for old, new in zip(self.asked[arm], req_angles)
        ]
        if pitch is not None and roll is None and float(pitch) >= 85.0:
            angles_list[2] = 0.0
        angles = (angles_list[0], angles_list[1], angles_list[2])
        goal_grip = None if grip is None else parse_opening(grip)

        target_wrist_mat, target_wrist_xyzquat = wrist_from_tcp(target, *angles)
        ok_ik, sol_joints, ik_pos_err, ik_rot_err, reason = self.kin.solve_ik(
            arm, target_wrist_mat, self.arm_joints, self.waist_joints, extra_seeds=[self.start_arm_joints]
        )
        # Symmetric parallel gripper half-turn fallback for near-vertical poses (pitch >= 80°):
        # turning the fingers 180° about the approach axis gives the exact same pinch axis while
        # unwrapping wrist joint 7 by pi radians when one branch hits its ±90° joint limit.
        if not ok_ik and abs(angles[0]) >= 80.0:
            flip_angles = (angles[0], angles[1], (angles[2] + 180.0) % 360.0)
            flip_mat, flip_xyzquat = wrist_from_tcp(target, *flip_angles)
            ok_flip, sol_flip, pe_flip, re_flip, _ = self.kin.solve_ik(
                arm, flip_mat, self.arm_joints, self.waist_joints, extra_seeds=[self.start_arm_joints]
            )
            if ok_flip:
                ok_ik, sol_joints, ik_pos_err, ik_rot_err, reason = ok_flip, sol_flip, pe_flip, re_flip, ""
                angles = flip_angles
                target_wrist_mat, target_wrist_xyzquat = flip_mat, flip_xyzquat

        dist_m = float(np.linalg.norm(target - start_xyz))
        rot_deg = float(angle_between(cur["wrist_mat"][:3, :3], target_wrist_mat[:3, :3]) * 180.0 / math.pi)
        spd = min(self.speed_m_s, 0.10) if gentle else (float(speed) if speed is not None else self.speed_m_s)
        spd = max(0.02, min(0.40, spd))
        max_dq = (
            float(np.max(np.abs(np.asarray(sol_joints, dtype=float) - np.asarray(self.arm_joints, dtype=float))))
            if ok_ik
            else 0.0
        )
        steps_est = max(8, min(90, int(math.ceil(max(dist_m / spd, rot_deg / 90.0, max_dq / 1.5) / P.DT_S))))

        if not ok_ik:
            move = R.Move(
                arm=arm,
                reached=False,
                moved=False,
                target=tuple(round(float(v), 4) for v in target),
                target_angles=tuple(round(float(v), 1) for v in angles),
                at=tuple(round(float(v), 4) for v in start_xyz),
                angles=tuple(round(float(v), 1) for v in start_angles),
                steps=0,
                path=path,
                dry_run=bool(dry_run),
                notes=[reason],
                steps_left=self.steps_left,
            )
            if not dry_run:
                raise CallFailed("NotExecuted", str(move))
            return move

        if dry_run:
            return R.Move(
                arm=arm,
                reached=True,
                moved=False,
                target=tuple(round(float(v), 4) for v in target),
                target_angles=tuple(round(float(v), 1) for v in angles),
                at=tuple(round(float(v), 4) for v in start_xyz),
                angles=tuple(round(float(v), 1) for v in start_angles),
                steps=steps_est,
                path="swing" if path == "swing" else "line",
                dry_run=True,
                steps_left=self.steps_left,
            )

        if goal_grip is not None:
            self.grip_goal[arm] = goal_grip
        # Always maintain the active grip_goal on both arms during every arm motion so a closed
        # gripper continues applying full clamping torque while lifting/carrying an object.
        raw_l = from_hexashell_opening(self.grip_goal["left"])
        raw_r = from_hexashell_opening(self.grip_goal["right"])
        grip_rows = [(raw_l, raw_r)] * steps_est

        if path == "swing":
            # Interpolate in 7-DoF joint space
            q_start = np.asarray(self.arm_joints, dtype=float)
            q_end = np.asarray(sol_joints, dtype=float)
            left_rows, right_rows = [], []
            for i in range(1, steps_est + 1):
                alpha = i / steps_est
                s = 0.5 * (1.0 - math.cos(math.pi * alpha))
                q_t = (1.0 - s) * q_start + s * q_end
                left_rows.append(q_t[:7].tolist())
                right_rows.append(q_t[7:14].tolist())
            used_steps = self._send_chunk(
                kind="JOINT_ABS",
                left_rows=left_rows,
                right_rows=right_rows,
                grip_rows=grip_rows,
                waist_rows=[self.waist_joints] * steps_est,
            )
            used_path = "swing"
        else:
            # Interpolate in Cartesian TCP space and solve 7-DoF IK along the path; if an intermediate
            # Cartesian waypoint crosses a wrist limit, smoothly blend in 7-DoF joint space to sol_joints
            # (never fall back to EEF_ABS, which runs a single unseeded IK step inside GenieSim).
            q_run = list(self.arm_joints)
            use_joint = True
            joint_left, joint_right = [], []
            for i in range(1, steps_est + 1):
                alpha = i / steps_est
                s = 0.5 * (1.0 - math.cos(math.pi * alpha))
                pt = (1.0 - s) * start_xyz + s * target
                ang = tuple(
                    start_angles[j] + s * (((angles[j] - start_angles[j] + 180.0) % 360.0) - 180.0)
                    for j in range(3)
                )
                w_mat, _ = wrist_from_tcp(pt, *ang)
                step_ok, q_next, _, _, _ = self.kin.solve_ik(
                    arm, w_mat, q_run, self.waist_joints, pos_tol_m=0.015, rot_tol_rad=0.08, restarts=0,
                )
                if step_ok and max(abs(q_next[j] - q_run[j]) for j in range(14)) <= 0.16:
                    q_run = q_next
                    joint_left.append(q_run[:7])
                    joint_right.append(q_run[7:14])
                else:
                    use_joint = False
                    break
            if use_joint and len(joint_left) == steps_est:
                used_steps = self._send_chunk(
                    kind="JOINT_ABS",
                    left_rows=joint_left,
                    right_rows=joint_right,
                    grip_rows=grip_rows,
                    waist_rows=[self.waist_joints] * steps_est,
                )
                used_path = "line"
            else:
                q_start = np.asarray(self.arm_joints, dtype=float)
                q_end = np.asarray(sol_joints, dtype=float)
                left_rows, right_rows = [], []
                for i in range(1, steps_est + 1):
                    alpha = i / steps_est
                    s = 0.5 * (1.0 - math.cos(math.pi * alpha))
                    q_t = (1.0 - s) * q_start + s * q_end
                    left_rows.append(q_t[:7].tolist())
                    right_rows.append(q_t[7:14].tolist())
                used_steps = self._send_chunk(
                    kind="JOINT_ABS",
                    left_rows=left_rows,
                    right_rows=right_rows,
                    grip_rows=grip_rows,
                    waist_rows=[self.waist_joints] * steps_est,
                )
                used_path = "swing"

        self.asked[arm] = angles
        after = self._arm_tcp(arm)
        err_mm = float(np.linalg.norm(after["tcp_xyz"] - target) * 1000.0)
        err_deg = float(angle_between(after["r_tool"], target_wrist_mat[:3, :3] @ np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])) * 180.0 / math.pi)
        blocked = err_mm > 25.0 and not contact
        reached = err_mm <= 20.0
        notes = []
        if contact:
            notes.append("contact=True: resistance expected")
        return R.Move(
            arm=arm,
            reached=reached,
            moved=True,
            target=tuple(round(float(v), 4) for v in target),
            target_angles=tuple(round(float(v), 1) for v in angles),
            at=tuple(round(float(v), 4) for v in after["tcp_xyz"]),
            angles=tuple(round(float(v), 1) for v in after["angles"]),
            err_mm=round(err_mm, 1),
            err_deg=round(err_deg, 1),
            steps=used_steps,
            path=used_path,
            blocked=blocked,
            notes=notes,
            steps_left=self.steps_left,
        )

    def _goto_both(
        self,
        xyz=None,
        *,
        by=None,
        pitch=None,
        yaw=None,
        roll=None,
        grip=None,
        path: str = "auto",
        dry_run: bool = False,
        contact: bool = False,
        gentle: bool = False,
        speed: float | None = None,
    ) -> R.Move:
        """Move both arms simultaneously in a single synchronized chunk (e.g. bimanual pot transport)."""
        cur_l, cur_r = self._arm_tcp("left"), self._arm_tcp("right")
        start_l, start_r = cur_l["tcp_xyz"].copy(), cur_r["tcp_xyz"].copy()
        if xyz is None:
            target_l, target_r = start_l.copy(), start_r.copy()
        elif isinstance(xyz, dict) and "left" in xyz and "right" in xyz:
            target_l, target_r = point_of(xyz["left"]), point_of(xyz["right"])
        elif (
            isinstance(xyz, (list, tuple))
            and len(xyz) == 2
            and isinstance(xyz[0], (list, tuple, np.ndarray))
            and len(xyz[0]) == 3
        ):
            target_l, target_r = point_of(xyz[0]), point_of(xyz[1])
        else:
            raise Refused("goto('both', ...): pass by=(dx, dy, dz) or xyz={'left': (x,y,z), 'right': (x,y,z)}")
        if by is not None:
            delta = point_of(by)
            target_l = target_l + delta
            target_r = target_r + delta

        def _resolve_angles(side: str):
            old_p, old_y, old_r = self.asked[side]
            p = old_p if pitch is None else (float(pitch[side]) if isinstance(pitch, dict) else float(pitch))
            y = old_y if yaw is None else (float(yaw[side]) if isinstance(yaw, dict) else float(yaw))
            r = old_r if roll is None else (float(roll[side]) if isinstance(roll, dict) else float(roll))
            if pitch is not None and roll is None and p >= 85.0:
                r = 0.0
            return (p, y, r)

        ang_l, ang_r = _resolve_angles("left"), _resolve_angles("right")
        w_mat_l, _ = wrist_from_tcp(target_l, *ang_l)
        w_mat_r, _ = wrist_from_tcp(target_r, *ang_r)
        ok_l, sol_l, _, _, reason_l = self.kin.solve_ik(
            "left", w_mat_l, self.arm_joints, self.waist_joints, extra_seeds=[self.start_arm_joints]
        )
        if not ok_l and abs(ang_l[0]) >= 80.0:
            fl_ang = (ang_l[0], ang_l[1], (ang_l[2] + 180.0) % 360.0)
            fl_mat, _ = wrist_from_tcp(target_l, *fl_ang)
            ok_fl, sol_fl, _, _, _ = self.kin.solve_ik(
                "left", fl_mat, self.arm_joints, self.waist_joints, extra_seeds=[self.start_arm_joints]
            )
            if ok_fl:
                ok_l, sol_l, ang_l = ok_fl, sol_fl, fl_ang
        ok_r, sol_r, _, _, reason_r = self.kin.solve_ik(
            "right", w_mat_r, self.arm_joints, self.waist_joints, extra_seeds=[self.start_arm_joints]
        )
        if not ok_r and abs(ang_r[0]) >= 80.0:
            fr_ang = (ang_r[0], ang_r[1], (ang_r[2] + 180.0) % 360.0)
            fr_mat, _ = wrist_from_tcp(target_r, *fr_ang)
            ok_fr, sol_fr, _, _, _ = self.kin.solve_ik(
                "right", fr_mat, self.arm_joints, self.waist_joints, extra_seeds=[self.start_arm_joints]
            )
            if ok_fr:
                ok_r, sol_r, ang_r = ok_fr, sol_fr, fr_ang

        dist_m = max(float(np.linalg.norm(target_l - start_l)), float(np.linalg.norm(target_r - start_r)))
        spd = min(self.speed_m_s, 0.10) if gentle else (float(speed) if speed is not None else self.speed_m_s)
        spd = max(0.02, min(0.40, spd))
        q_goal = list(sol_l[:7]) + list(sol_r[7:14])
        max_dq = (
            float(np.max(np.abs(np.asarray(q_goal, dtype=float) - np.asarray(self.arm_joints, dtype=float))))
            if (ok_l and ok_r)
            else 0.0
        )
        steps_est = max(10, min(90, int(math.ceil(max(dist_m / spd, max_dq / 1.5) / P.DT_S))))

        if not (ok_l and ok_r):
            reasons = [f"left: {reason_l}" if not ok_l else "", f"right: {reason_r}" if not ok_r else ""]
            move = R.Move(
                arm="both",
                reached=False,
                moved=False,
                target=tuple(round(float(v), 4) for v in 0.5 * (target_l + target_r)),
                target_angles=tuple(round(float(v), 1) for v in ang_l),
                at=tuple(round(float(v), 4) for v in 0.5 * (start_l + start_r)),
                angles=tuple(round(float(v), 1) for v in cur_l["angles"]),
                steps=0,
                path=path,
                dry_run=bool(dry_run),
                notes=[r for r in reasons if r],
                steps_left=self.steps_left,
            )
            if not dry_run:
                raise CallFailed("NotExecuted", str(move))
            return move

        if dry_run:
            return R.Move(
                arm="both",
                reached=True,
                moved=False,
                target=tuple(round(float(v), 4) for v in 0.5 * (target_l + target_r)),
                target_angles=tuple(round(float(v), 1) for v in ang_l),
                at=tuple(round(float(v), 4) for v in 0.5 * (start_l + start_r)),
                angles=tuple(round(float(v), 1) for v in cur_l["angles"]),
                steps=steps_est,
                path="line",
                dry_run=True,
                steps_left=self.steps_left,
            )

        if grip is not None:
            g_val = parse_opening(grip)
            self.grip_goal["left"] = g_val
            self.grip_goal["right"] = g_val
        raw_l = from_hexashell_opening(self.grip_goal["left"])
        raw_r = from_hexashell_opening(self.grip_goal["right"])
        grip_rows = [(raw_l, raw_r)] * steps_est

        q_start = np.asarray(self.arm_joints, dtype=float)
        q_end = np.asarray(q_goal, dtype=float)
        left_rows, right_rows = [], []
        for i in range(1, steps_est + 1):
            s = 0.5 * (1.0 - math.cos(math.pi * (i / steps_est)))
            q_t = (1.0 - s) * q_start + s * q_end
            left_rows.append(q_t[:7].tolist())
            right_rows.append(q_t[7:14].tolist())
        used_steps = self._send_chunk(
            kind="JOINT_ABS",
            left_rows=left_rows,
            right_rows=right_rows,
            grip_rows=grip_rows,
            waist_rows=[self.waist_joints] * steps_est,
        )
        self.asked["left"] = ang_l
        self.asked["right"] = ang_r
        after_l, after_r = self._arm_tcp("left"), self._arm_tcp("right")
        err_mm = max(
            float(np.linalg.norm(after_l["tcp_xyz"] - target_l) * 1000.0),
            float(np.linalg.norm(after_r["tcp_xyz"] - target_r) * 1000.0),
        )
        return R.Move(
            arm="both",
            reached=err_mm <= 20.0,
            moved=True,
            target=tuple(round(float(v), 4) for v in 0.5 * (target_l + target_r)),
            target_angles=tuple(round(float(v), 1) for v in ang_l),
            at=tuple(round(float(v), 4) for v in 0.5 * (after_l["tcp_xyz"] + after_r["tcp_xyz"])),
            angles=tuple(round(float(v), 1) for v in after_l["angles"]),
            err_mm=round(err_mm, 1),
            err_deg=0.0,
            steps=used_steps,
            path="swing",
            blocked=(err_mm > 25.0 and not contact),
            notes=[f"left at {tuple(round(float(v), 3) for v in after_l['tcp_xyz'])}, right at {tuple(round(float(v), 3) for v in after_r['tcp_xyz'])}"],
            steps_left=self.steps_left,
        )

    def gripper(self, arm: str, opening: Any) -> R.Grip:
        if arm == "both":
            goal = parse_opening(opening)
            self.grip_goal["left"] = goal
            self.grip_goal["right"] = goal
            raw_target = from_hexashell_opening(goal)
            left_q = self.arm_joints[:7]
            right_q = self.arm_joints[7:14]
            n = 15
            used = self._send_chunk(
                kind="JOINT_ABS",
                left_rows=[left_q] * n,
                right_rows=[right_q] * n,
                grip_rows=[(raw_target, raw_target)] * n,
                waist_rows=[self.waist_joints] * n,
            )
            open_l = to_hexashell_opening(self.raw_grippers[0])
            open_r = to_hexashell_opening(self.raw_grippers[1])
            avg_open = 0.5 * (open_l + open_r)
            hold = bool(self.holding("left") and self.holding("right"))
            return R.Grip(
                arm="both",
                opening=round(avg_open, 3),
                width_m=round(avg_open * MAX_OPENING_M, 4),
                holding=hold,
                steps=used,
                goal=goal,
                steps_left=self.steps_left,
            )
        arm = check_arm(arm)
        goal = parse_opening(opening)
        self.grip_goal[arm] = goal
        raw_target = from_hexashell_opening(goal)
        raw_l = raw_target if arm == "left" else self.raw_grippers[0]
        raw_r = raw_target if arm == "right" else self.raw_grippers[1]
        left_q = self.arm_joints[:7]
        right_q = self.arm_joints[7:14]
        n = 15
        used = self._send_chunk(
            kind="JOINT_ABS",
            left_rows=[left_q] * n,
            right_rows=[right_q] * n,
            grip_rows=[(raw_l, raw_r)] * n,
            waist_rows=[self.waist_joints] * n,
        )
        idx = 0 if arm == "left" else 1
        actual_open = to_hexashell_opening(self.raw_grippers[idx])
        width_m = actual_open * MAX_OPENING_M
        hold = self.holding(arm)
        if self.scene is not None:
            tcp_mat = self._arm_tcp(arm)["tcp_mat"]
            if goal <= 0.05 and hold:
                self.scene.grasped(tcp_mat, hand=arm)
            elif goal >= 0.5:
                self.scene.released(tcp_mat, hand=arm)
        return R.Grip(
            arm=arm,
            opening=round(actual_open, 3),
            width_m=round(width_m, 4),
            holding=hold,
            steps=used,
            goal=goal,
            steps_left=self.steps_left,
        )

    def home(self, arm: str = "both") -> R.Homing:
        if arm not in ("left", "right", "both"):
            raise Refused("home: arm must be 'left', 'right' or 'both'")
        arms = list(P.ARMS) if arm == "both" else [arm]
        q_start = np.asarray(self.arm_joints, dtype=float)
        q_goal = q_start.copy()
        for a in arms:
            sl = slice(0, 7) if a == "left" else slice(7, 14)
            q_goal[sl] = self.start_arm_joints[sl]
        max_diff = float(np.max(np.abs(q_goal - q_start)))
        n = max(10, min(60, int(math.ceil(max_diff / 0.04))))
        left_rows, right_rows = [], []
        for i in range(1, n + 1):
            s = 0.5 * (1.0 - math.cos(math.pi * i / n))
            qt = (1.0 - s) * q_start + s * q_goal
            left_rows.append(qt[:7].tolist())
            right_rows.append(qt[7:14].tolist())
        used = self._send_chunk(
            kind="JOINT_ABS",
            left_rows=left_rows,
            right_rows=right_rows,
            grip_rows=[(self.raw_grippers[0], self.raw_grippers[1])] * n,
            waist_rows=[self.waist_joints] * n,
        )
        offsets = {}
        for a in arms:
            cur = self._arm_tcp(a)
            st = self.start_tcp[a]
            d_mm = float(np.linalg.norm(cur["tcp_xyz"] - st["tcp_xyz"]) * 1000.0)
            t_deg = float(angle_between(cur["r_tool"], st["r_tool"]) * 180.0 / math.pi)
            offsets[a] = (round(d_mm, 1), round(t_deg, 1))
            self.asked[a] = cur["angles"]
        return R.Homing(arms=offsets, steps=used, steps_left=self.steps_left)

    def wait(self, n: int) -> R.Waited:
        try:
            steps = int(n)
        except (TypeError, ValueError):
            raise Refused("wait(n): n must be a whole number of steps, 1..300") from None
        if not 1 <= steps <= 300 or steps != n:
            raise Refused("wait(n): n must be a whole number of steps, 1..300")
        used = self._hold_step(steps)
        return R.Waited(steps=used, steps_left=self.steps_left, step_s=P.DT_S)

    def waist(self, *, yaw_deg: float | None = None, pitch_deg: float | None = None, dry_run: bool = False) -> WaistMove:
        """Adjust G2 torso waist yaw (idx05_body_joint5, deg) and/or pitch (idx04_body_joint4, deg)."""
        cur_pitch = math.degrees(self.waist_joints[3])
        cur_yaw = math.degrees(self.waist_joints[4])
        t_pitch = cur_pitch if pitch_deg is None else float(pitch_deg)
        t_yaw = cur_yaw if yaw_deg is None else float(yaw_deg)
        lo_p, hi_p = [math.degrees(v) for v in self.kin.body_bounds[3]]
        lo_y, hi_y = [math.degrees(v) for v in self.kin.body_bounds[4]]
        if not (lo_p <= t_pitch <= hi_p and lo_y <= t_yaw <= hi_y):
            why = f"waist limits are yaw [{lo_y:.0f}°, {hi_y:.0f}°], pitch [{lo_p:.0f}°, {hi_p:.0f}°]"
            res = WaistMove(False, False, round(cur_yaw, 1), round(cur_pitch, 1), round(t_yaw, 1), round(t_pitch, 1),
                            dry_run=bool(dry_run), why=why, steps_left=self.steps_left)
            if not dry_run:
                raise CallFailed("NotExecuted", str(res))
            return res
        diff_deg = max(abs(t_yaw - cur_yaw), abs(t_pitch - cur_pitch))
        n = max(8, min(45, int(math.ceil(diff_deg / 1.5))))
        if dry_run:
            return WaistMove(True, False, round(cur_yaw, 1), round(cur_pitch, 1), round(t_yaw, 1), round(t_pitch, 1),
                             steps=n, dry_run=True, steps_left=self.steps_left)
        w_start = np.asarray(self.waist_joints, dtype=float)
        w_goal = w_start.copy()
        w_goal[3] = math.radians(t_pitch)
        w_goal[4] = math.radians(t_yaw)
        w_rows = []
        for i in range(1, n + 1):
            s = 0.5 * (1.0 - math.cos(math.pi * i / n))
            w_rows.append(((1.0 - s) * w_start + s * w_goal).tolist())
        left_q = self.arm_joints[:7]
        right_q = self.arm_joints[7:14]
        used = self._send_chunk(
            kind="JOINT_ABS",
            left_rows=[left_q] * n,
            right_rows=[right_q] * n,
            grip_rows=[(self.raw_grippers[0], self.raw_grippers[1])] * n,
            waist_rows=w_rows,
        )
        new_pitch = math.degrees(self.waist_joints[3])
        new_yaw = math.degrees(self.waist_joints[4])
        reached = abs(new_yaw - t_yaw) <= 3.0 and abs(new_pitch - t_pitch) <= 3.0
        return WaistMove(reached, True, round(new_yaw, 1), round(new_pitch, 1), round(t_yaw, 1), round(t_pitch, 1),
                         steps=used, steps_left=self.steps_left)

    # -- perception ------------------------------------------------------------------------------
    def _need_scene(self):
        if self.scene is None:
            raise Refused("find and measure are not available in this run (no SAM3 service); to_world and look work")
        return self.scene

    def find(self, cam: str = "head", text=None, *, at=None, points=None, labels=None, box=None):
        return self._need_scene().find(check_cam(cam), text, at=at, points=points, labels=labels, box=box)

    def measure(self, target, *, cams="auto"):
        return self._need_scene().measure(target, cams=cams)

    def things(self):
        if self.scene is None:
            return R.ThingList()
        return R.ThingList(self.scene.things())

    def to_world(self, cam: str, xy, *, z=None, pair=None) -> R.Spot:
        cam = check_cam(cam)
        need = [cam] if pair is None else [cam, check_cam(pair[0])]
        return spot(self.views(need), cam, xy, z=z, pair=pair, check_cam=check_cam)

    def to_pixel(self, xyz, cam: str = "head") -> tuple[float, float] | None:
        cam = check_cam(cam)
        px = self.views([cam])[cam].camera.pixel(point_of(xyz))
        return None if px is None else (round(px[0], 1), round(px[1], 1))

    # -- reading & look --------------------------------------------------------------------------
    def task(self) -> R.TaskInfo:
        start_dict = {
            side: (
                tuple(round(float(v), 4) for v in self.start_tcp[side]["tcp_xyz"]),
                tuple(round(float(v), 1) for v in self.start_tcp[side]["angles"]),
            )
            for side in P.ARMS
        }
        return R.TaskInfo(
            instruction=self.session.instruction or "",
            step=self.step,
            step_limit=self.step_limit,
            start=start_dict,
            task_name=self.session.task,
        )

    def state(self) -> R.Status:
        arms = {}
        for i, side in enumerate(P.ARMS):
            cur = self._arm_tcp(side)
            st = self.start_tcp[side]
            q7 = self.arm_joints[:7] if side == "left" else self.arm_joints[7:14]
            arms[side] = R.ArmStatus(
                arm=side,
                at=tuple(round(float(v), 4) for v in cur["tcp_xyz"]),
                angles=tuple(round(float(v), 1) for v in cur["angles"]),
                gripper=round(to_hexashell_opening(self.raw_grippers[i]), 3),
                goal=round(self.grip_goal[side], 3),
                holding=self.holding(side),
                joints=tuple(round(float(v), 4) for v in q7),
                home_dist_m=round(float(np.linalg.norm(cur["tcp_xyz"] - st["tcp_xyz"])), 4),
                home_turn_deg=round(float(angle_between(cur["r_tool"], st["r_tool"]) * 180.0 / math.pi), 1),
            )
        return R.Status(step=self.step, step_limit=self.step_limit, arms=arms)

    def image(self, cam: str = "head") -> np.ndarray:
        cam = check_cam(cam)
        return self.views([cam])[cam].image.copy()

    def camera(self, cam: str = "head") -> R.CameraInfo:
        cam = check_cam(cam)
        return self.views([cam])[cam].camera.info()

    def look(
        self,
        cams="head",
        *,
        grid: bool = False,
        marks=None,
        masks=None,
        crop=None,
        zoom=None,
        tile: bool = False,
        note: str | None = None,
        fresh: bool = False,
    ) -> R.Picture:
        if fresh and self.step > 0:
            self._hold_step(1)
        names = list(P.CAMERAS) if cams in ("all", None) else [cams] if isinstance(cams, str) else list(cams)
        names = [check_cam(c) for c in names]
        if not names:
            raise Refused("look: name at least one camera")
        if crop is not None and len(names) > 1:
            raise Refused("look: crop applies to one camera at a time")
        # If the model passed Mask/Thing objects inside marks=, move them into masks=
        if marks is not None:
            clean_marks, extra_masks = [], []
            for m in (marks if isinstance(marks, (list, tuple)) else [marks]):
                if isinstance(m, (R.Mask, R.Thing)) or (
                    isinstance(m, (list, tuple)) and m and isinstance(m[0], (R.Mask, R.Thing))
                ):
                    extra_masks.append(m)
                elif isinstance(m, R.Spot):
                    clean_marks.append((m.px[0], m.px[1], m.source))
                elif (
                    isinstance(m, (list, tuple))
                    and len(m) >= 2
                    and isinstance(m[0], str)
                    and m[0] != "world"
                    and (isinstance(m[1], R.Spot) or (isinstance(m[1], (list, tuple)) and len(m[1]) == 3))
                ):
                    clean_marks.append(("world", m[1], m[0]))
                else:
                    clean_marks.append(m)
            marks = clean_marks or None
            if extra_masks:
                masks = extra_masks if masks is None else [masks, *extra_masks]
        views = self.views(names)
        rendered, notes = [], []
        for cam in names:
            camera = views[cam].camera
            img, more = overlay.render(
                views[cam].image,
                cam=cam,
                grid=bool(grid),
                marks=marks,
                outlines=self._outlines(masks, cam),
                crop=crop,
                zoom=zoom,
                project=lambda p, c=camera: c.pixel(point_of(p)),
            )
            rendered.append((cam, img))
            notes += more
        extras = [w for w, on in (("grid", grid), ("marks", marks), ("outlines", masks), ("crop", crop)) if on]
        what = ", ".join(c for c, _ in rendered) + (f" ({', '.join(extras)})" if extras else "")
        caption = f"look: {what}" + (f" — {note}" if note else "")
        if tile and len(rendered) > 1:
            self.attach("look", overlay.side_by_side([im for _, im in rendered]), caption + " (side by side)")
        else:
            for cam, img in rendered:
                self.attach(
                    "look",
                    img,
                    f"look: {cam}" + (f" ({', '.join(extras)})" if extras else "") + (f" — {note}" if note else ""),
                )
        return R.Picture(
            cams=[c for c, _ in rendered],
            what=what + (", side by side" if tile and len(rendered) > 1 else ""),
            notes=notes,
        )

    def _outlines(self, masks, cam: str) -> list[tuple[np.ndarray, str]]:
        if masks is None:
            return []
        out = []
        for item in R.mask_items(masks):
            if isinstance(item, R.Mask):
                if item.cam == cam:
                    out.append((item.pixels, f"#{item.id} {item.label}"))
            elif isinstance(item, R.Thing):
                m = item.masks.get(cam)
                if m is not None:
                    out.append((m.pixels, f"T{item.id} {item.label}"))
            else:
                raise Refused("look(masks=...): give supplied Masks, Things or a Thing's .masks")
        return out
