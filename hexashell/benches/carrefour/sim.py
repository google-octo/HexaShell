"""MuJoCo 3.2+ digital-twin simulator for Carrefour Dry-Grocery (PGC Sec) Mode A episodes."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from ...errors import Refused
from . import protocol as P
from .rig import (
    estimate_clamp_force_n,
    opening_from_swiftpicker,
    planar_matrix,
    resolve_bench_dir,
    tcp_from_site_base,
)


@dataclass
class _SimGraspWeld:
    sku_id: str
    arm: str
    home_tier: int
    init_xyz: np.ndarray
    rel_pos: np.ndarray
    rel_rot: np.ndarray
    grasp_j7: float
    clamp_force_n: float
    cleared_bay: bool = False


class CarrefourSim:
    """Closed-loop MuJoCo G2 + 5-SKU retail shelf simulator with RGB-D, contacts, welds, and 30 Hz video."""

    def __init__(
        self,
        *,
        task: str,
        seed: int,
        split: str = "train",
        size: int = P.IMAGE_SIZE,
        record_dir: str | Path | None = None,
    ) -> None:
        self.task, self.task_meta = P.resolve_task(task)
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be int, not {seed!r}")
        self.seed = int(seed)
        self.split = str(split or "train")
        P.assert_split_allowed(self.split, self.seed)
        self.size = int(size)
        self.horizon = int(self.task_meta["step_limit"])
        self.record_dir = Path(record_dir) if record_dir else None
        self._tmp_scene_dir: tempfile.TemporaryDirectory[str] | None = None

        bench_dir = resolve_bench_dir()
        if str(bench_dir) not in sys.path:
            sys.path.insert(0, str(bench_dir))

        import mujoco
        from sim_twin.carrefour_benchmark_scene import (
            BENCHMARK_SKUS,
            compose_carrefour_5sku_benchmark_xml,
        )
        from sim_twin.g2_embodiment import G2EmbodimentRig
        from sim_twin.g2_ik_solver import build_g2_ready_pose

        self._mj = mujoco
        self._benchmark_skus = BENCHMARK_SKUS

        if self.record_dir is not None:
            scene_dir = self.record_dir / "sim_scene"
            scene_dir.mkdir(parents=True, exist_ok=True)
        else:
            self._tmp_scene_dir = tempfile.TemporaryDirectory(prefix=f"carrefour_s{self.seed}_")
            scene_dir = Path(self._tmp_scene_dir.name)

        scene_xml = compose_carrefour_5sku_benchmark_xml(
            output_xml=scene_dir / f"carrefour_5sku_s{self.seed}.xml",
            seed=self.seed,
        )
        self.rig = G2EmbodimentRig(mjcf_path=scene_xml, image_size=self.size)
        self.model = self.rig.model
        self.data = self.rig.data
        self.q_ready = build_g2_ready_pose(self.rig).astype(np.float32)

        self._rgb_renderer = mujoco.Renderer(self.model, height=self.size, width=self.size)
        self._ov_renderer = mujoco.Renderer(self.model, height=444, width=906)

        self.robot_geoms = self._collect_robot_geoms()
        self._video_writers: dict[str, Any] = {}
        self._telemetry_fh: Any = None
        if self.record_dir is not None:
            self._init_video_recorder(self.record_dir / "sim_video")

        # Episode state & ability tracking
        self.steps = 0
        self.success = False
        self.visited_aisles: list[str] = []
        self._welds: dict[str, _SimGraspWeld | None] = {"left": None, "right": None}
        self._had_open: dict[str, bool] = {"left": True, "right": True}
        self.tote_items: list[tuple[str, str, float]] = []
        self.placed_bags: dict[str, str] = {}
        self.scanned_skus: set[str] = set()
        self.compliant_skus: set[str] = set()
        self.local_search_ok = False
        self.oos_recovery_ok = False
        self.distractor_rejected = False
        self.false_distractor_pick = False
        self.monotonic_aisle_order = True
        self.used_zsquat = False
        self.shelf_collisions = 0
        self.crush_faults = 0
        self.brain_faults = 0
        self.vla_faults = 0
        self.clamp_forces_n: list[float] = []
        self.last_tool_name = "reset"
        self.last_phase = "STANDBY_READY"
        self.trace_tail: list[str] = []
        self._in_collision_prev = False

        # Set task initial pose, ready arms, and neck gaze
        bx, by, byaw = self.task_meta["start_pose"]
        gyaw, gpitch = self.task_meta["start_gaze"]
        self.rig.set_planar_base(float(bx), float(by), float(byaw))
        self.rig.set_proprio_20d(self.q_ready)
        self.rig.set_head_gaze(float(gyaw), float(gpitch))
        if abs(bx) > 0.01 or abs(by) > 0.05:
            start_aisle = "Aisle_10" if math.cos(byaw) > 0 else "Aisle_11"
            self.visited_aisles.append(start_aisle)

        self.facts: dict[str, Any] = {
            "task": self.task,
            "seed": self.seed,
            "split": self.split,
            "instruction": self.task_meta["instruction"],
            "horizon": self.horizon,
            "start_pose": list(self.task_meta["start_pose"]),
            "start_gaze": list(self.task_meta["start_gaze"]),
            "q_ready": self.q_ready.tolist(),
        }
        self._record_video_frame()

    def _collect_robot_geoms(self) -> np.ndarray:
        """All geoms attached to base_link EXCEPT order_tote_fixture / bag_{1,2}_wall."""
        mj = self._mj
        m = self.model
        base_bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "base_link")
        tote_bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "order_tote_fixture")

        def _is_descendant(bid: int, target_anc: int) -> bool:
            cur = int(bid)
            while cur > 0:
                if cur == target_anc:
                    return True
                cur = int(m.body_parentid[cur])
            return False

        geoms: list[int] = []
        for gid in range(int(m.ngeom)):
            gname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname in ("bag_1_wall", "bag_2_wall") or "tote" in gname:
                continue
            bid = int(m.geom_bodyid[gid])
            if tote_bid >= 0 and _is_descendant(bid, tote_bid):
                continue
            if base_bid >= 0 and _is_descendant(bid, base_bid):
                geoms.append(gid)
        return np.asarray(geoms, dtype=np.int32)

    def _init_video_recorder(self, vid_dir: Path) -> None:
        import cv2

        vid_dir.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        specs = {
            "head": (self.size, self.size),
            "left_wrist": (self.size, self.size),
            "right_wrist": (self.size, self.size),
            "overview": (906, 444),
        }
        for cname, (w, h) in specs.items():
            self._video_writers[cname] = cv2.VideoWriter(str(vid_dir / f"{cname}.mp4"), fourcc, 30.0, (w, h))
        self._telemetry_fh = (vid_dir / "sim_telemetry.jsonl").open("w", encoding="utf-8")

    def close(self) -> None:
        for wr in self._video_writers.values():
            try:
                wr.release()
            except Exception:  # noqa: BLE001
                pass
        self._video_writers.clear()
        if self._telemetry_fh is not None:
            try:
                self._telemetry_fh.close()
            except Exception:  # noqa: BLE001
                pass
            self._telemetry_fh = None
        for r in (self._rgb_renderer, self._ov_renderer):
            try:
                r.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            self.rig.close()
        except Exception:  # noqa: BLE001
            pass
        if self._tmp_scene_dir is not None:
            self._tmp_scene_dir.cleanup()
            self._tmp_scene_dir = None

    # -- Transforms & state -----------------------------------------------------------------------
    def get_planar_base(self) -> tuple[float, float, float]:
        mj = self._mj
        m, d = self.model, self.data
        vals = []
        for jn in ("base_x", "base_y", "base_yaw"):
            jid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, jn)
            vals.append(float(d.qpos[m.jnt_qposadr[jid]]) if jid >= 0 else 0.0)
        return (vals[0], vals[1], vals[2])

    def get_head_gaze(self) -> tuple[float, float]:
        mj = self._mj
        m, d = self.model, self.data
        hy = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "idx11_head_joint1")
        hp = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "idx13_head_joint3")
        return (
            float(d.qpos[m.jnt_qposadr[hy]]) if hy >= 0 else 0.0,
            float(d.qpos[m.jnt_qposadr[hp]]) if hp >= 0 else 0.0,
        )

    def base_matrix_world(self) -> np.ndarray:
        bx, by, byaw = self.get_planar_base()
        return planar_matrix(bx, by, byaw)

    def _arm_state_base(self, arm: str) -> dict[str, Any]:
        mj = self._mj
        sname = "site_ee_r" if arm == "right" else "site_ee_l"
        sid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_SITE, sname)
        t_w = np.eye(4, dtype=float)
        t_w[:3, :3] = self.data.site_xmat[sid].reshape(3, 3)
        t_w[:3, 3] = self.data.site_xpos[sid]
        t_b = np.linalg.inv(self.base_matrix_world()) @ t_w
        xyz, angles, _ = tcp_from_site_base(t_b)
        q = self.rig.get_proprio_20d()
        g_idx = 15 if arm == "right" else 7
        j_slice = q[8:15] if arm == "right" else q[0:7]
        weld = self._welds[arm]
        return {
            "at": [float(v) for v in xyz],
            "angles": [float(v) for v in angles],
            "raw_grip_q": float(q[g_idx]),
            "opening": opening_from_swiftpicker(float(q[g_idx])),
            "gap_m": float(self.rig.get_gripper_gap_mm(arm)) / 1000.0,
            "holding": weld is not None,
            "held_sku": weld.sku_id if weld is not None else None,
            "clamp_force_n": weld.clamp_force_n if weld is not None else 0.0,
            "joints": [float(v) for v in j_slice],
        }

    # -- Observation & video ----------------------------------------------------------------------
    def _render_rgb(self, cam: str) -> np.ndarray:
        mj = self._mj
        mjcf_cam = P.CAMERA_TO_MJCF[cam]
        cid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_CAMERA, mjcf_cam)
        if cam == "overview":
            self._ov_renderer.update_scene(self.data, camera=cid)
            return self._ov_renderer.render().copy()
        self._rgb_renderer.update_scene(self.data, camera=cid)
        return self._rgb_renderer.render().copy()

    def observe(
        self,
        cams: list[str] | tuple[str, ...] | None = None,
        *,
        robot_mask: bool = True,
        include_overview: bool = True,
    ) -> dict[str, Any]:
        mj = self._mj
        req_cams = list(cams) if cams is not None else list(P.CAMERAS)
        t_bw = np.linalg.inv(self.base_matrix_world())
        out_cams: dict[str, Any] = {}

        for cam in req_cams:
            if cam == "overview":
                rgb = self._render_rgb("overview")
                cid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_CAMERA, P.CAMERA_TO_MJCF["overview"])
                t_wc = np.eye(4, dtype=float)
                t_wc[:3, :3] = self.data.cam_xmat[cid].reshape(3, 3)
                t_wc[:3, 3] = self.data.cam_xpos[cid]
                t_bc = t_bw @ t_wc
                focal = 0.5 * 444.0 / math.tan(0.5 * math.radians(float(self.model.cam_fovy[cid])))
                out_cams[cam] = {
                    "rgb": rgb,
                    "camera": {"pose": t_bc.tolist(), "focal": focal, "width": 906, "height": 444},
                }
                continue

            mjcf_cam = P.CAMERA_TO_MJCF[cam]
            cid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_CAMERA, mjcf_cam)
            self._rgb_renderer.update_scene(self.data, camera=cid)
            rgb = self._rgb_renderer.render().copy()

            self._rgb_renderer.enable_depth_rendering()
            self._rgb_renderer.update_scene(self.data, camera=cid)
            depth = self._rgb_renderer.render().copy().astype(np.float32)
            self._rgb_renderer.disable_depth_rendering()
            bad = ~np.isfinite(depth) | (depth <= 0.01) | (depth > 8.0)
            depth[bad] = np.nan

            if robot_mask:
                self._rgb_renderer.enable_segmentation_rendering()
                self._rgb_renderer.update_scene(self.data, camera=cid)
                seg = self._rgb_renderer.render().copy()
                self._rgb_renderer.disable_segmentation_rendering()
                is_geom = seg[..., 1] == int(mj.mjtObj.mjOBJ_GEOM)
                rmask = is_geom & np.isin(seg[..., 0], self.robot_geoms)
            else:
                rmask = np.zeros((self.size, self.size), dtype=bool)

            t_wc = np.eye(4, dtype=float)
            t_wc[:3, :3] = self.data.cam_xmat[cid].reshape(3, 3)
            t_wc[:3, 3] = self.data.cam_xpos[cid]
            t_bc = t_bw @ t_wc
            fovy = float(self.model.cam_fovy[cid])
            focal = 0.5 * float(self.size) / math.tan(0.5 * math.radians(fovy))
            out_cams[cam] = {
                "rgb": rgb,
                "depth": depth,
                "robot_mask": rmask,
                "camera": {
                    "pose": t_bc.tolist(),
                    "focal": focal,
                    "width": self.size,
                    "height": self.size,
                },
            }

        if include_overview and "overview" not in out_cams:
            rgb_ov = self._render_rgb("overview")
            cid_ov = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_CAMERA, P.CAMERA_TO_MJCF["overview"])
            t_wc_ov = np.eye(4, dtype=float)
            t_wc_ov[:3, :3] = self.data.cam_xmat[cid_ov].reshape(3, 3)
            t_wc_ov[:3, 3] = self.data.cam_xpos[cid_ov]
            t_bc_ov = t_bw @ t_wc_ov
            focal_ov = 0.5 * 444.0 / math.tan(0.5 * math.radians(float(self.model.cam_fovy[cid_ov])))
            out_cams["overview"] = {
                "rgb": rgb_ov,
                "camera": {"pose": t_bc_ov.tolist(), "focal": focal_ov, "width": 906, "height": 444},
            }

        return {
            "step": self.steps,
            "horizon": self.horizon,
            "q_20d": self.rig.get_proprio_20d().tolist(),
            "base_pose": list(self.get_planar_base()),
            "head_gaze": list(self.get_head_gaze()),
            "arms": {"left": self._arm_state_base("left"), "right": self._arm_state_base("right")},
            "cams": out_cams,
        }

    def _record_video_frame(self) -> None:
        if not self._video_writers:
            return
        import cv2

        for cname, wr in self._video_writers.items():
            rgb = self._render_rgb(cname)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            wr.write(bgr)
            if (self.steps % 3) == 0 and self.record_dir is not None:
                vid_dir = self.record_dir / "sim_video"
                tmp_p = vid_dir / f".live_{cname}.jpg"
                dst_p = vid_dir / f"live_{cname}.jpg"
                try:
                    cv2.imwrite(str(tmp_p), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                    os.replace(tmp_p, dst_p)
                except OSError:
                    pass

        if self._telemetry_fh is not None:
            weld_r = self._welds["right"]
            bag1_cnt = sum(1 for v in self.placed_bags.values() if v == "Bag 1")
            bag2_cnt = sum(1 for v in self.placed_bags.values() if v == "Bag 2")
            rec = {
                "step": self.steps,
                "jaw_gap_mm": round(float(self.rig.get_gripper_gap_mm("right")), 2),
                "clamp_force_n": round(weld_r.clamp_force_n if weld_r else 0.0, 2),
                "weld_active": weld_r is not None,
                "sku_id": weld_r.sku_id if weld_r else "",
                "bag1_count": bag1_cnt,
                "bag2_count": bag2_cnt,
                "tool": self.last_tool_name,
                "phase": self.last_phase,
                "reject_mode": bool(self.distractor_rejected),
                "shelf_collisions": self.shelf_collisions,
                "brain_faults": self.brain_faults,
                "vla_faults": self.vla_faults,
                "trace_tail": self.trace_tail[-5:],
            }
            self._telemetry_fh.write(json.dumps(rec) + "\n")
            self._telemetry_fh.flush()

    # -- Contact, weld & drop physics -------------------------------------------------------------
    def _sync_settled_tote_items(self) -> None:
        mj = self._mj
        for sku_id, site_name, z_off in self.tote_items:
            sid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_SITE, site_name)
            jid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_JOINT, f"fj_{sku_id}")
            if sid >= 0 and jid >= 0:
                p = self.data.site_xpos[sid]
                adr = self.model.jnt_qposadr[jid]
                self.data.qpos[adr : adr + 3] = [float(p[0]), float(p[1]), float(p[2]) + z_off]
                self.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
        mj.mj_forward(self.model, self.data)

    def _apply_weld(self, weld: _SimGraspWeld) -> None:
        mj = self._mj
        bname = "arm_r_link7" if weld.arm == "right" else "arm_l_link7"
        bid_h = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, bname)
        jid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_JOINT, f"fj_{weld.sku_id}")
        if bid_h < 0 or jid < 0:
            return
        p_h = self.data.xpos[bid_h]
        r_h = self.data.xmat[bid_h].reshape(3, 3)
        p_w = p_h + r_h @ weld.rel_pos
        r_w = r_h @ weld.rel_rot
        quat = np.zeros(4, dtype=np.float64)
        mj.mju_mat2Quat(quat, r_w.reshape(9))
        adr = self.model.jnt_qposadr[jid]
        self.data.qpos[adr : adr + 3] = p_w
        self.data.qpos[adr + 3 : adr + 7] = quat
        mj.mj_forward(self.model, self.data)

    def _check_shelf_collision_step(self) -> bool:
        """Detect real robot/held-SKU collisions while filtering resting SKU-on-home-tier support overlap."""
        mj = self._mj
        m, d = self.model, self.data
        active_welds = {w.sku_id: w for w in self._welds.values() if w is not None}

        # 1. MuJoCo contact buffer (robot <-> shelf/upright, or held SKU <-> upright / non-home tier)
        for ci in range(int(d.ncon)):
            con = d.contact[ci]
            if float(con.dist) > -0.001:
                continue
            g1 = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, int(con.geom1)) or ""
            g2 = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, int(con.geom2)) or ""
            for ga, gb in ((g1, g2), (g2, g1)):
                if not ga.startswith(("aisle10_", "aisle11_")):
                    continue
                if gb.startswith("gripper_") or gb == "m_base_link":
                    return True
                if gb.startswith("geom_"):
                    sku_key = gb[len("geom_") :]
                    weld = active_welds.get(sku_key)
                    if weld is not None:
                        if "upright" in ga:
                            return True
                        if "_tier_" in ga and not ga.endswith(f"_tier_{weld.home_tier}"):
                            return True

        # 2. Geometric overhang & upright check for contype=0 arm links inside shelf bays
        tier_zs = (0.169, 0.529, 0.889, 1.249)
        for bname in ("arm_r_link4", "arm_l_link4"):
            bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, bname)
            if bid >= 0:
                p = d.xpos[bid]
                if abs(float(p[0])) >= 0.688 and 0.05 <= float(p[1]) <= 2.05:
                    return True
        for bname in (
            "arm_r_link5",
            "arm_r_link6",
            "arm_r_link7",
            "gripper_r_camera_link",
            "arm_l_link5",
            "arm_l_link6",
            "arm_l_link7",
            "gripper_l_camera_link",
        ):
            bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, bname)
            if bid < 0:
                continue
            px, py, pz = float(d.xpos[bid][0]), float(d.xpos[bid][1]), float(d.xpos[bid][2])
            if abs(px) > 0.688 and 0.10 <= py <= 2.00:
                for zt in tier_zs:
                    if abs(pz - zt) < 0.020:
                        return True
            for sx in (1.0, -1.0):
                if abs(px - sx * 0.71) < 0.027 and abs(py - 1.48) < 0.027 and pz < 1.40:
                    return True

        # 3. Un-lifted horizontal shelf drag while still inside shelf bay (|x| >= 0.62 m)
        for weld in active_welds.values():
            bid_s = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, weld.sku_id)
            if bid_s >= 0:
                ps = d.xpos[bid_s]
                if abs(float(ps[0])) < 0.62:
                    weld.cleared_bay = True
                if (
                    not weld.cleared_bay
                    and abs(float(ps[0])) >= 0.62
                    and abs(float(ps[0]) - float(weld.init_xyz[0])) > 0.055
                    and (float(ps[2]) - float(weld.init_xyz[2])) < 0.015
                ):
                    return True
        return False

    def _try_latch_or_release_grasp(self, arm: str, q_t: np.ndarray, raw_grip_target: float) -> None:
        mj = self._mj
        side = "r" if arm == "right" else "l"
        g_idx = 15 if arm == "right" else 7
        j7_idx = 14 if arm == "right" else 6
        b_hand = f"arm_{side}_link7"
        gap_mm = float(self.rig.get_gripper_gap_mm(arm))
        if gap_mm >= 66.0:
            self._had_open[arm] = True

        weld = self._welds[arm]
        if weld is not None:
            if float(q_t[g_idx]) > -0.20 or gap_mm >= 74.0:
                # Detach and check tote bag drop
                bid_s = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, weld.sku_id)
                drop_xyz = self.data.xpos[bid_s].copy() if bid_s >= 0 else np.zeros(3)
                best_bag: str | None = None
                best_site: str | None = None
                best_dist = 1e9
                for bag_name, site_name in (
                    ("Bag 1", "site_bag_1"),
                    ("Bag 2", "site_bag_2"),
                    ("single_bin", "site_single_bin"),
                ):
                    sid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_SITE, site_name)
                    if sid < 0:
                        continue
                    s_xyz = self.data.site_xpos[sid]
                    xy_d = float(np.linalg.norm(drop_xyz[:2] - s_xyz[:2]))
                    if xy_d <= 0.15 and 0.28 <= float(drop_xyz[2]) <= 0.90 and xy_d < best_dist:
                        best_dist = xy_d
                        best_bag = bag_name
                        best_site = site_name
                if best_bag is not None and best_site is not None:
                    z_off = 0.03 + 0.08 * sum(1 for _, st, _ in self.tote_items if st == best_site)
                    self.tote_items.append((weld.sku_id, best_site, z_off))
                    self.placed_bags[weld.sku_id] = best_bag
                    self._sync_settled_tote_items()
                self._welds[arm] = None
                self._had_open[arm] = gap_mm >= 66.0
            else:
                self._apply_weld(weld)
                bid_s = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, weld.sku_id)
                if bid_s >= 0 and abs(float(self.data.xpos[bid_s][0])) <= 0.64:
                    if abs(float(q_t[j7_idx]) - weld.grasp_j7) >= 0.75:
                        self.scanned_skus.add(weld.sku_id)
            return

        if not self._had_open[arm] or float(q_t[g_idx]) > -0.28 or gap_mm > 72.0:
            return

        gl = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, f"gripper_{side}_left_pad_col")
        gr = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, f"gripper_{side}_right_pad_col")
        bid_h = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, b_hand)
        if gl < 0 or gr < 0 or bid_h < 0:
            return

        pad_mid = 0.5 * (self.data.geom_xpos[gl] + self.data.geom_xpos[gr])
        settled_ids = {s for s, _, _ in self.tote_items}

        for sku_id, spec in self._benchmark_skus.items():
            if not spec.in_stock or sku_id in settled_ids:
                continue
            bid_s = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, sku_id)
            if bid_s < 0:
                continue
            p_s = self.data.xpos[bid_s].copy()
            r_s = self.data.xmat[bid_s].reshape(3, 3).copy()
            p_loc = r_s.T @ (pad_mid - p_s)
            hx, hy, hz = spec.half_size_xyz
            if (
                abs(float(p_loc[0])) <= hx + 0.032
                and abs(float(p_loc[1])) <= hy + 0.028
                and abs(float(p_loc[2])) <= hz + 0.028
            ):
                force_n = estimate_clamp_force_n(raw_grip_target, holding=True)
                self.clamp_forces_n.append(force_n)
                if force_n > 12.0:
                    self.crush_faults += 1
                    self.vla_faults += 1
                if sku_id == "SKU_WHEAT_FLOUR_1KG":
                    self.false_distractor_pick = True
                    self.distractor_rejected = False
                    self.brain_faults += 1
                p_h = self.data.xpos[bid_h].copy()
                r_h = self.data.xmat[bid_h].reshape(3, 3).copy()
                self._welds[arm] = _SimGraspWeld(
                    sku_id=sku_id,
                    arm=arm,
                    home_tier=int(spec.tier),
                    init_xyz=p_s.copy(),
                    rel_pos=r_h.T @ (p_s - p_h),
                    rel_rot=r_h.T @ r_s,
                    grasp_j7=float(q_t[j7_idx]),
                    clamp_force_n=force_n,
                )
                break

    def step_chunk_20d(
        self,
        q_rows: list[list[float]] | np.ndarray,
        *,
        grip_raw_targets: list[list[float]] | None = None,
        label: str = "step_chunk",
    ) -> dict[str, Any]:
        arr = np.asarray(q_rows, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != 20:
            raise Refused(f"Expected [N, 20] joint trajectory, got {arr.shape}")

        self.last_tool_name = label or "goto"
        self.last_phase = label.upper()[:28]
        steps_taken = 0
        chunk_collisions = 0

        for idx, q_t in enumerate(arr):
            if self.steps >= self.horizon or self.success:
                break
            self.rig.set_proprio_20d(q_t)
            if float(q_t[16]) <= -0.35:
                self.used_zsquat = True
            self._sync_settled_tote_items()

            if grip_raw_targets is not None and idx < len(grip_raw_targets):
                raw_l, raw_r = float(grip_raw_targets[idx][0]), float(grip_raw_targets[idx][1])
            else:
                raw_l, raw_r = float(q_t[7]), float(q_t[15])

            self._try_latch_or_release_grasp("left", q_t, raw_l)
            self._try_latch_or_release_grasp("right", q_t, raw_r)

            in_col = self._check_shelf_collision_step()
            if in_col and not self._in_collision_prev:
                self.shelf_collisions += 1
                self.vla_faults += 1
                chunk_collisions += 1
            self._in_collision_prev = in_col

            self.steps += 1
            steps_taken += 1
            self._evaluate_task_success()
            self._record_video_frame()

        return {
            "steps_taken": steps_taken,
            "chunk_collisions": chunk_collisions,
            "holding_right": self._welds["right"] is not None,
            "holding_left": self._welds["left"] is not None,
            "placed_bags": dict(self.placed_bags),
        }

    # -- Retail tool actions ----------------------------------------------------------------------
    def _hold_steps(self, n: int, *, tool_name: str, phase: str) -> None:
        self.last_tool_name = tool_name
        self.last_phase = phase
        q_cur = self.rig.get_proprio_20d()
        for _ in range(max(1, int(n))):
            if self.steps >= self.horizon or self.success:
                break
            self.rig.set_proprio_20d(q_cur)
            self._sync_settled_tote_items()
            for arm in P.ARMS:
                if self._welds[arm] is not None:
                    self._apply_weld(self._welds[arm])
            self.steps += 1
            self._evaluate_task_success()
            self._record_video_frame()

    def tool_action(self, action: str, **kwargs: Any) -> dict[str, Any]:
        if action == "mission_info":
            mission_id = str(kwargs.get("mission_id") or f"mission_{self.seed:03d}")
            multi_order = bool(kwargs.get("multi_order", True))
            items = []
            target_skus = list(self.task_meta["target_skus"])
            if self.task_meta.get("distractor_sku"):
                target_skus_with_context = target_skus
            else:
                target_skus_with_context = target_skus
            for sku_id in target_skus_with_context:
                cat = P.ORDER_CATALOG[sku_id]
                entry = {
                    "sku_id": cat["sku_id"],
                    "label_title": cat["label_title"],
                    "label_sub": cat["label_sub"],
                    "expected_weight_g": cat["expected_weight_g"],
                    "ean": cat["ean"],
                    "ddm": cat["ddm"],
                    "aisle": cat["aisle"],
                    "tier": cat["tier"],
                    "waypoint_id": cat["waypoint_id"],
                    "bag": self.task_meta.get("target_bags", {}).get(sku_id, cat["bag"]),
                    "order_id": cat["order_id"],
                    "substitute_sku": cat["substitute_sku"],
                }
                if cat["substitute_sku"]:
                    sub_cat = P.ORDER_CATALOG[cat["substitute_sku"]]
                    entry["substitute_info"] = {
                        "sku_id": sub_cat["sku_id"],
                        "label_title": sub_cat["label_title"],
                        "expected_weight_g": sub_cat["expected_weight_g"],
                        "waypoint_id": sub_cat["waypoint_id"],
                        "tier": sub_cat["tier"],
                        "bag": self.task_meta.get("target_bags", {}).get(sub_cat["sku_id"], sub_cat["bag"]),
                    }
                items.append(entry)
            self.trace_tail.append(f"[OK] mission_info('{mission_id}') -> {len(items)} order line(s)")
            return {
                "mission_id": mission_id,
                "mode": "multi_order" if multi_order else "single_order",
                "containers": ["Bag 1", "Bag 2"] if multi_order else ["single_bin"],
                "items": items,
                "visited_aisles": list(self.visited_aisles),
                "waypoints": {k: {"standoff_xy": [v[0], v[1]], "heading_deg": round(math.degrees(v[2]), 1)} for k, v in P.WAYPOINTS.items()},
            }

        if action == "navigate":
            wp_id = kwargs.get("waypoint_id")
            sku_id = kwargs.get("sku_id")
            standoff_xy = kwargs.get("standoff_xy")
            heading_deg = kwargs.get("heading_deg")
            dry_run = bool(kwargs.get("dry_run", False))

            if sku_id and not wp_id and sku_id in P.ORDER_CATALOG:
                wp_id = P.ORDER_CATALOG[sku_id]["waypoint_id"]
            if wp_id and wp_id in P.WAYPOINTS:
                tx, ty, tyaw = P.WAYPOINTS[wp_id]
                aisle = wp_id.split(":")[0]
            elif standoff_xy is not None:
                tx, ty = float(standoff_xy[0]), float(standoff_xy[1])
                tyaw = math.radians(float(heading_deg)) if heading_deg is not None else self.get_planar_base()[2]
                aisle = str(wp_id).split(":")[0] if wp_id else ("Aisle_10" if math.cos(tyaw) > 0 else "Aisle_11")
                wp_id = wp_id or f"{aisle}:custom"
            else:
                raise Refused(f"Unknown waypoint_id={wp_id!r}; choose from {sorted(P.WAYPOINTS)} or pass standoff_xy")

            repeated = (
                len(self.visited_aisles) > 0
                and aisle != self.visited_aisles[-1]
                and aisle in self.visited_aisles
            )
            if repeated:
                self.monotonic_aisle_order = False
                self.brain_faults += 1
                self.trace_tail.append(f"[BRAIN FAULT] non-monotonic revisit to {aisle}")
                raise ValueError(f"Non-monotonic aisle revisit detected on {aisle} (visited={self.visited_aisles})")

            if dry_run:
                return {"ok": True, "dry_run": True, "waypoint_id": wp_id, "aisle": aisle}

            self.visited_aisles.append(aisle)
            bx0, by0, bw0 = self.get_planar_base()
            n_nav = 14
            for i in range(1, n_nav + 1):
                if self.steps >= self.horizon or self.success:
                    break
                u = i / float(n_nav)
                s = 3 * u * u - 2 * u * u * u
                self.rig.set_planar_base(
                    bx0 + s * (tx - bx0),
                    by0 + s * (ty - by0),
                    bw0 + s * (tyaw - bw0),
                )
                self._sync_settled_tote_items()
                for arm in P.ARMS:
                    if self._welds[arm] is not None:
                        self._apply_weld(self._welds[arm])
                self.steps += 1
                self.last_tool_name = "navigate"
                self.last_phase = f"TRANSIT_{wp_id}"
                self._record_video_frame()
            self.trace_tail.append(f"[OK] navigate('{wp_id}')")
            return {
                "ok": True,
                "waypoint_id": wp_id,
                "aisle": aisle,
                "base_pose": list(self.get_planar_base()),
                "visited_aisles": list(self.visited_aisles),
            }

        if action == "local_search":
            direction = str(kwargs.get("direction") or "").strip().lower()
            radius_m = float(kwargs.get("radius_m", 0.18))
            dry_run = bool(kwargs.get("dry_run", False))
            if direction not in ("left", "right") or radius_m <= 0.0 or abs(radius_m) > 0.30 + 1e-6:
                self.brain_faults += 1
                self.trace_tail.append(f"[BRAIN FAULT] local_search({direction!r}, {radius_m})")
                raise ValueError("search_radius_m must be in (0.0, 0.30] m and direction in {'left', 'right'}")

            if dry_run:
                return {"ok": True, "dry_run": True, "direction": direction, "nudged_m": radius_m}

            bx0, by0, bw0 = self.get_planar_base()
            # +y_base is robot left: world delta = (-sin(yaw), +cos(yaw)) * sign * radius_m
            sign_l = 1.0 if direction == "left" else -1.0
            dx = -math.sin(bw0) * sign_l * radius_m
            dy = math.cos(bw0) * sign_l * radius_m
            n_ls = 12
            for i in range(1, n_ls + 1):
                if self.steps >= self.horizon or self.success:
                    break
                u = i / float(n_ls)
                s = 3 * u * u - 2 * u * u * u
                self.rig.set_planar_base(bx0 + s * dx, by0 + s * dy, bw0)
                self._sync_settled_tote_items()
                for arm in P.ARMS:
                    if self._welds[arm] is not None:
                        self._apply_weld(self._welds[arm])
                self.steps += 1
                self.last_tool_name = "local_search"
                self.last_phase = f"LOCAL_SEARCH_{direction.upper()}"
                self._record_video_frame()
            self.local_search_ok = True
            self.trace_tail.append(f"[OK] local_search('{direction}', {radius_m:.2f}m)")
            return {
                "ok": True,
                "direction": direction,
                "nudged_m": radius_m,
                "base_pose": list(self.get_planar_base()),
            }

        if action == "gaze":
            yaw_rad = float(kwargs.get("yaw_rad", 0.0))
            pitch_rad = float(kwargs.get("pitch_rad", 0.0))
            dry_run = bool(kwargs.get("dry_run", False))
            if dry_run:
                return {"ok": True, "dry_run": True, "yaw_deg": math.degrees(yaw_rad), "pitch_deg": math.degrees(pitch_rad)}
            self.rig.set_head_gaze(yaw_rad, pitch_rad)
            self._hold_steps(4, tool_name="gaze", phase="AIM_HEAD_GAZE")
            hy, hp = self.get_head_gaze()
            return {"ok": True, "yaw_deg": round(math.degrees(hy), 2), "pitch_deg": round(math.degrees(hp), 2)}

        if action == "orient_scan":
            arm = str(kwargs.get("arm") or "right")
            delta_rad = float(kwargs.get("delta_rad", 1.15))
            j_idx = 14 if arm == "right" else 6
            q0 = self.rig.get_proprio_20d()
            q1 = q0.copy()
            q1[j_idx] = float(
                np.clip(
                    q0[j_idx] + delta_rad,
                    self.rig.joint_spec.lower_limits[j_idx],
                    self.rig.joint_spec.upper_limits[j_idx],
                )
            )
            u = np.linspace(0.0, 1.0, 18, dtype=np.float32)[:, None]
            s = 3 * u * u - 2 * u * u * u
            traj = (1.0 - s) * q0[None, :] + s * q1[None, :]
            self.step_chunk_20d(traj, label="orient_scan")
            weld = self._welds[arm]
            if weld is not None:
                self.scanned_skus.add(weld.sku_id)
                cat = P.ORDER_CATALOG.get(weld.sku_id, {})
                exp_w = float(cat.get("expected_weight_g", 500.0))
                obs_w = round(exp_w + ((self.seed % 3) - 1) * 2.0, 1)
                self.compliant_skus.add(weld.sku_id)
                self.trace_tail.append(f"[OK] orient_scan('{weld.sku_id}') -> EAN {cat.get('ean', '')}")
                return {
                    "ok": True,
                    "holding": True,
                    "sku_id": weld.sku_id,
                    "ean": cat.get("ean", ""),
                    "ddm": cat.get("ddm", "12/2027"),
                    "observed_weight_g": obs_w,
                    "expected_weight_g": exp_w,
                    "expiry_valid": True,
                    "wrist_j7_rad": round(float(self.rig.get_proprio_20d()[j_idx]), 3),
                }
            return {
                "ok": False,
                "holding": False,
                "sku_id": None,
                "wrist_j7_rad": round(float(self.rig.get_proprio_20d()[j_idx]), 3),
            }

        if action == "check_compliance":
            sku_id = kwargs.get("sku_id")
            weld = self._welds["right"] or self._welds["left"]
            if not sku_id and weld is not None:
                sku_id = weld.sku_id
            cat = P.ORDER_CATALOG.get(str(sku_id or ""), {})
            exp_w = float(kwargs.get("expected_weight_g") or cat.get("expected_weight_g") or 500.0)
            obs_w = float(kwargs.get("observed_weight_g") or exp_w)
            expiry_valid = bool(kwargs.get("expiry_valid", True))
            weight_ok = abs(obs_w - exp_w) <= 0.08 * exp_w
            compliant = bool(weight_ok and expiry_valid)
            if compliant and sku_id:
                self.compliant_skus.add(str(sku_id))
            self._hold_steps(1, tool_name="check_compliance", phase="COMPLIANCE_OK" if compliant else "COMPLIANCE_FAIL")
            self.trace_tail.append(f"[OK] check_compliance('{sku_id}') -> compliant={compliant}")
            return {
                "ok": True,
                "sku_id": sku_id,
                "compliant": compliant,
                "weight_ok": weight_ok,
                "expiry_valid": expiry_valid,
                "observed_weight_g": obs_w,
                "expected_weight_g": exp_w,
            }

        if action == "recover_oos":
            failure_reason = str(kwargs.get("failure_reason") or "OUT_OF_STOCK_EMPTY_FACING")
            sub_sku = kwargs.get("substitute_sku") or "SKU_POWDERED_SUGAR_500G"
            escalate = bool(kwargs.get("escalate_to_human", True))
            valid = bool(
                escalate
                and "OUT_OF_STOCK" in failure_reason.upper()
                and sub_sku == "SKU_POWDERED_SUGAR_500G"
            )
            if valid:
                self.oos_recovery_ok = True
            else:
                self.brain_faults += 1
            self._hold_steps(2, tool_name="recover_oos", phase="OOS_RECOVERY")
            sub_cat = P.ORDER_CATALOG.get(str(sub_sku), {})
            self.trace_tail.append(f"[OK] recover_oos('{sub_sku}', escalate={escalate})")
            return {
                "ok": valid,
                "failure_reason": failure_reason,
                "substitute_sku": sub_sku,
                "escalate_to_human": escalate,
                "substitute_waypoint_id": sub_cat.get("waypoint_id", "Aisle_11:Bay_5_Sub"),
                "substitute_label_title": sub_cat.get("label_title", "SUCRE EN POUDRE"),
                "substitute_tier": sub_cat.get("tier", 2),
                "substitute_bag": sub_cat.get("bag", "Bag 2"),
            }

        if action == "reject_distractor":
            ocr_text = str(kwargs.get("ocr_text") or "")
            reason = str(kwargs.get("reason") or "LOOKALIKE_DISTRACTOR_MISMATCH")
            if not self.false_distractor_pick:
                self.distractor_rejected = True
            self._hold_steps(2, tool_name="reject_distractor", phase="DISTRACTOR_REJECTED")
            self.trace_tail.append(f"[OK] reject_distractor(ocr='{ocr_text[:20]}')")
            return {
                "ok": not self.false_distractor_pick,
                "distractor_rejected": self.distractor_rejected,
                "ocr_text": ocr_text,
                "reason": reason,
            }

        raise Refused(f"Unknown Carrefour tool_action {action!r}")

    # -- Task judging across T1..T6 & A1..A8 -----------------------------------------------------
    def _evaluate_task_success(self) -> bool:
        if self.crush_faults > 0 or self.shelf_collisions > 0 or self.false_distractor_pick:
            self.success = False
            return False
        if not self.monotonic_aisle_order:
            self.success = False
            return False

        hands_free = self._welds["left"] is None and self._welds["right"] is None

        if self.task == "tier2_distractor_ocr_gate":
            self.success = bool(self.distractor_rejected and hands_free and len(self.placed_bags) == 0)
            return self.success

        req_bags: dict[str, str] = dict(self.task_meta.get("target_bags", {}))
        if not req_bags:
            self.success = False
            return False

        bags_ok = all(self.placed_bags.get(sku) == bag for sku, bag in req_bags.items())
        if not (bags_ok and hands_free):
            self.success = False
            return False

        if self.task_meta.get("requires_scan") and not all(sku in self.scanned_skus for sku in req_bags):
            self.success = False
            return False
        if self.task_meta.get("requires_local_search") and not self.local_search_ok:
            self.success = False
            return False
        if self.task_meta.get("requires_zsquat") and not self.used_zsquat:
            self.success = False
            return False
        if self.task_meta.get("requires_oos_recovery") and not self.oos_recovery_ok:
            self.success = False
            return False
        if self.task_meta.get("requires_distractor_reject") and not self.distractor_rejected:
            self.success = False
            return False

        self.success = True
        return True

    def status(self) -> dict[str, Any]:
        req_bags = dict(self.task_meta.get("target_bags", {}))
        if self.task == "tier2_distractor_ocr_gate":
            progress = 1.0 if (self.distractor_rejected and not self.false_distractor_pick) else 0.0
        elif req_bags:
            matched = sum(1 for k, b in req_bags.items() if self.placed_bags.get(k) == b)
            progress = round(matched / float(len(req_bags)), 3)
        else:
            progress = 0.0

        return {
            "step": self.steps,
            "horizon": self.horizon,
            "over": bool(self.success or self.steps >= self.horizon),
            "success": bool(self.success),
            "progress": progress,
            "abilities": list(self.task_meta["abilities"]),
            "placed_bags": dict(self.placed_bags),
            "scanned_skus": sorted(self.scanned_skus),
            "compliant_skus": sorted(self.compliant_skus),
            "distractor_rejected": bool(self.distractor_rejected and not self.false_distractor_pick),
            "local_search_ok": bool(self.local_search_ok),
            "oos_recovery_ok": bool(self.oos_recovery_ok),
            "used_zsquat": bool(self.used_zsquat),
            "monotonic_aisle_order": bool(self.monotonic_aisle_order),
            "visited_aisles": list(self.visited_aisles),
            "shelf_collisions": int(self.shelf_collisions),
            "crush_faults": int(self.crush_faults),
            "max_clamp_force_n": round(max(self.clamp_forces_n) if self.clamp_forces_n else 0.0, 2),
            "brain_faults": int(self.brain_faults),
            "vla_faults": int(self.vla_faults),
        }
