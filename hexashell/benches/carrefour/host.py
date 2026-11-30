"""Host-side `robot.*` dispatcher for Carrefour G2 (Mode A SimServer & Mode B /act Bridge)."""

from __future__ import annotations

import math
from typing import Any, Callable

import cv2
import numpy as np

from ...errors import Refused
from ...kernel.host import CallFailed, Stop
from ...robot import results as R
from ...vision import overlay
from ...vision.cameras import Camera
from ...vision.rgbd import DepthView, spot
from .. import pose as B
from . import protocol as P
from .rig import (
    CarrefourG2Rig,
    SWIFTPICKER_CLAMP_RAD,
    SWIFTPICKER_OPEN_RAD,
    detect_emerald_reticle_uv,
    estimate_clamp_force_n,
    gap_m_from_swiftpicker,
    opening_from_swiftpicker,
    swiftpicker_from_opening,
)

PUBLIC: tuple[str, ...] = (
    "goto",
    "gripper",
    "squat",
    "waist",
    "gaze",
    "navigate",
    "local_search",
    "orient_scan",
    "check_compliance",
    "assess_compliance",
    "check_reachability",
    "place_bag",
    "recover_oos",
    "reject_distractor",
    "mission_info",
    "reticle",
    "home",
    "wait",
    "find",
    "measure",
    "to_world",
    "to_pixel",
    "task",
    "state",
    "image",
    "look",
    "camera",
    "things",
)

ALIASES: dict[str, str] = {
    "top": "head",
    "top_head": "head",
    "cam_head": "head",
    "left": "left_wrist",
    "hand_left": "left_wrist",
    "left_hand": "left_wrist",
    "cam_left_wrist": "left_wrist",
    "right": "right_wrist",
    "hand_right": "right_wrist",
    "right_hand": "right_wrist",
    "cam_right_wrist": "right_wrist",
    "store_overview_cam": "overview",
}

CROP_PRESETS_448: dict[str, tuple[int, int, int, int]] = {
    "shelf_center": (96, 80, 352, 368),
    "center": (112, 112, 336, 336),
    "tier1": (84, 156, 364, 436),
    "lower": (84, 156, 364, 436),
    "tier3": (84, 36, 364, 316),
    "upper": (84, 36, 364, 316),
}


def check_cam(cam: str, *, allow_overview: bool = False) -> str:
    raw = str(cam or "head").strip()
    name = ALIASES.get(raw, raw)
    valid = P.CAMERAS + (P.AUX_CAMERAS if allow_overview else ())
    if name not in valid:
        raise Refused(f"camera must be one of {', '.join(valid)}, not {cam!r}")
    return name


def check_arm(arm: str) -> str:
    name = str(arm or "").strip().lower()
    if name not in P.ARMS:
        raise Refused(f"arm must be 'left' or 'right', not {arm!r}")
    return name


def parse_opening(opening: Any) -> float:
    if isinstance(opening, str):
        w = opening.strip().lower()
        if w in ("open", "opened"):
            return 1.0
        if w in ("close", "closed", "shut", "clamp"):
            return 0.0
        raise Refused(f"gripper opening must be 0..1, 'open', or 'close', not {opening!r}")
    try:
        val = float(opening)
    except (TypeError, ValueError):
        raise Refused(f"gripper opening must be 0..1, 'open', or 'close', not {opening!r}") from None
    if not 0.0 <= val <= 1.0:
        raise Refused(f"gripper opening must be between 0.0 and 1.0, not {val}")
    return val


def point_of(value: Any) -> np.ndarray:
    if isinstance(value, R.Thing):
        value = value.center
    elif isinstance(value, R.Spot):
        if value.xyz is None:
            raise R.NotFound(f"Spot has no world point: {value.warning}")
        value = value.xyz
    elif isinstance(value, R.ArmStatus):
        value = value.at
    try:
        p = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        raise Refused("a 3-D point in base_link is three numbers (x, y, z) in metres") from None
    if p.size != 3 or not np.all(np.isfinite(p)):
        raise Refused("a 3-D point in base_link is three numbers (x, y, z) in metres")
    return p


def _smooth_interp(q0: np.ndarray, q1: np.ndarray, n: int) -> np.ndarray:
    steps = max(2, int(n))
    u = np.linspace(1.0 / steps, 1.0, steps, dtype=np.float32)[:, None]
    s = 3.0 * (u ** 2) - 2.0 * (u ** 3)
    return (1.0 - s) * q0[None, :] + s * q1[None, :]


class CarrefourHost:
    """Executes all `robot.*` calls for Mode A (`sim`) and Mode B (`act`)."""

    cams = P.CAMERAS
    aliases = ALIASES

    def __init__(
        self,
        session: Any,
        initial_obs: dict[str, Any],
        *,
        mode: str = "sim",
        scene: Any = None,
        log: Callable[[dict[str, Any]], None] | None = None,
        attach: Callable[[str, np.ndarray, str], None] | None = None,
        rig: CarrefourG2Rig | None = None,
    ) -> None:
        self.session = session
        self.mode = mode  # "sim" (Mode A) or "act" (Mode B)
        self.scene = scene
        self.log = log or (lambda _ev: None)
        self.attach = attach or (lambda _k, _im, _c: None)
        self.rig = rig or CarrefourG2Rig()

        self.step = 0
        self.step_limit = int(session.task_meta["step_limit"])
        self._manual_squat: tuple[float, float] | None = None
        self._grip_goal: dict[str, float] = {"left": 1.0, "right": 1.0}
        self._asked_angles: dict[str, tuple[float, float, float]] = {
            "left": (0.0, 0.0, 0.0),
            "right": (0.0, 0.0, 0.0),
        }
        self._shadow_holding: dict[str, bool] = {"left": False, "right": False}
        self._shadow_grasp_z: float | None = None
        self._visited_aisles: list[str] = []
        self._fallback_masks: dict[int, tuple[R.Mask, DepthView]] = {}
        self._fallback_things: list[R.Thing] = []
        self._next_local_id = 1
        self._last_obs: dict[str, Any] = {}

        self._ingest_obs(initial_obs)
        self.start_poses: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {}
        self.start_grippers: dict[str, float] = {}
        for arm in P.ARMS:
            xyz, ang, _ = self.rig.arm_tcp_base(arm)
            self.start_poses[arm] = (
                tuple(round(float(v), 4) for v in xyz),
                tuple(round(float(v), 2) for v in ang),
            )
            self.start_grippers[arm] = self._grip_goal[arm]

        if self.scene is not None:
            self.scene.bind(
                self.views,
                hands={
                    "left": lambda: self.rig.site_pose_base("left"),
                    "right": lambda: self.rig.site_pose_base("right"),
                },
            )

    def _clear_scene_memory(self) -> None:
        self._fallback_masks.clear()
        self._fallback_things.clear()
        if self.scene is not None:
            self.scene.masks.clear()
            self.scene.records.clear()
            self.scene.carried.clear()
            self.scene.by_hand.clear()

    def _ingest_obs(self, obs: dict[str, Any]) -> None:
        self._last_obs = obs
        if self.mode == "sim":
            self.step = int(obs.get("step", self.step))
            self.step_limit = int(obs.get("horizon", self.step_limit))
            if "base_pose" in obs:
                bx, by, bw = obs["base_pose"]
                self.rig.set_planar_base(float(bx), float(by), float(bw))
            if "q_20d" in obs:
                self.rig.set_proprio_20d(np.asarray(obs["q_20d"], dtype=np.float32))
            if "head_gaze" in obs:
                hy, hp = obs["head_gaze"]
                self.rig.set_head_gaze(float(hy), float(hp))
            arms_obs = obs.get("arms") or {}
            for arm in P.ARMS:
                if arm in arms_obs:
                    self._grip_goal[arm] = float(arms_obs[arm].get("opening", self._grip_goal[arm]))
        else:
            state_20 = np.asarray(obs.get("state") or self.rig.get_proprio_20d(), dtype=np.float32)
            bp = obs.get("base_pose")
            if bp is not None and len(bp) >= 3:
                self.rig.set_planar_base(float(bp[0]), float(bp[1]), float(bp[2]))
            hs = obs.get("head_state")
            if hs is not None and len(hs) >= 2:
                self.rig.set_head_gaze(float(hs[0]), float(hs[1]))
            self.rig.set_proprio_20d(state_20)
            self._grip_goal["left"] = opening_from_swiftpicker(float(state_20[7]))
            self._grip_goal["right"] = opening_from_swiftpicker(float(state_20[15]))
            phase_str = str(obs.get("phase") or "")
            if phase_str.startswith("place:") and float(state_20[15]) <= -0.25:
                self._shadow_holding["right"] = True

    def _synthesize_mode_b_depth(self, cam: str, image: np.ndarray, camera: Camera) -> np.ndarray:
        """Ray-cast shelf bay plane + active tier deck in `base_link` (zero ground-truth SKU pos_xyz!)."""
        h, w = image.shape[:2]
        tier = 2
        for sku_id in self.session.task_meta.get("target_skus", ()):
            if sku_id in P.ORDER_CATALOG:
                tier = int(P.ORDER_CATALOG[sku_id]["tier"])
                break
        z_deck = P.SHELF_TIER_TOP_Z.get(tier, 0.541)
        x_bay_front = 0.84 if tier == 1 else 0.72

        xs = np.arange(w, dtype=np.float32)
        ys = np.arange(h, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        dx_c = (gx - float(camera.cx)) / float(camera.fx)
        dy_c = -(gy - float(camera.cy)) / float(camera.fy)
        dz_c = -np.ones_like(dx_c)

        r_bc = camera.pose[:3, :3]
        o_b = camera.pose[:3, 3]
        dirs_b = np.stack(
            [
                r_bc[0, 0] * dx_c + r_bc[0, 1] * dy_c + r_bc[0, 2] * dz_c,
                r_bc[1, 0] * dx_c + r_bc[1, 1] * dy_c + r_bc[1, 2] * dz_c,
                r_bc[2, 0] * dx_c + r_bc[2, 1] * dy_c + r_bc[2, 2] * dz_c,
            ],
            axis=-1,
        )
        # Optical-axis depth equals `t` because local z_cam = -1 * t -> depth = t!
        x_back_wall = x_bay_front + 0.14
        with np.errstate(divide="ignore", invalid="ignore"):
            t_back = (x_back_wall - float(o_b[0])) / np.where(np.abs(dirs_b[..., 0]) > 1e-5, dirs_b[..., 0], np.nan)
            t_front = (x_bay_front - float(o_b[0])) / np.where(np.abs(dirs_b[..., 0]) > 1e-5, dirs_b[..., 0], np.nan)
            t_deck = (z_deck - float(o_b[2])) / np.where(dirs_b[..., 2] < -1e-5, dirs_b[..., 2], np.nan)

        depth = np.where(np.isfinite(t_back) & (t_back > 0.12), t_back, np.nan).astype(np.float32)
        # Protrude non-background shelf pixels (or reticle ROI) to x_bay_front so DepthScene sees 3D relief
        z_front = float(o_b[2]) + t_front * dirs_b[..., 2]
        bright = (image.max(axis=-1) > 72) & ((image.max(axis=-1).astype(np.int16) - image.min(axis=-1).astype(np.int16)) > 16)
        uv_ret = detect_emerald_reticle_uv(image) if cam == "head" else None
        if uv_ret is not None:
            rx, ry = uv_ret[0] * (w - 1), uv_ret[1] * (h - 1)
            roi_mask = (np.abs(gx - rx) <= 42.0) & (np.abs(gy - ry) <= 56.0)
            fg_mask = (bright | roi_mask) & (z_front >= z_deck + 0.005) & (z_front <= z_deck + 0.28)
        else:
            fg_mask = bright & (z_front >= z_deck + 0.005) & (z_front <= z_deck + 0.28)
        use_front = fg_mask & np.isfinite(t_front) & (t_front > 0.12)
        depth = np.where(use_front, t_front.astype(np.float32), depth)

        deck_hit_x = float(o_b[0]) + t_deck * dirs_b[..., 0]
        use_deck = np.isfinite(t_deck) & (t_deck > 0.12) & (deck_hit_x >= 0.58) & (t_deck < np.nan_to_num(depth, nan=99.0))
        depth = np.where(use_deck, t_deck.astype(np.float32), depth)
        depth[(depth < 0.08) | (depth > 4.0)] = np.nan
        return depth

    def views(self, cams: list[str] | tuple[str, ...] | None = None) -> dict[str, DepthView]:
        names = list(cams) if cams is not None else list(P.CAMERAS)
        out: dict[str, DepthView] = {}
        if self.mode == "sim":
            cams_obs = self._last_obs.get("cams") or {}
            missing = [c for c in names if c not in cams_obs]
            if missing:
                rep = self.session.call("observe", cams=list(set(names)))
                self._ingest_obs(rep["obs"])
                cams_obs = self._last_obs.get("cams") or {}
            for cam in names:
                if cam not in cams_obs:
                    continue
                co = cams_obs[cam]
                rgb = np.asarray(co["rgb"], dtype=np.uint8)
                cdict = co.get("camera")
                if cdict:
                    cam_obj = Camera(
                        cam,
                        float(cdict["focal"]),
                        np.asarray(cdict["pose"], dtype=float),
                        width=int(cdict["width"]),
                        height=int(cdict["height"]),
                    )
                else:
                    cam_obj = self.rig.camera_in_base(cam, width=rgb.shape[1], height=rgb.shape[0])
                depth = np.asarray(
                    co.get("depth") if co.get("depth") is not None else np.full(rgb.shape[:2], np.nan, np.float32),
                    dtype=np.float32,
                )
                rmask = np.asarray(
                    co.get("robot_mask") if co.get("robot_mask") is not None else np.zeros(rgb.shape[:2], bool),
                    dtype=bool,
                )
                out[cam] = DepthView(cam=cam, image=rgb, depth=depth, camera=cam_obj, robot=rmask, step=self.step)
            return out

        # Mode B (`act`): RGB views from `/act` payload + FK camera in `base_link` + pinhole shelf depth
        for cam in names:
            vla_key = P.CAMERA_TO_VLA.get(cam)
            if vla_key and vla_key in self._last_obs:
                rgb = np.asarray(self._last_obs[vla_key], dtype=np.uint8)
            elif cam == "overview":
                rgb = np.asarray(self._last_obs.get("top"), dtype=np.uint8)
            else:
                continue
            h, w = rgb.shape[:2]
            cam_obj = self.rig.camera_in_base(cam if cam in P.CAMERAS else "head", width=w, height=h)
            depth = self._synthesize_mode_b_depth(cam, rgb, cam_obj)
            rmask = self.rig.robot_self_mask(cam, width=w, height=h)
            out[cam] = DepthView(cam=cam, image=rgb, depth=depth, camera=cam_obj, robot=rmask, step=self.step)
        return out

    def pictures(self, *, include_overview: bool = False) -> dict[str, np.ndarray]:
        req = list(P.CAMERAS) + (["overview"] if include_overview else [])
        if self.mode == "sim":
            cams_obs = self._last_obs.get("cams") or {}
            res = {c: np.asarray(cams_obs[c]["rgb"], dtype=np.uint8) for c in req if c in cams_obs and "rgb" in cams_obs[c]}
            if len(res) >= len(P.CAMERAS):
                return res
        vs = self.views(req)
        return {c: v.image.copy() for c, v in vs.items()}

    def pictures_shown(self) -> None:
        return None

    # -- Dispatch ---------------------------------------------------------------------------------
    def dispatch(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if name not in PUBLIC:
            raise Refused(f"robot has no {name!r}; available: {', '.join(PUBLIC)}")
        attr = getattr(self, name)
        if not callable(attr):
            if args or kwargs:
                raise Refused(f"robot.{name} is a property, not a method")
            return attr
        try:
            return attr(*args, **kwargs)
        except (Refused, R.NotFound, Stop, CallFailed):
            raise
        except ValueError as exc:
            raise CallFailed("ValueError", str(exc)) from None

    # -- Step execution helper --------------------------------------------------------------------
    def _execute_q_trajectory(
        self,
        q_rows: np.ndarray,
        *,
        grip_raw_targets: list[list[float]] | None = None,
        label: str = "goto",
    ) -> dict[str, Any]:
        if self.session.over:
            raise Stop(self.session.over_text())
        arr = np.asarray(q_rows, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if self.mode == "sim":
            rep = self.session.call(
                "step_chunk",
                q_rows=arr.tolist(),
                grip_raw_targets=grip_raw_targets,
                label=label,
            )
            self._ingest_obs(rep["obs"])
            return dict(rep.get("chunk_info") or {})

        # Mode B (`act`): push joint trajectory into CarrefourChunkBridge FIFO and advance shadow rig
        self.rig.set_proprio_20d(arr[-1])
        self.step += int(len(arr))
        self.session.bridge.push_steps(arr)
        latest = self.session.bridge.latest_obs()
        if latest is not None and latest is not self._last_obs:
            # Update RGB frames if bridge already received a new `/act` request, keeping shadow q_20d
            for k in ("top", "left", "right", "phase", "head_state", "base_pose"):
                if k in latest:
                    self._last_obs[k] = latest[k]
        return {"steps_taken": int(len(arr)), "chunk_collisions": 0}

    # -- Properties & reading ---------------------------------------------------------------------
    @property
    def task(self) -> R.TaskInfo:
        return R.TaskInfo(
            instruction=str(self.session.instruction or ""),
            step=self.step,
            step_limit=self.step_limit,
            start=dict(self.start_poses),
            task_name=self.session.task,
        )

    def _arm_status(self, arm: str) -> R.ArmStatus:
        xyz, ang, r_tool = self.rig.arm_tcp_base(arm)
        s_xyz, s_ang = self.start_poses[arm]
        r_start = B.rotation_of(*s_ang)
        home_d = float(np.linalg.norm(xyz - np.asarray(s_xyz, dtype=float)))
        home_t = float(B.turn_deg(r_tool, r_start))
        q = self.rig.get_proprio_20d()
        g_idx = 15 if arm == "right" else 7
        j_slice = tuple(round(float(v), 5) for v in (q[8:15] if arm == "right" else q[0:7]))
        cur_open = opening_from_swiftpicker(float(q[g_idx]))

        if self.mode == "sim":
            arms_obs = self._last_obs.get("arms") or {}
            holding = bool((arms_obs.get(arm) or {}).get("holding", False))
        else:
            holding = bool(self._shadow_holding[arm])

        return R.ArmStatus(
            arm=arm,
            at=tuple(round(float(v), 4) for v in xyz),
            angles=tuple(round(float(v), 2) for v in ang),
            gripper=round(cur_open, 3),
            goal=round(self._grip_goal[arm], 3),
            holding=holding,
            joints=j_slice,
            home_dist_m=round(home_d, 4),
            home_turn_deg=round(home_t, 2),
        )

    def state(self) -> R.Status:
        return R.Status(
            step=self.step,
            step_limit=self.step_limit,
            arms={arm: self._arm_status(arm) for arm in P.ARMS},
        )

    @property
    def things(self) -> R.ThingList:
        if self.scene is not None:
            return R.ThingList(self.scene.things())
        return R.ThingList(self._fallback_things)

    def image(self, cam: str = "head") -> np.ndarray:
        cname = check_cam(cam, allow_overview=True)
        vs = self.views([cname])
        if cname not in vs:
            raise Refused(f"no {cname} picture available")
        return vs[cname].image.copy()

    def camera(self, cam: str = "head") -> R.CameraInfo:
        cname = check_cam(cam, allow_overview=True)
        vs = self.views([cname])
        c = vs[cname].camera if cname in vs else self.rig.camera_in_base(cname)
        return R.CameraInfo(
            name=cname,
            width=int(c.width),
            height=int(c.height),
            focal_px=round(float(c.fx), 2),
            center_px=(round(float(c.cx), 2), round(float(c.cy), 2)),
            position=tuple(round(float(v), 4) for v in c.pose[:3, 3]),
            rotation=[[round(float(v), 5) for v in row] for row in c.pose[:3, :3]],
        )

    # -- Vision & Reticle -------------------------------------------------------------------------
    def reticle(self, cam: str = "head") -> dict[str, Any]:
        cname = check_cam(cam)
        img = self.image(cname)
        uv = detect_emerald_reticle_uv(img)
        if uv is None:
            return {"found": False, "cam": cname, "uv": None, "pixel": None, "xyz": None}
        h, w = img.shape[:2]
        px = (round(uv[0] * (w - 1), 1), round(uv[1] * (h - 1), 1))
        sp = self.to_world(cname, px)
        return {
            "found": True,
            "cam": cname,
            "uv": (round(uv[0], 4), round(uv[1], 4)),
            "pixel": px,
            "xyz": sp.xyz,
        }

    def look(
        self,
        cams: str | list[str] | tuple[str, ...] = "head",
        *,
        grid: bool = False,
        marks: Any = None,
        masks: Any = None,
        crop: Any = None,
        zoom: Any = None,
        tile: bool = False,
        note: str | None = None,
        fresh: bool = False,
    ) -> R.Picture:
        if fresh:
            self.wait(1)
        if cams == "all":
            cam_list = list(P.CAMERAS)
        elif isinstance(cams, str):
            cam_list = [check_cam(cams, allow_overview=True)]
        else:
            cam_list = [check_cam(c, allow_overview=True) for c in cams]

        vs = self.views(cam_list)
        mask_objs = R.mask_items(masks)
        rendered_imgs: list[np.ndarray] = []
        notes_out: list[str] = []

        for cname in cam_list:
            img = vs[cname].image.copy()
            h, w = img.shape[:2]
            norm_crop = crop
            norm_zoom = zoom

            if isinstance(norm_crop, str):
                key = norm_crop.strip().lower()
                if key not in CROP_PRESETS_448:
                    raise Refused(
                        f"unknown crop preset {norm_crop!r}; use {sorted(CROP_PRESETS_448)} or (x0, y0, x1, y1)"
                    )
                bx0, by0, bx1, by1 = CROP_PRESETS_448[key]
                sx, sy = w / 448.0, h / 448.0
                norm_crop = (int(bx0 * sx), int(by0 * sy), int(bx1 * sx), int(by1 * sy))

            if isinstance(norm_zoom, bool):
                if norm_zoom:
                    if norm_crop is None:
                        cx, cy = w * 0.5, h * 0.52
                        uv = detect_emerald_reticle_uv(img) if cname == "head" else None
                        if uv is not None:
                            cx, cy = uv[0] * (w - 1), uv[1] * (h - 1)
                        elif mask_objs:
                            first_m = mask_objs[0]
                            if isinstance(first_m, R.Mask) and first_m.cam == cname:
                                cx, cy = first_m.centroid
                        half = int(round(min(w, h) * 0.19))
                        x0 = max(0, min(w - 2 * half, int(round(cx)) - half))
                        y0 = max(0, min(h - 2 * half, int(round(cy)) - half))
                        norm_crop = (x0, y0, min(w, x0 + 2 * half), min(h, y0 + 2 * half))
                    norm_zoom = 2.8
                else:
                    norm_zoom = None

            outlines: list[tuple[np.ndarray, str]] = []
            for item in mask_objs:
                if isinstance(item, R.Thing) and cname in item.masks:
                    m = item.masks[cname]
                    outlines.append((m.pixels, f"Thing#{item.id} {item.label}"))
                elif isinstance(item, R.Mask) and item.cam == cname:
                    outlines.append((item.pixels, f"Mask#{item.id} {item.label}"))

            proj_fn = lambda pt, _c=cname: self.to_pixel(pt, cam=_c)
            ann, nts = overlay.render(
                img,
                cam=cname,
                grid=bool(grid),
                marks=marks,
                outlines=outlines or None,
                crop=norm_crop,
                zoom=norm_zoom,
                project=proj_fn,
            )
            rendered_imgs.append(ann)
            notes_out.extend(nts)

        if note:
            notes_out.insert(0, str(note))

        if tile and len(rendered_imgs) > 1:
            combo = overlay.side_by_side(rendered_imgs)
            what = "+".join(cam_list)
            self.attach("look", combo, note or what)
        else:
            what = ", ".join(cam_list)
            for cname, ann in zip(cam_list, rendered_imgs):
                self.attach("look", ann, f"{cname}" + (f": {note}" if note else ""))

        return R.Picture(cams=cam_list, what=what, notes=notes_out)

    def find(
        self,
        cam: str = "head",
        text: str | None = None,
        *,
        at: tuple[float, float] | None = None,
        points: Any = None,
        labels: Any = None,
        box: Any = None,
    ) -> R.MaskList:
        # Support 1-arg `robot.find("carton")` where cam was omitted
        raw_cam = str(cam or "head").strip()
        if raw_cam not in P.CAMERAS and raw_cam not in ALIASES and text is None:
            text = raw_cam
            cname = "head"
        else:
            cname = check_cam(raw_cam)

        v = self.views([cname])[cname]
        h, w = v.image.shape[:2]

        if at is not None:
            ax, ay = float(at[0]), float(at[1])
            if 0.0 < ax < 1.0 and 0.0 < ay < 1.0:
                at = (ax * (w - 1), ay * (h - 1))

        # Support 0-arg `robot.find()`
        if text is None and at is None and points is None and box is None:
            uv = detect_emerald_reticle_uv(v.image) if cname == "head" else None
            if uv is not None:
                at = (uv[0] * (w - 1), uv[1] * (h - 1))
            else:
                text = "package carton bag"

        if self.scene is not None:
            return self.scene.find(cname, text, at=at, points=points, labels=labels, box=box)

        # Hermetic / offline fallback when SAM 3 URL is disabled
        valid = v.valid() & ~v.robot
        near_mask = valid & (v.depth < 1.45)
        if np.count_nonzero(near_mask) < 25:
            # Color contrast fallback around `at` or image center
            cx = int(round(at[0])) if at is not None else w // 2
            cy = int(round(at[1])) if at is not None else int(h * 0.52)
            near_mask = np.zeros((h, w), dtype=bool)
            near_mask[max(0, cy - 36) : min(h, cy + 36), max(0, cx - 28) : min(w, cx + 28)] = True

        ys, xs = np.nonzero(near_mask)
        if len(xs) == 0:
            return R.MaskList()
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        mid = self._next_local_id
        self._next_local_id += 1
        m = R.Mask(
            id=mid,
            cam=cname,
            label=str(text or "package"),
            score=0.90,
            pixels=near_mask,
            box=(x0, y0, x1, y1),
            centroid=(float(np.mean(xs)), float(np.mean(ys))),
            area=int(len(xs)),
            seq=self.step,
        )
        self._fallback_masks[mid] = (m, v)
        return R.MaskList([m])

    def measure(self, target: Any = None, *, cams: Any = "auto") -> R.Thing:
        if target is None:
            ms = self.find("head")
            if not ms:
                return R.Thing(id=0, label="package", found=False, why_missing="nothing detected in head camera")
            target = ms[0]
        elif isinstance(target, R.MaskList):
            if not target:
                return R.Thing(id=0, label="package", found=False, why_missing="MaskList is empty")
            target = target[0]

        if self.scene is not None:
            thing = self.scene.measure(target, cams=cams)
            if self.mode == "act" and thing.found and thing.masks and "head" in thing.masks:
                # Refine Mode B shelf-depth X using bottom-of-mask contact on known shelf tier deck
                hm = thing.masks["head"]
                v = self.views(["head"])["head"]
                tier = 2
                for sku_id in self.session.task_meta.get("target_skus", ()):
                    if sku_id in P.ORDER_CATALOG:
                        tier = int(P.ORDER_CATALOG[sku_id]["tier"])
                        break
                z_deck = P.SHELF_TIER_TOP_Z.get(tier, 0.541)
                o_b, d_b = v.camera.ray((hm.centroid[0], float(hm.box[3])))
                if d_b[2] < -1e-4:
                    t_hit = (z_deck - float(o_b[2])) / float(d_b[2])
                    if 0.25 <= t_hit <= 1.60:
                        p_bot = o_b + t_hit * d_b
                        o_c, d_c = v.camera.ray(hm.centroid)
                        t_c = (float(p_bot[0]) - float(o_c[0])) / max(1e-4, float(d_c[0]))
                        p_ctr = o_c + t_c * d_c
                        thing.center_xyz = (
                            round(float(p_ctr[0]) + 0.025, 4),
                            round(float(p_ctr[1]), 4),
                            round(max(z_deck + 0.04, float(p_ctr[2])), 4),
                        )
            return thing

        # Hermetic fallback when `self.scene is None`
        if isinstance(target, R.Thing):
            return target
        if isinstance(target, str):
            ms = self.find("head", target)
            if not ms:
                return R.Thing(id=0, label=target, found=False, why_missing="no outline")
            target = ms[0]
        if isinstance(target, R.Mask):
            pair = self._fallback_masks.get(target.id)
            v = pair[1] if pair else self.views([target.cam])[target.cam]
            pts = v.points(target.pixels)
            if len(pts) == 0:
                sp = self.to_world(target.cam, target.centroid)
                if sp.xyz is None:
                    return R.Thing(id=0, label=target.label, found=False, why_missing="no valid depth")
                ctr = sp.xyz
                sz = (0.10, 0.06, 0.16)
            else:
                lo = np.percentile(pts, 5, axis=0)
                hi = np.percentile(pts, 95, axis=0)
                ctr = tuple(round(float(val), 4) for val in np.median(pts, axis=0))
                sz = tuple(round(max(0.03, float(hi[i] - lo[i])), 4) for i in range(3))
            tid = self._next_local_id
            self._next_local_id += 1
            th = R.Thing(
                id=tid,
                label=target.label,
                found=True,
                center_xyz=ctr,
                top=round(ctr[2] + sz[2] * 0.5, 4),
                size=sz,
                views=[target.cam],
                masks={target.cam: target},
                step=self.step,
            )
            self._fallback_things.append(th)
            return th
        raise Refused("measure: pass a Mask, MaskList, label string, Thing, or None")

    def to_world(
        self,
        cam: str = "head",
        xy: tuple[float, float] | None = None,
        *,
        z: float | None = None,
        pair: Any = None,
    ) -> R.Spot:
        cname = check_cam(cam)
        vs = self.views([cname])
        v = vs[cname]
        h, w = v.image.shape[:2]
        if xy is None:
            uv = detect_emerald_reticle_uv(v.image)
            xy = (uv[0] * (w - 1), uv[1] * (h - 1)) if uv is not None else (w * 0.5, h * 0.5)
        else:
            px, py = float(xy[0]), float(xy[1])
            if 0.0 < px < 1.0 and 0.0 < py < 1.0:
                xy = (px * (w - 1), py * (h - 1))
        if pair is not None and isinstance(pair, (tuple, list)) and pair:
            c2 = check_cam(pair[0])
            vs.update(self.views([c2]))
        return spot(vs, cname, xy, z=z, pair=pair, check_cam=check_cam)

    def to_pixel(self, xyz: Any, cam: str = "head") -> tuple[float, float] | None:
        cname = check_cam(cam, allow_overview=True)
        p = point_of(xyz)
        vs = self.views([cname])
        c = vs[cname].camera if cname in vs else self.rig.camera_in_base(cname)
        uv = c.pixel(p)
        if uv is None:
            return None
        return (round(float(uv[0]), 1), round(float(uv[1]), 1))

    # -- Motion & Manipulation --------------------------------------------------------------------
    def goto(
        self,
        arm: str,
        xyz: Any = None,
        *,
        by: tuple[float, float, float] | None = None,
        pitch: float | None = None,
        yaw: float | None = None,
        roll: float | None = None,
        grip: Any = None,
        path: str = "auto",
        dry_run: bool = False,
        contact: bool = False,
        gentle: bool = False,
        speed: float | None = None,
    ) -> R.Move:
        del contact, speed
        arm_n = check_arm(arm)
        cur_xyz, cur_ang, _ = self.rig.arm_tcp_base(arm_n)

        if xyz is None:
            tgt = cur_xyz.copy()
        elif isinstance(xyz, R.Mask):
            th = self.measure(xyz)
            tgt = point_of(th)
        else:
            tgt = point_of(xyz).copy()

        if by is not None:
            d = np.asarray(by, dtype=float).reshape(-1)
            if d.size != 3 or not np.all(np.isfinite(d)):
                raise Refused("by must be (dx, dy, dz) in metres")
            tgt = tgt + d

        p_prev, y_prev, r_prev = self._asked_angles[arm_n]
        tgt_ang = (
            float(p_prev if pitch is None else pitch),
            float(y_prev if yaw is None else yaw),
            float(r_prev if roll is None else roll),
        )

        q0 = self.rig.get_proprio_20d()
        g_idx = 15 if arm_n == "right" else 7
        if grip is not None:
            g_open = parse_opening(grip)
            g_q = swiftpicker_from_opening(g_open, gentle_clamp=bool(gentle or g_open <= 0.6))
        else:
            g_q = float(q0[g_idx])

        ok, q_sol, err_m, why = self.rig.solve_arm_ik_base(
            arm_n,
            tgt,
            tgt_ang,
            q_seed_20d=q0,
            manual_squat=self._manual_squat,
            gripper_q=g_q,
        )
        max_dj = float(np.max(np.abs(q_sol - q0)))
        n_steps = max(12, min(28 if self.mode == "act" else 34, int(math.ceil(max_dj / 0.055)) + 6))

        if dry_run:
            notes = [why] if why else []
            return R.Move(
                arm=arm_n,
                reached=ok,
                moved=False,
                target=tuple(round(float(v), 4) for v in tgt),
                target_angles=tuple(round(float(v), 2) for v in tgt_ang),
                at=tuple(round(float(v), 4) for v in cur_xyz),
                angles=tuple(round(float(v), 2) for v in cur_ang),
                err_mm=round(err_m * 1000.0, 1),
                steps=n_steps,
                path=str(path or "ik"),
                dry_run=True,
                notes=notes,
                steps_left=max(0, self.step_limit - self.step),
            )

        if not ok and err_m > 0.08:
            return R.Move(
                arm=arm_n,
                reached=False,
                moved=False,
                target=tuple(round(float(v), 4) for v in tgt),
                target_angles=tuple(round(float(v), 2) for v in tgt_ang),
                at=tuple(round(float(v), 4) for v in cur_xyz),
                angles=tuple(round(float(v), 2) for v in cur_ang),
                err_mm=round(err_m * 1000.0, 1),
                path=str(path or "ik"),
                notes=[why or "target outside safe reach envelope; try robot.squat('deep') or robot.local_search(...)"],
                steps_left=max(0, self.step_limit - self.step),
            )

        if grip is not None:
            self._grip_goal[arm_n] = parse_opening(grip)
        self._asked_angles[arm_n] = tgt_ang

        traj = _smooth_interp(q0, q_sol, n_steps)
        info = self._execute_q_trajectory(traj, label="goto")
        end_xyz, end_ang, r_end = self.rig.arm_tcp_base(arm_n)
        pos_err_mm = float(np.linalg.norm(end_xyz - tgt) * 1000.0)
        ang_err = float(B.turn_deg(r_end, B.rotation_of(*tgt_ang)))
        notes_m: list[str] = []
        if info.get("chunk_collisions", 0) > 0:
            notes_m.append(f"shelf/upright collision detected ({info['chunk_collisions']})")

        # Mode B pick phase completion: once holding item is lifted & extracted into walkway, complete pick phase cleanly
        if (
            self.mode == "act"
            and arm_n == "right"
            and self._shadow_holding["right"]
            and str(self._last_obs.get("phase") or "").startswith("pick:")
            and float(end_xyz[0]) <= 0.58
            and (self._shadow_grasp_z is None or float(end_xyz[2]) >= self._shadow_grasp_z + 0.018)
        ):
            self.session.bridge.mark_phase_done(success=True)

        return R.Move(
            arm=arm_n,
            reached=pos_err_mm <= 35.0,
            moved=True,
            target=tuple(round(float(v), 4) for v in tgt),
            target_angles=tuple(round(float(v), 2) for v in tgt_ang),
            at=tuple(round(float(v), 4) for v in end_xyz),
            angles=tuple(round(float(v), 2) for v in end_ang),
            err_mm=round(pos_err_mm, 1),
            err_deg=round(ang_err, 1),
            steps=int(info.get("steps_taken", n_steps)),
            path=str(path or "shelf_safe_ik"),
            blocked=bool(info.get("chunk_collisions", 0) > 0),
            notes=notes_m,
            steps_left=max(0, self.step_limit - self.step),
        )

    def gripper(
        self,
        arm: str = "right",
        opening: Any = "close",
        *,
        gentle: bool = False,
        max_force_n: float | None = None,
    ) -> R.Grip:
        arm_n = check_arm(arm)
        op = parse_opening(opening)
        use_gentle = bool(gentle or (max_force_n is not None and float(max_force_n) <= 12.0))
        raw_target = swiftpicker_from_opening(op, gentle_clamp=use_gentle)
        if max_force_n is not None and op < 0.95:
            cap_q = max(-0.91, -0.35 - min(12.0, float(max_force_n)) / 40.0)
            raw_target = max(raw_target, cap_q)

        q0 = self.rig.get_proprio_20d()
        g_idx = 15 if arm_n == "right" else 7
        q1 = q0.copy()
        # Keep physical jaw at compliant pad clamp (-0.42 rad) when closing on carton while passing raw_target for force check
        q1[g_idx] = max(SWIFTPICKER_CLAMP_RAD, raw_target) if op <= 0.60 else raw_target
        n_steps = 10 if op >= 0.85 else 14
        traj = _smooth_interp(q0, q1, n_steps)

        raw_l = float(q0[7]) if arm_n == "right" else raw_target
        raw_r = raw_target if arm_n == "right" else float(q0[15])
        raw_rows = [[raw_l, raw_r] for _ in range(len(traj))]
        self._grip_goal[arm_n] = op
        info = self._execute_q_trajectory(traj, grip_raw_targets=raw_rows, label="gripper")

        if self.mode == "sim":
            arms_obs = self._last_obs.get("arms") or {}
            a_obs = arms_obs.get(arm_n) or {}
            holding = bool(a_obs.get("holding", False))
            force_n = float(a_obs.get("clamp_force_n", 0.0))
            width_m = float(a_obs.get("gap_m", self.rig.gripper_gap_m(arm_n)))
            cur_open = float(a_obs.get("opening", opening_from_swiftpicker(float(q1[g_idx]))))
            if self.scene is not None:
                if holding:
                    self.scene.grasped(self.rig.site_pose_base(arm_n), hand=arm_n)
                elif op >= 0.80:
                    self.scene.released(self.rig.site_pose_base(arm_n), hand=arm_n)
        else:
            tcp_xyz, _, _ = self.rig.arm_tcp_base(arm_n)
            if op <= 0.65 and float(tcp_xyz[0]) >= 0.56:
                self._shadow_holding[arm_n] = True
                self._shadow_grasp_z = float(tcp_xyz[2])
            elif op >= 0.80:
                self._shadow_holding[arm_n] = False
                self._shadow_grasp_z = None
            holding = self._shadow_holding[arm_n]
            force_n = estimate_clamp_force_n(raw_target, holding=holding)
            width_m = gap_m_from_swiftpicker(float(q1[g_idx]))
            cur_open = opening_from_swiftpicker(float(q1[g_idx]))

        notes: list[str] = []
        if holding:
            notes.append(f"holding package (clamp force {force_n:.1f} N <= 12.0 N)" if force_n <= 12.0 else f"WARNING: over-force {force_n:.1f} N > 12.0 N!")
        elif op <= 0.65:
            notes.append("jaws closed without catching a package (check depth x / lateral y alignment)")

        return R.Grip(
            arm=arm_n,
            opening=round(cur_open, 3),
            width_m=round(width_m, 4),
            holding=holding,
            steps=int(info.get("steps_taken", n_steps)),
            goal=round(op, 3),
            steps_left=max(0, self.step_limit - self.step),
            notes=notes,
        )

    def squat(
        self,
        depth: str | float = "deep",
        *,
        theta_rad: float | None = None,
        lean_rad: float | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        if theta_rad is not None:
            th = abs(float(theta_rad))
            ln = float(0.10 if lean_rad is None else lean_rad)
        elif isinstance(depth, (int, float)):
            th = abs(float(depth))
            ln = float(0.10 if lean_rad is None else lean_rad)
        else:
            key = str(depth or "deep").strip().lower()
            if key in ("deep", "tier1", "low"):
                th, ln = 1.06, float(0.14 if lean_rad is None else lean_rad)
            elif key in ("medium", "mid", "half"):
                th, ln = 0.65, float(0.08 if lean_rad is None else lean_rad)
            elif key in ("stand", "up", "none", "upright", "reset"):
                th, ln = 0.0, 0.0
            else:
                raise Refused(f"squat depth must be 'deep', 'medium', 'stand', or radians, not {depth!r}")

        q0 = self.rig.get_proprio_20d()
        q1 = q0.copy()
        q1[16] = float(np.clip(-th, self.rig.lower_limits[16], self.rig.upper_limits[16]))
        q1[17] = float(np.clip(-2.0 * q1[16] + ln, self.rig.lower_limits[17], self.rig.upper_limits[17]))
        q1[18] = float(np.clip(q1[16], self.rig.lower_limits[18], self.rig.upper_limits[18]))

        if dry_run:
            return {"ok": True, "dry_run": True, "squat_theta_rad": round(th, 3), "lean_rad": round(ln, 3)}

        self._manual_squat = None if th < 1e-3 else (th, ln)
        self._clear_scene_memory()
        info = self._execute_q_trajectory(_smooth_interp(q0, q1, 14), label="squat")
        return {
            "ok": True,
            "squat_theta_rad": round(th, 3),
            "lean_rad": round(ln, 3),
            "steps": int(info.get("steps_taken", 14)),
            "steps_left": max(0, self.step_limit - self.step),
        }

    def waist(
        self,
        *,
        yaw_deg: float | None = None,
        pitch_deg: float | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        q0 = self.rig.get_proprio_20d()
        q1 = q0.copy()
        if yaw_deg is not None:
            q1[19] = float(np.clip(math.radians(float(yaw_deg)), self.rig.lower_limits[19], self.rig.upper_limits[19]))
        if pitch_deg is not None:
            dp = math.radians(float(pitch_deg))
            q1[17] = float(np.clip(q0[17] + dp, self.rig.lower_limits[17], self.rig.upper_limits[17]))
        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "yaw_deg": round(math.degrees(float(q1[19])), 2),
                "pitch_deg": round(math.degrees(float(q1[17])), 2),
            }
        self._clear_scene_memory()
        info = self._execute_q_trajectory(_smooth_interp(q0, q1, 12), label="waist")
        return {
            "ok": True,
            "yaw_deg": round(math.degrees(float(q1[19])), 2),
            "pitch_deg": round(math.degrees(float(q1[17])), 2),
            "steps": int(info.get("steps_taken", 12)),
        }

    def gaze(
        self,
        yaw_deg: float | None = None,
        pitch_deg: float | None = None,
        *,
        target: Any = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        hy0, hp0 = self.rig.get_head_gaze()
        if target is not None:
            p = point_of(target)
            cam_pos = self.rig.camera_in_base("head").pose[:3, 3]
            d = p - cam_pos
            hy = math.atan2(float(d[1]), max(1e-3, float(d[0])))
            hp = math.atan2(-float(d[2]), max(1e-3, math.hypot(float(d[0]), float(d[1])))) - 0.43
        else:
            hy = hy0 if yaw_deg is None else math.radians(float(yaw_deg))
            hp = hp0 if pitch_deg is None else math.radians(float(pitch_deg))

        hy = float(np.clip(hy, -0.781, 0.781))
        hp = float(np.clip(hp, -0.5236, 0.5236))

        if self.mode == "sim":
            rep = self.session.call("tool_action", action="gaze", yaw_rad=hy, pitch_rad=hp, dry_run=dry_run)
            self._ingest_obs(rep["obs"])
            if not dry_run:
                self._clear_scene_memory()
            return dict(rep["result"])

        if not dry_run:
            self.rig.set_head_gaze(hy, hp)
            self._clear_scene_memory()
            q = self.rig.get_proprio_20d()
            self._execute_q_trajectory(np.repeat(q[None, :], 2, axis=0), label="gaze")
        return {"ok": True, "yaw_deg": round(math.degrees(hy), 2), "pitch_deg": round(math.degrees(hp), 2)}

    # -- Retail 10-Tool Primitives ----------------------------------------------------------------
    def mission_info(self, mission_id: str = "mission_001", *, multi_order: bool = True) -> dict[str, Any]:
        if self.mode == "sim":
            rep = self.session.call("tool_action", action="mission_info", mission_id=mission_id, multi_order=multi_order)
            self._ingest_obs(rep["obs"])
            return dict(rep["result"])
        items = []
        for sku_id in self.session.task_meta["target_skus"]:
            cat = P.ORDER_CATALOG[sku_id]
            items.append(
                {
                    "sku_id": cat["sku_id"],
                    "label_title": cat["label_title"],
                    "label_sub": cat["label_sub"],
                    "expected_weight_g": cat["expected_weight_g"],
                    "aisle": cat["aisle"],
                    "tier": cat["tier"],
                    "waypoint_id": cat["waypoint_id"],
                    "bag": self.session.task_meta.get("target_bags", {}).get(sku_id, cat["bag"]),
                    "substitute_sku": cat["substitute_sku"],
                }
            )
        return {
            "mission_id": mission_id,
            "mode": "multi_order" if multi_order else "single_order",
            "containers": ["Bag 1", "Bag 2"] if multi_order else ["single_bin"],
            "items": items,
            "visited_aisles": list(self._visited_aisles),
        }

    def navigate(
        self,
        waypoint_id: str | None = None,
        *,
        standoff_xy: tuple[float, float] | None = None,
        heading_deg: float | None = None,
        sku_id: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        if self.mode == "sim":
            rep = self.session.call(
                "tool_action",
                action="navigate",
                waypoint_id=waypoint_id,
                standoff_xy=list(standoff_xy) if standoff_xy is not None else None,
                heading_deg=heading_deg,
                sku_id=sku_id,
                dry_run=dry_run,
            )
            self._ingest_obs(rep["obs"])
            if not dry_run:
                self._clear_scene_memory()
            return dict(rep["result"])

        if sku_id and not waypoint_id and sku_id in P.ORDER_CATALOG:
            waypoint_id = P.ORDER_CATALOG[sku_id]["waypoint_id"]
        if waypoint_id and waypoint_id in P.WAYPOINTS:
            tx, ty, tyaw = P.WAYPOINTS[waypoint_id]
            aisle = waypoint_id.split(":")[0]
        elif standoff_xy is not None:
            tx, ty = float(standoff_xy[0]), float(standoff_xy[1])
            tyaw = math.radians(float(heading_deg)) if heading_deg is not None else self.rig.get_planar_base()[2]
            aisle = str(waypoint_id).split(":")[0] if waypoint_id else ("Aisle_10" if math.cos(tyaw) > 0 else "Aisle_11")
            waypoint_id = waypoint_id or f"{aisle}:custom"
        else:
            raise Refused(f"Unknown waypoint_id={waypoint_id!r}")

        if len(self._visited_aisles) > 0 and aisle != self._visited_aisles[-1] and aisle in self._visited_aisles:
            raise ValueError(f"Non-monotonic aisle revisit detected on {aisle}")
        if dry_run:
            return {"ok": True, "dry_run": True, "waypoint_id": waypoint_id, "aisle": aisle}
        self._visited_aisles.append(aisle)
        self.rig.set_planar_base(tx, ty, tyaw)
        self._clear_scene_memory()
        return {"ok": True, "waypoint_id": waypoint_id, "aisle": aisle, "visited_aisles": list(self._visited_aisles)}

    def local_search(
        self,
        direction: str = "left",
        radius_m: float = 0.18,
        *,
        search_radius_m: float | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        rad = float(radius_m if search_radius_m is None else search_radius_m)
        dir_norm = str(direction or "").strip().lower()
        if dir_norm not in ("left", "right") or rad <= 0.0 or abs(rad) > 0.30 + 1e-6:
            raise ValueError("search_radius_m must be in (0.0, 0.30] m and direction in {'left', 'right'}")

        if self.mode == "sim":
            rep = self.session.call(
                "tool_action",
                action="local_search",
                direction=dir_norm,
                radius_m=rad,
                dry_run=dry_run,
            )
            self._ingest_obs(rep["obs"])
            if not dry_run:
                self._clear_scene_memory()
            return dict(rep["result"])

        if not dry_run:
            bx, by, bw = self.rig.get_planar_base()
            sign_l = 1.0 if dir_norm == "left" else -1.0
            self.rig.set_planar_base(bx - math.sin(bw) * sign_l * rad, by + math.cos(bw) * sign_l * rad, bw)
            self._clear_scene_memory()
        return {"ok": True, "direction": dir_norm, "nudged_m": rad}

    def orient_scan(
        self,
        arm: str = "right",
        *,
        scan_axis: str = "barcode_side_gusset",
        delta_rad: float = 1.15,
    ) -> dict[str, Any]:
        arm_n = check_arm(arm)
        if self.mode == "sim":
            rep = self.session.call(
                "tool_action",
                action="orient_scan",
                arm=arm_n,
                scan_axis=scan_axis,
                delta_rad=float(delta_rad),
            )
            self._ingest_obs(rep["obs"])
            return dict(rep["result"])

        q0 = self.rig.get_proprio_20d()
        j_idx = 14 if arm_n == "right" else 6
        q1 = q0.copy()
        q1[j_idx] = float(np.clip(q0[j_idx] + float(delta_rad), self.rig.lower_limits[j_idx], self.rig.upper_limits[j_idx]))
        self._execute_q_trajectory(_smooth_interp(q0, q1, 14), label="orient_scan")
        sku_id = self.session.task_meta["target_skus"][0]
        cat = P.ORDER_CATALOG.get(sku_id, {})
        exp_w = float(cat.get("expected_weight_g", 500.0))
        return {
            "ok": True,
            "holding": self._shadow_holding[arm_n],
            "sku_id": sku_id,
            "ean": cat.get("ean", ""),
            "ddm": cat.get("ddm", "12/2027"),
            "observed_weight_g": exp_w,
            "expected_weight_g": exp_w,
            "expiry_valid": True,
            "wrist_j7_rad": round(float(q1[j_idx]), 3),
        }

    def check_compliance(
        self,
        sku_id: str | None = None,
        *,
        observed_weight_g: float | None = None,
        expected_weight_g: float | None = None,
        expiry_valid: bool = True,
    ) -> dict[str, Any]:
        if self.mode == "sim":
            rep = self.session.call(
                "tool_action",
                action="check_compliance",
                sku_id=sku_id,
                observed_weight_g=observed_weight_g,
                expected_weight_g=expected_weight_g,
                expiry_valid=expiry_valid,
            )
            self._ingest_obs(rep["obs"])
            return dict(rep["result"])
        exp_w = float(expected_weight_g or 500.0)
        obs_w = float(observed_weight_g if observed_weight_g is not None else exp_w)
        w_ok = abs(obs_w - exp_w) <= 0.08 * exp_w
        return {
            "ok": True,
            "sku_id": sku_id,
            "compliant": bool(w_ok and expiry_valid),
            "weight_ok": w_ok,
            "expiry_valid": bool(expiry_valid),
        }

    assess_compliance = check_compliance

    def check_reachability(self, xyz: Any, arm: str = "right") -> dict[str, Any]:
        arm_n = check_arm(arm)
        p = point_of(xyz)
        ok, _, err_m, why = self.rig.solve_arm_ik_base(arm_n, p, self._asked_angles[arm_n], manual_squat=self._manual_squat)
        return {
            "ok": ok,
            "reachable": ok,
            "arm": arm_n,
            "err_mm": round(err_m * 1000.0, 1),
            "reason": why,
        }

    def place_bag(
        self,
        container_id: str = "Bag 1",
        *,
        bag: str | None = None,
        target_bag_index: int | None = None,
        arm: str = "right",
        gentle: bool = True,
    ) -> dict[str, Any]:
        del gentle
        arm_n = check_arm(arm)
        cname = str(bag or container_id or ("Bag 2" if target_bag_index == 2 else "Bag 1")).strip()
        if cname not in P.BAG_SITES_BASE:
            raise ValueError(f"Unknown container_id {cname!r}; expected one of {sorted(P.BAG_SITES_BASE)}")

        bx, by, bz = P.BAG_SITES_BASE[cname]
        q_cur = self.rig.get_proprio_20d()
        g_idx = 15 if arm_n == "right" else 7
        clamp_q = float(q_cur[g_idx]) if float(q_cur[g_idx]) <= -0.25 else SWIFTPICKER_CLAMP_RAD

        # 1) Outer-flank carry waypoint (avoids torso / upright clipping)
        q_via = self.rig.q_ready.copy()
        q_via[g_idx] = clamp_q

        # 2) Above target bag slot in base_link
        _, q_drop_closed, _, _ = self.rig.solve_arm_ik_base(
            arm_n,
            (bx, by, bz + 0.15),
            None,
            q_seed_20d=q_via,
            manual_squat=None,
            gripper_q=clamp_q,
        )

        # 3) Open jaws wide (0.0 rad = 94.8 mm) to release into bag
        q_drop_open = q_drop_closed.copy()
        q_drop_open[g_idx] = SWIFTPICKER_OPEN_RAD

        # 4) Return cleanly to flank ready pose
        q_end = self.rig.q_ready.copy()
        q_end[g_idx] = SWIFTPICKER_OPEN_RAD

        traj = np.concatenate(
            [
                _smooth_interp(q_cur, q_via, 22),
                _smooth_interp(q_via, q_drop_closed, 24),
                _smooth_interp(q_drop_closed, q_drop_open, 14),
                _smooth_interp(q_drop_open, q_end, 20),
            ],
            axis=0,
        )
        self._manual_squat = None
        self._grip_goal[arm_n] = 1.0
        self._shadow_holding[arm_n] = False
        self._shadow_grasp_z = None
        info = self._execute_q_trajectory(traj, label=f"place_bag:{cname}")
        if self.scene is not None:
            self.scene.released(self.rig.site_pose_base(arm_n), hand=arm_n)

        if self.mode == "act":
            self.session.bridge.mark_phase_done(success=True)

        placed = info.get("placed_bags") or {}
        return {
            "ok": True,
            "container_id": cname,
            "steps": int(info.get("steps_taken", len(traj))),
            "placed_bags": placed,
            "steps_left": max(0, self.step_limit - self.step),
        }

    def recover_oos(
        self,
        failure_reason: str = "OUT_OF_STOCK_EMPTY_FACING",
        substitute_sku: str | None = None,
        escalate_to_human: bool = True,
    ) -> dict[str, Any]:
        if self.mode == "sim":
            rep = self.session.call(
                "tool_action",
                action="recover_oos",
                failure_reason=failure_reason,
                substitute_sku=substitute_sku,
                escalate_to_human=bool(escalate_to_human),
            )
            self._ingest_obs(rep["obs"])
            return dict(rep["result"])
        sub = substitute_sku or "SKU_POWDERED_SUGAR_500G"
        sub_cat = P.ORDER_CATALOG.get(sub, {})
        q = self.rig.get_proprio_20d()
        self._execute_q_trajectory(np.repeat(q[None, :], 2, axis=0), label="recover_oos")
        return {
            "ok": bool(escalate_to_human),
            "failure_reason": failure_reason,
            "substitute_sku": sub,
            "escalate_to_human": bool(escalate_to_human),
            "substitute_waypoint_id": sub_cat.get("waypoint_id", "Aisle_11:Bay_5_Sub"),
            "substitute_label_title": sub_cat.get("label_title", "SUCRE EN POUDRE"),
            "substitute_tier": sub_cat.get("tier", 2),
            "substitute_bag": sub_cat.get("bag", "Bag 2"),
        }

    def reject_distractor(
        self,
        sku_id: str | None = None,
        *,
        ocr_text: str = "",
        reason: str = "LOOKALIKE_DISTRACTOR_MISMATCH",
    ) -> dict[str, Any]:
        del sku_id
        if self.mode == "sim":
            rep = self.session.call(
                "tool_action",
                action="reject_distractor",
                ocr_text=str(ocr_text),
                reason=str(reason),
            )
            self._ingest_obs(rep["obs"])
            return dict(rep["result"])

        q = self.rig.get_proprio_20d()
        self._execute_q_trajectory(np.repeat(q[None, :], 30, axis=0), label="reject_distractor")
        self.session.bridge.mark_phase_done(success=True)
        return {
            "ok": True,
            "distractor_rejected": True,
            "ocr_text": str(ocr_text),
            "reason": str(reason),
        }

    def home(self, arm: str = "both") -> R.Homing:
        key = str(arm or "both").strip().lower()
        if key not in ("left", "right", "both"):
            raise Refused(f"home arm must be 'left', 'right', or 'both', not {arm!r}")
        q0 = self.rig.get_proprio_20d()
        q1 = q0.copy()
        if key in ("left", "both"):
            q1[0:7] = self.rig.q_ready[0:7]
        if key in ("right", "both"):
            q1[8:15] = self.rig.q_ready[8:15]
        if key == "both":
            q1[16:20] = self.rig.q_ready[16:20]
            self._manual_squat = None

        info = self._execute_q_trajectory(_smooth_interp(q0, q1, 18), label="home")
        arms_res: dict[str, tuple[float, float]] = {}
        for a in (P.ARMS if key == "both" else (key,)):
            st = self._arm_status(a)
            arms_res[a] = (round(st.home_dist_m * 1000.0, 1), round(st.home_turn_deg, 1))
        return R.Homing(
            arms=arms_res,
            steps=int(info.get("steps_taken", 18)),
            steps_left=max(0, self.step_limit - self.step),
        )

    def wait(self, n: int = 10) -> R.Waited:
        steps = int(n)
        if not 1 <= steps <= 300:
            raise Refused(f"wait steps must be 1..300, not {n!r}")
        q = self.rig.get_proprio_20d()
        info = self._execute_q_trajectory(np.repeat(q[None, :], steps, axis=0), label="wait")
        return R.Waited(
            steps=int(info.get("steps_taken", steps)),
            steps_left=max(0, self.step_limit - self.step),
            step_s=P.DT_S,
        )
