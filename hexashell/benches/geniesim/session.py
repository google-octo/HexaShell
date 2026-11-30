"""A GenieSim 3.5 / 3.6 manipulation episode (:class:`GenieSimSession`) and its hand-over bridge."""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from ...kernel.host import Stop
from ...runtime.session import Attach, Session
from ...vision.rgbd import DepthScene, closing_yaw_robocasa
from . import protocol as P
from .host import GenieSimHost, check_cam

ROOT = Path(__file__).resolve().parents[3]
SKILLS = ROOT / "skills" / "geniesim"

CAMERA_WORDS = {
    "head": "mounted on the head above the torso, looking forward and down at the workspace",
    "left_wrist": "on the left wrist, looking where the left omnipicker fingers point",
    "right_wrist": "on the right wrist, looking where the right omnipicker fingers point",
}


def skill(task: str) -> str | None:
    """Load ``skills/geniesim/<sub_task>.md`` and verify against ``skills/geniesim/manifest.json`` if present."""
    _, meta = P.resolve_task(task)
    sub_task = meta["sub_task"]
    for candidate in (SKILLS / f"{sub_task}.md", SKILLS / f"{task}.md"):
        if candidate.exists():
            data = candidate.read_bytes()
            manifest_path = SKILLS / "manifest.json"
            if manifest_path.exists():
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                except Exception as exc:  # noqa: BLE001
                    raise RuntimeError(f"Invalid JSON in {manifest_path}: {exc}") from exc
                if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
                    raise RuntimeError(f"Invalid manifest schema in {manifest_path}")
                expected = manifest["files"].get(candidate.name)
                actual = hashlib.sha256(data).hexdigest()
                if expected != actual:
                    exp_str = expected[:12] if isinstance(expected, str) else "MISSING"
                    raise RuntimeError(
                        f"{candidate} SHA-256 ({actual[:12]}) does not match {manifest_path} ({exp_str})"
                    )
            return data.decode("utf-8").strip()
    return None


def hold_still_reply(params: dict[str, Any], chunk: int = 1) -> dict[str, Any]:
    """Build a 1-step (or N-step) JOINT_ABS hold reply with pure Python lists and need_depth=True."""
    states = params.get("states") or {}
    arm = [float(x) for x in (states.get("arm_joint_states") or [0.0] * 14)]
    if len(arm) < 14:
        arm = arm + [0.0] * (14 - len(arm))
    grip = [float(x) for x in (states.get("gripper_states") or [-0.785, -0.785])]
    if len(grip) < 2:
        grip = [-0.785, -0.785]
    waist = [float(x) for x in (states.get("waist_joint_states") or [])]
    res: dict[str, Any] = {
        "left_arm": {"kind": "JOINT_ABS", "base_link": "base_link", "values": [arm[:7]] * chunk},
        "right_arm": {"kind": "JOINT_ABS", "base_link": "base_link", "values": [arm[7:14]] * chunk},
        "left_effector": [[grip[0]]] * chunk,
        "right_effector": [[grip[1]]] * chunk,
        "need_depth": True,
        "history": {
            "interval": 1,
            "last_n": 1,
            "resolution": {"head": [32, 32], "hand_left": [32, 32], "hand_right": [32, 32]},
        },
    }
    if waist:
        res["waist"] = {"kind": "JOINT_ABS", "values": [waist] * chunk}
    return {"result": res}


class GenieSimBridge:
    """Thread-safe hand-over between the WebSocket server loop and a running ``Episode`` thread."""

    def __init__(self, first_params: dict[str, Any], *, poll_s: float = 25.0):
        self.poll_s = float(poll_s)
        self._cv = threading.Condition()
        self._obs: dict[str, Any] = first_params
        self._obs_seq = 1
        self._pending_reply: dict[str, Any] | None = None
        self._finished = False
        self._abandoned = False
        self._verdict: dict[str, Any] | None = None
        self.steps_sent = 0
        self.waits = 0

    @property
    def over(self) -> bool:
        with self._cv:
            return self._verdict is not None or self._abandoned or self._finished

    @property
    def verdict(self) -> dict[str, Any] | None:
        with self._cv:
            return None if self._verdict is None else dict(self._verdict)

    def first_obs(self) -> dict[str, Any]:
        with self._cv:
            return self._obs

    def offer_obs(self, params: dict[str, Any]) -> None:
        with self._cv:
            self._obs = params
            self._obs_seq += 1
            if params.get("episode_done"):
                self._verdict = {
                    "success": None,
                    "step": self.steps_sent,
                    "episode_done": True,
                }
            self._cv.notify_all()

    def next_reply(self, current_params: dict[str, Any]) -> dict[str, Any]:
        """Called by the WebSocket handler to get the next corobot reply dict."""
        deadline = time.monotonic() + self.poll_s
        with self._cv:
            while True:
                if current_params.get("episode_done"):
                    self._verdict = {
                        "success": None,
                        "step": self.steps_sent,
                        "episode_done": True,
                    }
                    self._cv.notify_all()
                    reply = hold_still_reply(current_params, chunk=1)
                    reply["result"]["episode_done"] = True
                    return reply
                if self._pending_reply is not None:
                    reply, self._pending_reply = self._pending_reply, None
                    chunk_len = len(reply["result"]["left_arm"]["values"])
                    self.steps_sent += chunk_len
                    self._cv.notify_all()
                    return reply
                if self._finished or self._abandoned or self._verdict is not None:
                    reply = hold_still_reply(current_params, chunk=1)
                    reply["result"]["episode_done"] = True
                    return reply
                left = deadline - time.monotonic()
                if left <= 0:
                    self.waits += 1
                    self.steps_sent += 1
                    return hold_still_reply(current_params, chunk=1)
                self._cv.wait(left)

    def step_chunk(self, reply: dict[str, Any], *, steps: int) -> dict[str, Any]:
        """Called by ``GenieSimHost`` to dispatch an action chunk and wait for the resulting observation."""
        with self._cv:
            if self._verdict is not None or self._abandoned:
                raise Stop("The episode is over.")
            seq = self._obs_seq
            self._pending_reply = reply
            self._cv.notify_all()
            while self._obs_seq == seq:
                if self._verdict is not None or self._abandoned:
                    raise Stop("The episode is over.")
                self._cv.wait(0.5)
            if self._obs.get("episode_done"):
                raise Stop("The episode is over: the simulator signaled episode_done.")
            return self._obs

    def finish(self) -> None:
        with self._cv:
            self._finished = True
            self._pending_reply = None
            self._cv.notify_all()

    def abandon(self) -> None:
        with self._cv:
            self._abandoned = True
            self._pending_reply = None
            self._cv.notify_all()


class GenieSimSession(Session):
    bench = "geniesim"
    proxy = "hexashell.benches.geniesim.proxy"
    deadline_budgets = 2

    def __init__(self, bridge: GenieSimBridge, info: dict[str, Any]):
        super().__init__(info)
        self.bridge = bridge
        self.task, self.task_meta = P.resolve_task(str(info.get("task_name") or info.get("sub_task_name")))
        self.sub_task = self.task_meta["sub_task"]
        raw_iid = info.get("scene_instance_id", 0)
        raw_seed = info.get("eval_seed", 0)
        if isinstance(raw_iid, bool) or isinstance(raw_seed, bool):
            raise ValueError("scene_instance_id and eval_seed must be int, not bool")
        self.scene_instance_id = 0 if raw_iid is None else int(raw_iid)
        self.seed = 0 if raw_seed is None else int(raw_seed)
        self.split = str(info.get("split") or P.instance_split(self.task, self.scene_instance_id))
        self.rec = None
        self.host: GenieSimHost | None = None
        self.first: dict[str, np.ndarray] = {}

    def record_name(self) -> str | None:
        return f"{self.sub_task}_i{self.scene_instance_id}_s{self.seed}"

    def labels(self) -> dict[str, Any]:
        return {"task": self.sub_task, "seed": self.seed, "layout": self.scene_instance_id}

    def open(self, settings, rec, attach: Attach) -> None:
        self.rec = rec
        first_params = self.bridge.first_obs()
        scene = self._scene(settings)
        self.host = GenieSimHost(
            self,
            first_params,
            scene=scene,
            log=rec.event,
            attach=attach,
            on_step=self._log_state,
        )
        self.perception = scene is not None
        self._log_state(0, self.host.proprio_record(), None)
        views = self.host.views(list(P.CAMERAS))
        self.first = {cam: views[cam].image for cam in P.CAMERAS if cam in views}

    def _scene(self, settings):
        if not settings.sam3_url:
            return None
        try:
            return DepthScene(
                settings.sam3_url,
                cams=list(P.CAMERAS),
                check_cam=check_cam,
                log=self.rec.event,
                closing_yaw=closing_yaw_robocasa,
            )
        except Exception as exc:  # noqa: BLE001
            self.errors.append(f"perception unavailable: {exc}")
            self.rec.event({"kind": "perception_unavailable", "error": str(exc)})
            return None

    def step_chunk(self, reply: dict[str, Any], *, steps: int) -> dict[str, Any]:
        return self.bridge.step_chunk(reply, steps=steps)

    def conclude(self, timeout_s: float) -> dict | None:
        self.bridge.finish()
        v = self.bridge.verdict or {}
        return {
            "success": v.get("success"),
            "step": self.step,
            "step_limit": self.step_limit,
            "episode_done": bool(v.get("episode_done")),
        }

    def close(self) -> None:
        if self.host is not None and self.host.scene is not None:
            try:
                self.host.scene.close()
            except Exception:  # noqa: BLE001
                pass
        self.bridge.finish()

    @property
    def over(self) -> bool:
        return self.bridge.over or (self.host is not None and self.host.step >= self.step_limit)

    @property
    def verdict(self) -> dict | None:
        return self.bridge.verdict

    def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
        return self.host.dispatch(name, args, kwargs)

    @property
    def step(self) -> int | None:
        return 0 if self.host is None else self.host.step

    @property
    def step_limit(self) -> int:
        return int(self.task_meta["step_limit"])

    @property
    def instruction(self) -> str | None:
        params = self.bridge.first_obs() if self.host is None else self.host.last_params
        return str(params.get("prompt") or "")

    def start_pictures(self) -> list[tuple[str, np.ndarray]]:
        return [(cam, self.first[cam]) for cam in P.CAMERAS if cam in self.first]

    def frames(self) -> dict[str, np.ndarray]:
        if self.host is None:
            return {}
        try:
            views = self.host.views(list(P.CAMERAS))
            return {cam: v.image for cam, v in views.items()}
        except Exception as exc:  # noqa: BLE001
            self.rec.event({"kind": "frames_failed", "error": str(exc)})
            return {}

    def over_text(self) -> str:
        if self.host is not None and self.host.step >= self.step_limit:
            return f"The episode is over: the step budget ({self.step_limit} steps) is spent."
        return "The episode is over: the simulator ended the episode."

    def card(self, settings) -> tuple[str, dict]:
        host = self.host
        p_out = self.task_meta.get("problems_step_out")
        i_out = self.task_meta.get("instructions_step_out")
        if p_out and i_out:
            p_steps = " / ".join(str(s) for s in p_out)
            i_steps = " / ".join(str(s) for s in i_out)
            step_budget_line = (
                f"Step budget: {self.step_limit} steps at 30 Hz ({self.step_limit * P.DT_S:.0f} s simulated time; "
                f"stage StepOut limits: problems.json [{p_steps}], instructions.json [{i_steps}]). "
                "The episode ends automatically as soon as all task stages pass or a stage StepOut expires."
            )
        else:
            step_budget_line = (
                f"Step budget: up to {self.step_limit} steps at 30 Hz ({self.step_limit * P.DT_S:.0f} s simulated time). "
                "The episode ends automatically when all task conditions are satisfied or the simulator step window expires."
            )
        lines = [
            "# Task card",
            "",
            f"Instruction (from the benchmark; it is authoritative): {self.instruction!r}",
            f"Task: {self.task} (sub_task: {self.sub_task}, scene_instance_id: {self.scene_instance_id}, split: {self.split})",
            step_budget_line,
            "World frame (base_link): origin at the robot base, +x forward toward the workspace, +y to the left, +z up.",
            "Start pose of each 7-DoF arm (robot.home() returns to it):",
        ]
        for arm in P.ARMS:
            st = host.start_tcp[arm]
            xyz = ", ".join(f"{v:.3f}" for v in st["tcp_xyz"])
            p, y, r = (round(v) + 0 for v in st["angles"])
            lines.append(
                f"- {arm}: grasp point ({xyz}), pitch {p} yaw {y} roll {r}, "
                f"gripper {host.start_grippers[arm]:.2f}"
            )
        w_pitch = math.degrees(host.start_waist_joints[3])
        w_yaw = math.degrees(host.start_waist_joints[4])
        lines.append(f"Start waist angles: yaw {w_yaw:.1f}°, pitch {w_pitch:.1f}°.")
        shown = [c for c in P.CAMERAS if c in self.first]
        words = "; ".join(f"{c} ({CAMERA_WORDS[c]})" for c in shown)
        lines.append(f"Pictures 1-{len(shown)} below: {words}, at the start; they stay in the conversation.")
        used: dict[str, Any] = {
            "task": self.task,
            "sub_task": self.sub_task,
            "scene_instance_id": self.scene_instance_id,
            "split": self.split,
            "skill": False,
        }
        if settings.skills:
            text = skill(self.sub_task)
            if text:
                lines += ["", "## Notes for this task", "", text]
                used["skill"] = True
        return "\n".join(lines) + "\n", used

    def result_fields(self, verdict: dict) -> dict[str, Any]:
        return {
            "task": self.task,
            "sub_task_name": self.sub_task,
            "scene_instance_id": self.scene_instance_id,
            "seed": self.seed,
            "split": self.split,
            "instruction": self.instruction,
        }

    def _log_state(self, seq: int, proprio: dict, action: dict | None) -> None:
        record: dict[str, Any] = {"seq": seq, "step": self.step, **proprio}
        if action is not None:
            record["action"] = action
        self.rec.state(record)
