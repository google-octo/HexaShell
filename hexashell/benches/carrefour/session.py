"""Mode A (`CarrefourSession`) and Mode B (`CarrefourActSession` + `CarrefourChunkBridge`) sessions."""

from __future__ import annotations

from collections import deque
import hashlib
import json
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from ...runtime.session import Attach, Session
from ...vision.rgbd import DepthScene, closing_yaw_robocasa
from ..session import BenchSession
from . import protocol as P
from .host import CarrefourHost, check_cam
from .rig import CarrefourG2Rig

ROOT = Path(__file__).resolve().parents[3]
SKILLS = ROOT / "skills" / "carrefour"

CAMERA_WORDS: dict[str, str] = {
    "head": "mounted on the neck above the torso, looking forward into the active Tegometall shelf bay",
    "left_wrist": "on the left wrist housing, looking along the left parallel-jaw SwiftPicker",
    "right_wrist": "on the right wrist housing, looking along the right parallel-jaw SwiftPicker",
}


def skill(task: str) -> str:
    """Fail-closed SHA-256 verification of `skills/carrefour/<task>.md` against `manifest.json`."""
    canon, _ = P.resolve_task(task)
    manifest_path = SKILLS / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"Missing required Carrefour skill manifest: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Invalid JSON in {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        raise RuntimeError(f"Invalid manifest schema in {manifest_path}")
    candidate = SKILLS / f"{canon}.md"
    if not candidate.is_file():
        raise RuntimeError(f"Missing required skill file for {canon!r}: {candidate}")
    data = candidate.read_bytes()
    expected = manifest["files"].get(candidate.name)
    actual = hashlib.sha256(data).hexdigest()
    if not isinstance(expected, str) or expected != actual:
        exp_str = expected[:12] if isinstance(expected, str) else "MISSING"
        raise RuntimeError(
            f"{candidate} SHA-256 ({actual[:12]}) does not match {manifest_path} ({exp_str})"
        )
    return data.decode("utf-8").strip()


def _build_task_card(
    *,
    task: str,
    split: str,
    seed: int,
    instruction: str,
    step_limit: int,
    host: CarrefourHost,
    first_pics: dict[str, np.ndarray],
    settings: Any,
    extra_mode_note: str = "",
) -> tuple[str, dict[str, Any]]:
    hy, hp = host.rig.get_head_gaze()
    lines = [
        "# Task card",
        "",
        f"Instruction (authoritative): {instruction!r}",
        f"Task: {task} (split: {split}, seed: {seed})",
        (
            f"Step budget: {step_limit} steps at 30 Hz ({step_limit * P.DT_S:.1f} s simulated time). "
            + (
                extra_mode_note
                or "The episode ends automatically as soon as all task objectives are satisfied or the step budget is spent."
            )
        ),
        (
            "Coordinate frame (base_link): origin at the AMR chassis center on the floor, +x straight forward "
            "into the active shelf bay, -x out to the walkway, +y to the left, +z up. "
            "Attached Dual-Bag Tote: Bag 1 at (0.26, -0.44, 0.48), Bag 2 at (0.10, -0.44, 0.48)."
        ),
        "Start pose of each 7-DoF arm (robot.home() returns to it):",
    ]
    for arm in P.ARMS:
        xyz, ang = host.start_poses[arm]
        xyz_s = ", ".join(f"{v:.3f}" for v in xyz)
        p, y, r = (round(v) + 0 for v in ang)
        lines.append(
            f"- {arm}: grasp point ({xyz_s}), pitch {p} yaw {y} roll {r}, "
            f"gripper opening {host.start_grippers[arm]:.2f}"
        )
    lines.append(
        f"Start neck gaze: yaw {math.degrees(hy):.1f} deg, pitch {math.degrees(hp):.1f} deg (+pitch looks down)."
    )
    shown = [c for c in P.CAMERAS if c in first_pics]
    if shown:
        words = "; ".join(f"{c} ({CAMERA_WORDS[c]})" for c in shown)
        lines.append(f"Pictures 1-{len(shown)} below: {words}, at the start; they stay in the conversation.")

    used: dict[str, Any] = {
        "task": task,
        "split": split,
        "seed": seed,
        "skills_enabled": bool(getattr(settings, "skills", False)),
    }
    if bool(getattr(settings, "skills", False)):
        note_md = skill(task)
        lines.extend(["", "## Notes for this task", "", note_md])
        used["skill_file"] = f"{task}.md"

    return "\n".join(lines), used


class CarrefourSession(BenchSession):
    """Mode A native closed-loop `BenchSession` spawning `hexashell.benches.carrefour.server`."""

    bench = "carrefour"
    proxy = "hexashell.benches.carrefour.proxy"
    server_module = "hexashell.benches.carrefour.server"

    def __init__(
        self,
        info: dict[str, Any],
        *,
        python: str,
        env_file: str | None = None,
        egl_device: str | None = None,
        size: int = P.IMAGE_SIZE,
    ) -> None:
        super().__init__(info, python=python, env_file=env_file, egl_device=egl_device)
        self.task, self.task_meta = P.resolve_task(str(info["task_name"]))
        raw_seed = info["eval_seed"]
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
            raise ValueError(f"eval_seed must be int, not {raw_seed!r}")
        self.seed = int(raw_seed)
        self.split = str(info.get("split") or "train")
        P.assert_split_allowed(self.split, self.seed)
        self.size = int(size)
        self.rec = None
        self.host: CarrefourHost | None = None
        self.facts: dict[str, Any] = {}
        self.first: dict[str, np.ndarray] = {}

    def record_name(self) -> str:
        return f"{self.task}_s{self.seed}"

    def labels(self) -> dict[str, Any]:
        return {"task": self.task, "seed": self.seed, "layout": self.split}

    def open(self, settings: Any, rec: Any, attach: Attach) -> None:
        self.rec = rec
        self.start_server(Path(rec.dir) / "server.log")
        opened = self.call(
            "open",
            task=self.task,
            seed=self.seed,
            split=self.split,
            size=self.size,
            record_dir=str(rec.dir),
        )
        self.facts = dict(opened["facts"])
        rec.event(
            {
                "kind": "sim_open",
                "task": self.task,
                "seed": self.seed,
                "split": self.split,
                **self.server_facts(),
            }
        )
        scene = self._scene(settings)
        self.host = CarrefourHost(
            self,
            opened["obs"],
            mode="sim",
            scene=scene,
            log=rec.event,
            attach=attach,
        )
        self.perception = scene is not None
        self.first = self.host.pictures(include_overview=True)

    def _scene(self, settings: Any):
        if not getattr(settings, "sam3_url", ""):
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

    def close(self) -> None:
        if self.host is not None:
            if self.host.scene is not None:
                try:
                    self.host.scene.close()
                except Exception:  # noqa: BLE001
                    pass
            try:
                self.host.rig.close()
            except Exception:  # noqa: BLE001
                pass
        super().close()

    def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
        assert self.host is not None
        return self.host.dispatch(name, args, kwargs)

    @property
    def instruction(self) -> str | None:
        return str(self.facts.get("instruction") or self.task_meta["instruction"])

    def start_pictures(self) -> list[tuple[str, np.ndarray]]:
        return [(cam, self.first[cam]) for cam in P.CAMERAS if cam in self.first]

    def frames(self) -> dict[str, np.ndarray]:
        if self.failure or self.host is None:
            return {}
        try:
            return self.host.pictures(include_overview=True)
        except Exception as exc:  # noqa: BLE001
            self.rec.event({"kind": "frames_failed", "error": str(exc)})
            return {}

    def over_text(self) -> str:
        if self.failure:
            return f"The episode is over: simulator failed ({self.failure})."
        if self.status.get("success"):
            return "The episode is over: all Carrefour task objectives succeeded."
        if self.step is not None and self.step_limit is not None and self.step >= self.step_limit:
            return f"The episode is over: step budget ({self.step_limit}) is spent."
        return "The episode is over."

    def card(self, settings: Any) -> tuple[str, dict[str, Any]]:
        assert self.host is not None
        return _build_task_card(
            task=self.task,
            split=self.split,
            seed=self.seed,
            instruction=str(self.instruction),
            step_limit=int(self.step_limit or self.task_meta["step_limit"]),
            host=self.host,
            first_pics=self.first,
            settings=settings,
        )

    def result_fields(self, verdict: dict | None) -> dict[str, Any]:
        del verdict
        return {
            "task": self.task,
            "seed": self.seed,
            "split": self.split,
            "instruction": self.instruction,
        }

    def report(self, finish: dict | None) -> dict[str, Any]:
        del finish
        st = self.status or {}
        keys = (
            "progress",
            "abilities",
            "placed_bags",
            "scanned_skus",
            "compliant_skus",
            "distractor_rejected",
            "local_search_ok",
            "oos_recovery_ok",
            "used_zsquat",
            "monotonic_aisle_order",
            "visited_aisles",
            "shelf_collisions",
            "crush_faults",
            "max_clamp_force_n",
            "brain_faults",
            "vla_faults",
        )
        return {k: st[k] for k in keys if k in st}


# -- Mode B (`PLUG_IN_YOUR_VLA.md` FastAPI `/act` Bridge & Session) ---------------------------------
class CarrefourChunkBridge:
    """Thread-safe step FIFO between FastAPI `POST /act` requests and a live `Episode` thread."""

    def __init__(self, first_payload: dict[str, Any], *, chunk_size: int = 30) -> None:
        self.chunk_size = int(chunk_size)
        self._cv = threading.Condition()
        self._obs: dict[str, Any] = dict(first_payload)
        self._obs_seq = 1
        self._step_fifo: deque[np.ndarray] = deque()
        self._last_q = np.asarray(first_payload["state"], dtype=np.float32).reshape(20).copy()
        self._phase_done = False
        self._finished = False
        self._abandoned = False
        self._verdict: dict[str, Any] | None = None
        self.chunks_served = 0
        self.total_steps_pushed = 0

    @property
    def over(self) -> bool:
        with self._cv:
            return self._phase_done or self._finished or self._abandoned or self._verdict is not None

    @property
    def verdict(self) -> dict[str, Any] | None:
        with self._cv:
            return None if self._verdict is None else dict(self._verdict)

    def first_obs(self) -> dict[str, Any]:
        with self._cv:
            return dict(self._obs)

    def latest_obs(self) -> dict[str, Any]:
        with self._cv:
            return dict(self._obs)

    def push_steps(self, q_rows: np.ndarray) -> None:
        arr = np.asarray(q_rows, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        with self._cv:
            for row in arr:
                r = row.reshape(20).copy()
                self._step_fifo.append(r)
                self._last_q = r
                self.total_steps_pushed += 1
            self._cv.notify_all()

    def mark_phase_done(self, *, success: bool = True) -> None:
        with self._cv:
            self._phase_done = True
            self._verdict = {"success": bool(success), "step": self.total_steps_pushed}
            self._cv.notify_all()

    def finish(self) -> None:
        with self._cv:
            self._finished = True
            if self._verdict is None:
                self._verdict = {"success": self._phase_done, "step": self.total_steps_pushed}
            self._cv.notify_all()

    def abandon(self) -> None:
        with self._cv:
            self._abandoned = True
            self._cv.notify_all()

    def next_chunk_30x20(self, payload_dict: dict[str, Any], *, timeout_s: float = 150.0) -> np.ndarray:
        deadline = time.monotonic() + float(timeout_s)
        with self._cv:
            self._obs = dict(payload_dict)
            self._obs_seq += 1
            if len(self._step_fifo) == 0 and payload_dict.get("state") is not None:
                self._last_q = np.asarray(payload_dict["state"], dtype=np.float32).reshape(20).copy()
            self._cv.notify_all()

            while True:
                if len(self._step_fifo) >= self.chunk_size:
                    rows = [self._step_fifo.popleft() for _ in range(self.chunk_size)]
                    self.chunks_served += 1
                    self._cv.notify_all()
                    return np.stack(rows, axis=0).astype(np.float32)

                if self._phase_done or self._finished or self._abandoned:
                    if len(self._step_fifo) > 0:
                        rem = [self._step_fifo.popleft() for _ in range(len(self._step_fifo))]
                        pad_n = self.chunk_size - len(rem)
                        rows = rem + [self._last_q.copy() for _ in range(pad_n)]
                        self.chunks_served += 1
                        return np.stack(rows, axis=0).astype(np.float32)
                    cur_state = np.asarray(
                        payload_dict.get("state") if payload_dict.get("state") is not None else self._last_q,
                        dtype=np.float32,
                    ).reshape(20)
                    self.chunks_served += 1
                    return np.repeat(cur_state[None, :], self.chunk_size, axis=0).astype(np.float32)

                left = deadline - time.monotonic()
                if left <= 0:
                    cur_state = np.asarray(
                        payload_dict.get("state") if payload_dict.get("state") is not None else self._last_q,
                        dtype=np.float32,
                    ).reshape(20)
                    self.chunks_served += 1
                    return np.repeat(cur_state[None, :], self.chunk_size, axis=0).astype(np.float32)
                self._cv.wait(min(0.5, left))


class CarrefourActSession(Session):
    """Mode B `Session` backing `POST /act` requests via `CarrefourChunkBridge`."""

    bench = "carrefour"
    proxy = "hexashell.benches.carrefour.proxy"
    deadline_budgets = 2

    def __init__(self, bridge: CarrefourChunkBridge, info: dict[str, Any]) -> None:
        super().__init__(info)
        self.bridge = bridge
        raw_task = str(info.get("task_name") or P.resolve_task_from_instruction(str(info.get("instruction") or "")))
        self.task, self.task_meta = P.resolve_task(raw_task)
        raw_seed = info.get("eval_seed", 100)
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
            raise ValueError(f"eval_seed must be int, not {raw_seed!r}")
        self.seed = int(raw_seed)
        self.split = str(info.get("split") or "train")
        P.assert_split_allowed(self.split, self.seed)
        self._phase = str(info.get("phase") or "")
        self._instruction = str(info.get("instruction") or self.task_meta["instruction"])
        self.rec = None
        self.host: CarrefourHost | None = None
        self.first: dict[str, np.ndarray] = {}

    def record_name(self) -> str:
        tag = self._phase.replace(":", "_").replace(" ", "_") if self._phase else self.task
        return f"act_{tag}_s{self.seed}"

    def labels(self) -> dict[str, Any]:
        return {"task": self.task, "seed": self.seed, "layout": self.split}

    def open(self, settings: Any, rec: Any, attach: Attach) -> None:
        self.rec = rec
        first_obs = self.bridge.first_obs()
        scene = self._scene(settings)
        self.host = CarrefourHost(
            self,
            first_obs,
            mode="act",
            scene=scene,
            log=rec.event,
            attach=attach,
        )
        self.perception = scene is not None
        self.first = self.host.pictures()

    def _scene(self, settings: Any):
        if not getattr(settings, "sam3_url", ""):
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

    def conclude(self, timeout_s: float) -> dict[str, Any] | None:
        del timeout_s
        self.bridge.finish()
        v = self.bridge.verdict or {}
        return {
            "success": bool(v.get("success", False)),
            "step": self.step,
            "step_limit": self.step_limit,
        }

    def close(self) -> None:
        if self.host is not None:
            if self.host.scene is not None:
                try:
                    self.host.scene.close()
                except Exception:  # noqa: BLE001
                    pass
            try:
                self.host.rig.close()
            except Exception:  # noqa: BLE001
                pass
        self.bridge.finish()

    @property
    def over(self) -> bool:
        return self.bridge.over or (self.host is not None and self.host.step >= self.step_limit)

    @property
    def verdict(self) -> dict[str, Any] | None:
        return self.bridge.verdict

    def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
        assert self.host is not None
        return self.host.dispatch(name, args, kwargs)

    @property
    def step(self) -> int:
        return 0 if self.host is None else int(self.host.step)

    @property
    def step_limit(self) -> int:
        return 180 if self._phase.startswith(("pick:", "place:")) else int(self.task_meta["step_limit"])

    @property
    def instruction(self) -> str:
        return self._instruction

    def start_pictures(self) -> list[tuple[str, np.ndarray]]:
        return [(cam, self.first[cam]) for cam in P.CAMERAS if cam in self.first]

    def frames(self) -> dict[str, np.ndarray]:
        if self.host is None:
            return {}
        try:
            return self.host.pictures()
        except Exception:  # noqa: BLE001
            return {}

    def over_text(self) -> str:
        return "The /act phase trajectory is queued."

    def card(self, settings: Any) -> tuple[str, dict[str, Any]]:
        assert self.host is not None
        mode_note = (
            "Mode B (/act chunk microservice): queue a complete, collision-free pick-and-extract "
            "(up to <= 150 steps: open -> pre-grasp -> straddle -> gentle clamp -> +3.5 cm lift -> -25 cm walkway retract) "
            "or `robot.place_bag('<Bag 1|Bag 2>')` in ONE concise Python cell so `[30, 20]` chunks stream immediately."
        )
        return _build_task_card(
            task=self.task,
            split=self.split,
            seed=self.seed,
            instruction=self.instruction,
            step_limit=self.step_limit,
            host=self.host,
            first_pics=self.first,
            settings=settings,
            extra_mode_note=mode_note,
        )

    def result_fields(self, verdict: dict | None) -> dict[str, Any]:
        del verdict
        return {
            "task": self.task,
            "seed": self.seed,
            "split": self.split,
            "phase": self._phase,
            "instruction": self.instruction,
        }
