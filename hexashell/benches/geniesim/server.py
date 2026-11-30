"""CoRobot WebSocket + MsgPack policy server for GenieSim 3.5 / 3.6 manipulation tasks.

Usage:
    HEXASHELL_GENIESIM_SPLIT=train python -m hexashell.benches.geniesim.server \
        --listen 0.0.0.0:8999 --results runs/geniesim_phase2_noskills
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
import websockets
import yaml

from ...runtime.episode import Episode, Settings
from . import protocol as P
from .session import GenieSimBridge, GenieSimSession, hold_still_reply


def _to_plain(obj: Any) -> Any:
    """Recursively convert numpy arrays and scalars to plain Python lists/numbers for msgpack."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    return obj


def _unpack_array(obj: Any) -> Any:
    if isinstance(obj, dict):
        if b"__ndarray__" in obj:
            return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
        if b"__npgeneric__" in obj:
            return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


def unpack_msgpack(data: bytes) -> dict[str, Any]:
    return msgpack.unpackb(data, object_hook=_unpack_array, raw=False)


def pack_msgpack(payload: dict[str, Any]) -> bytes:
    return msgpack.packb(_to_plain(payload), use_bin_type=True)


def is_probe_payload(params: dict[str, Any]) -> bool:
    """Detect synthetic ``geniesim benchmark check-inference`` probe payloads."""
    task = str(params.get("task_name") or "")
    if task == "pick_object_absolute_position":
        return True
    try:
        P.resolve_task(task)
        return False
    except ValueError:
        return True


class GenieSimServer:
    """Manages active GenieSim episodes over the CoRobot WebSocket protocol."""

    def __init__(
        self,
        *,
        cfg: dict[str, Any],
        result_dir: Path,
        split: str = "train",
        instance_ids: list[int] | None = None,
        seed: int | None = None,
        poll_s: float = 95.0,
        cfg_path: str | None = None,
    ):
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train', 'val', or 'test', got {split!r}")
        self.cfg_path = cfg_path
        self.cfg = dict(cfg)
        self.result_dir = Path(result_dir)
        self.result_dir.mkdir(parents=True, exist_ok=True)
        self.split = split
        if instance_ids:
            for _x in instance_ids:
                if isinstance(_x, bool):
                    raise ValueError("instance_ids elements must be int, not bool")
        if isinstance(seed, bool):
            raise ValueError("seed must be int, not bool")
        self.explicit_instances = [int(x) for x in instance_ids] if instance_ids else None
        self.seed = int(seed if seed is not None else P.SPLIT_SEEDS[split])
        self.poll_s = float(poll_s)
        self._lock = threading.Lock()
        self._active: dict[str, tuple[GenieSimBridge, threading.Thread, str]] = {}
        self._episode_counter = 0
        self._task_run_indices: dict[str, int] = {}

    def resolve_instance_id(self, task_name: str, params: dict[str, Any], run_idx: int) -> int:
        if "scene_instance_id" in params and params["scene_instance_id"] is not None:
            raw_iid = params["scene_instance_id"]
            if isinstance(raw_iid, bool):
                raise ValueError("scene_instance_id must be int, not bool")
            iid = int(raw_iid)
        else:
            allowed = self.explicit_instances or list(P.allowed_instances(task_name, self.split))
            if run_idx < len(allowed):
                iid = int(allowed[run_idx])
            else:
                iid = int(allowed[run_idx % len(allowed)])
        P.assert_split_allowed(self.split, task_name, iid)
        return iid

    def handle_infer(self, payload: dict[str, Any]) -> dict[str, Any]:
        params = payload.get("params") or {}
        if is_probe_payload(params):
            return hold_still_reply(params, chunk=5)

        raw_task = str(params.get("task_name") or "")
        canon_task, meta = P.resolve_task(raw_task)
        prompt = str(params.get("prompt") or "")

        with self._lock:
            run_idx = self._task_run_indices.get(canon_task, 0)
            entry = self._active.get(canon_task)
            if entry is not None:
                bridge, thread, prev_prompt = entry
                if bridge.over or (prompt and prev_prompt and prompt != prev_prompt):
                    bridge.abandon()
                    self._active.pop(canon_task, None)
                    run_idx += 1
                    self._task_run_indices[canon_task] = run_idx
                    entry = None

            if entry is None:
                if params.get("episode_done"):
                    reply = hold_still_reply(params, chunk=1)
                    reply["result"]["episode_done"] = True
                    return reply
                iid = self.resolve_instance_id(canon_task, params, run_idx)
                bridge = GenieSimBridge(params, poll_s=self.poll_s)
                self._episode_counter += 1
                info = {
                    "task_name": canon_task,
                    "sub_task_name": meta["sub_task"],
                    "scene_instance_id": iid,
                    "episode_idx": run_idx,
                    "eval_seed": self.seed,
                    "split": self.split,
                }
                thread = threading.Thread(
                    target=self._run_episode,
                    args=(bridge, info),
                    name=f"geniesim-ep-{self._episode_counter}-{meta['sub_task']}-i{iid}",
                    daemon=True,
                )
                self._active[canon_task] = (bridge, thread, prompt)
                thread.start()
            else:
                bridge, thread, _ = entry
                bridge.offer_obs(params)

        reply = bridge.next_reply(params)
        if params.get("episode_done") or bridge.over:
            with self._lock:
                if canon_task in self._active:
                    self._active.pop(canon_task, None)
                    self._task_run_indices[canon_task] = self._task_run_indices.get(canon_task, 0) + 1
            thread.join(timeout=15.0)
        return reply

    def _run_episode(self, bridge: GenieSimBridge, info: dict[str, Any]) -> None:
        try:
            live_cfg = load_config(self.cfg_path) if self.cfg_path else self.cfg
            settings = Settings.from_config(live_cfg)
            session = GenieSimSession(bridge, info)
            ep = Episode(session, settings, self.result_dir)
            ep.run()
        except Exception:  # noqa: BLE001
            print(f"[GenieSimServer] episode failed:\n{traceback.format_exc()}", flush=True)
        finally:
            bridge.finish()


    async def close_all(self) -> None:
        """Abandon and join any active episode threads when the simulator disconnects."""
        to_join: list[threading.Thread] = []
        with self._lock:
            for canon_task, (bridge, thread, _) in list(self._active.items()):
                bridge.abandon()
                to_join.append(thread)
                self._task_run_indices[canon_task] = self._task_run_indices.get(canon_task, 0) + 1
            self._active.clear()
        loop = asyncio.get_running_loop()
        for t in to_join:
            await loop.run_in_executor(None, lambda th=t: th.join(timeout=15.0))


async def _ws_handler(websocket, server: GenieSimServer) -> None:
    peer = websocket.remote_address
    print(f"[GenieSimServer] client connected: {peer}", flush=True)
    loop = asyncio.get_running_loop()
    try:
        async for message in websocket:
            if isinstance(message, str):
                payload = json.loads(message)
            else:
                payload = unpack_msgpack(message)
            try:
                reply = await loop.run_in_executor(None, server.handle_infer, payload)
            except Exception as exc:  # noqa: BLE001
                tb = traceback.format_exc()
                print(f"[GenieSimServer] error handling request:\n{tb}", flush=True)
                reply = {"error": f"{type(exc).__name__}: {exc}"}
            await websocket.send(pack_msgpack(reply))
    except websockets.ConnectionClosed:
        pass
    finally:
        await server.close_all()
    print(f"[GenieSimServer] client disconnected: {peer}", flush=True)


async def serve_async(host: str, port: int, server: GenieSimServer) -> None:
    async with websockets.serve(
        lambda ws: _ws_handler(ws, server),
        host,
        port,
        compression=None,
        max_size=None,
        ping_interval=20,
        ping_timeout=60,
    ):
        print(
            f"[GenieSimServer] listening on ws://{host}:{port} "
            f"(split={server.split}, results={server.result_dir})",
            flush=True,
        )
        await asyncio.Future()


def load_config(path: str | None) -> dict[str, Any]:
    root = Path(__file__).resolve().parents[3]
    if not path:
        for candidate in (root / "deploy.yml", root / "config" / "benches.yml"):
            if candidate.exists():
                raw = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
                return dict(raw.get("hexashell") or raw)
        return {}
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix in (".yml", ".yaml"):
        raw = yaml.safe_load(text) or {}
        return dict(raw.get("hexashell") or raw)
    return dict(json.loads(text))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="HexaShell CoRobot WebSocket server for GenieSim 3.5 / 3.6")
    ap.add_argument("--listen", default="0.0.0.0:8999", help="host:port to listen on (default: 0.0.0.0:8999)")
    ap.add_argument("--config", default=None, help="Path to deploy.yml or JSON config file")
    ap.add_argument(
        "--results",
        default=os.environ.get("HEXASHELL_RESULT_DIR") or "runs/geniesim",
        help="Directory to store episode records",
    )
    ap.add_argument(
        "--split",
        default=os.environ.get("HEXASHELL_GENIESIM_SPLIT") or "train",
        choices=("train", "val", "test"),
        help="Split guardrail ('train', 'val', or 'test')",
    )
    ap.add_argument(
        "--instance-ids",
        default=os.environ.get("HEXASHELL_GENIESIM_INSTANCE_IDS") or "",
        help="Explicit comma-separated scene_instance_ids passed to --benchmark.instance_ids",
    )
    ap.add_argument("--seed", type=int, default=None, help="Evaluation seed recorded in result.json")
    ap.add_argument("--poll-s", type=float, default=95.0, help="Hold-chunk heartbeat interval while LLM thinks (s)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    inst_ids = [int(x) for x in args.instance_ids.split(",") if x.strip()] if args.instance_ids.strip() else None
    server = GenieSimServer(
        cfg=cfg,
        result_dir=Path(args.results),
        split=args.split,
        instance_ids=inst_ids,
        seed=args.seed,
        poll_s=args.poll_s,
        cfg_path=args.config,
    )
    host, port_str = args.listen.rsplit(":", 1)
    asyncio.run(serve_async(host, int(port_str), server))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
