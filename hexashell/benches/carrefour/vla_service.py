"""`PLUG_IN_YOUR_VLA.md`-compliant HTTP `/health` & `/act` microservice for HexaShell `gemini-4`."""

from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field, replace
import http.server
import json
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any, Dict, List, Optional

import numpy as np

from ...runtime.episode import Episode, Settings
from ..run import load_config as load_settings_yaml
from . import protocol as P
from .session import CarrefourActSession, CarrefourChunkBridge

ROOT = Path(__file__).resolve().parents[3]

try:
    from fastapi import FastAPI
    from pydantic import BaseModel

    _HAS_FASTAPI = True
except Exception:  # noqa: BLE001
    FastAPI = None  # type: ignore[assignment]
    BaseModel = object  # type: ignore[assignment]
    _HAS_FASTAPI = False


if _HAS_FASTAPI:

    class CarrefourActPayload(BaseModel):  # type: ignore[misc]
        instruction: str
        top: List[Any]
        left: List[Any]
        right: List[Any]
        state: List[float]
        ctrl_freqs: List[float] = [30.0]
        head_state: Optional[List[float]] = None
        base_pose: Optional[List[float]] = None
        episode_id: Optional[str] = None
        phase: Optional[str] = None

else:

    @dataclass
    class CarrefourActPayload:
        instruction: str
        top: List[Any]
        left: List[Any]
        right: List[Any]
        state: List[float]
        ctrl_freqs: List[float] = field(default_factory=lambda: [30.0])
        head_state: Optional[List[float]] = None
        base_pose: Optional[List[float]] = None
        episode_id: Optional[str] = None
        phase: Optional[str] = None


def parse_seed_from_episode_id(episode_id: str | None, *, default_seed: int) -> int:
    """Extract integer seed from `episode_id` (e.g. `config_d_s100`, `rollout_video_s100`, `ep_s0`)."""
    if not episode_id:
        return int(default_seed)
    text = str(episode_id)
    for pat in (r"(?:^|[_-])s(\d+)(?:\b|[_-])", r"seed[_=-]?(\d+)", r"mission_(\d+)"):
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            return int(m.group(1))
    return int(default_seed)


def _payload_to_dict(payload: CarrefourActPayload | dict[str, Any]) -> dict[str, Any]:
    if isinstance(payload, dict):
        return dict(payload)
    if hasattr(payload, "model_dump"):
        return payload.model_dump()  # type: ignore[no-any-return]
    return asdict(payload)  # type: ignore[arg-type]


class HexaShellCarrefourPolicy:
    """Manages active `Episode` worker threads keyed by `(episode_id, phase/instruction)`."""

    def __init__(
        self,
        *,
        settings: Settings,
        backend_name: str = "hexashell_gemini4_noskills",
        split: str = "train",
        allow_test: bool = False,
        results_dir: Path | str | None = None,
        default_seed: int | None = None,
        chunk_timeout_s: float = 55.0,
    ) -> None:
        split_norm = str(split or "train").strip().lower()
        if split_norm not in P.SPLIT_SEEDS:
            raise ValueError(f"Invalid split {split!r}; expected one of {tuple(P.SPLIT_SEEDS)}")
        if split_norm == "test" and not allow_test:
            raise RuntimeError("SAFETY BLOCK: --split test requires --allow-test")

        self.settings = settings
        self.backend_name = str(backend_name)
        self.split = split_norm
        self.allow_test = bool(allow_test)
        self.default_seed = (
            int(default_seed) if default_seed is not None else int(P.SPLIT_SEEDS[self.split][0])
        )
        P.assert_split_allowed(self.split, self.default_seed)

        self.results_dir = Path(results_dir) if results_dir is not None else (ROOT / "runs" / "carrefour_act")
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_timeout_s = float(chunk_timeout_s)

        self._lock = threading.Lock()
        self._active_key: tuple[str, str] | None = None
        self._active_bridge: CarrefourChunkBridge | None = None
        self._active_thread: threading.Thread | None = None

    def _stop_active_locked(self) -> tuple[CarrefourChunkBridge | None, threading.Thread | None]:
        br, th = self._active_bridge, self._active_thread
        self._active_key = None
        self._active_bridge = None
        self._active_thread = None
        if br is not None:
            br.finish()
        return br, th

    def close_all(self, timeout_s: float = 20.0) -> None:
        with self._lock:
            _, th = self._stop_active_locked()
        if th is not None and th.is_alive():
            th.join(timeout=timeout_s)

    def health_dict(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": self.backend_name,
            "model": self.settings.model,
            "skills_enabled": bool(self.settings.skills),
            "split": self.split,
            "action_space": "joint20d",
            "chunk_shape": [30, 20],
        }

    def step_or_plan_chunk(self, payload: CarrefourActPayload | dict[str, Any]) -> np.ndarray:
        pdict = _payload_to_dict(payload)
        seed = parse_seed_from_episode_id(pdict.get("episode_id"), default_seed=self.default_seed)
        if seed in P.SPLIT_SEEDS["test"] and not self.allow_test:
            raise RuntimeError(
                f"SAFETY BLOCK: held-out test seed={seed} rejected on /act without --split test --allow-test"
            )
        P.assert_split_allowed(self.split, seed)

        ep_id = str(pdict.get("episode_id") or f"act_s{seed}")
        phase_key = str(pdict.get("phase") or pdict.get("instruction") or "").strip()
        key = (ep_id, phase_key)

        old_thread: threading.Thread | None = None
        with self._lock:
            if self._active_key != key or self._active_bridge is None:
                _, old_thread = self._stop_active_locked()
                bridge = CarrefourChunkBridge(pdict, chunk_size=30)
                task_name = P.resolve_task_from_instruction(
                    f"{pdict.get('phase') or ''} {pdict.get('instruction') or ''}"
                )
                session = CarrefourActSession(
                    bridge,
                    {
                        "task_name": task_name,
                        "eval_seed": seed,
                        "split": self.split,
                        "phase": pdict.get("phase") or "",
                        "instruction": pdict.get("instruction") or "",
                    },
                )

                def _run_ep() -> None:
                    try:
                        act_turns = min(int(self.settings.max_turns), 4)
                        act_settings = replace(self.settings, max_turns=max(1, act_turns))
                        ep = Episode(session, act_settings, self.results_dir)
                        ep.run()
                    finally:
                        bridge.finish()

                th = threading.Thread(target=_run_ep, name=f"carrefour-act-{ep_id}", daemon=True)
                self._active_key = key
                self._active_bridge = bridge
                self._active_thread = th
                th.start()
            else:
                bridge = self._active_bridge

        if old_thread is not None and old_thread.is_alive():
            old_thread.join(timeout=15.0)

        chunk = bridge.next_chunk_30x20(pdict, timeout_s=self.chunk_timeout_s)
        chunk = np.asarray(chunk, dtype=np.float32)
        if chunk.shape != (30, 20) or not np.all(np.isfinite(chunk)):
            fallback = np.asarray(pdict["state"], dtype=np.float32).reshape(20)
            chunk = np.repeat(fallback[None, :], 30, axis=0)
        return chunk


def create_app(policy: HexaShellCarrefourPolicy):
    if not _HAS_FASTAPI:
        return None

    @asynccontextmanager
    async def _lifespan(_app: Any):
        try:
            yield
        finally:
            policy.close_all()

    fastapi_app = FastAPI(
        title="HexaShell gemini-4 Carrefour VLA Service",
        version="0.1.0",
        lifespan=_lifespan,
    )
    fastapi_app.state.router = policy
    fastapi_app.state.backend_name = policy.backend_name
    fastapi_app.state.settings = policy.settings
    fastapi_app.state.split = policy.split

    @fastapi_app.get("/health")
    def health() -> Dict[str, Any]:
        return fastapi_app.state.router.health_dict()

    @fastapi_app.post("/act")
    def act(payload: CarrefourActPayload) -> List[List[float]]:
        chunk_30x20 = fastapi_app.state.router.step_or_plan_chunk(payload)
        assert chunk_30x20.shape == (30, 20) and np.all(np.isfinite(chunk_30x20))
        return chunk_30x20.astype(np.float32).tolist()

    return fastapi_app


# Default module-level `app` when FastAPI is installed
app = (
    create_app(
        HexaShellCarrefourPolicy(
            settings=Settings(),
            backend_name="hexashell_gemini4_noskills",
            split="train",
            allow_test=False,
        )
    )
    if _HAS_FASTAPI
    else None
)


def _serve_stdlib_http(policy: HexaShellCarrefourPolicy, host: str, port: int) -> None:
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            del fmt, args

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") == "/health":
                self._send_json(200, policy.health_dict())
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/") != "/act":
                self._send_json(404, {"error": "not found"})
                return
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            try:
                chunk = policy.step_or_plan_chunk(body)
                self._send_json(200, chunk.astype(np.float32).tolist())
            except Exception as exc:  # noqa: BLE001
                self._send_json(400, {"error": str(exc)})

    srv = http.server.ThreadingHTTPServer((host, port), _Handler)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        policy.close_all()


def build_policy_from_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, HexaShellCarrefourPolicy]:
    ap = argparse.ArgumentParser(description="HexaShell gemini-4 Carrefour /act HTTP microservice")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8020)
    ap.add_argument("--name", default="hexashell_gemini4_noskills")
    ap.add_argument("--config", default=str(ROOT / "config" / "carrefour_vertex.yml"))
    ap.add_argument("--split", choices=["train", "val", "test"], default="train")
    ap.add_argument("--allow-test", action="store_true", help="Required safety flag when --split test is used")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--results", default=str(ROOT / "runs" / "carrefour_act"))
    ap.add_argument("--chunk-timeout-s", type=float, default=150.0)
    args = ap.parse_args(argv)

    if args.split == "test" and not args.allow_test:
        raise RuntimeError("SAFETY BLOCK: --split test requires --allow-test")

    cfg = load_settings_yaml(args.config)
    cfg.setdefault("max_turns", 6)
    settings = Settings.from_config(cfg)
    if "HEXASHELL_SKILLS" in os.environ:
        settings.skills = os.environ["HEXASHELL_SKILLS"].strip().lower() in ("1", "true", "yes", "on")

    pol = HexaShellCarrefourPolicy(
        settings=settings,
        backend_name=args.name,
        split=args.split,
        allow_test=args.allow_test,
        results_dir=Path(args.results),
        default_seed=args.seed,
        chunk_timeout_s=args.chunk_timeout_s,
    )
    return args, pol


def main(argv: list[str] | None = None) -> int:
    args, pol = build_policy_from_args(argv)
    if _HAS_FASTAPI:
        import uvicorn

        srv_app = create_app(pol)
        uvicorn.run(srv_app, host=args.host, port=args.port)
    else:
        _serve_stdlib_http(pol, args.host, args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
