"""Unix-socketpair RPC server (`python -m hexashell.benches.carrefour.server <fd>`) for Mode A."""

from __future__ import annotations

import os
import socket
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]


class CarrefourSimServer:
    def __init__(self) -> None:
        self.sim = None

    def status(self) -> dict[str, Any]:
        return self.sim.status() if self.sim is not None else {}

    def close(self) -> dict[str, Any]:
        if self.sim is not None:
            self.sim.close()
            self.sim = None
        return {}

    def handle(self, op: str, args: dict[str, Any]) -> dict[str, Any]:
        from ...errors import Refused
        from .sim import CarrefourSim

        if op == "open":
            self.close()
            self.sim = CarrefourSim(
                task=str(args["task"]),
                seed=int(args["seed"]),
                split=str(args.get("split") or "train"),
                size=int(args.get("size", 448)),
                record_dir=args.get("record_dir"),
            )
            return {"facts": self.sim.facts, "obs": self.sim.observe()}

        if op == "close":
            return self.close()

        if self.sim is None:
            raise Refused("CarrefourSim is not open")

        if op == "observe":
            obs = self.sim.observe(
                args.get("cams"),
                robot_mask=bool(args.get("robot_mask", True)),
                include_overview=bool(args.get("include_overview", True)),
            )
            return {"obs": obs}

        if op == "step_chunk":
            info = self.sim.step_chunk_20d(
                args["q_rows"],
                grip_raw_targets=args.get("grip_raw_targets"),
                label=str(args.get("label") or "step_chunk"),
            )
            return {"obs": self.sim.observe(), "chunk_info": info}

        if op == "tool_action":
            action = str(args["action"])
            kw = {k: v for k, v in args.items() if k != "action"}
            res = self.sim.tool_action(action, **kw)
            return {"obs": self.sim.observe(), "result": res}

        raise Refused(f"Unknown Carrefour server op {op!r}")


def serve(sock: socket.socket) -> None:
    from ...errors import Refused
    from .. import wire

    srv = CarrefourSimServer()
    try:
        while True:
            try:
                req = wire.recv(sock)
            except wire.WireError:
                break
            if not isinstance(req, dict):
                break
            op = str(req.get("op") or "")
            args = dict(req.get("args") or {})
            t0 = time.monotonic()
            try:
                payload = srv.handle(op, args)
                wire.send(
                    sock,
                    {
                        "ok": True,
                        **payload,
                        "status": srv.status(),
                        "seconds": round(time.monotonic() - t0, 4),
                    },
                )
            except Refused as exc:
                wire.send(
                    sock,
                    {
                        "ok": False,
                        "kind": "refused",
                        "error": str(exc),
                        "status": srv.status(),
                    },
                )
            except ValueError as exc:
                wire.send(
                    sock,
                    {
                        "ok": False,
                        "kind": "refused",
                        "error": f"ValueError: {exc}",
                        "status": srv.status(),
                    },
                )
            except Exception as exc:  # noqa: BLE001
                wire.send(
                    sock,
                    {
                        "ok": False,
                        "kind": "crash",
                        "error": f"{type(exc).__name__}: {exc}",
                        "trace": traceback.format_exc(),
                        "status": srv.status(),
                    },
                )
            if op == "close":
                break
    finally:
        srv.close()


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    os.environ.setdefault("MUJOCO_GL", "egl")
    from .. import egl

    egl.pin(os.environ.get("HEXA_EGL_DEVICE"))
    bench_dir = os.environ.get("CARREFOUR_BENCH_DIR")
    if bench_dir and os.path.isdir(bench_dir):
        sys.path.insert(0, bench_dir)
    else:
        for cand in (
            ROOT / "physical-ai" / "Carrefour" / "vla-benchmarks",
            ROOT.parent / "physical-ai" / "Carrefour" / "vla-benchmarks",
        ):
            if cand.is_dir():
                sys.path.insert(0, str(cand))
                break

    fd = int(args[0])
    with socket.socket(fileno=fd) as sock:
        serve(sock)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
