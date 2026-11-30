#!/usr/bin/env python3
"""Real-Time Carrefour Mode A & Mode B Benchmark Visualizer (1.0x Wall-Clock Paced).

Serves an interactive web UI on port 18775 (configurable via --port) that:
1. Replays any Mode A or Mode B episode from runs/carrefour/ at strict 1.0x real-time
   speed (playbackRate locked to 1.0) with synchronized Model <-> Benchmark turn-by-turn
   dialogue, Python tool_calls, benchmark outputs, and multi-camera views.
2. Launches and streams live Mode A or Mode B episodes on sugnet-dm05-genie-vm over SSE
   so you can watch the model instruct the robot and inspect every response in real time.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import posixpath
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CARREFOUR_RUNS = ROOT / "runs" / "carrefour"
SSH_KEY = "/usr/local/google/home/sugnet/.ssh/google_compute_engine"
VM_HOST = os.environ.get("CARREFOUR_VM_HOST", "136.111.113.33")
VM_USER = os.environ.get("CARREFOUR_VM_USER", "sugnet")

LIVE_RUNS: dict[str, dict[str, Any]] = {}
LIVE_LOCK = threading.Lock()


SSH_CTL = "/tmp/carrefour_ssh_mux_%r_%h_%p"


def _ssh_cmd(remote_cmd: str, timeout: int = 15) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "ssh",
            "-F",
            "/dev/null",
            "-i",
            SSH_KEY,
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=8",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "ControlMaster=auto",
            "-o",
            f"ControlPath={SSH_CTL}",
            "-o",
            "ControlPersist=120",
            f"{VM_USER}@{VM_HOST}",
            remote_cmd,
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _discover_episodes() -> list[dict[str, Any]]:
    episodes: list[dict[str, Any]] = []
    # Full Mode B 5-SKU mission rollouts (4-panel 1920x1080 + Brain<->VLA tool traces)
    for label, skills, sub in (
        ("Mode B /act (skills=true)", True, "hexashell_gemini4_skills"),
        ("Mode B /act (skills=false)", False, "hexashell_gemini4_noskills"),
    ):
        vdir = CARREFOUR_RUNS / "vla_outputs" / sub
        mp4 = vdir / "carrefour_5sku_4panel_rollout.mp4"
        if mp4.exists():
            episodes.append(
                {
                    "id": f"vla_outputs/{sub}",
                    "group": label,
                    "mode": "mode_b",
                    "skills": skills,
                    "name": f"full_5sku_mode_b_{'skills' if skills else 'noskills'}",
                    "task": "FULL 5-SKU Mode B Mission (4-Panel Rollout)",
                    "seed": 0,
                    "success": False,
                    "progress": 0.83,
                    "turns": 10,
                    "step": 600,
                    "step_limit": 600,
                    "seconds": 30.0,
                    "videos": {"4panel": f"/media/vla_outputs/{sub}/carrefour_5sku_4panel_rollout.mp4"},
                }
            )

    sources = [
        ("Mode A (skills=true)", "mode_a", True, CARREFOUR_RUNS / "carrefour_stage3_test_skills"),
        ("Mode A (skills=false)", "mode_a", False, CARREFOUR_RUNS / "carrefour_stage3_test_noskills"),
        ("Mode B /act (skills=true)", "mode_b", True, CARREFOUR_RUNS / "carrefour_stage3_test_skills" / "act_episodes"),
        ("Mode B /act (skills=false)", "mode_b", False, CARREFOUR_RUNS / "carrefour_stage3_test_noskills" / "act_episodes"),
    ]
    for label, mode, skills, base in sources:
        if not base.exists():
            continue
        for ep_dir in sorted(base.iterdir()):
            if not ep_dir.is_dir() or ep_dir.name == "act_episodes":
                continue
            rj = ep_dir / "result.json"
            if not rj.exists():
                continue
            try:
                res = json.loads(rj.read_text(encoding="utf-8"))
            except Exception:
                continue
            rel = ep_dir.relative_to(CARREFOUR_RUNS).as_posix()
            videos: dict[str, str] = {}
            for vname, vpath in (
                ("4panel", ep_dir / "rollout_4panel.mp4"),
                ("tiled", ep_dir / "rollout_tiled.mp4"),
                ("head", ep_dir / "sim_video" / "head.mp4"),
                ("right_wrist", ep_dir / "sim_video" / "right_wrist.mp4"),
                ("left_wrist", ep_dir / "sim_video" / "left_wrist.mp4"),
                ("overview", ep_dir / "sim_video" / "overview.mp4"),
            ):
                if vpath.exists():
                    videos[vname] = f"/media/{vpath.relative_to(CARREFOUR_RUNS).as_posix()}"
            if not videos:
                continue
            task_name = res.get("task", ep_dir.name)
            if mode == "mode_b":
                task_name = f"{task_name} [1s /act chunk]"
            episodes.append(
                {
                    "id": rel,
                    "group": label,
                    "mode": mode,
                    "skills": skills,
                    "name": ep_dir.name,
                    "task": task_name,
                    "seed": res.get("seed", 0),
                    "success": bool(res.get("success", False)),
                    "progress": float(res.get("progress") or 0.0),
                    "turns": int(res.get("turns") or 0),
                    "step": int(res.get("step") or 0),
                    "step_limit": int(res.get("step_limit") or 0),
                    "seconds": float(res.get("seconds") or 0.0),
                    "videos": videos,
                }
            )
    return episodes


def _parse_transcript(ep_dir: Path) -> list[dict[str, Any]]:
    tr_path = ep_dir / "transcript.json"
    if not tr_path.exists():
        # Fallback to Mode B carrefour_tool_traces.jsonl for full 5-SKU Mode B rollout
        trace_path = ep_dir / "carrefour_tool_traces.jsonl"
        if not trace_path.exists():
            return []
        turns: list[dict[str, Any]] = [
            {
                "seq": 0,
                "turn": 0,
                "role": "benchmark_obs",
                "label": "Mission Card · Carrefour 5-SKU Multi-Order Benchmark (Mode B)",
                "text": (
                    "Instruction (authoritative): Execute the full 5-SKU multi-order Carrefour dry-grocery mission "
                    "across Aisle_10 and Aisle_11 in a single monotonic pass (Order 1 -> Bag 1: CHOCO CROUSTI 750g, "
                    "SUCRE PUR CANNE 1kg on shadowed Tier 1; Order 2 -> Bag 2: LU PETIT BEURRE 200g occluded behind "
                    "upright, SUCRE EN MORCEAUX 500g OOS -> substitute SUCRE EN POUDRE 500g; reject distractor FARINE DE BLE 1kg)."
                ),
                "code": "",
            }
        ]
        lines = [l for l in trace_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not lines:
            return turns
        rec = json.loads(lines[0])
        for i, call in enumerate(rec.get("tool_trace", []), start=1):
            tname = call.get("tool_name", "tool")
            turns.append(
                {
                    "seq": len(turns),
                    "turn": i,
                    "role": "model_action",
                    "label": f"Step {i} · Brain -> VLA ({tname})",
                    "text": "",
                    "code": json.dumps(call.get("payload", {}), indent=2),
                }
            )
            turns.append(
                {
                    "seq": len(turns),
                    "turn": i,
                    "role": "benchmark_result",
                    "label": f"Step {i} · Outcome ({call.get('attribution', '')})",
                    "text": f"ok={call.get('ok')}  attribution={call.get('attribution')}",
                    "code": "",
                }
            )
        return turns
    raw = json.loads(tr_path.read_text(encoding="utf-8"))
    turns: list[dict[str, Any]] = []
    turn_idx = 0
    for msg in raw:
        role = msg.get("role", "")
        if role == "system":
            continue
        if role == "user":
            content = msg.get("content", "")
            text_parts: list[str] = []
            img_count = 0
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict):
                        if part.get("type") == "text":
                            text_parts.append(str(part.get("text", "")))
                        elif part.get("type") == "image_url":
                            img_count += 1
            else:
                text_parts.append(str(content))
            txt = "\n".join(p for p in text_parts if p).strip()
            if txt or img_count:
                turns.append(
                    {
                        "seq": len(turns),
                        "turn": turn_idx,
                        "role": "benchmark_obs",
                        "label": f"Benchmark Observation ({img_count} camera frame{'s' if img_count != 1 else ''})",
                        "text": txt[:2400],
                        "code": "",
                    }
                )
        elif role == "assistant":
            turn_idx += 1
            text = str(msg.get("content") or "").strip()
            tcs = msg.get("tool_calls") or []
            code_blocks: list[str] = []
            for tc in tcs:
                fn = tc.get("function") or {}
                args_raw = fn.get("arguments", "")
                try:
                    parsed = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
                    if isinstance(parsed, dict) and "code" in parsed:
                        code_blocks.append(str(parsed["code"]))
                    else:
                        code_blocks.append(json.dumps(parsed, indent=2))
                except Exception:
                    code_blocks.append(str(args_raw))
            turns.append(
                {
                    "seq": len(turns),
                    "turn": turn_idx,
                    "role": "model_action",
                    "label": f"Turn {turn_idx} · Gemini-4 Instruction",
                    "text": text,
                    "code": "\n\n".join(code_blocks),
                }
            )
        elif role == "tool":
            out = str(msg.get("content") or "").strip()
            turns.append(
                {
                    "seq": len(turns),
                    "turn": turn_idx,
                    "role": "benchmark_result",
                    "label": f"Turn {turn_idx} · Benchmark Execution Result",
                    "text": out[:3000],
                    "code": "",
                }
            )
    return turns


def _start_live_vm_run(mode: str, task: str, seed: int, skills: bool) -> dict[str, Any]:
    run_id = uuid.uuid4().hex[:10]
    safe_task = re.sub(r"[^a-zA-Z0-9_]", "", task)
    out_rel = f"runs/live_viz_{run_id}"
    flag = "true" if skills else "false"
    split = "train" if seed >= 100 else "test"

    if mode == "mode_b":
        port = 8021 if skills else 8020
        remote_script = f"""
set -euo pipefail
source /mnt/disks/agibot/carrefour_workspace/env/carrefour_env.sh
mkdir -p "$CARREFOUR_ROOT/{out_rel}"
cd "$CARREFOUR_BENCH_DIR"
nohup "$HEXASHELL_CARREFOUR_PYTHON" -m benchmarks.run_suite \\
  --trials 1 --seed-offset {seed} --brain-mode mock \\
  --vla-mode http --vla-backend hexashell_gemini4_live \\
  --vla-url http://127.0.0.1:{port}/act --vla-timeout-s 180 \\
  --configs config_d --output-dir "$CARREFOUR_ROOT/{out_rel}" \\
  > "$CARREFOUR_ROOT/{out_rel}/live.log" 2>&1 < /dev/null &
echo "PID=$!"
"""
    else:
        remote_script = f"""
set -euo pipefail
source /mnt/disks/agibot/carrefour_workspace/env/carrefour_env.sh
mkdir -p "$CARREFOUR_ROOT/{out_rel}"
cd "$HEXASHELL_REPO"
nohup "$HEXASHELL_PYTHON" -m hexashell.benches.run \\
  --bench carrefour --task {safe_task} --seed {seed} --split {split} \\
  --python "$HEXASHELL_CARREFOUR_PYTHON" --env-file "$HEXASHELL_CARREFOUR_ENV" \\
  --egl 3 --config "$HEXASHELL_REPO/config/carrefour_vertex.yml" \\
  --set skills={flag} --out "$CARREFOUR_ROOT/{out_rel}" \\
  > "$CARREFOUR_ROOT/{out_rel}/live.log" 2>&1 < /dev/null &
echo "PID=$!"
"""
    cp = _ssh_cmd(f"bash -s <<'EOF'\n{remote_script}\nEOF", timeout=15)
    info = {
        "run_id": run_id,
        "mode": mode,
        "task": safe_task,
        "seed": seed,
        "skills": skills,
        "out_rel": out_rel,
        "started_at": time.time(),
        "launch_ok": cp.returncode == 0,
        "launch_out": (cp.stdout + cp.stderr).strip(),
    }
    with LIVE_LOCK:
        LIVE_RUNS[run_id] = info
    return info


def _poll_live_vm_state(run_id: str) -> dict[str, Any]:
    with LIVE_LOCK:
        info = LIVE_RUNS.get(run_id)
    if not info:
        return {"error": "unknown run_id"}
    out_rel = info["out_rel"]
    mode = info["mode"]
    port = 8021 if info["skills"] else 8020
    act_dir = "carrefour_stage3_test_skills/act_episodes" if info["skills"] else "carrefour_stage3_test_noskills/act_episodes"

    py_probe = f"""
import json
from pathlib import Path

root = Path("/mnt/disks/agibot/carrefour_workspace")
out_dir = root / "{out_rel}"
resp = {{"run_id": "{run_id}", "done": False, "events": [], "cells": [], "telemetry": None, "pictures": [], "log_tail": ""}}
log_f = out_dir / "live.log"
if log_f.exists():
    resp["log_tail"] = "\\n".join(log_f.read_text(errors="replace").splitlines()[-20:])

target = None
if "{mode}" == "mode_b":
    sc = out_dir / "benchmark_scorecard.json"
    if sc.exists():
        resp["done"] = True
        resp["result"] = json.loads(sc.read_text())
    act_root = root / "runs" / "{act_dir}"
    if act_root.exists():
        dirs = sorted([d for d in act_root.iterdir() if d.is_dir()], key=lambda p: p.stat().st_mtime)
        if dirs:
            target = dirs[-1]
else:
    dirs = sorted([d for d in out_dir.iterdir() if d.is_dir()]) if out_dir.exists() else []
    if dirs:
        target = dirs[-1]

if target is not None:
    resp["episode_dir"] = target.name
    rj = target / "result.json"
    if rj.exists() and "{mode}" == "mode_a":
        resp["done"] = True
        resp["result"] = json.loads(rj.read_text())
    ev = target / "events.jsonl"
    if ev.exists():
        lines = [l for l in ev.read_text(errors="replace").splitlines() if l.strip()]
        resp["events"] = [json.loads(l) for l in lines[-40:]]
    cf = target / "cells.jsonl"
    if cf.exists():
        lines = [l for l in cf.read_text(errors="replace").splitlines() if l.strip()]
        resp["cells"] = [json.loads(l) for l in lines[-20:]]
    tf = target / "sim_video" / "sim_telemetry.jsonl"
    if tf.exists():
        lines = [l for l in tf.read_text(errors="replace").splitlines() if l.strip()]
        if lines:
            resp["telemetry"] = json.loads(lines[-1])
    pf = target / "pictures"
    if pf.exists():
        pics = sorted([p.name for p in pf.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
        resp["pictures"] = pics[-4:]
print(json.dumps(resp))
"""
    cp = _ssh_cmd(f"python3 - <<'PY'\n{py_probe}\nPY", timeout=12)
    if cp.returncode != 0:
        return {"run_id": run_id, "error": cp.stderr.strip(), "done": False}
    try:
        return json.loads(cp.stdout)
    except Exception as exc:
        return {"run_id": run_id, "error": str(exc), "done": False}


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Carrefour Real-Time Benchmark Visualizer (1.0x Pace)</title>
<style>
  :root {
    --bg: #0b0e14;
    --panel: #131822;
    --panel-2: #19202e;
    --border: #273043;
    --text: #e6edf7;
    --muted: #8b9bb4;
    --accent: #38bdf8;
    --green: #34d399;
    --red: #f87171;
    --amber: #fbbf24;
    --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 10px 16px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    flex-wrap: wrap;
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 15px; }
  .badge-1x {
    background: rgba(52, 211, 153, 0.14);
    color: var(--green);
    border: 1px solid rgba(52, 211, 153, 0.45);
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.04em;
  }
  .controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  select, button, input {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12px;
  }
  button { cursor: pointer; font-weight: 600; }
  button:hover { border-color: var(--accent); }
  button.primary { background: #0284c7; border-color: #38bdf8; color: #fff; }
  button.live-btn { background: #059669; border-color: #34d399; color: #fff; }
  .tabs { display: flex; gap: 4px; background: var(--bg); padding: 3px; border-radius: 8px; border: 1px solid var(--border); }
  .tab { border: none; background: transparent; color: var(--muted); padding: 5px 12px; border-radius: 6px; }
  .tab.active { background: var(--panel-2); color: var(--text); }

  main {
    flex: 1;
    display: grid;
    grid-template-columns: 1.25fr 1fr;
    min-height: 0;
  }
  .left-pane {
    display: flex;
    flex-direction: column;
    border-right: 1px solid var(--border);
    min-height: 0;
    padding: 12px;
    gap: 10px;
  }
  .video-wrap {
    flex: 1;
    background: #000;
    border: 1px solid var(--border);
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 0;
    position: relative;
    overflow: hidden;
  }
  video, img.live-img {
    width: 100%;
    height: 100%;
    object-fit: contain;
  }
  .telemetry-strip {
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    gap: 8px;
  }
  .kpi {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px 10px;
  }
  .kpi .k { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
  .kpi .v { font-size: 14px; font-weight: 700; margin-top: 2px; font-family: ui-monospace, monospace; }

  .right-pane {
    display: flex;
    flex-direction: column;
    min-height: 0;
    background: var(--panel);
  }
  .pane-header {
    padding: 10px 14px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    font-weight: 700;
  }
  .feed {
    flex: 1;
    overflow-y: auto;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .msg {
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    background: var(--panel-2);
    transition: border-color 0.15s, box-shadow 0.15s;
    cursor: pointer;
  }
  .msg.active {
    border-color: var(--accent);
    box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.35);
  }
  .msg.future { opacity: 0.42; }
  .msg.role-model_action { border-left: 3px solid var(--purple); }
  .msg.role-benchmark_result { border-left: 3px solid var(--green); }
  .msg.role-benchmark_obs { border-left: 3px solid var(--amber); }
  .msg-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 11px;
    font-weight: 700;
    margin-bottom: 6px;
    color: var(--muted);
  }
  .msg.role-model_action .msg-head { color: var(--purple); }
  .msg.role-benchmark_result .msg-head { color: var(--green); }
  .msg.role-benchmark_obs .msg-head { color: var(--amber); }
  pre {
    margin: 0;
    white-space: pre-wrap;
    word-break: break-word;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11.5px;
    line-height: 1.45;
    color: var(--text);
  }
  .code-block {
    background: #0a0d12;
    border: 1px solid #222a3a;
    border-radius: 6px;
    padding: 8px;
    margin-top: 4px;
  }
  .live-bar {
    display: none;
    padding: 8px 16px;
    background: #101926;
    border-bottom: 1px solid var(--border);
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .live-bar.visible { display: flex; }
  .pill-pass { color: var(--green); }
  .pill-fail { color: var(--red); }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>Carrefour Real-Time Benchmark Visualizer</span>
    <span class="badge-1x" id="paceBadge">1.0x REAL-TIME LOCKED</span>
  </div>
  <div class="tabs">
    <button class="tab active" id="tabReplay" onclick="switchMode('replay')">1.0x Episode Replay (Mode A &amp; B)</button>
    <button class="tab" id="tabLive" onclick="switchMode('live')">Live VM Runner (Real-Time Stream)</button>
  </div>
  <div class="controls" id="replayControls">
    <select id="groupFilter" onchange="filterEpisodes()">
      <option value="all">All Modes (A &amp; B)</option>
      <option value="Mode A (skills=true)">Mode A (skills=true)</option>
      <option value="Mode A (skills=false)">Mode A (skills=false)</option>
      <option value="Mode B /act (skills=true)">Mode B /act (skills=true)</option>
      <option value="Mode B /act (skills=false)">Mode B /act (skills=false)</option>
    </select>
    <select id="epSelect" onchange="loadEpisode()" style="max-width: 340px;"></select>
    <select id="camSelect" onchange="switchCamera()">
      <option value="4panel">4-Panel HUD (1920x1080)</option>
      <option value="tiled">Tiled View (640x702)</option>
      <option value="head">Head Camera</option>
      <option value="right_wrist">Right Wrist Camera</option>
      <option value="left_wrist">Left Wrist Camera</option>
      <option value="overview">Store Overview</option>
    </select>
    <button class="primary" id="playPauseBtn" onclick="togglePlay()">Play 1.0x</button>
  </div>
</header>

<div class="live-bar" id="liveBar">
  <label style="font-size:12px;color:var(--muted);">Mode:</label>
  <select id="liveMode">
    <option value="mode_a">Mode A (HexaShell Closed-Loop)</option>
    <option value="mode_b">Mode B (PLUG_IN_YOUR_VLA /act)</option>
  </select>
  <label style="font-size:12px;color:var(--muted);">Task:</label>
  <select id="liveTask">
    <option value="tier3_nominal_pick_scan_bag">T1: tier3_nominal_pick_scan_bag</option>
    <option value="tier2_occluded_local_search">T2: tier2_occluded_local_search</option>
    <option value="tier2_distractor_ocr_gate">T3: tier2_distractor_ocr_gate</option>
    <option value="tier1_shadow_zsquat_pick">T4: tier1_shadow_zsquat_pick</option>
    <option value="tier2_oos_substitute_recovery">T5: tier2_oos_substitute_recovery</option>
    <option value="full_5sku_multiorder_mission">T6: full_5sku_multiorder_mission</option>
  </select>
  <label style="font-size:12px;color:var(--muted);">Seed:</label>
  <input id="liveSeed" type="number" value="100" style="width:68px;" />
  <label style="font-size:12px;color:var(--muted);">Skills:</label>
  <select id="liveSkills">
    <option value="true">ON (skills=true)</option>
    <option value="false">OFF (skills=false)</option>
  </select>
  <button class="live-btn" onclick="startLiveRun()">Start Live Episode on VM</button>
  <span id="liveStatus" style="font-size:12px;color:var(--accent);margin-left:8px;"></span>
</div>

<main>
  <section class="left-pane">
    <div class="video-wrap">
      <video id="player" controls playsinline></video>
      <div id="liveGrid" style="display:none;width:100%;height:100%;grid-template-columns:1fr 1fr;grid-template-rows:1fr 1fr;gap:4px;padding:4px;background:#080b10;">
        <div style="position:relative;background:#000;border:1px solid var(--border);border-radius:4px;overflow:hidden;">
          <span style="position:absolute;top:6px;left:8px;background:rgba(0,0,0,0.72);color:#38bdf8;font-size:10px;font-weight:700;padding:2px 6px;border-radius:4px;z-index:2;">HEAD CAMERA</span>
          <img id="liveCam_head" class="live-img" alt="head" />
        </div>
        <div style="position:relative;background:#000;border:1px solid var(--border);border-radius:4px;overflow:hidden;">
          <span style="position:absolute;top:6px;left:8px;background:rgba(0,0,0,0.72);color:#34d399;font-size:10px;font-weight:700;padding:2px 6px;border-radius:4px;z-index:2;">RIGHT WRIST</span>
          <img id="liveCam_right_wrist" class="live-img" alt="right_wrist" />
        </div>
        <div style="position:relative;background:#000;border:1px solid var(--border);border-radius:4px;overflow:hidden;">
          <span style="position:absolute;top:6px;left:8px;background:rgba(0,0,0,0.72);color:#a78bfa;font-size:10px;font-weight:700;padding:2px 6px;border-radius:4px;z-index:2;">LEFT WRIST</span>
          <img id="liveCam_left_wrist" class="live-img" alt="left_wrist" />
        </div>
        <div style="position:relative;background:#000;border:1px solid var(--border);border-radius:4px;overflow:hidden;">
          <span style="position:absolute;top:6px;left:8px;background:rgba(0,0,0,0.72);color:#fbbf24;font-size:10px;font-weight:700;padding:2px 6px;border-radius:4px;z-index:2;">STORE OVERVIEW</span>
          <img id="liveCam_overview" class="live-img" alt="overview" />
        </div>
      </div>
    </div>
    <div class="telemetry-strip">
      <div class="kpi"><div class="k">Mode / Skills</div><div class="v" id="kMode">-</div></div>
      <div class="kpi"><div class="k">Status</div><div class="v" id="kStatus">-</div></div>
      <div class="kpi"><div class="k">Progress</div><div class="v" id="kProg">-</div></div>
      <div class="kpi"><div class="k">Wall Time (1.0x)</div><div class="v" id="kTime">0.0s / 0.0s</div></div>
      <div class="kpi"><div class="k">Sim Steps</div><div class="v" id="kSteps">-</div></div>
      <div class="kpi"><div class="k">Active Turn</div><div class="v" id="kTurn">-</div></div>
    </div>
  </section>

  <section class="right-pane">
    <div class="pane-header">
      <span>Model &harr; Benchmark Back-and-Forth</span>
      <span id="feedMeta" style="color:var(--muted);font-weight:500;">0 turns</span>
    </div>
    <div id="pinnedTask" style="padding:10px 14px;border-bottom:1px solid var(--border);background:#10151f;font-size:11.5px;line-height:1.4;color:var(--amber);display:none;"></div>
    <div class="feed" id="feed"></div>
  </section>
</main>

<script>
let allEpisodes = [];
let currentEp = null;
let currentTurns = [];
let uiMode = "replay";
let sse = null;

const player = document.getElementById("player");
const liveGrid = document.getElementById("liveGrid");
let liveCamTimer = null;
let activeLiveRunId = null;
let activeLiveEpDir = null;

// Enforce strict 1.0x real-time playback speed (never speed up)
player.addEventListener("ratechange", () => {
  if (player.playbackRate !== 1.0) {
    player.playbackRate = 1.0;
  }
});
player.addEventListener("play", () => {
  player.playbackRate = 1.0;
  document.getElementById("playPauseBtn").textContent = "Pause";
});
player.addEventListener("pause", () => {
  document.getElementById("playPauseBtn").textContent = "Play 1.0x";
});

player.addEventListener("timeupdate", () => {
  if (uiMode !== "replay") return;
  const dur = player.duration || 1;
  const cur = player.currentTime || 0;
  document.getElementById("kTime").textContent = `${cur.toFixed(1)}s / ${dur.toFixed(1)}s`;
  syncDialogueToTime(cur, dur);
});

function togglePlay() {
  if (player.paused) {
    player.playbackRate = 1.0;
    player.play();
  } else {
    player.pause();
  }
}

function switchMode(mode) {
  uiMode = mode;
  document.getElementById("tabReplay").classList.toggle("active", mode === "replay");
  document.getElementById("tabLive").classList.toggle("active", mode === "live");
  document.getElementById("replayControls").style.display = mode === "replay" ? "flex" : "none";
  document.getElementById("liveBar").classList.toggle("visible", mode === "live");
  if (mode === "replay") {
    if (sse) { sse.close(); sse = null; }
    if (liveCamTimer) { clearInterval(liveCamTimer); liveCamTimer = null; }
    liveGrid.style.display = "none";
    player.style.display = "block";
    document.getElementById("paceBadge").textContent = "1.0x REAL-TIME LOCKED";
  } else {
    player.pause();
    player.style.display = "none";
    liveGrid.style.display = "grid";
    document.getElementById("paceBadge").textContent = "LIVE VM STREAM (ALL CAMERAS)";
    document.getElementById("feed").innerHTML = '<div style="color:var(--muted);font-size:12px;">Click "Start Live Episode on VM" to stream all live cameras and Model <-> Benchmark dialogue from sugnet-dm05-genie-vm.</div>';
  }
}

async function init() {
  const r = await fetch("/api/episodes");
  allEpisodes = await r.json();
  filterEpisodes();
}

function filterEpisodes() {
  const g = document.getElementById("groupFilter").value;
  const sel = document.getElementById("epSelect");
  sel.innerHTML = "";
  const list = g === "all" ? allEpisodes : allEpisodes.filter(e => e.group === g);
  for (const ep of list) {
    const opt = document.createElement("option");
    opt.value = ep.id;
    const tag = ep.success ? "PASS" : `P=${ep.progress.toFixed(2)}`;
    opt.textContent = `[${ep.mode.toUpperCase()} ${ep.skills ? "SK" : "NS"}] ${ep.task} s${ep.seed} (${tag}, ${ep.turns}t)`;
    sel.appendChild(opt);
  }
  if (list.length > 0) {
    loadEpisode();
  }
}

async function loadEpisode() {
  const id = document.getElementById("epSelect").value;
  if (!id) return;
  const r = await fetch(`/api/episode?id=${encodeURIComponent(id)}`);
  const data = await r.json();
  currentEp = data.episode;
  currentTurns = data.turns || [];

  document.getElementById("kMode").textContent = `${currentEp.mode.toUpperCase()} / ${currentEp.skills ? "Skills" : "NoSkills"}`;
  const stEl = document.getElementById("kStatus");
  stEl.textContent = currentEp.success ? "PASS" : "FAIL";
  stEl.className = "v " + (currentEp.success ? "pill-pass" : "pill-fail");
  document.getElementById("kProg").textContent = `${Math.round(currentEp.progress * 100)}%`;
  document.getElementById("kSteps").textContent = `${currentEp.step} / ${currentEp.step_limit}`;
  document.getElementById("feedMeta").textContent = `${currentEp.turns} turns (${currentTurns.length} messages)`;

  renderTurns(currentTurns);
  switchCamera();
}

function switchCamera() {
  if (!currentEp) return;
  const cam = document.getElementById("camSelect").value;
  const url = currentEp.videos[cam] || currentEp.videos["4panel"] || currentEp.videos["tiled"] || Object.values(currentEp.videos)[0];
  if (url) {
    const wasPlaying = !player.paused;
    player.src = url;
    player.playbackRate = 1.0;
    if (wasPlaying) player.play();
  }
}

function renderTurns(turns) {
  const feed = document.getElementById("feed");
  const pinned = document.getElementById("pinnedTask");
  feed.innerHTML = "";
  if (turns.length > 0 && turns[0].role === "benchmark_obs" && turns[0].text) {
    pinned.style.display = "block";
    pinned.innerHTML = `<strong style="color:var(--amber);">TASK / OBSERVATION:</strong> ` +
      turns[0].text.split("\n").slice(0, 4).join(" ").replace(/</g, "&lt;");
  } else {
    pinned.style.display = "none";
  }
  const n = Math.max(turns.length, 1);
  turns.forEach((t, idx) => {
    const div = document.createElement("div");
    div.className = `msg role-${t.role}`;
    div.id = `msg-${idx}`;
    div.onclick = () => {
      if (player.duration && uiMode === "replay") {
        player.currentTime = (idx / n) * player.duration;
      }
    };
    const head = document.createElement("div");
    head.className = "msg-head";
    head.innerHTML = `<span>${t.label}</span><span>#${idx + 1}</span>`;
    div.appendChild(head);
    if (t.text) {
      const p = document.createElement("pre");
      p.textContent = t.text;
      div.appendChild(p);
    }
    if (t.code) {
      const cb = document.createElement("div");
      cb.className = "code-block";
      const p = document.createElement("pre");
      p.textContent = t.code;
      cb.appendChild(p);
      div.appendChild(cb);
    }
    feed.appendChild(div);
  });
}

function syncDialogueToTime(cur, dur) {
  if (!currentTurns.length || !dur) return;
  const frac = Math.min(0.9999, Math.max(0, cur / dur));
  const activeIdx = Math.floor(frac * currentTurns.length);
  const activeTurn = currentTurns[activeIdx]?.turn ?? "-";
  document.getElementById("kTurn").textContent = `${activeTurn} / ${currentEp?.turns ?? "-"}`;

  currentTurns.forEach((_, idx) => {
    const el = document.getElementById(`msg-${idx}`);
    if (!el) return;
    el.classList.toggle("active", idx === activeIdx);
    el.classList.toggle("future", idx > activeIdx);
  });
  const activeEl = document.getElementById(`msg-${activeIdx}`);
  if (activeEl) {
    activeEl.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }
}

async function startLiveRun() {
  if (sse) { sse.close(); sse = null; }
  const payload = {
    mode: document.getElementById("liveMode").value,
    task: document.getElementById("liveTask").value,
    seed: parseInt(document.getElementById("liveSeed").value || "100", 10),
    skills: document.getElementById("liveSkills").value === "true",
  };
  document.getElementById("liveStatus").textContent = "Launching on sugnet-dm05-genie-vm...";
  document.getElementById("feed").innerHTML = "";
  const r = await fetch("/api/live/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const info = await r.json();
  if (!info.launch_ok) {
    document.getElementById("liveStatus").textContent = "Launch failed: " + info.launch_out;
    return;
  }
  document.getElementById("liveStatus").textContent = `Running live (${info.run_id})...`;
  document.getElementById("kMode").textContent = `${info.mode.toUpperCase()} / ${info.skills ? "Skills" : "NoSkills"}`;
  document.getElementById("kStatus").textContent = "RUNNING";

  activeLiveRunId = info.run_id;
  activeLiveEpDir = null;
  if (liveCamTimer) clearInterval(liveCamTimer);
  liveCamTimer = setInterval(() => {
    if (!activeLiveRunId || !activeLiveEpDir || uiMode !== "live") return;
    const ts = Date.now();
    for (const cam of ["head", "right_wrist", "left_wrist", "overview"]) {
      const el = document.getElementById(`liveCam_${cam}`);
      if (el) {
        el.src = `/api/live/cam?run_id=${encodeURIComponent(activeLiveRunId)}&ep=${encodeURIComponent(activeLiveEpDir)}&cam=${cam}&t=${ts}`;
      }
    }
  }, 200);

  sse = new EventSource(`/api/live/stream?run_id=${encodeURIComponent(info.run_id)}`);
  sse.onmessage = (ev) => {
    const st = JSON.parse(ev.data);
    renderLiveState(info.run_id, st);
    if (st.done) {
      document.getElementById("liveStatus").textContent = `Completed (${info.run_id})`;
      if (liveCamTimer) { clearInterval(liveCamTimer); liveCamTimer = null; }
      sse.close();
      sse = null;
    }
  };
}

function renderLiveState(runId, st) {
  if (st.episode_dir) {
    activeLiveEpDir = st.episode_dir;
  }
  if (st.telemetry) {
    document.getElementById("kSteps").textContent = `${st.telemetry.step ?? "-"}`;
    document.getElementById("kProg").textContent = `Bags ${st.telemetry.bag1_count ?? 0}/${st.telemetry.bag2_count ?? 0}`;
  }
  if (st.result) {
    const ok = st.result.success;
    const stEl = document.getElementById("kStatus");
    stEl.textContent = ok === true ? "PASS" : ok === false ? "DONE" : "COMPLETE";
    stEl.className = "v " + (ok ? "pill-pass" : "pill-fail");
  }
  const feed = document.getElementById("feed");
  feed.innerHTML = "";
  const cells = st.cells || [];
  document.getElementById("feedMeta").textContent = `${cells.length} live turns`;
  cells.forEach((c) => {
    const m1 = document.createElement("div");
    m1.className = "msg role-model_action";
    m1.innerHTML = `<div class="msg-head"><span>Turn ${c.turn} · Gemini-4 Instruction</span></div><div class="code-block"><pre></pre></div>`;
    m1.querySelector("pre").textContent = c.code || "";
    feed.appendChild(m1);

    const m2 = document.createElement("div");
    m2.className = "msg role-benchmark_result";
    m2.innerHTML = `<div class="msg-head"><span>Turn ${c.turn} · Benchmark Response</span></div><pre></pre>`;
    m2.querySelector("pre").textContent = c.output || "";
    feed.appendChild(m2);
  });
  if (cells.length === 0 && st.log_tail) {
    const m = document.createElement("div");
    m.className = "msg role-benchmark_obs";
    m.innerHTML = `<div class="msg-head"><span>VM Runner Log</span></div><pre></pre>`;
    m.querySelector("pre").textContent = st.log_tail;
    feed.appendChild(m);
  }
  feed.scrollTop = feed.scrollHeight;
}

init();
</script>
</body>
</html>
"""


class VisualizerHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store, max-age=0")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/episodes":
            self._send_json(_discover_episodes())
            return

        if path == "/api/episode":
            ep_id = (qs.get("id") or [""])[0]
            clean = posixpath.normpath(ep_id).lstrip("/")
            ep_dir = (CARREFOUR_RUNS / clean).resolve()
            if not str(ep_dir).startswith(str(CARREFOUR_RUNS.resolve())) or not ep_dir.is_dir():
                self._send_json({"error": "not found"}, status=404)
                return
            eps = {e["id"]: e for e in _discover_episodes()}
            ep_meta = eps.get(clean, {"id": clean, "videos": {}, "turns": 0, "progress": 0.0, "success": False, "mode": "mode_a", "skills": False, "step": 0, "step_limit": 0})
            turns = _parse_transcript(ep_dir)
            self._send_json({"episode": ep_meta, "turns": turns})
            return

        if path == "/api/live/stream":
            run_id = (qs.get("run_id") or [""])[0]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                while True:
                    st = _poll_live_vm_state(run_id)
                    payload = f"data: {json.dumps(st)}\n\n".encode("utf-8")
                    self.wfile.write(payload)
                    self.wfile.flush()
                    if st.get("done") or st.get("error") == "unknown run_id":
                        break
                    time.sleep(0.5)
            except (BrokenPipeError, ConnectionResetError):
                return
            return

        if path == "/api/live/cam":
            run_id = (qs.get("run_id") or [""])[0]
            ep = re.sub(r"[^a-zA-Z0-9_.\-]", "", (qs.get("ep") or [""])[0])
            cam = re.sub(r"[^a-zA-Z0-9_]", "", (qs.get("cam") or ["head"])[0])
            with LIVE_LOCK:
                info = LIVE_RUNS.get(run_id)
            if not info or not ep:
                self.send_error(404)
                return
            mode = info["mode"]
            if mode == "mode_b":
                act_dir = "carrefour_stage3_test_skills/act_episodes" if info["skills"] else "carrefour_stage3_test_noskills/act_episodes"
                remote_path = f"/mnt/disks/agibot/carrefour_workspace/runs/{act_dir}/{ep}/sim_video/live_{cam}.jpg"
            else:
                remote_path = f"/mnt/disks/agibot/carrefour_workspace/{info['out_rel']}/{ep}/sim_video/live_{cam}.jpg"
            cp = subprocess.run(
                [
                    "ssh", "-F", "/dev/null", "-i", SSH_KEY,
                    "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
                    "-o", "ControlMaster=auto", "-o", f"ControlPath={SSH_CTL}", "-o", "ControlPersist=120",
                    f"{VM_USER}@{VM_HOST}", f"cat '{remote_path}'",
                ],
                capture_output=True,
                timeout=8,
            )
            if cp.returncode != 0 or not cp.stdout:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(cp.stdout)))
            self.end_headers()
            self.wfile.write(cp.stdout)
            return

        if path == "/api/live/image":
            run_id = (qs.get("run_id") or [""])[0]
            ep = re.sub(r"[^a-zA-Z0-9_.\-]", "", (qs.get("ep") or [""])[0])
            name = re.sub(r"[^a-zA-Z0-9_.\-]", "", (qs.get("name") or [""])[0])
            with LIVE_LOCK:
                info = LIVE_RUNS.get(run_id)
            if not info or not ep or not name:
                self.send_error(404)
                return
            mode = info["mode"]
            if mode == "mode_b":
                act_dir = "carrefour_stage3_test_skills/act_episodes" if info["skills"] else "carrefour_stage3_test_noskills/act_episodes"
                remote_path = f"/mnt/disks/agibot/carrefour_workspace/runs/{act_dir}/{ep}/pictures/{name}"
            else:
                remote_path = f"/mnt/disks/agibot/carrefour_workspace/{info['out_rel']}/{ep}/pictures/{name}"
            cp = subprocess.run(
                [
                    "ssh", "-F", "/dev/null", "-i", SSH_KEY,
                    "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
                    f"{VM_USER}@{VM_HOST}", f"cat '{remote_path}'",
                ],
                capture_output=True,
                timeout=10,
            )
            if cp.returncode != 0 or not cp.stdout:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(cp.stdout)))
            self.end_headers()
            self.wfile.write(cp.stdout)
            return

        if path.startswith("/media/"):
            rel = posixpath.normpath(urllib.parse.unquote(path[len("/media/"):])).lstrip("/")
            fpath = (CARREFOUR_RUNS / rel).resolve()
            if not str(fpath).startswith(str(CARREFOUR_RUNS.resolve())) or not fpath.is_file():
                self.send_error(404)
                return
            self._serve_file_range(fpath)
            return

        self.send_error(404)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/live/start":
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            req = json.loads(raw.decode("utf-8"))
            info = _start_live_vm_run(
                mode=str(req.get("mode", "mode_a")),
                task=str(req.get("task", "tier3_nominal_pick_scan_bag")),
                seed=int(req.get("seed", 100)),
                skills=bool(req.get("skills", True)),
            )
            self._send_json(info)
            return
        self.send_error(404)

    def _serve_file_range(self, fpath: Path) -> None:
        size = fpath.stat().st_size
        ctype, _ = mimetypes.guess_type(str(fpath))
        ctype = ctype or "application/octet-stream"
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            spec = rng[len("bytes="):].split(",")[0].strip()
            s_str, e_str = (spec.split("-", 1) + [""])[:2]
            start = int(s_str) if s_str else 0
            end = int(e_str) if e_str else size - 1
            end = min(end, size - 1)
            if start > end or start >= size:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            length = end - start + 1
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            with fpath.open("rb") as fh:
                fh.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = fh.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        else:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            with fpath.open("rb") as fh:
                while True:
                    chunk = fh.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)


def main() -> None:
    ap = argparse.ArgumentParser(description="Carrefour Real-Time Mode A & B Visualizer")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18775)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), VisualizerHandler)
    print(f"Carrefour Live Visualizer listening on http://{args.host}:{args.port}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
