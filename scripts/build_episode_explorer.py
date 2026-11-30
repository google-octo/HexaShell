#!/usr/bin/env python3
"""Build the HexaShell × GenieSim Episode Explorer & Diagnostic Web App.

Top-Level Unified Layout:
  Section 1 (Top-Level): Training Split Episodes (seed=100, SPLIT: TRAIN)
    Side-by-side 3-video cards for all 11 stratified training episodes:
      1. Official Training Dataset Demonstration Video (GenieSim3.0-Dataset MP4)
      2. HexaShell Execution WITHOUT Skills (skills=false, Iter 3 Post-Fix v2)
      3. HexaShell Execution WITH Skills (skills=true, Iter 4 Generated Skills v1)

  Section 2 (Top-Level Separate Section): Held-Out Test Split Episodes (seed=1, SPLIT: TEST)
    Side-by-side paired video cards for all 11 stratified held-out test episodes (i=5 / i=15):
      1. HexaShell Test Execution WITHOUT Skills (skills=false, Iter 5a Test Baseline)
      2. HexaShell Test Execution WITH Skills (skills=true, Iter 5b Test With Locked Skills)

  Additional Diagnostic Views (Accessible via Top Navigation Bar):
    - All Iterations & Episodes Matrix (Iter 1..5 across Train / Test)
    - Deep Episode & Cell-by-Cell REPL Debugger
    - Train / Val / Test Split & Error Bottleneck Atlas

Writes:
  - runs/episode_explorer.html (full interactive web application)
  - runs/episodes_catalog.json (structured metadata catalog of all episodes & iterations)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hexashell.benches.geniesim import protocol as P

RUNS_ROOT = ROOT / "runs"
SKILLS_DIR = ROOT / "skills" / "geniesim"
DEMO_KEYFRAMES_DIR = RUNS_ROOT / "geniesim_demo_keyframes"

# Canonical iteration metadata (ordered chronologically)
ITERATION_SPECS: list[dict[str, Any]] = [
    {
        "iter_id": "iter1_g4_noskills_v1",
        "iter_num": 1,
        "short_label": "Iter 1 · Train No-Skills v1 (Pre-Fix)",
        "full_label": "Iteration 1 — Gemini 4 Carbon · Train No-Skills v1 (Pre-Fix Baseline)",
        "runs_dir": "geniesim_phase2_gemini4_noskills",
        "model": "google/gemini-4-carbon",
        "skills": False,
        "split_expected": "TRAIN",
        "version_tag": "v1-prefix",
        "description": "Initial zero-skill training baseline before active-set IK box projection, 30Hz camera history, and continuous grip_goal clamping.",
    },
    {
        "iter_id": "iter2a_left_arm_diag",
        "iter_num": 2,
        "short_label": "Iter 2a · Train Left-Arm Diag (v1.5)",
        "full_label": "Iteration 2a — Gemini 4 Carbon · Train Left-Arm Diagnostic (i=0, 1, 2)",
        "runs_dir": "geniesim_left_arm_diag",
        "model": "google/gemini-4-carbon",
        "skills": False,
        "split_expected": "TRAIN",
        "version_tag": "v1.5-diag",
        "description": "Diagnostic training runs on place_block_into_box Left Arm (instances 0, 1, 2) after joint-space interpolation & grip_goal fixes.",
    },
    {
        "iter_id": "iter2b_left_arm_v2",
        "iter_num": 2,
        "short_label": "Iter 2b · Train Left-Arm Post-Fix v2",
        "full_label": "Iteration 2b — Gemini 4 Carbon · Train Left-Arm Post-Fix v2 (i=0, 1, 2)",
        "runs_dir": "geniesim_left_arm_v2",
        "model": "google/gemini-4-carbon",
        "skills": False,
        "split_expected": "TRAIN",
        "version_tag": "v2-leftarm",
        "description": "Post-Fix v2 Left-Arm training runs on place_block_into_box (instances 0, 1, 2) with 30Hz camera rendering and active-set IK.",
    },
    {
        "iter_id": "iter3_g4_noskills_v2",
        "iter_num": 3,
        "short_label": "Iter 3 · Train No-Skills v2 (Post-Fix)",
        "full_label": "Iteration 3 — Gemini 4 Carbon · Train No-Skills v2 (Post-Fix Baseline)",
        "runs_dir": "geniesim_phase2_gemini4_v2",
        "model": "google/gemini-4-carbon",
        "skills": False,
        "split_expected": "TRAIN",
        "version_tag": "v2-noskills",
        "description": "Official Post-Fix v2 zero-skill training baseline across all 11 stratified training episodes (seed=100).",
    },
    {
        "iter_id": "iter4_g4_skills_v1",
        "iter_num": 4,
        "short_label": "Iter 4 · Train With-Skills v1 (skills=true)",
        "full_label": "Iteration 4 — Gemini 4 Carbon · Train With Generated Skills v1 (skills=true)",
        "runs_dir": "geniesim_phase3_gemini4_skills",
        "model": "google/gemini-4-carbon",
        "skills": True,
        "split_expected": "TRAIN",
        "version_tag": "v2-skills-v1",
        "description": "Training split evaluation with LLM-synthesized Gemini 4 skills (skills/geniesim/*.md) enabled (seed=100).",
    },
    {
        "iter_id": "iter5a_test_noskills",
        "iter_num": 5,
        "short_label": "Iter 5a · TEST No-Skills (Held-Out)",
        "full_label": "Iteration 5a — Gemini 4 Carbon · Held-Out TEST Split Without Skills (skills=false, seed=1)",
        "runs_dir": "geniesim_phase4_test_noskills",
        "model": "google/gemini-4-carbon",
        "skills": False,
        "split_expected": "TEST",
        "version_tag": "test-v2-noskills",
        "description": "Held-out TEST split evaluation (instances 5 & 15, seed=1) without skills.",
    },
    {
        "iter_id": "iter5b_test_skills",
        "iter_num": 5,
        "short_label": "Iter 5b · TEST With-Skills v1 (Held-Out)",
        "full_label": "Iteration 5b — Gemini 4 Carbon · Held-Out TEST Split With Locked Skills v1 (skills=true, seed=1)",
        "runs_dir": "geniesim_phase4_test_skills",
        "model": "google/gemini-4-carbon",
        "skills": True,
        "split_expected": "TEST",
        "version_tag": "test-v2-skills-v1",
        "description": "Held-out TEST split evaluation (instances 5 & 15, seed=1) with SHA-256 hash-locked v1 skills.",
    },
    {
        "iter_id": "iter6_test_skills_generalized",
        "iter_num": 6,
        "short_label": "Iter 6 · TEST Generalized Skill v2 (clean_the_desktop)",
        "full_label": "Iteration 6 — Gemini 4 Carbon · Held-Out TEST Split With Generalized Skill v2 (clean_the_desktop_generalized.md, seed=1)",
        "runs_dir": "geniesim_clean_desktop_generalized",
        "model": "google/gemini-4-carbon",
        "skills": True,
        "split_expected": "TEST",
        "version_tag": "test-v2-skills-gen",
        "description": "Held-out TEST split evaluation of clean_the_desktop using object-centric clean_the_desktop_generalized.md (v2).",
    },
    {
        "iter_id": "iter7_test_skills_generalized_v3",
        "iter_num": 7,
        "short_label": "Iter 7 · TEST Generalized Skill v3 (Side Laptop + Arm Cam)",
        "full_label": "Iteration 7 — Gemini 4 Carbon · Held-Out TEST Split With Generalized Skill v3 (Side Laptop Approach + Arm Camera Verification, seed=1)",
        "runs_dir": "geniesim_clean_desktop_generalized_v3",
        "model": "google/gemini-4-carbon",
        "skills": True,
        "split_expected": "TEST",
        "version_tag": "test-v2-skills-gen-v3",
        "description": "Held-out TEST split evaluation of clean_the_desktop using clean_the_desktop_generalized.md v3 (side laptop approach + wrist camera verification).",
    },
    {
        "iter_id": "iter8_test_skills_generalized_v4",
        "iter_num": 8,
        "short_label": "Iter 8 · TEST Generalized Skill v4 (Stage Verify + Side/Behind Lid)",
        "full_label": "Iteration 8 — Gemini 4 Carbon · Held-Out TEST Split With Generalized Skill v4 (Stage Verification + Start Behind Lid + Contact Check, seed=1)",
        "runs_dir": "geniesim_clean_desktop_generalized_v4",
        "model": "google/gemini-4-carbon",
        "skills": True,
        "split_expected": "TEST",
        "version_tag": "test-v2-skills-gen-v4",
        "description": "Held-out TEST split evaluation of clean_the_desktop using clean_the_desktop_generalized.md v4 (per-stage camera verification + start well behind lid before contact).",
    },
    {
        "iter_id": "iter9_test_skills_generalized_v5",
        "iter_num": 9,
        "short_label": "Iter 9 · TEST Generalized Skill v5 (Stop & Look at Contact)",
        "full_label": "Iteration 9 — Gemini 4 Carbon · Held-Out TEST Split With Generalized Skill v5 (Stop & Look at Lid Contact + Pen Verification, seed=1)",
        "runs_dir": "geniesim_clean_desktop_generalized_v5",
        "model": "google/gemini-4-carbon",
        "skills": True,
        "split_expected": "TEST",
        "version_tag": "test-v2-skills-gen-v5",
        "description": "Held-out TEST split evaluation of clean_the_desktop using clean_the_desktop_generalized.md v5 (stop and call robot.look at lid contact before sweeping down).",
    },
]

TRAIN_TASK_SLOTS: list[tuple[str, int, str]] = [
    ("place_block_into_box", 10, "Place Block into Box (Right Arm)"),
    ("place_block_into_box", 0, "Place Block into Box (Left Arm)"),
    ("take_wrong_item_shelf", 0, "Take Wrong Item from Shelf"),
    ("open_door", 0, "Open Door — Lever Latch + Push"),
    ("stock_and_straighten_shelf", 0, "Stock & Straighten Shelf"),
    ("sorting_packages", 0, "Sorting Packages — Barcode Scan & Bin"),
    ("hold_pot", 0, "Bimanual Hold Pot to Stove"),
    ("pour_workpiece", 0, "Pour Workpiece into Box"),
    ("clean_the_desktop", 0, "Clean the Desktop — 5-Stage Tabletop"),
    ("scoop_popcorn", 0, "Scoop Popcorn into Bucket"),
    ("sorting_packages_continuous", 0, "Sorting Packages Continuous — 4-Pack Loop"),
]

TEST_TASK_SLOTS: list[tuple[str, int, str]] = [
    ("place_block_into_box", 15, "Place Block into Box (Right Arm — Test Instance 15)"),
    ("place_block_into_box", 5, "Place Block into Box (Left Arm — Test Instance 5)"),
    ("take_wrong_item_shelf", 5, "Take Wrong Item from Shelf (Test Instance 5)"),
    ("open_door", 5, "Open Door — Lever Latch + Push (Test Instance 5)"),
    ("stock_and_straighten_shelf", 5, "Stock & Straighten Shelf (Test Instance 5)"),
    ("sorting_packages", 5, "Sorting Packages — Barcode Scan & Bin (Test Instance 5)"),
    ("hold_pot", 5, "Bimanual Hold Pot to Stove (Test Instance 5)"),
    ("pour_workpiece", 5, "Pour Workpiece into Box (Test Instance 5)"),
    ("clean_the_desktop", 5, "Clean the Desktop — 5-Stage Tabletop (Test Instance 5)"),
    ("scoop_popcorn", 5, "Scoop Popcorn into Bucket (Test Instance 5)"),
    ("sorting_packages_continuous", 5, "Sorting Packages Continuous — 4-Pack Loop (Test Instance 5)"),
]

TASK_DISPLAY_NAMES: dict[tuple[str, int], str] = {
    (sub, iid): f"{title} (i={iid})"
    for sub, iid, title in (TRAIN_TASK_SLOTS + TEST_TASK_SLOTS)
}
TASK_DISPLAY_NAMES[("place_block_into_box", 1)] = "Place Block into Box (Left Arm, i=1)"
TASK_DISPLAY_NAMES[("place_block_into_box", 2)] = "Place Block into Box (Left Arm, i=2)"

TASK_SORT_PRIORITY: list[str] = [
    "place_block_into_box",
    "take_wrong_item_shelf",
    "open_door",
    "stock_and_straighten_shelf",
    "sorting_packages",
    "hold_pot",
    "pour_workpiece",
    "clean_the_desktop",
    "scoop_popcorn",
    "sorting_packages_continuous",
]


def _classify_error_tags(cells: list[dict[str, Any]], res: dict[str, Any], events: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Classify specific progress bottlenecks and error patterns from cells, outputs, and events."""
    tags: list[dict[str, str]] = []
    seen: set[str] = set()

    def add(code: str, label: str, severity: str, detail: str) -> None:
        if code not in seen:
            seen.add(code)
            tags.append({"code": code, "label": label, "severity": severity, "detail": detail})

    timeout_count = sum(1 for e in events if e.get("kind") == "request" and "ReadTimeout" in str(e.get("error") or ""))
    if timeout_count > 0:
        add("VERTEX_TIMEOUT_RETRY", f"Vertex Timeout Retry ({timeout_count}x)", "info", f"{timeout_count} HTTP ReadTimeout(s) automatically retried by gateway.")

    for c in cells:
        c_idx = c.get("cell", 0)
        err = str(c.get("error") or "")
        out = str(c.get("output") or "")
        combined = f"{err}\n{out}"

        if "NotExecuted" in combined and "saturated joints" in combined:
            add("IK_JOINT_SATURATED", f"IK Joint Saturation (Cell #{c_idx})", "error", f"Cell #{c_idx}: IK solver hit joint limit saturation (NotExecuted).")
        elif "NotExecuted" in combined:
            add("IK_NOT_EXECUTED", f"Move NotExecuted (Cell #{c_idx})", "warn", f"Cell #{c_idx}: Motion rejected before execution (NotExecuted).")

        if "BLOCKED" in combined or "ERR_PATH_FAILED" in combined:
            add("MOTION_BLOCKED", f"Motion Blocked / Path Failed (Cell #{c_idx})", "error", f"Cell #{c_idx}: Arm stalled short of target or path failed.")

        if "IndentationError" in combined or "SyntaxError" in combined:
            add("PYTHON_SYNTAX_ERR", f"Python Syntax/Indent Error (Cell #{c_idx})", "error", f"Cell #{c_idx}: {err[:90]}")
        elif "AttributeError" in combined or "NameError" in combined or "TypeError" in combined or "ValueError" in combined:
            add("PYTHON_RUNTIME_ERR", f"Python Runtime Error (Cell #{c_idx})", "error", f"Cell #{c_idx}: {err[:90]}")

        if "Can't spawn new thread" in combined or "MemoryError" in combined:
            add("SANDBOX_RLIMIT_THREAD", f"Sandbox Thread/Memory Limit (Cell #{c_idx})", "error", f"Cell #{c_idx}: OpenCV thread pool exceeded 1 GiB RLIMIT_AS.")

        if c.get("stopped") or c.get("restarted"):
            add("WORKER_RESTART", f"Worker Timeout/Restart (Cell #{c_idx})", "error", f"Cell #{c_idx}: Worker stopped={c.get('stopped')} restarted={c.get('restarted')}.")

    success = bool(res.get("success"))
    progress = float(res.get("progress") or 0.0)
    end_reason = str(res.get("end") or "")
    step = int(res.get("step") or 0)
    step_limit = int(res.get("step_limit") or 0)
    turns = int(res.get("turns") or 0)

    verdict = res.get("verdict") or {}
    steps_list = verdict.get("steps_list") or []
    failed_stages = [f"#{s.get('step', i)+1}:{s.get('name')}" for i, s in enumerate(steps_list) if float(s.get("score", 0.0)) < 0.99]

    if success:
        add("SOLVED_E2E", "Solved 100% E2E", "pass", f"Completed all {len(steps_list)} stages in {step}/{step_limit} steps across {turns} turns.")
    else:
        if end_reason == "turn_limit":
            add("TURN_LIMIT_REACHED", f"Hit 16-Turn Limit ({turns}t)", "warn", f"Exhausted {turns} REPL turns at {step}/{step_limit} steps; uncompleted stages: {', '.join(failed_stages) or 'none'}.")
        elif end_reason == "episode_over" and step < step_limit:
            add("STAGE_STEPOUT_EXPIRED", f"Stage StepOut Expired ({step}/{step_limit}s)", "warn", f"Simulator ended episode at step {step}/{step_limit} because active stage StepOut window expired ({', '.join(failed_stages[:2])}).")
        elif step >= step_limit and step_limit > 0:
            add("HORIZON_EXHAUSTED", f"Full Step Horizon Exhausted ({step}/{step_limit}s)", "warn", f"Used all {step}/{step_limit} simulation steps.")

        if progress > 0:
            add("PARTIAL_PROGRESS", f"Partial Stage Progress ({progress*100:.1f}%)", "partial", f"Unsolved stages: {', '.join(failed_stages)}")
        else:
            add("ZERO_STAGE_SCORE", "0% Stage Score", "error", f"Failed at first stage ({failed_stages[0] if failed_stages else 'E2E'}).")

    return tags


def _load_episode_record(iter_spec: dict[str, Any], ep_dir: Path, run_seq_idx: int = 1) -> dict[str, Any]:
    res_path = ep_dir / "result.json"
    res = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}

    sub_task = str(res.get("sub_task_name") or "")
    task_cli = str(res.get("task") or f"g2op_manip_{sub_task}")
    iid = int(res.get("scene_instance_id", 0))
    seed = int(res.get("seed", 100))
    split = str(res.get("split") or P.instance_split(sub_task, iid)).upper()
    skills = bool((res.get("settings") or {}).get("skills", iter_spec["skills"]))
    model = str((res.get("settings") or {}).get("model") or iter_spec["model"])

    m_ts = re.search(r"-(\d{8}T\d{6})$", ep_dir.name)
    ts_str = m_ts.group(1) if m_ts else "unknown"

    ver_tag = iter_spec["version_tag"]
    if run_seq_idx > 1:
        ver_tag = f"{ver_tag}-r{run_seq_idx}"
    canonical_id = f"EP:{sub_task}:i{iid}:{split}:s{seed}:{ver_tag}"

    cells_raw: list[dict[str, Any]] = []
    cells_path = ep_dir / "cells.jsonl"
    if cells_path.exists():
        for line in cells_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                cells_raw.append(json.loads(line))

    events_raw: list[dict[str, Any]] = []
    events_path = ep_dir / "events.jsonl"
    if events_path.exists():
        for line in events_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    events_raw.append(json.loads(line))
                except Exception:
                    pass

    frames_dir = ep_dir / "frames"
    pics_dir = ep_dir / "pictures"
    all_pics = [p.relative_to(RUNS_ROOT).as_posix() for p in sorted(pics_dir.glob("*.jpg"))] if pics_dir.exists() else []

    cells_clean: list[dict[str, Any]] = []
    for c in cells_raw:
        c_num = int(c.get("cell", 0))
        c_frames = {}
        if frames_dir.exists():
            for cam in ("head", "left_wrist", "right_wrist"):
                fp = frames_dir / f"cell{c_num:03d}_{cam}.jpg"
                if fp.exists():
                    c_frames[cam] = fp.relative_to(RUNS_ROOT).as_posix()
        calls_summary = [
            f"{call.get('name')}({str(call.get('args', ''))[:48]})"
            for call in (c.get("calls") or [])
        ]
        cells_clean.append({
            "cell": c_num,
            "turn": c.get("turn", c_num),
            "step_before": int(c.get("step_before") or 0),
            "step_after": int(c.get("step_after") or 0),
            "step_delta": int(c.get("step_after") or 0) - int(c.get("step_before") or 0),
            "seconds": round(float(c.get("seconds") or 0.0), 2),
            "code": str(c.get("code") or ""),
            "output": str(c.get("output") or ""),
            "error": c.get("error"),
            "stopped": bool(c.get("stopped")),
            "restarted": bool(c.get("restarted")),
            "calls": calls_summary,
            "frames": c_frames,
            "cell_ref": f"{canonical_id}#cell{c_num:02d}",
        })

    verdict = res.get("verdict") or {}
    steps_list = verdict.get("steps_list") or []
    step_scores = verdict.get("step_scores") or {}
    stages: list[dict[str, Any]] = []
    if steps_list:
        for idx, st in enumerate(steps_list):
            stages.append({
                "index": idx + 1,
                "name": str(st.get("name", f"Stage {idx+1}")),
                "score": float(st.get("score", 0.0)),
                "passed": float(st.get("score", 0.0)) >= 0.99,
            })
    elif isinstance(step_scores, dict):
        for idx, (k, v) in enumerate(step_scores.items()):
            stages.append({
                "index": idx + 1,
                "name": str(k),
                "score": float(v),
                "passed": float(v) >= 0.99,
            })

    tags = _classify_error_tags(cells_raw, res, events_raw)

    mp4_path = ep_dir / "rollout_tiled.mp4"
    head_webm = ep_dir / "head.webm"
    lw_webm = ep_dir / "left_wrist.webm"
    rw_webm = ep_dir / "right_wrist.webm"

    _, task_meta = P.resolve_task(sub_task)
    demo_ds = task_meta["dataset"]
    demo_ep_file = "episode_000001.mp4" if (sub_task == "place_block_into_box" and iid < 10) else "episode_000000.mp4"
    demo_vid_rel = f"geniesim_phase2_gemini4_noskills/demo_videos_h264/{demo_ds}/{demo_ep_file}"
    if not (RUNS_ROOT / demo_vid_rel).exists():
        demo_vid_rel = f"geniesim_phase2_noskills/demo_videos_h264/{demo_ds}/{demo_ep_file}"

    display_title = TASK_DISPLAY_NAMES.get((sub_task, iid), f"{sub_task} (i={iid})")

    return {
        "canonical_id": canonical_id,
        "episode_dir": ep_dir.name,
        "rel_dir": ep_dir.relative_to(RUNS_ROOT).as_posix(),
        "iter_id": iter_spec["iter_id"],
        "iter_num": iter_spec["iter_num"],
        "iter_short": iter_spec["short_label"],
        "iter_full": iter_spec["full_label"],
        "version_tag": ver_tag,
        "timestamp": ts_str,
        "task_cli": task_cli,
        "sub_task": sub_task,
        "display_title": display_title,
        "scene_instance_id": iid,
        "seed": seed,
        "split": split,
        "skills": skills,
        "model": model,
        "instruction": str(res.get("instruction") or ""),
        "success": bool(res.get("success")),
        "progress": round(float(res.get("progress") or 0.0), 4),
        "progress_pct": round(float(res.get("progress") or 0.0) * 100.0, 1),
        "step": int(res.get("step") or 0),
        "step_limit": int(res.get("step_limit") or task_meta["step_limit"]),
        "problems_step_out": list(task_meta["problems_step_out"]),
        "turns": int(res.get("turns") or 0),
        "cells_count": len(cells_clean),
        "end": str(res.get("end") or ""),
        "duration_s": round(float(res.get("seconds") or 0.0), 1),
        "gateway_lost_s": round(float(res.get("gateway_lost_s") or 0.0), 1),
        "robot_calls": res.get("robot_calls") or {},
        "tokens": res.get("tokens") or {},
        "stages": stages,
        "stages_passed": sum(1 for s in stages if s["passed"]),
        "stages_total": len(stages),
        "tags": tags,
        "videos": {
            "tiled_mp4": mp4_path.relative_to(RUNS_ROOT).as_posix() if mp4_path.exists() else None,
            "head_webm": head_webm.relative_to(RUNS_ROOT).as_posix() if head_webm.exists() else None,
            "left_wrist_webm": lw_webm.relative_to(RUNS_ROOT).as_posix() if lw_webm.exists() else None,
            "right_wrist_webm": rw_webm.relative_to(RUNS_ROOT).as_posix() if rw_webm.exists() else None,
            "demo_mp4": demo_vid_rel,
            "demo_label": f"GenieSim3.0-Dataset/{demo_ds}/{demo_ep_file}",
        },
        "pictures": all_pics,
        "cells": cells_clean,
    }


def build_catalog() -> dict[str, Any]:
    all_episodes: list[dict[str, Any]] = []

    for spec in ITERATION_SPECS:
        rdir = RUNS_ROOT / spec["runs_dir"]
        if not rdir.exists():
            continue
        ep_dirs = sorted([d for d in rdir.iterdir() if d.is_dir() and (d / "result.json").exists()])
        counts: dict[tuple[str, int], int] = {}
        for d in ep_dirs:
            res = json.loads((d / "result.json").read_text(encoding="utf-8"))
            key = (str(res.get("sub_task_name") or ""), int(res.get("scene_instance_id", 0)))
            counts[key] = counts.get(key, 0) + 1
            ep_rec = _load_episode_record(spec, d, run_seq_idx=counts[key])
            all_episodes.append(ep_rec)

    skills_md: dict[str, str] = {}
    if SKILLS_DIR.exists():
        for md in sorted(SKILLS_DIR.glob("*.md")):
            if md.name.lower() != "readme.md":
                skills_md[md.stem] = md.read_text(encoding="utf-8")

    demo_index = {}
    if (DEMO_KEYFRAMES_DIR / "index.json").exists():
        demo_index = json.loads((DEMO_KEYFRAMES_DIR / "index.json").read_text(encoding="utf-8"))

    split_reference: list[dict[str, Any]] = []
    for sub_task in TASK_SORT_PRIORITY:
        canon_task, meta = P.resolve_task(sub_task)
        train_ids = list(P.allowed_instances(canon_task, "train"))
        val_ids = list(P.allowed_instances(canon_task, "val"))
        test_ids = list(P.allowed_instances(canon_task, "test"))
        ran_train = sorted({ep["scene_instance_id"] for ep in all_episodes if ep["sub_task"] == sub_task and ep["split"] == "TRAIN"})
        ran_val = sorted({ep["scene_instance_id"] for ep in all_episodes if ep["sub_task"] == sub_task and ep["split"] == "VAL"})
        ran_test = sorted({ep["scene_instance_id"] for ep in all_episodes if ep["sub_task"] == sub_task and ep["split"] == "TEST"})
        split_reference.append({
            "task_cli": canon_task,
            "sub_task": sub_task,
            "num_instances": meta["num_instances"],
            "step_limit": meta["step_limit"],
            "problems_step_out": list(meta["problems_step_out"]),
            "train_allowed": train_ids,
            "val_allowed": val_ids,
            "test_allowed": test_ids,
            "train_executed": ran_train,
            "val_executed": ran_val,
            "test_executed": ran_test,
        })

    return {
        "generated_at": "2026-11-16",
        "iterations": ITERATION_SPECS,
        "train_slots": [{"sub_task": s, "iid": i, "title": t} for s, i, t in TRAIN_TASK_SLOTS],
        "test_slots": [{"sub_task": s, "iid": i, "title": t} for s, i, t in TEST_TASK_SLOTS],
        "split_reference": split_reference,
        "skills_markdown": skills_md,
        "demo_index": demo_index,
        "episodes": all_episodes,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HexaShell × GenieSim 3.5/3.6 — Unified Episode Explorer (Training &amp; Test Videos: With vs. Without Skills)</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #131b29;
    --panel-alt: #182234;
    --card: #1b263b;
    --border: #2a3954;
    --border-hi: #3b82f6;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --green: #10b981;
    --green-bg: rgba(16, 185, 129, 0.16);
    --amber: #f59e0b;
    --amber-bg: rgba(245, 158, 11, 0.16);
    --red: #ef4444;
    --red-bg: rgba(239, 68, 68, 0.16);
    --blue: #3b82f6;
    --blue-bg: rgba(59, 130, 246, 0.16);
    --purple: #a855f7;
    --purple-bg: rgba(168, 85, 247, 0.18);
    --cyan: #38bdf8;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 13.5px;
    line-height: 1.45;
  }
  a { color: var(--cyan); text-decoration: none; }
  a:hover { text-decoration: underline; }
  code {
    font-family: var(--mono);
    font-size: 12px;
    background: rgba(15, 23, 42, 0.75);
    color: #93c5fd;
    padding: 2px 5px;
    border-radius: 4px;
    border: 1px solid rgba(51, 65, 85, 0.7);
  }

  /* Top Header & Navigation */
  .topbar {
    position: sticky;
    top: 0;
    z-index: 100;
    background: rgba(11, 15, 23, 0.95);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
    padding: 12px 24px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
  }
  .brand-title {
    font-size: 17px;
    font-weight: 700;
    color: #f8fafc;
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .brand-sub {
    font-size: 12px;
    color: var(--muted);
    margin-top: 2px;
  }
  .nav-tabs {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    align-items: center;
  }
  .nav-tab {
    background: var(--panel);
    color: var(--muted);
    border: 1px solid var(--border);
    padding: 7px 14px;
    border-radius: 7px;
    cursor: pointer;
    font-weight: 600;
    font-size: 12.5px;
    transition: all 0.15s;
  }
  .nav-tab:hover {
    color: #fff;
    border-color: #475569;
  }
  .nav-tab.active {
    background: var(--blue);
    color: #fff;
    border-color: var(--blue);
  }
  .jump-pill {
    background: rgba(16, 185, 129, 0.16);
    color: #6ee7b7;
    border: 1px solid #059669;
    padding: 6px 12px;
    border-radius: 7px;
    font-weight: 700;
    font-size: 12px;
    cursor: pointer;
  }
  .jump-pill.test-jump {
    background: rgba(168, 85, 247, 0.2);
    color: #d8b4fe;
    border-color: #9333ea;
  }

  /* Main Container */
  .main-wrap {
    max-width: 1860px;
    margin: 0 auto;
    padding: 18px 24px 60px 24px;
  }

  /* Section Banner Headers */
  .section-banner {
    background: linear-gradient(90deg, rgba(16, 185, 129, 0.18), rgba(19, 27, 41, 0.95));
    border: 1px solid #059669;
    border-left: 6px solid #10b981;
    border-radius: 12px;
    padding: 16px 20px;
    margin: 24px 0 16px 0;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
  }
  .section-banner.test-banner {
    background: linear-gradient(90deg, rgba(168, 85, 247, 0.22), rgba(19, 27, 41, 0.95));
    border-color: #9333ea;
    border-left: 6px solid #a855f7;
    margin-top: 42px;
  }
  .section-banner h2 {
    margin: 0 0 4px 0;
    font-size: 19px;
    color: #f8fafc;
  }
  .section-banner p {
    margin: 0;
    color: #cbd5e1;
    font-size: 13px;
  }

  /* Naming Convention Banner */
  .naming-bar {
    background: var(--panel);
    border: 1px solid var(--border);
    border-left: 4px solid var(--cyan);
    border-radius: 8px;
    padding: 10px 16px;
    margin-bottom: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
  }
  .naming-formula {
    font-family: var(--mono);
    font-size: 12px;
    color: #e2e8f0;
  }
  .naming-formula span {
    padding: 2px 6px;
    border-radius: 4px;
    margin: 0 2px;
  }

  /* Filter Toolbar */
  .filter-bar {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 18px;
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
  }
  .filter-group {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .filter-label {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
  }
  select, input[type="text"] {
    background: #0f172a;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12.5px;
    outline: none;
  }
  select:focus, input[type="text"]:focus {
    border-color: var(--blue);
  }
  .btn {
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 11px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }
  .btn:hover {
    background: #24324c;
    border-color: #475569;
  }
  .btn-primary {
    background: var(--blue);
    border-color: var(--blue);
    color: #fff;
  }
  .btn-primary:hover {
    background: #2563eb;
  }
  .copy-pill {
    font-family: var(--mono);
    font-size: 11.5px;
    background: #0f172a;
    color: #38bdf8;
    border: 1px solid #1e3a8a;
    padding: 3px 8px;
    border-radius: 5px;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 5px;
    transition: all 0.12s;
  }
  .copy-pill:hover {
    background: #172554;
    border-color: #3b82f6;
  }

  /* KPI Strip */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
    margin-bottom: 18px;
  }
  .kpi-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 13px 16px;
  }
  .kpi-title {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
    font-weight: 600;
  }
  .kpi-value {
    font-size: 21px;
    font-weight: 700;
    margin-top: 4px;
  }
  .kpi-sub {
    font-size: 11.5px;
    color: var(--muted);
    margin-top: 3px;
  }

  /* Badges & Pills */
  .badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 5px;
    font-size: 11px;
    font-weight: 700;
    font-family: var(--mono);
    white-space: nowrap;
  }
  .b-pass { background: var(--green-bg); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.45); }
  .b-partial { background: var(--amber-bg); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.45); }
  .b-fail { background: var(--red-bg); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.45); }
  .b-train { background: rgba(16, 185, 129, 0.2); color: #6ee7b7; border: 1px solid #059669; }
  .b-val { background: rgba(245, 158, 11, 0.2); color: #fde68a; border: 1px solid #d97706; }
  .b-test { background: rgba(168, 85, 247, 0.22); color: #d8b4fe; border: 1px solid #9333ea; }
  .b-skills-on { background: var(--blue-bg); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.45); }
  .b-skills-off { background: rgba(148, 163, 184, 0.14); color: #cbd5e1; border: 1px solid #475569; }

  /* Tables */
  .table-wrap {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow-x: auto;
    margin-bottom: 20px;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
  }
  th, td {
    padding: 9px 12px;
    text-align: left;
    border-bottom: 1px solid var(--border);
    vertical-align: middle;
  }
  th {
    background: #192438;
    color: #cbd5e1;
    font-weight: 600;
    font-size: 11.5px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    white-space: nowrap;
  }
  tr:hover {
    background: rgba(255, 255, 255, 0.025);
  }

  /* Side-by-side comparison cards */
  .comp-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px;
    margin-bottom: 22px;
  }
  .comp-card.test-card {
    border-color: rgba(168, 85, 247, 0.45);
  }
  .comp-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    flex-wrap: wrap;
    gap: 10px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 12px;
    margin-bottom: 14px;
  }
  .comp-grid-3 {
    display: grid;
    grid-template-columns: 0.85fr 1.075fr 1.075fr;
    gap: 14px;
  }
  .comp-grid-2 {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
  }
  @media (max-width: 1380px) {
    .comp-grid-3, .comp-grid-2 { grid-template-columns: 1fr; }
  }
  .col-box {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 12px;
    display: flex;
    flex-direction: column;
  }
  .col-top {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 8px;
    margin-bottom: 8px;
  }
  .stage-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    margin: 6px 0 8px 0;
  }
  .stage-chip {
    font-family: var(--mono);
    font-size: 11px;
    padding: 2px 7px;
    border-radius: 4px;
  }
  .stage-pass { background: var(--green-bg); color: #6ee7b7; border: 1px solid #059669; }
  .stage-fail { background: rgba(255,255,255,0.05); color: #94a3b8; border: 1px solid #334155; }

  video {
    width: 100%;
    border-radius: 7px;
    background: #000;
    border: 1px solid var(--border);
  }

  /* Deep Inspector Layout */
  .inspector-grid {
    display: grid;
    grid-template-columns: 540px 1fr;
    gap: 18px;
    align-items: start;
  }
  @media (max-width: 1280px) {
    .inspector-grid { grid-template-columns: 1fr; }
  }
  .sticky-video-pane {
    position: sticky;
    top: 68px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px;
  }
  .cell-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 12px 14px;
    margin-bottom: 10px;
  }
  .cell-card.cell-err {
    border-left: 4px solid var(--red);
  }
  .cell-card.cell-ok {
    border-left: 4px solid var(--green);
  }
  pre.code-block {
    background: #090d16;
    color: #e2e8f0;
    padding: 10px;
    border-radius: 6px;
    border: 1px solid #1e293b;
    font-family: var(--mono);
    font-size: 11.5px;
    overflow-x: auto;
    margin: 6px 0;
    white-space: pre-wrap;
  }
  pre.out-block {
    background: #0d1624;
    color: #cbd5e1;
    padding: 8px 10px;
    border-radius: 6px;
    border: 1px solid #1e293b;
    font-family: var(--mono);
    font-size: 11px;
    overflow-x: auto;
    margin: 6px 0;
    white-space: pre-wrap;
  }
  pre.err-block {
    background: #280c11;
    color: #fca5a5;
    padding: 8px 10px;
    border-radius: 6px;
    border: 1px solid #7f1d1d;
    font-family: var(--mono);
    font-size: 11px;
    overflow-x: auto;
    margin: 6px 0;
    white-space: pre-wrap;
  }
  .thumb-row {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-top: 8px;
  }
  .thumb-row img {
    height: 110px;
    border-radius: 6px;
    border: 1px solid var(--border);
    cursor: pointer;
  }
  .toast {
    position: fixed;
    bottom: 20px;
    right: 24px;
    background: #059669;
    color: #fff;
    padding: 10px 16px;
    border-radius: 8px;
    font-weight: 600;
    font-size: 12.5px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.4);
    z-index: 9999;
    display: none;
  }
</style>
</head>
<body id="top">

<div class="topbar">
  <div>
    <div class="brand-title">
      <span>HexaShell × AgiBot GenieSim 3.5/3.6 — Unified Episode Explorer</span>
      <span class="badge b-skills-on" id="total-ep-badge">Loading...</span>
    </div>
    <div class="brand-sub">
      Top-Level Side-by-Side Videos for <b>Training Split</b> (Demo vs. Without Skills vs. With Skills) &amp; Separate <b>Held-Out Test Split Section</b> (Without Skills vs. With Skills)
    </div>
  </div>
  <div class="nav-tabs">
    <button class="nav-tab active" onclick="switchTab('paired')" id="tab-btn-paired">1. Top-Level Videos: Train &amp; Test (With vs. Without Skills)</button>
    <button class="jump-pill" onclick="jumpToSection('section-train-videos')">⬇ Jump to Training Videos</button>
    <button class="jump-pill test-jump" onclick="jumpToSection('section-test-videos')">⬇ Jump to Test Videos</button>
    <button class="nav-tab" onclick="switchTab('matrix')" id="tab-btn-matrix">2. All Iterations &amp; Episodes Matrix</button>
    <button class="nav-tab" onclick="switchTab('inspector')" id="tab-btn-inspector">3. Deep Episode &amp; Cell Debugger</button>
    <button class="nav-tab" onclick="switchTab('splits')" id="tab-btn-splits">4. Split Coverage &amp; Error Atlas</button>
  </div>
</div>

<div class="main-wrap">
  <!-- Canonical Naming Scheme Legend -->
  <div class="naming-bar">
    <div>
      <strong style="color:#f8fafc;">Canonical Episode Reference ID (click any ID to copy for prompts/debugging):</strong>
      <span class="naming-formula">
        <span style="background:#1e293b;color:#38bdf8;">EP:&lt;sub_task&gt;</span> :
        <span style="background:#1e293b;color:#fcd34d;">i&lt;instance_id&gt;</span> :
        <span style="background:#064e3b;color:#6ee7b7;">&lt;TRAIN|VAL|TEST&gt;</span> :
        <span style="background:#1e293b;color:#cbd5e1;">s&lt;seed&gt;</span> :
        <span style="background:#1e3a8a;color:#93c5fd;">&lt;iter_version&gt;</span>
        <span style="color:#94a3b8;">(e.g. <code>EP:hold_pot:i0:TRAIN:s100:v2-skills-v1</code> or <code>EP:hold_pot:i5:TEST:s1:test-v2-skills-v1</code>)</span>
      </span>
    </div>
    <div style="font-size:12px;color:var(--muted);">
      All HexaShell videos use the vertical layout: <code>head (640×400)</code> on top + <code>left_wrist | right_wrist (318×240 each)</code> below
    </div>
  </div>

  <!-- Global Filter Bar -->
  <div class="filter-bar">
    <div class="filter-group">
      <span class="filter-label">Task Filter</span>
      <select id="f-task" onchange="applyFilters()">
        <option value="ALL">All 10 Manipulation Tasks</option>
      </select>
    </div>
    <div class="filter-group">
      <span class="filter-label">Split Filter</span>
      <select id="f-split" onchange="applyFilters()">
        <option value="ALL">Both Training &amp; Test Sections</option>
        <option value="TRAIN">Training Section Only (TRAIN, seed=100)</option>
        <option value="TEST">Test Section Only (TEST, seed=1)</option>
      </select>
    </div>
    <div class="filter-group">
      <span class="filter-label">Outcome / Skill Delta Filter</span>
      <select id="f-outcome" onchange="applyFilters()">
        <option value="ALL">All Outcomes</option>
        <option value="SOLVED">Solved E2E (100%)</option>
        <option value="PARTIAL">Partial Progress (1% – 99%)</option>
        <option value="FAILED">Failed (0%)</option>
        <option value="GAINED">Improved With Skills (+Delta)</option>
        <option value="REGRESSED">Regressed / Timed Out With Skills</option>
        <option value="HAS_ERROR">Has IK / Python / Sandbox Error</option>
      </select>
    </div>
    <div class="filter-group" style="flex:1;min-width:220px;">
      <span class="filter-label">Search Canonical ID, Task, Instance, Stage, or Code</span>
      <input type="text" id="f-search" placeholder="e.g. hold_pot, i=5, i=10, PickUpOnGripper, EP:..." oninput="applyFilters()" style="width:100%;">
    </div>
    <div class="filter-group" style="justify-content:flex-end;margin-top:14px;">
      <button class="btn" onclick="resetFilters()">Reset Filters</button>
    </div>
  </div>

  <!-- Dynamic KPI Row -->
  <div class="kpi-grid" id="kpi-container"></div>

  <!-- TAB 1: Unified Top-Level View (Section 1: Training Videos + Section 2: Test Videos) -->
  <div id="view-paired"></div>

  <!-- TAB 2: All Iterations & Episodes Matrix -->
  <div id="view-matrix" style="display:none;"></div>

  <!-- TAB 3: Deep Episode & Cell Debugger -->
  <div id="view-inspector" style="display:none;"></div>

  <!-- TAB 4: Train / Val / Test Split & Error Atlas -->
  <div id="view-splits" style="display:none;"></div>
</div>

<div class="toast" id="copy-toast">Copied to clipboard!</div>

<script>
const CATALOG = __CATALOG_JSON__;

let currentTab = 'paired';
let selectedCanonicalId = null;

function showToast(msg) {
  const el = document.getElementById('copy-toast');
  el.textContent = msg;
  el.style.display = 'block';
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => { el.style.display = 'none'; }, 2200);
}

function copyText(txt, label) {
  navigator.clipboard.writeText(txt).then(() => {
    showToast(`Copied ${label || 'reference'}: ${txt}`);
  });
}

function jumpToSection(secId) {
  if (currentTab !== 'paired') {
    switchTab('paired');
  }
  setTimeout(() => {
    const el = document.getElementById(secId);
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }, 50);
}

function esc(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function splitBadge(split) {
  const s = (split || 'TRAIN').toUpperCase();
  const cls = s === 'TRAIN' ? 'b-train' : (s === 'VAL' ? 'b-val' : 'b-test');
  return `<span class="badge ${cls}">SPLIT: ${esc(s)}</span>`;
}

function outcomeBadge(ep) {
  if (!ep) return `<span class="badge b-skills-off">RUNNING / PENDING</span>`;
  if (ep.success) return `<span class="badge b-pass">SOLVED 100% (E2E=1)</span>`;
  if (ep.progress > 0) return `<span class="badge b-partial">PARTIAL (${ep.progress_pct}%)</span>`;
  return `<span class="badge b-fail">FAILED (0.0%)</span>`;
}

function renderStages(ep) {
  if (!ep || !ep.stages || !ep.stages.length) {
    return `<span class="stage-chip stage-fail">No stage breakdown yet</span>`;
  }
  return ep.stages.map(s => {
    const cls = s.passed ? 'stage-pass' : 'stage-fail';
    return `<span class="stage-chip ${cls}" title="Stage #${s.index}: ${esc(s.name)} = ${s.score}">#${s.index} ${esc(s.name)}: ${s.score.toFixed(0)}</span>`;
  }).join('');
}

function renderTagPills(ep) {
  if (!ep || !ep.tags) return '';
  return ep.tags.map(t => {
    let cls = 'b-skills-off';
    if (t.severity === 'pass') cls = 'b-pass';
    else if (t.severity === 'warn' || t.severity === 'partial') cls = 'b-partial';
    else if (t.severity === 'error') cls = 'b-fail';
    else if (t.severity === 'info') cls = 'b-skills-on';
    return `<span class="badge ${cls}" title="${esc(t.detail)}" style="margin-right:4px;margin-bottom:4px;">${esc(t.label)}</span>`;
  }).join('');
}

function initSelectors() {
  document.getElementById('total-ep-badge').textContent = `${CATALOG.episodes.length} Episodes Indexed`;

  const taskSel = document.getElementById('f-task');
  TASK_ORDER_LIST.forEach(sub => {
    const opt = document.createElement('option');
    opt.value = sub;
    opt.textContent = `${sub} (g2op_manip_${sub === 'hold_pot' ? 'bimanual_hold_pot' : sub})`;
    taskSel.appendChild(opt);
  });

  const defaultEp = CATALOG.episodes.find(e => e.sub_task === 'hold_pot' && e.skills) || CATALOG.episodes[0];
  if (defaultEp) selectedCanonicalId = defaultEp.canonical_id;
}

const TASK_ORDER_LIST = [
  "place_block_into_box",
  "take_wrong_item_shelf",
  "open_door",
  "stock_and_straighten_shelf",
  "sorting_packages",
  "hold_pot",
  "pour_workpiece",
  "clean_the_desktop",
  "scoop_popcorn",
  "sorting_packages_continuous"
];

function slotMatchesFilter(subTask, iid, splitName, epNoSkills, epWithSkills) {
  const fTask = document.getElementById('f-task').value;
  const fSplit = document.getElementById('f-split').value;
  const fOutcome = document.getElementById('f-outcome').value;
  const q = document.getElementById('f-search').value.trim().toLowerCase();

  if (fTask !== 'ALL' && subTask !== fTask) return false;
  if (fSplit !== 'ALL' && splitName !== fSplit) return false;

  const eps = [epNoSkills, epWithSkills].filter(Boolean);
  if (fOutcome === 'SOLVED' && !eps.some(e => e.success)) return false;
  if (fOutcome === 'PARTIAL' && !eps.some(e => !e.success && e.progress > 0)) return false;
  if (fOutcome === 'FAILED' && !eps.some(e => !e.success && e.progress <= 0)) return false;
  if (fOutcome === 'HAS_ERROR' && !eps.some(e => e.tags.some(t => t.severity === 'error'))) return false;
  if (fOutcome === 'GAINED') {
    if (!epNoSkills || !epWithSkills) return false;
    if (epWithSkills.progress <= epNoSkills.progress && !(epWithSkills.success && !epNoSkills.success)) return false;
  }
  if (fOutcome === 'REGRESSED') {
    if (!epNoSkills || !epWithSkills) return false;
    if (epWithSkills.progress >= epNoSkills.progress) return false;
  }

  if (q) {
    const hay = [
      subTask,
      `i=${iid}`,
      `instance=${iid}`,
      splitName,
      ...eps.map(ep => [
        ep.canonical_id,
        ep.episode_dir,
        ep.display_title,
        ep.instruction,
        ep.version_tag,
        ep.stages.map(s => s.name).join(' '),
        ep.tags.map(t => t.label + ' ' + t.detail).join(' ')
      ].join(' '))
    ].join(' ').toLowerCase();
    if (!hay.includes(q)) return false;
  }
  return true;
}

function renderKPIs() {
  const iter3 = CATALOG.episodes.filter(e => e.iter_id === 'iter3_g4_noskills_v2');
  const iter4 = CATALOG.episodes.filter(e => e.iter_id === 'iter4_g4_skills_v1');
  const iter5a = CATALOG.episodes.filter(e => e.iter_id === 'iter5a_test_noskills');
  const iter5b = CATALOG.episodes.filter(e => e.iter_id === 'iter5b_test_skills');

  const avg = arr => arr.length ? (arr.reduce((a, b) => a + b.progress_pct, 0) / arr.length).toFixed(1) : '0.0';
  const e2e = arr => arr.filter(e => e.success).length;

  const testStatusHtml = (iter5a.length || iter5b.length)
    ? `${e2e(iter5b)}/${iter5b.length || 11} With Skills vs. ${e2e(iter5a)}/${iter5a.length || 11} No-Skills`
    : `Executing on 7 GPUs (seed=1)...`;

  const html = `
    <div class="kpi-card">
      <div class="kpi-title">TRAIN · Without Skills (Iter 3 · v2-noskills)</div>
      <div class="kpi-value" style="color:var(--cyan);">${e2e(iter3)} / ${iter3.length} (${((e2e(iter3)/(iter3.length||1))*100).toFixed(1)}%)</div>
      <div class="kpi-sub">Mean Stage Progress: <b>${avg(iter3)}%</b> · <code>seed=100</code></div>
    </div>
    <div class="kpi-card">
      <div class="kpi-title">TRAIN · With Skills (Iter 4 · v2-skills-v1)</div>
      <div class="kpi-value" style="color:var(--green);">${e2e(iter4)} / ${iter4.length} (${((e2e(iter4)/(iter4.length||1))*100).toFixed(1)}%)</div>
      <div class="kpi-sub">Mean Stage Progress: <b>${avg(iter4)}%</b> (<b>+${(avg(iter4) - avg(iter3)).toFixed(1)} pp</b>) · <code>seed=100</code></div>
    </div>
    <div class="kpi-card">
      <div class="kpi-title">TEST · Without Skills (Iter 5a · test-v2-noskills)</div>
      <div class="kpi-value" style="color:#d8b4fe;">${e2e(iter5a)} / ${iter5a.length || 11} ${iter5a.length ? `(${((e2e(iter5a)/iter5a.length)*100).toFixed(1)}%)` : '(Running)'}</div>
      <div class="kpi-sub">Mean Stage Progress: <b>${avg(iter5a)}%</b> · <code>SPLIT: TEST (seed=1)</code></div>
    </div>
    <div class="kpi-card">
      <div class="kpi-title">TEST · With Skills (Iter 5b · test-v2-skills-v1)</div>
      <div class="kpi-value" style="color:#c084fc;">${e2e(iter5b)} / ${iter5b.length || 11} ${iter5b.length ? `(${((e2e(iter5b)/iter5b.length)*100).toFixed(1)}%)` : '(Running)'}</div>
      <div class="kpi-sub">Mean Stage Progress: <b>${avg(iter5b)}%</b> · ${testStatusHtml}</div>
    </div>
  `;
  document.getElementById('kpi-container').innerHTML = html;
}

function renderEpisodeColumn(colTitle, ep, prevIterEp, pendingHint) {
  if (!ep) {
    return `
      <div class="col-box" style="justify-content:center;align-items:center;min-height:280px;text-align:center;color:var(--muted);">
        <div style="font-weight:700;font-size:14px;color:#e2e8f0;margin-bottom:6px;">${esc(colTitle)}</div>
        <span class="badge b-test" style="margin-bottom:8px;">RUNNING ON GCE VM (sugnet-dm05-genie-vm)</span>
        <div style="font-size:12px;max-width:360px;">${esc(pendingHint || 'Episode rollout is currently executing on the simulator and will appear here automatically once rendered.')}</div>
      </div>
    `;
  }
  return `
    <div class="col-box">
      <div class="col-top">
        <div>
          <div style="font-weight:700;color:#f8fafc;font-size:14px;">${esc(colTitle)}</div>
          <div style="margin-top:4px;">
            <span class="copy-pill" onclick="copyText('${esc(ep.canonical_id)}', 'Canonical ID')" title="Click to copy canonical ID for debugging">
              📋 ${esc(ep.canonical_id)}
            </span>
          </div>
          <div style="font-size:11px;color:var(--muted);margin-top:3px;">
            Iteration: <b>${esc(ep.iter_short)}</b> · Dir: <code>runs/${esc(ep.rel_dir)}</code>
          </div>
        </div>
        ${outcomeBadge(ep)}
      </div>

      <div style="background:rgba(0,0,0,0.28);padding:6px 10px;border-radius:6px;font-size:12px;display:flex;flex-wrap:wrap;gap:10px;margin-bottom:6px;">
        <span><b>Progress:</b> ${ep.progress_pct}% (${ep.stages_passed}/${ep.stages_total})</span>
        <span><b>Steps:</b> ${ep.step}/${ep.step_limit}</span>
        <span><b>Turns:</b> ${ep.turns} (${ep.cells_count} cells)</span>
        <span><b>End:</b> <code>${esc(ep.end)}</code></span>
      </div>

      <div class="stage-bar">${renderStages(ep)}</div>
      <div style="margin-bottom:6px;">${renderTagPills(ep)}</div>

      <div style="font-size:11.5px;color:#a3be8c;margin-bottom:4px;">
        30Hz Composite Rollout Video (head on top | left_wrist &amp; right_wrist below):
      </div>
      ${ep.videos.tiled_mp4 ? `
        <video controls preload="metadata">
          <source src="${esc(ep.videos.tiled_mp4)}" type="video/mp4">
        </video>
      ` : `<div style="padding:20px;background:#090d16;border-radius:6px;text-align:center;color:var(--muted);">Video transcoding in progress...</div>`}

      <div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px;flex-wrap:wrap;gap:6px;">
        <button class="btn btn-primary" onclick="openInInspector('${esc(ep.canonical_id)}')">
          🔍 Debug REPL Cells (${ep.cells_count} cells)
        </button>
        ${ep.videos.head_webm ? `
          <details>
            <summary style="cursor:pointer;color:var(--cyan);font-size:11.5px;">▸ Raw 30Hz .webm streams</summary>
            <div style="margin-top:6px;display:grid;gap:6px;">
              <video controls preload="none"><source src="${esc(ep.videos.head_webm)}" type="video/webm"></video>
              <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
                <video controls preload="none"><source src="${esc(ep.videos.left_wrist_webm)}" type="video/webm"></video>
                <video controls preload="none"><source src="${esc(ep.videos.right_wrist_webm)}" type="video/webm"></video>
              </div>
            </div>
          </details>
        ` : ''}
      </div>

      ${prevIterEp ? `
        <details style="margin-top:8px;border-top:1px solid var(--border);padding-top:6px;">
          <summary style="cursor:pointer;color:var(--muted);font-size:11.5px;">
            ▸ Compare Iter 1 Pre-Fix Rollout (<code>${esc(prevIterEp.canonical_id)}</code> — ${prevIterEp.progress_pct}%, ${prevIterEp.step} steps)
          </summary>
          <div style="margin-top:6px;">
            <video controls preload="none"><source src="${esc(prevIterEp.videos.tiled_mp4)}" type="video/mp4"></video>
            <button class="btn" style="margin-top:4px;" onclick="openInInspector('${esc(prevIterEp.canonical_id)}')">Inspect Iter 1 Cells</button>
          </div>
        </details>
      ` : ''}
    </div>
  `;
}

function renderPairedView() {
  const iter1Map = {};
  const iter3Map = {};
  const iter4Map = {};
  const iter5aMap = {};
  const iter5bMap = {};
  const iter6Map = {};
  const iter7Map = {};
  const iter8Map = {};
  const iter9Map = {};

  CATALOG.episodes.forEach(ep => {
    const k = `${ep.sub_task}__${ep.scene_instance_id}`;
    if (ep.iter_id === 'iter1_g4_noskills_v1') iter1Map[k] = ep;
    if (ep.iter_id === 'iter3_g4_noskills_v2') iter3Map[k] = ep;
    if (ep.iter_id === 'iter4_g4_skills_v1') iter4Map[k] = ep;
    if (ep.iter_id === 'iter5a_test_noskills') iter5aMap[k] = ep;
    if (ep.iter_id === 'iter5b_test_skills') iter5bMap[k] = ep;
    if (ep.iter_id === 'iter6_test_skills_generalized') iter6Map[k] = ep;
    if (ep.iter_id === 'iter7_test_skills_generalized_v3') iter7Map[k] = ep;
    if (ep.iter_id === 'iter8_test_skills_generalized_v4') iter8Map[k] = ep;
    if (ep.iter_id === 'iter9_test_skills_generalized_v5') iter9Map[k] = ep;
  });

  const fSplit = document.getElementById('f-split').value;

  // =========================================================================
  // SECTION 1: TRAINING SPLIT EPISODES (Demo + Without Skills + With Skills)
  // =========================================================================
  let trainSectionHtml = '';
  if (fSplit === 'ALL' || fSplit === 'TRAIN') {
    let trainRowsHtml = '';
    let trainCardsHtml = '';

    CATALOG.train_slots.forEach(slot => {
      const k = `${slot.sub_task}__${slot.iid}`;
      const e1 = iter1Map[k];
      const e3 = iter3Map[k];
      const e4 = iter4Map[k];
      if (!slotMatchesFilter(slot.sub_task, slot.iid, 'TRAIN', e3, e4)) return;

      const refEp = e4 || e3;
      if (!refEp) return;

      const delta = ((e4 ? e4.progress_pct : 0) - (e3 ? e3.progress_pct : 0)).toFixed(1);
      const deltaBadge = delta > 0
        ? `<span class="badge b-pass">+${delta} pp ${e4 && e4.success && !(e3 && e3.success) ? '🏆 NEW E2E' : ''}</span>`
        : (delta < 0 ? `<span class="badge b-fail">${delta} pp</span>` : `<span class="badge b-skills-off">0.0 pp ${e4 && e4.success ? '(-' + (e3.step - e4.step) + ' steps)' : ''}</span>`);

      trainRowsHtml += `
        <tr>
          <td>
            <a href="#train-pair-${esc(k)}" style="font-weight:700;">${esc(slot.title)} (i=${slot.iid})</a>
            <div style="font-size:11px;color:var(--muted);"><code>${esc(refEp.task_cli)}</code> · instance=<code>${slot.iid}</code> · seed=<code>100</code></div>
          </td>
          <td>${splitBadge('TRAIN')}</td>
          <td>
            <code>${esc(refEp.videos.demo_label)}</code>
          </td>
          <td>
            ${outcomeBadge(e3)}
            <div style="font-size:11px;color:var(--muted);margin-top:2px;">${e3.step}/${e3.step_limit}s · ${e3.turns}t · <code>${esc(e3.end)}</code></div>
            <div style="margin-top:3px;">
              <span class="copy-pill" onclick="copyText('${esc(e3.canonical_id)}', 'Train No-Skills ID')">📋 ${esc(e3.canonical_id)}</span>
            </div>
          </td>
          <td>
            ${outcomeBadge(e4)}
            ${e4 ? `<div style="font-size:11px;color:var(--muted);margin-top:2px;">${e4.step}/${e4.step_limit}s · ${e4.turns}t · <code>${esc(e4.end)}</code></div>` : ''}
            ${e4 ? `<div style="margin-top:3px;"><span class="copy-pill" onclick="copyText('${esc(e4.canonical_id)}', 'Train With-Skills ID')">📋 ${esc(e4.canonical_id)}</span></div>` : ''}
          </td>
          <td>${deltaBadge}</td>
          <td>
            <div style="display:flex;gap:6px;flex-wrap:wrap;">
              <a href="#train-pair-${esc(k)}" class="btn" style="text-decoration:none;">🎬 View 3 Videos</a>
              <button class="btn" onclick="openInInspector('${esc(e3.canonical_id)}')">🔍 No-Skills</button>
              ${e4 ? `<button class="btn btn-primary" onclick="openInInspector('${esc(e4.canonical_id)}')">🔍 With-Skills</button>` : ''}
            </div>
          </td>
        </tr>
      `;

      const skillMd = CATALOG.skills_markdown[slot.sub_task] || '';
      const demoInfo = CATALOG.demo_index[slot.sub_task] || CATALOG.demo_index['sorting_packages'] || {};

      trainCardsHtml += `
        <div class="comp-card" id="train-pair-${esc(k)}">
          <div class="comp-header">
            <div>
              <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                <h3 style="margin:0;font-size:16px;color:#f8fafc;">[TRAIN] ${esc(slot.title)} (instance=${slot.iid}, seed=100)</h3>
                ${splitBadge('TRAIN')}
                <span class="badge b-skills-off">task = ${esc(refEp.task_cli)}</span>
                <span class="badge b-skills-off">step_limit = ${refEp.step_limit} (StepOut: ${refEp.problems_step_out.join(' / ')})</span>
              </div>
              <div style="margin-top:5px;color:#cbd5e1;font-size:12.5px;">
                <b>Instruction:</b> ${esc(refEp.instruction)}
              </div>
            </div>
            <div style="display:flex;gap:8px;align-items:center;">
              <button class="btn btn-primary" onclick="syncPlayCard('train-pair-${esc(k)}')">▶ Play / Sync All 3 Videos</button>
              <a href="#top" style="font-size:12px;">↑ Top</a>
            </div>
          </div>

          <div class="comp-grid-3">
            <!-- Column 1: Official Training Demo Video -->
            <div class="col-box">
              <div class="col-top">
                <div>
                  <div style="font-weight:700;color:#f8fafc;font-size:14px;">1. Training Example Video (Expert Demo)</div>
                  <div style="font-size:11.5px;color:var(--muted);margin-top:3px;"><code>${esc(refEp.videos.demo_label)}</code></div>
                </div>
                <span class="badge b-skills-on">DEMO (${demoInfo.demos_analyzed || 20} analyzed)</span>
              </div>
              <div style="background:rgba(0,0,0,0.28);padding:6px 10px;border-radius:6px;font-size:12px;margin-bottom:8px;">
                <b>Dataset Horizon:</b> ${(demoInfo.frames_range || [0,0])[0]}–${(demoInfo.frames_range || [0,0])[1]} frames (30Hz)
              </div>
              <div style="font-size:11.5px;color:#a3be8c;margin-bottom:4px;">
                Official GenieSim 3.0 Training Demonstration Video (H.264):
              </div>
              <video controls preload="metadata">
                <source src="${esc(refEp.videos.demo_mp4)}" type="video/mp4">
              </video>
              ${skillMd ? `
                <details style="margin-top:10px;">
                  <summary style="cursor:pointer;color:#34d399;font-weight:600;font-size:12px;">
                    ▸ View Synthesized Gemini 4 Skill (<code>skills/geniesim/${esc(slot.sub_task)}.md</code>)
                  </summary>
                  <pre class="code-block" style="max-height:280px;overflow-y:auto;">${esc(skillMd)}</pre>
                </details>
              ` : ''}
            </div>

            <!-- Column 2: HexaShell Without Skills (Iter 3) -->
            ${renderEpisodeColumn('2. HexaShell Execution WITHOUT Skills (skills=false)', e3, e1)}

            <!-- Column 3: HexaShell With Skills (Iter 4) -->
            ${renderEpisodeColumn('3. HexaShell Execution WITH Skills (skills=true)', e4, null)}
          </div>
        </div>
      `;
    });

    trainSectionHtml = `
      <div class="section-banner" id="section-train-videos">
        <div>
          <h2>Section 1 — Training Split Episodes (<code>SPLIT: TRAIN</code>, <code>seed=100</code>): Training Demo vs. Without Skills vs. With Skills</h2>
          <p>Side-by-side top-level viewing of (1) Official Training Dataset Example Video, (2) HexaShell Without Skills (<code>Iter 3 · v2-noskills</code>), and (3) HexaShell With Gemini 4 Skills (<code>Iter 4 · v2-skills-v1</code>).</p>
        </div>
        <button class="jump-pill test-jump" onclick="jumpToSection('section-test-videos')">⬇ Jump to Section 2: Held-Out Test Split Videos →</button>
      </div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Training Task &amp; Instance (Click to Jump to 3-Video Card)</th>
              <th>Split</th>
              <th>1. Training Demo Video</th>
              <th>2. Without Skills (Iter 3 · v2-noskills)</th>
              <th>3. With Skills (Iter 4 · v2-skills-v1)</th>
              <th>Skill Delta</th>
              <th>Quick Actions</th>
            </tr>
          </thead>
          <tbody>${trainRowsHtml}</tbody>
        </table>
      </div>
      ${trainCardsHtml}
    `;
  }

  // =========================================================================
  // SECTION 2: HELD-OUT TEST SPLIT EPISODES (Without Skills vs. With Skills)
  // =========================================================================
  let testSectionHtml = '';
  if (fSplit === 'ALL' || fSplit === 'TEST') {
    let testRowsHtml = '';
    let testCardsHtml = '';

    CATALOG.test_slots.forEach(slot => {
      const k = `${slot.sub_task}__${slot.iid}`;
      const tNo = iter5aMap[k];
      const tSk = iter5bMap[k];
      const tGen = iter6Map[k];
      const tGenV3 = iter7Map[k];
      const tGenV4 = iter8Map[k];
      const tGenV5 = iter9Map[k];
      if (!slotMatchesFilter(slot.sub_task, slot.iid, 'TEST', tNo, tGenV5 || tGenV4 || tGenV3 || tGen || tSk)) return;

      const expNoId = tNo ? tNo.canonical_id : `EP:${slot.sub_task}:i${slot.iid}:TEST:s1:test-v2-noskills`;
      const expSkId = tSk ? tSk.canonical_id : `EP:${slot.sub_task}:i${slot.iid}:TEST:s1:test-v2-skills-v1`;
      const expGenId = tGen ? tGen.canonical_id : `EP:${slot.sub_task}:i${slot.iid}:TEST:s1:test-v2-skills-gen`;
      const expGenV3Id = tGenV3 ? tGenV3.canonical_id : `EP:${slot.sub_task}:i${slot.iid}:TEST:s1:test-v2-skills-gen-v3`;
      const expGenV4Id = tGenV4 ? tGenV4.canonical_id : `EP:${slot.sub_task}:i${slot.iid}:TEST:s1:test-v2-skills-gen-v4`;
      const expGenV5Id = tGenV5 ? tGenV5.canonical_id : `EP:${slot.sub_task}:i${slot.iid}:TEST:s1:test-v2-skills-gen-v5`;

      const bestSk = [tGenV5, tGenV4, tGenV3, tGen, tSk].filter(Boolean).sort((a, b) => b.progress_pct - a.progress_pct)[0];
      let deltaBadge = `<span class="badge b-test">PENDING</span>`;
      if (tNo && bestSk) {
        const d = (bestSk.progress_pct - tNo.progress_pct).toFixed(1);
        deltaBadge = d > 0
          ? `<span class="badge b-pass">+${d} pp ${bestSk.success && !tNo.success ? '🏆 NEW E2E' : ''}</span>`
          : (d < 0 ? `<span class="badge b-fail">${d} pp</span>` : `<span class="badge b-skills-off">0.0 pp</span>`);
      }

      testRowsHtml += `
        <tr>
          <td>
            <a href="#test-pair-${esc(k)}" style="font-weight:700;color:#d8b4fe;">${esc(slot.title)}</a>
            <div style="font-size:11px;color:var(--muted);"><code>g2op_manip_${esc(slot.sub_task === 'hold_pot' ? 'bimanual_hold_pot' : slot.sub_task)}</code> · instance=<code>${slot.iid}</code> · seed=<code>1</code></div>
          </td>
          <td>${splitBadge('TEST')}</td>
          <td>
            ${outcomeBadge(tNo)}
            ${tNo ? `<div style="font-size:11px;color:var(--muted);margin-top:2px;">${tNo.step}/${tNo.step_limit}s · ${tNo.turns}t · <code>${esc(tNo.end)}</code></div>` : ''}
            <div style="margin-top:3px;">
              <span class="copy-pill" onclick="copyText('${esc(expNoId)}', 'Test No-Skills ID')">📋 ${esc(expNoId)}</span>
            </div>
          </td>
          <td>
            ${outcomeBadge(tSk)}
            ${tSk ? `<div style="font-size:11px;color:var(--muted);margin-top:2px;">${tSk.step}/${tSk.step_limit}s · ${tSk.turns}t · <code>${esc(tSk.end)}</code></div>` : ''}
            <div style="margin-top:3px;">
              <span class="copy-pill" onclick="copyText('${esc(expSkId)}', 'Test With-Skills v1 ID')">📋 ${esc(expSkId)}</span>
            </div>
            ${tGen ? `
              <div style="margin-top:6px;padding-top:6px;border-top:1px dashed var(--border);">
                <div style="font-size:11px;font-weight:700;color:#34d399;">Generalized Skill v2: ${outcomeBadge(tGen)}</div>
                <div style="font-size:11px;color:var(--muted);margin-top:2px;">${tGen.step}/${tGen.step_limit}s · ${tGen.turns}t · <code>${esc(tGen.end)}</code></div>
                <span class="copy-pill" onclick="copyText('${esc(expGenId)}', 'Test Generalized Skill v2 ID')">📋 ${esc(expGenId)}</span>
              </div>
            ` : ''}
            ${tGenV3 ? `
              <div style="margin-top:6px;padding-top:6px;border-top:1px dashed var(--border);">
                <div style="font-size:11px;font-weight:700;color:#38bdf8;">Generalized Skill v3 (Side Laptop + Arm Cam): ${outcomeBadge(tGenV3)}</div>
                <div style="font-size:11px;color:var(--muted);margin-top:2px;">${tGenV3.step}/${tGenV3.step_limit}s · ${tGenV3.turns}t · <code>${esc(tGenV3.end)}</code></div>
                <span class="copy-pill" onclick="copyText('${esc(expGenV3Id)}', 'Test Generalized Skill v3 ID')">📋 ${esc(expGenV3Id)}</span>
              </div>
            ` : ''}
            ${tGenV4 ? `
              <div style="margin-top:6px;padding-top:6px;border-top:1px dashed var(--border);">
                <div style="font-size:11px;font-weight:700;color:#f59e0b;">Generalized Skill v4 (Stage Verify + Side/Behind Lid): ${outcomeBadge(tGenV4)}</div>
                <div style="font-size:11px;color:var(--muted);margin-top:2px;">${tGenV4.step}/${tGenV4.step_limit}s · ${tGenV4.turns}t · <code>${esc(tGenV4.end)}</code></div>
                <span class="copy-pill" onclick="copyText('${esc(expGenV4Id)}', 'Test Generalized Skill v4 ID')">📋 ${esc(expGenV4Id)}</span>
              </div>
            ` : ''}
            ${tGenV5 ? `
              <div style="margin-top:6px;padding-top:6px;border-top:1px dashed var(--border);">
                <div style="font-size:11px;font-weight:700;color:#c084fc;">Generalized Skill v5 (Stop &amp; Look at Contact): ${outcomeBadge(tGenV5)}</div>
                <div style="font-size:11px;color:var(--muted);margin-top:2px;">${tGenV5.step}/${tGenV5.step_limit}s · ${tGenV5.turns}t · <code>${esc(tGenV5.end)}</code></div>
                <span class="copy-pill" onclick="copyText('${esc(expGenV5Id)}', 'Test Generalized Skill v5 ID')">📋 ${esc(expGenV5Id)}</span>
              </div>
            ` : ''}
          </td>
          <td>${deltaBadge}</td>
          <td>
            <div style="display:flex;gap:6px;flex-wrap:wrap;">
              <a href="#test-pair-${esc(k)}" class="btn" style="text-decoration:none;">🎬 View Test Videos</a>
              ${tNo ? `<button class="btn" onclick="openInInspector('${esc(tNo.canonical_id)}')">🔍 No-Skills</button>` : ''}
              ${tSk ? `<button class="btn btn-primary" onclick="openInInspector('${esc(tSk.canonical_id)}')">🔍 Skills v1</button>` : ''}
              ${tGen ? `<button class="btn btn-primary" style="background:#059669;border-color:#059669;" onclick="openInInspector('${esc(tGen.canonical_id)}')">🔍 Generalized v2</button>` : ''}
              ${tGenV3 ? `<button class="btn btn-primary" style="background:#0284c7;border-color:#0284c7;" onclick="openInInspector('${esc(tGenV3.canonical_id)}')">🔍 Generalized v3</button>` : ''}
              ${tGenV4 ? `<button class="btn btn-primary" style="background:#d97706;border-color:#d97706;" onclick="openInInspector('${esc(tGenV4.canonical_id)}')">🔍 Generalized v4</button>` : ''}
              ${tGenV5 ? `<button class="btn btn-primary" style="background:#9333ea;border-color:#9333ea;" onclick="openInInspector('${esc(tGenV5.canonical_id)}')">🔍 Generalized v5</button>` : ''}
            </div>
          </td>
        </tr>
      `;

      const skillMd = CATALOG.skills_markdown[slot.sub_task] || '';
      const instrText = (tGenV5 && tGenV5.instruction) || (tGenV4 && tGenV4.instruction) || (tGenV3 && tGenV3.instruction) || (tGen && tGen.instruction) || (tSk && tSk.instruction) || (tNo && tNo.instruction) || `Held-out test instance i=${slot.iid} (seed=1) for ${slot.sub_task}`;
      const gridClass = 'comp-grid-2';

      testCardsHtml += `
        <div class="comp-card test-card" id="test-pair-${esc(k)}">
          <div class="comp-header">
            <div>
              <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                <h3 style="margin:0;font-size:16px;color:#f8fafc;">[HELD-OUT TEST] ${esc(slot.title)} (instance=${slot.iid}, seed=1)</h3>
                ${splitBadge('TEST')}
                <span class="badge b-skills-off">sub_task = ${esc(slot.sub_task)}</span>
                <span class="badge b-skills-off">instance_id = ${slot.iid}</span>
                <span class="badge b-skills-off">seed = 1</span>
              </div>
              <div style="margin-top:5px;color:#cbd5e1;font-size:12.5px;">
                <b>Instruction:</b> ${esc(instrText)}
              </div>
            </div>
            <div style="display:flex;gap:8px;align-items:center;">
              <button class="btn btn-primary" onclick="syncPlayCard('test-pair-${esc(k)}')">▶ Play / Sync All Test Videos</button>
              <a href="#section-test-videos" style="font-size:12px;">↑ Test Table</a>
              <a href="#top" style="font-size:12px;">↑ Top</a>
            </div>
          </div>

          <div class="${gridClass}">
            <!-- Column 1: Test Execution Without Skills (Iter 5a) -->
            ${renderEpisodeColumn(
              `1. Held-Out Test WITHOUT Skills (skills=false · i=${slot.iid}, seed=1)`,
              tNo,
              null,
              `Expected ID: ${expNoId}. Executing on sugnet-dm05-genie-vm with HEXASHELL_GENIESIM_SPLIT=test and HEXASHELL_SKILLS=false.`
            )}

            <!-- Column 2: Test Execution With v1 Skills (Iter 5b) -->
            ${renderEpisodeColumn(
              `2. Held-Out Test WITH Original Skill v1 (clean_the_desktop.md · i=${slot.iid}, seed=1)`,
              tSk,
              null,
              `Expected ID: ${expSkId}. Executing on sugnet-dm05-genie-vm with HEXASHELL_GENIESIM_SPLIT=test and HEXASHELL_SKILLS=true.`
            )}

            <!-- Column 3 (for clean_the_desktop): Test Execution With Generalized Skill v2 (Iter 6) -->
            ${(slot.sub_task === 'clean_the_desktop' || tGen) ? renderEpisodeColumn(
              `3. Held-Out Test WITH Generalized Skill v2 (clean_the_desktop_generalized.md · i=${slot.iid}, seed=1)`,
              tGen,
              null,
              `Expected ID: ${expGenId}. Executing on sugnet-dm05-genie-vm with clean_the_desktop_generalized.md (v2).`
            ) : ''}

            <!-- Column 4 (for clean_the_desktop): Test Execution With Generalized Skill v3 (Iter 7: Side Laptop + Arm Cam) -->
            ${(slot.sub_task === 'clean_the_desktop' || tGenV3) ? renderEpisodeColumn(
              `4. Held-Out Test WITH Generalized Skill v3 (Side Laptop + Arm Camera · i=${slot.iid}, seed=1)`,
              tGenV3,
              null,
              `Expected ID: ${expGenV3Id}. Executing on sugnet-dm05-genie-vm with clean_the_desktop_generalized.md (v3: side laptop approach + wrist camera verification).`
            ) : ''}

            <!-- Column 5 (for clean_the_desktop): Test Execution With Generalized Skill v4 (Iter 8: Stage Verify + Side/Behind Lid) -->
            ${(slot.sub_task === 'clean_the_desktop' || tGenV4) ? renderEpisodeColumn(
              `5. Held-Out Test WITH Generalized Skill v4 (Stage Verify + Start Behind Lid · i=${slot.iid}, seed=1)`,
              tGenV4,
              null,
              `Expected ID: ${expGenV4Id}. Executing on sugnet-dm05-genie-vm with clean_the_desktop_generalized.md (v4: per-stage camera verification + start well behind lid before contact).`
            ) : ''}

            <!-- Column 6 (for clean_the_desktop): Test Execution With Generalized Skill v5 (Iter 9: Stop & Look at Contact) -->
            ${(slot.sub_task === 'clean_the_desktop' || tGenV5) ? renderEpisodeColumn(
              `6. Held-Out Test WITH Generalized Skill v5 (Stop & Look at Lid Contact · i=${slot.iid}, seed=1)`,
              tGenV5,
              null,
              `Expected ID: ${expGenV5Id}. Executing on sugnet-dm05-genie-vm with clean_the_desktop_generalized.md (v5: stop and call robot.look at lid contact before sweeping down).`
            ) : ''}
          </div>

          ${skillMd ? `
            <details style="margin-top:10px;">
              <summary style="cursor:pointer;color:#d8b4fe;font-weight:600;font-size:12px;">
                ▸ View Hash-Locked Gemini 4 Skill Used for This Test Task (<code>skills/geniesim/${esc(slot.sub_task)}.md</code>)
              </summary>
              <pre class="code-block" style="max-height:240px;overflow-y:auto;">${esc(skillMd)}</pre>
            </details>
          ` : ''}
        </div>
      `;
    });

    testSectionHtml = `
      <div class="section-banner test-banner" id="section-test-videos">
        <div>
          <h2>Section 2 — Held-Out Test Split Episodes (<code>SPLIT: TEST</code>, <code>seed=1</code>): Without Skills vs. With Locked Skills</h2>
          <p>Dedicated side-by-side comparison of unseen held-out test instances (<code>i=5</code> and <code>i=15</code>, <code>seed=1</code>) executed by HexaShell <b>Without Skills (<code>Iter 5a · test-v2-noskills</code>)</b> vs. <b>With Frozen Gemini 4 Skills (<code>Iter 5b · test-v2-skills-v1</code>)</b>.</p>
        </div>
        <button class="jump-pill" onclick="jumpToSection('section-train-videos')">⬆ Back to Section 1: Training Split Videos</button>
      </div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Held-Out Test Task &amp; Instance (Click to Jump to Test Video Card)</th>
              <th>Split</th>
              <th>1. Test Without Skills (Iter 5a · test-v2-noskills)</th>
              <th>2. Test With Locked Skills (Iter 5b · test-v2-skills-v1)</th>
              <th>Test Skill Delta</th>
              <th>Quick Actions</th>
            </tr>
          </thead>
          <tbody>${testRowsHtml}</tbody>
        </table>
      </div>
      ${testCardsHtml}
    `;
  }

  document.getElementById('view-paired').innerHTML = trainSectionHtml + testSectionHtml;
}

function syncPlayCard(cardId) {
  const card = document.getElementById(cardId);
  if (!card) return;
  const vids = card.querySelectorAll('.col-box > video');
  vids.forEach(v => {
    v.currentTime = 0;
    v.play().catch(() => {});
  });
}

function renderMatrixView() {
  const fTask = document.getElementById('f-task').value;
  const fSplit = document.getElementById('f-split').value;
  const fOutcome = document.getElementById('f-outcome').value;
  const q = document.getElementById('f-search').value.trim().toLowerCase();

  const eps = CATALOG.episodes.filter(ep => {
    if (fTask !== 'ALL' && ep.sub_task !== fTask) return false;
    if (fSplit !== 'ALL' && ep.split !== fSplit) return false;
    if (fOutcome === 'SOLVED' && !ep.success) return false;
    if (fOutcome === 'PARTIAL' && (ep.success || ep.progress <= 0)) return false;
    if (fOutcome === 'FAILED' && (ep.success || ep.progress > 0)) return false;
    if (fOutcome === 'HAS_ERROR' && !ep.tags.some(t => t.severity === 'error')) return false;
    if (q) {
      const hay = [
        ep.canonical_id, ep.episode_dir, ep.sub_task, ep.display_title,
        `i=${ep.scene_instance_id}`, ep.instruction, ep.version_tag,
        ep.stages.map(s => s.name).join(' '),
        ep.tags.map(t => t.label + ' ' + t.detail).join(' ')
      ].join(' ').toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  let rows = '';
  eps.forEach(ep => {
    rows += `
      <tr>
        <td>
          <span class="copy-pill" onclick="copyText('${esc(ep.canonical_id)}', 'Canonical ID')">📋 ${esc(ep.canonical_id)}</span>
          <div style="font-size:11px;color:var(--muted);margin-top:2px;"><code>runs/${esc(ep.rel_dir)}</code></div>
        </td>
        <td>
          <b>${esc(ep.iter_short)}</b>
          <div style="font-size:11px;color:var(--muted);"><code>${esc(ep.version_tag)}</code> · ${esc(ep.timestamp)}</div>
        </td>
        <td>
          <b>${esc(ep.display_title)}</b>
          <div style="font-size:11px;color:var(--muted);">instance=<code>${ep.scene_instance_id}</code> · seed=<code>${ep.seed}</code></div>
        </td>
        <td>${splitBadge(ep.split)}</td>
        <td>
          <span class="badge ${ep.skills ? 'b-skills-on' : 'b-skills-off'}">${ep.skills ? 'skills=true' : 'skills=false'}</span>
        </td>
        <td>${outcomeBadge(ep)}</td>
        <td><div class="stage-bar" style="margin:0;">${renderStages(ep)}</div></td>
        <td><b>${ep.step}</b> / ${ep.step_limit}<br><span style="color:var(--muted);font-size:11px;">${ep.turns} turns (${ep.cells_count} cells)</span></td>
        <td>${renderTagPills(ep)}</td>
        <td>
          <button class="btn btn-primary" onclick="openInInspector('${esc(ep.canonical_id)}')">🔍 Inspect</button>
        </td>
      </tr>
    `;
  });

  document.getElementById('view-matrix').innerHTML = `
    <div style="margin-bottom:10px;color:var(--muted);">
      Showing <b>${eps.length}</b> of <b>${CATALOG.episodes.length}</b> total recorded episodes across all iterations and splits. Click any <code>EP:...</code> badge to copy its canonical identifier.
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Canonical Episode ID &amp; Path</th>
            <th>Iteration &amp; Version</th>
            <th>Task &amp; Instance</th>
            <th>Split</th>
            <th>Skills</th>
            <th>Outcome</th>
            <th>Stage Breakdown</th>
            <th>Steps / Turns</th>
            <th>Diagnostic &amp; Error Tags</th>
            <th>Action</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
  `;
}

function openInInspector(canonicalId) {
  selectedCanonicalId = canonicalId;
  switchTab('inspector');
}

function renderInspectorView() {
  const ep = CATALOG.episodes.find(e => e.canonical_id === selectedCanonicalId) || CATALOG.episodes[0];
  if (!ep) return;

  const selectorOpts = CATALOG.episodes.map(e => {
    const sel = e.canonical_id === ep.canonical_id ? 'selected' : '';
    const status = e.success ? 'SOLVED 100%' : `${e.progress_pct}%`;
    return `<option value="${esc(e.canonical_id)}" ${sel}>[${esc(e.canonical_id)}] — ${esc(e.display_title)} (${status}, ${e.step}s, ${e.turns}t)</option>`;
  }).join('');

  let cellsHtml = '';
  ep.cells.forEach(c => {
    const hasErr = Boolean(c.error || c.stopped || c.restarted || (c.output && (c.output.includes('NotExecuted') || c.output.includes('BLOCKED'))));
    const cardCls = hasErr ? 'cell-card cell-err' : 'cell-card cell-ok';
    const frameThumbs = Object.entries(c.frames || {}).map(([cam, rel]) => `
      <div>
        <div style="font-size:10.5px;color:var(--muted);margin-bottom:2px;">${esc(cam)} (step ${c.step_after}):</div>
        <a href="${esc(rel)}" target="_blank"><img src="${esc(rel)}" loading="lazy" alt="${esc(cam)}"></a>
      </div>
    `).join('');

    cellsHtml += `
      <div class="${cardCls}" id="cell-${c.cell}">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:6px;">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <strong style="color:#f8fafc;font-size:13.5px;">Cell #${c.cell} (Turn ${c.turn})</strong>
            <span class="badge ${c.step_delta > 0 ? 'b-skills-on' : 'b-skills-off'}">
              Steps: ${c.step_before} → ${c.step_after} (+${c.step_delta})
            </span>
            <span class="badge b-skills-off">${c.seconds}s</span>
            ${hasErr ? `<span class="badge b-fail">ERROR / WARNING</span>` : `<span class="badge b-pass">OK</span>`}
          </div>
          <span class="copy-pill" onclick="copyText('${esc(c.cell_ref)}', 'Cell Reference')">📋 ${esc(c.cell_ref)}</span>
        </div>

        ${c.calls && c.calls.length ? `
          <div style="font-size:11.5px;color:var(--muted);margin-bottom:4px;">
            <b>Robot API calls:</b> <code>${esc(c.calls.join(' → '))}</code>
          </div>
        ` : ''}

        <pre class="code-block">${esc(c.code)}</pre>
        ${c.output ? `<pre class="out-block">${esc(c.output)}</pre>` : ''}
        ${c.error ? `<pre class="err-block">${esc(c.error)}</pre>` : ''}
        ${frameThumbs ? `<div class="thumb-row">${frameThumbs}</div>` : ''}
      </div>
    `;
  });

  const picsHtml = (ep.pictures || []).map(p => `
    <a href="${esc(p)}" target="_blank"><img src="${esc(p)}" loading="lazy" title="${esc(p)}"></a>
  `).join('');

  const skillMd = CATALOG.skills_markdown[ep.sub_task] || '';

  document.getElementById('view-inspector').innerHTML = `
    <div style="background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:12px 16px;margin-bottom:16px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
      <div style="flex:1;min-width:340px;">
        <div class="filter-label" style="margin-bottom:4px;">Select Episode to Debug (${CATALOG.episodes.length} available across all iterations &amp; splits):</div>
        <select style="width:100%;font-family:var(--mono);font-size:12.5px;" onchange="openInInspector(this.value)">
          ${selectorOpts}
        </select>
      </div>
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
        <span class="copy-pill" onclick="copyText('${esc(ep.canonical_id)}', 'Episode ID')">📋 Copy ID: ${esc(ep.canonical_id)}</span>
        <span class="copy-pill" onclick="copyText('runs/${esc(ep.rel_dir)}', 'Directory Path')">📁 Copy Path: runs/${esc(ep.rel_dir)}</span>
      </div>
    </div>

    <div class="inspector-grid">
      <div class="sticky-video-pane">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;margin-bottom:8px;">
          <div>
            <div style="font-size:15px;font-weight:700;color:#f8fafc;">${esc(ep.display_title)}</div>
            <div style="font-size:12px;color:var(--muted);">${esc(ep.iter_full)}</div>
          </div>
          ${outcomeBadge(ep)}
        </div>

        <div style="margin-bottom:8px;">
          ${splitBadge(ep.split)}
          <span class="badge ${ep.skills ? 'b-skills-on' : 'b-skills-off'}">${ep.skills ? 'skills=true' : 'skills=false'}</span>
          <span class="badge b-skills-off">instance=${ep.scene_instance_id}</span>
          <span class="badge b-skills-off">seed=${ep.seed}</span>
        </div>

        <div style="background:rgba(0,0,0,0.3);padding:8px 10px;border-radius:6px;font-size:12px;margin-bottom:8px;">
          <div><b>Instruction:</b> ${esc(ep.instruction)}</div>
          <div style="margin-top:4px;">
            <b>Steps:</b> ${ep.step}/${ep.step_limit} &nbsp;|&nbsp;
            <b>Turns:</b> ${ep.turns} (${ep.cells_count} cells) &nbsp;|&nbsp;
            <b>End:</b> <code>${esc(ep.end)}</code> &nbsp;|&nbsp;
            <b>Wall Time:</b> ${ep.duration_s}s
          </div>
        </div>

        <div class="stage-bar">${renderStages(ep)}</div>
        <div style="margin-bottom:8px;">${renderTagPills(ep)}</div>

        <div style="font-size:11.5px;color:#a3be8c;margin-bottom:4px;">30Hz Composite Rollout Video (head on top | wrists below):</div>
        <video controls preload="metadata">
          <source src="${esc(ep.videos.tiled_mp4)}" type="video/mp4">
        </video>

        ${skillMd ? `
          <details style="margin-top:10px;">
            <summary style="cursor:pointer;color:#34d399;font-weight:600;font-size:12px;">
              ▸ Skill File (<code>skills/geniesim/${esc(ep.sub_task)}.md</code>)
            </summary>
            <pre class="code-block" style="max-height:240px;overflow-y:auto;">${esc(skillMd)}</pre>
          </details>
        ` : ''}

        ${picsHtml ? `
          <details style="margin-top:10px;">
            <summary style="cursor:pointer;color:var(--cyan);font-weight:600;font-size:12px;">
              ▸ Annotated Perception &amp; Look Pictures (${ep.pictures.length} images)
            </summary>
            <div class="thumb-row" style="max-height:260px;overflow-y:auto;">${picsHtml}</div>
          </details>
        ` : ''}
      </div>

      <div>
        <h3 style="margin:0 0 10px 0;font-size:15px;color:#f8fafc;">
          Cell-by-Cell Python REPL Execution Trace (${ep.cells_count} Cells) — Click any <code>#cellNN</code> badge to copy reference
        </h3>
        ${cellsHtml || '<div class="cell-card">No REPL cells recorded for this episode.</div>'}
      </div>
    </div>
  `;
}

function renderSplitsAndErrorsView() {
  let splitRows = '';
  CATALOG.split_reference.forEach(sr => {
    const fmtIds = (allowed, executed, splitName) => allowed.map(id => {
      const isRan = executed.includes(id);
      const cls = isRan ? (splitName === 'TRAIN' ? 'b-train' : (splitName === 'VAL' ? 'b-val' : 'b-test')) : 'b-skills-off';
      return `<span class="badge ${cls}" style="margin:1px;" title="${isRan ? 'Executed & indexed' : 'Not yet executed'}">i=${id}${isRan ? ' ✓' : ''}</span>`;
    }).join(' ');

    splitRows += `
      <tr>
        <td><b>${esc(sr.sub_task)}</b><br><code style="font-size:11px;">${esc(sr.task_cli)}</code></td>
        <td>${sr.num_instances}</td>
        <td><code>${sr.step_limit}</code> steps<br><span style="font-size:11px;color:var(--muted);">StepOut: ${sr.problems_step_out.join(' / ')}</span></td>
        <td>${fmtIds(sr.train_allowed, sr.train_executed, 'TRAIN')}</td>
        <td>${fmtIds(sr.val_allowed, sr.val_executed, 'VAL')}</td>
        <td>${fmtIds(sr.test_allowed, sr.test_executed, 'TEST')}</td>
      </tr>
    `;
  });

  const unsolvedEps = CATALOG.episodes.filter(e => (e.iter_id === 'iter4_g4_skills_v1' || e.iter_id === 'iter5b_test_skills') && !e.success);
  let diagRows = '';
  unsolvedEps.forEach(ep => {
    diagRows += `
      <tr>
        <td>
          <span class="copy-pill" onclick="copyText('${esc(ep.canonical_id)}', 'Canonical ID')">📋 ${esc(ep.canonical_id)}</span>
          <div style="font-weight:700;margin-top:4px;">${esc(ep.display_title)}</div>
        </td>
        <td>${splitBadge(ep.split)}</td>
        <td>${outcomeBadge(ep)}</td>
        <td><div class="stage-bar">${renderStages(ep)}</div></td>
        <td>${ep.step} / ${ep.step_limit} steps<br>${ep.turns} turns (<code>${esc(ep.end)}</code>)</td>
        <td>${renderTagPills(ep)}</td>
        <td>
          <button class="btn btn-primary" onclick="openInInspector('${esc(ep.canonical_id)}')">🔍 Open in Debugger</button>
        </td>
      </tr>
    `;
  });

  document.getElementById('view-splits').innerHTML = `
    <h2 style="margin:0 0 8px 0;font-size:16px;color:#f8fafc;">
      1. Unsolved With-Skills Episodes Across Train &amp; Test — Bottleneck Diagnosis
    </h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Canonical Episode ID &amp; Task</th>
            <th>Split</th>
            <th>Progress</th>
            <th>Stage-by-Stage Scores</th>
            <th>Steps / Turns / End</th>
            <th>Diagnosed Failure Mode</th>
            <th>Action</th>
          </tr>
        </thead>
        <tbody>${diagRows}</tbody>
      </table>
    </div>

    <h2 style="margin:24px 0 8px 0;font-size:16px;color:#f8fafc;">
      2. Stratified Train / Validation / Held-Out Test Split Partition &amp; Coverage Map
    </h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Task Name</th>
            <th>Total Instances</th>
            <th>Step Limit &amp; Stage StepOut Budgets</th>
            <th>TRAIN Split (<code>seed=100</code>)</th>
            <th>VAL Split (<code>seed=200</code>)</th>
            <th>HELD-OUT TEST Split (<code>seed=1</code>)</th>
          </tr>
        </thead>
        <tbody>${splitRows}</tbody>
      </table>
    </div>
  `;
}

function switchTab(tab) {
  currentTab = tab;
  ['paired', 'matrix', 'inspector', 'splits'].forEach(t => {
    document.getElementById(`view-${t}`).style.display = (t === tab) ? 'block' : 'none';
    document.getElementById(`tab-btn-${t}`).classList.toggle('active', t === tab);
  });
  applyFilters();
}

function applyFilters() {
  renderKPIs();
  if (currentTab === 'paired') renderPairedView();
  else if (currentTab === 'matrix') renderMatrixView();
  else if (currentTab === 'inspector') renderInspectorView();
  else if (currentTab === 'splits') renderSplitsAndErrorsView();
}

function resetFilters() {
  document.getElementById('f-task').value = 'ALL';
  document.getElementById('f-split').value = 'ALL';
  document.getElementById('f-outcome').value = 'ALL';
  document.getElementById('f-search').value = '';
  applyFilters();
}

initSelectors();
applyFilters();
</script>
</body>
</html>
"""


def main() -> int:
    catalog = build_catalog()
    catalog_path = RUNS_ROOT / "episodes_catalog.json"
    catalog_path.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")

    html_out = HTML_TEMPLATE.replace("__CATALOG_JSON__", json.dumps(catalog))
    out_path = RUNS_ROOT / "episode_explorer.html"
    out_path.write_text(html_out, encoding="utf-8")

    print(
        f"[build_episode_explorer] indexed {len(catalog['episodes'])} episodes across "
        f"{len(catalog['iterations'])} iterations -> {out_path} ({out_path.stat().st_size} bytes)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
