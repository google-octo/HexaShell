#!/usr/bin/env python3
"""Build the standalone HexaShell × GenieSim Instruction Following (g2op_if_*) Episode Explorer.

Generates two self-contained Instruction Following gallery artifacts under ``runs/`` (or custom CLI paths)
while strictly preserving Manipulation's ``runs/episode_explorer.html`` and ``runs/episodes_catalog.json``:
  1. ``runs/if_episodes_catalog.json`` — structured JSON catalog of all IF rollout passes, 40 staged
     training demo mosaic MP4s + observable keyframes, 10 frozen IF skills + SHA-256 attestations,
     disjoint 75/75/159=309 split metadata, and per-cell Python REPL traces.
  2. ``runs/if_episode_explorer.html`` — zero-external-dependency interactive HTML5 web app with
     pre-rendered semantic views and client-side filtering, synchronized video playback, #t=0.2
     preview seeking, full verbatim skill inspection, and cell-by-cell REPL / camera frame debugging.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

_SCRIPT_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_REPO_ROOT))

from hexashell.benches.geniesim import protocol as P

IMMUTABLE_MANIP_FILENAMES = frozenset({"episode_explorer.html", "episodes_catalog.json"})
RESERVED_FROZEN_FILENAMES = frozenset(
    {
        "manifest.json",
        "geniesim_if_manifest_freeze.json",
        "hexashell_geniesim_if_plan.md",
        "hexashell_geniesim_if_report.md",
        "build_episode_explorer.py",
    }
)

IF_ITERATION_SPECS: tuple[dict[str, Any], ...] = (
    {
        "iter_id": "if_train_noskills",
        "iter_num": 1,
        "short_label": "M1 · Train Without Skills (skills=false)",
        "full_label": "M1 Training Split Baseline — Gemini 4 Carbon · Without Skills (skills=false, seed=100)",
        "runs_dir": "geniesim_if_train_noskills",
        "model": "google/gemini-4-carbon",
        "skills": False,
        "split_expected": "TRAIN",
        "seed_expected": 100,
        "version_tag": "if-train-noskills",
        "description": "20-episode stratified SPLIT=train (seed=100) zero-skill baseline for failure-mode diagnosis.",
    },
    {
        "iter_id": "if_train_skills",
        "iter_num": 2,
        "short_label": "M2 · Train With Observable Skills (skills=true)",
        "full_label": "M2 Training Split Validation — Gemini 4 Carbon · With Observable Skills (skills=true, seed=100)",
        "runs_dir": "geniesim_if_train_skills",
        "model": "google/gemini-4-carbon",
        "skills": True,
        "split_expected": "TRAIN",
        "seed_expected": 100,
        "version_tag": "if-train-skills",
        "description": "20-episode stratified SPLIT=train (seed=100) validation pass prior to freezing manifest.json.",
    },
    {
        "iter_id": "if_test_noskills",
        "iter_num": 3,
        "short_label": "M3a · Held-Out Test Without Skills (skills=false)",
        "full_label": "M3a Held-Out Test Split — Gemini 4 Carbon · Without Skills (skills=false, seed=1)",
        "runs_dir": "geniesim_if_test_noskills",
        "model": "google/gemini-4-carbon",
        "skills": False,
        "split_expected": "TEST",
        "seed_expected": 1,
        "version_tag": "if-test-noskills",
        "description": "20-episode stratified strictly held-out SPLIT=test (seed=1) baseline executed post-freeze.",
    },
    {
        "iter_id": "if_test_skills",
        "iter_num": 4,
        "short_label": "M3b · Held-Out Test With Locked Skills (skills=true)",
        "full_label": "M3b Held-Out Test Split — Gemini 4 Carbon · With Frozen Locked Skills (skills=true, seed=1)",
        "runs_dir": "geniesim_if_test_skills",
        "model": "google/gemini-4-carbon",
        "skills": True,
        "split_expected": "TEST",
        "seed_expected": 1,
        "version_tag": "if-test-skills",
        "description": "20-episode paired held-out SPLIT=test (seed=1) evaluation with read-only hash-locked IF skills.",
    },
)

TASK_PRETTY_NAMES: dict[str, str] = {
    "g2op_if_pick_billiards_color": "Pick Billiards by Color",
    "g2op_if_pick_block_color": "Pick Block by Color",
    "g2op_if_pick_block_number": "Pick Block by Number",
    "g2op_if_pick_block_shape": "Pick Block by 3D Shape",
    "g2op_if_pick_block_size": "Pick Block by Relative Size",
    "g2op_if_pick_common_sense": "Pick Object by Common Sense",
    "g2op_if_pick_follow_logic_or": "Pick Object Following Disjunctive OR",
    "g2op_if_pick_object_type": "Pick Object by Category Type",
    "g2op_if_pick_specific_object": "Pick Specific Named Object",
    "g2op_if_straighten_object": "Straighten Tilted / Toppled Object",
}

FORBIDDEN_DEMO_KEY_RE = re.compile(
    r"(?:wrist_xyz|tcp_xyz|grasp_tcp|world_xyz|object_xyz|pos_xyz|z_range)",
    re.IGNORECASE,
)
EP_INDEX_RE = re.compile(r"episode_(\d+)")


def default_repo_root() -> Path:
    """Resolve default repository root, honoring hermetic test environment overrides."""
    for env_key in ("GENIESIM_IF_REPO_ROOT", "GENIESIM_IF_E2E_REPO_ROOT"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            return Path(raw).absolute()
    return Path(__file__).absolute().parents[1]


def _assert_safe_output_paths(output_html: Path, output_catalog: Path, runs_dir: Path) -> None:
    """Hard guardrail preventing accidental overwrite of Manipulation or frozen benchmark artifacts."""
    for label, target in (("output_html", output_html), ("output_catalog", output_catalog)):
        if target.is_symlink():
            raise ValueError(
                f"Refusing to write {label}={target}: symlink output targets are forbidden."
            )
        if target.name in IMMUTABLE_MANIP_FILENAMES:
            raise ValueError(
                f"Refusing to write {label}={target}: {target.name!r} is reserved for the immutable "
                "Manipulation visualizer."
            )
        resolved = target.resolve()
        for manip_name in IMMUTABLE_MANIP_FILENAMES:
            if resolved == (runs_dir / manip_name).resolve() or resolved == (
                _SCRIPT_REPO_ROOT / "runs" / manip_name
            ).resolve():
                raise ValueError(
                    f"Refusing to overwrite immutable Manipulation artifact {resolved} via {label}."
                )
        if target.name in RESERVED_FROZEN_FILENAMES or resolved.name in RESERVED_FROZEN_FILENAMES:
            raise ValueError(
                f"Refusing to overwrite reserved/frozen artifact {resolved} via {label}."
            )
    if output_html.resolve() == output_catalog.resolve():
        raise ValueError(f"output_html and output_catalog must be distinct paths, got {output_html}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _sanitize_observable_obj(obj: Any) -> Any:
    """Recursively strip any accidental world-XYZ coordinate keys from demo metadata."""
    if isinstance(obj, dict):
        return {
            str(k): _sanitize_observable_obj(v)
            for k, v in obj.items()
            if not FORBIDDEN_DEMO_KEY_RE.search(str(k))
        }
    if isinstance(obj, list):
        return [_sanitize_observable_obj(item) for item in obj]
    return obj


def _extract_prompt_skill_sha256(prompt_path: Path) -> str | None:
    """Extract the injected `## Notes for this task` skill block from prompt.md and return its SHA-256."""
    if not prompt_path.is_file():
        return None
    text = prompt_path.read_text(encoding="utf-8")
    if "# Task card\n" not in text:
        return None
    card_part = text.split("# Task card\n", 1)[1]
    marker = "\n## Notes for this task\n\n"
    if marker not in card_part:
        return None
    notes_part = card_part.split(marker, 1)[1]
    skill_body = notes_part.split("\n\nYou have up to ", 1)[0].strip()
    if not skill_body:
        return None
    return _sha256_bytes((skill_body + "\n").encode("utf-8"))


def _classify_if_tags(
    cells: list[dict[str, Any]],
    res: dict[str, Any],
    events: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Classify observable execution diagnostics and outcome badges for an IF rollout episode."""
    tags: list[dict[str, str]] = []
    seen: set[str] = set()

    def add(code: str, label: str, severity: str, detail: str) -> None:
        if code not in seen:
            seen.add(code)
            tags.append({"code": code, "label": label, "severity": severity, "detail": detail})

    timeout_count = sum(
        1
        for e in events
        if e.get("kind") == "request" and "ReadTimeout" in str(e.get("error") or "")
    )
    if timeout_count > 0:
        add(
            "VERTEX_TIMEOUT_RETRY",
            f"Vertex Timeout Retry ({timeout_count}x)",
            "info",
            f"{timeout_count} transient Vertex AI ReadTimeout(s) retried automatically.",
        )

    for c in cells:
        c_idx = c.get("cell", 0)
        err = str(c.get("error") or "")
        out = str(c.get("output") or "")
        combined = f"{err}\n{out}"
        if "NotExecuted" in combined and "saturated joints" in combined:
            add(
                "IK_JOINT_SATURATED",
                f"IK Joint Saturation (Cell #{c_idx})",
                "warn",
                f"Cell #{c_idx}: IK check reported joint saturation (NotExecuted).",
            )
        elif "NotExecuted" in combined:
            add(
                "IK_NOT_EXECUTED",
                f"Move NotExecuted (Cell #{c_idx})",
                "warn",
                f"Cell #{c_idx}: Motion rejected prior to execution (NotExecuted).",
            )
        if "BLOCKED" in combined or "ERR_PATH_FAILED" in combined:
            add(
                "MOTION_BLOCKED",
                f"Motion Blocked (Cell #{c_idx})",
                "error",
                f"Cell #{c_idx}: Trajectory blocked or path planning failed.",
            )
        if any(k in err for k in ("SyntaxError", "IndentationError", "AttributeError", "NameError", "TypeError", "ValueError")):
            add(
                "PYTHON_ERR",
                f"Python Exception (Cell #{c_idx})",
                "error",
                f"Cell #{c_idx}: {err[:96]}",
            )
        if c.get("restarted"):
            add(
                "WORKER_RESTART",
                f"Sandbox Restarted (Cell #{c_idx})",
                "error",
                f"Cell #{c_idx}: Python sandbox worker restarted.",
            )

    success = bool(res.get("success"))
    progress = float(res.get("progress") or 0.0)
    step = int(res.get("step") or 0)
    step_limit = int(res.get("step_limit") or 1200)
    turns = int(res.get("turns") or 0)
    end_reason = str(res.get("end") or "")

    if success:
        add(
            "SOLVED_E2E",
            "Solved 100% E2E",
            "pass",
            f"Completed E2E task in {step}/{step_limit} steps across {turns} turn(s).",
        )
    else:
        if progress >= 0.99:
            add(
                "E2E_DROP_AFTER_STAGE",
                "Transient Stage 100% · Failed Final E2E Hold",
                "error",
                "Reached transient stage score 1.0 but failed sustained E2E hold check at episode end.",
            )
        elif progress > 0.0:
            add(
                "PARTIAL_PROGRESS",
                f"Partial Stage Progress ({progress * 100.0:.1f}%)",
                "partial",
                f"Ended ({end_reason}) at step {step}/{step_limit} with stage progress {progress * 100.0:.1f}%.",
            )
        else:
            add(
                "ZERO_PROGRESS",
                "0% Stage Progress",
                "error",
                f"Ended ({end_reason}) at step {step}/{step_limit} with 0% stage progress.",
            )
        if end_reason == "episode_over" and step < step_limit:
            add(
                "STAGE_WINDOW_EXPIRED",
                f"Per-Stage Window Ended ({step}/{step_limit} steps)",
                "warn",
                f"Simulator ended episode at step {step}/{step_limit} when active stage window expired.",
            )
    return tags


def _load_episode_record(
    iter_spec: dict[str, Any],
    ep_dir: Path,
    runs_dir: Path,
    demo_videos_by_dataset: dict[str, list[str]],
    run_seq_idx: int = 1,
) -> dict[str, Any]:
    res_path = ep_dir / "result.json"
    res = json.loads(res_path.read_text(encoding="utf-8"))

    raw_task = str(res.get("task") or res.get("sub_task_name") or "")
    canon_task, task_meta = P.resolve_task(raw_task)
    if canon_task not in P.IF_TASKS or task_meta.get("category") != "if":
        raise ValueError(f"{ep_dir}: non-IF task {canon_task!r} cannot be ingested into IF catalog")
    sub_task = str(task_meta["sub_task"])
    eval_task = str(task_meta.get("eval_task") or "")
    dataset = str(task_meta["dataset"])

    raw_iid = res.get("scene_instance_id")
    raw_seed = res.get("seed", iter_spec.get("seed_expected", 100))
    if isinstance(raw_iid, bool) or not isinstance(raw_iid, int):
        raise ValueError(f"{ep_dir}: scene_instance_id must be int (not bool), got {raw_iid!r}")
    if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
        raise ValueError(f"{ep_dir}: seed must be int (not bool), got {raw_seed!r}")
    iid = int(raw_iid)
    seed = int(raw_seed)
    split_raw = str(res.get("split") or P.instance_split(canon_task, iid)).strip()
    split_upper = split_raw.upper()
    skills = bool((res.get("settings") or {}).get("skills", iter_spec["skills"]))
    card_skill = bool((res.get("card") or {}).get("skill", skills))
    model = str((res.get("settings") or {}).get("model") or iter_spec["model"])

    m_ts = re.search(r"-(\d{8}T\d{6})$", ep_dir.name)
    ts_str = m_ts.group(1) if m_ts else "unknown"

    ver_tag = str(iter_spec["version_tag"])
    if run_seq_idx > 1:
        ver_tag = f"{ver_tag}-r{run_seq_idx}"
    canonical_id = f"EP:{sub_task}:i{iid}:{split_upper}:s{seed}:{ver_tag}"

    cells_raw: list[dict[str, Any]] = []
    cells_path = ep_dir / "cells.jsonl"
    if cells_path.is_file():
        for line in cells_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                cells_raw.append(json.loads(line))

    events_raw: list[dict[str, Any]] = []
    events_path = ep_dir / "events.jsonl"
    if events_path.is_file():
        for line in events_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    events_raw.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

    transcript_count = 0
    transcript_path = ep_dir / "transcript.json"
    if transcript_path.is_file():
        try:
            tr_data = json.loads(transcript_path.read_text(encoding="utf-8"))
            if isinstance(tr_data, list):
                transcript_count = len(tr_data)
            elif isinstance(tr_data, dict):
                transcript_count = len(tr_data.get("messages") or [])
        except json.JSONDecodeError:
            transcript_count = 0

    pics_dir = ep_dir / "pictures"
    all_pics = (
        [p.relative_to(runs_dir).as_posix() for p in sorted(pics_dir.glob("*.jpg"))]
        if pics_dir.is_dir()
        else []
    )

    frames_dir = ep_dir / "frames"
    all_frames = (
        [p.relative_to(runs_dir).as_posix() for p in sorted(frames_dir.glob("*.jpg"))]
        if frames_dir.is_dir()
        else []
    )

    cells_clean: list[dict[str, Any]] = []
    for c in cells_raw:
        c_num = int(c.get("cell", 0))
        c_frames: dict[str, str] = {}
        if frames_dir.is_dir():
            for cam in ("head", "left_wrist", "right_wrist"):
                fp = frames_dir / f"cell{c_num:03d}_{cam}.jpg"
                if fp.is_file():
                    c_frames[cam] = fp.relative_to(runs_dir).as_posix()
        calls_summary = [
            f"{call.get('name')}({str(call.get('args', ''))[:64]})"
            for call in (c.get("calls") or [])
        ]
        step_before = int(c.get("step_before") or 0)
        step_after = int(c.get("step_after") or 0)
        cells_clean.append(
            {
                "cell": c_num,
                "turn": int(c.get("turn", c_num)),
                "t": round(float(c.get("t") or 0.0), 3),
                "step_before": step_before,
                "step_after": step_after,
                "step_delta": step_after - step_before,
                "seconds": round(float(c.get("seconds") or 0.0), 2),
                "code": str(c.get("code") or ""),
                "output": str(c.get("output") or ""),
                "error": c.get("error"),
                "stopped": bool(c.get("stopped")),
                "restarted": bool(c.get("restarted")),
                "calls": calls_summary,
                "frames": c_frames,
                "cell_ref": f"{canonical_id}#cell{c_num:02d}",
            }
        )

    verdict_raw = res.get("verdict") or {}
    steps_list = verdict_raw.get("steps_list") or []
    step_scores = verdict_raw.get("step_scores") or {}
    stages: list[dict[str, Any]] = []
    if steps_list:
        for idx, st in enumerate(steps_list):
            sc = float(st.get("score", 0.0))
            stages.append(
                {
                    "index": idx + 1,
                    "name": str(st.get("name", f"Stage {idx + 1}")),
                    "score": sc,
                    "passed": sc >= 0.99,
                }
            )
    elif isinstance(step_scores, dict):
        for idx, (k, v) in enumerate(step_scores.items()):
            sc = float(v)
            stages.append(
                {
                    "index": idx + 1,
                    "name": str(k),
                    "score": sc,
                    "passed": sc >= 0.99,
                }
            )

    raw_progress = res.get("progress")
    if raw_progress is None or isinstance(raw_progress, bool) or not isinstance(raw_progress, (int, float)):
        raise ValueError(f"{ep_dir}: progress must be numeric (not None/bool), got {raw_progress!r}")
    raw_success = res.get("success")
    if not isinstance(raw_success, bool):
        raise ValueError(f"{ep_dir}: success must be bool, got {raw_success!r}")
    success = raw_success
    if "e2e" in verdict_raw:
        raw_e2e = verdict_raw["e2e"]
        if raw_e2e is None or isinstance(raw_e2e, bool) or not isinstance(raw_e2e, (int, float)):
            raise ValueError(f"{ep_dir}: verdict.e2e must be numeric (not None/bool), got {raw_e2e!r}")
        e2e_val = float(raw_e2e)
        if success != bool(e2e_val >= 0.99):
            raise ValueError(
                f"{ep_dir}: success={success} contradicts verdict.e2e={e2e_val}"
            )
    else:
        e2e_val = 1.0 if success else 0.0
    progress_val = round(float(raw_progress), 4)
    progress_pct = round(progress_val * 100.0, 2)
    wall_seconds = round(float(res.get("seconds") or 0.0), 2)
    verdict_duration_s = round(float(verdict_raw.get("duration") or 0.0), 2)
    gateway_lost_s = round(float(res.get("gateway_lost_s") or 0.0), 2)

    tok_raw = res.get("tokens") or {}
    tok_prompt = int(tok_raw.get("prompt") or 0)
    tok_completion = int(tok_raw.get("completion") or 0)
    tok_cached = int(tok_raw.get("cached") or 0)
    tok_reasoning = int(tok_raw.get("reasoning") or 0)
    tokens = {
        "prompt": tok_prompt,
        "completion": tok_completion,
        "cached": tok_cached,
        "reasoning": tok_reasoning,
        "total": tok_prompt + tok_completion,
    }

    mp4_path = ep_dir / "rollout_tiled.mp4"
    head_webm = ep_dir / "head.webm"
    lw_webm = ep_dir / "left_wrist.webm"
    rw_webm = ep_dir / "right_wrist.webm"

    tiled_rel = mp4_path.relative_to(runs_dir).as_posix() if mp4_path.is_file() else None
    demo_mp4s = list(demo_videos_by_dataset.get(dataset, []))
    demo_primary = demo_mp4s[0] if demo_mp4s else None

    pretty_task = TASK_PRETTY_NAMES.get(canon_task, sub_task)
    display_title = f"{pretty_task} (i={iid})"

    return {
        "canonical_id": canonical_id,
        "episode_dir": ep_dir.name,
        "rel_dir": ep_dir.relative_to(runs_dir).as_posix(),
        "runs_dir": str(iter_spec["runs_dir"]),
        "iter_id": str(iter_spec["iter_id"]),
        "iter_num": int(iter_spec["iter_num"]),
        "iter_short": str(iter_spec["short_label"]),
        "iter_full": str(iter_spec["full_label"]),
        "version_tag": ver_tag,
        "timestamp": ts_str,
        "task": canon_task,
        "task_cli": canon_task,
        "sub_task": sub_task,
        "sub_task_name": sub_task,
        "eval_task": eval_task,
        "dataset": dataset,
        "display_title": display_title,
        "scene_instance_id": iid,
        "instance_id": iid,
        "seed": seed,
        "split": split_upper,
        "split_lower": split_raw.lower(),
        "skills": skills,
        "card_skill": card_skill,
        "prompt_skill_sha256": _extract_prompt_skill_sha256(ep_dir / "prompt.md"),
        "model": model,
        "instruction": str(res.get("instruction") or ""),
        "success": success,
        "e2e": e2e_val,
        "progress": progress_val,
        "progress_pct": progress_pct,
        "step": int(res.get("step") or 0),
        "step_limit": int(res.get("step_limit") or task_meta["step_limit"]),
        "turns": int(res.get("turns") or 0),
        "cells_count": len(cells_clean),
        "transcript_messages_count": transcript_count,
        "end": str(res.get("end") or ""),
        "seconds": wall_seconds,
        "duration_s": wall_seconds,
        "verdict_duration_s": verdict_duration_s,
        "gateway_lost_s": gateway_lost_s,
        "active_seconds": round(max(0.0, wall_seconds - gateway_lost_s), 2),
        "robot_calls": res.get("robot_calls") or {},
        "tokens": tokens,
        "verdict": {
            "code": int(verdict_raw.get("code", 0)),
            "msg": str(verdict_raw.get("msg", "")),
            "e2e": e2e_val,
            "progress": float(verdict_raw.get("progress", progress_val)),
            "step_scores": step_scores,
            "steps_list": steps_list,
            "duration": float(verdict_raw.get("duration") or 0.0),
        },
        "stages": stages,
        "stages_passed": sum(1 for s in stages if s["passed"]),
        "stages_total": len(stages),
        "tags": _classify_if_tags(cells_raw, res, events_raw),
        "video_path": tiled_rel,
        "rollout_video": tiled_rel,
        "videos": {
            "tiled_mp4": tiled_rel,
            "head_webm": head_webm.relative_to(runs_dir).as_posix() if head_webm.is_file() else None,
            "left_wrist_webm": lw_webm.relative_to(runs_dir).as_posix() if lw_webm.is_file() else None,
            "right_wrist_webm": rw_webm.relative_to(runs_dir).as_posix() if rw_webm.is_file() else None,
            "demo_mp4": demo_primary,
            "demo_mp4s": demo_mp4s,
            "demo_label": f"instruction_and_robust/{dataset}" if demo_primary else dataset,
        },
        "pictures": all_pics,
        "frames": all_frames,
        "cells": cells_clean,
    }


def _summarize_episodes(eps: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(eps)
    if n == 0:
        return {
            "episodes": 0,
            "solved": 0,
            "solve_rate_pct": 0.0,
            "mean_stage_progress_pct": 0.0,
            "mean_steps": 0.0,
            "mean_turns": 0.0,
            "mean_wall_seconds": 0.0,
            "mean_verdict_duration_s": 0.0,
            "mean_gateway_lost_s": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
        }
    solved = sum(1 for e in eps if e["success"])
    prog_sum = sum(float(e["progress"]) for e in eps)
    steps_sum = sum(int(e["step"]) for e in eps)
    turns_sum = sum(int(e["turns"]) for e in eps)
    wall_sum = sum(float(e["seconds"]) for e in eps)
    v_dur_sum = sum(float(e["verdict"]["duration"]) for e in eps)
    gw_sum = sum(float(e["gateway_lost_s"]) for e in eps)
    p_tok = sum(int(e["tokens"]["prompt"]) for e in eps)
    c_tok = sum(int(e["tokens"]["completion"]) for e in eps)
    ca_tok = sum(int(e["tokens"]["cached"]) for e in eps)
    r_tok = sum(int(e["tokens"]["reasoning"]) for e in eps)
    return {
        "episodes": n,
        "solved": solved,
        "solve_rate_pct": round(100.0 * solved / n, 2),
        "mean_stage_progress_pct": round(100.0 * prog_sum / n, 2),
        "mean_steps": round(steps_sum / n, 2),
        "mean_turns": round(turns_sum / n, 2),
        "mean_wall_seconds": round(wall_sum / n, 2),
        "mean_verdict_duration_s": round(v_dur_sum / n, 2),
        "mean_gateway_lost_s": round(gw_sum / n, 2),
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "cached_tokens": ca_tok,
        "reasoning_tokens": r_tok,
        "total_tokens": p_tok + c_tok,
    }


def _compute_delta(no_s: dict[str, Any], sk_s: dict[str, Any]) -> dict[str, Any]:
    turns_rel_pct = (
        round(100.0 * (sk_s["mean_turns"] - no_s["mean_turns"]) / no_s["mean_turns"], 2)
        if no_s["mean_turns"] > 0
        else 0.0
    )
    tok_rel_pct = (
        round(100.0 * (sk_s["total_tokens"] - no_s["total_tokens"]) / no_s["total_tokens"], 2)
        if no_s["total_tokens"] > 0
        else 0.0
    )
    steps_rel_pct = (
        round(100.0 * (sk_s["mean_steps"] - no_s["mean_steps"]) / no_s["mean_steps"], 2)
        if no_s["mean_steps"] > 0
        else 0.0
    )
    return {
        "episodes": sk_s["episodes"],
        "solved_delta": sk_s["solved"] - no_s["solved"],
        "solve_rate_delta_pp": round(sk_s["solve_rate_pct"] - no_s["solve_rate_pct"], 2),
        "stage_progress_delta_pp": round(
            sk_s["mean_stage_progress_pct"] - no_s["mean_stage_progress_pct"], 2
        ),
        "mean_steps_delta": round(sk_s["mean_steps"] - no_s["mean_steps"], 2),
        "mean_steps_rel_pct": steps_rel_pct,
        "mean_turns_delta": round(sk_s["mean_turns"] - no_s["mean_turns"], 2),
        "mean_turns_rel_pct": turns_rel_pct,
        "mean_wall_seconds_delta": round(sk_s["mean_wall_seconds"] - no_s["mean_wall_seconds"], 2),
        "mean_verdict_duration_s_delta": round(
            sk_s["mean_verdict_duration_s"] - no_s["mean_verdict_duration_s"], 2
        ),
        "total_tokens_delta": sk_s["total_tokens"] - no_s["total_tokens"],
        "total_tokens_rel_pct": tok_rel_pct,
    }


def build_if_catalog(
    *,
    repo_root: Path | None = None,
    runs_dir: Path | None = None,
    skills_dir: Path | None = None,
    demo_videos_dir: Path | None = None,
    demo_keyframes_dir: Path | None = None,
    freeze_json: Path | None = None,
) -> dict[str, Any]:
    """Dynamically index all IF demo MP4s, keyframes, rollout passes, skills, and freeze metadata."""
    root = (repo_root if repo_root is not None else default_repo_root()).absolute()
    rdir = (runs_dir if runs_dir is not None else root / "runs").absolute()
    sdir = (skills_dir if skills_dir is not None else root / "skills" / "geniesim").absolute()
    dv_dir = (demo_videos_dir if demo_videos_dir is not None else rdir / "geniesim_if_demo_videos").absolute()
    dk_dir = (
        demo_keyframes_dir if demo_keyframes_dir is not None else rdir / "geniesim_if_demo_keyframes"
    ).absolute()
    frz_path = (
        freeze_json if freeze_json is not None else rdir / "geniesim_if_manifest_freeze.json"
    ).absolute()

    # 1. Load observable demo keyframes index + per-dataset episode details
    demo_index_raw: dict[str, Any] = {}
    if (dk_dir / "index.json").is_file():
        demo_index_raw = _sanitize_observable_obj(
            json.loads((dk_dir / "index.json").read_text(encoding="utf-8"))
        )

    demo_ep_lookup: dict[tuple[str, int], dict[str, Any]] = {}
    demo_by_sub_task: dict[str, dict[str, Any]] = {}
    for task_key in P.IF_TASKS:
        meta = P.TASKS[task_key]
        ds = str(meta["dataset"])
        sub = str(meta["sub_task"])
        if ds in demo_index_raw and isinstance(demo_index_raw[ds], dict):
            demo_by_sub_task[sub] = demo_index_raw[ds]
        kf_path = dk_dir / f"{ds}_keyframes.json"
        if kf_path.is_file():
            kf_data = _sanitize_observable_obj(json.loads(kf_path.read_text(encoding="utf-8")))
            if sub not in demo_by_sub_task:
                demo_by_sub_task[sub] = {
                    k: v for k, v in kf_data.items() if k != "episodes"
                }
            for ep_entry in kf_data.get("episodes") or []:
                if isinstance(ep_entry, dict) and "episode_index" in ep_entry:
                    demo_ep_lookup[(ds, int(ep_entry["episode_index"]))] = ep_entry

    # 2. Discover staged H.264 demo mosaic MP4s across all 10 IF datasets
    demo_videos: list[dict[str, Any]] = []
    demo_videos_by_dataset: dict[str, list[str]] = {}
    for task_key in P.IF_TASKS:
        meta = P.TASKS[task_key]
        ds = str(meta["dataset"])
        sub = str(meta["sub_task"])
        ds_dir = dv_dir / ds
        rels: list[str] = []
        if ds_dir.is_dir():
            for mp4 in sorted(ds_dir.glob("*.mp4")):
                if not mp4.is_file():
                    continue
                rel = mp4.relative_to(rdir).as_posix()
                rels.append(rel)
                m_idx = EP_INDEX_RE.search(mp4.stem)
                ep_idx = int(m_idx.group(1)) if m_idx else len(rels) - 1
                kf_ep = demo_ep_lookup.get((ds, ep_idx), {})
                demo_videos.append(
                    {
                        "task": task_key,
                        "sub_task": sub,
                        "dataset": ds,
                        "episode_index": ep_idx,
                        "filename": mp4.name,
                        "video_path": rel,
                        "mp4": rel,
                        "high_level_instruction": str(kf_ep.get("high_level_instruction") or ""),
                        "active_arms": list(kf_ep.get("active_arms") or []),
                        "frames": int(kf_ep.get("frames") or 0),
                        "duration_s": round(float(kf_ep.get("duration_s") or 0.0), 2),
                        "left_min_opening": kf_ep.get("left_min_opening"),
                        "right_min_opening": kf_ep.get("right_min_opening"),
                        "left_lift_dz_m": kf_ep.get("left_lift_dz_m"),
                        "right_lift_dz_m": kf_ep.get("right_lift_dz_m"),
                        "events": list(kf_ep.get("events") or []),
                    }
                )
        demo_videos_by_dataset[ds] = rels

    # 3. Load manifest.json, freeze attestation, and all 10 IF skill markdown files
    manifest_path = sdir / "manifest.json"
    manifest_sha256 = _sha256_file(manifest_path) if manifest_path.is_file() else ""
    manifest_files: dict[str, str] = {}
    if manifest_path.is_file():
        manifest_files = dict(
            (json.loads(manifest_path.read_text(encoding="utf-8")).get("files") or {})
        )

    freeze_raw: dict[str, Any] = {}
    freeze_sha256 = ""
    if frz_path.is_file():
        freeze_sha256 = _sha256_file(frz_path)
        loaded_frz = json.loads(frz_path.read_text(encoding="utf-8"))
        if isinstance(loaded_frz, dict):
            freeze_raw = loaded_frz
    freeze_skill_map: dict[str, str] = (
        dict(freeze_raw.get("if_skill_sha256"))
        if isinstance(freeze_raw.get("if_skill_sha256"), dict)
        else {}
    )
    frozen_at_utc = str(freeze_raw.get("frozen_at_utc") or "").strip()
    local_pre = freeze_raw.get("local_test_runs_before_freeze")
    vm_pre = freeze_raw.get("vm_test_runs_before_freeze")

    skills_markdown: dict[str, str] = {}
    skills_list: list[dict[str, Any]] = []
    skill_sha_by_sub: dict[str, str] = {}
    all_skills_match = (
        bool(manifest_sha256)
        and bool(freeze_sha256)
        and bool(frozen_at_utc)
        and freeze_raw.get("manifest_sha256") == manifest_sha256
        and local_pre == []
        and vm_pre == []
    )

    for task_key in P.IF_TASKS:
        meta = P.TASKS[task_key]
        sub = str(meta["sub_task"])
        fname = f"{sub}.md"
        md_path = sdir / fname
        if md_path.is_file():
            raw_bytes = md_path.read_bytes()
            md_text = raw_bytes.decode("utf-8")
            sha = _sha256_bytes(raw_bytes)
            lines = md_text.splitlines()
            max_chars = max((len(ln) for ln in lines), default=0)
        else:
            md_text = ""
            sha = ""
            lines = []
            max_chars = 0
            all_skills_match = False

        m_sha = str(manifest_files.get(fname) or "")
        f_sha = str(freeze_skill_map.get(fname) or "")
        if not sha or m_sha != sha or f_sha != sha:
            all_skills_match = False

        skills_markdown[sub] = md_text
        skill_sha_by_sub[sub] = sha
        skills_list.append(
            {
                "task": task_key,
                "sub_task": sub,
                "filename": fname,
                "path": f"skills/geniesim/{fname}",
                "sha256": sha,
                "manifest_sha256": m_sha,
                "freeze_sha256": f_sha,
                "lines": len(lines),
                "max_line_chars": max_chars,
                "markdown": md_text,
            }
        )

    manifest_freeze = {
        "frozen_at_utc": frozen_at_utc,
        "manifest_path": str(freeze_raw.get("manifest_path") or "skills/geniesim/manifest.json"),
        "manifest_sha256": manifest_sha256,
        "freeze_manifest_sha256": str(freeze_raw.get("manifest_sha256") or ""),
        "freeze_json_path": frz_path.relative_to(rdir).as_posix()
        if frz_path.is_file() and frz_path.is_relative_to(rdir)
        else frz_path.name,
        "freeze_json_sha256": freeze_sha256,
        "if_skill_sha256": dict(freeze_skill_map),
        "local_test_runs_before_freeze": list(local_pre)
        if isinstance(local_pre, list)
        else ([] if not freeze_sha256 else [str(local_pre)]),
        "vm_test_runs_before_freeze": list(vm_pre)
        if isinstance(vm_pre, list)
        else ([] if not freeze_sha256 else [str(vm_pre)]),
        "manifest_total_entries": len(manifest_files),
        "verified_manifest_match": all_skills_match,
    }

    # 4. Discover rollout episodes across the 4 IF passes (filtering strictly via result.json)
    iterations_out: list[dict[str, Any]] = [dict(spec) for spec in IF_ITERATION_SPECS]
    known_run_names = {spec["runs_dir"] for spec in IF_ITERATION_SPECS}
    if rdir.is_dir():
        for extra_dir in sorted(rdir.glob("geniesim_if_*")):
            if (
                not extra_dir.is_dir()
                or extra_dir.name in known_run_names
                or extra_dir.name in ("geniesim_if_demo_videos", "geniesim_if_demo_keyframes")
            ):
                continue
            has_eps = any(c.is_dir() and (c / "result.json").is_file() for c in extra_dir.iterdir())
            if has_eps:
                lname = extra_dir.name.lower()
                is_sk = "skills" in lname and "noskills" not in lname
                sp_exp = "TEST" if "test" in lname else ("VAL" if "val" in lname else "TRAIN")
                iterations_out.append(
                    {
                        "iter_id": extra_dir.name,
                        "iter_num": len(iterations_out) + 1,
                        "short_label": extra_dir.name,
                        "full_label": extra_dir.name,
                        "runs_dir": extra_dir.name,
                        "model": "google/gemini-4-carbon",
                        "skills": is_sk,
                        "split_expected": sp_exp,
                        "seed_expected": 1 if sp_exp == "TEST" else 100,
                        "version_tag": extra_dir.name.replace("_", "-"),
                        "description": f"Additional IF rollout directory {extra_dir.name}",
                    }
                )

    all_episodes: list[dict[str, Any]] = []
    for spec in iterations_out:
        pass_dir = rdir / spec["runs_dir"]
        if not pass_dir.is_dir():
            continue
        ep_dirs = sorted(
            d for d in pass_dir.iterdir() if d.is_dir() and (d / "result.json").is_file()
        )
        seq_counts: dict[tuple[str, int], int] = {}
        for d in ep_dirs:
            res_peek = json.loads((d / "result.json").read_text(encoding="utf-8"))
            raw_t = str(res_peek.get("task") or res_peek.get("sub_task_name") or "")
            canon_t, meta_t = P.resolve_task(raw_t)
            if canon_t not in P.IF_TASKS or meta_t.get("category") != "if":
                raise ValueError(f"{d}: non-IF task {canon_t!r} cannot be ingested into IF catalog")
            raw_peek_iid = res_peek.get("scene_instance_id")
            if isinstance(raw_peek_iid, bool) or not isinstance(raw_peek_iid, int):
                raise ValueError(f"{d}: scene_instance_id must be int (not bool), got {raw_peek_iid!r}")
            k = (str(meta_t["sub_task"]), int(raw_peek_iid))
            seq_counts[k] = seq_counts.get(k, 0) + 1
            ep_rec = _load_episode_record(
                spec,
                d,
                rdir,
                demo_videos_by_dataset,
                run_seq_idx=seq_counts[k],
            )
            all_episodes.append(ep_rec)

    # 5. Build paired train_slots & test_slots dynamically from observed episodes
    task_rank = {t: idx for idx, t in enumerate(P.IF_TASKS)}

    def _build_paired_slots(
        split_upper: str,
        no_iter_id: str,
        sk_iter_id: str,
        default_seed: int,
    ) -> list[dict[str, Any]]:
        no_map: dict[tuple[str, int], dict[str, Any]] = {}
        sk_map: dict[tuple[str, int], dict[str, Any]] = {}
        for ep in all_episodes:
            key = (ep["task"], int(ep["scene_instance_id"]))
            if ep["iter_id"] == no_iter_id:
                no_map[key] = ep
            elif ep["iter_id"] == sk_iter_id:
                sk_map[key] = ep
            elif ep["split"] == split_upper:
                if ep["skills"] and key not in sk_map:
                    sk_map[key] = ep
                elif not ep["skills"] and key not in no_map:
                    no_map[key] = ep

        keys = sorted(
            set(no_map) | set(sk_map),
            key=lambda item: (task_rank.get(item[0], 999), item[1]),
        )
        slots: list[dict[str, Any]] = []
        for canon_t, iid in keys:
            meta = P.TASKS[canon_t]
            sub = str(meta["sub_task"])
            ds = str(meta["dataset"])
            e_no = no_map.get((canon_t, iid))
            e_sk = sk_map.get((canon_t, iid))
            ref = e_sk or e_no
            demos = list(demo_videos_by_dataset.get(ds, []))
            no_succ = bool(e_no["success"]) if e_no else False
            sk_succ = bool(e_sk["success"]) if e_sk else False
            no_prog = float(e_no["progress_pct"]) if e_no else 0.0
            sk_prog = float(e_sk["progress_pct"]) if e_sk else 0.0
            slots.append(
                {
                    "task": canon_t,
                    "sub_task": sub,
                    "dataset": ds,
                    "iid": iid,
                    "seed": int(ref["seed"]) if ref else default_seed,
                    "split": split_upper,
                    "title": f"{TASK_PRETTY_NAMES.get(canon_t, sub)} (i={iid})",
                    "instruction": str(ref["instruction"]) if ref else "",
                    "noskills_id": e_no["canonical_id"] if e_no else None,
                    "skills_id": e_sk["canonical_id"] if e_sk else None,
                    "noskills_video": e_no["videos"]["tiled_mp4"] if e_no else None,
                    "skills_video": e_sk["videos"]["tiled_mp4"] if e_sk else None,
                    "demo_mp4": demos[0] if demos else None,
                    "demo_videos": demos,
                    "noskills_success": no_succ,
                    "skills_success": sk_succ,
                    "noskills_progress": no_prog,
                    "skills_progress": sk_prog,
                    "progress_delta_pp": round(sk_prog - no_prog, 2),
                    "e2e_gained": bool(e_no and e_sk and sk_succ and not no_succ),
                    "e2e_regressed": bool(e_no and e_sk and no_succ and not sk_succ),
                }
            )
        return slots

    train_slots = _build_paired_slots("TRAIN", "if_train_noskills", "if_train_skills", 100)
    test_slots = _build_paired_slots("TEST", "if_test_noskills", "if_test_skills", 1)

    # 6. Build 10-task metadata & 309-instance split reference (zero non-observable fields)
    tasks_out: list[dict[str, Any]] = []
    split_reference: list[dict[str, Any]] = []
    for task_key in P.IF_TASKS:
        meta = P.TASKS[task_key]
        sub = str(meta["sub_task"])
        ds = str(meta["dataset"])
        train_ids = list(P.allowed_instances(task_key, "train"))
        val_ids = list(P.allowed_instances(task_key, "val"))
        test_ids = list(P.allowed_instances(task_key, "test"))
        ran_train = sorted(
            {ep["scene_instance_id"] for ep in all_episodes if ep["task"] == task_key and ep["split"] == "TRAIN"}
        )
        ran_val = sorted(
            {ep["scene_instance_id"] for ep in all_episodes if ep["task"] == task_key and ep["split"] == "VAL"}
        )
        ran_test = sorted(
            {ep["scene_instance_id"] for ep in all_episodes if ep["task"] == task_key and ep["split"] == "TEST"}
        )
        tasks_out.append(
            {
                "task": task_key,
                "task_cli": task_key,
                "sub_task": sub,
                "eval_task": str(meta["eval_task"]),
                "dataset": ds,
                "display_name": TASK_PRETTY_NAMES.get(task_key, sub),
                "num_instances": int(meta["num_instances"]),
                "step_limit": int(meta["step_limit"]),
                "splits": {
                    "train": train_ids,
                    "val": val_ids,
                    "test": test_ids,
                },
                "stratified_eval_instances": {
                    "train": list(P.IF_STRATIFIED_EVAL_INSTANCES["train"][task_key]),
                    "test": list(P.IF_STRATIFIED_EVAL_INSTANCES["test"][task_key]),
                },
                "skill_file": f"skills/geniesim/{sub}.md",
                "skill_sha256": skill_sha_by_sub.get(sub, ""),
                "demo_videos": list(demo_videos_by_dataset.get(ds, [])),
            }
        )
        split_reference.append(
            {
                "task_cli": task_key,
                "sub_task": sub,
                "eval_task": str(meta["eval_task"]),
                "dataset": ds,
                "num_instances": int(meta["num_instances"]),
                "step_limit": int(meta["step_limit"]),
                "train_allowed": train_ids,
                "val_allowed": val_ids,
                "test_allowed": test_ids,
                "train_executed": ran_train,
                "val_executed": ran_val,
                "test_executed": ran_test,
            }
        )

    # 7. Compute aggregate & per-task summaries dynamically
    train_no_eps = [e for e in all_episodes if e["split"] == "TRAIN" and not e["skills"]]
    train_sk_eps = [e for e in all_episodes if e["split"] == "TRAIN" and e["skills"]]
    test_no_eps = [e for e in all_episodes if e["split"] == "TEST" and not e["skills"]]
    test_sk_eps = [e for e in all_episodes if e["split"] == "TEST" and e["skills"]]

    s_train_no = _summarize_episodes(train_no_eps)
    s_train_sk = _summarize_episodes(train_sk_eps)
    s_test_no = _summarize_episodes(test_no_eps)
    s_test_sk = _summarize_episodes(test_sk_eps)
    s_comb_no = _summarize_episodes(test_no_eps + train_no_eps)
    s_comb_sk = _summarize_episodes(test_sk_eps + train_sk_eps)

    per_task_summary: dict[str, dict[str, Any]] = {}
    for split_key, no_pool, sk_pool in (
        ("test", test_no_eps, test_sk_eps),
        ("train", train_no_eps, train_sk_eps),
    ):
        split_map: dict[str, Any] = {}
        for task_key in P.IF_TASKS:
            t_no = _summarize_episodes([e for e in no_pool if e["task"] == task_key])
            t_sk = _summarize_episodes([e for e in sk_pool if e["task"] == task_key])
            split_map[task_key] = {
                "noskills": t_no,
                "skills": t_sk,
                "delta": _compute_delta(t_no, t_sk),
            }
        per_task_summary[split_key] = split_map

    summary = {
        "test_noskills": s_test_no,
        "test_skills": s_test_sk,
        "test_delta": _compute_delta(s_test_no, s_test_sk),
        "train_noskills": s_train_no,
        "train_skills": s_train_sk,
        "train_delta": _compute_delta(s_train_no, s_train_sk),
        "combined_noskills": s_comb_no,
        "combined_skills": s_comb_sk,
        "combined_delta": _compute_delta(s_comb_no, s_comb_sk),
        "per_task": per_task_summary,
    }

    sde_raw = os.environ.get("SOURCE_DATE_EPOCH", "").strip()
    valid_ep_stamps = [
        str(ep.get("timestamp"))
        for ep in all_episodes
        if re.fullmatch(r"\d{8}T\d{6}", str(ep.get("timestamp") or ""))
    ]
    if sde_raw.isdigit():
        generated_at = datetime.fromtimestamp(int(sde_raw), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    elif valid_ep_stamps:
        ts_max = max(valid_ep_stamps)
        generated_at = (
            f"{ts_max[0:4]}-{ts_max[4:6]}-{ts_max[6:8]}T{ts_max[9:11]}:{ts_max[11:13]}:{ts_max[13:15]}Z"
        )
    elif manifest_freeze.get("frozen_at_utc"):
        generated_at = str(manifest_freeze["frozen_at_utc"]).strip()
    else:
        generated_at = "1970-01-01T00:00:00Z"

    return {
        "benchmark": "geniesim_g2op_if",
        "category": "if",
        "robot": "g2op",
        "model": "google/gemini-4-carbon",
        "generated_at": generated_at,
        "gallery_base_url": "http://ski-sugnet.c.googlers.com:18765/",
        "manifest_freeze": manifest_freeze,
        "tasks": tasks_out,
        "iterations": iterations_out,
        "skills_markdown": skills_markdown,
        "skills": skills_list,
        "demo_index": demo_index_raw,
        "demo_by_sub_task": demo_by_sub_task,
        "demo_videos": demo_videos,
        "train_slots": train_slots,
        "test_slots": test_slots,
        "split_reference": split_reference,
        "summary": summary,
        "episodes": all_episodes,
    }


def _esc_attr(val: Any) -> str:
    return html.escape(str(val if val is not None else ""), quote=True)


def _esc_js_attr(val: Any) -> str:
    """Escape `val` for a single-quoted JS string literal inside a double-quoted HTML attribute."""
    s = str(val if val is not None else "")
    js_safe = (
        s.replace("\\", "\\\\")
        .replace("'", "\\'")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    return html.escape(js_safe, quote=True)


def _esc_pre(val: Any) -> str:
    return html.escape(str(val if val is not None else ""), quote=False)


def _render_video_tag(rel_path: str | None, *, css_class: str = "rollout-video") -> str:
    if not rel_path:
        return '<div class="video-missing">Video not available</div>'
    ea = _esc_attr(rel_path)
    return (
        f'<video class="{_esc_attr(css_class)}" controls preload="none" data-video-path="{ea}">'
        f'<source src="{ea}#t=0.2" type="video/mp4">'
        "</video>"
    )


def _render_outcome_badge_py(ep: dict[str, Any] | None) -> str:
    if not ep:
        return '<span class="badge b-skills-off">N/A</span>'
    if ep["success"]:
        return '<span class="badge b-pass">SOLVED 100% (E2E=1)</span>'
    if ep["progress"] >= 0.99:
        return '<span class="badge b-fail">FAILED E2E HOLD (Stage 100%, E2E=0)</span>'
    if ep["progress"] > 0:
        return f'<span class="badge b-partial">PARTIAL ({ep["progress_pct"]:.1f}%, E2E=0)</span>'
    return '<span class="badge b-fail">FAILED (0.0%, E2E=0)</span>'


def _render_delta_badge_py(e_no: dict[str, Any] | None, e_sk: dict[str, Any] | None) -> str:
    if not e_no or not e_sk:
        return '<span class="badge b-skills-off">—</span>'
    d_prog = e_sk["progress_pct"] - e_no["progress_pct"]
    if e_sk["success"] and not e_no["success"]:
        return f'<span class="badge b-pass">+1 E2E SOLVE ({d_prog:+.1f} pp stage)</span>'
    if e_no["success"] and not e_sk["success"]:
        return f'<span class="badge b-fail">-1 E2E ({d_prog:+.1f} pp stage)</span>'
    if d_prog > 0:
        return f'<span class="badge b-pass">{d_prog:+.1f} pp</span>'
    if d_prog < 0:
        return f'<span class="badge b-fail">{d_prog:+.1f} pp</span>'
    d_turns = e_sk["turns"] - e_no["turns"]
    return f'<span class="badge b-skills-off">0.0 pp ({d_turns:+d}t)</span>'


def _render_stages_py(ep: dict[str, Any] | None) -> str:
    if not ep or not ep.get("stages"):
        return '<span class="stage-chip stage-fail">No stage scores</span>'
    chips = []
    for s in ep["stages"]:
        cls = "stage-pass" if s["passed"] else "stage-fail"
        chips.append(
            f'<span class="stage-chip {cls}" title="Stage #{s["index"]}: {_esc_attr(s["name"])} = {s["score"]}">'
            f'#{s["index"]} {_esc_pre(s["name"])}: {s["score"]:.0f}</span>'
        )
    return "".join(chips)


def _render_tags_py(ep: dict[str, Any] | None) -> str:
    if not ep or not ep.get("tags"):
        return ""
    pills = []
    for t in ep["tags"]:
        sev = t.get("severity", "neutral")
        cls = "b-skills-off"
        if sev == "pass":
            cls = "b-pass"
        elif sev in ("warn", "partial"):
            cls = "b-partial"
        elif sev == "error":
            cls = "b-fail"
        elif sev == "info":
            cls = "b-skills-on"
        pills.append(
            f'<span class="badge {cls}" title="{_esc_attr(t.get("detail", ""))}" style="margin:0 4px 4px 0;">'
            f'{_esc_pre(t.get("label", ""))}</span>'
        )
    return "".join(pills)


def _render_ep_col_py(col_title: str, ep: dict[str, Any] | None) -> str:
    if not ep:
        return (
            f'<div class="col-box"><div class="col-title">{_esc_pre(col_title)}</div>'
            '<div class="video-missing">Episode not present</div></div>'
        )
    cid_js = _esc_js_attr(ep["canonical_id"])
    webm_block = ""
    if ep["videos"].get("head_webm"):
        hw = _esc_attr(ep["videos"]["head_webm"])
        lw = _esc_attr(ep["videos"]["left_wrist_webm"] or "")
        rw = _esc_attr(ep["videos"]["right_wrist_webm"] or "")
        webm_block = (
            '<details class="raw-webm-details">'
            '<summary>▸ Raw 30Hz .webm streams (head / wrists)</summary>'
            '<div class="webm-grid">'
            f'<video controls preload="none"><source src="{hw}" type="video/webm"></video>'
            '<div class="webm-row2">'
            f'<video controls preload="none"><source src="{lw}" type="video/webm"></video>'
            f'<video controls preload="none"><source src="{rw}" type="video/webm"></video>'
            "</div></div></details>"
        )
    return (
        '<div class="col-box">'
        '<div class="col-top">'
        "<div>"
        f'<div class="col-title">{_esc_pre(col_title)}</div>'
        f'<div style="margin-top:4px;"><span class="copy-pill" onclick="copyText(\'{cid_js}\', \'Canonical ID\')">📋 {_esc_pre(ep["canonical_id"])}</span></div>'
        f'<div class="muted-meta">Dir: <code>runs/{_esc_pre(ep["rel_dir"])}</code></div>'
        "</div>"
        f'{_render_outcome_badge_py(ep)}'
        "</div>"
        '<div class="metrics-strip">'
        f'<span><b>Stage:</b> {ep["progress_pct"]:.1f}% ({ep["stages_passed"]}/{ep["stages_total"]})</span>'
        f'<span><b>Steps:</b> {ep["step"]}/{ep["step_limit"]}</span>'
        f'<span><b>Turns:</b> {ep["turns"]} ({ep["cells_count"]} cells)</span>'
        f'<span><b>Tokens:</b> {ep["tokens"]["total"]:,}</span>'
        f'<span><b>Wall / ADER:</b> {ep["seconds"]:.1f}s / {ep["verdict_duration_s"]:.1f}s</span>'
        f'<span><b>End:</b> <code>{_esc_pre(ep["end"])}</code></span>'
        "</div>"
        f'<div class="stage-bar">{_render_stages_py(ep)}</div>'
        f'<div style="margin-bottom:6px;">{_render_tags_py(ep)}</div>'
        '<div class="vid-caption">30Hz Composite Rollout Video (head 640×400 top | left_wrist &amp; right_wrist below):</div>'
        f'{_render_video_tag(ep["videos"].get("tiled_mp4"))}'
        '<div class="col-footer">'
        f'<button class="btn btn-primary" onclick="openInInspector(\'{cid_js}\')">🔍 Debug REPL Cells ({ep["cells_count"]} cells)</button>'
        f"{webm_block}"
        "</div>"
        "</div>"
    )


def _prerender_kpis_html(catalog: dict[str, Any]) -> str:
    s = catalog["summary"]
    frz = catalog["manifest_freeze"]
    tn = s["test_noskills"]
    ts = s["test_skills"]
    td = s["test_delta"]
    trn = s["train_noskills"]
    trs = s["train_skills"]
    trd = s["train_delta"]
    m_short = (frz.get("manifest_sha256") or "")[:12] or "N/A"
    frz_utc = frz.get("frozen_at_utc") or "N/A"
    return (
        '<div class="kpi-card">'
        '<div class="kpi-title">HELD-OUT TEST · Without Skills (seed=1, skills=false)</div>'
        f'<div class="kpi-value" style="color:#d8b4fe;">{tn["solved"]} / {tn["episodes"]} ({tn["solve_rate_pct"]:.1f}%)</div>'
        f'<div class="kpi-sub">Stage: <b>{tn["mean_stage_progress_pct"]:.2f}%</b> · {tn["mean_steps"]:.2f} steps · {tn["mean_turns"]:.2f} turns · {tn["total_tokens"]:,} tok</div>'
        "</div>"
        '<div class="kpi-card">'
        '<div class="kpi-title">HELD-OUT TEST · With Locked Skills (seed=1, skills=true)</div>'
        f'<div class="kpi-value" style="color:var(--green);">{ts["solved"]} / {ts["episodes"]} ({ts["solve_rate_pct"]:.1f}%)</div>'
        f'<div class="kpi-sub"><b>{td["solve_rate_delta_pp"]:+.1f} pp E2E</b> · Stage <b>{ts["mean_stage_progress_pct"]:.2f}%</b> ({td["stage_progress_delta_pp"]:+.2f} pp) · <b>{td["mean_turns_rel_pct"]:+.1f}% turns</b> · <b>{td["total_tokens_rel_pct"]:+.1f}% tok</b></div>'
        "</div>"
        '<div class="kpi-card">'
        '<div class="kpi-title">TRAIN SPLIT · Without → With Skills (seed=100)</div>'
        f'<div class="kpi-value" style="color:var(--cyan);">{trn["solved"]}/{trn["episodes"]} ({trn["solve_rate_pct"]:.1f}%) → {trs["solved"]}/{trs["episodes"]} ({trs["solve_rate_pct"]:.1f}%)</div>'
        f'<div class="kpi-sub"><b>{trd["solve_rate_delta_pp"]:+.1f} pp E2E</b> · Stage {trn["mean_stage_progress_pct"]:.2f}% → <b>{trs["mean_stage_progress_pct"]:.2f}%</b> · {trn["mean_steps"]:.2f} → {trs["mean_steps"]:.2f} steps</div>'
        "</div>"
        '<div class="kpi-card">'
        '<div class="kpi-title">PRE-TEST CRYPTOGRAPHIC SKILL FREEZE</div>'
        f'<div class="kpi-value" style="color:#fbbf24;font-size:18px;"><code>{_esc_pre(m_short)}…</code></div>'
        f'<div class="kpi-sub">Frozen UTC: <code>{_esc_pre(frz_utc)}</code> · {len(catalog["demo_videos"])} Demo MP4s · {len(catalog["skills"])} IF Skills</div>'
        "</div>"
    )


def _prerender_paired_html(catalog: dict[str, Any]) -> str:
    ep_by_id = {e["canonical_id"]: e for e in catalog["episodes"]}
    skills_md = catalog["skills_markdown"]
    skill_sha = {s["sub_task"]: s["sha256"] for s in catalog["skills"]}
    demo_by_sub = catalog["demo_by_sub_task"]

    def _ep_mini_meta(ep: dict[str, Any] | None) -> str:
        if not ep:
            return ""
        return f'<div class="muted-meta">{ep["step"]}s · {ep["turns"]}t · {ep["tokens"]["total"]:,} tok</div>'

    def _ep_inspect_btn(ep: dict[str, Any] | None, label: str, primary: bool = False) -> str:
        if not ep:
            return ""
        cls = "btn btn-primary" if primary else "btn"
        cid_js = _esc_js_attr(ep["canonical_id"])
        return f'<button class="{cls}" onclick="openInInspector(\'{cid_js}\')">{label}</button>'

    # Held-Out Test Section (Primary)
    test_rows: list[str] = []
    test_cards: list[str] = []
    for slot in catalog["test_slots"]:
        e_no = ep_by_id.get(slot["noskills_id"] or "")
        e_sk = ep_by_id.get(slot["skills_id"] or "")
        sub = slot["sub_task"]
        iid = slot["iid"]
        seed_val = slot["seed"]
        card_id = f"test-pair-{sub}__{iid}"
        s_md = skills_md.get(sub, "")
        s_hash = skill_sha.get(sub, "")

        test_rows.append(
            f'<tr data-slot-card="{_esc_attr(card_id)}">'
            f'<td><a href="#{_esc_attr(card_id)}" style="font-weight:700;color:#d8b4fe;">{_esc_pre(slot["title"])}</a>'
            f'<div class="muted-meta"><code>{_esc_pre(slot["task"])}</code> · instance=<code>{iid}</code> · seed=<code>{seed_val}</code></div></td>'
            '<td><span class="badge b-test">SPLIT: TEST</span></td>'
            f"<td>{_render_outcome_badge_py(e_no)}{_ep_mini_meta(e_no)}</td>"
            f"<td>{_render_outcome_badge_py(e_sk)}{_ep_mini_meta(e_sk)}</td>"
            f"<td>{_render_delta_badge_py(e_no, e_sk)}</td>"
            "<td><div style='display:flex;gap:6px;flex-wrap:wrap;'>"
            f'<a href="#{_esc_attr(card_id)}" class="btn" style="text-decoration:none;">🎬 Pair Card</a>'
            f'{_ep_inspect_btn(e_no, "🔍 No-Skills", False)}'
            f'{_ep_inspect_btn(e_sk, "🔍 With-Skills", True)}'
            "</div></td></tr>"
        )

        col1_title = f"1. Held-Out Test WITHOUT Skills (skills=false · i={iid}, seed={seed_val})"
        col2_title = f"2. Held-Out Test WITH Frozen Locked Skill (skills=true · i={iid}, seed={seed_val})"
        test_cards.append(
            f'<div class="comp-card test-card" id="{_esc_attr(card_id)}" data-sub-task="{_esc_attr(sub)}" data-split="TEST">'
            '<div class="comp-header">'
            "<div>"
            '<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">'
            f'<h3 style="margin:0;font-size:16px;color:#f8fafc;">[HELD-OUT TEST] {_esc_pre(slot["title"])} (instance={iid}, seed={seed_val})</h3>'
            '<span class="badge b-test">SPLIT: TEST</span>'
            f'<span class="badge b-skills-off">{_esc_pre(slot["task"])}</span>'
            '<span class="badge b-skills-off">step_limit = 1200 (40s @ 30Hz)</span>'
            "</div>"
            f'<div class="instr-line"><b>Instruction:</b> {_esc_pre(slot["instruction"])}</div>'
            "</div>"
            '<div style="display:flex;gap:8px;align-items:center;">'
            f'<button class="btn btn-primary" onclick="syncPlayCard(\'{_esc_js_attr(card_id)}\')">▶ Play / Sync Both Test Videos</button>'
            '<a href="#section-test-videos" style="font-size:12px;">↑ Test Table</a>'
            "</div></div>"
            '<div class="comp-grid-2">'
            f"{_render_ep_col_py(col1_title, e_no)}"
            f"{_render_ep_col_py(col2_title, e_sk)}"
            "</div>"
            + (
                f'<details class="skill-drawer"><summary>▸ View Frozen Locked Skill (<code>skills/geniesim/{_esc_pre(sub)}.md</code> · SHA-256 <code>{_esc_pre(s_hash[:16])}…</code>)</summary>'
                f'<pre class="code-block">{_esc_pre(s_md)}</pre></details>'
                if s_md
                else ""
            )
            + "</div>"
        )

    # Training Split Section (Demo + No-Skills + With-Skills)
    train_rows: list[str] = []
    train_cards: list[str] = []
    for slot in catalog["train_slots"]:
        e_no = ep_by_id.get(slot["noskills_id"] or "")
        e_sk = ep_by_id.get(slot["skills_id"] or "")
        sub = slot["sub_task"]
        iid = slot["iid"]
        seed_val = slot["seed"]
        card_id = f"train-pair-{sub}__{iid}"
        s_md = skills_md.get(sub, "")
        s_hash = skill_sha.get(sub, "")
        d_info = demo_by_sub.get(sub, {})
        demos = slot["demo_videos"]
        demo_primary = slot["demo_mp4"]
        frames_rng = d_info.get("frames_range") or [0, 0]

        demo_opts = "".join(
            f'<option value="{_esc_attr(dp)}">{_esc_pre(Path(dp).name)}</option>'
            for dp in demos
        )
        demo_sel_html = (
            f'<select class="demo-select" onchange="switchCardDemoVideo(\'{_esc_js_attr(card_id)}\', this.value)">{demo_opts}</select>'
            if len(demos) > 1
            else ""
        )

        train_rows.append(
            f'<tr data-slot-card="{_esc_attr(card_id)}">'
            f'<td><a href="#{_esc_attr(card_id)}" style="font-weight:700;">{_esc_pre(slot["title"])}</a>'
            f'<div class="muted-meta"><code>{_esc_pre(slot["task"])}</code> · instance=<code>{iid}</code> · seed=<code>{seed_val}</code></div></td>'
            '<td><span class="badge b-train">SPLIT: TRAIN</span></td>'
            f'<td><code>{_esc_pre(slot["dataset"])}</code> ({len(demos)} MP4s)</td>'
            f"<td>{_render_outcome_badge_py(e_no)}{_ep_mini_meta(e_no)}</td>"
            f"<td>{_render_outcome_badge_py(e_sk)}{_ep_mini_meta(e_sk)}</td>"
            f"<td>{_render_delta_badge_py(e_no, e_sk)}</td>"
            "<td><div style='display:flex;gap:6px;flex-wrap:wrap;'>"
            f'<a href="#{_esc_attr(card_id)}" class="btn" style="text-decoration:none;">🎬 3-Video Card</a>'
            f'{_ep_inspect_btn(e_no, "🔍 No-Skills", False)}'
            f'{_ep_inspect_btn(e_sk, "🔍 With-Skills", True)}'
            "</div></td></tr>"
        )

        tr_col2_title = f"2. Train WITHOUT Skills (skills=false · i={iid}, seed={seed_val})"
        tr_col3_title = f"3. Train WITH Observable Skill (skills=true · i={iid}, seed={seed_val})"
        train_cards.append(
            f'<div class="comp-card" id="{_esc_attr(card_id)}" data-sub-task="{_esc_attr(sub)}" data-split="TRAIN">'
            '<div class="comp-header">'
            "<div>"
            '<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">'
            f'<h3 style="margin:0;font-size:16px;color:#f8fafc;">[TRAIN] {_esc_pre(slot["title"])} (instance={iid}, seed={seed_val})</h3>'
            '<span class="badge b-train">SPLIT: TRAIN</span>'
            f'<span class="badge b-skills-off">{_esc_pre(slot["task"])}</span>'
            '<span class="badge b-skills-off">step_limit = 1200 (40s @ 30Hz)</span>'
            "</div>"
            f'<div class="instr-line"><b>Instruction:</b> {_esc_pre(slot["instruction"])}</div>'
            "</div>"
            '<div style="display:flex;gap:8px;align-items:center;">'
            f'<button class="btn btn-primary" onclick="syncPlayCard(\'{_esc_js_attr(card_id)}\')">▶ Play / Sync All 3 Videos</button>'
            '<a href="#section-train-videos" style="font-size:12px;">↑ Train Table</a>'
            "</div></div>"
            '<div class="comp-grid-3">'
            '<div class="col-box">'
            '<div class="col-top">'
            "<div>"
            '<div class="col-title">1. Training Dataset Demo (instruction_and_robust)</div>'
            f'<div class="muted-meta"><code>{_esc_pre(slot["dataset"])}</code></div>'
            "</div>"
            f'<span class="badge b-skills-on">DEMO ({int(d_info.get("demos_analyzed") or len(demos))} analyzed)</span>'
            "</div>"
            '<div class="metrics-strip">'
            f'<span><b>Demo Horizon:</b> {frames_rng[0]}–{frames_rng[1]} frames (30Hz)</span>'
            f"{demo_sel_html}"
            "</div>"
            '<div class="vid-caption">3-Camera Mosaic Demo Video (top_head 640×400 | hand_left &amp; hand_right 320×264):</div>'
            f'{_render_video_tag(demo_primary, css_class="demo-card-video")}'
            "</div>"
            f"{_render_ep_col_py(tr_col2_title, e_no)}"
            f"{_render_ep_col_py(tr_col3_title, e_sk)}"
            "</div>"
            + (
                f'<details class="skill-drawer"><summary>▸ View Observable Skill Induced from Train Data (<code>skills/geniesim/{_esc_pre(sub)}.md</code> · SHA-256 <code>{_esc_pre(s_hash[:16])}…</code>)</summary>'
                f'<pre class="code-block">{_esc_pre(s_md)}</pre></details>'
                if s_md
                else ""
            )
            + "</div>"
        )

    return (
        '<div class="section-banner test-banner" id="section-test-videos">'
        "<div>"
        "<h2>Section 1 — Strictly Held-Out Test Split (<code>SPLIT: TEST</code>, <code>seed=1</code>): Without Skills vs. With Frozen Locked Skills</h2>"
        "<p>Primary post-freeze evaluation across unseen held-out test instances: side-by-side comparison of <code>geniesim_if_test_noskills</code> vs. <code>geniesim_if_test_skills</code>.</p>"
        "</div>"
        '<button class="jump-pill" onclick="jumpToSection(\'section-train-videos\')">⬇ Jump to Section 2: Training Split &amp; Demos →</button>'
        "</div>"
        '<div class="table-wrap" id="test-summary-table-wrap"><table><thead><tr>'
        "<th>Held-Out Test Task &amp; Instance</th><th>Split</th>"
        "<th>1. Without Skills (skills=false)</th><th>2. With Locked Skills (skills=true)</th>"
        "<th>Skill Delta</th><th>Quick Actions</th>"
        f"</tr></thead><tbody>{''.join(test_rows)}</tbody></table></div>"
        f"{''.join(test_cards)}"
        '<div class="section-banner" id="section-train-videos">'
        "<div>"
        "<h2>Section 2 — Training Split &amp; Demonstrations (<code>SPLIT: TRAIN</code>, <code>seed=100</code>): Demo vs. Without Skills vs. With Skills</h2>"
        "<p>Non-test training episodes used for observable skill induction and pre-freeze validation alongside official <code>task_suite/instruction_and_robust</code> demos.</p>"
        "</div>"
        '<button class="jump-pill test-jump" onclick="jumpToSection(\'section-test-videos\')">⬆ Back to Section 1: Held-Out Test Split</button>'
        "</div>"
        '<div class="table-wrap" id="train-summary-table-wrap"><table><thead><tr>'
        "<th>Training Task &amp; Instance</th><th>Split</th><th>1. Dataset Folder</th>"
        "<th>2. Without Skills (skills=false)</th><th>3. With Skills (skills=true)</th>"
        "<th>Skill Delta</th><th>Quick Actions</th>"
        f"</tr></thead><tbody>{''.join(train_rows)}</tbody></table></div>"
        f"{''.join(train_cards)}"
    )


def _prerender_demos_html(catalog: dict[str, Any]) -> str:
    demos_by_ds: dict[str, list[dict[str, Any]]] = {}
    for dv in catalog["demo_videos"]:
        demos_by_ds.setdefault(dv["dataset"], []).append(dv)

    panels: list[str] = []
    for t in catalog["tasks"]:
        ds = t["dataset"]
        sub = t["sub_task"]
        info = catalog["demo_by_sub_task"].get(sub, {})
        d_list = demos_by_ds.get(ds, [])
        arms = info.get("active_arm_counts") or {}
        f_rng = info.get("frames_range") or [0, 0]
        dur_rng = info.get("duration_s_range") or [0.0, 0.0]
        lift = info.get("lift_dz_m_stats") or {}
        l_med = (lift.get("left") or {}).get("median")
        r_med = (lift.get("right") or {}).get("median")

        cards: list[str] = []
        for d in d_list:
            ev_rows = "".join(
                f'<tr><td><code>{int(ev.get("frame", 0))}</code></td>'
                f'<td><code>{_esc_pre(ev.get("tag", ""))}</code></td>'
                f'<td>{_esc_pre(ev.get("left_opening", "—"))} / {_esc_pre(ev.get("right_opening", "—"))}</td>'
                f'<td>{_esc_pre(ev.get("left_angles_deg", "—"))} / {_esc_pre(ev.get("right_angles_deg", "—"))}</td>'
                f'<td>{_esc_pre(ev.get("left_dz_from_lowest_m", "—"))} / {_esc_pre(ev.get("right_dz_from_lowest_m", "—"))}</td></tr>'
                for ev in (d.get("events") or [])
            )
            ev_details = (
                '<details style="margin-top:6px;"><summary style="cursor:pointer;font-size:11.5px;color:var(--cyan);">'
                f'▸ Observable Keyframe Events ({len(d.get("events") or [])} keyframes · zero world XYZ)</summary>'
                '<div class="table-wrap" style="margin-top:6px;"><table><thead><tr>'
                "<th>Frame</th><th>Tag</th><th>Gripper (L/R)</th><th>Wrist Angles deg (L/R)</th><th>Δz Lift m (L/R)</th>"
                f"</tr></thead><tbody>{ev_rows}</tbody></table></div></details>"
                if ev_rows
                else ""
            )
            cards.append(
                '<div class="col-box">'
                '<div class="col-top">'
                f'<div><div class="col-title">Demo #{d["episode_index"]:06d} (<code>{_esc_pre(d["filename"])}</code>)</div>'
                f'<div class="muted-meta"><code>runs/{_esc_pre(d["video_path"])}</code></div></div>'
                f'<span class="badge b-skills-on">arms: {_esc_pre(",".join(d["active_arms"]) or "auto")}</span>'
                "</div>"
                f'<div class="instr-line" style="margin-bottom:6px;"><b>Instruction:</b> {_esc_pre(d["high_level_instruction"] or "See visual mosaic")}</div>'
                '<div class="metrics-strip">'
                f'<span><b>Frames:</b> {d["frames"]} ({d["duration_s"]}s)</span>'
                f'<span><b>Min Open (L/R):</b> {_esc_pre(d.get("left_min_opening"))} / {_esc_pre(d.get("right_min_opening"))}</span>'
                f'<span><b>Lift Δz (L/R):</b> {_esc_pre(d.get("left_lift_dz_m"))}m / {_esc_pre(d.get("right_lift_dz_m"))}m</span>'
                "</div>"
                f'{_render_video_tag(d["video_path"], css_class="demo-mosaic-video")}'
                f"{ev_details}"
                "</div>"
            )

        panels.append(
            f'<div class="comp-card" id="demos-{_esc_attr(sub)}" data-sub-task="{_esc_attr(sub)}">'
            '<div class="comp-header">'
            "<div>"
            f'<h3 style="margin:0;font-size:16px;color:#f8fafc;">{_esc_pre(t["display_name"])} — <code>{_esc_pre(t["task"])}</code> (Dataset: <code>{_esc_pre(ds)}</code>)</h3>'
            '<div class="muted-meta" style="margin-top:4px;">'
            f'Analyzed: <b>{int(info.get("demos_analyzed") or len(d_list))}</b> demos · '
            f'Frames: <b>{f_rng[0]}–{f_rng[1]}</b> ({dur_rng[0]}–{dur_rng[1]}s) · '
            f'Active Arms: L={arms.get("left", 0)}, R={arms.get("right", 0)}, Both={arms.get("both", 0)} · '
            f'Median Lift Δz: L={_esc_pre(l_med)}m, R={_esc_pre(r_med)}m'
            "</div></div>"
            f'<span class="badge b-train">{len(d_list)} H.264 Mosaic MP4s (640×664)</span>'
            "</div>"
            f'<div class="demo-grid-4">{"".join(cards)}</div>'
            "</div>"
        )

    return (
        '<div class="section-banner">'
        "<div>"
        f'<h2>Training Demonstrations &amp; Sanitized Observable Keyframes (<code>task_suite/instruction_and_robust</code> · {len(catalog["demo_videos"])} H.264 Mosaic MP4s)</h2>'
        "<p>Staged locally from <code>sugnet-go1-genie-vm</code> (640×664 H.264 yuv420p +faststart). All keyframe summaries strip world XYZ coordinates, retaining only instructions, wrist/waist angles, gripper openings, and scalar Δz lifts.</p>"
        "</div></div>"
        + "".join(panels)
    )


def _prerender_skills_html(catalog: dict[str, Any]) -> str:
    frz = catalog["manifest_freeze"]
    per_task = catalog["summary"]["per_task"]
    prompt_verified = sum(
        1
        for e in catalog["episodes"]
        if e["skills"]
        and e.get("prompt_skill_sha256")
        and e["prompt_skill_sha256"] == frz["if_skill_sha256"].get(f"{e['sub_task']}.md")
    )
    total_sk_eps = sum(1 for e in catalog["episodes"] if e["skills"])

    cards: list[str] = []
    for sk in catalog["skills"]:
        sub = sk["sub_task"]
        t_key = sk["task"]
        te = per_task["test"].get(t_key, {})
        tr = per_task["train"].get(t_key, {})
        te_no = (te.get("noskills") or {}).get("solved", 0)
        te_n = (te.get("noskills") or {}).get("episodes", 0)
        te_sk = (te.get("skills") or {}).get("solved", 0)
        tr_no = (tr.get("noskills") or {}).get("solved", 0)
        tr_n = (tr.get("noskills") or {}).get("episodes", 0)
        tr_sk = (tr.get("skills") or {}).get("solved", 0)

        cards.append(
            f'<div class="comp-card" id="skill-card-{_esc_attr(sub)}" data-sub-task="{_esc_attr(sub)}">'
            '<div class="comp-header">'
            "<div>"
            '<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">'
            f'<h3 style="margin:0;font-size:16px;color:#f8fafc;"><code>{_esc_pre(sk["path"])}</code> — {_esc_pre(TASK_PRETTY_NAMES.get(t_key, sub))}</h3>'
            f'<span class="badge b-pass">{sk["lines"]} / 45 lines</span>'
            f'<span class="badge b-skills-on">max {sk["max_line_chars"]} / 100 chars</span>'
            f'<span class="badge b-train">Train E2E: {tr_no}/{tr_n} → {tr_sk}/{tr_n}</span>'
            f'<span class="badge b-test">Held-Out Test E2E: {te_no}/{te_n} → {te_sk}/{te_n}</span>'
            "</div>"
            f'<div class="muted-meta" style="margin-top:5px;">Locked SHA-256: <code>{_esc_pre(sk["sha256"])}</code></div>'
            "</div>"
            f'<button class="btn" onclick="copyText(\'{_esc_js_attr(sk["sha256"])}\', \'Skill SHA-256\')">📋 Copy SHA-256</button>'
            "</div>"
            f'<pre class="code-block skill-verbatim" data-sub-task="{_esc_attr(sub)}">{_esc_pre(sk["markdown"])}</pre>'
            "</div>"
        )

    return (
        '<div class="section-banner test-banner">'
        "<div>"
        "<h2>Frozen Agent-Observable Instruction Following Skills &amp; Pre-Test Cryptographic Attestation</h2>"
        "<p>"
        f'<code>skills/geniesim/manifest.json</code> SHA-256: <code>{_esc_pre(frz["manifest_sha256"])}</code> · '
        f'<code>runs/geniesim_if_manifest_freeze.json</code> SHA-256: <code>{_esc_pre(frz["freeze_json_sha256"])}</code> · '
        f'Frozen UTC: <code>{_esc_pre(frz["frozen_at_utc"])}</code> · '
        f'Pre-freeze test runs: <code>{len(frz["local_test_runs_before_freeze"])}</code> local / <code>{len(frz["vm_test_runs_before_freeze"])}</code> VM · '
        f'Prompt skill SHA-256 verified on <b>{prompt_verified}/{total_sk_eps}</b> <code>skills=true</code> episodes.'
        "</p></div></div>"
        + "".join(cards)
    )


def _prerender_matrix_html(catalog: dict[str, Any]) -> str:
    s = catalog["summary"]

    def _task_table(split_key: str, label: str) -> str:
        rows = []
        for t in catalog["tasks"]:
            tk = t["task"]
            rec = s["per_task"][split_key][tk]
            no = rec["noskills"]
            sk = rec["skills"]
            dl = rec["delta"]
            rows.append(
                "<tr>"
                f'<td><code>{_esc_pre(tk)}</code></td>'
                f'<td>{no["solved"]}/{no["episodes"]} ({no["solve_rate_pct"]:.1f}%)</td>'
                f'<td><b>{sk["solved"]}/{sk["episodes"]} ({sk["solve_rate_pct"]:.1f}%)</b></td>'
                f'<td>{dl["solve_rate_delta_pp"]:+.1f} pp</td>'
                f'<td>{no["mean_stage_progress_pct"]:.2f}% → <b>{sk["mean_stage_progress_pct"]:.2f}%</b></td>'
                f'<td>{no["mean_steps"]:.1f} → {sk["mean_steps"]:.1f}</td>'
                f'<td>{no["mean_turns"]:.1f} → <b>{sk["mean_turns"]:.1f}</b></td>'
                f'<td>{no["mean_wall_seconds"]:.2f}s → {sk["mean_wall_seconds"]:.2f}s</td>'
                f'<td>{no["mean_verdict_duration_s"]:.2f}s → {sk["mean_verdict_duration_s"]:.2f}s</td>'
                f'<td>{no["total_tokens"]:,} → {sk["total_tokens"]:,} ({dl["total_tokens_rel_pct"]:+.1f}%)</td>'
                "</tr>"
            )
        agg_no = s[f"{split_key}_noskills"]
        agg_sk = s[f"{split_key}_skills"]
        agg_dl = s[f"{split_key}_delta"]
        rows.append(
            '<tr style="background:rgba(59,130,246,0.10);font-weight:700;">'
            f"<td>Total / Mean ({label})</td>"
            f'<td>{agg_no["solved"]}/{agg_no["episodes"]} ({agg_no["solve_rate_pct"]:.1f}%)</td>'
            f'<td>{agg_sk["solved"]}/{agg_sk["episodes"]} ({agg_sk["solve_rate_pct"]:.1f}%)</td>'
            f'<td>{agg_dl["solve_rate_delta_pp"]:+.1f} pp</td>'
            f'<td>{agg_no["mean_stage_progress_pct"]:.2f}% → {agg_sk["mean_stage_progress_pct"]:.2f}%</td>'
            f'<td>{agg_no["mean_steps"]:.2f} → {agg_sk["mean_steps"]:.2f}</td>'
            f'<td>{agg_no["mean_turns"]:.2f} → {agg_sk["mean_turns"]:.2f}</td>'
            f'<td>{agg_no["mean_wall_seconds"]:.2f}s → {agg_sk["mean_wall_seconds"]:.2f}s</td>'
            f'<td>{agg_no["mean_verdict_duration_s"]:.2f}s → {agg_sk["mean_verdict_duration_s"]:.2f}s</td>'
            f'<td>{agg_no["total_tokens"]:,} → {agg_sk["total_tokens"]:,} ({agg_dl["total_tokens_rel_pct"]:+.1f}%)</td>'
            "</tr>"
        )
        return (
            f'<h3 style="margin:14px 0 8px 0;color:#f8fafc;">{_esc_pre(label)}</h3>'
            '<div class="table-wrap"><table><thead><tr>'
            "<th>Task</th><th>No-Skills E2E</th><th>With-Skills E2E</th><th>Δ E2E</th>"
            "<th>Stage Progress</th><th>Mean Steps</th><th>Mean Turns</th>"
            "<th>Wall result.seconds</th><th>ADER verdict.duration</th><th>Total Tokens</th>"
            f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        )

    split_rows = []
    tot_n = tot_tr = tot_va = tot_te = 0
    for sr in catalog["split_reference"]:
        tot_n += sr["num_instances"]
        tot_tr += len(sr["train_allowed"])
        tot_va += len(sr["val_allowed"])
        tot_te += len(sr["test_allowed"])

        def _pills(allowed: list[int], ran: list[int], cls_on: str) -> str:
            return " ".join(
                f'<span class="badge {cls_on if i in ran else "b-skills-off"}" style="margin:1px;">i={i}{" ✓" if i in ran else ""}</span>'
                for i in allowed
            )

        split_rows.append(
            "<tr>"
            f'<td><code>{_esc_pre(sr["task_cli"])}</code><div class="muted-meta">eval_task=<code>{_esc_pre(sr["eval_task"])}</code> · dataset=<code>{_esc_pre(sr["dataset"])}</code></div></td>'
            f'<td><b>{sr["num_instances"]}</b></td>'
            f'<td><code>{sr["step_limit"]}</code> steps (40s)</td>'
            f'<td>{_pills(sr["train_allowed"], sr["train_executed"], "b-train")}</td>'
            f'<td>{_pills(sr["val_allowed"], sr["val_executed"], "b-val")}</td>'
            f'<td>{_pills(sr["test_allowed"], sr["test_executed"], "b-test")}</td>'
            "</tr>"
        )
    split_rows.append(
        '<tr style="font-weight:700;background:rgba(16,185,129,0.10);">'
        f"<td>Total Partition Across All 10 IF Tasks</td><td>{tot_n}</td><td>1200 steps</td>"
        f"<td>{tot_tr} train instances</td><td>{tot_va} val instances</td><td>{tot_te} held-out test instances</td></tr>"
    )

    unsolved_rows = []
    for uep in [e for e in catalog["episodes"] if not e["success"]]:
        cid_js = _esc_js_attr(uep["canonical_id"])
        unsolved_rows.append(
            "<tr>"
            f'<td><span class="copy-pill" onclick="copyText(\'{cid_js}\', \'Canonical ID\')">📋 {_esc_pre(uep["canonical_id"])}</span>'
            f'<div class="muted-meta"><code>runs/{_esc_pre(uep["rel_dir"])}</code></div></td>'
            f'<td><code>{_esc_pre(uep["task"])}</code> · i=<code>{uep["scene_instance_id"]}</code></td>'
            f'<td><span class="badge {"b-test" if uep["split"] == "TEST" else "b-train"}">SPLIT: {_esc_pre(uep["split"])}</span></td>'
            f'<td><span class="badge {"b-skills-on" if uep["skills"] else "b-skills-off"}">{"skills=true" if uep["skills"] else "skills=false"}</span></td>'
            f"<td>{_render_outcome_badge_py(uep)}</td>"
            f'<td><div class="stage-bar">{_render_stages_py(uep)}</div></td>'
            f'<td>{uep["step"]}/{uep["step_limit"]}s · {uep["turns"]}t</td>'
            f"<td>{_render_tags_py(uep)}</td>"
            f'<td><button class="btn btn-primary" onclick="openInInspector(\'{cid_js}\')">🔍 Debug</button></td>'
            "</tr>"
        )

    unsolved_html = (
        f'<h3 style="margin:18px 0 8px 0;color:#f8fafc;">Unsolved Rollout Episodes Across All Passes ({len(unsolved_rows)} of {len(catalog["episodes"])})</h3>'
        '<div class="table-wrap"><table><thead><tr>'
        "<th>Canonical ID &amp; Path</th><th>Task &amp; Instance</th><th>Split</th><th>Skills</th>"
        "<th>Verdict</th><th>Stage Scores</th><th>Steps / Turns</th><th>Diagnostics</th><th>Action</th>"
        f"</tr></thead><tbody>{''.join(unsolved_rows)}</tbody></table></div>"
    )

    return (
        _task_table("test", "Per-Task Held-Out Test Scoreboard (SPLIT=test, seed=1)")
        + _task_table("train", "Per-Task Training Split Scoreboard (SPLIT=train, seed=100)")
        + unsolved_html
        + '<h3 style="margin:18px 0 8px 0;color:#f8fafc;">Disjoint Stratified Split Coverage Atlas (309 = 75 Train + 75 Val + 159 Held-Out Test)</h3>'
        '<div class="table-wrap"><table><thead><tr>'
        "<th>Task &amp; Dataset</th><th>Total</th><th>Observable Horizon</th>"
        "<th>TRAIN (seed=100)</th><th>VAL (seed=200)</th><th>HELD-OUT TEST (seed=1)</th>"
        f"</tr></thead><tbody>{''.join(split_rows)}</tbody></table></div>"
        '<h3 style="margin:18px 0 8px 0;color:#f8fafc;">Filterable All-Episodes Rollout Matrix</h3>'
        '<div id="matrix-episodes-slot"></div>'
    )


def _prerender_inspector_html(catalog: dict[str, Any]) -> str:
    if not catalog["episodes"]:
        return '<div class="comp-card">No episodes indexed.</div>'
    ep = next(
        (
            e
            for e in catalog["episodes"]
            if e["sub_task"] == "pick_common_sense" and e["split"] == "TEST" and e["skills"]
        ),
        catalog["episodes"][0],
    )
    opt_items = []
    for e in catalog["episodes"]:
        sel_attr = "selected" if e["canonical_id"] == ep["canonical_id"] else ""
        st_lbl = "SOLVED" if e["success"] else f"E2E=0 ({e['progress_pct']}%)"
        opt_items.append(
            f'<option value="{_esc_attr(e["canonical_id"])}" {sel_attr}>'
            f'[{_esc_pre(e["canonical_id"])}] — {_esc_pre(e["display_title"])} ({st_lbl})'
            "</option>"
        )
    opts = "".join(opt_items)
    cells_html = []
    for c in ep["cells"]:
        thumbs = "".join(
            f'<div><div class="muted-meta">{_esc_pre(cam)} (step {c["step_after"]}):</div>'
            f'<img src="{_esc_attr(rel)}" loading="lazy" alt="{_esc_attr(cam)}" onclick="openImageModal(\'{_esc_js_attr(rel)}\')"></div>'
            for cam, rel in (c.get("frames") or {}).items()
        )
        cells_html.append(
            f'<div class="cell-card {"cell-err" if c.get("error") else "cell-ok"}">'
            '<div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px;margin-bottom:6px;">'
            f'<strong>Cell #{c["cell"]} (Turn {c["turn"]}) · Steps {c["step_before"]} → {c["step_after"]} (+{c["step_delta"]}) · {c["seconds"]}s</strong>'
            f'<span class="copy-pill" onclick="copyText(\'{_esc_js_attr(c["cell_ref"])}\', \'Cell Ref\')">📋 {_esc_pre(c["cell_ref"])}</span>'
            "</div>"
            f'<pre class="code-block">{_esc_pre(c["code"])}</pre>'
            + (f'<pre class="out-block">{_esc_pre(c["output"])}</pre>' if c.get("output") else "")
            + (f'<pre class="err-block">{_esc_pre(c["error"])}</pre>' if c.get("error") else "")
            + (f'<div class="thumb-row">{thumbs}</div>' if thumbs else "")
            + "</div>"
        )
    pics_html = "".join(
        f'<img src="{_esc_attr(p)}" loading="lazy" title="{_esc_attr(p)}" onclick="openImageModal(\'{_esc_js_attr(p)}\')">'
        for p in ep["pictures"]
    )
    return (
        '<div class="comp-card" style="padding:12px 16px;">'
        '<div class="filter-label" style="margin-bottom:4px;">Select Rollout Episode to Inspect:</div>'
        f'<select style="width:100%;font-family:var(--mono);" onchange="openInInspector(this.value)">{opts}</select>'
        "</div>"
        '<div class="inspector-grid">'
        '<div class="sticky-video-pane">'
        f'<div style="font-size:15px;font-weight:700;color:#f8fafc;margin-bottom:6px;">{_esc_pre(ep["display_title"])}</div>'
        f'<div style="margin-bottom:8px;">{_render_outcome_badge_py(ep)}</div>'
        f'<div class="instr-line" style="margin-bottom:8px;"><b>Instruction:</b> {_esc_pre(ep["instruction"])}</div>'
        f'{_render_video_tag(ep["videos"].get("tiled_mp4"))}'
        + (
            f'<details style="margin-top:10px;" open><summary style="cursor:pointer;color:var(--cyan);font-size:12px;">▸ Policy Pictures ({len(ep["pictures"])} JPEGs)</summary>'
            f'<div class="thumb-row">{pics_html}</div></details>'
            if pics_html
            else ""
        )
        + "</div>"
        f'<div>{"".join(cells_html)}</div>'
        "</div>"
    )


HTML_SKELETON = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HexaShell × GenieSim Instruction Following (g2op_if_*) — Episode, Demo &amp; Frozen Skill Explorer</title>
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
    line-height: 1.48;
  }
  a { color: #60a5fa; }
  code {
    font-family: var(--mono);
    background: rgba(15, 23, 42, 0.65);
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 12px;
  }
  .topbar {
    position: sticky;
    top: 0;
    z-index: 40;
    background: rgba(11, 15, 23, 0.95);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
    padding: 12px 22px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
  }
  .brand-title { font-size: 17px; font-weight: 800; color: #f8fafc; }
  .brand-sub { font-size: 12px; color: var(--muted); }
  .nav-tabs { display: flex; gap: 6px; flex-wrap: wrap; }
  .tab-btn {
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 7px 12px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
  }
  .tab-btn.active {
    background: var(--blue);
    border-color: var(--blue);
    color: #fff;
  }
  .container { max-width: 1680px; margin: 0 auto; padding: 16px 22px 48px 22px; }
  .filter-bar {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 14px;
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: flex-end;
  }
  .filter-group { display: flex; flex-direction: column; gap: 4px; min-width: 170px; flex: 1; }
  .filter-label { font-size: 11px; font-weight: 700; text-transform: uppercase; color: var(--muted); }
  select, input[type="text"] {
    background: #0f172a;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12.5px;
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
  }
  .btn:hover { border-color: var(--border-hi); }
  .btn-primary { background: #2563eb; border-color: #2563eb; color: #fff; }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 12px;
    margin-bottom: 16px;
  }
  .kpi-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 15px;
  }
  .kpi-title { font-size: 11px; font-weight: 700; color: var(--muted); text-transform: uppercase; }
  .kpi-value { font-size: 22px; font-weight: 800; margin: 4px 0; }
  .kpi-sub { font-size: 12px; color: var(--muted); }
  .section-banner {
    background: linear-gradient(90deg, rgba(16, 185, 129, 0.14), rgba(19, 27, 41, 0.95));
    border: 1px solid #1e3a5f;
    border-left: 4px solid var(--green);
    border-radius: 10px;
    padding: 12px 16px;
    margin: 18px 0 12px 0;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
  }
  .section-banner.test-banner {
    background: linear-gradient(90deg, rgba(168, 85, 247, 0.16), rgba(19, 27, 41, 0.95));
    border-left-color: var(--purple);
  }
  .section-banner h2 { margin: 0 0 4px 0; font-size: 16px; color: #f8fafc; }
  .section-banner p { margin: 0; font-size: 12.5px; color: var(--muted); }
  .jump-pill {
    background: #1e293b;
    color: #e2e8f0;
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 6px 13px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }
  .table-wrap {
    overflow-x: auto;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    margin-bottom: 16px;
  }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }
  th { background: #0f172a; color: #cbd5e1; font-weight: 700; font-size: 11.5px; text-transform: uppercase; }
  .comp-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 16px;
  }
  .comp-card.test-card { border-color: rgba(168, 85, 247, 0.42); }
  .comp-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 12px;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--border);
  }
  .instr-line { margin-top: 5px; color: #e2e8f0; font-size: 13px; }
  .comp-grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 12px; }
  .comp-grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 12px; }
  .demo-grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 12px; }
  .col-box {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 11px;
    display: flex;
    flex-direction: column;
  }
  .col-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; margin-bottom: 6px; }
  .col-title { font-weight: 700; color: #f8fafc; font-size: 13.5px; }
  .muted-meta { font-size: 11px; color: var(--muted); }
  .metrics-strip {
    background: rgba(0, 0, 0, 0.28);
    padding: 6px 9px;
    border-radius: 6px;
    font-size: 11.5px;
    display: flex;
    flex-wrap: wrap;
    gap: 9px;
    align-items: center;
    margin-bottom: 6px;
  }
  .vid-caption { font-size: 11px; color: #a3be8c; margin-bottom: 4px; }
  video {
    width: 100%;
    border-radius: 7px;
    background: #05080f;
    border: 1px solid #1e293b;
  }
  .video-missing {
    padding: 20px;
    background: #090d16;
    border-radius: 6px;
    text-align: center;
    color: var(--muted);
  }
  .col-footer {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 8px;
  }
  .badge {
    display: inline-block;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    white-space: nowrap;
  }
  .b-pass { background: var(--green-bg); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.35); }
  .b-partial { background: var(--amber-bg); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.35); }
  .b-fail { background: var(--red-bg); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.35); }
  .b-train { background: var(--blue-bg); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.35); }
  .b-val { background: var(--amber-bg); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.35); }
  .b-test { background: var(--purple-bg); color: #d8b4fe; border: 1px solid rgba(168, 85, 247, 0.4); }
  .b-skills-on { background: rgba(56, 189, 248, 0.14); color: var(--cyan); border: 1px solid rgba(56, 189, 248, 0.3); }
  .b-skills-off { background: rgba(148, 163, 184, 0.12); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.25); }
  .stage-bar { display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 6px; }
  .stage-chip { font-size: 11px; font-family: var(--mono); padding: 2px 6px; border-radius: 4px; }
  .stage-pass { background: rgba(16, 185, 129, 0.18); color: #6ee7b7; }
  .stage-fail { background: rgba(239, 68, 68, 0.18); color: #fca5a5; }
  .copy-pill {
    cursor: pointer;
    font-family: var(--mono);
    font-size: 11px;
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid var(--border);
    padding: 2px 6px;
    border-radius: 4px;
    color: #93c5fd;
  }
  .skill-drawer { margin-top: 10px; border-top: 1px dashed var(--border); padding-top: 8px; }
  .skill-drawer summary { cursor: pointer; font-weight: 600; font-size: 12px; color: #34d399; }
  .raw-webm-details summary { cursor: pointer; font-size: 11.5px; color: var(--cyan); }
  .webm-grid { margin-top: 6px; display: grid; gap: 6px; }
  .webm-row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  pre.code-block, pre.out-block, pre.err-block {
    font-family: var(--mono);
    font-size: 11.8px;
    line-height: 1.42;
    padding: 10px 12px;
    border-radius: 7px;
    overflow-x: auto;
    white-space: pre-wrap;
    word-break: break-word;
    margin: 6px 0;
  }
  pre.code-block { background: #090d16; border: 1px solid #1e293b; color: #e2e8f0; }
  pre.out-block { background: rgba(15, 23, 42, 0.85); border: 1px solid #26354d; color: #a7f3d0; }
  pre.err-block { background: rgba(69, 10, 10, 0.55); border: 1px solid rgba(239, 68, 68, 0.45); color: #fecaca; }
  .inspector-grid { display: grid; grid-template-columns: minmax(360px, 460px) 1fr; gap: 16px; align-items: start; }
  @media (max-width: 1024px) { .inspector-grid { grid-template-columns: 1fr; } }
  .sticky-video-pane {
    position: sticky;
    top: 74px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
  }
  .cell-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 11px 13px;
    margin-bottom: 10px;
  }
  .cell-card.cell-err { border-left: 3px solid var(--amber); }
  .cell-card.cell-ok { border-left: 3px solid var(--green); }
  .thumb-row { display: grid; grid-template-columns: repeat(auto-fill, minmax(135px, 1fr)); gap: 6px; margin-top: 6px; }
  .thumb-row img {
    width: 100%;
    border-radius: 5px;
    border: 1px solid var(--border);
    cursor: zoom-in;
  }
  .toast {
    display: none;
    position: fixed;
    bottom: 20px;
    right: 20px;
    background: #10b981;
    color: #052e16;
    font-weight: 700;
    padding: 8px 14px;
    border-radius: 8px;
    z-index: 90;
  }
  .modal-backdrop {
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(5, 8, 15, 0.88);
    z-index: 100;
    justify-content: center;
    align-items: center;
    padding: 24px;
  }
  .modal-backdrop img { max-width: 94vw; max-height: 90vh; border-radius: 8px; border: 1px solid var(--border-hi); }
</style>
</head>
<body id="top">

<div class="topbar">
  <div>
    <div class="brand-title">HexaShell × GenieSim Instruction Following (<code>g2op_if_*</code>) Explorer</div>
    <div class="brand-sub">Gemini 4 (<code>google/gemini-4-carbon</code>) · 10 Tasks · 40 Demo MP4s · 80 Rollouts (<code>SPLIT=train</code> &amp; Frozen Held-Out <code>SPLIT=test</code>) · 10 Observable Skills</div>
  </div>
  <div class="nav-tabs">
    <button class="tab-btn active" id="tab-btn-paired" onclick="switchTab('paired')">1. Paired Test &amp; Train Videos</button>
    <button class="tab-btn" id="tab-btn-demos" onclick="switchTab('demos')">2. Training Demos (40 MP4s)</button>
    <button class="tab-btn" id="tab-btn-skills" onclick="switchTab('skills')">3. Frozen Skills &amp; Hashes (10)</button>
    <button class="tab-btn" id="tab-btn-matrix" onclick="switchTab('matrix')">4. Scoreboards &amp; 309 Splits</button>
    <button class="tab-btn" id="tab-btn-inspector" onclick="switchTab('inspector')">5. Python REPL &amp; Frame Debugger</button>
  </div>
</div>

<div class="container">
  <div class="filter-bar">
    <div class="filter-group">
      <label class="filter-label" for="f-task">Filter Task (<code>g2op_if_*</code>)</label>
      <select id="f-task" onchange="applyFilters()"><option value="ALL">All 10 IF Tasks</option></select>
    </div>
    <div class="filter-group">
      <label class="filter-label" for="f-split">Split</label>
      <select id="f-split" onchange="applyFilters()">
        <option value="ALL">All Splits (Held-Out Test + Train)</option>
        <option value="TEST">Held-Out Test Only (seed=1)</option>
        <option value="TRAIN">Training Split Only (seed=100)</option>
      </select>
    </div>
    <div class="filter-group">
      <label class="filter-label" for="f-outcome">Outcome / Skill Effect</label>
      <select id="f-outcome" onchange="applyFilters()">
        <option value="ALL">All Outcomes</option>
        <option value="GAINED">Gained E2E or Stage Progress</option>
        <option value="REGRESSED">Regressed E2E or Stage Progress</option>
        <option value="SOLVED">Solved 100% E2E</option>
        <option value="PARTIAL">Unsolved / Partial</option>
      </select>
    </div>
    <div class="filter-group">
      <label class="filter-label" for="f-search">Search Instruction / Code / ID</label>
      <input type="text" id="f-search" placeholder="e.g. juice, Fanta, Coca-Cola, i=6..." oninput="applyFilters()">
    </div>
    <div style="display:flex;gap:8px;align-items:center;">
      <span class="badge b-skills-on" id="total-ep-badge">__EP_COUNT__ Episodes</span>
      <button class="btn" onclick="resetFilters()">Reset</button>
    </div>
  </div>

  <div class="kpi-grid" id="kpi-container">__PRERENDER_KPIS__</div>

  <div id="view-paired">__PRERENDER_PAIRED__</div>
  <div id="view-demos" style="display:none;">__PRERENDER_DEMOS__</div>
  <div id="view-skills" style="display:none;">__PRERENDER_SKILLS__</div>
  <div id="view-matrix" style="display:none;">__PRERENDER_MATRIX__</div>
  <div id="view-inspector" style="display:none;">__PRERENDER_INSPECTOR__</div>
</div>

<div class="toast" id="copy-toast">Copied!</div>
<div class="modal-backdrop" id="img-modal" onclick="this.style.display='none'"></div>

<script>
const CATALOG = __CATALOG_JSON__;

let currentTab = 'paired';
let selectedCanonicalId = (CATALOG.episodes.find(e => e.sub_task === 'pick_common_sense' && e.split === 'TEST' && e.skills) || CATALOG.episodes[0] || {}).canonical_id || null;
let videoObserver = null;

function esc(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function escJsAttr(s) {
  return esc(
    String(s ?? '')
      .replace(/\\/g, '\\\\')
      .replace(/'/g, "\\'")
      .replace(/\r/g, '\\r')
      .replace(/\n/g, '\\n')
      .replace(/\u2028/g, '\\u2028')
      .replace(/\u2029/g, '\\u2029')
  );
}

function escPre(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

function showToast(msg) {
  const el = document.getElementById('copy-toast');
  el.textContent = msg;
  el.style.display = 'block';
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => { el.style.display = 'none'; }, 2000);
}

function copyText(txt, label) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(txt).then(() => showToast(`Copied ${label || 'text'}`));
  }
}

function openImageModal(src) {
  const modal = document.getElementById('img-modal');
  let img = document.getElementById('img-modal-target');
  if (!img) {
    img = document.createElement('img');
    img.id = 'img-modal-target';
    img.alt = 'Zoomed perception frame';
    modal.appendChild(img);
  }
  img.src = src;
  modal.style.display = 'flex';
}

function jumpToSection(secId) {
  if (currentTab !== 'paired') switchTab('paired');
  setTimeout(() => {
    const el = document.getElementById(secId);
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }, 40);
}

function initVideoPreview(v) {
  if (!v || v.dataset.previewBound === '1') return;
  v.dataset.previewBound = '1';
  v.addEventListener('loadedmetadata', () => {
    if (v.paused && v.currentTime < 0.15 && v.duration > 0.25) {
      v.currentTime = 0.2;
    }
  });
  v.addEventListener('play', () => {
    if (Math.abs(v.currentTime - 0.2) < 0.06) {
      v.currentTime = 0;
    }
  });
}

function attachVideoPreviewHandlers(rootEl) {
  const vids = (rootEl || document).querySelectorAll('video[data-video-path]');
  if (!videoObserver && 'IntersectionObserver' in window) {
    videoObserver = new IntersectionObserver((entries) => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          const v = entry.target;
          if (v.preload === 'none') v.preload = 'metadata';
          videoObserver.unobserve(v);
        }
      });
    }, { rootMargin: '320px 0px' });
  }
  vids.forEach(v => {
    initVideoPreview(v);
    if (videoObserver) videoObserver.observe(v);
  });
}

function syncPlayCard(cardId) {
  const card = document.getElementById(cardId);
  if (!card) return;
  card.querySelectorAll('.col-box > video').forEach(v => {
    v.preload = 'auto';
    v.currentTime = 0;
    v.play().catch(() => {});
  });
}

function switchCardDemoVideo(cardId, relPath) {
  const card = document.getElementById(cardId);
  if (!card) return;
  const v = card.querySelector('video.demo-card-video');
  if (!v) return;
  v.dataset.videoPath = relPath;
  const src = v.querySelector('source');
  if (src) src.src = `${relPath}#t=0.2`;
  v.preload = 'metadata';
  v.load();
}

function outcomeBadge(ep) {
  if (!ep) return '<span class="badge b-skills-off">N/A</span>';
  if (ep.success) return '<span class="badge b-pass">SOLVED 100% (E2E=1)</span>';
  if (ep.progress >= 0.99) return '<span class="badge b-fail">FAILED E2E HOLD (Stage 100%, E2E=0)</span>';
  if (ep.progress > 0) return `<span class="badge b-partial">PARTIAL (${ep.progress_pct.toFixed(1)}%, E2E=0)</span>`;
  return '<span class="badge b-fail">FAILED (0.0%, E2E=0)</span>';
}

function slotMatchesFilter(slot, eNo, eSk) {
  const fTask = document.getElementById('f-task').value;
  const fSplit = document.getElementById('f-split').value;
  const fOutcome = document.getElementById('f-outcome').value;
  const q = document.getElementById('f-search').value.trim().toLowerCase();

  if (fTask !== 'ALL' && slot.sub_task !== fTask) return false;
  if (fSplit !== 'ALL' && slot.split !== fSplit) return false;
  const eps = [eNo, eSk].filter(Boolean);
  if (fOutcome === 'SOLVED' && !eps.some(e => e.success)) return false;
  if (fOutcome === 'PARTIAL' && !eps.some(e => !e.success)) return false;
  if (fOutcome === 'GAINED') {
    if (!eNo || !eSk) return false;
    const gained = (eSk.success && !eNo.success) || (eSk.progress > eNo.progress && !(eNo.success && !eSk.success));
    if (!gained) return false;
  }
  if (fOutcome === 'REGRESSED') {
    if (!eNo || !eSk) return false;
    const reg = (eNo.success && !eSk.success) || (eSk.progress < eNo.progress);
    if (!reg) return false;
  }
  if (q) {
    const hay = [
      slot.task, slot.sub_task, slot.dataset, `i=${slot.iid}`, slot.instruction,
      ...eps.map(e => `${e.canonical_id} ${e.episode_dir} ${(e.cells || []).map(c => `${c.code || ''} ${c.output || ''} ${c.error || ''}`).join(' ')}`)
    ].join(' ').toLowerCase();
    if (!hay.includes(q)) return false;
  }
  return true;
}

function renderMatrixEpisodes() {
  const slotEl = document.getElementById('matrix-episodes-slot');
  if (!slotEl) return;
  const fTask = document.getElementById('f-task').value;
  const fSplit = document.getElementById('f-split').value;
  const fOutcome = document.getElementById('f-outcome').value;
  const q = document.getElementById('f-search').value.trim().toLowerCase();

  const epById = {};
  CATALOG.episodes.forEach(e => { epById[e.canonical_id] = e; });
  const slotByKey = {};
  [...CATALOG.test_slots, ...CATALOG.train_slots].forEach(s => {
    slotByKey[`${s.split}__${s.sub_task}__${s.iid}`] = s;
  });

  const filtered = CATALOG.episodes.filter(ep => {
    if (fTask !== 'ALL' && ep.sub_task !== fTask) return false;
    if (fSplit !== 'ALL' && ep.split !== fSplit) return false;
    if (fOutcome === 'SOLVED' && !ep.success) return false;
    if (fOutcome === 'PARTIAL' && ep.success) return false;
    if (fOutcome === 'GAINED' || fOutcome === 'REGRESSED') {
      const sl = slotByKey[`${ep.split}__${ep.sub_task}__${ep.scene_instance_id}`];
      if (!sl) return false;
      const eNo = epById[sl.noskills_id];
      const eSk = epById[sl.skills_id];
      if (!eNo || !eSk) return false;
      if (fOutcome === 'GAINED') {
        const gained = (eSk.success && !eNo.success) || (eSk.progress > eNo.progress && !(eNo.success && !eSk.success));
        if (!gained) return false;
      } else {
        const reg = (eNo.success && !eSk.success) || (eSk.progress < eNo.progress);
        if (!reg) return false;
      }
    }
    if (q) {
      const cellText = (ep.cells || []).map(c => `${c.code || ''} ${c.output || ''} ${c.error || ''}`).join(' ');
      const hay = `${ep.canonical_id} ${ep.task} ${ep.sub_task} ${ep.dataset} ${ep.episode_dir} i=${ep.scene_instance_id} ${ep.instruction} ${cellText}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const rows = filtered.map(ep => `
    <tr>
      <td><span class="copy-pill" onclick="copyText('${escJsAttr(ep.canonical_id)}', 'ID')">📋 ${esc(ep.canonical_id)}</span>
          <div class="muted-meta"><code>runs/${esc(ep.rel_dir)}</code></div></td>
      <td><code>${esc(ep.task)}</code> · i=<code>${ep.scene_instance_id}</code> · seed=<code>${ep.seed}</code>
          <div class="muted-meta">${esc(ep.instruction)}</div></td>
      <td><span class="badge ${ep.split === 'TEST' ? 'b-test' : 'b-train'}">SPLIT: ${esc(ep.split)}</span></td>
      <td><span class="badge ${ep.skills ? 'b-skills-on' : 'b-skills-off'}">${ep.skills ? 'skills=true' : 'skills=false'}</span></td>
      <td>${outcomeBadge(ep)}</td>
      <td><b>${ep.step}</b>/${ep.step_limit}s · <b>${ep.turns}</b>t</td>
      <td>${ep.seconds.toFixed(1)}s / ${ep.verdict_duration_s.toFixed(1)}s</td>
      <td>${ep.tokens.total.toLocaleString()}</td>
      <td><button class="btn btn-primary" onclick="openInInspector('${escJsAttr(ep.canonical_id)}')">🔍 Debug</button></td>
    </tr>
  `).join('');

  slotEl.innerHTML = `
    <div class="muted-meta" style="margin-bottom:6px;">Showing <b>${filtered.length}</b> of <b>${CATALOG.episodes.length}</b> episodes.</div>
    <div class="table-wrap"><table><thead><tr>
      <th>Canonical ID &amp; Path</th><th>Task &amp; Instruction</th><th>Split</th><th>Skills</th>
      <th>Verdict</th><th>Steps / Turns</th><th>Wall / ADER</th><th>Tokens</th><th>Action</th>
    </tr></thead><tbody>${rows}</tbody></table></div>
  `;
}

function renderInspectorView() {
  const ep = CATALOG.episodes.find(e => e.canonical_id === selectedCanonicalId) || CATALOG.episodes[0];
  if (!ep) return;
  const opts = CATALOG.episodes.map(e => {
    const sel = e.canonical_id === ep.canonical_id ? 'selected' : '';
    const st = e.success ? 'SOLVED 100%' : `E2E=0 (${e.progress_pct}%)`;
    return `<option value="${esc(e.canonical_id)}" ${sel}>[${esc(e.canonical_id)}] — ${esc(e.display_title)} (${st}, ${e.step}s, ${e.turns}t)</option>`;
  }).join('');

  const cellsHtml = ep.cells.map(c => {
    const thumbs = Object.entries(c.frames || {}).map(([cam, rel]) => `
      <div>
        <div class="muted-meta">${esc(cam)} (step ${c.step_after}):</div>
        <img src="${esc(rel)}" loading="lazy" alt="${esc(cam)}" onclick="openImageModal('${escJsAttr(rel)}')">
      </div>
    `).join('');
    return `
      <div class="cell-card ${c.error ? 'cell-err' : 'cell-ok'}">
        <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px;margin-bottom:6px;">
          <div>
            <strong>Cell #${c.cell} (Turn ${c.turn})</strong>
            <span class="badge ${c.step_delta > 0 ? 'b-skills-on' : 'b-skills-off'}">Steps: ${c.step_before} → ${c.step_after} (+${c.step_delta})</span>
            <span class="badge b-skills-off">${c.seconds}s</span>
          </div>
          <span class="copy-pill" onclick="copyText('${escJsAttr(c.cell_ref)}', 'Cell Ref')">📋 ${esc(c.cell_ref)}</span>
        </div>
        ${c.calls && c.calls.length ? `<div class="muted-meta" style="margin-bottom:4px;"><b>Robot calls:</b> <code>${esc(c.calls.join(' → '))}</code></div>` : ''}
        <pre class="code-block">${escPre(c.code)}</pre>
        ${c.output ? `<pre class="out-block">${escPre(c.output)}</pre>` : ''}
        ${c.error ? `<pre class="err-block">${escPre(c.error)}</pre>` : ''}
        ${thumbs ? `<div class="thumb-row">${thumbs}</div>` : ''}
      </div>
    `;
  }).join('');

  const picsHtml = (ep.pictures || []).map(p =>
    `<img src="${esc(p)}" loading="lazy" title="${esc(p)}" onclick="openImageModal('${escJsAttr(p)}')"` + `>`
  ).join('');
  const skMd = CATALOG.skills_markdown[ep.sub_task] || '';

  const pane = document.getElementById('view-inspector');
  pane.innerHTML = `
    <div class="comp-card" style="padding:12px 16px;">
      <div class="filter-label" style="margin-bottom:4px;">Select Rollout Episode to Inspect (${CATALOG.episodes.length} episodes):</div>
      <select style="width:100%;font-family:var(--mono);" onchange="openInInspector(this.value)">${opts}</select>
    </div>
    <div class="inspector-grid">
      <div class="sticky-video-pane">
        <div style="display:flex;justify-content:space-between;gap:8px;margin-bottom:6px;">
          <div>
            <div style="font-size:15px;font-weight:700;color:#f8fafc;">${esc(ep.display_title)}</div>
            <div class="muted-meta">${esc(ep.iter_full)}</div>
          </div>
          ${outcomeBadge(ep)}
        </div>
        <div class="metrics-strip">
          <span><b>Split:</b> ${esc(ep.split)} (seed=${ep.seed})</span>
          <span><b>Skills:</b> ${ep.skills ? 'true' : 'false'}</span>
          <span><b>Steps:</b> ${ep.step}/${ep.step_limit}</span>
          <span><b>Turns:</b> ${ep.turns}</span>
          <span><b>Tokens:</b> ${ep.tokens.total.toLocaleString()}</span>
          <span><b>Wall / ADER:</b> ${ep.seconds.toFixed(1)}s / ${ep.verdict_duration_s.toFixed(1)}s</span>
        </div>
        <div class="instr-line" style="margin-bottom:8px;"><b>Instruction:</b> ${esc(ep.instruction)}</div>
        ${ep.videos.tiled_mp4 ? `<video controls preload="metadata" data-video-path="${esc(ep.videos.tiled_mp4)}"><source src="${esc(ep.videos.tiled_mp4)}#t=0.2" type="video/mp4"></video>` : '<div class="video-missing">No video</div>'}
        ${skMd ? `<details class="skill-drawer"><summary>▸ Task Skill (<code>skills/geniesim/${esc(ep.sub_task)}.md</code>)</summary><pre class="code-block">${escPre(skMd)}</pre></details>` : ''}
        ${picsHtml ? `<details style="margin-top:10px;" open><summary style="cursor:pointer;color:var(--cyan);font-size:12px;">▸ Policy Pictures (${ep.pictures.length} JPEGs — click to zoom)</summary><div class="thumb-row">${picsHtml}</div></details>` : ''}
      </div>
      <div>${cellsHtml || '<div class="cell-card">No REPL cells recorded.</div>'}</div>
    </div>
  `;
  attachVideoPreviewHandlers(pane);
}

function openInInspector(canonicalId) {
  selectedCanonicalId = canonicalId;
  switchTab('inspector');
  renderInspectorView();
}

function applyFilters() {
  const epById = {};
  CATALOG.episodes.forEach(e => { epById[e.canonical_id] = e; });
  const fTask = document.getElementById('f-task').value;
  const fSplit = document.getElementById('f-split').value;
  const q = document.getElementById('f-search').value.trim().toLowerCase();

  // Filter pre-rendered paired cards in place so <video> elements stay intact
  const slotLookup = {};
  [...CATALOG.test_slots, ...CATALOG.train_slots].forEach(s => {
    const prefix = s.split === 'TEST' ? 'test-pair-' : 'train-pair-';
    slotLookup[`${prefix}${s.sub_task}__${s.iid}`] = s;
  });
  document.querySelectorAll('#view-paired .comp-card').forEach(card => {
    const slot = slotLookup[card.id];
    if (!slot) return;
    const eNo = epById[slot.noskills_id];
    const eSk = epById[slot.skills_id];
    card.style.display = slotMatchesFilter(slot, eNo, eSk) ? '' : 'none';
  });
  document.querySelectorAll('#view-paired tr[data-slot-card]').forEach(tr => {
    const card = document.getElementById(tr.dataset.slotCard);
    if (card) tr.style.display = card.style.display;
  });
  const testSec = document.getElementById('section-test-videos');
  const trainSec = document.getElementById('section-train-videos');
  const testTbl = document.getElementById('test-summary-table-wrap');
  const trainTbl = document.getElementById('train-summary-table-wrap');
  if (testSec) testSec.style.display = (fSplit === 'TRAIN') ? 'none' : '';
  if (testTbl) testTbl.style.display = (fSplit === 'TRAIN') ? 'none' : '';
  if (trainSec) trainSec.style.display = (fSplit === 'TEST') ? 'none' : '';
  if (trainTbl) trainTbl.style.display = (fSplit === 'TEST') ? 'none' : '';

  document.querySelectorAll('#view-demos .comp-card, #view-skills .comp-card').forEach(card => {
    const sub = card.dataset.subTask || '';
    let show = (fTask === 'ALL' || sub === fTask);
    if (show && q && !card.textContent.toLowerCase().includes(q)) show = false;
    card.style.display = show ? '' : 'none';
  });

  renderMatrixEpisodes();
}

function resetFilters() {
  document.getElementById('f-task').value = 'ALL';
  document.getElementById('f-split').value = 'ALL';
  document.getElementById('f-outcome').value = 'ALL';
  document.getElementById('f-search').value = '';
  applyFilters();
}

function switchTab(tab) {
  currentTab = tab;
  ['paired', 'demos', 'skills', 'matrix', 'inspector'].forEach(t => {
    const v = document.getElementById(`view-${t}`);
    const b = document.getElementById(`tab-btn-${t}`);
    if (v) v.style.display = (t === tab) ? 'block' : 'none';
    if (b) b.classList.toggle('active', t === tab);
  });
  if (tab === 'matrix') renderMatrixEpisodes();
  if (tab === 'inspector') renderInspectorView();
}

(function init() {
  const taskSel = document.getElementById('f-task');
  CATALOG.tasks.forEach(t => {
    const opt = document.createElement('option');
    opt.value = t.sub_task;
    opt.textContent = `${t.sub_task} (${t.task})`;
    taskSel.appendChild(opt);
  });
  renderMatrixEpisodes();
  attachVideoPreviewHandlers(document);
})();
</script>
</body>
</html>
"""


HTML_PLACEHOLDER_RE = re.compile(
    r"__(?:EP_COUNT|PRERENDER_KPIS|PRERENDER_PAIRED|PRERENDER_DEMOS|PRERENDER_SKILLS|PRERENDER_MATRIX|PRERENDER_INSPECTOR|CATALOG_JSON)__"
)


def render_if_explorer_html(catalog: dict[str, Any]) -> str:
    """Render standalone HTML5 visualizer with embedded RFC-8259 CATALOG JSON and pre-rendered views."""
    catalog_json_safe = (
        json.dumps(catalog, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    replacements = {
        "__EP_COUNT__": str(len(catalog["episodes"])),
        "__PRERENDER_KPIS__": _prerender_kpis_html(catalog),
        "__PRERENDER_PAIRED__": _prerender_paired_html(catalog),
        "__PRERENDER_DEMOS__": _prerender_demos_html(catalog),
        "__PRERENDER_SKILLS__": _prerender_skills_html(catalog),
        "__PRERENDER_MATRIX__": _prerender_matrix_html(catalog),
        "__PRERENDER_INSPECTOR__": _prerender_inspector_html(catalog),
        "__CATALOG_JSON__": catalog_json_safe,
    }
    return HTML_PLACEHOLDER_RE.sub(lambda m: replacements[m.group(0)], HTML_SKELETON)


def write_if_explorer(
    *,
    repo_root: Path | None = None,
    runs_dir: Path | None = None,
    skills_dir: Path | None = None,
    demo_videos_dir: Path | None = None,
    demo_keyframes_dir: Path | None = None,
    freeze_json: Path | None = None,
    output_html: Path | None = None,
    output_catalog: Path | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    """Build and write `if_episodes_catalog.json` and `if_episode_explorer.html` safely."""
    root = (repo_root if repo_root is not None else default_repo_root()).absolute()
    rdir = (runs_dir if runs_dir is not None else root / "runs").absolute()
    out_html = (output_html if output_html is not None else rdir / "if_episode_explorer.html").absolute()
    out_cat = (
        output_catalog if output_catalog is not None else rdir / "if_episodes_catalog.json"
    ).absolute()

    _assert_safe_output_paths(out_html, out_cat, rdir)

    catalog = build_if_catalog(
        repo_root=root,
        runs_dir=rdir,
        skills_dir=skills_dir,
        demo_videos_dir=demo_videos_dir,
        demo_keyframes_dir=demo_keyframes_dir,
        freeze_json=freeze_json,
    )
    html_text = render_if_explorer_html(catalog)

    out_cat.parent.mkdir(parents=True, exist_ok=True)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_cat.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    out_html.write_text(html_text, encoding="utf-8")
    return out_html, out_cat, catalog


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build standalone GenieSim Instruction Following visualizer & catalog under runs/."
    )
    ap.add_argument(
        "--repo-root",
        "--root",
        dest="repo_root",
        type=Path,
        default=None,
        help="Repository root (default: GENIESIM_IF_REPO_ROOT or parent of scripts/).",
    )
    ap.add_argument(
        "--runs-dir",
        "--runs-root",
        dest="runs_dir",
        type=Path,
        default=None,
        help="Runs directory (default: <repo-root>/runs).",
    )
    ap.add_argument(
        "--skills-dir",
        type=Path,
        default=None,
        help="Skills directory (default: <repo-root>/skills/geniesim).",
    )
    ap.add_argument(
        "--demo-videos-dir",
        type=Path,
        default=None,
        help="Demo mosaic MP4 directory (default: <runs-dir>/geniesim_if_demo_videos).",
    )
    ap.add_argument(
        "--demo-keyframes-dir",
        type=Path,
        default=None,
        help="Sanitized demo keyframes directory (default: <runs-dir>/geniesim_if_demo_keyframes).",
    )
    ap.add_argument(
        "--freeze-json",
        type=Path,
        default=None,
        help="Pre-test freeze JSON path (default: <runs-dir>/geniesim_if_manifest_freeze.json).",
    )
    ap.add_argument(
        "--output-html",
        "--out-html",
        dest="output_html",
        type=Path,
        default=None,
        help="Output HTML path (default: <runs-dir>/if_episode_explorer.html).",
    )
    ap.add_argument(
        "--output-catalog",
        "--out-catalog",
        dest="output_catalog",
        type=Path,
        default=None,
        help="Output JSON catalog path (default: <runs-dir>/if_episodes_catalog.json).",
    )
    args = ap.parse_args(argv)

    try:
        out_html, out_cat, catalog = write_if_explorer(
            repo_root=args.repo_root,
            runs_dir=args.runs_dir,
            skills_dir=args.skills_dir,
            demo_videos_dir=args.demo_videos_dir,
            demo_keyframes_dir=args.demo_keyframes_dir,
            freeze_json=args.freeze_json,
            output_html=args.output_html,
            output_catalog=args.output_catalog,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    print(
        f"OK: built IF visualizer with {len(catalog['episodes'])} rollout episodes, "
        f"{len(catalog['demo_videos'])} demo MP4s, and {len(catalog['skills'])} skills -> "
        f"{out_html} ({out_html.stat().st_size:,} bytes) & {out_cat} ({out_cat.stat().st_size:,} bytes)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
