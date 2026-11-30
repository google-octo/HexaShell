#!/usr/bin/env python3
"""Automated skill builder ("Analysis Agent") for AgiBot GenieSim 3.5 / 3.6 manipulation tasks.

Training/Validation Isolation Rule:
- Strictly verifies that every rollout directory in --runs-dir belongs to the 'train' or 'val' split
  (via protocol.assert_split_allowed). Aborts immediately if a 'test' instance is encountered.
- Never reads or includes simulator-internal prim IDs (e.g. geniesim_2025_*).
- Validates every generated skill file with scripts/lint_skills.py and writes skills/geniesim/manifest.json.

Usage:
    python scripts/build_geniesim_skills.py \
        --runs-dir runs/geniesim_phase2_noskills \
        --demo-dir runs/geniesim_demo_keyframes \
        --out-dir skills/geniesim
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hexashell.benches.geniesim import protocol as P
from hexashell.runtime.episode import Settings
from hexashell.runtime.llm import AnthropicGateway, Gateway
from scripts.lint_skills import compute_manifest, lint_file

EXEMPLAR_FILES = [
    ROOT / "skills" / "robotwin" / "lift_pot.md",
    ROOT / "skills" / "robotwin" / "place_cans_plasticbox.md",
    ROOT / "skills" / "robotwin" / "open_microwave.md",
    ROOT / "skills" / "robotwin" / "place_can_basket.md",
]

SYSTEM_PROMPT = """You are the HexaShell Skill Synthesis Agent for the AgiBot G2 (G2_omnipicker) robot on GenieSim 3.5 / 3.6.
Your job is to write a concise, empirically grounded Markdown skill note (`skills/geniesim/<sub_task>.md`) from:
1. Training rollout digests (`skills=false` or prior skill revision on the training split ONLY).
2. Quantitative G2 demonstration keyframes extracted from the public `GenieSim3.0-Dataset/task_suite/manipulation` training set.

Strict formatting and structural rules (enforced by an automated linter):
1. Line 1 MUST be `# <sub_task_name>`.
2. The file MUST contain these exact 5 `##` section headings in this exact order:
   - `## Judging`
   - `## Flow`
   - `## Verified parameters`
   - `## Common failures and fixes`
   - `## Typical step costs`
3. Total length MUST be <= 42 lines, and every single line MUST be <= 98 characters wide.
4. ZERO fenced code blocks (no ``` anywhere). Write inline calls with single backticks (e.g. `robot.measure(...)`, `robot.goto(...)`).
5. Every section from `## Flow` through `## Typical step costs` MUST include at least one empirical provenance citation in parentheses matching `(N eps)`, `(N demos)`, or `(untested)` (for example: `(5 eps)`, `(20 demos)`, `(untested)`).
6. NEVER include simulator-internal USD prim names such as `geniesim_2025_...` or `benchmark_...`. Describe objects by their visual appearance and natural language instructions.
7. All coordinates are in AgiBot G2 `base_link` (`+x` forward, `+y` left, `+z` up; `pitch=90` straight down, `pitch=0, yaw=0` straight forward).
Return ONLY the raw markdown content of the skill file (no surrounding ```markdown fence).
"""


def collect_rollout_digests(
    runs_dirs: Path | list[Path],
    sub_task: str,
    *,
    allow_val: bool = False,
) -> list[dict[str, Any]]:
    dir_list = [runs_dirs] if isinstance(runs_dirs, Path) else list(runs_dirs)
    digests: list[dict[str, Any]] = []
    seen_episodes: set[str] = set()
    for runs_dir in dir_list:
        if not runs_dir.exists():
            continue
        for ep_dir in sorted(runs_dir.iterdir()):
            if ep_dir.name in seen_episodes:
                continue
            res_file = ep_dir / "result.json"
            if not (ep_dir.is_dir() and res_file.exists()):
                continue
            res = json.loads(res_file.read_text(encoding="utf-8"))
            ep_sub = str(res.get("sub_task_name") or res.get("task") or "")
            _, meta = P.resolve_task(ep_sub)
            if meta["sub_task"] != sub_task:
                continue
            iid = int(res.get("scene_instance_id", 0))
            # Enforce strict Train/Val split guardrail (aborts if any Test instance is present)
            P.assert_split_allowed("train", meta["sub_task"], iid, allow_val_in_train=allow_val)
            seen_episodes.add(ep_dir.name)

            cells_file = ep_dir / "cells.jsonl"
            cell_summaries = []
            if cells_file.exists():
                for line in cells_file.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    c = json.loads(line)
                    out = (c.get("output") or "").strip()
                    if len(out) > 450:
                        out = out[:250] + " ... " + out[-180:]
                    cell_summaries.append({
                        "cell": c.get("cell"),
                        "step_before": c.get("step_before"),
                        "step_after": c.get("step_after"),
                        "calls": [call.get("name") for call in (c.get("calls") or [])],
                        "output": out,
                        "error": c.get("error"),
                    })
            verdict = res.get("verdict") or {}
            digests.append({
                "episode_dir": ep_dir.name,
                "scene_instance_id": iid,
                "split": res.get("split"),
                "instruction": res.get("instruction"),
                "success": res.get("success"),
                "progress": res.get("progress"),
                "step_scores": verdict.get("step_scores"),
                "step": res.get("step"),
                "step_limit": res.get("step_limit"),
                "end": res.get("end"),
                "turns": res.get("turns"),
                "cells": cell_summaries,
            })
    return digests


def load_demo_summary(demo_dir: Path, dataset_name: str) -> dict[str, Any]:
    path = demo_dir / f"{dataset_name}_keyframes.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    # Keep compact stats + first 3 episode traces for prompt conciseness
    return {
        "dataset": data.get("dataset"),
        "demos_analyzed": data.get("demos_analyzed"),
        "frames_median": data.get("frames_median"),
        "frames_range": data.get("frames_range"),
        "left_grasp_tcp_stats": data.get("left_grasp_tcp_stats"),
        "left_grasp_angles_stats": data.get("left_grasp_angles_stats"),
        "right_grasp_tcp_stats": data.get("right_grasp_tcp_stats"),
        "right_grasp_angles_stats": data.get("right_grasp_angles_stats"),
        "sample_episodes": (data.get("episodes") or [])[:3],
    }


def make_gateway(settings: Settings):
    max_tokens = settings.max_tokens or 16384
    if settings.api == "anthropic":
        return AnthropicGateway(
            settings.api_base,
            settings.api_key(),
            settings.model,
            reasoning_effort=settings.reasoning_effort,
            max_tokens=max_tokens,
            request_timeout_s=settings.request_timeout_s,
            stream=settings.stream,
        )
    settings.api_key()
    return Gateway(
        settings.api_base,
        settings.api_key,
        settings.model,
        reasoning_effort=settings.reasoning_effort,
        max_tokens=max_tokens,
        request_timeout_s=settings.request_timeout_s,
        stream=settings.stream,
    )


def strip_fences(text: str) -> str:
    lines = text.strip().splitlines()
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip() + "\n"


def wrap_long_lines(text: str, max_chars: int = 96) -> str:
    """Wrap any line > max_chars at word boundaries while preserving list indentation."""
    out: list[str] = []
    for line in text.splitlines():
        if len(line) <= max_chars or line.startswith("#"):
            out.append(line)
            continue
        indent = "  "
        if line.startswith("   "):
            indent = "   "
        words = line.split(" ")
        cur = words[0]
        for w in words[1:]:
            if len(cur) + 1 + len(w) <= max_chars:
                cur += " " + w
            else:
                out.append(cur)
                cur = indent + w
        out.append(cur)
    return "\n".join(out) + "\n"


def synthesize_skill(
    gateway,
    canon_task: str,
    meta: dict[str, Any],
    rollouts: list[dict[str, Any]],
    demo_summary: dict[str, Any],
    existing_skill: str | None = None,
) -> str:
    sub_task = meta["sub_task"]
    exemplars = "\n\n---\n\n".join(
        f"Exemplar ({p.parent.name}/{p.name}):\n{p.read_text(encoding='utf-8').strip()}"
        for p in EXEMPLAR_FILES
        if p.exists()
    )
    user_prompt = (
        f"Write the skill file for GenieSim manipulation task `{sub_task}` (CLI config `{canon_task}`).\n\n"
        f"Task metadata:\n"
        f"- sub_task: {sub_task}\n"
        f"- problems.json StepOut budgets: {meta['problems_step_out']}\n"
        f"- instructions.json StepOut budgets: {meta['instructions_step_out']}\n"
        f"- total step_limit: {meta['step_limit']} steps (30 Hz)\n\n"
        f"Style exemplars from existing HexaShell benchmarks:\n{exemplars}\n\n"
        f"Quantitative G2 demonstration keyframes from GenieSim3.0-Dataset ({meta['dataset']}):\n"
        f"{json.dumps(demo_summary, indent=2)}\n\n"
        f"Training rollout digests ({len(rollouts)} episodes):\n"
        f"{json.dumps(rollouts, indent=2)}\n"
    )
    if existing_skill:
        user_prompt += f"\nPrevious draft of `{sub_task}.md` to refine:\n{existing_skill}\n"

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    candidate = ""
    for attempt in range(5):
        reply = gateway.ask(messages, tools=[], deadline=time.monotonic() + 300.0)
        candidate = wrap_long_lines(strip_fences(reply.text))
        tmp_path = ROOT / "skills" / "geniesim" / f".tmp_{sub_task}.md"
        tmp_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path.write_text(candidate, encoding="utf-8")
        errs = lint_file(tmp_path)
        tmp_path.unlink(missing_ok=True)
        if not errs:
            return candidate
        line_count = len(candidate.splitlines())
        messages.append({"role": "assistant", "content": reply.text})
        messages.append({
            "role": "user",
            "content": (
                f"The linter reported these errors on your output (which had {line_count} lines after line-wrapping):\n"
                + "\n".join(f"- {e}" for e in errs)
                + "\nFix every error and return ONLY the corrected markdown file (<= 40 lines, <= 95 chars/line, exact 5 required ## headings)."
            ),
        })
    return candidate


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Synthesize and lint GenieSim manipulation skills from training data.")
    ap.add_argument(
        "--runs-dir",
        default="runs/geniesim_phase2_gemini4_v2,runs/geniesim_left_arm_v2",
        help="Comma-separated training rollout directories",
    )
    ap.add_argument("--val-runs-dir", default="", help="Optional validation rollout dir for Phase 3 revision")
    ap.add_argument("--demo-dir", default="runs/geniesim_demo_keyframes")
    ap.add_argument("--out-dir", default="skills/geniesim")
    ap.add_argument("--tasks", default="", help="Comma-separated sub_task names (default: all 10 manip tasks)")
    ap.add_argument("--config", default=None, help="Optional deploy.yml or JSON config")
    args = ap.parse_args(argv)

    cfg: dict[str, Any] = {}
    if args.config and Path(args.config).exists():
        raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
        cfg = dict(raw.get("hexashell") or raw)
    else:
        for candidate in (ROOT / "config" / "geniesim_vertex.yml", ROOT / "deploy.yml", ROOT / "config" / "benches.yml"):
            if candidate.exists():
                raw = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
                cfg = dict(raw.get("hexashell") or raw)
                break

    settings = Settings.from_config(cfg)
    gateway = make_gateway(settings)

    runs_dirs = [Path(p.strip()) for p in args.runs_dir.split(",") if p.strip()]
    val_dirs = [Path(p.strip()) for p in args.val_runs_dir.split(",") if p.strip()]
    demo_dir = Path(args.demo_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wanted = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks.strip() else list(P.TASKS)
    all_errors: list[str] = []

    for task_key in wanted:
        canon_task, meta = P.resolve_task(task_key)
        sub_task = meta["sub_task"]
        rollouts = collect_rollout_digests(runs_dirs, sub_task, allow_val=False)
        if val_dirs:
            rollouts.extend(collect_rollout_digests(val_dirs, sub_task, allow_val=True))
        demo_summary = load_demo_summary(demo_dir, meta["dataset"])
        out_path = out_dir / f"{sub_task}.md"
        existing = out_path.read_text(encoding="utf-8") if out_path.exists() and val_dirs else None
        print(
            f"[build_geniesim_skills] synthesizing {out_path} "
            f"(rollouts={len(rollouts)}, demos={demo_summary.get('demos_analyzed', 0)})..."
        )
        content = synthesize_skill(gateway, canon_task, meta, rollouts, demo_summary, existing_skill=existing)
        out_path.write_text(content, encoding="utf-8")
        errs = lint_file(out_path)
        if errs:
            all_errors.extend(errs)
            for e in errs:
                print(f"  LINT WARN: {e}", file=sys.stderr)
        else:
            print(f"  OK: {out_path} ({len(content.splitlines())} lines)")

    manifest = compute_manifest(out_dir)
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[build_geniesim_skills] wrote {manifest_path} ({len(manifest['files'])} files)")
    return 1 if all_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
