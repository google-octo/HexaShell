"""Tier 5: 30 hermetic white-box adversarial & regression tests across IF protocol, server, session, auditor, runner, visualizer, report verifier & E2E helpers."""

from __future__ import annotations

import ast
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

import helpers as H
from hexashell.runtime import episode, records


def _load_real_geniesim(request: pytest.FixtureRequest) -> tuple[Any, Any, Any]:
    request.addfinalizer(H.configure_sys_path)
    return H.load_geniesim_modules(H.REAL_REPO_ROOT)


def _load_real_script_module(
    request: pytest.FixtureRequest,
    mod_name: str,
    rel_script: str,
) -> Any:
    real_p, _, _ = _load_real_geniesim(request)
    script_path = H.REAL_REPO_ROOT / rel_script
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    request.addfinalizer(lambda: sys.modules.pop(mod_name, None))
    spec.loader.exec_module(mod)
    if hasattr(mod, "P"):
        mod.P = real_p
    return mod


def _build_skill_with_bullet(sub_task: str, bullet: str) -> str:
    return (
        f"# {sub_task}\n\n"
        "## Judging\n"
        "- Follow the active arm in `robot.task.instruction` and lift target cleanly.\n\n"
        "## Flow\n"
        "1. Parse `arm` (`left` vs `right`) from `robot.task.instruction`, call `robot.find` and\n"
        "   `robot.measure` for `.center`, `.top`, `.on_z`, `.size`, `.grip_yaw` (2 eps, 24 demos).\n"
        f"2. {bullet} (2 eps, 24 demos).\n\n"
        "## Verified parameters\n"
        "- Lift `by=(0, 0, 0.22)` and verify `.holding` plus `robot.look('head')` (2 eps, 24 demos).\n\n"
        "## Common failures and fixes\n"
        "- Check `dr.ok` on `dry_run=True` before moving (2 eps, 24 demos).\n\n"
        "## Typical step costs\n"
        "- Completes in `120` steps across `2` turns (2 eps, 24 demos).\n"
    )


def _materialize_mini_if_repo(root: Path, real_p: Any) -> Path:
    runs = root / "runs"
    skills = root / "skills" / "geniesim"
    demo_vids = runs / "geniesim_if_demo_videos"
    demo_kfs = runs / "geniesim_if_demo_keyframes"
    skills.mkdir(parents=True, exist_ok=True)
    demo_vids.mkdir(parents=True, exist_ok=True)
    demo_kfs.mkdir(parents=True, exist_ok=True)

    (runs / "episode_explorer.html").write_text("MANIP_SENTINEL_HTML\n", encoding="utf-8")
    (runs / "episodes_catalog.json").write_text('{"manip_sentinel": true}\n', encoding="utf-8")

    lint_mod = H.load_lint_skills_module()
    for manip_md in H.CANONICAL_MANIP_MANIFEST_FILES:
        shutil.copy2(H.REAL_REPO_ROOT / "skills" / "geniesim" / manip_md, skills / manip_md)

    if_skill_shas: dict[str, str] = {}
    skill_bodies: dict[str, str] = {}
    demo_index: dict[str, dict[str, Any]] = {}
    mp4_stub = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"

    for t_idx, task_key in enumerate(real_p.IF_TASKS):
        meta = real_p.TASKS[task_key]
        sub = str(meta["sub_task"])
        ds = str(meta["dataset"])
        md_txt = _build_skill_with_bullet(sub, "Align wrist over `.center` before closing")
        sk_file = skills / f"{sub}.md"
        sk_file.write_text(md_txt, encoding="utf-8")
        skill_bodies[sub] = md_txt
        if_skill_shas[f"{sub}.md"] = hashlib.sha256(sk_file.read_bytes()).hexdigest()

        ds_dir = demo_vids / ds
        ds_dir.mkdir(parents=True, exist_ok=True)
        rels: list[str] = []
        for d_i in range(3):
            dm_p = ds_dir / f"episode_{d_i:06d}_mosaic.mp4"
            dm_p.write_bytes(mp4_stub + bytes([t_idx, d_i]))
            rels.append(f"geniesim_if_demo_videos/{ds}/{dm_p.name}")
        kf_entry = {
            "task": task_key,
            "sub_task": sub,
            "dataset": ds,
            "demos_analyzed": 24,
            "frames_median": 120,
            "frames_range": [100, 140],
            "duration_s_range": [3.3, 4.7],
            "active_arm_counts": {"left": 12, "right": 12, "both": 0},
            "sample_demo_videos": rels,
        }
        demo_index[ds] = kf_entry
        (demo_kfs / f"{ds}_keyframes.json").write_text(
            json.dumps({**kf_entry, "episodes": [{"episode_index": 0, "frames": 120, "duration_s": 4.0}]}),
            encoding="utf-8",
        )

    (demo_kfs / "index.json").write_text(json.dumps(demo_index), encoding="utf-8")
    manifest = lint_mod.compute_manifest(skills)
    manifest_p = skills / "manifest.json"
    manifest_p.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest_sha = hashlib.sha256(manifest_p.read_bytes()).hexdigest()

    freeze_payload = {
        "frozen_at_utc": "2026-11-19T00:10:16Z",
        "manifest_path": "skills/geniesim/manifest.json",
        "manifest_sha256": manifest_sha,
        "if_skill_sha256": if_skill_shas,
        "local_test_runs_before_freeze": [],
        "vm_test_runs_before_freeze": [],
    }
    (runs / "geniesim_if_manifest_freeze.json").write_text(
        json.dumps(freeze_payload, indent=2) + "\n", encoding="utf-8"
    )

    pass_specs = (
        ("geniesim_if_train_noskills", "train", False, 100, "20261118T2100"),
        ("geniesim_if_train_skills", "train", True, 100, "20261118T2300"),
        ("geniesim_if_test_noskills", "test", False, 1, "20261119T0110"),
        ("geniesim_if_test_skills", "test", True, 1, "20261119T0159"),
    )
    for dir_name, sp_name, sk_on, seed_num, ts_prefix in pass_specs:
        pdir = runs / dir_name
        pdir.mkdir(parents=True, exist_ok=True)
        seq = 0
        for task_key in real_p.IF_TASKS:
            sub = str(real_p.TASKS[task_key]["sub_task"])
            for slot_idx, iid in enumerate(real_p.IF_STRATIFIED_EVAL_INSTANCES[sp_name][task_key]):
                ep_dir = pdir / f"{sub}_i{iid}_s{seed_num}-{ts_prefix}{seq:02d}"
                (ep_dir / "pictures").mkdir(parents=True, exist_ok=True)
                (ep_dir / "frames").mkdir(parents=True, exist_ok=True)
                for cam_i, cam in enumerate(("head", "left_wrist", "right_wrist"), start=1):
                    (ep_dir / "pictures" / f"00{cam_i}_start_{cam}.jpg").write_bytes(b"\xff\xd8\xff\xd9")
                    (ep_dir / "frames" / f"cell001_{cam}.jpg").write_bytes(b"\xff\xd8\xff\xd9")
                solved = True if sk_on else (slot_idx == 0)
                prog = 1.0 if solved else 0.5
                steps_val = 110 if sk_on else 150
                turns_val = 2 if sk_on else 4
                inst_txt = f"Use active arm for {sub} on instance {iid}"
                res_obj = {
                    "bench": "geniesim",
                    "task": task_key,
                    "sub_task_name": sub,
                    "scene_instance_id": iid,
                    "seed": seed_num,
                    "split": sp_name,
                    "instruction": inst_txt,
                    "success": solved,
                    "progress": prog,
                    "step": steps_val,
                    "step_limit": 1200,
                    "verdict": {
                        "code": 0,
                        "msg": "",
                        "e2e": 1.0 if solved else 0.0,
                        "progress": prog,
                        "step_scores": {"Follow": 1.0, "PickUpOnGripper": 1.0 if solved else 0.0},
                        "steps_list": [
                            {"step": 0, "name": "Follow", "score": 1.0},
                            {"step": 1, "name": "PickUpOnGripper", "score": 1.0 if solved else 0.0},
                        ],
                        "duration": 45.0 if sk_on else 65.0,
                    },
                    "end": "episode_over",
                    "turns": turns_val,
                    "cells": 1,
                    "seconds": 48.0 if sk_on else 68.0,
                    "gateway_lost_s": 0.0,
                    "tokens": {
                        "prompt": 9000 if sk_on else 16000,
                        "completion": 400 if sk_on else 600,
                        "cached": 3000,
                        "reasoning": 50,
                    },
                    "settings": {
                        "model": "google/gemini-4-carbon",
                        "skills": sk_on,
                        "images_bytes_max": 180000,
                        "images_max": 6,
                        "images_low": 4,
                        "jpeg_quality": 65,
                    },
                    "card": {
                        "task": task_key,
                        "sub_task": sub,
                        "scene_instance_id": iid,
                        "split": sp_name,
                        "skill": sk_on,
                    },
                }
                (ep_dir / "result.json").write_text(json.dumps(res_obj), encoding="utf-8")
                (ep_dir / "rollout_tiled.mp4").write_bytes(mp4_stub + bytes([seq]))
                (ep_dir / "transcript.json").write_text("[]\n", encoding="utf-8")
                (ep_dir / "events.jsonl").write_text('{"kind": "start"}\n', encoding="utf-8")
                (ep_dir / "states.jsonl").write_text('{"seq": 0, "step": 0}\n', encoding="utf-8")
                card_txt = f"System\n\n# Task card\n\nInstruction: {inst_txt!r}"
                if sk_on:
                    card_txt += f"\n\n## Notes for this task\n\n{skill_bodies[sub].strip()}"
                card_txt += "\n\nYou have up to 60 replies and 90 minutes for this episode.\n"
                (ep_dir / "prompt.md").write_text(card_txt, encoding="utf-8")
                cell_line = {
                    "cell": 1,
                    "turn": 1,
                    "step_before": 0,
                    "step_after": steps_val,
                    "seconds": 2.0,
                    "code": f"robot.find('head', '{sub}')",
                    "output": "measured_ok",
                    "error": None,
                    "calls": [{"name": "find", "args": "'head'"}],
                }
                (ep_dir / "cells.jsonl").write_text(json.dumps(cell_line) + "\n", encoding="utf-8")
                seq += 1
    return root


def _clone_mini_if(src_root: Path, dst_root: Path) -> Path:
    (dst_root / "runs").mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_root / "skills", dst_root / "skills", symlinks=True)
    for top_f in ("episode_explorer.html", "episodes_catalog.json", "geniesim_if_manifest_freeze.json"):
        shutil.copy2(src_root / "runs" / top_f, dst_root / "runs" / top_f)
    for ro_dir in ("geniesim_if_demo_videos", "geniesim_if_demo_keyframes"):
        (dst_root / "runs" / ro_dir).symlink_to(src_root / "runs" / ro_dir)
    for pass_name in (
        "geniesim_if_train_noskills",
        "geniesim_if_train_skills",
        "geniesim_if_test_noskills",
        "geniesim_if_test_skills",
    ):
        src_pass = src_root / "runs" / pass_name
        dst_pass = dst_root / "runs" / pass_name
        dst_pass.mkdir(parents=True, exist_ok=True)
        for ep_src in src_pass.iterdir():
            ep_dst = dst_pass / ep_src.name
            ep_dst.mkdir(parents=True, exist_ok=True)
            for item in ep_src.iterdir():
                if item.name in ("result.json", "cells.jsonl"):
                    shutil.copy2(item, ep_dst / item.name)
                else:
                    (ep_dst / item.name).symlink_to(item)
    return dst_root


def _render_full_7table_report(gt: dict[str, Any], real_p: Any) -> str:
    aggs = gt["aggregates"]
    per_task = gt["per_task"]
    pairs = gt["pairs"]
    skills_inv = gt["skills_inventory"]
    m_sha = gt["manifest_sha256"]
    f_sha = gt["freeze_sha256"]
    frz_utc = gt["frozen_at_utc"]

    te_no, te_sk, te_dl = aggs[("test", "noskills")], aggs[("test", "skills")], aggs[("test", "delta")]
    tr_no, tr_sk, tr_dl = aggs[("train", "noskills")], aggs[("train", "skills")], aggs[("train", "delta")]
    cb_no, cb_sk, cb_dl = aggs[("combined", "noskills")], aggs[("combined", "skills")], aggs[("combined", "delta")]

    lines: list[str] = [
        "# HexaShell × GenieSim Instruction Following (`g2op_if_*`) Benchmark Report",
        "",
        "> [!IMPORTANT]",
        f"> - **Strict Cryptographic Freeze:** Locked `skills/geniesim/manifest.json` (`SHA-256: {m_sha}`) at **`{frz_utc}`** (`runs/geniesim_if_manifest_freeze.json`, `SHA-256: {f_sha}`).",
        f"> - **Primary Held-Out Test Split Results (`SPLIT=test`, `seed=1`, `{te_no['episodes']}` Paired Episodes Across All 10 Tasks):** Enabling frozen skills lifted E2E solve rate from `{te_no['solved']}/{te_no['episodes']}` (`{te_no['solve_rate_pct']:.1f}%`) to `{te_sk['solved']}/{te_sk['episodes']}` (`{te_sk['solve_rate_pct']:.1f}%`, `{te_dl['solve_rate_delta_pp']:+.1f} pp`).",
        f"> - **Training Split & Combined Results:** On `SPLIT=train` (`seed=100`), skills lifted E2E solve rate from `{tr_no['solved']}/{tr_no['episodes']}` (`{tr_no['solve_rate_pct']:.1f}%`) to `{tr_sk['solved']}/{tr_sk['episodes']}` (`{tr_sk['solve_rate_pct']:.1f}%`, `{tr_dl['solve_rate_delta_pp']:+.1f} pp`). Across all `{cb_no['episodes']}` paired episodes (`{cb_no['episodes'] * 2}` total rollouts), E2E solve rate rose from `{cb_no['solved']}/{cb_no['episodes']}` (`{cb_no['solve_rate_pct']:.1f}%`) to `{cb_sk['solved']}/{cb_sk['episodes']}` (`{cb_sk['solve_rate_pct']:.1f}%`, `{cb_dl['solve_rate_delta_pp']:+.1f} pp`).",
        "",
        "## 1. Benchmark Protocol & Prior Manipulation Context",
        "",
        "### 1.1 Background (`g2op_manip`)",
        "",
        "In our prior Manipulation evaluation (`g2op_manip`), `google/gemini-4-carbon` lifted training solve rate from `36.4%` to `63.6%` (`+27.3 pp`).",
        "",
        "### 1.2 Canonical 10-Task Disjoint Stratified Split Table",
        "",
        "| Task | Eval Scene | Sub-Task | Dataset Folder | Total Instances | Train Split Count | Val Split Count | Held-Out Test Count | Train Pass IDs | Held-Out Test Pass IDs |",
        "|---|---|---|---|---:|---:|---:|---:|---|---|",
    ]
    for t_key in real_p.IF_TASKS:
        meta = real_p.TASKS[t_key]
        tr_ids = ", ".join(str(x) for x in real_p.IF_STRATIFIED_EVAL_INSTANCES["train"][t_key])
        te_ids = ", ".join(str(x) for x in real_p.IF_STRATIFIED_EVAL_INSTANCES["test"][t_key])
        lines.append(
            f"| `{t_key}` | `{meta['eval_task']}` | `{meta['sub_task']}` | `{meta['dataset']}` | "
            f"{meta['num_instances']} | {len(real_p.allowed_instances(t_key, 'train'))} | "
            f"{len(real_p.allowed_instances(t_key, 'val'))} | {len(real_p.allowed_instances(t_key, 'test'))} | "
            f"`{tr_ids}` | `{te_ids}` |"
        )
    lines.append(
        "| **Total (10 Tasks)** | **2 Scenes** | **10 Sub-Tasks** | **5,000 Demos** | **309** | **75** | **75** | **159** | **20 episodes** | **20 episodes** |"
    )

    cols = [
        ("Held-Out Test Without Skills (split=test, skills=false)", ("test", "noskills")),
        ("Held-Out Test With Locked Skills (split=test, skills=true)", ("test", "skills")),
        ("Held-Out Test Skill Delta", ("test", "delta")),
        ("Training Split Without Skills (split=train, skills=false)", ("train", "noskills")),
        ("Training Split With Skills (split=train, skills=true)", ("train", "skills")),
        ("Training Split Skill Delta", ("train", "delta")),
        ("Combined All Splits (40 episodes, skills=false)", ("combined", "noskills")),
        ("Combined All Splits (40 episodes, skills=true)", ("combined", "skills")),
        ("Combined Skill Delta", ("combined", "delta")),
    ]
    lines.extend(
        [
            "",
            "## 2. Quantitative Results",
            "",
            "### 2.1 Aggregate Performance Summary",
            "",
            "| Metric | " + " | ".join(c[0] for c in cols) + " |",
            "|---|" + "|".join("---:" for _ in cols) + "|",
            "| Run Directory | `geniesim_if_test_noskills` | `geniesim_if_test_skills` | `—` | `geniesim_if_train_noskills` | `geniesim_if_train_skills` | `—` | `geniesim_if_*_noskills` | `geniesim_if_*_skills` | `—` |",
        ]
    )
    for row_lbl, fmt_fn in (
        ("Episodes Evaluated", lambda cd, e: f"{e['episodes']}"),
        (
            "E2E Solve Rate",
            lambda cd, e: f"{e['solved_delta']:+d}/{e['episodes']} ({e['solve_rate_delta_pp']:+.1f} pp)"
            if cd == "delta"
            else f"{e['solved']}/{e['episodes']} ({e['solve_rate_pct']:.1f}%)",
        ),
        (
            "Mean Stage Progress",
            lambda cd, e: f"{e['stage_progress_delta_pp']:+.2f} pp"
            if cd == "delta"
            else f"{e['stage_progress_pct']:.2f}%",
        ),
        (
            "Mean Steps",
            lambda cd, e: f"{e['mean_steps_delta']:+.2f}" if cd == "delta" else f"{e['mean_steps']:.2f}",
        ),
        (
            "Mean Turns",
            lambda cd, e: f"{e['mean_turns_delta']:+.2f}" if cd == "delta" else f"{e['mean_turns']:.2f}",
        ),
        (
            "Mean Wall Time result.seconds (s)",
            lambda cd, e: f"{e['mean_wall_seconds_delta']:+.2f}"
            if cd == "delta"
            else f"{e['mean_wall_seconds']:.2f}",
        ),
        (
            "Mean ADER Duration verdict.duration (s)",
            lambda cd, e: f"{e['mean_verdict_duration_delta']:+.2f}"
            if cd == "delta"
            else f"{e['mean_verdict_duration']:.2f}",
        ),
        (
            "Total Tokens",
            lambda cd, e: f"{e['total_tokens_delta']:+d}" if cd == "delta" else f"{e['total_tokens']:,}",
        ),
    ):
        lines.append(f"| {row_lbl} | " + " | ".join(fmt_fn(sp_cd[1], aggs[sp_cd]) for _, sp_cd in cols) + " |")

    for sp_name, sec_num, iid_hdr in (
        ("test", "2.2", "Test Instance IDs"),
        ("train", "2.3", "Train Instance IDs"),
    ):
        lines.extend(
            [
                "",
                f"### {sec_num} Per-Task Performance (split={sp_name})",
                "",
                f"| Task | Split | {iid_hdr} | Without Skills (skills=false) E2E Solve Rate | With Skills (skills=true) E2E Solve Rate | E2E Gain (pp) | Without Skills (skills=false) Stage Progress | With Skills (skills=true) Stage Progress | Without Skills (skills=false) Mean Steps | With Skills (skills=true) Mean Steps | Without Skills (skills=false) Mean Turns | With Skills (skills=true) Mean Turns |",
                "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for t_key in real_p.IF_TASKS:
            rec = per_task[sp_name][t_key]
            no, sk, dl = rec["noskills"], rec["skills"], rec["delta"]
            iids_txt = ", ".join(str(x) for x in rec["iids"])
            lines.append(
                f"| `{t_key}` | `{sp_name}` | `{iids_txt}` | {no['solved']}/{no['episodes']} ({no['solve_rate_pct']:.1f}%) "
                f"| {sk['solved']}/{sk['episodes']} ({sk['solve_rate_pct']:.1f}%) | {dl['solve_rate_delta_pp']:+.1f} pp "
                f"| {no['stage_progress_pct']:.2f}% | {sk['stage_progress_pct']:.2f}% "
                f"| {no['mean_steps']:.2f} | {sk['mean_steps']:.2f} | {no['mean_turns']:.2f} | {sk['mean_turns']:.2f} |"
            )
        a_no, a_sk, a_dl = (
            aggs[(sp_name, "noskills")],
            aggs[(sp_name, "skills")],
            aggs[(sp_name, "delta")],
        )
        lines.append(
            f"| **Aggregate / Mean (All 10 Tasks)** | `{sp_name}` | `{a_no['episodes']} paired` "
            f"| **{a_no['solved']}/{a_no['episodes']} ({a_no['solve_rate_pct']:.1f}%)** "
            f"| **{a_sk['solved']}/{a_sk['episodes']} ({a_sk['solve_rate_pct']:.1f}%)** "
            f"| **{a_dl['solve_rate_delta_pp']:+.1f} pp** | **{a_no['stage_progress_pct']:.2f}%** "
            f"| **{a_sk['stage_progress_pct']:.2f}%** | **{a_no['mean_steps']:.2f}** | **{a_sk['mean_steps']:.2f}** "
            f"| **{a_no['mean_turns']:.2f}** | **{a_sk['mean_turns']:.2f}** |"
        )

    for sp_name, sec_num in (("test", "2.4"), ("train", "2.5")):
        lines.extend(
            [
                "",
                f"### {sec_num} Paired Episode Breakdown (split={sp_name})",
                "",
                "| Task | Split | Instance ID | Seed | Instruction | Without Skills (skills=false) E2E | With Skills (skills=true) E2E | Without Skills (skills=false) Stage Progress | With Skills (skills=true) Stage Progress | Without Skills (skills=false) Steps | With Skills (skills=true) Steps | Without Skills (skills=false) Turns | With Skills (skills=true) Turns | Without Skills (skills=false) Episode Directory | With Skills (skills=true) Episode Directory |",
                "|---|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|---|",
            ]
        )
        for (t_key, iid), pr in pairs[sp_name].items():
            no, sk = pr["noskills"], pr["skills"]
            lines.append(
                f"| `{t_key}` | `{sp_name}` | {iid} | {no['seed']} | {no['instruction']} "
                f"| {'PASS' if no['success'] else 'FAIL'} | {'PASS' if sk['success'] else 'FAIL'} "
                f"| {no['progress_pct']:.2f}% | {sk['progress_pct']:.2f}% "
                f"| {no['step']} | {sk['step']} | {no['turns']} | {sk['turns']} "
                f"| `{no['ep_dir']}` | `{sk['ep_dir']}` |"
            )

    lines.extend(
        [
            "",
            "## 3. Frozen Skills Inventory",
            "",
            f'Frozen at `frozen_at_utc: "{frz_utc}"` (`manifest_sha256: {m_sha}`).',
            "",
            "| Task | Skill File | Lines | Max Line Chars | Train Provenance | Locked SHA-256 Digest |",
            "|---|---|---:|---:|---|---|",
        ]
    )
    for fname, info in skills_inv.items():
        ep_min, ep_max = min(info["ep_counts"]), max(info["ep_counts"])
        dm_min, dm_max = min(info["demo_counts"]), max(info["demo_counts"])
        ep_lbl = f"{ep_min} eps" if ep_min == ep_max else f"{ep_min}..{ep_max} eps"
        dm_lbl = f"{dm_min} demos" if dm_min == dm_max else f"{dm_min}..{dm_max} demos"
        lines.append(
            f"| `{info['task']}` | `skills/geniesim/{fname}` | {info['lines']} | "
            f"{info['max_line_chars']} | `{ep_lbl}, {dm_lbl}` | `{info['sha256']}` |"
        )
    return "\n".join(lines) + "\n"


@pytest.fixture(scope="module")
def mini_if_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    real_p, _, _ = H.load_geniesim_modules(H.REAL_REPO_ROOT)
    H.configure_sys_path()
    base_dir = tmp_path_factory.mktemp("tier5_mini_if_template")
    return _materialize_mini_if_repo(base_dir, real_p)


# ===========================================================================
# F1..F7 (Lane 1 + Merged Episode Validator: Tests 01..14)
# ===========================================================================


def test_t5_wb_01_plan_validator_rejects_cardinality_preserving_split_swaps() -> None:
    base_plan = H.make_synthetic_plan_markdown()
    assert H.validate_if_plan_markdown(base_plan) == []

    # Swap 1: train ID 0 <-> val ID 3 on g2op_if_pick_billiards_color (preserves 6/6/13, 75/75/159 & disjointness)
    train_val_swap = base_plan.replace("`0,1,2,12,13,14`", "`3,1,2,12,13,14`", 1).replace(
        "`3,4,5,15,16,17`", "`0,4,5,15,16,17`", 1
    )
    errs_tv = H.validate_if_plan_markdown(train_val_swap)
    assert any("g2op_if_pick_billiards_color" in e for e in errs_tv), f"Missed train<->val swap: {errs_tv}"

    # Swap 2: train ID 0 <-> held-out test ID 6 on g2op_if_pick_billiards_color (preserves 6/6/13 & disjointness)
    train_test_swap = base_plan.replace("`0,1,2,12,13,14`", "`6,1,2,12,13,14`", 1).replace(
        "`6,7,8,9,10,11,18,19,20,21,22,23,24`", "`0,7,8,9,10,11,18,19,20,21,22,23,24`", 1
    )
    errs_tt = H.validate_if_plan_markdown(train_test_swap)
    assert any("g2op_if_pick_billiards_color" in e for e in errs_tt), f"Missed train<->test swap: {errs_tt}"


def test_t5_wb_02_server_and_session_reject_boolean_scene_instance_id_and_seed(
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    _, s_mod, srv_mod = _load_real_geniesim(request)
    srv = srv_mod.GenieSimServer(cfg={}, result_dir=tmp_path / "srv_bool", split="train")

    for flag in (True, False):
        with pytest.raises(ValueError, match="bool"):
            srv.resolve_instance_id("g2op_if_pick_billiards_color", {"scene_instance_id": flag}, 0)

    with pytest.raises(ValueError, match="bool"):
        srv_mod.GenieSimServer(cfg={}, result_dir=tmp_path / "srv_list_bool", split="train", instance_ids=[True])
    with pytest.raises(ValueError, match="bool"):
        srv_mod.GenieSimServer(cfg={}, result_dir=tmp_path / "srv_seed_bool", split="train", seed=False)

    fake_params = H.make_fake_corobot_params(task_name="pick_billiards_color")
    bridge = s_mod.GenieSimBridge(fake_params, poll_s=1.0)
    with pytest.raises(ValueError, match="bool"):
        s_mod.GenieSimSession(
            bridge,
            {"task_name": "g2op_if_pick_billiards_color", "scene_instance_id": True, "eval_seed": 100, "split": "train"},
        )
    with pytest.raises(ValueError, match="bool"):
        s_mod.GenieSimSession(
            bridge,
            {"task_name": "g2op_if_pick_billiards_color", "scene_instance_id": 0, "eval_seed": False, "split": "train"},
        )

    sess_none = s_mod.GenieSimSession(
        bridge,
        {"task_name": "g2op_if_pick_billiards_color", "scene_instance_id": None, "eval_seed": None},
    )
    assert (sess_none.scene_instance_id, sess_none.seed, sess_none.split) == (0, 0, "train")


def test_t5_wb_03_session_skill_loader_bad_manifest_schema_and_card_padding(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _, s_mod, _ = _load_real_geniesim(request)
    sdir = tmp_path / "skills_edge"
    sdir.mkdir(parents=True)
    monkeypatch.setattr(s_mod, "SKILLS", sdir)

    assert s_mod.skill("g2op_if_pick_billiards_color") is None
    params = H.make_fake_corobot_params(task_name="pick_billiards_color")
    bridge = s_mod.GenieSimBridge(params, poll_s=1.0)
    info = {"task_name": "g2op_if_pick_billiards_color", "scene_instance_id": 0, "eval_seed": 100, "split": "train"}
    sess = s_mod.GenieSimSession(bridge, info)
    rec = records.Records(tmp_path / "rec_edge", info)
    request.addfinalizer(rec.close)
    request.addfinalizer(sess.close)
    st_on = episode.Settings(skills=True, sam3_url="")
    sess.open(st_on, rec, lambda *a, **kw: None)
    card_txt, used = sess.card(st_on)
    assert used["skill"] is False and "## Notes for this task" not in card_txt

    (sdir / "pick_billiards_color.md").write_text("# pick_billiards_color\n", encoding="utf-8")
    for bad_manifest in ("{truncated", "[]", '{"files": ["pick_billiards_color.md"]}', '{"files": null}'):
        (sdir / "manifest.json").write_text(bad_manifest, encoding="utf-8")
        with pytest.raises(RuntimeError):
            s_mod.skill("g2op_if_pick_billiards_color")

    padded = s_mod.hold_still_reply({"states": {"arm_joint_states": [0.1, 0.2], "gripper_states": [-0.5]}}, chunk=3)
    assert len(padded["result"]["left_arm"]["values"]) == 3
    assert len(padded["result"]["left_arm"]["values"][0]) == 7
    assert padded["result"]["left_effector"] == [[-0.785]] * 3


def test_t5_wb_04_server_probe_detection_explicit_wraparound_and_numpy_msgpack(
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    p_mod, _, srv_mod = _load_real_geniesim(request)

    for probe_name in ("", None, "pick_object_absolute_position", "g2op_manip_pick_billiards_color", "unknown_probe"):
        assert srv_mod.is_probe_payload({"task_name": probe_name}) is True
    for canon_key, meta in p_mod.TASKS.items():
        assert srv_mod.is_probe_payload({"task_name": canon_key}) is False
        assert srv_mod.is_probe_payload({"task_name": meta["sub_task"]}) is False

    srv = srv_mod.GenieSimServer(cfg={}, result_dir=tmp_path / "srv_wrap", split="train", instance_ids=[0, 12])
    resolved_seq = [srv.resolve_instance_id("g2op_if_pick_billiards_color", {}, idx) for idx in range(5)]
    assert resolved_seq == [0, 12, 0, 12, 0]

    payload = {"arr": np.array([[1.5, -2.5]], dtype=np.float32), "scalar": np.int64(42)}
    unpacked = srv_mod.unpack_msgpack(srv_mod.pack_msgpack(payload))
    assert unpacked == {"arr": [[1.5, -2.5]], "scalar": 42}


def test_t5_wb_05_if_eval_cli_rejects_manip_tasks_bad_gpus_and_empty_eval_details(
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    eval_mod = _load_real_script_module(request, "wb_run_if_eval_05", "scripts/run_geniesim_if_eval.py")

    with pytest.raises(ValueError, match="IF_TASKS|Instruction Following"):
        eval_mod.main(
            ["--split", "train", "--skills", "false", "--tasks", "place_block_into_box", "--results", str(tmp_path / "r1")]
        )

    for bad_gpus in ("0,2", "1,3", "8", ""):
        with pytest.raises(ValueError, match="GPUs must be"):
            eval_mod.main(
                ["--split", "train", "--skills", "false", "--gpus", bad_gpus, "--results", str(tmp_path / "r2")]
            )

    ev_empty = tmp_path / "eval_empty.json"
    res_p = tmp_path / "result.json"
    ev_empty.write_text(json.dumps({"details": []}), encoding="utf-8")
    res_p.write_text(json.dumps({"instruction": "Pick ball"}), encoding="utf-8")
    with pytest.raises(ValueError, match="No details"):
        eval_mod.sync_evaluate_ret_into_result(ev_empty, res_p)


def test_t5_wb_06_render_episode_videos_rejects_boolean_iid_and_spoofed_split(
    request: pytest.FixtureRequest,
    tiny_media_templates: dict[str, bytes],
    tmp_path: Path,
) -> None:
    _load_real_geniesim(request)
    render_mod = H.load_render_videos_module(H.REAL_REPO_ROOT)

    def _stage_ep(folder: str, payload: dict[str, Any]) -> Path:
        ep_d = tmp_path / folder
        (ep_d / "pictures").mkdir(parents=True, exist_ok=True)
        (ep_d / "pictures" / "001_start_head.jpg").write_bytes(tiny_media_templates["jpg_160x120"])
        (ep_d / "result.json").write_text(json.dumps(payload), encoding="utf-8")
        return ep_d

    for bad_iid, match_pat in ((True, "bool"), (None, "NoneType")):
        ep_bad_iid = _stage_ep(
            f"ep_iid_{bad_iid}",
            {"task": "g2op_if_pick_billiards_color", "scene_instance_id": bad_iid, "split": "train", "step_limit": 1200},
        )
        with pytest.raises(ValueError, match=match_pat):
            render_mod.render_episode_dir(ep_bad_iid, allow_test=False)

    ep_spoof = _stage_ep(
        "ep_spoof_test",
        {"task": "g2op_if_pick_billiards_color", "scene_instance_id": 0, "split": "test", "step_limit": 1200},
    )
    for allow_flag in (False, True):
        with pytest.raises(RuntimeError, match="SPLIT GUARD VIOLATION"):
            render_mod.render_episode_dir(ep_spoof, allow_test=allow_flag)

    ep_bad_split = _stage_ep(
        "ep_bad_split",
        {"task": "g2op_if_pick_billiards_color", "scene_instance_id": 0, "split": "bogus_split", "step_limit": 1200},
    )
    with pytest.raises(ValueError, match="split"):
        render_mod.render_episode_dir(ep_bad_split, allow_test=False)


def test_t5_wb_07_is_valid_completed_ep_dir_rejects_string_bools_and_truncated_prompts(
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    eval_mod = _load_real_script_module(request, "wb_run_if_eval_07", "scripts/run_geniesim_if_eval.py")

    fake_repo = tmp_path / "repo"
    (fake_repo / "skills" / "geniesim").mkdir(parents=True)
    sk_body = _build_skill_with_bullet("pick_billiards_color", "Hold steady").strip()
    (fake_repo / "skills" / "geniesim" / "pick_billiards_color.md").write_text(sk_body + "\n", encoding="utf-8")

    ep_d = tmp_path / "pick_billiards_color_i0_s100-20261119T000000"
    ep_d.mkdir(parents=True)
    for fname in ("transcript.json", "head.webm", "left_wrist.webm", "right_wrist.webm"):
        (ep_d / fname).write_bytes(b"webm_stub")

    valid_prompt_sk = (
        "System\n\n# Task card\n\nInstruction: 'Pick red ball'\n\n"
        f"## Notes for this task\n\n{sk_body}\n\n"
        "You have up to 60 replies and 90 minutes for this episode.\n"
    )
    valid_res_sk = {
        "sub_task_name": "pick_billiards_color",
        "progress": 1.0,
        "turns": 2,
        "end": "episode_over",
        "verdict": {"e2e": 1.0, "steps_list": [], "step_scores": {}},
        "settings": {"skills": True},
        "card": {"skill": True},
    }
    (ep_d / "prompt.md").write_text(valid_prompt_sk, encoding="utf-8")
    (ep_d / "result.json").write_text(json.dumps(valid_res_sk), encoding="utf-8")
    assert eval_mod.is_valid_completed_ep_dir(ep_d, expected_skills=True, hexashell_root=fake_repo) is True

    corrupted_results = (
        {**valid_res_sk, "settings": {"skills": "false"}, "card": {"skill": "false"}},
        {**valid_res_sk, "progress": True},
        {**valid_res_sk, "verdict": {"e2e": None, "steps_list": [], "step_scores": {}}},
        {**valid_res_sk, "verdict": {"e2e": True, "steps_list": [], "step_scores": {}}},
    )
    for bad_res in corrupted_results:
        (ep_d / "result.json").write_text(json.dumps(bad_res), encoding="utf-8")
        assert eval_mod.is_valid_completed_ep_dir(ep_d, expected_skills=True, hexashell_root=fake_repo) is False

    (ep_d / "result.json").write_text(json.dumps(valid_res_sk), encoding="utf-8")
    (ep_d / "prompt.md").write_text(f"# Task card\n\n## Notes for this task\n\n{sk_body}", encoding="utf-8")
    assert eval_mod.is_valid_completed_ep_dir(ep_d, expected_skills=True, hexashell_root=fake_repo) is False

    res_nosk = {**valid_res_sk, "settings": {"skills": False}, "card": {"skill": False}}
    (ep_d / "result.json").write_text(json.dumps(res_nosk), encoding="utf-8")
    (ep_d / "prompt.md").write_text("## Notes for this task\n\nLeaked without task card header\n\nYou have up to 60 replies\n", encoding="utf-8")
    assert eval_mod.is_valid_completed_ep_dir(ep_d, expected_skills=False, hexashell_root=fake_repo) is False


def test_t5_wb_08_audit_if_skills_balanced_nested_and_trailing_comma_tuples(
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    aud = _load_real_script_module(request, "wb_audit_if_skills_08", "scripts/audit_if_skills.py")
    rec_map = {"g2op_if_pick_billiards_color": 2}

    bad_tuples = (
        "Hover at `(t.center[0], t.center[1], 0.92)` above table",
        "Descend to `((0.71), 0.22, 0.77)` directly",
        "Move wrist to `(0.71, 0.22, 0.77,)` before closing",
        "Move wrist to `[0.71, 0.22, 0.77,]` before closing",
    )
    for idx, bad_line in enumerate(bad_tuples):
        md_file = tmp_path / f"bad_{idx}" / "pick_billiards_color.md"
        md_file.parent.mkdir(parents=True, exist_ok=True)
        md_file.write_text(_build_skill_with_bullet("pick_billiards_color", bad_line), encoding="utf-8")
        errs = aud.audit_skill_file(md_file, recorded_train_eps=rec_map)
        assert any("[R2-tuple3]" in e for e in errs), f"Missed nested/trailing 3-tuple: {bad_line!r} -> {errs}"

    good_tuples = (
        "Swing to `(cx, cy, t.top + 0.10)` then lift `by=(0, 0, 0.22)`",
        "Check `yaw` in `[t.grip_yaw, t.grip_yaw + 90, 0]` and\n   `pitch` in `[90, 75, 65]`",
    )
    for idx, ok_line in enumerate(good_tuples):
        ok_file = tmp_path / f"ok_{idx}" / "pick_billiards_color.md"
        ok_file.parent.mkdir(parents=True, exist_ok=True)
        ok_file.write_text(_build_skill_with_bullet("pick_billiards_color", ok_line), encoding="utf-8")
        assert aud.audit_skill_file(ok_file, recorded_train_eps=rec_map) == []


def test_t5_wb_09_audit_if_skills_leading_dot_scientific_floats_and_generalized_axes(
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    aud = _load_real_script_module(request, "wb_audit_if_skills_09", "scripts/audit_if_skills.py")
    rec_map = {"g2op_if_pick_block_color": 2}

    evasion_cases = {
        "leading_dot_3tuple": ("Target `(.71, -.19, .77)` on desk", "[R2-tuple3]"),
        "sci_float_3tuple": ("Target `(7.1e-1, -1.9e-1, 7.7e-1)` on desk", "[R2-tuple3]"),
        "leading_dot_axis": ("Align `x = .72` over block", "[R2-axis]"),
        "sci_float_axis": ("Lower `z = 8.4e-1` onto block", "[R2-axis]"),
        "cx_cy_cz_axes": ("Set `cx = 0.71, cy = 0.22, cz = 0.77`", "[R2-axis]"),
        "custom_prefix_axis": ("Set `ball_x = 0.72` before grasp", "[R2-axis]"),
        "dict_xyz_literal": ("Goal `{'x': 0.71, 'y': 0.22, 'z': 0.77}`", "[R2-"),
        "bracket_cam_pixel": ("Sample `head [264, 331]` pixel", "[R2-cam-px]"),
        "bracket_toworld_pixel": ("Call `robot.to_world('head', [250, 180])`", "[R2-toworld-px]"),
        "colon_uv_pair": ("Click `u: 450, v: 220` in view", "[R2-uv]"),
    }
    for key, (snippet, expected_tag) in evasion_cases.items():
        p = tmp_path / key / "pick_block_color.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_build_skill_with_bullet("pick_block_color", snippet), encoding="utf-8")
        errs = aud.audit_skill_file(p, recorded_train_eps=rec_map)
        assert any(expected_tag in e for e in errs), f"{key} bypassed audit_skill_file: {errs}"

    clean_rel = tmp_path / "clean_rel" / "pick_block_color.md"
    clean_rel.parent.mkdir(parents=True, exist_ok=True)
    clean_rel.write_text(
        _build_skill_with_bullet(
            "pick_block_color",
            "Pull `dx = -0.04` m, `dz = 0.23` m (`dz >= 0.18 m`) on\n   `0.06 x 0.05 m` blocks",
        ),
        encoding="utf-8",
    )
    assert aud.audit_skill_file(clean_rel, recorded_train_eps=rec_map) == []


def test_t5_wb_10_audit_if_skills_indexed_checkers_and_soft_wrapped_pascal_tokens(
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    aud = _load_real_script_module(request, "wb_audit_if_skills_10", "scripts/audit_if_skills.py")
    rec_map = {"g2op_if_straighten_object": 2}

    checker_leaks = [
        ("Wait for `PickUpOnGripper_0` and `InBBox_0`", "[R4-eval]"),
        ("Avoid `StepOut_0` and `ActionList_1`", "[R4-eval]"),
        ("Complete stage\n   Upright before retracting", "[R4-pascal-checker]"),
        ("Verify target\n   Inside finishes cleanly", "[R4-pascal-checker]"),
        ("Ensure:\n- Upright requires tilt < 0.08 rad", "[R4-checker-colloc]"),
    ]
    for idx, (snippet, tag) in enumerate(checker_leaks):
        md_p = tmp_path / f"chk_{idx}" / "straighten_object.md"
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(_build_skill_with_bullet("straighten_object", snippet), encoding="utf-8")
        errs = aud.audit_skill_file(md_p, recorded_train_eps=rec_map)
        assert any(tag in e for e in errs), f"Missed checker leak {snippet!r}: {errs}"

    ok_p = tmp_path / "ok_pascal" / "straighten_object.md"
    ok_p.parent.mkdir(parents=True, exist_ok=True)
    ok_p.write_text(
        _build_skill_with_bullet(
            "straighten_object",
            "Inside the zoomed wrist crop, check `.center`.\n- Upright posture on flat base",
        ),
        encoding="utf-8",
    )
    assert aud.audit_skill_file(ok_p, recorded_train_eps=rec_map) == []


def test_t5_wb_11_helpers_observability_centerline_and_single_z_mixed_3tuples(tmp_path: Path) -> None:
    must_reject = (
        "Align gripper over centerline (0.81, -0.07, item.on_z) before closing.",
        "Move wrist to [cx, 0.04, 0.84] above tabletop.",
        "Hover directly at (ball.x, ball.y, 0.92) above desk.",
        "Hover at (t.center[0], t.center[1], 0.92) above desk.",
        "Move TCP to (.74, .45, .84) above bin.",
        "Move TCP to (7.4e-1, 4.5e-1, 8.4e-1) above bin.",
    )
    for idx, line in enumerate(must_reject):
        v_list = H.find_observability_violations(line)
        assert len(v_list) >= 1, f"H.find_observability_violations missed {line!r}"
        md_p = tmp_path / f"mix_{idx}_pick_block_color.md"
        md_p.write_text(
            H.make_synthetic_if_skill_markdown("pick_block_color") + f"- {line} (2 eps).\n",
            encoding="utf-8",
        )
        assert any(
            "forbidden hardcoded" in e
            for e in H.audit_if_skill_markdown(md_p, expected_sub_task="pick_block_color")
        )

    for ok_line in (
        "Lift straight up via by=(0.0, 0.0, 0.22) after grasp.",
        "Swing to (ball.x, ball.y, ball.top + 0.10) with yaw in [t.grip_yaw, t.grip_yaw + 90, 0].",
    ):
        assert H.find_observability_violations(ok_line) == []


def test_t5_wb_12_cross_auditor_instance_id_regex_parity_and_zero_recorded_eps(
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    aud = _load_real_script_module(request, "wb_audit_if_skills_12", "scripts/audit_if_skills.py")

    test_iid_phrases = (
        "Calibrated on instance i15",
        "Calibrated on instance 15",
        "Calibrated on instance=15",
        "Calibrated on instance: 15",
        "Calibrated on instance #15",
        "Calibrated on instances 5 and 15",
        "Calibrated on scene_instance_id=15",
        "Calibrated on iid=15",
    )
    for idx, phrase in enumerate(test_iid_phrases):
        md_p = tmp_path / f"iid_{idx}" / "pick_block_color.md"
        md_p.parent.mkdir(parents=True, exist_ok=True)
        txt = _build_skill_with_bullet("pick_block_color", phrase)
        md_p.write_text(txt, encoding="utf-8")
        a_errs = aud.audit_skill_file(md_p, recorded_train_eps={"g2op_if_pick_block_color": 2})
        h_errs = H.validate_skill_provenance(md_p, txt, max_train_eps=5, max_demos=500)
        assert any("[R5-test-iid]" in e for e in a_errs), f"audit_if_skills missed {phrase!r}: {a_errs}"
        assert any("test instance id" in e for e in h_errs), f"helpers missed {phrase!r}: {h_errs}"

    runs_bool = tmp_path / "runs_bool_probe"
    bool_ep = runs_bool / "geniesim_if_train_noskills" / "pick_block_color_i0_s100-20261118T200000"
    bool_ep.mkdir(parents=True)
    (bool_ep / "result.json").write_text(
        json.dumps({"task": "g2op_if_pick_block_color", "scene_instance_id": False, "seed": 100, "split": "train"}),
        encoding="utf-8",
    )
    rec_counts = aud.count_recorded_if_train_episodes(runs_bool)
    assert rec_counts["g2op_if_pick_block_color"] == 0

    zero_p = tmp_path / "zero_eps" / "pick_block_color.md"
    zero_p.parent.mkdir(parents=True, exist_ok=True)
    zero_p.write_text(_build_skill_with_bullet("pick_block_color", "Hold steady after lift"), encoding="utf-8")
    zero_errs = aud.audit_skill_file(zero_p, recorded_train_eps=rec_counts)
    assert any("[R5-eps-bound]" in e for e in zero_errs)


def test_t5_wb_13_audit_skills_dir_handles_invalid_utf8_and_manip_immutability_cleanly(
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    aud = _load_real_script_module(request, "wb_audit_if_skills_13", "scripts/audit_if_skills.py")
    lint_mod = H.load_lint_skills_module()

    real_skills = H.REAL_REPO_ROOT / "skills" / "geniesim"
    for manip_name, exp_sha in aud.MANIP_BASELINE_SHA256.items():
        disk_sha = hashlib.sha256((real_skills / manip_name).read_bytes()).hexdigest()
        assert disk_sha == exp_sha

    sdir = tmp_path / "corrupt_skills"
    sdir.mkdir(parents=True)
    for manip_name in aud.MANIP_BASELINE_SHA256:
        (sdir / manip_name).write_bytes((real_skills / manip_name).read_bytes())
    for sub in aud.IF_SUB_TASKS:
        (sdir / f"{sub}.md").write_text(_build_skill_with_bullet(sub, "Keep idle arm still"), encoding="utf-8")

    (sdir / "pick_billiards_color.md").write_bytes(b"\xff\xfe\x00invalid_if_utf8")
    (sdir / "hold_pot.md").write_bytes(b"\x80\x81invalid_manip_utf8")
    manifest = lint_mod.compute_manifest(sdir)
    (sdir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    errs = aud.audit_skills_dir(sdir, runs_root=None)
    assert any("pick_billiards_color.md" in e and "[R1-encoding]" in e for e in errs)
    assert any("hold_pot.md" in e and "[R1-encoding]" in e for e in errs)
    assert aud.main([str(sdir), "--runs-root", ""]) == 1


def test_t5_wb_14_episode_validators_reject_json_boolean_iid_and_seed_and_preserve_symlinks(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    cloned_runs = tmp_path / "cloned_mock" / "runs"
    cloned_runs.mkdir(parents=True)
    for manip_name in ("episode_explorer.html", "episodes_catalog.json"):
        src_sym = complete_mock_repo / "runs" / manip_name
        (cloned_runs / manip_name).symlink_to(os.readlink(src_sym))
    sym_explorer = cloned_runs / "episode_explorer.html"
    assert sym_explorer.is_symlink()
    sym_explorer.unlink()
    sym_explorer.write_text("mutated local copy after unlink\n", encoding="utf-8")
    assert H.validate_manip_immutability(H.REAL_REPO_ROOT / "runs") == []
    assert len(H.validate_manip_immutability(cloned_runs)) >= 1

    train_orig = next(
        d
        for d in sorted((complete_mock_repo / "runs" / "geniesim_if_train_noskills").iterdir())
        if d.is_dir() and (d / "result.json").is_file() and "_i0_" in d.name
    )
    train_ep_src = cloned_runs / "geniesim_if_train_noskills" / train_orig.name
    shutil.copytree(train_orig, train_ep_src, symlinks=True)
    r_tr = json.loads((train_ep_src / "result.json").read_text(encoding="utf-8"))
    r_tr["scene_instance_id"] = False
    (train_ep_src / "result.json").write_text(json.dumps(r_tr), encoding="utf-8")
    errs_tr = H.validate_episode_dir(
        train_ep_src, expected_split="train", expected_seed=100, expected_skills=False, check_video=False
    )
    assert any("scene_instance_id" in e for e in errs_tr), f"Accepted scene_instance_id=False: {errs_tr}"

    test_orig = next(
        d
        for d in sorted((complete_mock_repo / "runs" / "geniesim_if_test_noskills").iterdir())
        if d.is_dir() and (d / "result.json").is_file()
    )
    test_ep_src = cloned_runs / "geniesim_if_test_noskills" / test_orig.name
    shutil.copytree(test_orig, test_ep_src, symlinks=True)
    r_te = json.loads((test_ep_src / "result.json").read_text(encoding="utf-8"))
    r_te["seed"] = True
    (test_ep_src / "result.json").write_text(json.dumps(r_te), encoding="utf-8")
    errs_te = H.validate_episode_dir(
        test_ep_src, expected_split="test", expected_seed=1, expected_skills=False, check_video=False
    )
    assert any("seed" in e for e in errs_te), f"Accepted seed=True: {errs_te}"


# ===========================================================================
# F8: Separate IF Visualizer White-Box Adversarial Tests (Tests 15..20)
# ===========================================================================


def test_t5_wb_15_explorer_builder_deterministic_generated_at_across_wall_clock_advances(
    request: pytest.FixtureRequest,
    mini_if_template: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    b_mod = _load_real_script_module(request, "wb_build_explorer_15", "scripts/build_if_episode_explorer.py")
    monkeypatch.delenv("SOURCE_DATE_EPOCH", raising=False)

    clock_calls = [0]

    class _AdvancingDatetime:
        @staticmethod
        def now(tz: Any = None) -> dt.datetime:
            clock_calls[0] += 1
            return dt.datetime(2026, 11, 20, 0, 0, 0, tzinfo=tz) + dt.timedelta(hours=38 * clock_calls[0])

        @staticmethod
        def fromtimestamp(ts: float, tz: Any = None) -> dt.datetime:
            return dt.datetime.fromtimestamp(ts, tz=tz)

    monkeypatch.setattr(b_mod, "datetime", _AdvancingDatetime)

    h1, c1, cat1 = b_mod.write_if_explorer(
        repo_root=mini_if_template,
        output_html=tmp_path / "out1.html",
        output_catalog=tmp_path / "out1.json",
    )
    h2, c2, cat2 = b_mod.write_if_explorer(
        repo_root=mini_if_template,
        output_html=tmp_path / "out2.html",
        output_catalog=tmp_path / "out2.json",
    )
    assert cat1 == cat2
    assert h1.read_bytes() == h2.read_bytes()
    assert c1.read_bytes() == c2.read_bytes()
    assert cat1["generated_at"] == "2026-11-19T01:59:19Z"

    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1763510400")
    cat_sde = b_mod.build_if_catalog(repo_root=mini_if_template)
    assert cat_sde["generated_at"] == "2025-11-19T00:00:00Z"


def test_t5_wb_16_explorer_builder_verified_manifest_match_fails_closed_on_missing_or_prefreeze_leaks(
    request: pytest.FixtureRequest,
    mini_if_template: Path,
    tmp_path: Path,
) -> None:
    b_mod = _load_real_script_module(request, "wb_build_explorer_16", "scripts/build_if_episode_explorer.py")

    baseline = b_mod.build_if_catalog(repo_root=mini_if_template)
    assert baseline["manifest_freeze"]["verified_manifest_match"] is True

    ws = _clone_mini_if(mini_if_template, tmp_path / "ws_16")
    man_p = ws / "skills" / "geniesim" / "manifest.json"
    frz_p = ws / "runs" / "geniesim_if_manifest_freeze.json"
    orig_man = man_p.read_bytes()
    orig_frz = json.loads(frz_p.read_text(encoding="utf-8"))

    # 1. Empty manifest.json {"files": {}}
    man_p.write_text('{"files": {}}\n', encoding="utf-8")
    assert b_mod.build_if_catalog(repo_root=ws)["manifest_freeze"]["verified_manifest_match"] is False
    man_p.write_bytes(orig_man)

    # 2. Empty if_skill_sha256: {}
    frz_p.write_text(json.dumps({**orig_frz, "if_skill_sha256": {}}), encoding="utf-8")
    cat_empty_sk = b_mod.build_if_catalog(repo_root=ws)
    assert cat_empty_sk["manifest_freeze"]["verified_manifest_match"] is False
    assert cat_empty_sk["manifest_freeze"]["if_skill_sha256"] == {}

    # 3. Empty frozen_at_utc & non-empty *_test_runs_before_freeze & missing freeze JSON
    for patch_dict in (
        {"frozen_at_utc": ""},
        {"local_test_runs_before_freeze": ["runs/geniesim_if_test_noskills/leak"]},
        {"vm_test_runs_before_freeze": ["vm_test_leak_01"]},
    ):
        frz_p.write_text(json.dumps({**orig_frz, **patch_dict}), encoding="utf-8")
        assert b_mod.build_if_catalog(repo_root=ws)["manifest_freeze"]["verified_manifest_match"] is False

    frz_p.unlink()
    assert b_mod.build_if_catalog(repo_root=ws)["manifest_freeze"]["verified_manifest_match"] is False


def test_t5_wb_17_helpers_validate_if_visualizer_rejects_tampered_manifest_freeze_attestations(
    request: pytest.FixtureRequest,
    mini_if_template: Path,
    tmp_path: Path,
) -> None:
    b_mod = _load_real_script_module(request, "wb_build_explorer_17", "scripts/build_if_episode_explorer.py")
    ws = _clone_mini_if(mini_if_template, tmp_path / "ws_vis_check")
    _, cat_path, base_cat = b_mod.write_if_explorer(repo_root=ws)
    skills_dir = ws / "skills" / "geniesim"
    runs_dir = ws / "runs"
    assert H.validate_if_visualizer(runs_dir, skills_dir) == []

    mutations: list[tuple[str, dict[str, Any], str]] = [
        ("verified_false", {"verified_manifest_match": False}, "verified_manifest_match"),
        ("local_prefreeze", {"local_test_runs_before_freeze": ["ep_pre_0"]}, "local_test_runs_before_freeze"),
        ("vm_prefreeze", {"vm_test_runs_before_freeze": ["vm_ep_pre_0"]}, "vm_test_runs_before_freeze"),
        ("bad_manifest_sha", {"manifest_sha256": "0" * 64}, "manifest_sha256"),
        ("blank_frozen_utc", {"frozen_at_utc": "   "}, "frozen_at_utc"),
    ]
    for m_name, mf_patch, expected_substr in mutations:
        tampered = json.loads(json.dumps(base_cat))
        tampered["manifest_freeze"].update(mf_patch)
        cat_path.write_text(json.dumps(tampered), encoding="utf-8")
        v_errs = H.validate_if_visualizer(runs_dir, skills_dir)
        assert any(expected_substr in e for e in v_errs), f"{m_name} bypassed validate_if_visualizer: {v_errs}"


def test_t5_wb_18_explorer_tab4_matrix_search_haystack_matches_repl_cell_code_output_and_errors(
    request: pytest.FixtureRequest,
    mini_if_template: Path,
    tmp_path: Path,
) -> None:
    b_mod = _load_real_script_module(request, "wb_build_explorer_18", "scripts/build_if_episode_explorer.py")
    ws = _clone_mini_if(mini_if_template, tmp_path / "ws_tab4_search")
    target_ep = sorted((ws / "runs" / "geniesim_if_test_skills").glob("pick_common_sense_*"))[0]
    (target_ep / "cells.jsonl").write_text(
        json.dumps(
            {
                "cell": 1,
                "turn": 1,
                "step_before": 0,
                "step_after": 110,
                "seconds": 2.1,
                "code": "ZXCV_REPL_CODE_TOKEN_91 = robot.find('head', 'juice')",
                "output": "ZXCV_REPL_STDOUT_TOKEN_92 found=1",
                "error": "ValueError: ZXCV_REPL_STDERR_TOKEN_93",
                "calls": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_html, _, _ = b_mod.write_if_explorer(repo_root=ws)
    html_doc = out_html.read_text(encoding="utf-8")

    m_fn = re.search(r"function renderMatrixEpisodes\(\)\s*\{(.*?)\n\}", html_doc, flags=re.S)
    assert m_fn is not None
    fn_src = m_fn.group(1)
    for req_tok in ("ep.cells", "c.code", "c.output", "c.error", "ep.sub_task", "ep.dataset"):
        assert req_tok in fn_src, f"renderMatrixEpisodes() missing {req_tok!r}"

    gjs_bin = Path("/usr/bin/gjs")
    if gjs_bin.is_file():
        script_body = re.findall(r"<script>(.*)</script>", html_doc, flags=re.S)[0]
        harness_js = tmp_path / "run_tab4_search.js"
        harness_js.write_text(
            "const els = {\n"
            "  'f-task': { value: 'ALL', appendChild() {}, style: {} },\n"
            "  'f-split': { value: 'ALL', style: {} },\n"
            "  'f-outcome': { value: 'ALL', style: {} },\n"
            "  'f-search': { value: '', style: {} },\n"
            "  'matrix-episodes-slot': { innerHTML: '', style: {} },\n"
            "};\n"
            "var window = {};\n"
            "var navigator = {};\n"
            "var document = {\n"
            "  getElementById(id) { if (!els[id]) els[id] = { value: '', innerHTML: '', style: {}, classList: { toggle() {} }, appendChild() {} }; return els[id]; },\n"
            "  createElement() { return { value: '', textContent: '', style: {} }; },\n"
            "  querySelectorAll() { return []; },\n"
            "};\n"
            + script_body
            + "\nfor (const [tok, expCount] of [\n"
            "  ['zxcv_repl_code_token_91', 1],\n"
            "  ['zxcv_repl_stdout_token_92', 1],\n"
            "  ['zxcv_repl_stderr_token_93', 1],\n"
            "  ['pick_common_sense_500', 8],\n"
            "]) {\n"
            "  els['f-search'].value = tok;\n"
            "  renderMatrixEpisodes();\n"
            "  if (!els['matrix-episodes-slot'].innerHTML.includes(`Showing <b>${expCount}</b>`)) {\n"
            "    throw new Error('Failed search for ' + tok + ': ' + els['matrix-episodes-slot'].innerHTML.slice(0, 120));\n"
            "  }\n"
            "}\n"
            "els['f-search'].value = 'nonexistent_token_999999';\n"
            "renderMatrixEpisodes();\n"
            "if (!els['matrix-episodes-slot'].innerHTML.includes('Showing <b>0</b>')) throw new Error('Expected 0 matches');\n"
            "print('GJS_TAB4_OK');\n",
            encoding="utf-8",
        )
        proc = subprocess.run([str(gjs_bin), str(harness_js)], capture_output=True, text=True, timeout=15)
        assert proc.returncode == 0 and "GJS_TAB4_OK" in proc.stdout, f"{proc.stdout}\n{proc.stderr}"


def test_t5_wb_19_explorer_write_guard_rejects_symlinks_and_frozen_target_paths(
    request: pytest.FixtureRequest,
    mini_if_template: Path,
    tmp_path: Path,
) -> None:
    b_mod = _load_real_script_module(request, "wb_build_explorer_19", "scripts/build_if_episode_explorer.py")
    ws = _clone_mini_if(mini_if_template, tmp_path / "ws_guard")

    victim_frz = ws / "runs" / "geniesim_if_manifest_freeze.json"
    victim_man = ws / "skills" / "geniesim" / "manifest.json"
    victim_plain = tmp_path / "arbitrary_victim.txt"
    victim_plain.write_text("DO_NOT_OVERWRITE\n", encoding="utf-8")
    frz_before = victim_frz.read_bytes()
    man_before = victim_man.read_bytes()

    sym_to_frz = tmp_path / "innocent_explorer.html"
    sym_to_frz.symlink_to(victim_frz)
    sym_to_man = tmp_path / "innocent_catalog.json"
    sym_to_man.symlink_to(victim_man)
    sym_to_plain = tmp_path / "sym_plain.html"
    sym_to_plain.symlink_to(victim_plain)

    for bad_html, bad_cat in (
        (sym_to_frz, tmp_path / "safe_cat.json"),
        (tmp_path / "safe.html", sym_to_man),
        (sym_to_plain, tmp_path / "safe_cat2.json"),
        (tmp_path / "geniesim_if_manifest_freeze.json", tmp_path / "safe_cat3.json"),
        (tmp_path / "safe2.html", tmp_path / "manifest.json"),
        (tmp_path / "hexashell_geniesim_if_plan.md", tmp_path / "safe_cat4.json"),
        (tmp_path / "build_episode_explorer.py", tmp_path / "safe_cat5.json"),
    ):
        with pytest.raises(ValueError):
            b_mod.write_if_explorer(repo_root=ws, output_html=bad_html, output_catalog=bad_cat)

    assert victim_frz.read_bytes() == frz_before
    assert victim_man.read_bytes() == man_before
    assert victim_plain.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE\n"


def test_t5_wb_20_explorer_builder_rejects_manip_task_leak_bool_iid_and_contradictory_verdict(
    request: pytest.FixtureRequest,
    mini_if_template: Path,
    tmp_path: Path,
) -> None:
    b_mod = _load_real_script_module(request, "wb_build_explorer_20", "scripts/build_if_episode_explorer.py")

    bad_payload_patches: list[tuple[str, dict[str, Any]]] = [
        ("manip_leak", {"task": "g2op_manip_open_door", "sub_task_name": "open_door"}),
        ("bool_iid", {"scene_instance_id": True}),
        ("bool_seed", {"seed": False}),
        ("null_progress", {"progress": None}),
        ("contradictory_e2e", {"success": True, "verdict": {"code": 0, "msg": "", "e2e": 0.0, "progress": 0.5, "duration": 10.0}}),
    ]
    ws_bad = _clone_mini_if(mini_if_template, tmp_path / "ws_bad_payloads")
    ep_res_p = sorted((ws_bad / "runs" / "geniesim_if_test_skills").glob("*/result.json"))[0]
    orig_obj = json.loads(ep_res_p.read_text(encoding="utf-8"))
    for _, patch in bad_payload_patches:
        ep_res_p.write_text(json.dumps({**orig_obj, **patch}), encoding="utf-8")
        with pytest.raises(ValueError):
            b_mod.build_if_catalog(repo_root=ws_bad)
    assert b_mod.main(["--repo-root", str(ws_bad)]) == 1


# ===========================================================================
# F9 & F10: Report Reconcilers & Bytecode/AST Hygiene (Tests 21..30)
# ===========================================================================


def test_t5_wb_21_report_verifier_unicode_minus_and_endash_delta_sign_integrity(
    request: pytest.FixtureRequest,
    mini_if_template: Path,
    tmp_path: Path,
) -> None:
    real_p, _, _ = _load_real_geniesim(request)
    v_mod = _load_real_script_module(request, "wb_verify_report_21", "scripts/verify_if_report_metrics.py")
    gt = v_mod.load_ground_truth(repo_root=mini_if_template)
    base_md = _render_full_7table_report(gt, real_p)

    # Valid Unicode minus (U+2212) on -40.00 step delta and unary en-dash (U+2013) on -2.00 turn delta must pass
    valid_typo_md = base_md.replace("| -40.00 |", "| \u221240.00 |", 1).replace("| -2.00 |", "| \u20132.00 |", 1)
    ok_p = tmp_path / "typo_valid.md"
    ok_p.write_text(valid_typo_md, encoding="utf-8")
    assert v_mod.verify_report(ok_p, ground_truth=gt, require_all_live_tables=True) == []

    # Flipping +10/20 (+50.0 pp) to Unicode minus or unary en-dash MUST fail closed
    for minus_ch in ("\u2212", "\u2013"):
        flipped_p = tmp_path / f"flipped_{ord(minus_ch)}.md"
        flipped_p.write_text(
            base_md.replace("+10/20 (+50.0 pp)", f"{minus_ch}10/20 ({minus_ch}50.0 pp)", 1),
            encoding="utf-8",
        )
        errs = v_mod.verify_report(flipped_p, ground_truth=gt)
        assert any("delta" in e.lower() for e in errs), f"Missed {minus_ch!r} sign flip: {errs}"


def test_t5_wb_22_report_verifier_commonmark_dunder_emphasis_preserves_intraword_identifiers(
    request: pytest.FixtureRequest,
    mini_if_template: Path,
    tmp_path: Path,
) -> None:
    real_p, _, _ = _load_real_geniesim(request)
    v_mod = _load_real_script_module(request, "wb_verify_report_22", "scripts/verify_if_report_metrics.py")

    ws = _clone_mini_if(mini_if_template, tmp_path / "ws_dunder")
    for sub_dir in ("geniesim_if_test_noskills", "geniesim_if_test_skills"):
        rp = sorted((ws / "runs" / sub_dir).glob("pick_billiards_color_i6_*/result.json"))[0]
        d = json.loads(rp.read_text(encoding="utf-8"))
        d["instruction"] = "Pick ball_target__v2 with left arm"
        rp.write_text(json.dumps(d), encoding="utf-8")

    gt = v_mod.load_ground_truth(repo_root=ws)
    base_md = _render_full_7table_report(gt, real_p)
    emph_ok = base_md.replace("| 20/20 (100.0%) |", "| __20/20 (100.0%)__ |", 1)
    ok_p = tmp_path / "dunder_ok.md"
    ok_p.write_text(emph_ok, encoding="utf-8")
    assert v_mod.verify_report(ok_p, ground_truth=gt, require_all_live_tables=True) == []

    sample_sha = next(iter(gt["skills_inventory"].values()))["sha256"]
    sample_ep = next(iter(gt["pairs"]["test"].values()))["skills"]["ep_dir"]
    corruptions = (
        ("run_dir_dunder", "`geniesim_if_test_skills`", "`geniesim_if___test_skills`"),
        ("ep_dir_dunder", f"`{sample_ep}`", f"`{sample_ep.replace('_i', '___i', 1)}`"),
        ("sha_dunder", f"`{sample_sha}`", f"`{sample_sha[:8]}__{sample_sha[8:]}`"),
    )
    for tag, old_s, new_s in corruptions:
        bad_p = tmp_path / f"{tag}.md"
        bad_p.write_text(base_md.replace(old_s, new_s, 1), encoding="utf-8")
        errs = v_mod.verify_report(bad_p, ground_truth=gt)
        assert len(errs) >= 1, f"{tag} intraword '__' corruption escaped verification"


def test_t5_wb_23_report_verifier_ep_verdict_cell_word_boundaries_and_contradiction_rejection(
    request: pytest.FixtureRequest,
) -> None:
    v_mod = _load_real_script_module(request, "wb_verify_report_23", "scripts/verify_if_report_metrics.py")

    def _eval_cell(cell_txt: str, exp_pass: bool) -> list[str]:
        bucket: list[str] = []
        v_mod._check_ep_e2e_verdict_cell(cell_txt, exp_pass, "pair_cell", bucket)
        return bucket

    assert _eval_cell("UNSOLVED", False) == []
    assert _eval_cell("SOLVED", True) == []
    assert _eval_cell("PASSED", True) == []
    assert _eval_cell("FAILED", False) == []

    for must_fail_true in ("UNSOLVED", "UNSOLVED (100.0% stage)", "FAIL (1.0 stage)", "PASS / FAIL (100%)"):
        errs_t = _eval_cell(must_fail_true, True)
        assert len(errs_t) >= 1, f"Expected failure for {must_fail_true!r} with expected_pass=True"

    assert len(_eval_cell("SOLVED / UNSOLVED", False)) >= 1


def test_t5_wb_24_report_verifier_ground_truth_rejects_bool_instance_id_and_bool_seed(
    request: pytest.FixtureRequest,
    mini_if_template: Path,
    tmp_path: Path,
) -> None:
    real_p, _, _ = _load_real_geniesim(request)
    v_mod = _load_real_script_module(request, "wb_verify_report_24", "scripts/verify_if_report_metrics.py")
    gt_clean = v_mod.load_ground_truth(repo_root=mini_if_template)
    rep_p = tmp_path / "rep.md"
    rep_p.write_text(_render_full_7table_report(gt_clean, real_p), encoding="utf-8")

    ws_iid = _clone_mini_if(mini_if_template, tmp_path / "ws_bool_iid")
    tr_i0 = sorted((ws_iid / "runs" / "geniesim_if_train_noskills").glob("pick_billiards_color_i0_*/result.json"))[0]
    d_iid = json.loads(tr_i0.read_text(encoding="utf-8"))
    d_iid["scene_instance_id"] = False
    tr_i0.write_text(json.dumps(d_iid), encoding="utf-8")
    with pytest.raises((ValueError, RuntimeError), match="bool"):
        v_mod.load_ground_truth(repo_root=ws_iid)

    ws_seed = _clone_mini_if(mini_if_template, tmp_path / "ws_bool_seed")
    te_ep = sorted((ws_seed / "runs" / "geniesim_if_test_skills").glob("*/result.json"))[0]
    d_seed = json.loads(te_ep.read_text(encoding="utf-8"))
    d_seed["seed"] = True
    te_ep.write_text(json.dumps(d_seed), encoding="utf-8")
    errs_seed = v_mod.verify_report(rep_p, repo_root=ws_seed)
    assert any("ground-truth validation failed" in e and "bool" in e for e in errs_seed)


def test_t5_wb_25_report_verifier_rejects_empty_frozen_at_utc_and_prefreeze_test_runs_in_freeze_json(
    request: pytest.FixtureRequest,
    mini_if_template: Path,
    tmp_path: Path,
) -> None:
    real_p, _, _ = _load_real_geniesim(request)
    v_mod = _load_real_script_module(request, "wb_verify_report_25", "scripts/verify_if_report_metrics.py")
    gt_clean = v_mod.load_ground_truth(repo_root=mini_if_template)
    rep_p = tmp_path / "rep_frz.md"
    rep_p.write_text(_render_full_7table_report(gt_clean, real_p), encoding="utf-8")

    base_frz = json.loads((mini_if_template / "runs" / "geniesim_if_manifest_freeze.json").read_text(encoding="utf-8"))
    for label, patch in (
        ("empty_utc", {"frozen_at_utc": ""}),
        ("local_runs", {"local_test_runs_before_freeze": ["runs/geniesim_if_test_noskills/ep_leak"]}),
        ("vm_runs", {"vm_test_runs_before_freeze": ["vm_test_leak_01"]}),
    ):
        bad_frz = tmp_path / f"frz_{label}.json"
        bad_frz.write_text(json.dumps({**base_frz, **patch}), encoding="utf-8")
        errs = v_mod.verify_report(rep_p, repo_root=mini_if_template, freeze_json=bad_frz)
        assert any("ground-truth validation failed" in e for e in errs), f"{label} escaped: {errs}"


def test_t5_wb_26_report_verifier_pertask_negative_instance_ids_and_summary_footer_paired_count(
    request: pytest.FixtureRequest,
    mini_if_template: Path,
    tmp_path: Path,
) -> None:
    real_p, _, _ = _load_real_geniesim(request)
    v_mod = _load_real_script_module(request, "wb_verify_report_26", "scripts/verify_if_report_metrics.py")
    gt = v_mod.load_ground_truth(repo_root=mini_if_template)
    base_md = _render_full_7table_report(gt, real_p)

    neg_iids_p = tmp_path / "neg_iids.md"
    neg_iids_p.write_text(
        base_md.replace("| `g2op_if_pick_billiards_color` | `test` | `6, 18` |", "| `g2op_if_pick_billiards_color` | `test` | `-6, -18` |", 1),
        encoding="utf-8",
    )
    errs_neg = v_mod.verify_report(neg_iids_p, ground_truth=gt)
    assert any("[-6, -18]" in e for e in errs_neg), f"Missed negative IIDs: {errs_neg}"

    bad_footer_p = tmp_path / "bad_footer.md"
    bad_footer_p.write_text(base_md.replace("| `test` | `20 paired` |", "| `test` | `99 paired` |", 1), encoding="utf-8")
    errs_footer = v_mod.verify_report(bad_footer_p, ground_truth=gt)
    assert any("paired episodes" in e for e in errs_footer), f"Missed tampered paired count: {errs_footer}"


def test_t5_wb_27_report_verifier_headline_prose_solve_ratios_and_require_all_live_tables_flag(
    request: pytest.FixtureRequest,
    mini_if_template: Path,
    tmp_path: Path,
) -> None:
    real_p, _, _ = _load_real_geniesim(request)
    v_mod = _load_real_script_module(request, "wb_verify_report_27", "scripts/verify_if_report_metrics.py")
    gt = v_mod.load_ground_truth(repo_root=mini_if_template)
    full_md = _render_full_7table_report(gt, real_p)

    ok_p = tmp_path / "full_7tbl_ok.md"
    ok_p.write_text(full_md, encoding="utf-8")
    assert v_mod.main(["--repo-root", str(mini_if_template), "--report", str(ok_p), "--require-all-live-tables"]) == 0

    for label, old_tok, new_tok in (
        ("headline_test_ratio", "from `10/20` (`50.0%`) to `20/20`", "from `10/20` (`50.0%`) to `19/20`"),
        ("headline_comb_ratio", "from `20/40` (`50.0%`) to `40/40`", "from `20/40` (`50.0%`) to `37/40`"),
    ):
        bad_prose_p = tmp_path / f"{label}.md"
        bad_prose_p.write_text(full_md.replace(old_tok, new_tok, 1), encoding="utf-8")
        errs_prose = v_mod.verify_report(bad_prose_p, ground_truth=gt)
        assert any("Prose " in e for e in errs_prose), f"{label} escaped prose check: {errs_prose}"

    # Drop Table 1.2 (Split Spec) and Table 2.5 (Paired Train): default passes, --require-all-live-tables fails
    no_t12 = full_md.split("### 1.2 Canonical", 1)[0] + "## 2. Quantitative Results" + full_md.split("## 2. Quantitative Results", 1)[1]
    no_t12_p = tmp_path / "no_t12.md"
    no_t12_p.write_text(no_t12, encoding="utf-8")
    assert v_mod.verify_report(no_t12_p, ground_truth=gt, require_all_live_tables=False) == []
    assert v_mod.main(["--repo-root", str(mini_if_template), "--report", str(no_t12_p), "--require-all-live-tables"]) == 1

    no_t25 = full_md.split("### 2.5 Paired Episode Breakdown", 1)[0] + "## 3. Frozen Skills Inventory" + full_md.split("## 3. Frozen Skills Inventory", 1)[1]
    no_t25_p = tmp_path / "no_t25.md"
    no_t25_p.write_text(no_t25, encoding="utf-8")
    assert v_mod.verify_report(no_t25_p, ground_truth=gt, require_all_live_tables=False) == []
    assert v_mod.main(["--repo-root", str(mini_if_template), "--report", str(no_t25_p), "--require-all-live-tables"]) == 1


def test_t5_wb_28_helpers_report_verifier_word_bounds_lock_and_validates_6col_pertask_e2e_delta(
    complete_mock_repo: Path,
) -> None:
    runs_dir = complete_mock_repo / "runs"
    base_rep = H.make_synthetic_report_markdown(runs_dir, orientation="A")
    assert H.verify_report_against_runs(base_rep, runs_dir) == []

    # Strip all manifest/freeze/locked words while keeping g2op_if_pick_block_* ("lock" substring inside "block")
    stripped_lock = re.sub(r"\b(?:manifest(?:\.json)?|geniesim_if_manifest_freeze(?:\.json)?|freeze|frozen|locked|lock)\b", "pinned", base_rep, flags=re.I)
    assert "pick_block_color" in stripped_lock
    errs_lock = H.verify_report_against_runs(stripped_lock, runs_dir)
    assert any("manifest.json freeze" in e for e in errs_lock), f"'block' bypassed freeze word check: {errs_lock}"

    # Flip +50.0 pp -> -50.0 pp in the 6-column Per-Task table (where ns_prog_col is also present!)
    per_task_head, per_task_tail = base_rep.split("## Held-Out Test Per-Task Comparison", 1)
    corrupted_6col = per_task_head + "## Held-Out Test Per-Task Comparison" + per_task_tail.replace("+50.0 pp", "-50.0 pp", 1)
    errs_6col = H.verify_report_against_runs(corrupted_6col, runs_dir)
    assert any("per-task test" in e and "delta" in e for e in errs_6col), f"Skipped 6-col per-task delta: {errs_6col}"


def test_t5_wb_29_helpers_report_verifier_rejects_negative_solve_fractions_and_wiped_or_negative_steps_turns(
    complete_mock_repo: Path,
) -> None:
    runs_dir = complete_mock_repo / "runs"
    rep_a = H.make_synthetic_report_markdown(runs_dir, orientation="A")
    rep_b = H.make_synthetic_report_markdown(runs_dir, orientation="B")
    gt = H.compute_runs_ground_truth(runs_dir)
    te_sk = gt["test_skills"]
    te_ns = gt["test_noskills"]

    neg_frac = rep_a.replace(f"{te_sk['solved']} / 20", f"-{te_sk['solved']} / 20", 1)
    assert any("solve count" in e for e in H.verify_report_against_runs(neg_frac, runs_dir))

    wiped_steps_a = rep_a.replace(
        f"| Mean Sim Steps | {te_ns['mean_steps']:.1f} | {te_sk['mean_steps']:.1f} |",
        f"| Mean Sim Steps | — | -{te_sk['mean_steps']:.1f} |",
        1,
    )
    errs_steps_a = H.verify_report_against_runs(wiped_steps_a, runs_dir)
    assert sum(1 for e in errs_steps_a if "steps" in e) >= 2

    neg_turns_a = rep_a.replace(
        f"| Mean LLM Turns | {te_ns['mean_turns']:.2f} |",
        f"| Mean LLM Turns | -{te_ns['mean_turns']:.2f} |",
        1,
    )
    assert any("turns" in e for e in H.verify_report_against_runs(neg_turns_a, runs_dir))

    wiped_turns_b = rep_b.replace(
        f"| {te_ns['mean_steps']:.1f} | {te_ns['mean_turns']:.2f} |",
        "| N/A | N/A |",
        1,
    )
    errs_b = H.verify_report_against_runs(wiped_turns_b, runs_dir)
    assert any("steps" in e for e in errs_b) and any("turns" in e for e in errs_b)


def test_t5_wb_30_run_optional_cli_script_enforces_no_bytecode_and_e2e_ast_hygiene(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    this_file = Path(__file__)
    t5_tree = ast.parse(this_file.read_text(encoding="utf-8"), filename=str(this_file))
    assert sum(1 for n in ast.walk(t5_tree) if isinstance(n, ast.Try)) == 0

    for tier_py in sorted(H.E2E_DIR.glob("test_tier*.py")):
        tier_tree = ast.parse(tier_py.read_text(encoding="utf-8"), filename=str(tier_py))
        for fn in [n for n in tier_tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]:
            assert sum(1 for sub in ast.walk(fn) if isinstance(sub, ast.ExceptHandler)) == 0

    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    probe_dir = tmp_path / "bytecode_probe"
    probe_dir.mkdir()
    (probe_dir / "imported_mod.py").write_text("MAGIC_VAL = 17\n", encoding="utf-8")
    cli_script = probe_dir / "verify_no_pyc.py"
    cli_script.write_text(
        "import os, sys, imported_mod\n"
        "assert sys.dont_write_bytecode is True\n"
        "assert os.environ.get('PYTHONDONTWRITEBYTECODE') == '1'\n"
        "assert imported_mod.MAGIC_VAL == 17\n"
        "print('NO_BYTECODE_VERIFIED')\n",
        encoding="utf-8",
    )
    proc = H.run_optional_cli_script(cli_script, cwd=probe_dir)
    assert proc.returncode == 0, f"CLI probe failed: {proc.stderr}"
    assert "NO_BYTECODE_VERIFIED" in proc.stdout
    assert list(probe_dir.rglob("*.pyc")) == []
    assert list(probe_dir.rglob("__pycache__")) == []
