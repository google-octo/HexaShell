"""Comprehensive unit, hermetic, HTTP Range, immutability, and mutation-rejection tests for M4 (F8 & F9)."""

from __future__ import annotations

import ast
import concurrent.futures
import hashlib
import html as html_mod
from html.parser import HTMLParser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import urllib.parse
import urllib.request

import pytest

from hexashell.benches.geniesim import protocol as P
from scripts import build_if_episode_explorer as B
from scripts import verify_if_report_metrics as V
from scripts.lint_skills import compute_manifest

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
SKILLS_DIR = ROOT / "skills" / "geniesim"
REPORT_PATH = ROOT / "hexashell_geniesim_if_report.md"
LIVE_GALLERY_BASE = "http://ski-sugnet.c.googlers.com:18765"

EXPECTED_MANIP_HTML_SHA = "9cc1f08e0d6d68e4595c85fc79513d4416e2e9e454fac0104a2add237cd6f751"
EXPECTED_MANIP_CAT_SHA = "e32f65fe91fbee8af1993597b55686aaba77f9e91ca5678142d8812bfa0c7aa3"
EXPECTED_MANIFEST_SHA = "8a04469c0b2ee859f578878a4017e6dd6a596d75529a23a2436fff1d32f22295"
EXPECTED_FREEZE_SHA = "d5ada073677c20c78c49c3051af013865b45eec66ac76420dc385275e3e8b2fc"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _HtmlMediaScanner(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.attrs: list[tuple[str, str, str]] = []
        self.video_paths: list[str] = []
        self.skill_blocks: dict[str, str] = {}
        self._active_skill_sub: str | None = None
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        ad = {k: (v or "") for k, v in attrs}
        for k in ("src", "href", "poster"):
            if k in ad:
                self.attrs.append((tag, k, ad[k]))
        if tag == "video" and "data-video-path" in ad:
            self.video_paths.append(ad["data-video-path"])
        if tag == "pre" and "skill-verbatim" in ad.get("class", "") and ad.get("data-sub-task"):
            self._active_skill_sub = ad["data-sub-task"]
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._active_skill_sub is not None:
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "pre" and self._active_skill_sub is not None:
            self.skill_blocks[self._active_skill_sub] = "".join(self._buf)
            self._active_skill_sub = None
            self._buf = []


def _make_hermetic_if_repo(root: Path) -> None:
    """Create a complete synthetic 10-task (1 ep/task/split) IF repository in `root`."""
    runs = root / "runs"
    skills = root / "skills" / "geniesim"
    demo_vids = runs / "geniesim_if_demo_videos"
    demo_kfs = runs / "geniesim_if_demo_keyframes"
    skills.mkdir(parents=True, exist_ok=True)
    demo_vids.mkdir(parents=True, exist_ok=True)
    demo_kfs.mkdir(parents=True, exist_ok=True)

    # Sentinel Manipulation files that must never be touched
    (runs / "episode_explorer.html").write_text("MANIP_SENTINEL_HTML\n", encoding="utf-8")
    (runs / "episodes_catalog.json").write_text('{"sentinel": true}\n', encoding="utf-8")

    if_skill_shas: dict[str, str] = {}
    demo_index: dict[str, dict[str, object]] = {}

    for idx, task_key in enumerate(P.IF_TASKS):
        meta = P.TASKS[task_key]
        sub = str(meta["sub_task"])
        ds = str(meta["dataset"])

        # Skill file
        md_text = (
            f"# {sub}\n\n"
            "## Judging\n- Lift target cleanly with instructed arm (2 eps, 24 demos).\n\n"
            "## Flow\n1. Measure target and lift `by=(0, 0, 0.22)` (2 eps, 24 demos).\n\n"
            "## Verified parameters\n- `grasp_z = t.on_z + 0.02` (2 eps, 24 demos).\n\n"
            "## Common failures and fixes\n- Check `dr.ok` explicitly (2 eps).\n\n"
            "## Typical step costs\n- Completes in `120` steps across `2` turns (2 eps, 24 demos).\n"
        )
        sk_path = skills / f"{sub}.md"
        sk_path.write_text(md_text, encoding="utf-8")
        if_skill_shas[f"{sub}.md"] = _sha256(sk_path)

        # Demo video + keyframes
        ds_dir = demo_vids / ds
        ds_dir.mkdir(parents=True, exist_ok=True)
        mp4_file = ds_dir / "episode_000000_mosaic.mp4"
        mp4_file.write_bytes(b"\x00\x00\x00\x18ftypmp42syntheticdemo" + bytes([idx]))
        rel_mp4 = f"geniesim_if_demo_videos/{ds}/episode_000000_mosaic.mp4"
        kf_entry = {
            "task": task_key,
            "sub_task": sub,
            "dataset": ds,
            "demos_analyzed": 4,
            "frames_median": 120,
            "frames_range": [100, 140],
            "duration_s_range": [3.3, 4.7],
            "active_arm_counts": {"left": 2, "right": 2, "both": 0},
            "sample_demo_videos": [rel_mp4],
        }
        demo_index[ds] = kf_entry
        (demo_kfs / f"{ds}_keyframes.json").write_text(
            json.dumps(
                {
                    **kf_entry,
                    "episodes": [
                        {
                            "episode_index": 0,
                            "high_level_instruction": f"Synthetic demo for {sub}",
                            "frames": 120,
                            "duration_s": 4.0,
                            "active_arms": ["left"],
                            "events": [{"frame": 30, "tag": "grasp_close", "left_opening": 0.3}],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    (demo_kfs / "index.json").write_text(json.dumps(demo_index), encoding="utf-8")
    manifest = compute_manifest(skills)
    manifest_path = skills / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    m_sha = _sha256(manifest_path)

    freeze_payload = {
        "frozen_at_utc": "2026-11-19T00:10:16Z",
        "manifest_path": "skills/geniesim/manifest.json",
        "manifest_sha256": m_sha,
        "if_skill_sha256": if_skill_shas,
        "local_test_runs_before_freeze": [],
        "vm_test_runs_before_freeze": [],
    }
    (runs / "geniesim_if_manifest_freeze.json").write_text(
        json.dumps(freeze_payload, indent=2) + "\n", encoding="utf-8"
    )

    # Populate 4 rollout pass directories + non-episode entries to ensure strict filtering
    for sub_dir, split_name, sk_flag, seed in (
        ("geniesim_if_train_noskills", "train", False, 100),
        ("geniesim_if_train_skills", "train", True, 100),
        ("geniesim_if_test_noskills", "test", False, 1),
        ("geniesim_if_test_skills", "test", True, 1),
    ):
        pdir = runs / sub_dir
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "geniesim_output").mkdir(exist_ok=True)
        (pdir / "demo_videos_h264").mkdir(exist_ok=True)
        (pdir / "review_gallery.html").write_text("<html>ignore</html>", encoding="utf-8")
        (pdir / "video_manifest.json").write_text("{}", encoding="utf-8")

        for idx, task_key in enumerate(P.IF_TASKS):
            sub = str(P.TASKS[task_key]["sub_task"])
            iid = P.IF_STRATIFIED_EVAL_INSTANCES[split_name][task_key][0]
            ep_dir = pdir / f"{sub}_i{iid}_s{seed}-20261119T0100{idx:02d}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            solved = True if sk_flag else (idx % 2 == 0)
            prog = 1.0 if solved else 0.5
            res = {
                "bench": "geniesim",
                "task": task_key,
                "sub_task_name": sub,
                "scene_instance_id": iid,
                "seed": seed,
                "split": split_name,
                "instruction": f"Pick target for {sub} instance {iid}",
                "success": solved,
                "progress": prog,
                "step": 110 + idx + (0 if sk_flag else 20),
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
                    "duration": 50.0 + idx,
                },
                "end": "episode_over",
                "turns": 2 if sk_flag else 4,
                "cells": 2 if sk_flag else 4,
                "seconds": 52.0 + idx,
                "gateway_lost_s": 0.0,
                "tokens": {
                    "prompt": 10000 + 100 * idx,
                    "completion": 500 + 10 * idx,
                    "cached": 4000,
                    "reasoning": 50,
                },
                "settings": {"model": "google/gemini-4-carbon", "skills": sk_flag},
                "card": {"task": task_key, "sub_task": sub, "skill": sk_flag},
            }
            (ep_dir / "result.json").write_text(json.dumps(res), encoding="utf-8")
            (ep_dir / "rollout_tiled.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42rollout")
            cell = {
                "cell": 1,
                "turn": 1,
                "step_before": 0,
                "step_after": res["step"],
                "seconds": 4.2,
                "code": "print('</script> safe test')",
                "output": "ok </script>",
                "error": None,
                "calls": [{"name": "find", "args": "'head', 'block'"}],
            }
            (ep_dir / "cells.jsonl").write_text(json.dumps(cell) + "\n", encoding="utf-8")


def _render_report_from_ground_truth(gt: dict[str, object], *, transposed_agg: bool = False) -> str:
    """Render a consistent Markdown report (Orientation A or Orientation B) from `gt`."""
    aggs = gt["aggregates"]  # type: ignore[index]
    per_task = gt["per_task"]  # type: ignore[index]
    pairs = gt["pairs"]  # type: ignore[index]
    skills_inv = gt["skills_inventory"]  # type: ignore[index]
    m_sha = gt["manifest_sha256"]  # type: ignore[index]
    frz_utc = gt["frozen_at_utc"]  # type: ignore[index]

    lines = [
        "# Synthetic GenieSim IF Report",
        "",
        f"Pre-test manifest `skills/geniesim/manifest.json` (`manifest_sha256: {m_sha}`) frozen at `{frz_utc}`.",
        "",
        "## 2. Quantitative Results",
        "",
        "### 2.1 Aggregate Performance Summary",
        "",
    ]
    if not transposed_agg:
        lines.extend(
            [
                "| Evaluation Split & Condition | Episodes | E2E Solve Rate | Mean Stage Progress | Mean Steps | Mean Turns | Mean Wall Time result.seconds (s) | Mean ADER Duration verdict.duration (s) | Total Tokens |",
                "|---|---:|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for label, sp, cd in (
            ("Held-Out Test (split=test, seed=1, skills=false)", "test", "noskills"),
            ("Held-Out Test (split=test, seed=1, skills=true)", "test", "skills"),
            ("Held-Out Test Skill Delta (With vs. Without)", "test", "delta"),
            ("Training Split (split=train, seed=100, skills=false)", "train", "noskills"),
            ("Training Split (split=train, seed=100, skills=true)", "train", "skills"),
            ("Training Split Skill Delta (With vs. Without)", "train", "delta"),
            ("Combined All Splits (40 episodes, skills=false)", "combined", "noskills"),
            ("Combined All Splits (40 episodes, skills=true)", "combined", "skills"),
            ("Combined Skill Delta (With vs. Without)", "combined", "delta"),
        ):
            e = aggs[(sp, cd)]
            if cd == "delta":
                lines.append(
                    f"| {label} | {e['episodes']} | {e['solved_delta']:+d}/{e['episodes']} ({e['solve_rate_delta_pp']:+.1f} pp) "
                    f"| {e['stage_progress_delta_pp']:+.2f} pp | {e['mean_steps_delta']:+.2f} | {e['mean_turns_delta']:+.2f} "
                    f"| {e['mean_wall_seconds_delta']:+.2f} | {e['mean_verdict_duration_delta']:+.2f} | {e['total_tokens_delta']:+d} |"
                )
            else:
                lines.append(
                    f"| {label} | {e['episodes']} | {e['solved']}/{e['episodes']} ({e['solve_rate_pct']:.1f}%) "
                    f"| {e['stage_progress_pct']:.2f}% | {e['mean_steps']:.2f} | {e['mean_turns']:.2f} "
                    f"| {e['mean_wall_seconds']:.2f} | {e['mean_verdict_duration']:.2f} | {e['total_tokens']:,} |"
                )
    else:
        cols = [
            ("Held-Out Test (skills=false)", ("test", "noskills")),
            ("Held-Out Test (skills=true)", ("test", "skills")),
            ("Held-Out Test Skill Delta", ("test", "delta")),
            ("Training Split (skills=false)", ("train", "noskills")),
            ("Training Split (skills=true)", ("train", "skills")),
            ("Combined All Splits (skills=false)", ("combined", "noskills")),
            ("Combined All Splits (skills=true)", ("combined", "skills")),
        ]
        lines.append("| Metric | " + " | ".join(c[0] for c in cols) + " |")
        lines.append("|---|" + "|".join("---:" for _ in cols) + "|")
        for row_lbl, fn in (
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
                "Total Tokens",
                lambda cd, e: f"{e['total_tokens_delta']:+d}" if cd == "delta" else f"{e['total_tokens']:,}",
            ),
        ):
            cells = [fn(sp_cd[1], aggs[sp_cd]) for _, sp_cd in cols]
            lines.append(f"| {row_lbl} | " + " | ".join(cells) + " |")

    for sp_name, sec_num in (("test", "2.2"), ("train", "2.3")):
        lines.extend(
            [
                "",
                f"### {sec_num} Per-Task Performance (split={sp_name})",
                "",
                "| Task | Split | Without Skills (skills=false) E2E Solve Rate | With Skills (skills=true) E2E Solve Rate | Without Skills (skills=false) Stage Progress | With Skills (skills=true) Stage Progress | Without Skills (skills=false) Mean Steps | With Skills (skills=true) Mean Steps | Without Skills (skills=false) Mean Turns | With Skills (skills=true) Mean Turns |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for task_key in P.IF_TASKS:
            rec = per_task[sp_name][task_key]
            no, sk = rec["noskills"], rec["skills"]
            lines.append(
                f"| `{task_key}` | `{sp_name}` | {no['solved']}/{no['episodes']} ({no['solve_rate_pct']:.1f}%) "
                f"| {sk['solved']}/{sk['episodes']} ({sk['solve_rate_pct']:.1f}%) | {no['stage_progress_pct']:.2f}% "
                f"| {sk['stage_progress_pct']:.2f}% | {no['mean_steps']:.2f} | {sk['mean_steps']:.2f} "
                f"| {no['mean_turns']:.2f} | {sk['mean_turns']:.2f} |"
            )

    lines.extend(
        [
            "",
            "### 2.4 Paired Held-Out Test Episode Breakdown (split=test)",
            "",
            "| Task | Split | Instance ID | Instruction | Without Skills (skills=false) E2E | With Skills (skills=true) E2E | Without Skills (skills=false) Stage Progress | With Skills (skills=true) Stage Progress | Without Skills (skills=false) Steps | With Skills (skills=true) Steps | Without Skills (skills=false) Turns | With Skills (skills=true) Turns |",
            "|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for (t_key, iid), pr in pairs["test"].items():
        no, sk = pr["noskills"], pr["skills"]
        lines.append(
            f"| `{t_key}` | `test` | {iid} | {no['instruction']} | {'PASS' if no['success'] else 'FAIL'} "
            f"| {'PASS' if sk['success'] else 'FAIL'} | {no['progress_pct']:.2f}% | {sk['progress_pct']:.2f}% "
            f"| {no['step']} | {sk['step']} | {no['turns']} | {sk['turns']} |"
        )

    lines.extend(
        [
            "",
            "### 3.1 Frozen Skills Inventory",
            "",
            "| Task | Skill File | Lines | Locked SHA-256 Digest |",
            "|---|---|---:|---|",
        ]
    )
    for fname, info in skills_inv.items():
        lines.append(f"| `{info['task']}` | `skills/geniesim/{fname}` | {info['lines']} | `{info['sha256']}` |")

    return "\n".join(lines) + "\n"


def test_manip_visualizer_and_frozen_artifacts_byte_identical(tmp_path: Path) -> None:
    manip_html = RUNS / "episode_explorer.html"
    manip_cat = RUNS / "episodes_catalog.json"
    manifest = SKILLS_DIR / "manifest.json"
    freeze = RUNS / "geniesim_if_manifest_freeze.json"

    assert manip_html.stat().st_size == 6_112_915
    assert manip_cat.stat().st_size == 7_126_580
    assert _sha256(manip_html) == EXPECTED_MANIP_HTML_SHA
    assert _sha256(manip_cat) == EXPECTED_MANIP_CAT_SHA
    assert _sha256(manifest) == EXPECTED_MANIFEST_SHA
    assert _sha256(freeze) == EXPECTED_FREEZE_SHA

    with pytest.raises(ValueError, match="immutable Manipulation"):
        B.write_if_explorer(
            repo_root=tmp_path,
            output_html=tmp_path / "episode_explorer.html",
            output_catalog=tmp_path / "if_episodes_catalog.json",
        )
    with pytest.raises(ValueError, match="immutable Manipulation"):
        B.write_if_explorer(
            repo_root=tmp_path,
            output_html=tmp_path / "if_episode_explorer.html",
            output_catalog=tmp_path / "episodes_catalog.json",
        )


def test_hermetic_build_if_episode_explorer_preserves_manip_and_ignores_non_episode_entries(
    tmp_path: Path,
) -> None:
    _make_hermetic_if_repo(tmp_path)
    before_html = (tmp_path / "runs" / "episode_explorer.html").read_bytes()
    before_cat = (tmp_path / "runs" / "episodes_catalog.json").read_bytes()

    rc = B.main(["--repo-root", str(tmp_path)])
    assert rc == 0

    assert (tmp_path / "runs" / "episode_explorer.html").read_bytes() == before_html
    assert (tmp_path / "runs" / "episodes_catalog.json").read_bytes() == before_cat

    cat = json.loads((tmp_path / "runs" / "if_episodes_catalog.json").read_text(encoding="utf-8"))
    doc = (tmp_path / "runs" / "if_episode_explorer.html").read_text(encoding="utf-8")
    assert len(cat["episodes"]) == 40
    assert len(cat["demo_videos"]) == 10
    assert len(cat["skills"]) == 10
    assert doc.count("</script>") == 1
    assert "\\u003c/script>" in doc
    m_cat = re.search(r"const CATALOG = (\{.*\});", doc)
    assert m_cat is not None
    assert json.loads(m_cat.group(1)) == cat


def test_if_episodes_catalog_80_episodes_40_demos_10_skills_and_zero_xyz() -> None:
    cat_path = RUNS / "if_episodes_catalog.json"
    assert cat_path.is_file()
    raw_cat_text = cat_path.read_text(encoding="utf-8")
    cat = json.loads(raw_cat_text)

    assert "problems_step_out" not in raw_cat_text
    assert len(cat["episodes"]) == 80
    assert len(cat["demo_videos"]) == 40
    assert len(cat["skills_markdown"]) == 10
    assert len(cat["skills"]) == 10
    assert len(cat["train_slots"]) == 20
    assert len(cat["test_slots"]) == 20

    # Verify split coverage sums to 309 = 75 + 75 + 159
    sr = cat["split_reference"]
    assert len(sr) == 10
    assert sum(x["num_instances"] for x in sr) == 309
    assert sum(len(x["train_allowed"]) for x in sr) == 75
    assert sum(len(x["val_allowed"]) for x in sr) == 75
    assert sum(len(x["test_allowed"]) for x in sr) == 159

    # Verify all 10 datasets including pick_billards_color_500 and pick_follow_logic_(or)_500 have 4 demos & 0 XYZ keys
    demo_ds_counts: dict[str, int] = {}
    demo_blob = json.dumps(cat["demo_videos"]) + json.dumps(cat["demo_index"])
    assert not B.FORBIDDEN_DEMO_KEY_RE.search(demo_blob)
    for d in cat["demo_videos"]:
        demo_ds_counts[d["dataset"]] = demo_ds_counts.get(d["dataset"], 0) + 1
    assert demo_ds_counts["pick_billards_color_500"] == 4
    assert demo_ds_counts["pick_follow_logic_(or)_500"] == 4
    assert all(v == 4 for v in demo_ds_counts.values()) and len(demo_ds_counts) == 10

    # Verify pick_common_sense i=0 train_noskills success=False vs progress=1.0 edge case
    pcs_train_no = [
        e
        for e in cat["episodes"]
        if e["sub_task"] == "pick_common_sense"
        and e["scene_instance_id"] == 0
        and e["split"] == "TRAIN"
        and not e["skills"]
    ]
    assert len(pcs_train_no) == 1
    assert pcs_train_no[0]["success"] is False
    assert pcs_train_no[0]["progress"] == 1.0
    assert any(t["code"] == "E2E_DROP_AFTER_STAGE" for t in pcs_train_no[0]["tags"])

    pcs_slot = next(
        s for s in cat["train_slots"] if s["sub_task"] == "pick_common_sense" and s["iid"] == 0
    )
    assert pcs_slot["e2e_gained"] is True

    # Verify verbatim 10 skills and freeze metadata
    assert cat["manifest_freeze"]["manifest_sha256"] == EXPECTED_MANIFEST_SHA
    assert cat["manifest_freeze"]["freeze_json_sha256"] == EXPECTED_FREEZE_SHA
    assert cat["manifest_freeze"]["frozen_at_utc"] == "2026-11-19T00:10:16Z"
    assert cat["manifest_freeze"]["verified_manifest_match"] is True
    for sub, md in cat["skills_markdown"].items():
        assert md == (SKILLS_DIR / f"{sub}.md").read_text(encoding="utf-8")


def test_if_episodes_catalog_cells_pictures_and_frames_populated() -> None:
    cat = json.loads((RUNS / "if_episodes_catalog.json").read_text(encoding="utf-8"))
    total_cells = 0
    total_pics = 0
    total_frames = 0

    for ep in cat["episodes"]:
        assert len(ep["cells"]) >= 1
        total_cells += len(ep["cells"])
        total_pics += len(ep["pictures"])
        total_frames += len(ep["frames"])

        for rel in (
            ep["videos"]["tiled_mp4"],
            ep["videos"]["head_webm"],
            ep["videos"]["left_wrist_webm"],
            ep["videos"]["right_wrist_webm"],
            ep["videos"]["demo_mp4"],
        ):
            assert rel is not None
            assert "#" not in rel and "%" not in rel and not rel.startswith("/")
            assert (RUNS / rel).is_file()

        for pic_rel in ep["pictures"]:
            assert "#" not in pic_rel and (RUNS / pic_rel).is_file()
        for fr_rel in ep["frames"]:
            assert "#" not in fr_rel and (RUNS / fr_rel).is_file()
        for c in ep["cells"]:
            assert isinstance(c["code"], str) and len(c["code"]) > 0
            assert c["step_after"] >= c["step_before"]
            for cam_rel in c["frames"].values():
                assert (RUNS / cam_rel).is_file()

    assert total_cells == 289
    assert total_pics > 300
    assert total_frames > 300


def test_if_episode_explorer_html_self_contained_catalog_parity_and_preview_fragment() -> None:
    html_path = RUNS / "if_episode_explorer.html"
    cat = json.loads((RUNS / "if_episodes_catalog.json").read_text(encoding="utf-8"))
    doc = html_path.read_text(encoding="utf-8")

    assert doc.startswith("<!DOCTYPE html>")
    assert "problems_step_out" not in doc
    assert not re.search(r'<(?:script|link|img)\b[^>]+(?:src|href)=["\']https?://', doc, re.I)

    m = re.search(r"const CATALOG = (\{.*\});", doc)
    assert m is not None
    assert json.loads(m.group(1)) == cat

    # Check #t=0.2 preview fragment and loadedmetadata seek handler
    assert "#t=0.2" in doc
    assert "v.currentTime = 0.2" in doc

    scanner = _HtmlMediaScanner()
    scanner.feed(doc)
    assert len(scanner.attrs) > 400
    for _, attr_name, val in scanner.attrs:
        if attr_name == "href" and val.startswith("#"):
            continue
        clean = urllib.parse.urldefrag(val)[0]
        assert clean and (RUNS / clean).is_file()

    # All 120 unique MP4s (40 demos + 80 rollouts) pre-rendered in <video> tags
    expected_120 = {d["video_path"] for d in cat["demo_videos"]} | {
        e["videos"]["tiled_mp4"] for e in cat["episodes"]
    }
    assert len(expected_120) == 120
    assert expected_120.issubset(set(scanner.video_paths))

    # All 10 verbatim skills pre-rendered in <pre class="code-block skill-verbatim">
    assert len(scanner.skill_blocks) == 10
    for sub, rendered_txt in scanner.skill_blocks.items():
        disk_txt = (SKILLS_DIR / f"{sub}.md").read_text(encoding="utf-8")
        assert html_mod.unescape(rendered_txt) == disk_txt


def test_live_18765_html_and_catalog_http_200() -> None:
    for rel_name in ("if_episode_explorer.html", "if_episodes_catalog.json", "episode_explorer.html"):
        disk_size = (RUNS / rel_name).stat().st_size
        with urllib.request.urlopen(f"{LIVE_GALLERY_BASE}/{rel_name}", timeout=5) as resp:
            body = resp.read()
            assert resp.status == 200
            assert resp.headers.get("Accept-Ranges") == "bytes"
            assert len(body) == disk_size


def _probe_head_and_206_head_tail(rel_path: str, *, encode_parens: bool = False) -> None:
    disk_file = RUNS / rel_path
    size = disk_file.stat().st_size
    disk_bytes = disk_file.read_bytes()
    url_rel = rel_path.replace("(", "%28").replace(")", "%29") if encode_parens else rel_path
    url = f"{LIVE_GALLERY_BASE}/{url_rel}"

    head_req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(head_req, timeout=5) as h_resp:
        assert h_resp.status == 200
        assert int(h_resp.headers["Content-Length"]) == size

    head_end = min(1023, size - 1)
    r1 = urllib.request.Request(url, headers={"Range": f"bytes=0-{head_end}"})
    with urllib.request.urlopen(r1, timeout=5) as resp1:
        assert resp1.status == 206
        assert resp1.read() == disk_bytes[: head_end + 1]

    tail_start = max(0, size - 1024)
    r2 = urllib.request.Request(url, headers={"Range": f"bytes={tail_start}-{size - 1}"})
    with urllib.request.urlopen(r2, timeout=5) as resp2:
        assert resp2.status == 206
        assert resp2.read() == disk_bytes[tail_start:size]


def test_live_18765_all_40_demo_mp4s_http_200_and_206_raw_and_encoded() -> None:
    cat = json.loads((RUNS / "if_episodes_catalog.json").read_text(encoding="utf-8"))
    demo_rels = [d["video_path"] for d in cat["demo_videos"]]
    assert len(demo_rels) == 40

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(_probe_head_and_206_head_tail, demo_rels))

    or_rels = [r for r in demo_rels if "pick_follow_logic_(or)_500" in r]
    assert len(or_rels) == 4
    for r in or_rels:
        _probe_head_and_206_head_tail(r, encode_parens=True)


def test_live_18765_all_80_rollout_mp4s_and_sampled_jpegs_http_200_and_206() -> None:
    cat = json.loads((RUNS / "if_episodes_catalog.json").read_text(encoding="utf-8"))
    rollout_rels = [e["videos"]["tiled_mp4"] for e in cat["episodes"]]
    assert len(rollout_rels) == 80

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(_probe_head_and_206_head_tail, rollout_rels))

    sampled_jpegs: list[str] = []
    for iter_id in ("if_train_noskills", "if_train_skills", "if_test_noskills", "if_test_skills"):
        ep = next(e for e in cat["episodes"] if e["iter_id"] == iter_id and e["pictures"] and e["frames"])
        sampled_jpegs.append(ep["pictures"][0])
        sampled_jpegs.append(ep["frames"][0])

    for jpg_rel in sampled_jpegs:
        expected = (RUNS / jpg_rel).read_bytes()
        with urllib.request.urlopen(f"{LIVE_GALLERY_BASE}/{jpg_rel}", timeout=5) as resp:
            assert resp.status == 200
            assert "image/jpeg" in (resp.headers.get("Content-Type") or "")
            assert resp.read() == expected


def test_hermetic_loopback_range_server_serves_if_explorer_and_media(
    request: pytest.FixtureRequest,
) -> None:
    class _LocalRangeHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            super().__init__(*args, directory=str(RUNS), **kwargs)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def send_head(self):  # type: ignore[no-untyped-def]
            path = Path(self.translate_path(self.path))
            if not path.is_file():
                self.send_error(404)
                return None
            rng = self.headers.get("Range")
            size = path.stat().st_size
            if rng:
                m = re.match(r"bytes=(\d+)-(\d+)", rng)
                if m:
                    start, end = int(m.group(1)), min(int(m.group(2)), size - 1)
                    f = path.open("rb")
                    f.seek(start)
                    self._slice_len = end - start + 1
                    self.send_response(206)
                    self.send_header("Content-Type", self.guess_type(str(path)))
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(self._slice_len))
                    self.end_headers()
                    return f
            self._slice_len = None
            return super().send_head()

        def copyfile(self, source, outputfile) -> None:  # type: ignore[no-untyped-def]
            limit = getattr(self, "_slice_len", None)
            if limit is None:
                super().copyfile(source, outputfile)
            else:
                outputfile.write(source.read(limit))

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _LocalRangeHandler)
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    request.addfinalizer(lambda: (httpd.shutdown(), httpd.server_close(), th.join(timeout=3)))

    with urllib.request.urlopen(
        f"http://127.0.0.1:{port}/if_episode_explorer.html", timeout=5
    ) as r_html:
        assert r_html.status == 200
        assert len(r_html.read()) == (RUNS / "if_episode_explorer.html").stat().st_size

    demo_rel = "geniesim_if_demo_videos/pick_follow_logic_(or)_500/episode_000000_mosaic.mp4"
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/{demo_rel}",
        headers={"Range": "bytes=0-511"},
    )
    with urllib.request.urlopen(req, timeout=5) as r_mp4:
        assert r_mp4.status == 206
        assert r_mp4.read() == (RUNS / demo_rel).read_bytes()[:512]


def test_live_report_passes_verify_if_report_metrics_zero_args_and_subprocess() -> None:
    assert REPORT_PATH.is_file()
    assert V.main([]) == 0

    proc = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts" / "verify_if_report_metrics.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.startswith("OK:")

    md_text = REPORT_PATH.read_text(encoding="utf-8")
    tables = V.extract_markdown_tables(md_text)
    assert len(tables) >= 6
    # Confirm zero Manipulation tables appear in hexashell_geniesim_if_report.md
    for tbl in tables:
        joined = " ".join(" ".join(r) for r in tbl.rows)
        assert "g2op_manip_" not in joined

    # Confirm all Markdown [label](url) links resolve cleanly and encode %28or%29
    for _, url in re.findall(r"\[([^\]]+)\]\(([^)]+)\)", md_text):
        if url.startswith("http://ski-sugnet.c.googlers.com:18765/"):
            assert "(" not in url and ")" not in url
            with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=5) as resp:
                assert resp.status == 200
        elif url.startswith("file:///"):
            assert Path(urllib.parse.unquote(url[len("file://") :])).exists()


@pytest.mark.parametrize(
    ("mutation_name", "old_str", "new_str"),
    [
        (
            "test_agg_skills_e2e_pct",
            "| E2E Solve Rate | 18/20 (90.0%) | 19/20 (95.0%) |",
            "| E2E Solve Rate | 18/20 (90.0%) | 19/20 (90.0%) |",
        ),
        (
            "test_agg_skills_e2e_count_with_unchanged_pct",
            "| E2E Solve Rate | 18/20 (90.0%) | 19/20 (95.0%) |",
            "| E2E Solve Rate | 18/20 (90.0%) | 18/20 (95.0%) |",
        ),
        (
            "test_agg_noskills_stage_progress",
            "| Mean Stage Progress | 95.00% | 97.50% |",
            "| Mean Stage Progress | 92.50% | 97.50% |",
        ),
        (
            "train_agg_noskills_e2e_count",
            "| E2E Solve Rate | 18/20 (90.0%) | 19/20 (95.0%) | +1/20 (+5.0 pp) | 16/20 (80.0%) |",
            "| E2E Solve Rate | 18/20 (90.0%) | 19/20 (95.0%) | +1/20 (+5.0 pp) | 17/20 (85.0%) |",
        ),
        (
            "combined_agg_skills_turns",
            "| Mean Turns | 4.85 | 2.80 | -2.05 | 4.25 | 2.65 | -1.60 | 4.55 | 2.73 | -1.83 |",
            "| Mean Turns | 4.85 | 2.80 | -2.05 | 4.25 | 2.65 | -1.60 | 4.55 | 3.73 | -1.83 |",
        ),
        (
            "per_task_test_common_sense_progress",
            "| `g2op_if_pick_common_sense` | `test` | `6, 18` | 1/2 (50.0%) | 2/2 (100.0%) | +50.0 pp | 75.00% | 100.00% |",
            "| `g2op_if_pick_common_sense` | `test` | `6, 18` | 1/2 (50.0%) | 2/2 (100.0%) | +50.0 pp | 75.00% | 75.00% |",
        ),
        (
            "per_task_test_block_size_steps",
            "| `g2op_if_pick_block_size` | `test` | `12, 37` | 2/2 (100.0%) | 2/2 (100.0%) | +0.0 pp | 100.00% | 100.00% | +0.00 pp | 190.50 | 109.00 |",
            "| `g2op_if_pick_block_size` | `test` | `12, 37` | 2/2 (100.0%) | 2/2 (100.0%) | +0.0 pp | 100.00% | 100.00% | +0.00 pp | 190.50 | 119.00 |",
        ),
        (
            "per_task_train_straighten_progress",
            "| `g2op_if_straighten_object` | `train` | `0, 25` | 0/2 (0.0%) | 2/2 (100.0%) | +100.0 pp | 50.00% | 100.00% |",
            "| `g2op_if_straighten_object` | `train` | `0, 25` | 0/2 (0.0%) | 2/2 (100.0%) | +100.0 pp | 75.00% | 100.00% |",
        ),
        (
            "per_task_train_common_sense_noskills_e2e",
            "| `g2op_if_pick_common_sense` | `train` | `0, 12` | 0/2 (0.0%) | 2/2 (100.0%) |",
            "| `g2op_if_pick_common_sense` | `train` | `0, 12` | 1/2 (50.0%) | 2/2 (100.0%) |",
        ),
        (
            "pair_test_billiards_i6_steps",
            "| `g2op_if_pick_billiards_color` | `test` | 6 | 1 | Left arm picks up red billiard balls on the table | PASS | PASS | 100.00% | 100.00% | 148 | 170 |",
            "| `g2op_if_pick_billiards_color` | `test` | 6 | 1 | Left arm picks up red billiard balls on the table | PASS | PASS | 100.00% | 100.00% | 149 | 170 |",
        ),
        (
            "pair_test_straighten_i12_skills_verdict",
            "| `g2op_if_straighten_object` | `test` | 12 | 1 | Left arm picks up the Coca-Cola on the table, Left arm straightens the Coca-Cola and returns it to the original position | PASS | FAIL |",
            "| `g2op_if_straighten_object` | `test` | 12 | 1 | Left arm picks up the Coca-Cola on the table, Left arm straightens the Coca-Cola and returns it to the original position | PASS | PASS |",
        ),
        (
            "skill_sha256_single_hex_flip",
            "8ab247b686d11844515941248a457aa8bc2eec45a127b178a15a8388185c6f6e",
            "8ab247b686d11844515941248a457aa8bc2eec45a127b178a15a8388185c6f6f",
        ),
        (
            "skill_line_count_perturbation",
            "| `g2op_if_pick_follow_logic_or` | `skills/geniesim/pick_follow_logic_or.md` | 43 |",
            "| `g2op_if_pick_follow_logic_or` | `skills/geniesim/pick_follow_logic_or.md` | 42 |",
        ),
        (
            "swap_wall_seconds_with_ader_duration",
            "| Mean Wall Time result.seconds (s) | 183.50 | 196.95 |",
            "| Mean Wall Time result.seconds (s) | 182.25 | 196.95 |",
        ),
        (
            "manifest_sha256_last_hex_flip",
            "8a04469c0b2ee859f578878a4017e6dd6a596d75529a23a2436fff1d32f22295",
            "8a04469c0b2ee859f578878a4017e6dd6a596d75529a23a2436fff1d32f22296",
        ),
        (
            "m23_per_row_split_cell_mutation",
            "| `g2op_if_pick_billiards_color` | `test` | `6, 18` |",
            "| `g2op_if_pick_billiards_color` | `train` | `6, 18` |",
        ),
        (
            "m40_single_occurrence_frozen_at_utc_section_3_2",
            'frozen_at_utc: "2026-11-19T00:10:16Z"',
            'frozen_at_utc: "2026-11-19T00:10:17Z"',
        ),
        (
            "m40_single_occurrence_freeze_timestamp_banner",
            "at **`2026-11-19T00:10:16Z`** (`runs/geniesim_if_manifest_freeze.json`",
            "at **`2026-11-19T00:10:17Z`** (`runs/geniesim_if_manifest_freeze.json`",
        ),
        (
            "m40_single_occurrence_freeze_timestamp_section_1_1",
            "at **`2026-11-19T00:10:16Z`** and wrote `runs/geniesim_if_manifest_freeze.json`",
            "at **`2026-11-19T00:10:17Z`** and wrote `runs/geniesim_if_manifest_freeze.json`",
        ),
        (
            "m41_single_occurrence_freeze_sha256_flip",
            "d5ada073677c20c78c49c3051af013865b45eec66ac76420dc385275e3e8b2fc",
            "d5ada073677c20c78c49c3051af013865b45eec66ac76420dc385275e3e8b2fd",
        ),
        (
            "m03_split_table_held_out_test_pass_ids",
            "| `g2op_if_pick_billiards_color` | `table_task_1_g2_op` | `pick_billiards_color` | `pick_billards_color_500` | 25 | 6 | 6 | 13 | `0, 12` | `6, 18` |",
            "| `g2op_if_pick_billiards_color` | `table_task_1_g2_op` | `pick_billiards_color` | `pick_billards_color_500` | 25 | 6 | 6 | 13 | `0, 12` | `6, 19` |",
        ),
        (
            "m03_split_table_train_pass_ids",
            "| `g2op_if_pick_billiards_color` | `table_task_1_g2_op` | `pick_billiards_color` | `pick_billards_color_500` | 25 | 6 | 6 | 13 | `0, 12` | `6, 18` |",
            "| `g2op_if_pick_billiards_color` | `table_task_1_g2_op` | `pick_billiards_color` | `pick_billards_color_500` | 25 | 6 | 6 | 13 | `0, 13` | `6, 18` |",
        ),
        (
            "m04_split_table_dataset_folder_typo",
            "| `g2op_if_pick_billiards_color` | `table_task_1_g2_op` | `pick_billiards_color` | `pick_billards_color_500` |",
            "| `g2op_if_pick_billiards_color` | `table_task_1_g2_op` | `pick_billiards_color` | `pick_billiards_color_500` |",
        ),
        (
            "split_table_val_count_perturbation",
            "| `g2op_if_pick_billiards_color` | `table_task_1_g2_op` | `pick_billiards_color` | `pick_billards_color_500` | 25 | 6 | 6 | 13 |",
            "| `g2op_if_pick_billiards_color` | `table_task_1_g2_op` | `pick_billiards_color` | `pick_billards_color_500` | 25 | 6 | 7 | 13 |",
        ),
        (
            "m42_skill_task_filename_mismatch",
            "| `g2op_if_pick_block_color` | `skills/geniesim/pick_block_color.md` |",
            "| `g2op_if_pick_block_color` | `skills/geniesim/pick_billiards_color.md` |",
        ),
        (
            "skill_provenance_demos_mismatch",
            "| `g2op_if_pick_block_color` | `skills/geniesim/pick_block_color.md` | 41 | 99 | `2 eps, 24 demos` |",
            "| `g2op_if_pick_block_color` | `skills/geniesim/pick_block_color.md` | 41 | 99 | `2 eps, 25 demos` |",
        ),
        (
            "e02_agg_run_directory_swap",
            "| Run Directory | `geniesim_if_test_noskills` | `geniesim_if_test_skills` |",
            "| Run Directory | `geniesim_if_test_noskills` | `geniesim_if_test_noskills` |",
        ),
        (
            "e03_agg_delta_wiped_to_emdash",
            "| E2E Solve Rate | 18/20 (90.0%) | 19/20 (95.0%) | +1/20 (+5.0 pp) |",
            "| E2E Solve Rate | 18/20 (90.0%) | 19/20 (95.0%) | — |",
        ),
        (
            "e04_malformed_pipe_row_in_per_task_summary",
            "| **Aggregate / Mean (All 10 Tasks, 20 Test Episodes)** | `test` | `20 paired` | **18/20 (90.0%)** |",
            "| **Aggregate / Mean (All 10 Tasks, 20 Test Episodes)** `test` | `20 paired` | **99/20 (999.0%)** |",
        ),
    ],
)
def test_verify_if_report_metrics_rejects_single_cell_mutations(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    mutation_name: str,
    old_str: str,
    new_str: str,
) -> None:
    orig = REPORT_PATH.read_text(encoding="utf-8")
    assert old_str in orig, f"Anchor for {mutation_name} not found in report"
    mutated = orig.replace(old_str, new_str, 1)
    mut_file = tmp_path / f"mut_{mutation_name}.md"
    mut_file.write_text(mutated, encoding="utf-8")

    rc = V.main(["--report", str(mut_file)])
    captured = capsys.readouterr()
    assert rc == 1
    assert "FAIL:" in captured.err


def test_verify_if_report_metrics_rejects_missing_table_task_pair_or_skill(
    tmp_path: Path,
) -> None:
    orig = REPORT_PATH.read_text(encoding="utf-8")

    # (a) Prose-only report with zero Markdown tables
    prose_only = tmp_path / "prose_only.md"
    prose_only.write_text(
        f"# Summary\n18/20 (90.0%) -> 19/20 (95.0%) manifest {EXPECTED_MANIFEST_SHA} at 2026-11-19T00:10:16Z\n",
        encoding="utf-8",
    )
    assert V.main(["--report", str(prose_only)]) == 1

    # (b) Delete 1 of 10 tasks from Per-Task Held-Out Test table
    no_task_test = tmp_path / "missing_task_test.md"
    no_task_test.write_text(
        "\n".join(
            ln
            for ln in orig.splitlines()
            if not ln.startswith("| `g2op_if_pick_block_shape` | `test` |")
        )
        + "\n",
        encoding="utf-8",
    )
    assert V.main(["--report", str(no_task_test)]) == 1

    # (c) Delete 1 of 10 tasks from Per-Task Train table
    no_task_train = tmp_path / "missing_task_train.md"
    no_task_train.write_text(
        "\n".join(
            ln
            for ln in orig.splitlines()
            if not ln.startswith("| `g2op_if_pick_block_shape` | `train` |")
        )
        + "\n",
        encoding="utf-8",
    )
    assert V.main(["--report", str(no_task_train)]) == 1

    # (d) Delete 1 of 20 pairs from Held-Out Test Pairs table
    no_pair = tmp_path / "missing_pair.md"
    no_pair.write_text(
        "\n".join(
            ln
            for ln in orig.splitlines()
            if not ln.startswith("| `g2op_if_pick_common_sense` | `test` | 6 |")
        )
        + "\n",
        encoding="utf-8",
    )
    assert V.main(["--report", str(no_pair)]) == 1

    # (e) Delete 1 of 10 skills from Skill Inventory table
    no_skill = tmp_path / "missing_skill.md"
    no_skill.write_text(
        "\n".join(
            ln
            for ln in orig.splitlines()
            if "skills/geniesim/straighten_object.md" not in ln
        )
        + "\n",
        encoding="utf-8",
    )
    assert V.main(["--report", str(no_skill)]) == 1


def test_verify_if_report_metrics_supports_transposed_metrics_as_rows_orientation(
    tmp_path: Path,
) -> None:
    gt = V.load_ground_truth()
    transposed_md = _render_report_from_ground_truth(gt, transposed_agg=True)
    ok_path = tmp_path / "transposed_ok.md"
    ok_path.write_text(transposed_md, encoding="utf-8")
    assert V.main(["--report", str(ok_path)]) == 0

    bad_path = tmp_path / "transposed_bad.md"
    bad_path.write_text(transposed_md.replace("19/20 (95.0%)", "19/20 (91.0%)", 1), encoding="utf-8")
    assert V.main(["--report", str(bad_path)]) == 1


def test_verify_if_report_metrics_hermetic_repo_root_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _make_hermetic_if_repo(tmp_path)
    gt = V.load_ground_truth(repo_root=tmp_path)
    (tmp_path / "hexashell_geniesim_if_report.md").write_text(
        _render_report_from_ground_truth(gt, transposed_agg=False),
        encoding="utf-8",
    )

    assert V.main(["--repo-root", str(tmp_path)]) == 0

    monkeypatch.setenv("GENIESIM_IF_REPO_ROOT", str(tmp_path))
    assert V.main([]) == 0
    monkeypatch.delenv("GENIESIM_IF_REPO_ROOT", raising=False)

    # Perturb a single result.json["step"] by +1 on disk -> verifier must exit 1
    first_res = next((tmp_path / "runs" / "geniesim_if_test_skills").glob("*/result.json"))
    data = json.loads(first_res.read_text(encoding="utf-8"))
    data["step"] = int(data["step"]) + 1
    first_res.write_text(json.dumps(data), encoding="utf-8")
    assert V.main(["--repo-root", str(tmp_path)]) == 1


def _table_line_blocks(md_text: str) -> list[tuple[int, int]]:
    lines = md_text.splitlines(keepends=True)
    blocks: list[tuple[int, int]] = []
    idx = 0
    while idx < len(lines):
        if (
            lines[idx].strip().startswith("|")
            and idx + 1 < len(lines)
            and re.match(r"^\|[\s:\-|]+\|$", lines[idx + 1].strip())
        ):
            start = idx
            idx += 2
            while idx < len(lines) and lines[idx].strip().startswith("|"):
                idx += 1
            blocks.append((start, idx))
            continue
        idx += 1
    return blocks


def _drop_pipe_column(table_block: str, col_idx: int) -> str:
    out_lines: list[str] = []
    for raw in table_block.splitlines():
        cells = V._split_pipe_row(raw)
        kept = [c for i, c in enumerate(cells) if i != col_idx]
        out_lines.append("| " + " | ".join(kept) + " |")
    return "\n".join(out_lines) + "\n"


def _whatwg_script_end_state(html_doc: str) -> tuple[int, str]:
    """Simulate WHATWG HTML5 §13.2.5.4 script-data state transitions across `<script>` blocks."""
    idx = 0
    n = len(html_doc)
    script_count = 0
    while idx < n:
        open_pos = html_doc.find("<script", idx)
        if open_pos < 0:
            return script_count, "CLOSED"
        gt_pos = html_doc.find(">", open_pos)
        assert gt_pos > open_pos
        script_count += 1
        idx = gt_pos + 1
        state = "SCRIPT_DATA"
        while idx < n:
            if state == "SCRIPT_DATA":
                if html_doc.startswith("<!--", idx):
                    state = "SCRIPT_DATA_ESCAPED"
                    idx += 4
                    continue
                if html_doc[idx : idx + 9].lower() == "</script>":
                    idx += 9
                    state = "CLOSED"
                    break
                idx += 1
            elif state == "SCRIPT_DATA_ESCAPED":
                if html_doc.startswith("-->", idx):
                    state = "SCRIPT_DATA"
                    idx += 3
                    continue
                if html_doc[idx : idx + 7].lower() == "<script" and (
                    idx + 7 < n and html_doc[idx + 7] in " \t\r\n/>"
                ):
                    state = "SCRIPT_DATA_DOUBLE_ESCAPED"
                    idx += 7
                    continue
                if html_doc[idx : idx + 9].lower() == "</script>":
                    idx += 9
                    state = "CLOSED"
                    break
                idx += 1
            elif state == "SCRIPT_DATA_DOUBLE_ESCAPED":
                if html_doc.startswith("-->", idx):
                    state = "SCRIPT_DATA"
                    idx += 3
                    continue
                if html_doc[idx : idx + 9].lower() == "</script>":
                    state = "SCRIPT_DATA_ESCAPED"
                    idx += 9
                    continue
                idx += 1
        if state != "CLOSED":
            return script_count, f"UNCLOSED_AT_EOF({state})"
    return script_count, "CLOSED"


def test_zero_ast_try_nodes_and_report_section_2_1_orientation_and_prose() -> None:
    this_file = Path(__file__)
    tree = ast.parse(this_file.read_text(encoding="utf-8"), filename=str(this_file))
    assert sum(1 for node in ast.walk(tree) if isinstance(node, ast.Try)) == 0

    md_text = REPORT_PATH.read_text(encoding="utf-8")
    assert (
        "11 zero-step deliberation turns across 14 turns (6 before first hover and 9 before grasping)"
        in md_text
    )
    assert "10 zero-step deliberation turns" not in md_text.replace("`", "")

    tables = V.extract_markdown_tables(md_text)
    sec21 = next(t for t in tables if "2.1 Aggregate Performance Summary" in t.leaf_heading)
    assert sec21.headers[0] == "Metric"
    assert [r[0] for r in sec21.rows] == [
        "Run Directory",
        "Episodes Evaluated",
        "E2E Solve Rate",
        "Mean Stage Progress",
        "Mean Steps",
        "Mean Turns",
        "Mean Wall Time result.seconds (s)",
        "Mean ADER Duration verdict.duration (s)",
        "Prompt Tokens",
        "Completion Tokens",
        "Total Tokens",
    ]
    for hdr in sec21.headers[1:]:
        low = hdr.lower()
        if "delta" in low:
            assert "skills=false" not in low and "skills=true" not in low
        if "combined" in low:
            assert "train" not in low and "test" not in low


def test_verify_if_report_metrics_supports_three_split_headed_orientation_b_subtables_v03(
    tmp_path: Path,
) -> None:
    gt = V.load_ground_truth()
    aggs = gt["aggregates"]
    base_md = _render_report_from_ground_truth(gt, transposed_agg=True)
    # Replace the H1 and single 2.1 table with H1 mentioning Held-Out Test, H3 mentioning Combined, and 3 #### sub-tables
    sub_blocks: list[str] = [
        "# HexaShell IF Benchmark: Strictly Held-Out Test Comparison",
        "",
        f"Manifest `skills/geniesim/manifest.json` (`manifest_sha256: {gt['manifest_sha256']}`) frozen at `{gt['frozen_at_utc']}`.",
        "",
        "## 2. Quantitative Results",
        "",
        "### 2.1 Aggregate Performance Summary: Held-Out Test, Training, and Combined Splits",
        "",
    ]
    for sub_num, sub_title, sp in (
        ("2.1.1", "Held-Out Test Aggregate", "test"),
        ("2.1.2", "Training Split Aggregate", "train"),
        ("2.1.3", "Combined All Splits Aggregate", "combined"),
    ):
        no = aggs[(sp, "noskills")]
        sk = aggs[(sp, "skills")]
        dl = aggs[(sp, "delta")]
        sub_blocks.extend(
            [
                f"#### {sub_num} {sub_title}",
                "",
                "| Metric | Without Skills (skills=false) | With Skills (skills=true) | Skill Delta |",
                "|---|---:|---:|---:|",
                f"| E2E Solve Rate | {no['solved']}/{no['episodes']} ({no['solve_rate_pct']:.1f}%) | {sk['solved']}/{sk['episodes']} ({sk['solve_rate_pct']:.1f}%) | {dl['solved_delta']:+d}/{dl['episodes']} ({dl['solve_rate_delta_pp']:+.1f} pp) |",
                f"| Mean Stage Progress | {no['stage_progress_pct']:.2f}% | {sk['stage_progress_pct']:.2f}% | {dl['stage_progress_delta_pp']:+.2f} pp |",
                f"| Mean Steps | {no['mean_steps']:.2f} | {sk['mean_steps']:.2f} | {dl['mean_steps_delta']:+.2f} |",
                f"| Mean Turns | {no['mean_turns']:.2f} | {sk['mean_turns']:.2f} | {dl['mean_turns_delta']:+.2f} |",
                "",
            ]
        )

    tail_from_22 = base_md[base_md.index("### 2.2 ") :]
    v03_md = "\n".join(sub_blocks) + tail_from_22
    v03_ok = tmp_path / "v03_ok.md"
    v03_ok.write_text(v03_md, encoding="utf-8")
    assert V.main(["--report", str(v03_ok)]) == 0

    # Mutate 1 cell in 2.1.3 Combined sub-table -> must exit 1
    v03_bad_comb = tmp_path / "v03_bad_comb.md"
    v03_bad_comb.write_text(v03_md.replace("39/40 (97.5%)", "38/40 (95.0%)", 1), encoding="utf-8")
    assert V.main(["--report", str(v03_bad_comb)]) == 1

    # Swap 2.1.1 (test) and 2.1.2 (train) table bodies under their #### headings -> must exit 1
    blocks = _table_line_blocks(v03_md)
    lines = v03_md.splitlines(keepends=True)
    (sa, ea), (sb, eb) = blocks[0], blocks[1]
    v03_swapped = "".join(lines[:sa] + lines[sb:eb] + lines[ea:sb] + lines[sa:ea] + lines[eb:])
    v03_swap_path = tmp_path / "v03_swapped.md"
    v03_swap_path.write_text(v03_swapped, encoding="utf-8")
    assert V.main(["--report", str(v03_swap_path)]) == 1


def test_verify_if_report_metrics_rejects_swapped_tables_duplicates_all_freeze_flips_and_missing_e2e_col(
    tmp_path: Path,
) -> None:
    orig = REPORT_PATH.read_text(encoding="utf-8")
    lines = orig.splitlines(keepends=True)
    blocks = _table_line_blocks(orig)
    assert len(blocks) == 7

    # S13: Swap Table 2.2 (test Per-Task, idx 2) and Table 2.3 (train Per-Task, idx 3) under original ### headings
    (s22, e22), (s23, e23) = blocks[2], blocks[3]
    s13_md = "".join(lines[:s22] + lines[s23:e23] + lines[e22:s23] + lines[s22:e22] + lines[e23:])
    s13_path = tmp_path / "s13_swap_22_23.md"
    s13_path.write_text(s13_md, encoding="utf-8")
    assert V.main(["--report", str(s13_path)]) == 1

    # S14: Swap Table 2.4 (test Pairs, idx 4) and Table 2.5 (train Pairs, idx 5) under original ### headings
    (s24, e24), (s25, e25) = blocks[4], blocks[5]
    s14_md = "".join(lines[:s24] + lines[s25:e25] + lines[e24:s25] + lines[s24:e24] + lines[e25:])
    s14_path = tmp_path / "s14_swap_24_25.md"
    s14_path.write_text(s14_md, encoding="utf-8")
    assert V.main(["--report", str(s14_path)]) == 1

    # M41 (global): Flip all occurrences of geniesim_if_manifest_freeze.json SHA-256
    assert orig.count(EXPECTED_FREEZE_SHA) >= 3
    m41_all_path = tmp_path / "m41_all_freeze_sha.md"
    m41_all_path.write_text(
        orig.replace(EXPECTED_FREEZE_SHA, EXPECTED_FREEZE_SHA[:-1] + "d"),
        encoding="utf-8",
    )
    assert V.main(["--report", str(m41_all_path)]) == 1

    # S10: Duplicate a task row in Table 1.2 (Split Spec table)
    billiards_split_row = next(
        ln for ln in orig.splitlines() if ln.startswith("| `g2op_if_pick_billiards_color` | `table_task_1_g2_op` |")
    )
    s10_path = tmp_path / "s10_dup_split_row.md"
    s10_path.write_text(
        orig.replace(billiards_split_row, billiards_split_row + "\n" + billiards_split_row, 1),
        encoding="utf-8",
    )
    assert V.main(["--report", str(s10_path)]) == 1

    # E01 (Orientation B): Duplicate a metric row and duplicate a condition column in Table 2.1
    e2e_agg_row = next(ln for ln in orig.splitlines() if ln.startswith("| E2E Solve Rate |"))
    e01_b_row = tmp_path / "e01_dup_agg_metric_row.md"
    e01_b_row.write_text(orig.replace(e2e_agg_row, e2e_agg_row + "\n" + e2e_agg_row, 1), encoding="utf-8")
    assert V.main(["--report", str(e01_b_row)]) == 1

    orient_b_md = _render_report_from_ground_truth(gt := V.load_ground_truth(), transposed_agg=True)
    e01_b_col = tmp_path / "e01_dup_agg_cond_col.md"
    e01_b_col.write_text(
        orient_b_md.replace("Held-Out Test (skills=true)", "Held-Out Test (skills=false)", 1),
        encoding="utf-8",
    )
    assert V.main(["--report", str(e01_b_col)]) == 1
    orient_a_md = _render_report_from_ground_truth(gt, transposed_agg=False)
    orient_a_ok = tmp_path / "orient_a_ok.md"
    orient_a_ok.write_text(orient_a_md, encoding="utf-8")
    assert V.main(["--report", str(orient_a_ok)]) == 0

    test_sk_row = next(
        ln for ln in orient_a_md.splitlines() if ln.startswith("| Held-Out Test (split=test, seed=1, skills=true) |")
    )
    e01_a_path = tmp_path / "e01_orient_a_dup_row.md"
    e01_a_path.write_text(
        orient_a_md.replace(test_sk_row, test_sk_row + "\n" + test_sk_row, 1),
        encoding="utf-8",
    )
    assert V.main(["--report", str(e01_a_path)]) == 1

    delta_test_row = next(
        ln for ln in orient_a_md.splitlines() if ln.startswith("| Held-Out Test Skill Delta (With vs. Without) |")
    )
    wiped_delta_row = "| Held-Out Test Skill Delta (With vs. Without) | 20 | — | — | — | — | — | — | — |"
    e03_a_path = tmp_path / "e03_orient_a_wiped_delta.md"
    e03_a_path.write_text(orient_a_md.replace(delta_test_row, wiped_delta_row, 1), encoding="utf-8")
    assert V.main(["--report", str(e03_a_path)]) == 1

    # Reviewer 1 Minor Finding 3: Drop 'With Skills (skills=true) E2E Solve Rate' (col 4) from Table 2.2
    tbl22_str = "".join(lines[s22:e22])
    tbl22_no_sk_e2e = _drop_pipe_column(tbl22_str, 4)
    r1_f3_path = tmp_path / "missing_skills_e2e_col.md"
    r1_f3_path.write_text("".join(lines[:s22]) + tbl22_no_sk_e2e + "".join(lines[e22:]), encoding="utf-8")
    assert V.main(["--report", str(r1_f3_path)]) == 1


def test_if_explorer_hostile_html_comment_script_placeholder_and_quote_escaping(
    tmp_path: Path,
) -> None:
    _make_hermetic_if_repo(tmp_path)
    target_ep = sorted((tmp_path / "runs" / "geniesim_if_test_skills").glob("pick_common_sense_*"))[0]

    # Inject <!-- + <script>, </script><script>, and __CATALOG_JSON__ / __PRERENDER_PAIRED__ tokens
    res_data = json.loads((target_ep / "result.json").read_text(encoding="utf-8"))
    res_data["instruction"] = (
        "Pick bottle __CATALOG_JSON__ __PRERENDER_PAIRED__ <!-- <script> var trap = 1;"
    )
    (target_ep / "result.json").write_text(json.dumps(res_data), encoding="utf-8")

    hostile_cell = {
        "cell": 1,
        "turn": 1,
        "step_before": 0,
        "step_after": 120,
        "seconds": 3.5,
        "code": "x = '<!-- HTML_COMMENT_OPEN <script> var broken = 1; __CATALOG_JSON__'",
        "output": "</script><script>window.__XSS_FIRED__ = 1;</script> __PRERENDER_INSPECTOR__",
        "error": None,
        "calls": [{"name": "find", "args": "\"head\", \"bottle'quote\\\\test\""}],
    }
    (target_ep / "cells.jsonl").write_text(json.dumps(hostile_cell) + "\n", encoding="utf-8")

    # Create valid JPEG files whose POSIX filenames contain both ' and \
    pics_dir = target_ep / "pictures"
    frames_dir = target_ep / "frames"
    pics_dir.mkdir(exist_ok=True)
    frames_dir.mkdir(exist_ok=True)
    tricky_pic = pics_dir / "000_head'quote\\evil.jpg"
    tricky_frame = frames_dir / "0001_head'quote\\evil.jpg"
    tricky_pic.write_bytes(b"\xff\xd8\xff\xd9")
    tricky_frame.write_bytes(b"\xff\xd8\xff\xd9")

    assert B.main(["--repo-root", str(tmp_path)]) == 0

    doc = (tmp_path / "runs" / "if_episode_explorer.html").read_text(encoding="utf-8")
    cat = json.loads((tmp_path / "runs" / "if_episodes_catalog.json").read_text(encoding="utf-8"))

    # 1. Single <script> block cleanly closed in WHATWG HTML5 §13.2.5.4 state machine
    script_cnt, end_state = _whatwg_script_end_state(doc)
    assert script_cnt == 1
    assert end_state == "CLOSED"
    assert doc.count("</script>") == 1

    # 2. Placeholder tokens were NOT re-expanded (no multi-MB catalog explosion)
    assert len(doc) < 900_000
    m_cat = re.search(r"const CATALOG = (\{.*\});", doc)
    assert m_cat is not None
    assert "<" not in m_cat.group(1)
    assert json.loads(m_cat.group(1)) == cat

    # 3. Single-quote + backslash escaping in pre-rendered onclick and client-side JS helpers
    assert "function escJsAttr(s)" in doc
    assert ".replace(/'/g, '&#39;')" in doc
    assert "id=\"test-summary-table-wrap\"" in doc
    assert "id=\"train-summary-table-wrap\"" in doc
    assert "tr[data-slot-card]" in doc
    assert "fOutcome === 'GAINED' || fOutcome === 'REGRESSED'" in doc

    onclick_vals = [
        html_mod.unescape(m.group(1))
        for m in re.finditer(r'\bon(?:click|change)="([^"]*)"', doc)
    ]
    modal_handlers = [h for h in onclick_vals if "openImageModal(" in h]
    assert len(modal_handlers) >= 2
    assert any("000_head\\'quote\\\\evil.jpg" in h for h in modal_handlers)

    gjs_bin = Path("/usr/bin/gjs")
    if gjs_bin.is_file():
        script_body = re.findall(r"<script>(.*)</script>", doc, flags=re.S)
        assert len(script_body) == 1
        js_bundle = "\n".join([script_body[0], *onclick_vals])
        js_file = tmp_path / "validate_bundle.js"
        js_file.write_text(js_bundle, encoding="utf-8")
        proc = subprocess.run(
            [
                str(gjs_bin),
                "-c",
                f"const [ok, b] = imports.gi.GLib.file_get_contents({str(js_file)!r}); "
                "new Function(imports.byteArray.toString(b));",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
