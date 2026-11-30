"""Tier 4: 13 end-to-end acceptance scenarios (ORIGINAL_REQUEST.md AC 1..9 + dual-mode self-tests + lifecycle)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import helpers as H


def test_t4_ac1_written_if_execution_plan_and_disjoint_splits_scenario(repo_root: Path) -> None:
    """AC 1: Written IF execution plan specifies all 10 g2op_if_* tasks & disjoint 75/75/159=309 splits."""
    plan_path = H.require_live_artifact("hexashell_geniesim_if_plan.md", "AC 1 written IF plan", repo_root=repo_root)
    text = plan_path.read_text(encoding="utf-8")
    errs = H.validate_if_plan_markdown(text)
    assert errs == [], f"AC 1 plan validation errors: {errs}"

    # Verify mathematical disjointness & completeness across all 10 canonical tasks
    tot_tr = tot_va = tot_te = 0
    for canon_key, meta in H.CANONICAL_IF_TASKS.items():
        tr = set(meta["splits"]["train"])
        va = set(meta["splits"]["val"])
        te = set(meta["splits"]["test"])
        assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
        assert (tr | va | te) == set(range(meta["num_instances"]))
        tot_tr += len(tr)
        tot_va += len(va)
        tot_te += len(te)
    assert (tot_tr, tot_va, tot_te) == (75, 75, 159)
    assert tot_tr + tot_va + tot_te == 309


def test_t4_ac2_strict_train_test_isolation_and_pre_test_manifest_freeze_scenario(repo_root: Path) -> None:
    """AC 2: Zero held-out test leakage before freeze; post-test manifest & prompt.md SHA-256 unchanged."""
    freeze_path = H.require_live_artifact(
        "runs/geniesim_if_manifest_freeze.json", "AC 2 pre-test manifest freeze", repo_root=repo_root
    )
    skills_dir = repo_root / "skills" / "geniesim"
    skill_paths = H.require_live_if_skills(skills_dir)
    ns_dir = repo_root / "runs" / "geniesim_if_test_noskills"
    sk_dir = repo_root / "runs" / "geniesim_if_test_skills"
    H.require_live_run_dir(ns_dir, expected_episodes=20)
    H.require_live_run_dir(sk_dir, expected_episodes=20)

    assert H.validate_manifest_freeze(freeze_path, skills_dir) == []
    freeze_dt = H.parse_utc_iso(json.loads(freeze_path.read_text(encoding="utf-8"))["frozen_at_utc"])
    assert H.scan_prefreeze_test_episodes_in_runs(repo_root / "runs", freeze_dt) == []
    assert H.validate_paired_test_runs(
        ns_dir, sk_dir, freeze_path=freeze_path, skills_md_dir=skills_dir
    ) == []

    # Count non-test IF episodes to verify all (N eps)/(M demos) citations trace strictly to train & demos
    counts: dict[str, int] = {sub: 0 for sub in H.CANONICAL_IF_SUB_TASKS}
    for rdir in (repo_root / "runs").iterdir():
        if rdir.is_dir() and rdir.name.startswith("geniesim_if_") and "test" not in rdir.name.lower():
            for ep in rdir.iterdir():
                rp = ep / "result.json"
                if ep.is_dir() and rp.is_file():
                    res = json.loads(rp.read_text(encoding="utf-8"))
                    if res.get("split") in {"train", "val"} and res.get("sub_task_name") in counts:
                        counts[res["sub_task_name"]] += 1

    for md in skill_paths:
        meta = H.CANONICAL_IF_TASKS[f"g2op_if_{md.stem}"]
        max_eps = max(counts[md.stem], len(meta["splits"]["train"]))
        errs = H.validate_skill_provenance(md, md.read_text(encoding="utf-8"), max_train_eps=max_eps, max_demos=500)
        assert errs == [], f"AC 2 provenance failure in {md.name}: {errs}"


def test_t4_ac3_all_geniesim_skills_pass_linter_and_manifest_check_scenario(repo_root: Path) -> None:
    """AC 3: All 21 GenieSim skill files (11 manip + 10 IF) pass lint_skills.py --check-manifest with 0 errors."""
    skills_dir = repo_root / "skills" / "geniesim"
    H.require_live_if_skills(skills_dir)
    proc = subprocess.run(
        [
            str(H.VENV_PYTHON),
            str(repo_root / "scripts" / "lint_skills.py"),
            str(skills_dir),
            "--check-manifest",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, f"AC 3 lint_skills failed:\n{proc.stderr}\n{proc.stdout}"
    assert "OK: linted 21 skill file(s)" in proc.stdout


def test_t4_ac4_independent_skill_observability_and_generalizability_audit_scenario(repo_root: Path) -> None:
    """AC 4: Independent observability & generalizability audit passes across all 10 IF skill files."""
    skills_dir = repo_root / "skills" / "geniesim"
    skill_paths = H.require_live_if_skills(skills_dir)
    audit_script = H.require_live_artifact(
        "scripts/audit_if_skills.py", "AC 4 skill observability auditor", repo_root=repo_root
    )
    proc = H.run_optional_cli_script(audit_script, cwd=repo_root)
    if proc.returncode == 2:
        proc = H.run_optional_cli_script(audit_script, cwd=repo_root, extra_args=[str(skills_dir)])
    assert proc.returncode == 0, f"AC 4 audit_if_skills.py failed:\n{proc.stderr}\n{proc.stdout}"

    for md in skill_paths:
        errs = H.audit_if_skill_markdown(md)
        assert errs == [], f"AC 4 independent audit failed on {md.name}: {errs}"


def test_t4_ac5_vm_execution_config_model_and_safety_invariants_scenario(repo_root: Path) -> None:
    """AC 5: All 80 rollouts use google/gemini-4-carbon, Vertex caps, zero verdict collisions, and zero chmod 777."""
    # Unconditional repo script check for chmod 777
    for p in sorted((repo_root / "scripts").rglob("*")):
        if p.is_file() and p.suffix in (".py", ".sh"):
            txt = p.read_text(encoding="utf-8", errors="replace")
            assert H.find_chmod_777_violations(txt, str(p.relative_to(repo_root))) == []

    run_names = (
        "geniesim_if_train_noskills",
        "geniesim_if_train_skills",
        "geniesim_if_test_noskills",
        "geniesim_if_test_skills",
    )
    all_eps: list[Path] = []
    for rname in run_names:
        all_eps.extend(H.require_live_run_dir(repo_root / "runs" / rname, expected_episodes=20))
    assert len(all_eps) == 80

    for d in all_eps:
        res = json.loads((d / "result.json").read_text(encoding="utf-8"))
        st = res["settings"]
        assert st["model"] == "google/gemini-4-carbon"
        assert "aiplatform.googleapis.com" in str(st.get("api_base") or "")
        assert int(st["images_bytes_max"]) <= 180000
        assert int(st["images_max"]) <= 6
        assert int(st["images_low"]) <= 4
        assert int(st["jpeg_quality"]) <= 65


def test_t4_ac6_complete_runs_logs_synced_verdicts_and_h264_videos_scenario(repo_root: Path) -> None:
    """AC 6: Complete episode logs, synced evaluate_ret_00.json verdicts & H.264 MP4s (80 rollouts + >=30 demos)."""
    H.require_live_artifact("runs/geniesim_if_demo_keyframes/index.json", repo_root=repo_root)
    H.require_live_demo_videos(repo_root / "runs" / "geniesim_if_demo_videos")
    assert H.validate_demo_staging(
        repo_root / "runs" / "geniesim_if_demo_keyframes",
        repo_root / "runs" / "geniesim_if_demo_videos",
    ) == []

    for rname, sp, sd, sk in (
        ("geniesim_if_train_noskills", "train", 100, False),
        ("geniesim_if_train_skills", "train", 100, True),
        ("geniesim_if_test_noskills", "test", 1, False),
        ("geniesim_if_test_skills", "test", 1, True),
    ):
        rdir = repo_root / "runs" / rname
        H.require_live_run_dir(rdir, expected_episodes=20)
        errs = H.validate_if_run_directory(rdir, split=sp, seed=sd, skills=sk, check_videos=True)
        assert errs == [], f"AC 6 {rname} errors: {errs}"


def test_t4_ac7_separate_if_visualizer_live_http_and_working_media_scenario(
    repo_root: Path,
    gallery_base_url: str,
) -> None:
    """AC 7: Separate IF visualizer returns HTTP 200/206 on :18765 with demos, runs & all 10 verbatim skills."""
    H.require_live_artifact("runs/if_episode_explorer.html", repo_root=repo_root)
    H.require_live_artifact("runs/if_episodes_catalog.json", repo_root=repo_root)
    skills_dir = repo_root / "skills" / "geniesim"
    H.require_live_if_skills(skills_dir)

    errs = H.validate_if_visualizer(repo_root / "runs", skills_dir, gallery_url=gallery_base_url)
    assert errs == [], f"AC 7 visualizer errors: {errs}"


def test_t4_ac8_manipulation_visualizer_byte_identical_invariance_scenario(
    repo_root: Path,
    gallery_base_url: str,
) -> None:
    """AC 8: Manipulation episode_explorer.html & episodes_catalog.json remain byte-identical on disk & HTTP."""
    assert H.validate_manip_immutability(H.REAL_REPO_ROOT / "runs") == []
    if (repo_root / "runs").is_dir():
        assert H.validate_manip_immutability(repo_root / "runs") == []

    status, hdrs, body = H.http_probe(gallery_base_url, "episode_explorer.html", method="GET")
    assert status == 200
    assert int(hdrs["content-length"]) == H.EPISODE_EXPLORER_HTML_SIZE
    assert len(body) == H.EPISODE_EXPLORER_HTML_SIZE
    assert hashlib.sha256(body).hexdigest() == H.EPISODE_EXPLORER_HTML_SHA256


def test_t4_ac9_quantitative_benchmark_report_matches_recorded_verdicts_scenario(repo_root: Path) -> None:
    """AC 9: Benchmark report aggregate & 10-task comparison tables match runs/**/result.json 100%."""
    rep_path = H.require_live_artifact("hexashell_geniesim_if_report.md", "AC 9 report", repo_root=repo_root)
    for rname in (
        "geniesim_if_train_noskills",
        "geniesim_if_train_skills",
        "geniesim_if_test_noskills",
        "geniesim_if_test_skills",
    ):
        H.require_live_run_dir(repo_root / "runs" / rname, expected_episodes=20)

    errs = H.verify_report_against_runs(rep_path.read_text(encoding="utf-8"), repo_root / "runs")
    assert errs == [], f"AC 9 report verification errors: {errs}"


def test_t4_10_require_live_negative_selftest_fails_hard_on_incomplete_mock_root(
    incomplete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    """Dual-mode negative self-test: GENIESIM_IF_E2E_REQUIRE_LIVE=1 fails hard with 0 skips on incomplete root."""
    if H.is_in_selftest():
        assert H.get_repo_root().is_dir()
        return

    env = dict(os.environ)
    env["GENIESIM_IF_E2E_REPO_ROOT"] = str(incomplete_mock_repo)
    env["GENIESIM_IF_REPO_ROOT"] = str(incomplete_mock_repo)
    env.pop("GENIESIM_IF_E2E_GALLERY_URL", None)
    env.pop("GENIESIM_IF_GALLERY_BASE_URL", None)
    env["GENIESIM_IF_E2E_REQUIRE_LIVE"] = "1"
    env["GENIESIM_IF_E2E_IN_SELFTEST"] = "1"
    env["GENIESIM_IF_E2E_SELFTEST_DEPTH"] = "1"

    proc = subprocess.run(
        [
            str(H.VENV_PYTHON),
            "-m",
            "pytest",
            "-q",
            "-o",
            f"cache_dir={tmp_path / 'neg_cache'}",
            str(H.E2E_DIR),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode != 0, f"Expected non-zero exit code on incomplete root:\n{proc.stdout}"
    assert "skipped" not in proc.stdout.lower(), f"Expected 0 skipped under REQUIRE_LIVE=1:\n{proc.stdout}"
    m_fail = re.search(r"(\d+)\s+failed", proc.stdout)
    assert m_fail is not None and int(m_fail.group(1)) >= 1


def test_t4_11_require_live_progressive_mode_skips_cleanly_on_incomplete_mock_root(
    incomplete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    """Dual-mode progressive self-test: GENIESIM_IF_E2E_REQUIRE_LIVE=0 exits 0 with 0 failed on incomplete root."""
    if H.is_in_selftest():
        assert H.get_repo_root().is_dir()
        return

    env = dict(os.environ)
    env["GENIESIM_IF_E2E_REPO_ROOT"] = str(incomplete_mock_repo)
    env["GENIESIM_IF_REPO_ROOT"] = str(incomplete_mock_repo)
    env.pop("GENIESIM_IF_E2E_GALLERY_URL", None)
    env.pop("GENIESIM_IF_GALLERY_BASE_URL", None)
    env["GENIESIM_IF_E2E_REQUIRE_LIVE"] = "0"
    env["GENIESIM_IF_E2E_IN_SELFTEST"] = "1"
    env["GENIESIM_IF_E2E_SELFTEST_DEPTH"] = "1"

    proc = subprocess.run(
        [
            str(H.VENV_PYTHON),
            "-m",
            "pytest",
            "-q",
            "-o",
            f"cache_dir={tmp_path / 'prog_cache'}",
            str(H.E2E_DIR),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, f"Progressive mode failed:\n{proc.stdout}\n{proc.stderr}"
    assert "failed" not in proc.stdout.lower()
    m_skip = re.search(r"(\d+)\s+skipped", proc.stdout)
    assert m_skip is not None and int(m_skip.group(1)) >= 1


def test_t4_12_require_live_positive_selftest_zero_skips_zero_failures_on_complete_mock_root(
    complete_mock_repo: Path,
    mock_gallery_server: str,
    tmp_path: Path,
) -> None:
    """Dual-mode positive self-test: GENIESIM_IF_E2E_REQUIRE_LIVE=1 passes 100% (0 failed, 0 skipped) on complete root."""
    if H.is_in_selftest():
        assert H.is_require_live() is True or H.get_repo_root().is_dir()
        return

    env = dict(os.environ)
    env["GENIESIM_IF_E2E_REPO_ROOT"] = str(complete_mock_repo)
    env["GENIESIM_IF_REPO_ROOT"] = str(complete_mock_repo)
    env["GENIESIM_IF_E2E_GALLERY_URL"] = mock_gallery_server
    env["GENIESIM_IF_GALLERY_BASE_URL"] = mock_gallery_server
    env["GENIESIM_IF_E2E_REQUIRE_LIVE"] = "1"
    env["GENIESIM_IF_E2E_IN_SELFTEST"] = "1"
    env["GENIESIM_IF_E2E_SELFTEST_DEPTH"] = "1"

    proc = subprocess.run(
        [
            str(H.VENV_PYTHON),
            "-m",
            "pytest",
            "-q",
            "-o",
            f"cache_dir={tmp_path / 'pos_cache'}",
            str(H.E2E_DIR),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"Complete mock root failed under REQUIRE_LIVE=1:\n{proc.stdout}\n{proc.stderr}"
    assert "failed" not in proc.stdout.lower()
    assert "skipped" not in proc.stdout.lower(), f"Expected 0 skipped on complete root:\n{proc.stdout}"
    m_pass = re.search(r"(\d+)\s+passed", proc.stdout)
    assert m_pass is not None and int(m_pass.group(1)) >= 151


def test_t4_13_end_to_end_synthetic_benchmark_lifecycle_pipeline_scenario(
    tiny_media_templates: dict[str, bytes],
    tmp_path: Path,
) -> None:
    """Hermetic end-to-end lifecycle pipeline + single-point fault-injection rejection across every stage."""
    root = H.build_complete_synthetic_if_workspace(tmp_path / "e2e_lifecycle", tiny_media_templates)
    httpd, gallery_url = H.start_ephemeral_range_server(root / "runs", strict_416=False)
    try:
        # Full lifecycle passes 100% cleanly
        assert H.validate_if_plan_markdown((root / "hexashell_geniesim_if_plan.md").read_text()) == []
        assert H.validate_manifest_freeze(root / "runs" / "geniesim_if_manifest_freeze.json", root / "skills" / "geniesim") == []
        assert H.validate_paired_test_runs(
            root / "runs" / "geniesim_if_test_noskills",
            root / "runs" / "geniesim_if_test_skills",
            freeze_path=root / "runs" / "geniesim_if_manifest_freeze.json",
            skills_md_dir=root / "skills" / "geniesim",
        ) == []
        assert H.validate_if_visualizer(root / "runs", root / "skills" / "geniesim", gallery_url=gallery_url) == []
        assert H.verify_report_against_runs(
            (root / "hexashell_geniesim_if_report.md").read_text(encoding="utf-8"), root / "runs"
        ) == []

        # Single-point fault #1: test citation leak in skill
        md_p = root / "skills" / "geniesim" / "pick_block_color.md"
        orig_md = md_p.read_text(encoding="utf-8")
        assert len(H.validate_skill_provenance(md_p, orig_md + "- Cites i15 split=test.\n", max_train_eps=2)) >= 1

        # Single-point fault #2: post-freeze skill edit breaks manifest freeze & prompt lock
        md_p.write_text(orig_md + "\n", encoding="utf-8")
        assert len(H.validate_manifest_freeze(root / "runs" / "geniesim_if_manifest_freeze.json", root / "skills" / "geniesim")) >= 1
        md_p.write_text(orig_md, encoding="utf-8")

        # Single-point fault #3: unsynced progress=None in test_skills episode
        ep0 = sorted(d for d in (root / "runs" / "geniesim_if_test_skills").iterdir() if (d / "result.json").is_file())[0]
        orig_res = (ep0 / "result.json").read_text(encoding="utf-8")
        r_mut = json.loads(orig_res)
        r_mut["progress"] = None
        (ep0 / "result.json").write_text(json.dumps(r_mut), encoding="utf-8")
        assert len(H.validate_paired_test_runs(root / "runs" / "geniesim_if_test_noskills", root / "runs" / "geniesim_if_test_skills")) >= 1
        (ep0 / "result.json").write_text(orig_res, encoding="utf-8")

        # Single-point fault #4: broken MP4 link in visualizer catalog
        cat_p = root / "runs" / "if_episodes_catalog.json"
        orig_cat = cat_p.read_text(encoding="utf-8")
        c_mut = json.loads(orig_cat)
        c_mut["episodes"][0]["tiled_mp4"] = "geniesim_if_test_skills/missing_dir/rollout_tiled.mp4"
        cat_p.write_text(json.dumps(c_mut), encoding="utf-8")
        assert len(H.validate_if_visualizer(root / "runs", root / "skills" / "geniesim", gallery_url=gallery_url)) >= 1
        cat_p.write_text(orig_cat, encoding="utf-8")

        # Single-point fault #5: 1-episode solve discrepancy in report
        orig_rep = (root / "hexashell_geniesim_if_report.md").read_text(encoding="utf-8")
        test_sk_solved = int(H.compute_runs_ground_truth(root / "runs")["test_skills"]["solved"])
        assert len(
            H.verify_report_against_runs(
                orig_rep.replace(f"{test_sk_solved} / 20", f"{test_sk_solved - 1} / 20", 1),
                root / "runs",
            )
        ) >= 1
    finally:
        httpd.shutdown()
        httpd.server_close()
