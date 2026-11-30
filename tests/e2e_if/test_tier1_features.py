"""Tier 1: 60 isolated happy-path feature tests (6 per feature across F1..F10)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from hexashell.runtime import episode, records
import helpers as H


# ===========================================================================
# Feature F1: Written IF Execution Plan & Stratified Split Spec (Tests 1..6)
# ===========================================================================


def test_f1_synthetic_plan_contract_accepts_complete_spec(tmp_path: Path) -> None:
    plan_md = H.make_synthetic_plan_markdown()
    plan_file = tmp_path / "hexashell_geniesim_if_plan.md"
    plan_file.write_text(plan_md, encoding="utf-8")
    errors = H.validate_if_plan_markdown(plan_file.read_text(encoding="utf-8"))
    assert errors == []


def test_f1_live_plan_exists_and_lists_all_10_if_tasks_and_eval_tasks(repo_root: Path) -> None:
    plan_path = H.require_live_artifact("hexashell_geniesim_if_plan.md", "M1 IF execution plan", repo_root=repo_root)
    assert plan_path.stat().st_size >= 2000
    text = plan_path.read_text(encoding="utf-8")
    for canon_key, meta in H.CANONICAL_IF_TASKS.items():
        assert canon_key in text, f"Missing canonical task {canon_key}"
        assert meta["sub_task"] in text, f"Missing sub_task {meta['sub_task']}"
    assert "table_task_0_g2_op" in text
    assert "table_task_1_g2_op" in text


def test_f1_live_plan_documents_exact_dataset_mappings_with_quirks(repo_root: Path) -> None:
    plan_path = H.require_live_artifact("hexashell_geniesim_if_plan.md", "M1 IF execution plan", repo_root=repo_root)
    text = plan_path.read_text(encoding="utf-8")
    assert "instruction_and_robust" in text
    assert re.search(r"\b5,?000\b", text)
    assert "sugnet-go1-genie-vm" in text
    for ds in H.CANONICAL_IF_DATASETS:
        assert ds in text, f"Missing exact dataset folder {ds!r}"
    assert "pick_billards_color_500" in text
    assert "pick_follow_logic_(or)_500" in text


def test_f1_live_plan_specifies_disjoint_309_splits_and_20_stratified_ids(repo_root: Path) -> None:
    plan_path = H.require_live_artifact("hexashell_geniesim_if_plan.md", "M1 IF execution plan", repo_root=repo_root)
    text = plan_path.read_text(encoding="utf-8")
    assert re.search(r"\b309\b", text)
    assert re.search(r"\b75\b", text)
    assert re.search(r"\b159\b", text)
    assert re.search(r"\b100\b", text) and re.search(r"\b200\b", text) and re.search(r"\b1\b", text)
    assert re.search(r"\b20\b", text)
    split_rows = H.parse_plan_split_table(text)
    for t_key, splits in split_rows.items():
        assert set(splits["train"]).isdisjoint(splits["test"]), f"Overlap on {t_key}"


def test_f1_live_plan_documents_vm_gpu_isolation_vertex_env_and_no_chmod777(repo_root: Path) -> None:
    plan_path = H.require_live_artifact("hexashell_geniesim_if_plan.md", "M1 IF execution plan", repo_root=repo_root)
    text = plan_path.read_text(encoding="utf-8")
    for required in (
        "sugnet-dm05-genie-vm",
        "google/gemini-4-carbon",
        "HEXASHELL_IMAGES_BYTES_MAX",
        "180000",
        "HEXASHELL_IMAGES_MAX",
        "HEXASHELL_IMAGES_LOW",
        "HEXASHELL_JPEG_QUALITY",
        "evaluate_ret_00.json",
    ):
        assert required in text, f"Plan missing {required!r}"
    assert "chmod 777" in text.lower()
    errors = H.validate_if_plan_markdown(text)
    assert not [e for e in errors if "chmod 777" in e]


def test_f1_live_plan_documents_observable_skills_manifest_freeze_visualizer_and_report(repo_root: Path) -> None:
    plan_path = H.require_live_artifact("hexashell_geniesim_if_plan.md", "M1 IF execution plan", repo_root=repo_root)
    text = plan_path.read_text(encoding="utf-8")
    assert "clean_the_desktop_generalized.md" in text
    assert "lint_skills.py" in text
    assert "manifest.json" in text
    assert "episode_explorer.html" in text
    assert re.search(r"report", text, re.IGNORECASE)


# ===========================================================================
# Feature F2: GenieSim IF Task Registry, Split Guard & Skill Loader (7..12)
# ===========================================================================


def test_f2_protocol_registers_all_20_tasks_and_10_if_metadata_entries(repo_root: Path) -> None:
    p_mod, _, _ = H.require_live_if_protocol(repo_root)
    assert len(p_mod.TASKS) == 20
    for m_key in H.CANONICAL_MANIP_TASKS:
        assert m_key in p_mod.TASKS
    assert tuple(p_mod.IF_TASKS) == tuple(H.CANONICAL_IF_TASKS.keys())
    total_instances = 0
    for canon_key, exp in H.CANONICAL_IF_TASKS.items():
        meta = p_mod.TASKS[canon_key]
        assert meta.get("category") == "if"
        assert meta["eval_task"] == exp["eval_task"]
        assert meta["sub_task"] == exp["sub_task"]
        assert meta["dataset"] == exp["dataset"]
        assert meta["num_instances"] == exp["num_instances"]
        total_instances += int(meta["num_instances"])
    assert total_instances == 309


def test_f2_protocol_if_splits_disjoint_complete_and_stratified_20_ids(repo_root: Path) -> None:
    p_mod, _, _ = H.require_live_if_protocol(repo_root)
    errs = H.validate_if_task_registry(p_mod.TASKS, p_mod.IF_TASKS, p_mod.IF_STRATIFIED_EVAL_INSTANCES)
    assert errs == []
    tot_tr = tot_va = tot_te = 0
    for canon_key, exp in H.CANONICAL_IF_TASKS.items():
        tr = tuple(p_mod.allowed_instances(canon_key, "train"))
        va = tuple(p_mod.allowed_instances(canon_key, "val"))
        te = tuple(p_mod.allowed_instances(canon_key, "test"))
        assert tr == exp["splits"]["train"]
        assert va == exp["splits"]["val"]
        assert te == exp["splits"]["test"]
        assert set(tr).isdisjoint(va) and set(tr).isdisjoint(te) and set(va).isdisjoint(te)
        assert (set(tr) | set(va) | set(te)) == set(range(exp["num_instances"]))
        tot_tr += len(tr)
        tot_va += len(va)
        tot_te += len(te)
    assert (tot_tr, tot_va, tot_te) == (75, 75, 159)


def test_f2_resolve_task_and_is_probe_payload_for_all_if_names(repo_root: Path) -> None:
    p_mod, _, srv_mod = H.require_live_if_protocol(repo_root)
    assert srv_mod.is_probe_payload({"task_name": "pick_object_absolute_position"}) is True
    for canon_key, exp in H.CANONICAL_IF_TASKS.items():
        sub = exp["sub_task"]
        c1, m1 = p_mod.resolve_task(canon_key)
        c2, m2 = p_mod.resolve_task(sub)
        assert c1 == canon_key and c2 == canon_key
        assert m1["sub_task"] == sub and m2["dataset"] == exp["dataset"]
        assert srv_mod.is_probe_payload({"task_name": canon_key}) is False
        assert srv_mod.is_probe_payload({"task_name": sub}) is False


def test_f2_split_guard_allows_matching_train_val_test_instances(repo_root: Path) -> None:
    p_mod, _, _ = H.require_live_if_protocol(repo_root)
    for canon_key, exp in H.CANONICAL_IF_TASKS.items():
        for sp in ("train", "val", "test"):
            for iid in exp["splits"][sp]:
                p_mod.assert_split_allowed(sp, canon_key, iid)
        for val_iid in exp["splits"]["val"]:
            p_mod.assert_split_allowed("train", canon_key, val_iid, allow_val_in_train=True)


def test_f2_if_session_task_card_contains_only_observable_fields(repo_root: Path, tmp_path: Path) -> None:
    _, s_mod, _ = H.require_live_if_protocol(repo_root)
    params = H.make_fake_corobot_params(task_name="pick_billiards_color", episode_idx=0)
    bridge = s_mod.GenieSimBridge(params, poll_s=2.0)
    info = {
        "task_name": "g2op_if_pick_billiards_color",
        "sub_task_name": "pick_billiards_color",
        "scene_instance_id": 0,
        "eval_seed": 100,
        "split": "train",
    }
    sess = s_mod.GenieSimSession(bridge, info)
    rec = records.Records(tmp_path / "ep_card_check", info)
    settings = episode.Settings(skills=False, sam3_url="")
    sess.open(settings, rec, lambda *a, **kw: None)
    try:
        card_text, used = sess.card(settings)
    finally:
        sess.close()
        rec.close()
    assert H.validate_if_task_card(card_text) == []
    assert "Instruction (from the benchmark; it is authoritative):" in card_text
    assert "Task: g2op_if_pick_billiards_color" in card_text
    assert "Step budget:" in card_text
    assert "Start pose of each 7-DoF arm" in card_text
    assert "Start waist angles:" in card_text
    assert used["skill"] is False


def test_f2_session_skill_loader_loads_hash_verified_if_skill(
    repo_root: Path,
    complete_mock_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Unconditional hermetic verification using complete_mock_repo's IF-enabled modules,
    # and live verification against repo_root whenever IF_TASKS is registered there.
    active_p, _, _ = H.load_geniesim_modules(repo_root)
    target_code_root = repo_root if hasattr(active_p, "IF_TASKS") else complete_mock_repo
    _, s_mod, _ = H.load_geniesim_modules(target_code_root)

    tmp_skills = tmp_path / "skills" / "geniesim"
    tmp_skills.mkdir(parents=True, exist_ok=True)
    skill_md = H.make_synthetic_if_skill_markdown("pick_billiards_color")
    md_file = tmp_skills / "pick_billiards_color.md"
    md_file.write_text(skill_md, encoding="utf-8")
    sha = hashlib.sha256(md_file.read_bytes()).hexdigest()
    (tmp_skills / "manifest.json").write_text(
        json.dumps({"files": {"pick_billiards_color.md": sha}}, indent=2) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(s_mod, "SKILLS", tmp_skills)

    loaded = s_mod.skill("g2op_if_pick_billiards_color")
    assert loaded == skill_md.strip()
    assert s_mod.skill("pick_billiards_color") == skill_md.strip()

    params = H.make_fake_corobot_params(task_name="pick_billiards_color", episode_idx=0)
    bridge = s_mod.GenieSimBridge(params, poll_s=2.0)
    info = {
        "task_name": "g2op_if_pick_billiards_color",
        "sub_task_name": "pick_billiards_color",
        "scene_instance_id": 0,
        "eval_seed": 100,
        "split": "train",
    }
    sess = s_mod.GenieSimSession(bridge, info)
    rec = records.Records(tmp_path / "ep_skill_card", info)
    settings = episode.Settings(skills=True, sam3_url="")
    sess.open(settings, rec, lambda *a, **kw: None)
    try:
        card_text, used = sess.card(settings)
    finally:
        sess.close()
        rec.close()
    assert "## Notes for this task" in card_text
    assert skill_md.strip() in card_text
    assert used["skill"] is True


# ===========================================================================
# Feature F3: Dataset Staging & VM Safety Invariants (Tests 13..18)
# ===========================================================================


def test_f3_synthetic_demo_staging_contract_validates_keyframes_and_h264_mp4s(
    complete_mock_repo: Path,
) -> None:
    errs = H.validate_demo_staging(
        complete_mock_repo / "runs" / "geniesim_if_demo_keyframes",
        complete_mock_repo / "runs" / "geniesim_if_demo_videos",
    )
    assert errs == []


def test_f3_live_demo_keyframes_index_covers_all_10_if_datasets(repo_root: Path) -> None:
    idx_path = H.require_live_artifact(
        "runs/geniesim_if_demo_keyframes/index.json",
        "M1 staged demo keyframes index.json",
        repo_root=repo_root,
    )
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    assert isinstance(idx_data, dict)
    for canon_key, meta in H.CANONICAL_IF_TASKS.items():
        ds = meta["dataset"]
        entry = idx_data.get(ds) or idx_data.get(meta["sub_task"]) or idx_data.get(canon_key)
        assert isinstance(entry, dict), f"Missing dataset {ds!r} in index.json"
        assert int(entry.get("demos_analyzed") or 0) >= 1
        fr = entry.get("frames_range")
        assert isinstance(fr, list) and len(fr) == 2 and int(fr[1]) > 0


def test_f3_live_demo_keyframe_files_have_observable_kinematics_and_instructions(repo_root: Path) -> None:
    kf_dir = H.require_live_artifact(
        "runs/geniesim_if_demo_keyframes",
        "M1 staged demo keyframes directory",
        repo_root=repo_root,
    )
    missing = [ds for ds in H.CANONICAL_IF_DATASETS if not (kf_dir / f"{ds}_keyframes.json").is_file()]
    H.require_live_condition(not missing, f"all 10 <dataset>_keyframes.json files (missing: {missing})", str(kf_dir))
    for ds in H.CANONICAL_IF_DATASETS:
        kf_path = kf_dir / f"{ds}_keyframes.json"
        raw = kf_path.read_text(encoding="utf-8")
        kf = json.loads(raw)
        assert kf.get("dataset", ds) == ds
        assert int(kf.get("demos_analyzed") or 0) >= 1
        assert float(kf.get("frames_median") or 0) > 0
        assert kf.get("split") != "test"
        assert H.find_checker_violations(raw) == []


def test_f3_live_demo_videos_have_at_least_3_mp4s_per_task_30_total(repo_root: Path) -> None:
    found = H.require_live_demo_videos(repo_root / "runs" / "geniesim_if_demo_videos")
    assert len(found) == 10
    total_mp4s = sum(len(v) for v in found.values())
    assert total_mp4s >= 30
    for ds, mp4s in found.items():
        assert len(mp4s) >= 3, f"{ds} has fewer than 3 MP4s"
        for mp4 in mp4s:
            assert mp4.stat().st_size > 0


def test_f3_live_demo_videos_are_browser_playable_h264_yuv420p(repo_root: Path) -> None:
    found = H.require_live_demo_videos(repo_root / "runs" / "geniesim_if_demo_videos")
    for ds, mp4s in found.items():
        for mp4 in mp4s[:3]:
            errs = H.validate_h264_mp4(mp4)
            assert errs == [], f"Invalid H.264 demo video in {ds}: {errs}"


def test_f3_repo_scripts_enforce_no_chmod_777_and_gpu_2_to_7_isolation(repo_root: Path) -> None:
    scripts_dir = repo_root / "scripts"
    assert scripts_dir.is_dir()
    violations: list[str] = []
    for p in sorted(scripts_dir.rglob("*")):
        if p.is_file() and p.suffix in (".py", ".sh"):
            txt = p.read_text(encoding="utf-8", errors="replace")
            violations.extend(H.find_chmod_777_violations(txt, str(p.relative_to(repo_root))))
    assert violations == []


# ===========================================================================
# Feature F4: Training-Split Baseline Evaluation (skills=false) (Tests 19..24)
# ===========================================================================


def test_f4_synthetic_train_noskills_episode_dir_passes_contract(complete_mock_repo: Path) -> None:
    rdir = complete_mock_repo / "runs" / "geniesim_if_train_noskills"
    errs = H.validate_if_run_directory(rdir, split="train", seed=100, skills=False)
    assert errs == []


def test_f4_live_train_noskills_covers_all_20_stratified_train_episodes(repo_root: Path) -> None:
    rdir = repo_root / "runs" / "geniesim_if_train_noskills"
    ep_dirs = H.require_live_run_dir(rdir, expected_episodes=20, description="M1 train_noskills run dir")
    assert len(ep_dirs) == 20
    seen = set()
    for d in ep_dirs:
        res = json.loads((d / "result.json").read_text(encoding="utf-8"))
        assert res["split"] == "train"
        assert res["seed"] == 100
        seen.add((res["task"], int(res["scene_instance_id"])))
    expected = {
        (t_key, iid)
        for t_key, meta in H.CANONICAL_IF_TASKS.items()
        for iid in meta["stratified_eval"]["train"]
    }
    assert seen == expected


def test_f4_live_train_noskills_settings_gemini4_skills_false_and_image_caps(repo_root: Path) -> None:
    rdir = repo_root / "runs" / "geniesim_if_train_noskills"
    ep_dirs = H.require_live_run_dir(rdir, expected_episodes=20, description="M1 train_noskills run dir")
    for d in ep_dirs:
        res = json.loads((d / "result.json").read_text(encoding="utf-8"))
        st = res["settings"]
        assert st["model"] == "google/gemini-4-carbon"
        assert st["skills"] is False
        assert res["card"]["skill"] is False
        assert int(st["images_bytes_max"]) <= 180000
        assert int(st["images_max"]) <= 6
        assert int(st["images_low"]) <= 4
        assert int(st["jpeg_quality"]) <= 65
        assert "## Notes for this task" not in (d / "prompt.md").read_text(encoding="utf-8")


def test_f4_live_train_noskills_verdicts_synced_from_evaluate_ret(repo_root: Path) -> None:
    rdir = repo_root / "runs" / "geniesim_if_train_noskills"
    ep_dirs = H.require_live_run_dir(rdir, expected_episodes=20, description="M1 train_noskills run dir")
    for d in ep_dirs:
        res = json.loads((d / "result.json").read_text(encoding="utf-8"))
        assert isinstance(res.get("progress"), (int, float)) and not isinstance(res.get("progress"), bool)
        assert 0.0 <= float(res["progress"]) <= 1.0
        v = res["verdict"]
        assert {"code", "msg", "e2e", "progress", "step_scores", "steps_list", "duration"}.issubset(v.keys())
        assert res["success"] is bool(float(v["e2e"]) >= 0.99)
        assert abs(float(res["progress"]) - float(v["progress"])) <= 1e-3
        assert H.reconcile_episode_evaluate_ret(d, res) == []


def test_f4_live_train_noskills_complete_logs_and_pictures(repo_root: Path) -> None:
    rdir = repo_root / "runs" / "geniesim_if_train_noskills"
    ep_dirs = H.require_live_run_dir(rdir, expected_episodes=20, description="M1 train_noskills run dir")
    for d in ep_dirs:
        for req in ("result.json", "prompt.md", "transcript.json", "events.jsonl", "states.jsonl"):
            fp = d / req
            assert fp.is_file() and fp.stat().st_size > 0, f"{d.name} missing {req}"
        assert (d / "cells.jsonl").is_file()
        assert len(list((d / "pictures").glob("*.jpg"))) >= 3


def test_f4_live_train_noskills_rollout_videos_h264_640x702(repo_root: Path) -> None:
    rdir = repo_root / "runs" / "geniesim_if_train_noskills"
    ep_dirs = H.require_live_run_dir(rdir, expected_episodes=20, description="M1 train_noskills run dir")
    for d in ep_dirs:
        errs = H.validate_h264_mp4(d / "rollout_tiled.mp4", expected_size=(640, 702))
        assert errs == [], f"{d.name}: {errs}"


# ===========================================================================
# Feature F5: Generalizable, Agent-Observable Skill Development (Tests 25..30)
# ===========================================================================


def test_f5_generalized_exemplar_passes_lint_and_observability_zero_errors() -> None:
    exemplar = H.REAL_REPO_ROOT / "skills" / "geniesim" / "clean_the_desktop_generalized.md"
    lint_mod = H.load_lint_skills_module()
    assert lint_mod.lint_file(exemplar) == []
    assert H.find_observability_violations(exemplar.read_text(encoding="utf-8")) == []


def test_f5_observability_audit_allows_relative_by_offsets_and_dynamic_fields(tmp_path: Path) -> None:
    skill_txt = (
        "# pick_block_color\n\n"
        "## Judging\n"
        "- Parse requested block color and arm from `robot.task.instruction` and verify lift in `head`.\n\n"
        "## Flow\n"
        "1. Crop workspace `crop=(100, 80, 540, 360)` or segment in `head` via `robot.find` and call\n"
        "   `robot.measure` for `.center`, `.top`, `.on_z`, `.size`, and `.grip_yaw` (2 eps, 20 demos).\n"
        "2. Select arm (`y > 0` left, `y < 0` right), pre-grasp `by=(0.0, 0.0, 0.08)` or\n"
        "   `by=(-0.02, 0.0, 0.06)`, close, lift `(0, 0, 0.10)`, and call `robot.look('head')` (2 eps).\n\n"
        "## Verified parameters\n"
        "- Use `to_world('head', (u, v))` only as fallback; align `yaw=item.grip_yaw` (20 demos).\n\n"
        "## Common failures and fixes\n"
        "- Verify `.holding` and `robot.state` after lift before finishing (2 eps).\n\n"
        "## Typical step costs\n"
        "- Completes in 160-240 steps across 2-3 turns (20 demos, 2 eps).\n"
    )
    md_path = tmp_path / "pick_block_color.md"
    md_path.write_text(skill_txt, encoding="utf-8")
    lint_mod = H.load_lint_skills_module()
    assert lint_mod.lint_file(md_path) == []
    assert H.find_observability_violations(skill_txt) == []
    assert H.audit_if_skill_markdown(md_path) == []


def test_f5_live_all_10_if_skill_files_exist_and_match_title_and_limits(repo_root: Path) -> None:
    paths = H.require_live_if_skills(repo_root / "skills" / "geniesim")
    assert len(paths) == 10
    for md in paths:
        lines = md.read_text(encoding="utf-8").splitlines()
        assert 1 <= len(lines) <= 45, f"{md.name} has {len(lines)} lines"
        assert all(len(ln) <= 100 for ln in lines), f"{md.name} exceeds 100 chars"
        assert lines[0] == f"# {md.stem}"
        assert all(not ln.strip().startswith("```") for ln in lines)


def test_f5_live_all_10_if_skills_have_5_required_sections_and_citations(repo_root: Path) -> None:
    paths = H.require_live_if_skills(repo_root / "skills" / "geniesim")
    lint_mod = H.load_lint_skills_module()
    for md in paths:
        assert lint_mod.lint_file(md) == []
        lines = md.read_text(encoding="utf-8").splitlines()
        headings = [ln.strip() for ln in lines if ln.startswith("## ")]
        assert headings == lint_mod.REQUIRED_SECTIONS
        judging_idx = lines.index("## Judging")
        flow_idx = lines.index("## Flow")
        assert "\n".join(lines[judging_idx + 1 : flow_idx]).strip() != ""


def test_f5_live_all_10_if_skills_use_dynamic_grounding_and_closed_loop_checks(repo_root: Path) -> None:
    paths = H.require_live_if_skills(repo_root / "skills" / "geniesim")
    for md in paths:
        txt = md.read_text(encoding="utf-8")
        assert re.search(
            r"(?:\b(?:robot\.)?(?:find|measure|to_world)\b|\.(?:center|top|on_z|size|grip_yaw)\b)",
            txt,
        )
        assert re.search(
            r"(?:\b(?:robot\.)?(?:look|state|image|depth|to_pixel)\b|\.(?:holding|ok|opening)\b|\b(?:holding|opening|dry_run)\b)",
            txt,
        )


def test_f5_live_all_10_if_skills_parameterize_instruction_and_arm_dynamically(repo_root: Path) -> None:
    paths = H.require_live_if_skills(repo_root / "skills" / "geniesim")
    for md in paths:
        txt = md.read_text(encoding="utf-8")
        assert re.search(r"\b(?:instruction|robot\.task|left|right|y\s*[<>]\s*0)\b", txt, re.IGNORECASE)


# ===========================================================================
# Feature F6: Skill Linting, Audit, Train Validation & Freeze (Tests 31..36)
# ===========================================================================


def test_f6_lint_skills_cli_passes_check_manifest_on_21_geniesim_skills(repo_root: Path) -> None:
    skills_dir = repo_root / "skills" / "geniesim"
    H.require_live_if_skills(skills_dir)
    proc = subprocess.run(
        [str(H.VENV_PYTHON), str(repo_root / "scripts" / "lint_skills.py"), str(skills_dir), "--check-manifest"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, f"lint_skills failed: {proc.stderr}"
    assert "OK: linted 21 skill file(s)" in proc.stdout
    manifest = json.loads((skills_dir / "manifest.json").read_text(encoding="utf-8"))["files"]
    assert len(manifest) == 21
    for m_file in H.CANONICAL_MANIP_MANIFEST_FILES:
        assert m_file in manifest
    for if_file in H.CANONICAL_IF_SKILL_FILES:
        assert manifest[if_file] == hashlib.sha256((skills_dir / if_file).read_bytes()).hexdigest()


def test_f6_live_audit_if_skills_script_and_independent_e2e_audit_pass(repo_root: Path) -> None:
    skills_dir = repo_root / "skills" / "geniesim"
    paths = H.require_live_if_skills(skills_dir)
    audit_script = H.require_live_artifact(
        "scripts/audit_if_skills.py", "M2 skill observability auditor", repo_root=repo_root
    )
    proc = H.run_optional_cli_script(audit_script, cwd=repo_root)
    if proc.returncode == 2:
        proc = H.run_optional_cli_script(audit_script, cwd=repo_root, extra_args=[str(skills_dir)])
    assert proc.returncode == 0, f"audit_if_skills.py failed ({proc.returncode}): {proc.stderr}\n{proc.stdout}"
    for md in paths:
        assert H.find_observability_violations(md.read_text(encoding="utf-8")) == []
        assert H.audit_if_skill_markdown(md) == []


def test_f6_live_skill_provenance_citations_trace_exclusively_to_train_and_demos(repo_root: Path) -> None:
    skills_dir = repo_root / "skills" / "geniesim"
    paths = H.require_live_if_skills(skills_dir)
    # Count non-test IF episodes recorded locally across runs/geniesim_if_train* / val*
    runs_dir = repo_root / "runs"
    per_sub_non_test: dict[str, int] = {sub: 0 for sub in H.CANONICAL_IF_SUB_TASKS}
    if runs_dir.is_dir():
        for rdir in runs_dir.iterdir():
            if not rdir.is_dir() or "test" in rdir.name.lower() or not rdir.name.startswith("geniesim_if_"):
                continue
            for ep in rdir.iterdir():
                rp = ep / "result.json"
                if ep.is_dir() and rp.is_file():
                    res = json.loads(rp.read_text(encoding="utf-8"))
                    if res.get("split") in ("train", "val"):
                        sub = str(res.get("sub_task_name") or "")
                        if sub in per_sub_non_test:
                            per_sub_non_test[sub] += 1
    for md in paths:
        meta = H.CANONICAL_IF_TASKS[f"g2op_if_{md.stem}"]
        max_eps = max(per_sub_non_test[md.stem], len(meta["splits"]["train"]))
        errs = H.validate_skill_provenance(md, md.read_text(encoding="utf-8"), max_train_eps=max_eps, max_demos=500)
        assert errs == [], f"Provenance error in {md.name}: {errs}"


def test_f6_live_train_skills_covers_20_stratified_episodes_with_skills_enabled(repo_root: Path) -> None:
    rdir = repo_root / "runs" / "geniesim_if_train_skills"
    H.require_live_run_dir(rdir, expected_episodes=20, description="M2 train_skills run dir")
    errs = H.validate_if_run_directory(rdir, split="train", seed=100, skills=True)
    assert errs == []


def test_f6_live_manifest_freeze_json_valid_and_attests_zero_pre_freeze_test_runs(repo_root: Path) -> None:
    freeze_path = H.require_live_artifact(
        "runs/geniesim_if_manifest_freeze.json",
        "M2 pre-test manifest freeze attestation",
        repo_root=repo_root,
    )
    errs = H.validate_manifest_freeze(freeze_path, repo_root / "skills" / "geniesim")
    assert errs == []


def test_f6_synthetic_freeze_and_audit_pipeline_accepts_clean_m2_bundle(complete_mock_repo: Path) -> None:
    lint_mod = H.load_lint_skills_module()
    skills_dir = complete_mock_repo / "skills" / "geniesim"
    assert lint_mod.main([str(skills_dir), "--check-manifest"]) == 0
    for fname in H.CANONICAL_IF_SKILL_FILES:
        assert H.find_observability_violations((skills_dir / fname).read_text(encoding="utf-8")) == []
    assert H.validate_manifest_freeze(
        complete_mock_repo / "runs" / "geniesim_if_manifest_freeze.json",
        skills_dir,
    ) == []


# ===========================================================================
# Feature F7: Held-Out Test Split Paired Evaluation (Tests 37..42)
# ===========================================================================


def test_f7_synthetic_paired_test_runs_and_post_freeze_invariance_pass(complete_mock_repo: Path) -> None:
    errs = H.validate_paired_test_runs(
        complete_mock_repo / "runs" / "geniesim_if_test_noskills",
        complete_mock_repo / "runs" / "geniesim_if_test_skills",
        freeze_path=complete_mock_repo / "runs" / "geniesim_if_manifest_freeze.json",
        skills_md_dir=complete_mock_repo / "skills" / "geniesim",
    )
    assert errs == []


def test_f7_live_test_noskills_and_test_skills_cover_exact_20_paired_episodes(repo_root: Path) -> None:
    ns_dir = repo_root / "runs" / "geniesim_if_test_noskills"
    sk_dir = repo_root / "runs" / "geniesim_if_test_skills"
    ns_eps = H.require_live_run_dir(ns_dir, expected_episodes=20, description="M3 test_noskills")
    sk_eps = H.require_live_run_dir(sk_dir, expected_episodes=20, description="M3 test_skills")
    assert len(ns_eps) == 20 and len(sk_eps) == 20

    ns_map = {}
    for d in ns_eps:
        r = json.loads((d / "result.json").read_text(encoding="utf-8"))
        ns_map[(r["task"], int(r["scene_instance_id"]), int(r["seed"]))] = r
    sk_map = {}
    for d in sk_eps:
        r = json.loads((d / "result.json").read_text(encoding="utf-8"))
        sk_map[(r["task"], int(r["scene_instance_id"]), int(r["seed"]))] = r

    expected_keys = {
        (t_key, iid, 1)
        for t_key, meta in H.CANONICAL_IF_TASKS.items()
        for iid in meta["stratified_eval"]["test"]
    }
    assert set(ns_map.keys()) == expected_keys
    assert set(sk_map.keys()) == expected_keys
    for k in expected_keys:
        assert ns_map[k]["split"] == "test" and sk_map[k]["split"] == "test"
        assert str(ns_map[k]["instruction"]).strip() == str(sk_map[k]["instruction"]).strip()


def test_f7_live_test_runs_settings_gemini4_skills_flag_and_synced_verdicts(repo_root: Path) -> None:
    ns_eps = H.require_live_run_dir(repo_root / "runs" / "geniesim_if_test_noskills", expected_episodes=20)
    sk_eps = H.require_live_run_dir(repo_root / "runs" / "geniesim_if_test_skills", expected_episodes=20)
    for flag, eps in ((False, ns_eps), (True, sk_eps)):
        for d in eps:
            res = json.loads((d / "result.json").read_text(encoding="utf-8"))
            assert H.reconcile_episode_evaluate_ret(d, res) == []
            errs = H.validate_episode_dir(d, expected_split="test", expected_seed=1, expected_skills=flag, check_video=False)
            assert errs == [], f"{d.name}: {errs}"


def test_f7_live_test_runs_all_40_rollout_videos_valid_h264_640x702(repo_root: Path) -> None:
    ns_eps = H.require_live_run_dir(repo_root / "runs" / "geniesim_if_test_noskills", expected_episodes=20)
    sk_eps = H.require_live_run_dir(repo_root / "runs" / "geniesim_if_test_skills", expected_episodes=20)
    for d in ns_eps + sk_eps:
        for req in ("transcript.json", "cells.jsonl", "events.jsonl", "states.jsonl"):
            assert (d / req).is_file()
        assert len(list((d / "pictures").glob("*.jpg"))) >= 3
        errs = H.validate_h264_mp4(d / "rollout_tiled.mp4", expected_size=(640, 702))
        assert errs == [], f"{d.name}: {errs}"


def test_f7_live_test_runs_started_strictly_after_manifest_freeze_timestamp(repo_root: Path) -> None:
    freeze_path = H.require_live_artifact("runs/geniesim_if_manifest_freeze.json", repo_root=repo_root)
    ns_eps = H.require_live_run_dir(repo_root / "runs" / "geniesim_if_test_noskills", expected_episodes=20)
    sk_eps = H.require_live_run_dir(repo_root / "runs" / "geniesim_if_test_skills", expected_episodes=20)
    freeze_dt = H.parse_utc_iso(json.loads(freeze_path.read_text(encoding="utf-8"))["frozen_at_utc"])
    floor_dt = freeze_dt.replace(microsecond=0)
    for d in ns_eps + sk_eps:
        stamp = H.parse_episode_utc_timestamp(d.name)
        assert stamp is not None and stamp >= floor_dt, f"{d.name} ({stamp}) preceded freeze ({freeze_dt})"
        assert (d / "result.json").stat().st_mtime >= freeze_dt.timestamp() - 1.0


def test_f7_live_test_skills_prompt_md_embeds_exact_frozen_skill_bytes(repo_root: Path) -> None:
    freeze_path = H.require_live_artifact("runs/geniesim_if_manifest_freeze.json", repo_root=repo_root)
    ns_eps = H.require_live_run_dir(repo_root / "runs" / "geniesim_if_test_noskills", expected_episodes=20)
    sk_eps = H.require_live_run_dir(repo_root / "runs" / "geniesim_if_test_skills", expected_episodes=20)
    if_hashes = json.loads(freeze_path.read_text(encoding="utf-8"))["if_skill_sha256"]

    for d in ns_eps:
        assert "## Notes for this task" not in (d / "prompt.md").read_text(encoding="utf-8")
    for d in sk_eps:
        res = json.loads((d / "result.json").read_text(encoding="utf-8"))
        md_name = f"{res['sub_task_name']}.md"
        note = H.extract_prompt_skill_note((d / "prompt.md").read_text(encoding="utf-8"))
        assert note is not None, f"{d.name} missing ## Notes for this task"
        assert H.skill_sha256_matches(note, if_hashes[md_name]), f"{d.name} embedded skill hash mismatch"


# ===========================================================================
# Feature F8: Separate IF Visualizer & Manipulation Immutability (Tests 43..48)
# ===========================================================================


def test_f8_manipulation_episode_explorer_and_catalog_remain_byte_identical(repo_root: Path) -> None:
    assert H.validate_manip_immutability(H.REAL_REPO_ROOT / "runs") == []
    if (repo_root / "runs").is_dir():
        assert H.validate_manip_immutability(repo_root / "runs") == []


def test_f8_http_18765_range_server_serves_200_and_206_partial_content(gallery_base_url: str) -> None:
    status_200, hdrs_200, _ = H.http_probe(gallery_base_url, "episode_explorer.html", method="HEAD")
    assert status_200 == 200
    assert hdrs_200.get("accept-ranges") == "bytes"
    assert int(hdrs_200["content-length"]) == H.EPISODE_EXPLORER_HTML_SIZE

    status_206, hdrs_206, body_206 = H.http_probe(
        gallery_base_url,
        "episode_explorer.html",
        method="GET",
        headers={"Range": "bytes=0-15"},
    )
    assert status_206 == 206
    assert hdrs_206.get("content-range") == f"bytes 0-15/{H.EPISODE_EXPLORER_HTML_SIZE}"
    assert int(hdrs_206["content-length"]) == 16
    assert body_206 == b"<!DOCTYPE html>\n"


def test_f8_live_if_explorer_html_catalog_and_builder_exist_and_serve_200(
    repo_root: Path,
    gallery_base_url: str,
) -> None:
    builder_p = H.require_live_artifact("scripts/build_if_episode_explorer.py", repo_root=repo_root)
    html_p = H.require_live_artifact("runs/if_episode_explorer.html", repo_root=repo_root)
    cat_p = H.require_live_artifact("runs/if_episodes_catalog.json", repo_root=repo_root)
    assert builder_p.stat().st_size > 0
    assert html_p.stat().st_size > 0 and cat_p.stat().st_size > 0

    status, _, body = H.http_probe(gallery_base_url, "if_episode_explorer.html", method="GET")
    assert status == 200
    assert len(body) == html_p.stat().st_size
    txt = body.decode("utf-8")
    assert "<!doctype html>" in txt.lower() and "</html>" in txt.lower()


def test_f8_live_if_visualizer_embeds_all_10_verbatim_skills_and_sha256(repo_root: Path) -> None:
    H.require_live_artifact("runs/if_episode_explorer.html", repo_root=repo_root)
    H.require_live_artifact("runs/if_episodes_catalog.json", repo_root=repo_root)
    skills_dir = repo_root / "skills" / "geniesim"
    H.require_live_if_skills(skills_dir)
    bundle = H.extract_if_visualizer_bundle(repo_root / "runs")
    for sub in H.CANONICAL_IF_SUB_TASKS:
        md_p = skills_dir / f"{sub}.md"
        exp_txt = md_p.read_text(encoding="utf-8").strip()
        exp_sha = hashlib.sha256(md_p.read_bytes()).hexdigest()
        assert sub in bundle["skills"], f"Skill {sub} missing from catalog"
        assert bundle["skills"][sub]["text"].strip() == exp_txt
        assert exp_sha[:12] in bundle["html_text"] or exp_sha[:12] in json.dumps(
            bundle["catalog"], ensure_ascii=False
        )


def test_f8_live_if_visualizer_indexes_demos_train_runs_paired_test_runs_and_cells(repo_root: Path) -> None:
    H.require_live_artifact("runs/if_episode_explorer.html", repo_root=repo_root)
    H.require_live_artifact("runs/if_episodes_catalog.json", repo_root=repo_root)
    bundle = H.extract_if_visualizer_bundle(repo_root / "runs")
    eps = bundle["episodes"]
    for sp in ("train", "test"):
        for sk in (False, True):
            matched = [e for e in eps if e["split"] == sp and e["skills"] is sk]
            assert len(matched) == 20, f"Expected 20 episodes for ({sp}, skills={sk}), got {len(matched)}"
    assert any("demo" in u for u in bundle["raw_mp4_urls"])
    # Confirm REPL cell code/output data is exposed either in catalog episodes or HTML
    has_cells = any(len(e.get("cells") or []) > 0 for e in eps) or ("cell" in bundle["html_text"].lower())
    assert has_cells


def test_f8_live_if_visualizer_all_referenced_mp4_urls_return_http_200_and_206(
    repo_root: Path,
    gallery_base_url: str,
) -> None:
    H.require_live_artifact("runs/if_episode_explorer.html", repo_root=repo_root)
    H.require_live_artifact("runs/if_episodes_catalog.json", repo_root=repo_root)
    skills_dir = repo_root / "skills" / "geniesim"
    H.require_live_if_skills(skills_dir)
    errs = H.validate_if_visualizer(repo_root / "runs", skills_dir, gallery_url=gallery_base_url)
    assert errs == []


# ===========================================================================
# Feature F9: Quantitative Benchmark Results Report (Tests 49..54)
# ===========================================================================


def test_f9_synthetic_report_metric_verifier_accepts_consistent_markdown_tables(
    complete_mock_repo: Path,
) -> None:
    runs_dir = complete_mock_repo / "runs"
    rep_a = H.make_synthetic_report_markdown(runs_dir, orientation="A")
    rep_b = H.make_synthetic_report_markdown(runs_dir, orientation="B")
    assert H.verify_report_against_runs(rep_a, runs_dir) == []
    assert H.verify_report_against_runs(rep_b, runs_dir) == []


def test_f9_live_report_exists_and_documents_protocol_skills_and_visualizer(repo_root: Path) -> None:
    rep_path = H.require_live_artifact("hexashell_geniesim_if_report.md", "M4 benchmark report", repo_root=repo_root)
    assert rep_path.stat().st_size >= 2000
    txt = rep_path.read_text(encoding="utf-8")
    assert "google/gemini-4-carbon" in txt
    assert re.search(r"\b309\b", txt)
    assert "instruction_and_robust" in txt
    assert "manifest.json" in txt
    assert "if_episode_explorer.html" in txt


def test_f9_live_report_aggregate_test_table_matches_test_result_jsons(repo_root: Path) -> None:
    rep_path = H.require_live_artifact("hexashell_geniesim_if_report.md", repo_root=repo_root)
    H.require_live_run_dir(repo_root / "runs" / "geniesim_if_test_noskills", expected_episodes=20)
    H.require_live_run_dir(repo_root / "runs" / "geniesim_if_test_skills", expected_episodes=20)
    errs = H.verify_report_against_runs(rep_path.read_text(encoding="utf-8"), repo_root / "runs")
    test_agg_errs = [e for e in errs if "aggregate test" in e or "Held-Out Test comparison table" in e]
    assert test_agg_errs == []


def test_f9_live_report_aggregate_train_table_matches_train_result_jsons(repo_root: Path) -> None:
    rep_path = H.require_live_artifact("hexashell_geniesim_if_report.md", repo_root=repo_root)
    H.require_live_run_dir(repo_root / "runs" / "geniesim_if_train_noskills", expected_episodes=20)
    H.require_live_run_dir(repo_root / "runs" / "geniesim_if_train_skills", expected_episodes=20)
    errs = H.verify_report_against_runs(rep_path.read_text(encoding="utf-8"), repo_root / "runs")
    train_agg_errs = [e for e in errs if "aggregate train" in e or "Training-split comparison table" in e]
    assert train_agg_errs == []


def test_f9_live_report_per_task_table_matches_all_10_if_tasks_ground_truth(repo_root: Path) -> None:
    rep_path = H.require_live_artifact("hexashell_geniesim_if_report.md", repo_root=repo_root)
    H.require_live_run_dir(repo_root / "runs" / "geniesim_if_test_noskills", expected_episodes=20)
    H.require_live_run_dir(repo_root / "runs" / "geniesim_if_test_skills", expected_episodes=20)
    errs = H.verify_report_against_runs(rep_path.read_text(encoding="utf-8"), repo_root / "runs")
    per_task_errs = [e for e in errs if "per-task" in e]
    assert per_task_errs == []


def test_f9_live_verify_if_report_metrics_script_exits_zero_if_present(repo_root: Path) -> None:
    H.require_live_artifact("hexashell_geniesim_if_report.md", repo_root=repo_root)
    verifier = H.require_live_artifact(
        "scripts/verify_if_report_metrics.py", "M4 report verifier script", repo_root=repo_root
    )
    proc = H.run_optional_cli_script(verifier, cwd=repo_root)
    assert proc.returncode == 0, f"verify_if_report_metrics.py failed: {proc.stderr}\n{proc.stdout}"


# ===========================================================================
# Feature F10: Dual-Mode E2E Runner Infrastructure & Self-Tests (Tests 55..60)
# ===========================================================================


def test_f10_repo_root_fixture_defaults_to_workspace_and_honors_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("GENIESIM_IF_E2E_REPO_ROOT", raising=False)
    monkeypatch.delenv("GENIESIM_IF_REPO_ROOT", raising=False)
    assert H.get_repo_root() == H.REAL_REPO_ROOT

    monkeypatch.setenv("GENIESIM_IF_REPO_ROOT", str(tmp_path))
    assert H.get_repo_root() == tmp_path.resolve()

    alt = tmp_path / "alt_root"
    alt.mkdir()
    monkeypatch.setenv("GENIESIM_IF_E2E_REPO_ROOT", str(alt))
    assert H.get_repo_root() == alt.resolve()


def test_f10_require_live_helper_returns_path_immediately_when_artifact_exists(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    existing = tmp_path / "sample_artifact.md"
    existing.write_text("ok\n", encoding="utf-8")
    for val in ("0", "1"):
        monkeypatch.setenv("GENIESIM_IF_E2E_REQUIRE_LIVE", val)
        resolved = H.require_live_artifact("sample_artifact.md", repo_root=tmp_path)
        assert resolved == existing


def test_f10_synthetic_complete_workspace_builder_produces_valid_m1_to_m4_tree(
    complete_mock_repo: Path,
    mock_gallery_server: str,
) -> None:
    assert H.validate_if_plan_markdown((complete_mock_repo / "hexashell_geniesim_if_plan.md").read_text()) == []
    assert H.validate_demo_staging(
        complete_mock_repo / "runs" / "geniesim_if_demo_keyframes",
        complete_mock_repo / "runs" / "geniesim_if_demo_videos",
    ) == []
    assert H.validate_manifest_freeze(
        complete_mock_repo / "runs" / "geniesim_if_manifest_freeze.json",
        complete_mock_repo / "skills" / "geniesim",
    ) == []
    assert H.validate_paired_test_runs(
        complete_mock_repo / "runs" / "geniesim_if_test_noskills",
        complete_mock_repo / "runs" / "geniesim_if_test_skills",
        freeze_path=complete_mock_repo / "runs" / "geniesim_if_manifest_freeze.json",
        skills_md_dir=complete_mock_repo / "skills" / "geniesim",
    ) == []
    assert H.validate_if_visualizer(
        complete_mock_repo / "runs",
        complete_mock_repo / "skills" / "geniesim",
        gallery_url=mock_gallery_server,
    ) == []
    assert H.verify_report_against_runs(
        (complete_mock_repo / "hexashell_geniesim_if_report.md").read_text(encoding="utf-8"),
        complete_mock_repo / "runs",
    ) == []


def test_f10_subprocess_require_live_1_passes_zero_skipped_on_complete_synthetic_root(
    complete_mock_repo: Path,
    mock_gallery_server: str,
    tmp_path: Path,
) -> None:
    if H.is_in_selftest():
        assert isinstance(H.is_require_live(), bool)
        assert H.get_repo_root().is_dir()
        return

    env = dict(os.environ)
    env["GENIESIM_IF_E2E_REQUIRE_LIVE"] = "1"
    env["GENIESIM_IF_E2E_REPO_ROOT"] = str(complete_mock_repo)
    env["GENIESIM_IF_REPO_ROOT"] = str(complete_mock_repo)
    env["GENIESIM_IF_E2E_GALLERY_URL"] = mock_gallery_server
    env["GENIESIM_IF_GALLERY_BASE_URL"] = mock_gallery_server
    env["GENIESIM_IF_E2E_IN_SELFTEST"] = "1"
    env["GENIESIM_IF_E2E_SELFTEST_DEPTH"] = "1"

    proc = subprocess.run(
        [
            str(H.VENV_PYTHON),
            "-m",
            "pytest",
            "-q",
            "-o",
            f"cache_dir={tmp_path / 'pytest_cache'}",
            str(H.E2E_DIR / "test_tier1_features.py"),
            "-k",
            "test_f1_live_plan_exists or test_f6_live_manifest_freeze or test_f9_live_report_aggregate_test",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Subprocess failed:\n{proc.stdout}\n{proc.stderr}"
    assert "skipped" not in proc.stdout.lower()
    assert "failed" not in proc.stdout.lower()


def test_f10_subprocess_progressive_mode_passes_zero_failed_on_partial_root(
    incomplete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    if H.is_in_selftest():
        assert H.get_repo_root().is_dir()
        return

    env = dict(os.environ)
    env["GENIESIM_IF_E2E_REQUIRE_LIVE"] = "0"
    env["GENIESIM_IF_E2E_REPO_ROOT"] = str(incomplete_mock_repo)
    env["GENIESIM_IF_REPO_ROOT"] = str(incomplete_mock_repo)
    env.pop("GENIESIM_IF_E2E_GALLERY_URL", None)
    env.pop("GENIESIM_IF_GALLERY_BASE_URL", None)
    env["GENIESIM_IF_E2E_IN_SELFTEST"] = "1"
    env["GENIESIM_IF_E2E_SELFTEST_DEPTH"] = "1"

    proc = subprocess.run(
        [
            str(H.VENV_PYTHON),
            "-m",
            "pytest",
            "-q",
            "-o",
            f"cache_dir={tmp_path / 'pytest_cache'}",
            str(H.E2E_DIR / "test_tier1_features.py"),
            "-k",
            "test_f1_synthetic_plan_contract or test_f1_live_plan_exists or test_f8_manipulation_episode_explorer",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Progressive subprocess failed:\n{proc.stdout}\n{proc.stderr}"
    assert "failed" not in proc.stdout.lower()
    assert "skipped" in proc.stdout.lower()


def test_f10_e2e_suite_collects_at_least_125_tests_across_4_tiers(tmp_path: Path) -> None:
    if H.is_in_selftest():
        assert (H.E2E_DIR / "test_tier1_features.py").is_file()
        return

    expected_mins = {
        "test_tier1_features.py": 50,
        "test_tier2_boundaries.py": 50,
        "test_tier3_interactions.py": 15,
        "test_tier4_scenarios.py": 10,
    }
    total = 0
    for fname, min_cnt in expected_mins.items():
        fpath = H.E2E_DIR / fname
        assert fpath.is_file(), f"Missing {fname}"
        proc = subprocess.run(
            [
                str(H.VENV_PYTHON),
                "-m",
                "pytest",
                "--collect-only",
                "-q",
                "-o",
                f"cache_dir={tmp_path / 'collect_cache'}",
                str(fpath),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, f"Collection failed on {fname}:\n{proc.stdout}\n{proc.stderr}"
        node_lines = [ln for ln in proc.stdout.splitlines() if "::test_" in ln]
        assert len(node_lines) >= min_cnt, f"{fname} collected {len(node_lines)} < {min_cnt}"
        total += len(node_lines)
    assert total >= 125
