"""Tier 2: 74 boundary, corner, and negative rejection tests across F1..F10."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

import helpers as H


# ===========================================================================
# Feature F1 Boundaries & Rejections (Tests 1..6)
# ===========================================================================


def test_f1_rejects_plan_missing_one_of_10_if_tasks() -> None:
    plan_txt = H.make_synthetic_plan_markdown()
    corrupted = plan_txt.replace("g2op_if_straighten_object", "g2op_if_other_placeholder")
    errs = H.validate_if_plan_markdown(corrupted)
    assert any("g2op_if_straighten_object" in e for e in errs), f"Expected missing task error, got {errs}"


def test_f1_rejects_plan_with_overlapping_train_and_test_instance_ids() -> None:
    plan_txt = H.make_synthetic_plan_markdown()
    # Inject instance 6 (a test ID) into train for g2op_if_pick_billiards_color
    corrupted = plan_txt.replace("`0,1,2,12,13,14`", "`0,1,2,6,13,14`", 1)
    errs = H.validate_if_plan_markdown(corrupted)
    assert any("overlap" in e and "g2op_if_pick_billiards_color" in e for e in errs), f"Got {errs}"


def test_f1_rejects_plan_with_wrong_total_instances_308_or_310() -> None:
    base = H.make_synthetic_plan_markdown()
    for wrong_total in ("308", "310"):
        corrupted = base.replace("309", wrong_total)
        errs = H.validate_if_plan_markdown(corrupted)
        assert any("309" in e for e in errs), f"Did not reject total={wrong_total}: {errs}"


def test_f1_rejects_plan_with_dataset_typo_billiards_or_missing_parens() -> None:
    base = H.make_synthetic_plan_markdown()
    typo_1 = base.replace("pick_billards_color_500", "pick_billiards_color_500")
    errs_1 = H.validate_if_plan_markdown(typo_1)
    assert any("pick_billards_color_500" in e for e in errs_1)

    typo_2 = base.replace("pick_follow_logic_(or)_500", "pick_follow_logic_or_500")
    errs_2 = H.validate_if_plan_markdown(typo_2)
    assert any("pick_follow_logic_(or)_500" in e for e in errs_2)


def test_f1_rejects_plan_advocating_chmod_777_or_missing_vertex_caps() -> None:
    base = H.make_synthetic_plan_markdown()
    unsafe_plan = base + "\nRun `chmod" + " 777 /workspace/output` before starting benchmark.\n"
    errs_chmod = H.validate_if_plan_markdown(unsafe_plan)
    assert any("chmod" in e and "777" in e for e in errs_chmod)

    no_caps_plan = base.replace("HEXASHELL_IMAGES_BYTES_MAX=180000", "")
    errs_caps = H.validate_if_plan_markdown(no_caps_plan)
    assert any("HEXASHELL_IMAGES_BYTES_MAX" in e or "180000" in e for e in errs_caps)


def test_f1_rejects_empty_or_stub_plan_markdown() -> None:
    for stub in ("", "# Plan\nTBD\n"):
        errs = H.validate_if_plan_markdown(stub)
        assert len(errs) >= 5
        assert any("empty or stub" in e for e in errs)


def test_f1_parses_bold_split_counts_and_rejects_val_overlap_or_tableless_prose_plan() -> None:
    assert H.expand_index_spec("`0, 1, 2, 10, 11` (**5**)") == [0, 1, 2, 10, 11]
    assert H.expand_index_spec("`0..5, 25..30` (**12**)") == [0, 1, 2, 3, 4, 5, 25, 26, 27, 28, 29, 30]

    plan_txt = H.make_synthetic_plan_markdown()
    parsed = H.parse_plan_split_table(plan_txt)
    assert len(parsed) == 10
    assert sum(len(v["val"]) for v in parsed.values()) == 75

    # Inject held-out test ID 6 into Val for g2op_if_pick_billiards_color (Eval Task column must NOT mask Val!)
    val_overlap_plan = plan_txt.replace("`3,4,5,15,16,17`", "`3,4,6,15,16,17`", 1)
    errs_val = H.validate_if_plan_markdown(val_overlap_plan)
    assert any("val ∩ test" in e and "g2op_if_pick_billiards_color" in e for e in errs_val)

    # Prose-only document containing all task/dataset/seed tokens but zero pipe split tables MUST fail closed
    prose_only = "\n".join(ln for ln in plan_txt.splitlines() if not ln.strip().startswith("|"))
    errs_prose = H.validate_if_plan_markdown(prose_only)
    assert any("missing parseable Markdown split table" in e for e in errs_prose)


# ===========================================================================
# Feature F2 Boundaries & Rejections (Tests 7..12)
# ===========================================================================


def test_f2_boundary_instance_indices_19_20_25_50_and_negative(
    repo_root: Path,
    complete_mock_repo: Path,
) -> None:
    active_p, _, _ = H.load_geniesim_modules(repo_root)
    # Test existing manipulation bounds unconditionally
    assert active_p.instance_split("place_block_into_box", 0) == "train"
    assert active_p.instance_split("place_block_into_box", 19) == "test"
    for bad in (-1, 20):
        with pytest.raises(ValueError, match="out of range"):
            active_p.instance_split("place_block_into_box", bad)

    # Test all 4 IF instance-count tiers (19, 20, 25, 50) against mock + live IF protocol
    targets = [H.load_geniesim_modules(complete_mock_repo)[0]]
    if hasattr(active_p, "IF_TASKS") or H.is_require_live():
        live_p, _, _ = H.require_live_if_protocol(repo_root)
        targets.append(live_p)

    tier_cases = [
        ("g2op_if_pick_block_number", 19),
        ("g2op_if_pick_block_color", 20),
        ("g2op_if_pick_billiards_color", 25),
        ("g2op_if_pick_block_size", 50),
    ]
    for p_mod in targets:
        for task_key, n_inst in tier_cases:
            assert p_mod.instance_split(task_key, 0) in {"train", "val", "test"}
            assert p_mod.instance_split(task_key, n_inst - 1) in {"train", "val", "test"}
            for oob in (-1, n_inst, n_inst + 1):
                with pytest.raises(ValueError, match="out of range"):
                    p_mod.instance_split(task_key, oob)


def test_f2_rejects_cross_split_val_and_test_instances_in_train_guard(
    repo_root: Path,
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    active_p, _, active_srv = H.load_geniesim_modules(repo_root)
    targets = [H.load_geniesim_modules(complete_mock_repo)]
    if hasattr(active_p, "IF_TASKS") or H.is_require_live():
        targets.append(H.require_live_if_protocol(repo_root))
    else:
        # Also test existing Manip cross-split guard on active_p
        with pytest.raises(RuntimeError, match="SPLIT GUARD VIOLATION"):
            active_p.assert_split_allowed("train", "place_block_into_box", 5, allow_val_in_train=True)
        srv_m = active_srv.GenieSimServer(cfg={}, result_dir=tmp_path / "srv_m", split="train")
        with pytest.raises(RuntimeError, match="SPLIT GUARD VIOLATION"):
            srv_m.resolve_instance_id("place_block_into_box", {"scene_instance_id": 5}, 0)

    for idx, (p_mod, _, srv_mod) in enumerate(targets):
        # Val IDs (3, 6) rejected in strict train
        with pytest.raises(RuntimeError, match="SPLIT GUARD VIOLATION"):
            p_mod.assert_split_allowed("train", "g2op_if_pick_billiards_color", 3, allow_val_in_train=False)
        with pytest.raises(RuntimeError, match="SPLIT GUARD VIOLATION"):
            p_mod.assert_split_allowed("train", "g2op_if_pick_block_size", 6, allow_val_in_train=False)
        # Test IDs (6, 5, 12) ALWAYS rejected under split='train', even with allow_val_in_train=True!
        for t_key, test_iid in (
            ("g2op_if_pick_billiards_color", 6),
            ("g2op_if_pick_block_number", 5),
            ("g2op_if_pick_block_size", 12),
        ):
            with pytest.raises(RuntimeError, match="SPLIT GUARD VIOLATION"):
                p_mod.assert_split_allowed("train", t_key, test_iid, allow_val_in_train=True)
            with pytest.raises(RuntimeError, match="SPLIT GUARD VIOLATION"):
                p_mod.assert_split_allowed("val", t_key, test_iid)
        # Train ID (0) rejected under split='test'
        with pytest.raises(RuntimeError, match="SPLIT GUARD VIOLATION"):
            p_mod.assert_split_allowed("test", "g2op_if_pick_billiards_color", 0)

        srv = srv_mod.GenieSimServer(cfg={}, result_dir=tmp_path / f"srv_{idx}", split="train")
        with pytest.raises(RuntimeError, match="SPLIT GUARD VIOLATION"):
            srv.resolve_instance_id("g2op_if_pick_billiards_color", {"scene_instance_id": 6}, 0)


def test_f2_rejects_missing_manifest_entry_and_sha256_mismatch_fail_closed(
    repo_root: Path,
    complete_mock_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    tmp_skills = tmp_path / "skills" / "geniesim"
    tmp_skills.mkdir(parents=True, exist_ok=True)
    md_file = tmp_skills / "pick_billiards_color.md"
    md_file.write_text(H.make_synthetic_if_skill_markdown("pick_billiards_color"), encoding="utf-8")

    active_p, _, _ = H.load_geniesim_modules(repo_root)
    session_mods = [H.load_geniesim_modules(complete_mock_repo)[1]]
    if hasattr(active_p, "IF_TASKS") or H.is_require_live():
        _, live_s, _ = H.require_live_if_protocol(repo_root)
        session_mods.append(live_s)

    lint_mod = H.load_lint_skills_module()
    for s_mod in session_mods:
        monkeypatch.setattr(s_mod, "SKILLS", tmp_skills)
        # (a) Missing entry in manifest.json (expected is None) -> MUST fail closed!
        (tmp_skills / "manifest.json").write_text(json.dumps({"files": {}}) + "\n", encoding="utf-8")
        assert lint_mod.main([str(tmp_skills), "--check-manifest"]) == 1
        with pytest.raises(RuntimeError):
            s_mod.skill("pick_billiards_color")

        # (b) Mismatched 64-hex SHA-256 -> MUST fail closed!
        (tmp_skills / "manifest.json").write_text(
            json.dumps({"files": {"pick_billiards_color.md": "0" * 64}}) + "\n",
            encoding="utf-8",
        )
        assert lint_mod.main([str(tmp_skills), "--check-manifest"]) == 1
        with pytest.raises(RuntimeError):
            s_mod.skill("pick_billiards_color")


def test_f2_rejects_dataset_folder_typos_billiards_and_unparenthesized_or(
    repo_root: Path,
    complete_mock_repo: Path,
) -> None:
    # Hermetic registry typos
    bad_tasks = {k: dict(v) for k, v in H.CANONICAL_IF_TASKS.items()}
    bad_tasks["g2op_if_pick_billiards_color"]["dataset"] = "pick_billiards_color_500"
    bad_tasks["g2op_if_pick_follow_logic_or"]["dataset"] = "pick_follow_logic_or_500"
    bad_tasks["g2op_if_pick_block_color"]["dataset"] = "pick_block_color"
    strat = {
        "train": {k: v["stratified_eval"]["train"] for k, v in H.CANONICAL_IF_TASKS.items()},
        "test": {k: v["stratified_eval"]["test"] for k, v in H.CANONICAL_IF_TASKS.items()},
    }
    errs = H.validate_if_task_registry(bad_tasks, tuple(H.CANONICAL_IF_TASKS.keys()), strat)
    assert len(errs) == 3

    active_p, _, _ = H.load_geniesim_modules(repo_root)
    p_mods = [H.load_geniesim_modules(complete_mock_repo)[0]]
    if hasattr(active_p, "IF_TASKS") or H.is_require_live():
        p_mods.append(H.require_live_if_protocol(repo_root)[0])

    for p_mod in p_mods:
        with pytest.raises(ValueError):
            p_mod.resolve_task("pick_billards_color")  # dataset spelling != sub_task spelling
        with pytest.raises(ValueError):
            p_mod.resolve_task("g2op_if_nonexistent")


def test_f2_rejects_invalid_split_names_in_allowed_instances_and_server(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    p_mod, _, srv_mod = H.load_geniesim_modules(repo_root)
    for bad_split in ("", "TRAIN", "dev", "eval", "all"):
        with pytest.raises(ValueError, match="split must be"):
            p_mod.allowed_instances("place_block_into_box", bad_split)
        with pytest.raises(ValueError, match="split must be"):
            srv_mod.GenieSimServer(cfg={}, result_dir=tmp_path / "bad_srv", split=bad_split)


def test_f2_rejects_privileged_problems_json_leakage_in_if_task_card() -> None:
    leaked_card = (
        "# Task card\n\n"
        "Instruction (from the benchmark; it is authoritative): 'Pick up the red block.'\n"
        "Task: g2op_if_pick_block_color (sub_task: pick_block_color, scene_instance_id: 0, split: train)\n"
        "Step budget: 900 steps at 30 Hz (stage StepOut limits: problems.json [300 / 600], checker PickUpOnGripper).\n"
    )
    errs = H.validate_if_task_card(leaked_card)
    assert any("problems.json" in e for e in errs)
    assert any("PickUpOnGripper" in e for e in errs)


# ===========================================================================
# Feature F3 Boundaries & Rejections (Tests 13..18)
# ===========================================================================


def test_f3_rejects_misnamed_dataset_keyframes_or_missing_500_suffix(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    kf_copy = tmp_path / "kf"
    shutil.copytree(complete_mock_repo / "runs" / "geniesim_if_demo_keyframes", kf_copy)
    # Rename pick_billards_color_500_keyframes.json -> typo pick_billiards_color_500_keyframes.json
    (kf_copy / "pick_billards_color_500_keyframes.json").rename(
        kf_copy / "pick_billiards_color_500_keyframes.json"
    )
    idx_obj = json.loads((kf_copy / "index.json").read_text(encoding="utf-8"))
    idx_obj.pop("pick_follow_logic_(or)_500", None)
    (kf_copy / "index.json").write_text(json.dumps(idx_obj), encoding="utf-8")

    errs = H.validate_demo_staging(kf_copy, complete_mock_repo / "runs" / "geniesim_if_demo_videos")
    assert any("pick_billards_color_500" in e for e in errs)
    assert any("pick_follow_logic_(or)_500" in e for e in errs)


def test_f3_rejects_hevc_or_insufficient_demo_mosaic_mp4s(
    complete_mock_repo: Path,
    tiny_media_templates: dict[str, bytes],
    tmp_path: Path,
) -> None:
    vid_copy = tmp_path / "demo_vids"
    shutil.copytree(complete_mock_repo / "runs" / "geniesim_if_demo_videos", vid_copy)
    assert H.validate_demo_staging(complete_mock_repo / "runs" / "geniesim_if_demo_keyframes", vid_copy) == []

    # (a) Drop count to 2 MP4s (< 3 boundary)
    (vid_copy / "pick_block_color_500" / "episode_000002_mosaic.mp4").unlink()
    # (b) Replace one MP4 with HEVC (libx265) and one with 0-byte file
    (vid_copy / "pick_block_shape_500" / "episode_000000_mosaic.mp4").write_bytes(
        tiny_media_templates["hevc_640x702"]
    )
    (vid_copy / "pick_block_number_500" / "episode_000000_mosaic.mp4").write_bytes(b"")

    errs = H.validate_demo_staging(complete_mock_repo / "runs" / "geniesim_if_demo_keyframes", vid_copy)
    assert any("pick_block_color_500" in e and "< 3" in e for e in errs)
    assert any("hevc" in e for e in errs)
    assert any("0-byte" in e for e in errs)


def test_f3_rejects_demo_keyframes_with_zero_demos_or_corrupt_json(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    kf_copy = tmp_path / "kf_bad"
    shutil.copytree(complete_mock_repo / "runs" / "geniesim_if_demo_keyframes", kf_copy)
    (kf_copy / "pick_block_color_500_keyframes.json").write_text(
        json.dumps({"dataset": "pick_block_color_500", "demos_analyzed": 0, "frames_median": 0}),
        encoding="utf-8",
    )
    (kf_copy / "pick_block_shape_500_keyframes.json").write_text("{truncated", encoding="utf-8")

    errs = H.validate_demo_staging(kf_copy, complete_mock_repo / "runs" / "geniesim_if_demo_videos")
    assert any("demos_analyzed <= 0" in e for e in errs)
    assert any("corrupt JSON" in e for e in errs)


def test_f3_rejects_demo_keyframes_leaking_test_split_or_checker_names(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    kf_copy = tmp_path / "kf_leak"
    shutil.copytree(complete_mock_repo / "runs" / "geniesim_if_demo_keyframes", kf_copy)
    (kf_copy / "pick_common_sense_500_keyframes.json").write_text(
        json.dumps({
            "dataset": "pick_common_sense_500",
            "demos_analyzed": 10,
            "frames_median": 300,
            "split": "test",
            "step_scores": {"PickUpOnGripper": 1.0},
        }),
        encoding="utf-8",
    )
    errs = H.validate_demo_staging(kf_copy, complete_mock_repo / "runs" / "geniesim_if_demo_videos")
    assert any("test-split" in e for e in errs)
    assert any("PickUpOnGripper" in e for e in errs)


def test_f3_rejects_chmod_777_in_runner_scripts() -> None:
    safe_comment = "# NEVER run chmod" + " 777 on container bind mounts\nprint('ok')\n"
    assert H.find_chmod_777_violations(safe_comment, "safe.py") == []

    bad_py = 'import subprocess\nsubprocess.run(["chmod", "' + '777", "/mnt/disks/agibot/out"])\n'
    bad_sh = "#!/bin/bash\nchmod -R " + "777 /workspace/output\n"
    assert len(H.find_chmod_777_violations(bad_py, "bad.py")) == 1
    assert len(H.find_chmod_777_violations(bad_sh, "bad.sh")) == 1


def test_f3_rejects_shared_container_eval_task_collision_config() -> None:
    valid_plan = [
        {"gpu": 2, "container": "geniesim3_if_gpu2", "output_mount": "/tmp/out2", "task": "pick_block_number"},
        {"gpu": 3, "container": "geniesim3_if_gpu3", "output_mount": "/tmp/out3", "task": "pick_block_shape"},
    ]
    assert H.validate_worker_isolation_plan(valid_plan) == []

    bad_plan = [
        {"gpu": 0, "container": "geniesim3_if_gpu2", "output_mount": "/tmp/out_shared", "task": "pick_block_number"},
        {"gpu": 2, "container": "geniesim3_if_gpu2", "output_mount": "/tmp/out_shared", "task": "pick_block_shape"},
    ]
    errs = H.validate_worker_isolation_plan(bad_plan)
    assert any("forbidden GPU 0" in e for e in errs)
    assert any("concurrent collision on container" in e for e in errs)
    assert any("concurrent collision on output mount" in e for e in errs)


def test_f3_rejects_symbolic_ugo_chmod_777_and_allows_python_docstrings_and_assertions() -> None:
    bad_cases = (
        ("ugo_plus", "chmod ugo+rwx /workspace/output\n"),
        ("ugo_plus_R", "chmod -R ugo+rwx /workspace/output\n"),
        ("a_eq", "chmod a=rwx /workspace/output\n"),
        ("ugo_eq", "chmod ugo=rwx /workspace/output\n"),
        ("sticky_1777", "chmod 1777 /workspace/output\n"),
        ("subproc_ugo", 'import subprocess\nsubprocess.run(["chmod", "-R", "ugo+rwx", "/workspace/output"])\n'),
        ("subproc_multi_flag", 'import subprocess\nsubprocess.Popen(["chmod", "-R", "-v", "a=rwx", "/tmp/out"])\n'),
        ("octal_1777", "import os\nos.chmod(out_dir, 0o1777)\n"),
        ("doc_semicolon_call", '"""Docstring"""; os.chmod(out_dir, 0o777)\n'),
        ("prohib_in_subproc", 'subprocess.run("chmod ' + '777 /tmp/never", shell=True)\n'),
        ("shell_never_path", "chmod " + "777 /workspace/never_touch\n"),
    )
    for label, src in bad_cases:
        errs = H.find_chmod_777_violations(src, label)
        assert len(errs) >= 1, f"Expected violation for {label!r}, got []"

    safe_cases = (
        (
            "safe_py_docstring_prohibition",
            '"""Verify IF runner safety (never run chmod ' + '777 or chmod ugo+rwx)."""\n'
            "def verify_safety() -> bool:\n"
            "    return True\n",
        ),
        (
            "safe_py_report_assertion",
            'assert "chmod ' + '777" in plan_text.lower(), "plan must ban chmod ' + '777"\n',
        ),
        (
            "safe_py_prohibition_msg",
            'err_msg = "Forbidden: never run chmod ' + '777 on container bind mounts"\n',
        ),
        ("safe_owner_rwx", "chmod u+rwx /workspace/output\n"),
        ("safe_755", "chmod 755 /workspace/output\n"),
    )
    for label, src in safe_cases:
        assert H.find_chmod_777_violations(src, label) == [], f"Unexpected FP on {label!r}"


# ===========================================================================
# Feature F4 Boundaries & Rejections (Tests 19..24)
# ===========================================================================


def test_f4_rejects_unsynced_null_progress_or_contradictory_e2e_verdict(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    src_ep = next((complete_mock_repo / "runs" / "geniesim_if_train_noskills").iterdir())
    ep_copy = tmp_path / src_ep.name
    shutil.copytree(src_ep, ep_copy)
    base_res = json.loads((ep_copy / "result.json").read_text(encoding="utf-8"))

    # (a) Raw unsynced progress: None
    r_a = dict(base_res, progress=None, success=False, verdict={"success": None, "step": 180})
    (ep_copy / "result.json").write_text(json.dumps(r_a), encoding="utf-8")
    errs_a = H.validate_episode_dir(ep_copy, expected_split="train", expected_seed=100, expected_skills=False)
    assert any("unsynced" in e for e in errs_a)

    # (b) verdict.e2e == 1.0 with success: False
    r_b = json.loads(json.dumps(base_res))
    r_b["verdict"]["e2e"] = 1.0
    r_b["success"] = False
    (ep_copy / "result.json").write_text(json.dumps(r_b), encoding="utf-8")
    errs_b = H.validate_episode_dir(ep_copy, expected_split="train", expected_seed=100, expected_skills=False)
    assert any("contradicts verdict.e2e" in e for e in errs_b)

    # (c) verdict.e2e == 0.0 with success: True
    r_c = json.loads(json.dumps(base_res))
    r_c["verdict"]["e2e"] = 0.0
    r_c["success"] = True
    (ep_copy / "result.json").write_text(json.dumps(r_c), encoding="utf-8")
    errs_c = H.validate_episode_dir(ep_copy, expected_split="train", expected_seed=100, expected_skills=False)
    assert any("contradicts verdict.e2e" in e for e in errs_c)


def test_f4_rejects_corrupt_hevc_or_zero_frame_rollout_mp4(
    tiny_media_templates: dict[str, bytes],
    tmp_path: Path,
) -> None:
    zero_p = tmp_path / "zero.mp4"
    zero_p.write_bytes(b"")
    assert any("0-byte" in e for e in H.validate_h264_mp4(zero_p, expected_size=(640, 702)))

    garbage_p = tmp_path / "garbage.mp4"
    garbage_p.write_bytes(b"not_an_mp4_header_at_all")
    assert any("corrupt" in e for e in H.validate_h264_mp4(garbage_p, expected_size=(640, 702)))

    hevc_p = tmp_path / "hevc.mp4"
    hevc_p.write_bytes(tiny_media_templates["hevc_640x702"])
    assert any("hevc" in e for e in H.validate_h264_mp4(hevc_p, expected_size=(640, 702)))

    wrong_dim_p = tmp_path / "wrong_dim.mp4"
    wrong_dim_p.write_bytes(tiny_media_templates["rollout_320x240"])
    assert any("(320, 240)" in e for e in H.validate_h264_mp4(wrong_dim_p, expected_size=(640, 702)))


def test_f4_rejects_test_or_val_episode_inside_train_noskills_dir(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    rdir = tmp_path / "geniesim_if_train_noskills"
    shutil.copytree(complete_mock_repo / "runs" / "geniesim_if_train_noskills", rdir)
    target_ep = sorted(d for d in rdir.iterdir() if d.name.startswith("pick_billiards_color_"))[0]
    res = json.loads((target_ep / "result.json").read_text(encoding="utf-8"))
    res["scene_instance_id"] = 6  # held-out test instance!
    res["split"] = "test"
    res["seed"] = 1
    (target_ep / "result.json").write_text(json.dumps(res), encoding="utf-8")

    errs = H.validate_if_run_directory(rdir, split="train", seed=100, skills=False, check_videos=False)
    assert any("not in train split" in e for e in errs)
    assert any("seed=1 != 100" in e for e in errs)


def test_f4_rejects_skills_true_or_wrong_model_in_train_noskills(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    src_ep = sorted(
        d for d in (complete_mock_repo / "runs" / "geniesim_if_train_noskills").iterdir()
        if (d / "result.json").is_file()
    )[0]
    ep_copy = tmp_path / src_ep.name
    shutil.copytree(src_ep, ep_copy)
    res = json.loads((ep_copy / "result.json").read_text(encoding="utf-8"))
    res["settings"]["skills"] = True
    res["card"]["skill"] = True
    res["settings"]["model"] = "gemini-2.5-flash"
    (ep_copy / "result.json").write_text(json.dumps(res), encoding="utf-8")
    (ep_copy / "prompt.md").write_text(
        (ep_copy / "prompt.md").read_text(encoding="utf-8") + "\n## Notes for this task\n\nLeaked!\n",
        encoding="utf-8",
    )
    errs = H.validate_episode_dir(
        ep_copy, expected_split="train", expected_seed=100, expected_skills=False, check_video=False
    )
    assert any("settings.skills=True != False" in e for e in errs)
    assert any("gemini-2.5-flash" in e for e in errs)
    assert any("## Notes for this task" in e for e in errs)


def test_f4_rejects_missing_episode_artifacts_or_incomplete_20_count(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    rdir = tmp_path / "geniesim_if_train_noskills"
    shutil.copytree(complete_mock_repo / "runs" / "geniesim_if_train_noskills", rdir)
    eps = sorted(d for d in rdir.iterdir() if (d / "result.json").is_file())
    shutil.rmtree(eps[0])  # now only 19 episodes
    (eps[1] / "transcript.json").unlink()
    (eps[1] / "states.jsonl").unlink()

    errs = H.validate_if_run_directory(rdir, split="train", seed=100, skills=False, check_videos=False)
    assert any("expected 20 episodes, found 19" in e for e in errs)
    assert any("transcript.json" in e for e in errs)
    assert any("states.jsonl" in e for e in errs)


def test_f4_render_episode_videos_aborts_on_test_episode_without_allow_test(
    tiny_media_templates: dict[str, bytes],
    tmp_path: Path,
) -> None:
    render_mod = H.load_render_videos_module(H.REAL_REPO_ROOT)
    ep_dir = tmp_path / "place_block_into_box_i5_s1-20261118T203000"
    (ep_dir / "pictures").mkdir(parents=True)
    (ep_dir / "pictures" / "001_start_head.jpg").write_bytes(tiny_media_templates["jpg_160x120"])
    (ep_dir / "result.json").write_text(
        json.dumps({
            "task": "g2op_manip_place_block_into_box",
            "sub_task_name": "place_block_into_box",
            "scene_instance_id": 5,
            "seed": 1,
            "split": "test",
            "step_limit": 800,
            "instruction": "Pick up the block.",
        }),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="SPLIT GUARD VIOLATION"):
        render_mod.render_episode_dir(ep_dir, allow_test=False)

    out = render_mod.render_episode_dir(ep_dir, allow_test=True)
    assert out is not None
    assert (ep_dir / "rollout_tiled.mp4").is_file()


def test_f4_rejects_result_json_contradicting_evaluate_ret_and_handles_multidetail(
    complete_mock_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    rdir = tmp_path / "geniesim_if_train_noskills"
    shutil.copytree(complete_mock_repo / "runs" / "geniesim_if_train_noskills", rdir)
    ep = sorted(d for d in rdir.iterdir() if d.is_dir() and d.name.startswith("pick_billiards_color_i0_"))[0]
    res = json.loads((ep / "result.json").read_text(encoding="utf-8"))
    eval_ret_p = (
        rdir / "geniesim_output" / "benchmark" / "table_task_1_g2_op" / "pick_billiards_color_i0" / "evaluate_ret_00.json"
    )
    assert eval_ret_p.is_file()

    # (a) Fabricated result.json (success=True, e2e=1.0, progress=1.0) contradicting evaluate_ret_00.json (E2E=0.0, avg=0.5)
    fab = json.loads(json.dumps(res))
    fab["success"] = True
    fab["progress"] = 1.0
    fab["verdict"]["e2e"] = 1.0
    fab["verdict"]["progress"] = 1.0
    (ep / "result.json").write_text(json.dumps(fab), encoding="utf-8")
    errs_fab = H.validate_episode_dir(
        ep, expected_split="train", expected_seed=100, expected_skills=False, check_video=False
    )
    assert any("contradicts" in e and "evaluate_ret_00.json" in e for e in errs_fab)

    # (b) Multi-detail evaluate_ret_00.json (len(details)==2 where statistics.average=0.75 != detail[0] 0.50) passes!
    (ep / "result.json").write_text(json.dumps(res), encoding="utf-8")
    ev_multi = json.loads(eval_ret_p.read_text(encoding="utf-8"))
    aborted_detail = json.loads(json.dumps(ev_multi["details"][0]))
    aborted_detail["task_instruction"] = "Aborted second instruction on SIGTERM"
    aborted_detail["result"]["scores"]["E2E"] = 1.0
    aborted_detail["result"]["scores"]["STEPS"] = [{"step": 0, "name": "Follow", "score": 1.0}]
    ev_multi["details"].append(aborted_detail)
    ev_multi["statistics"]["average"] = 0.75
    ev_multi["statistics"]["average_e2e"] = 0.5
    (ep / "evaluate_ret_00.json").write_text(json.dumps(ev_multi), encoding="utf-8")
    eval_ret_p.write_text(json.dumps(ev_multi), encoding="utf-8")
    assert H.validate_episode_dir(
        ep, expected_split="train", expected_seed=100, expected_skills=False, check_video=False
    ) == []

    # (c) Partial rsync missing transcript.json or states.jsonl skips in progressive mode & fails in strict mode
    (ep / "transcript.json").unlink()
    monkeypatch.setenv("GENIESIM_IF_E2E_REQUIRE_LIVE", "0")
    with pytest.raises(pytest.skip.Exception):
        H.require_live_run_dir(rdir, expected_episodes=20)
    monkeypatch.setenv("GENIESIM_IF_E2E_REQUIRE_LIVE", "1")
    with pytest.raises(pytest.fail.Exception):
        H.require_live_run_dir(rdir, expected_episodes=20)


def test_f4_rejects_empty_details_evaluate_ret_and_python_octal_or_symbolic_chmod_777(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    rdir = tmp_path / "geniesim_if_train_noskills"
    shutil.copytree(complete_mock_repo / "runs" / "geniesim_if_train_noskills", rdir)
    ep = sorted(d for d in rdir.iterdir() if d.is_dir() and d.name.startswith("pick_billiards_color_i0_"))[0]
    eval_ret_p = (
        rdir / "geniesim_output" / "benchmark" / "table_task_1_g2_op" / "pick_billiards_color_i0" / "evaluate_ret_00.json"
    )

    # (a) Crashed/empty details: [] in evaluate_ret_00.json paired with fabricated result.json MUST fail
    fab = json.loads((ep / "result.json").read_text(encoding="utf-8"))
    fab["success"] = True
    fab["progress"] = 1.0
    fab["verdict"]["e2e"] = 1.0
    fab["verdict"]["progress"] = 1.0
    (ep / "result.json").write_text(json.dumps(fab), encoding="utf-8")
    crashed_ev = {"details": [], "statistics": {"average": 0.0, "average_e2e": 0.0}}
    eval_ret_p.write_text(json.dumps(crashed_ev), encoding="utf-8")
    errs_rec = H.reconcile_episode_evaluate_ret(ep, fab)
    assert any("empty or invalid details in evaluate_ret_00.json" in e for e in errs_rec)
    errs_ep = H.validate_episode_dir(
        ep, expected_split="train", expected_seed=100, expected_skills=False, check_video=False
    )
    assert any("empty or invalid details in evaluate_ret_00.json" in e for e in errs_ep)

    # (b) Python octal 0o777, chmod a+rwx, multiplier x = 0.5 * (...), mid-sentence 0 eps, & dual-fault prefreeze dir
    assert len(H.find_chmod_777_violations("os.chmod(out_dir, 0o777)\n")) == 1
    assert len(H.find_chmod_777_violations("chmod -R a+rwx /workspace/output\n")) == 1
    assert H.find_chmod_777_violations("os.chmod(out_dir, 0o755)\n") == []
    assert H.find_observability_violations("Compute midpoint x = 0.5 * (x_min + x_max) and x = 0.75 * span.") == []
    assert len(H.find_observability_violations("Lower wrist to **z = 0.84** on table.")) >= 1

    md_p = tmp_path / "pick_block_color.md"
    flanked_zero = H.make_synthetic_if_skill_markdown("pick_block_color", eps=4, demos=20) + (
        "- In `robot.look('head')`, 0 eps drifted when `waist(yaw=0)` was set (4 eps, 20 demos).\n"
    )
    assert H.validate_skill_provenance(md_p, flanked_zero, max_train_eps=20, max_demos=500) == []

    runs_pf = tmp_path / "runs_prefreeze"
    aborted_ep = runs_pf / "geniesim_if_aborted_pilot" / "pick_block_color_i5_s1-20261118T194500"
    aborted_ep.mkdir(parents=True)
    (aborted_ep / "result.json").write_text("{corrupt_truncated_json", encoding="utf-8")
    (aborted_ep / "prompt.md").write_text(
        "# Task card\nTask: g2op_if_pick_block_color (sub_task: pick_block_color, scene_instance_id: 5, split: test)\n",
        encoding="utf-8",
    )
    freeze_dt = H.parse_utc_iso("2026-11-18T20:10:00Z")
    errs_pf = H.scan_prefreeze_test_episodes_in_runs(runs_pf, freeze_dt)
    assert any("geniesim_if_aborted_pilot" in e and "pre-freeze held-out test" in e for e in errs_pf)


# ===========================================================================
# Feature F5 Boundaries & Rejections (Tests 25..30)
# ===========================================================================


def test_f5_boundary_line_count_45_passes_vs_46_fails(tmp_path: Path) -> None:
    lint_mod = H.load_lint_skills_module()
    header_lines = [
        "# pick_block_color",
        "",
        "## Judging",
        "- Verify block lifted.",
        "",
        "## Flow",
        "- Ground with robot.find (2 eps).",
        "",
        "## Verified parameters",
        "- Use item.on_z (20 demos).",
        "",
        "## Common failures and fixes",
        "- Re-check with robot.look (2 eps).",
        "",
        "## Typical step costs",
        "- Takes 180 steps (20 demos).",
    ]
    pad_to_45 = header_lines + [f"- Detail bullet {i} (20 demos)." for i in range(45 - len(header_lines))]
    assert len(pad_to_45) == 45

    p45_nl = tmp_path / "skill_45_nl.md"
    p45_nl.write_text("\n".join(pad_to_45) + "\n", encoding="utf-8")
    p45_nonl = tmp_path / "skill_45_nonl.md"
    p45_nonl.write_text("\n".join(pad_to_45), encoding="utf-8")
    assert lint_mod.lint_file(p45_nl) == []
    assert lint_mod.lint_file(p45_nonl) == []

    p46 = tmp_path / "skill_46.md"
    p46.write_text("\n".join(pad_to_45 + ["- Extra line 46 (20 demos)."]) + "\n", encoding="utf-8")
    errs_46 = lint_mod.lint_file(p46)
    assert any("46 lines exceeds maximum 45" in e for e in errs_46)


def test_f5_boundary_line_width_100_passes_vs_101_fails(tmp_path: Path) -> None:
    lint_mod = H.load_lint_skills_module()
    base = H.make_synthetic_if_skill_markdown("pick_block_color")
    suffix = " (20 demos)."
    line_100 = "- " + ("a" * (100 - 2 - len(suffix))) + suffix
    line_101 = "- " + ("a" * (101 - 2 - len(suffix))) + suffix
    assert len(line_100) == 100 and len(line_101) == 101

    p100 = tmp_path / "w100.md"
    p100.write_text(base + line_100 + "\n", encoding="utf-8")
    assert lint_mod.lint_file(p100) == []

    p101 = tmp_path / "w101.md"
    p101.write_text(base + line_101 + "\n", encoding="utf-8")
    errs_101 = lint_mod.lint_file(p101)
    assert any("line length 101 exceeds 100 chars" in e for e in errs_101)


def test_f5_boundary_citation_re_valid_vs_invalid_prefix_placement(tmp_path: Path) -> None:
    lint_mod = H.load_lint_skills_module()

    def _make_with_tag(tag: str) -> Path:
        p = tmp_path / f"cit_{abs(hash(tag))}.md"
        p.write_text(
            "# pick_block_color\n\n"
            "## Judging\n- Check lift.\n\n"
            f"## Flow\n- Step 1 {tag}.\n\n"
            f"## Verified parameters\n- Param {tag}.\n\n"
            f"## Common failures and fixes\n- Fix {tag}.\n\n"
            f"## Typical step costs\n- Cost {tag}.\n",
            encoding="utf-8",
        )
        return p

    for valid_tag in (
        "(20 demos, median 350)",
        "(4 eps, 20 demos)",
        "(1 ep)",
        "(2 runs)",
        "(3 of 5)",
        "(untested)",
        "(R1)",
    ):
        assert lint_mod.lint_file(_make_with_tag(valid_tag)) == [], f"Should accept {valid_tag}"

    for invalid_tag in ("(median 350, 20 demos)", "(see 4 eps)", "(approx 10 demos)"):
        errs = lint_mod.lint_file(_make_with_tag(invalid_tag))
        assert len(errs) == 4, f"Should reject {invalid_tag} across sections 2..5, got {errs}"


def test_f5_boundary_judging_citationless_and_empty_vs_sections_2_to_5_missing_citation(
    tmp_path: Path,
) -> None:
    lint_mod = H.load_lint_skills_module()
    # (a) Citationless non-empty ## Judging passes both lint_file and audit_if_skill_markdown
    clean_p = tmp_path / "pick_block_color.md"
    clean_p.write_text(H.make_synthetic_if_skill_markdown("pick_block_color"), encoding="utf-8")
    assert lint_mod.lint_file(clean_p) == []
    assert H.audit_if_skill_markdown(clean_p) == []

    # (b) Empty ## Judging passes lint_skills.py, but fails audit_if_skill_markdown
    empty_judging = tmp_path / "pick_block_shape.md"
    empty_judging.write_text(
        "# pick_block_shape\n\n"
        "## Judging\n\n"
        "## Flow\n- Parse `robot.task.instruction` (left/right), call `robot.find` & `robot.measure` (2 eps).\n\n"
        "## Verified parameters\n- Use `.on_z` (20 demos).\n\n"
        "## Common failures and fixes\n- Check `robot.look` (2 eps).\n\n"
        "## Typical step costs\n- 180 steps (20 demos).\n",
        encoding="utf-8",
    )
    assert lint_mod.lint_file(empty_judging) == []
    assert any("## Judging' is empty" in e for e in H.audit_if_skill_markdown(empty_judging))

    # (c) Missing citation or empty body in any of sections 2..5 fails lint_file
    for sec in ("## Flow", "## Verified parameters", "## Common failures and fixes", "## Typical step costs"):
        no_cit = clean_p.read_text(encoding="utf-8")
        lines = no_cit.splitlines()
        s_idx = lines.index(sec)
        end_idx = next((i for i in range(s_idx + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
        mutated = lines[: s_idx + 1] + ["- Plain bullet with no parenthetical citation."] + lines[end_idx:]
        p_mut = tmp_path / f"nocit_{sec[3:].replace(' ', '_')}.md"
        p_mut.write_text("\n".join(mutated) + "\n", encoding="utf-8")
        assert any(sec in e for e in lint_mod.lint_file(p_mut))


def test_f5_rejects_fenced_code_blocks_and_bad_section_headings(tmp_path: Path) -> None:
    lint_mod = H.load_lint_skills_module()
    base = H.make_synthetic_if_skill_markdown("pick_block_color")

    fenced = tmp_path / "fenced.md"
    fenced.write_text(base + "```python\nrobot.look('head')\n```\n", encoding="utf-8")
    assert any("fenced code blocks" in e for e in lint_mod.lint_file(fenced))

    no_h1 = tmp_path / "no_h1.md"
    no_h1.write_text("\n".join(base.splitlines()[2:]) + "\n", encoding="utf-8")
    assert any("must start with '# <task_name>'" in e for e in lint_mod.lint_file(no_h1))

    swapped = tmp_path / "swapped.md"
    swapped.write_text(
        base.replace("## Flow", "## TEMP").replace("## Verified parameters", "## Flow").replace("## TEMP", "## Verified parameters"),
        encoding="utf-8",
    )
    assert any("headings" in e for e in lint_mod.lint_file(swapped))


def test_f5_rejects_mismatched_h1_title_or_missing_dynamic_primitives(tmp_path: Path) -> None:
    wrong_h1 = tmp_path / "pick_block_color.md"
    wrong_h1.write_text(H.make_synthetic_if_skill_markdown("pick_billiards_color"), encoding="utf-8")
    errs_h1 = H.audit_if_skill_markdown(wrong_h1)
    assert any("# pick_block_color" in e for e in errs_h1)

    static_skill = tmp_path / "pick_object_type.md"
    static_skill.write_text(
        "# pick_object_type\n\n"
        "## Judging\n- Complete task.\n\n"
        "## Flow\n- Move arm down and up (2 eps).\n\n"
        "## Verified parameters\n- Keep wrist steady (20 demos).\n\n"
        "## Common failures and fixes\n- Move slowly (2 eps).\n\n"
        "## Typical step costs\n- 200 steps (20 demos).\n",
        encoding="utf-8",
    )
    errs_static = H.audit_if_skill_markdown(static_skill)
    assert any("perception/measurement" in e for e in errs_static)
    assert any("closed-loop verification" in e for e in errs_static)


def test_f5_accepts_backticked_dot_attributes_zero_tuple_small_offsets_and_sentence_initial_prose(
    tmp_path: Path,
) -> None:
    md_p = tmp_path / "pick_follow_logic_or.md"
    skill_txt = (
        "# pick_follow_logic_or\n\n"
        "## Judging\n"
        "- Follow the disjunctive 'A or B' clause in `instruction` (`left` vs `right`).\n\n"
        "## Flow\n"
        "1. Inside the zoomed wrist crop, inspect `.center`, `.top`, `.on_z`, `.size`, and\n"
        "   `.grip_yaw` before descending (2 eps, 20 demos).\n"
        "2. Pre-grasp `by` = `(-0.02, 0.0, 0.06)`, lift `by=(0.0, 0.0, 0.34)`, or offset\n"
        "   `item.center + (-0.02, 0.0, 0.08)` with neutral `(0.0, 0.0, 0.0)` (2 eps).\n\n"
        "## Verified parameters\n"
        "- Upright alignment: verify base rests flat on `.on_z` after release (20 demos).\n\n"
        "## Common failures and fixes\n"
        "- Confirm `.holding` before finishing (2 eps, 20 demos).\n\n"
        "## Typical step costs\n"
        "- Completes in 160-250 steps across 2-4 turns (20 demos, 2 eps).\n"
    )
    md_p.write_text(skill_txt, encoding="utf-8")
    assert H.find_observability_violations(skill_txt) == []
    assert H.audit_if_skill_markdown(md_p) == []


def test_f5_rejects_named_pixel_uv_and_to_world_pairs_while_allowing_backtick_multipliers(
    tmp_path: Path,
) -> None:
    forbidden_pixel_and_axis = (
        "Click target pixel (u=320, v=240) in head image.",
        "Click target pixel [u=320, v=240] in wrist image.",
        "Sample head pixel at u=320, v=240 directly.",
        "Segment via robot.find('head', at=(u=320, v=240)).",
        "Back-project robot.to_world('head', 320, 240).",
        "Measure depth via robot.measure('head', 320, 240).",
        "Lower wrist to **z = 0.84** on table.",
        "Lower wrist to `z = 0.84` on table.",
        "Lower wrist to z = 0.84 on table.",
    )
    base_md = H.make_synthetic_if_skill_markdown("pick_block_color")
    for idx, bad_line in enumerate(forbidden_pixel_and_axis):
        assert len(H.find_observability_violations(bad_line)) >= 1, f"Missed leak: {bad_line!r}"
        bad_p = tmp_path / f"bad_uv_{idx}_pick_block_color.md"
        bad_p.write_text(base_md + f"- {bad_line} (2 eps).\n", encoding="utf-8")
        bad_errs = H.audit_if_skill_markdown(bad_p, expected_sub_task="pick_block_color")
        assert any("forbidden hardcoded" in e for e in bad_errs), f"Expected coordinate error, got {bad_errs}"

    allowed_snippets = (
        "Use `x` = `0.5` * `dx` and `z` = `0.75` * `box_h`.",
        "Back-project symbolic robot.to_world('head', (u, v)) and robot.measure(('head', px_uv)).",
        "Attach zoomed crop via robot.look('head', crop=(100, 80, 540, 360), zoom=3).",
    )
    for ok_line in allowed_snippets:
        assert H.find_observability_violations(ok_line) == [], f"Unexpected FP: {ok_line!r}"

    clean_p = tmp_path / "pick_block_color.md"
    clean_p.write_text(
        base_md
        + "- Scale offset `x` = `0.5` * `dx` after `robot.look('head', crop=(100, 80, 540, 360))`\n"
        + "  and `robot.to_world('head', (u, v))` (2 eps, 20 demos).\n",
        encoding="utf-8",
    )
    assert H.audit_if_skill_markdown(clean_p) == []


# ===========================================================================
# Feature F6 Boundaries & Rejections (Tests 31..36)
# ===========================================================================


def test_f6_rejects_hardcoded_world_xyz_and_pixel_uv_while_allowing_relative_by() -> None:
    for bad_snippet in (
        "Move TCP to (0.74, 0.45, 0.84) above the bin.",
        "Target bowl sits near ~(0.54, 0.41, 0.76).",
        "Call robot.goto('left', by=(0.74, 0.45, 0.84)).",
        "Place item at x ~ 0.72, y ~ -0.05 on the table.",
        "Click head (116, 330) to find target.",
        "Project to_world('head', (125, 224)) directly.",
        "Sample depth at=(180, 314).",
    ):
        errs = H.find_observability_violations(bad_snippet)
        assert len(errs) >= 1, f"Failed to flag {bad_snippet!r}"

    for allowed_snippet in (
        "Pre-grasp with robot.goto(arm, by=(0.0, 0.0, 0.08)).",
        "Lift straight up by (0, 0, 0.10) after closing.",
    ):
        assert H.find_observability_violations(allowed_snippet) == []


def test_f6_rejects_checker_class_names_and_usd_internal_prims(tmp_path: Path) -> None:
    lint_mod = H.load_lint_skills_module()
    for checker in (
        "Inside",
        "InBBox",
        "LiftUp",
        "Upright",
        "PushPull",
        "Follow",
        "PickUpOnGripper",
        "RelativePositionChecker",
        "StepOut",
        "ActionSetWaitAny",
        "ActionSetWaitAll",
        "ActionList",
    ):
        errs = H.find_observability_violations(f"Ensure {checker} passes before ending.")
        assert any(checker in e for e in errs), f"Missed checker {checker}"
    for backticked_chk in ("`Follow`", "`Inside`", "`Upright`"):
        assert len(H.find_observability_violations(f"- Check {backticked_chk} status.")) >= 1

    for prim in (
        "geniesim_2025_abc",
        "benchmark_billiards_007",
        "/World/Objects/cube",
        "Aligned.usda",
        "ml_body_01",
        "sft_cup_01",
        "iros_box_02",
        "problems.json",
    ):
        errs = H.find_observability_violations(f"Avoid referencing {prim} in skills.")
        assert len(errs) >= 1, f"Missed internal token {prim}"

    p_prim = tmp_path / "prim.md"
    p_prim.write_text(H.make_synthetic_if_skill_markdown("pick_block_color") + "- Prim benchmark_billiards_007 (2 eps).\n")
    assert any("forbidden simulator internal prim ID" in e for e in lint_mod.lint_file(p_prim))

    assert H.find_observability_violations("Stand the bottle upright and place it inside the basket.") == []


def test_f6_rejects_nonempty_pre_freeze_test_runs_in_freeze_attestation(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    freeze_src = json.loads(
        (complete_mock_repo / "runs" / "geniesim_if_manifest_freeze.json").read_text(encoding="utf-8")
    )
    f_local = tmp_path / "freeze_local.json"
    f_local.write_text(
        json.dumps({**freeze_src, "local_test_runs_before_freeze": ["runs/geniesim_if_test_noskills/ep1"]}),
        encoding="utf-8",
    )
    assert any(
        "local_test_runs_before_freeze" in e
        for e in H.validate_manifest_freeze(f_local, complete_mock_repo / "skills" / "geniesim")
    )

    f_vm = tmp_path / "freeze_vm.json"
    f_vm.write_text(
        json.dumps({**freeze_src, "vm_test_runs_before_freeze": ["test_run_1"]}),
        encoding="utf-8",
    )
    assert any(
        "vm_test_runs_before_freeze" in e
        for e in H.validate_manifest_freeze(f_vm, complete_mock_repo / "skills" / "geniesim")
    )


def test_f6_rejects_post_freeze_manifest_or_skill_sha256_drift(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    lint_mod = H.load_lint_skills_module()
    skills_copy = tmp_path / "skills" / "geniesim"
    shutil.copytree(complete_mock_repo / "skills" / "geniesim", skills_copy)
    freeze_copy = tmp_path / "geniesim_if_manifest_freeze.json"
    shutil.copy2(complete_mock_repo / "runs" / "geniesim_if_manifest_freeze.json", freeze_copy)
    assert H.validate_manifest_freeze(freeze_copy, skills_copy) == []

    # Mutate 1 byte in pick_block_color.md after freeze
    target_md = skills_copy / "pick_block_color.md"
    target_md.write_text(target_md.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert lint_mod.main([str(skills_copy), "--check-manifest"]) == 1
    errs = H.validate_manifest_freeze(freeze_copy, skills_copy)
    assert any("pick_block_color.md SHA-256 drift" in e for e in errs)


def test_f6_rejects_skill_citing_more_episodes_than_executed_train_runs_or_test_ids(
    tmp_path: Path,
) -> None:
    md_p = tmp_path / "pick_block_color.md"
    bad_txt = H.make_synthetic_if_skill_markdown("pick_block_color", eps=9, demos=501) + "- Tuned on i15 split=test.\n"
    md_p.write_text(bad_txt, encoding="utf-8")
    errs = H.validate_skill_provenance(md_p, bad_txt, max_train_eps=2, max_demos=500)
    assert any("cites 9 eps > 2" in e for e in errs)
    assert any("501" in e for e in errs)
    assert any("test split" in e for e in errs)
    assert any("test instance id 15" in e for e in errs)


def test_f6_lint_skills_check_manifest_fails_when_manifest_missing_or_extra_file_added(
    tmp_path: Path,
) -> None:
    lint_mod = H.load_lint_skills_module()
    sdir = tmp_path / "skills"
    sdir.mkdir()
    (sdir / "pick_block_color.md").write_text(H.make_synthetic_if_skill_markdown("pick_block_color"), encoding="utf-8")

    # (a) manifest.json missing
    assert lint_mod.main([str(sdir), "--check-manifest"]) == 1

    # Write valid manifest, confirm 0, then add untracked_skill.md
    assert lint_mod.main([str(sdir), "--write-manifest"]) == 0
    assert lint_mod.main([str(sdir), "--check-manifest"]) == 0
    (sdir / "untracked_skill.md").write_text(H.make_synthetic_if_skill_markdown("untracked_skill"), encoding="utf-8")
    assert lint_mod.main([str(sdir), "--check-manifest"]) == 1


def test_f6_rejects_manip_style_backticked_bracketed_ranged_coords_and_indexed_checkers() -> None:
    manip_style_leaks = (
        "Move TCP to `x = 0.71`, `y = -0.18` before grasp.",
        "Shelf target sits at x~0.44-0.55, z~0.79-0.85 on the rack.",
        "Pour region spans x=0.45..0.51, y=-0.19..-0.38.",
        "Lower wrist to tabletop `z = 0.84 m` directly.",
        "Call robot.goto('left', [0.68, -0.22, 0.85]).",
        "Target block sits at (0.66-0.71, -0.22..-0.18, 0.84-0.86).",
        "Align above slot (0.68, y_slot, 0.85) before opening.",
        "Click `head` (214, 188) to locate target.",
        "Call robot.find('head', points=[(214, 188)]).",
        "Sample depth at=[310, 240].",
        "Ensure PickUpOnGripper_0 and Inside_3 pass before StepOut_1.",
    )
    for leak in manip_style_leaks:
        errs = H.find_observability_violations(leak)
        assert len(errs) >= 1, f"Missed Manipulation-style leak: {leak!r}"


def test_f6_rejects_sibling_dir_prefreeze_test_episode_and_allows_zero_of_n_provenance(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    runs_copy = tmp_path / "runs"
    runs_copy.mkdir()
    shutil.copy2(
        complete_mock_repo / "runs" / "geniesim_if_manifest_freeze.json",
        runs_copy / "geniesim_if_manifest_freeze.json",
    )
    assert H.validate_manifest_freeze(
        runs_copy / "geniesim_if_manifest_freeze.json",
        complete_mock_repo / "skills" / "geniesim",
    ) == []

    # Unreported pre-freeze held-out test run in sibling directory runs/geniesim_if_test_pilot/
    pilot_ep = runs_copy / "geniesim_if_test_pilot" / "pick_block_color_i5_s1-20261118T195000"
    pilot_ep.mkdir(parents=True)
    (pilot_ep / "result.json").write_text(
        json.dumps({
            "task": "g2op_if_pick_block_color",
            "sub_task_name": "pick_block_color",
            "scene_instance_id": 5,
            "seed": 1,
            "split": "test",
        }),
        encoding="utf-8",
    )
    errs_freeze = H.validate_manifest_freeze(
        runs_copy / "geniesim_if_manifest_freeze.json",
        complete_mock_repo / "skills" / "geniesim",
    )
    assert any("pre-freeze held-out test" in e and "geniesim_if_test_pilot" in e for e in errs_freeze)

    # Paired test run missing -YYYYMMDDTHHMMSS suffix in directory name MUST fail when freeze_path is set
    ns_copy = tmp_path / "test_noskills_notime"
    shutil.copytree(complete_mock_repo / "runs" / "geniesim_if_test_noskills", ns_copy)
    ep0 = sorted(d for d in ns_copy.iterdir() if (d / "result.json").is_file())[0]
    stripped_name = ep0.name.rsplit("-", 1)[0]
    ep0.rename(ns_copy / stripped_name)
    errs_notime = H.validate_paired_test_runs(
        ns_copy,
        complete_mock_repo / "runs" / "geniesim_if_test_skills",
        freeze_path=complete_mock_repo / "runs" / "geniesim_if_manifest_freeze.json",
    )
    assert any("missing -YYYYMMDDTHHMMSS" in e for e in errs_notime)

    # Provenance: "(0 of 4 eps)" or "(0 eps failed, 4 eps)" passes; standalone "(0 eps)" fails
    md_p = tmp_path / "pick_block_color.md"
    clean_prov = H.make_synthetic_if_skill_markdown("pick_block_color", eps=4, demos=20) + (
        "- Zero slip in 0 eps out of 4 (0 of 4 eps, 20 demos).\n"
    )
    assert H.validate_skill_provenance(md_p, clean_prov, max_train_eps=20, max_demos=500) == []
    bad_zero = H.make_synthetic_if_skill_markdown("pick_block_color", eps=2, demos=20) + "- Step (0 eps).\n"
    assert any("invalid 0 episode citation" in e for e in H.validate_skill_provenance(md_p, bad_zero))


def test_f6_rejects_per_task_inflated_eps_held_out_prose_nested_zero_eps_and_partial_prefreeze_dirs(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    md_p = tmp_path / "pick_block_color.md"
    base_md = H.make_synthetic_if_skill_markdown("pick_block_color", eps=2, demos=20)
    per_task_max = max(4, len(H.CANONICAL_IF_TASKS["g2op_if_pick_block_color"]["splits"]["train"]))
    assert per_task_max == 5

    # (a) Per-task provenance bound rejects (35 eps) on pick_block_color (even though 10-task sum is 40)
    inflated_35 = H.make_synthetic_if_skill_markdown("pick_block_color", eps=35, demos=20)
    errs_35 = H.validate_skill_provenance(md_p, inflated_35, max_train_eps=per_task_max, max_demos=500)
    assert any("cites 35 eps > 5" in e for e in errs_35)

    mock_audit_root = tmp_path / "mock_audit_repo"
    shutil.copytree(complete_mock_repo, mock_audit_root, symlinks=True)
    (mock_audit_root / "skills" / "geniesim" / "pick_block_color.md").write_text(inflated_35, encoding="utf-8")
    H.load_lint_skills_module().main([str(mock_audit_root / "skills" / "geniesim"), "--write-manifest"])
    proc_audit = H.run_optional_cli_script(mock_audit_root / "scripts" / "audit_if_skills.py", cwd=mock_audit_root)
    assert proc_audit.returncode != 0
    assert "cites 35 eps > 5" in proc_audit.stderr

    # (b) Held-out / test split prose & _s1 rejected; "contest"/"latest"/"fastest"/"test dr.ok" allowed
    for prose_leak in (
        "- Verified on held-out test set (2 eps).\n",
        "- Validated on test split before freeze (2 eps).\n",
        "- Tuned on test-episodes (2 eps).\n",
        "- Observed in pick_block_color_i5_s1 (2 eps).\n",
    ):
        errs_prose = H.validate_skill_provenance(md_p, base_md + prose_leak, max_train_eps=5, max_demos=500)
        assert any("held-out test" in e for e in errs_prose), f"Missed prose leak: {prose_leak!r}"

    clean_words = base_md + "- Choose the fastest contest trajectory from latest train runs; test `dr.ok` (2 eps).\n"
    assert H.validate_skill_provenance(md_p, clean_words, max_train_eps=5, max_demos=500) == []

    # (c) Nested parens around 0 eps rejected unless positive citation is in same outer paren group
    nested_bad = base_md + "- Check wrist after lift (0 eps, robot.look('head')).\n"
    errs_nested = H.validate_skill_provenance(md_p, nested_bad, max_train_eps=5, max_demos=500)
    assert any("invalid 0 episode citation" in e for e in errs_nested)

    nested_ok = base_md + "- Check wrist after lift (0 eps failed, robot.look('head'), 2 eps).\n"
    assert H.validate_skill_provenance(md_p, nested_ok, max_train_eps=5, max_demos=500) == []

    # (d) PF3 (partial result.json + test prompt.md) & PF4 (crashed <sub_task>_i5_s1 dir with only events.jsonl)
    freeze_dt = H.parse_utc_iso("2026-11-18T20:10:00Z")
    runs_pf3 = tmp_path / "runs_pf3"
    pf3_ep = runs_pf3 / "misc_pilot" / "aborted_ep-20261118T194500"
    pf3_ep.mkdir(parents=True)
    (pf3_ep / "result.json").write_text(
        json.dumps({"task": "g2op_if_pick_block_color", "split": "train"}), encoding="utf-8"
    )
    (pf3_ep / "prompt.md").write_text(
        "# Task card\nTask: g2op_if_pick_block_color (sub_task: pick_block_color, scene_instance_id: 5, split: test)\n",
        encoding="utf-8",
    )
    assert any("misc_pilot/aborted_ep-20261118T194500" in e for e in H.scan_prefreeze_test_episodes_in_runs(runs_pf3, freeze_dt))

    runs_pf4 = tmp_path / "runs_pf4"
    pf4_ep = runs_pf4 / "crashed_runs" / "pick_block_color_i5_s1-20261118T194500"
    pf4_ep.mkdir(parents=True)
    (pf4_ep / "events.jsonl").write_text('{"t": 0.0, "kind": "worker_start"}\n', encoding="utf-8")
    pf4_train = runs_pf4 / "crashed_runs" / "pick_block_color_i0_s100-20261118T194500"
    pf4_train.mkdir(parents=True)
    (pf4_train / "events.jsonl").write_text('{"t": 0.0, "kind": "worker_start"}\n', encoding="utf-8")
    errs_pf4 = H.scan_prefreeze_test_episodes_in_runs(runs_pf4, freeze_dt)
    assert len(errs_pf4) >= 1 and all("pick_block_color_i5_s1" in e for e in errs_pf4)

    # (e) Pre-freeze v1->v2 skill refinement allowed on train_skills while strictly rejected on test_skills
    refined_skill = H.make_synthetic_if_skill_markdown("pick_block_color", eps=3, demos=20)
    (mock_audit_root / "skills" / "geniesim" / "pick_block_color.md").write_text(refined_skill, encoding="utf-8")
    H.load_lint_skills_module().main([str(mock_audit_root / "skills" / "geniesim"), "--write-manifest"])
    assert H.validate_if_run_directory(
        mock_audit_root / "runs" / "geniesim_if_train_skills", split="train", seed=100, skills=True
    ) == []
    errs_test_drift = H.validate_paired_test_runs(
        mock_audit_root / "runs" / "geniesim_if_test_noskills",
        mock_audit_root / "runs" / "geniesim_if_test_skills",
        freeze_path=mock_audit_root / "runs" / "geniesim_if_manifest_freeze.json",
        skills_md_dir=mock_audit_root / "skills" / "geniesim",
    )
    assert any("pick_block_color.md" in e for e in errs_test_drift)


# ===========================================================================
# Feature F7 Boundaries & Rejections (Tests 37..42)
# ===========================================================================


def test_f7_rejects_test_episode_timestamp_prior_to_frozen_at_utc(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    ns_copy = tmp_path / "test_noskills"
    sk_copy = tmp_path / "test_skills"
    shutil.copytree(complete_mock_repo / "runs" / "geniesim_if_test_noskills", ns_copy)
    shutil.copytree(complete_mock_repo / "runs" / "geniesim_if_test_skills", sk_copy)
    freeze_obj = json.loads(
        (complete_mock_repo / "runs" / "geniesim_if_manifest_freeze.json").read_text(encoding="utf-8")
    )
    # Exact same UTC second (20:20:00Z) passes
    freeze_exact = tmp_path / "freeze_exact.json"
    freeze_exact.write_text(json.dumps({**freeze_obj, "frozen_at_utc": "2026-11-18T20:20:00.500000Z"}), encoding="utf-8")
    assert H.validate_paired_test_runs(ns_copy, sk_copy, freeze_path=freeze_exact) == []

    # 1 second AFTER episode stamp (i.e. episode started 1s BEFORE freeze!) fails
    freeze_after = tmp_path / "freeze_after.json"
    freeze_after.write_text(json.dumps({**freeze_obj, "frozen_at_utc": "2026-11-18T20:20:01Z"}), encoding="utf-8")
    errs = H.validate_paired_test_runs(ns_copy, sk_copy, freeze_path=freeze_after)
    assert any("precedes frozen_at_utc" in e for e in errs)


def test_f7_rejects_unpaired_or_mismatched_test_episode_keys(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    ns_copy = tmp_path / "test_noskills"
    sk_copy = tmp_path / "test_skills"
    shutil.copytree(complete_mock_repo / "runs" / "geniesim_if_test_noskills", ns_copy)
    shutil.copytree(complete_mock_repo / "runs" / "geniesim_if_test_skills", sk_copy)

    # Change pick_block_color i5 -> i6 in test_skills only
    ep = sorted(d for d in sk_copy.iterdir() if d.name.startswith("pick_block_color_i5_"))[0]
    res = json.loads((ep / "result.json").read_text(encoding="utf-8"))
    res["scene_instance_id"] = 6
    (ep / "result.json").write_text(json.dumps(res), encoding="utf-8")
    errs = H.validate_paired_test_runs(ns_copy, sk_copy)
    assert any("paired test key mismatch" in e for e in errs)


def test_f7_rejects_train_instance_or_wrong_seed_in_test_runs(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    sk_copy = tmp_path / "test_skills"
    shutil.copytree(complete_mock_repo / "runs" / "geniesim_if_test_skills", sk_copy)
    ep = sorted(d for d in sk_copy.iterdir() if d.name.startswith("pick_billiards_color_"))[0]
    res = json.loads((ep / "result.json").read_text(encoding="utf-8"))
    res["scene_instance_id"] = 0  # train ID!
    res["seed"] = 100
    (ep / "result.json").write_text(json.dumps(res), encoding="utf-8")
    errs = H.validate_if_run_directory(sk_copy, split="test", seed=1, skills=True, check_videos=False)
    assert any("not in test split" in e for e in errs)
    assert any("seed=100 != 1" in e for e in errs)


def test_f7_rejects_modified_skill_text_embedded_in_test_prompt_md(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    sk_copy = tmp_path / "test_skills"
    shutil.copytree(complete_mock_repo / "runs" / "geniesim_if_test_skills", sk_copy)
    ep = sorted(d for d in sk_copy.iterdir() if (d / "prompt.md").is_file())[0]
    p_txt = (ep / "prompt.md").read_text(encoding="utf-8")
    (ep / "prompt.md").write_text(p_txt.replace("robot.look", "robot.look_tampered", 1), encoding="utf-8")
    errs = H.validate_paired_test_runs(
        complete_mock_repo / "runs" / "geniesim_if_test_noskills",
        sk_copy,
        freeze_path=complete_mock_repo / "runs" / "geniesim_if_manifest_freeze.json",
        skills_md_dir=complete_mock_repo / "skills" / "geniesim",
    )
    assert any("embedded skill" in e for e in errs)


def test_f7_rejects_skills_note_leaked_into_test_noskills_prompt_md(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    ns_copy = tmp_path / "test_noskills"
    shutil.copytree(complete_mock_repo / "runs" / "geniesim_if_test_noskills", ns_copy)
    ep = sorted(d for d in ns_copy.iterdir() if (d / "prompt.md").is_file())[0]
    (ep / "prompt.md").write_text(
        (ep / "prompt.md").read_text(encoding="utf-8") + "\n## Notes for this task\n\nAccidental skill!\n",
        encoding="utf-8",
    )
    errs = H.validate_if_run_directory(ns_copy, split="test", seed=1, skills=False, check_videos=False)
    assert any("## Notes for this task" in e for e in errs)


def test_f7_rejects_duplicate_episode_reruns_inflating_test_dir(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    sk_copy = tmp_path / "test_skills"
    shutil.copytree(complete_mock_repo / "runs" / "geniesim_if_test_skills", sk_copy)
    first_ep = sorted(d for d in sk_copy.iterdir() if (d / "result.json").is_file())[0]
    shutil.copytree(first_ep, sk_copy / (first_ep.name + "-2"))
    errs = H.validate_paired_test_runs(
        complete_mock_repo / "runs" / "geniesim_if_test_noskills",
        sk_copy,
    )
    assert any("expected 20 episodes, found 21" in e or "duplicate" in e for e in errs)


# ===========================================================================
# Feature F8 Boundaries & Rejections (Tests 43..48 + 43b RFC-Strict 416)
# ===========================================================================


def test_f8_boundary_http_range_206_out_of_range_and_404_missing_video(gallery_base_url: str) -> None:
    size = H.EPISODE_EXPLORER_HTML_SIZE
    # (a) Start byte range & clamped tail byte range
    st_start, hdr_start, body_start = H.http_probe(
        gallery_base_url, "episode_explorer.html", headers={"Range": "bytes=0-15"}
    )
    assert st_start == 206 and len(body_start) == 16
    assert hdr_start.get("content-range") == f"bytes 0-15/{size}"

    st_tail, hdr_tail, body_tail = H.http_probe(
        gallery_base_url, "episode_explorer.html", headers={"Range": f"bytes={size - 15}-999999999"}
    )
    assert st_tail == 206 and len(body_tail) == 15
    assert hdr_tail.get("content-range") == f"bytes {size - 15}-{size - 1}/{size}"

    # (b) Out-of-bounds start >= size & inverted range against live serve_gallery.py (:18765)
    for bad_rng in ("bytes=999999999-9999999999", "bytes=50-10"):
        st_oob, hdr_oob, _ = H.http_probe(
            gallery_base_url, "episode_explorer.html", method="HEAD", headers={"Range": bad_rng}
        )
        assert st_oob != 206 and st_oob in (200, 416)
        if st_oob == 200:
            assert "content-range" not in hdr_oob
            assert int(hdr_oob["content-length"]) == size
        else:
            assert "content-range" in hdr_oob

    # (c) Non-existent video returns 404
    st_404, _, _ = H.http_probe(gallery_base_url, "__missing_video_e2e__.mp4")
    assert st_404 == 404


def test_f8_boundary_rfc_strict_range_416_unsatisfiable(tmp_path: Path) -> None:
    sample = tmp_path / "sample.mp4"
    sample.write_bytes(b"\x00\x00\x00 ftypisom" + b"x" * 88)  # 100 bytes
    httpd, url = H.start_ephemeral_range_server(tmp_path, strict_416=True)
    try:
        st_ok, hdr_ok, body_ok = H.http_probe(url, "sample.mp4", headers={"Range": "bytes=0-11"})
        assert st_ok == 206 and len(body_ok) == 12
        assert hdr_ok.get("content-range") == "bytes 0-11/100"

        for unsatisfiable in ("bytes=100-120", "bytes=9999-10000", "bytes=50-10"):
            st_416, hdr_416, body_416 = H.http_probe(url, "sample.mp4", headers={"Range": unsatisfiable})
            assert st_416 == 416, f"Expected 416 for {unsatisfiable}, got {st_416}"
            assert hdr_416.get("content-range") == "bytes */100"
            assert body_416 == b""
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_f8_rejects_one_byte_tamper_on_manipulation_explorer_or_catalog(tmp_path: Path) -> None:
    runs_tmp = tmp_path / "runs"
    runs_tmp.mkdir()
    orig_html = (H.REAL_REPO_ROOT / "runs" / "episode_explorer.html").read_bytes()
    orig_cat = (H.REAL_REPO_ROOT / "runs" / "episodes_catalog.json").read_bytes()

    # Same-size 1-byte flip in episode_explorer.html
    flipped = bytearray(orig_html)
    flipped[10] ^= 0x01
    (runs_tmp / "episode_explorer.html").write_bytes(bytes(flipped))
    (runs_tmp / "episodes_catalog.json").write_bytes(orig_cat)
    errs_flip = H.validate_manip_immutability(runs_tmp)
    assert any("episode_explorer.html SHA-256" in e for e in errs_flip)

    # +1 byte size change in episodes_catalog.json
    (runs_tmp / "episode_explorer.html").write_bytes(orig_html)
    (runs_tmp / "episodes_catalog.json").write_bytes(orig_cat + b"\n")
    errs_cat = H.validate_manip_immutability(runs_tmp)
    assert any("episodes_catalog.json size" in e for e in errs_cat)


def test_f8_rejects_if_visualizer_missing_one_of_10_skill_texts_or_hashes(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    runs_copy = tmp_path / "runs"
    runs_copy.mkdir()
    cat_obj = json.loads((complete_mock_repo / "runs" / "if_episodes_catalog.json").read_text(encoding="utf-8"))
    cat_obj["skills_markdown"].pop("straighten_object", None)
    (runs_copy / "if_episodes_catalog.json").write_text(json.dumps(cat_obj), encoding="utf-8")
    html_txt = (complete_mock_repo / "runs" / "if_episode_explorer.html").read_text(encoding="utf-8")
    (runs_copy / "if_episode_explorer.html").write_text(
        html_txt.replace("# straighten_object", "# omitted"), encoding="utf-8"
    )
    errs = H.validate_if_visualizer(runs_copy, complete_mock_repo / "skills" / "geniesim")
    assert any("straighten_object" in e for e in errs)


def test_f8_rejects_if_visualizer_with_broken_or_traversal_video_path(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    runs_copy = tmp_path / "runs"
    runs_copy.mkdir()
    cat_obj = json.loads((complete_mock_repo / "runs" / "if_episodes_catalog.json").read_text(encoding="utf-8"))
    cat_obj["episodes"][0]["tiled_mp4"] = "geniesim_if_test_skills/nonexistent_ep/rollout_tiled.mp4"
    cat_obj["episodes"][1]["tiled_mp4"] = "../outside_secret.mp4"
    cat_obj["episodes"][2]["demo_mp4"] = "/mnt/disks/agibot/datasets/demo.mp4"
    (runs_copy / "if_episodes_catalog.json").write_text(json.dumps(cat_obj), encoding="utf-8")
    shutil.copy2(complete_mock_repo / "runs" / "if_episode_explorer.html", runs_copy / "if_episode_explorer.html")

    errs = H.validate_if_visualizer(runs_copy, complete_mock_repo / "skills" / "geniesim")
    assert any("missing on disk" in e for e in errs)
    assert any("../outside_secret.mp4" in e for e in errs)
    assert any("/mnt/disks/agibot" in e for e in errs)


def test_f8_rejects_if_visualizer_missing_demo_or_train_or_test_split_views(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    runs_copy = tmp_path / "runs"
    runs_copy.mkdir()
    cat_obj = json.loads((complete_mock_repo / "runs" / "if_episodes_catalog.json").read_text(encoding="utf-8"))
    # Remove all test_noskills episodes & all demo videos
    cat_obj["episodes"] = [
        e for e in cat_obj["episodes"] if not (e["split"] == "test" and e["skills"] is False)
    ]
    for e in cat_obj["episodes"]:
        e.pop("demo_mp4", None)
    cat_obj.pop("demo_videos", None)
    (runs_copy / "if_episodes_catalog.json").write_text(json.dumps(cat_obj), encoding="utf-8")
    (runs_copy / "if_episode_explorer.html").write_text(
        "<!DOCTYPE html><html><body>"
        + (complete_mock_repo / "runs" / "if_episode_explorer.html").read_text(encoding="utf-8").split("<body>")[1].replace("geniesim_if_demo_videos", "rollout_only")
        + "</body></html>",
        encoding="utf-8",
    )
    errs = H.validate_if_visualizer(runs_copy, complete_mock_repo / "skills" / "geniesim")
    assert any("split='test' skills=False" in e for e in errs)
    assert any("demo" in e for e in errs)


def test_f8_rejects_collision_writing_to_manipulation_explorer_filenames(
    complete_mock_repo: Path,
) -> None:
    clean_script = (complete_mock_repo / "scripts" / "build_if_episode_explorer.py").read_text(encoding="utf-8")
    assert H.validate_if_builder_script_safety(clean_script) == []

    bad_script = (
        "from pathlib import Path\n"
        "OUT = Path('runs/episode_explorer.html')\n"
        "CAT = Path('runs/episodes_catalog.json')\n"
    )
    errs = H.validate_if_builder_script_safety(bad_script)
    assert len(errs) == 2


def test_f8_accepts_nested_splits_demo_index_utf8_skills_and_js_template_literals(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    runs_copy = tmp_path / "runs"
    runs_copy.mkdir()
    for subdir in ("geniesim_if_demo_videos", "geniesim_if_train_noskills", "geniesim_if_train_skills",
                   "geniesim_if_test_noskills", "geniesim_if_test_skills"):
        (runs_copy / subdir).symlink_to(complete_mock_repo / "runs" / subdir)

    skills_copy = tmp_path / "skills" / "geniesim"
    shutil.copytree(complete_mock_repo / "skills" / "geniesim", skills_copy)
    # Author a valid UTF-8 skill with em-dash, plus-minus, and degree symbol
    utf8_md = skills_copy / "pick_billiards_color.md"
    utf8_txt = utf8_md.read_text(encoding="utf-8").replace("150-260 steps", "150–260 steps (±5°)")
    utf8_md.write_text(utf8_txt, encoding="utf-8")
    H.load_lint_skills_module().main([str(skills_copy), "--write-manifest"])
    manifest_files = json.loads((skills_copy / "manifest.json").read_text(encoding="utf-8"))["files"]

    orig_cat = json.loads((complete_mock_repo / "runs" / "if_episodes_catalog.json").read_text(encoding="utf-8"))
    eps_all = orig_cat["episodes"]

    def _strip_cond(items: list[dict[str, object]]) -> list[dict[str, object]]:
        cleaned = []
        for ep in items:
            d = dict(ep)
            d.pop("split", None)
            d.pop("skills", None)
            d.pop("demo_mp4", None)
            cleaned.append(d)
        return cleaned

    nested_catalog = {
        "benchmark": "geniesim_g2op_if",
        "splits": {
            "train": {
                "no-skills": _strip_cond([e for e in eps_all if e["split"] == "train" and not e["skills"]]),
                "skills": _strip_cond([e for e in eps_all if e["split"] == "train" and e["skills"]]),
            },
            "test": {
                "skills=false": _strip_cond([e for e in eps_all if e["split"] == "test" and not e["skills"]]),
                "skills=true": _strip_cond([e for e in eps_all if e["split"] == "test" and e["skills"]]),
            },
        },
        "skills": {
            sub: {
                "markdown": (skills_copy / f"{sub}.md").read_text(encoding="utf-8"),
                "sha256": manifest_files[f"{sub}.md"][:12],
            }
            for sub in H.CANONICAL_IF_SUB_TASKS
        },
        "demo_index": {
            ds: {
                "demo_label": f"GenieSim3.0-Dataset/{ds}/episode_000000.mp4",
                "sample_demo_videos": orig_cat["demo_videos"][ds],
            }
            for ds in H.CANONICAL_IF_DATASETS
        },
    }
    (runs_copy / "if_episodes_catalog.json").write_text(
        json.dumps(nested_catalog, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    spa_html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'></head><body>\n"
        "<div id='app'>cell output viewer</div>\n"
        "<script>\n"
        f"const CATALOG = {json.dumps(nested_catalog, ensure_ascii=False)};\n"
        "function renderEp(ep) { return `<video controls><source src=\"${ep.tiled_mp4}\"></video>`; }\n"
        "</script>\n"
        "</body></html>\n"
    )
    (runs_copy / "if_episode_explorer.html").write_text(spa_html, encoding="utf-8")

    bundle = H.extract_if_visualizer_bundle(runs_copy)
    assert len(bundle["episodes"]) == 80
    assert H.validate_if_visualizer(runs_copy, skills_copy) == []


def test_f8_rejects_runs_prefixed_404_urls_fragment_vm_leaks_and_catalog_verdict_swaps(
    complete_mock_repo: Path,
    mock_gallery_server: str,
    tmp_path: Path,
) -> None:
    # 1. "runs/..." prefix is NOT stripped and fails both disk & HTTP 404 checks
    assert H.normalize_runs_rel_url("runs/geniesim_if_test_skills/ep/rollout_tiled.mp4") == (
        "runs/geniesim_if_test_skills/ep/rollout_tiled.mp4"
    )
    assert H.normalize_runs_rel_url("/mnt/disks/agibot/leak.mp4#t=0.1") is None

    runs_copy = tmp_path / "runs"
    runs_copy.mkdir()
    for subdir in ("geniesim_if_demo_videos", "geniesim_if_train_noskills", "geniesim_if_train_skills",
                   "geniesim_if_test_noskills", "geniesim_if_test_skills"):
        (runs_copy / subdir).symlink_to(complete_mock_repo / "runs" / subdir)
    shutil.copy2(complete_mock_repo / "runs" / "if_episode_explorer.html", runs_copy / "if_episode_explorer.html")

    # (a) Broken "runs/..." URL + "#t=0.1" VM fragment leak in catalog
    cat_bad_url = json.loads((complete_mock_repo / "runs" / "if_episodes_catalog.json").read_text(encoding="utf-8"))
    cat_bad_url["episodes"][0]["tiled_mp4"] = "runs/" + cat_bad_url["episodes"][0]["tiled_mp4"]
    cat_bad_url["episodes"][1]["demo_mp4"] = "/mnt/disks/agibot/datasets/leak.mp4#t=0.1"
    (runs_copy / "if_episodes_catalog.json").write_text(json.dumps(cat_bad_url), encoding="utf-8")
    errs_url = H.validate_if_visualizer(
        runs_copy, complete_mock_repo / "skills" / "geniesim", gallery_url=mock_gallery_server
    )
    assert any("runs/geniesim_if_" in e for e in errs_url)
    assert any("/mnt/disks/agibot/datasets/leak.mp4#t=0.1" in e for e in errs_url)

    # (b) Swapping success across episodes (preserving bucket sum) & inflating progress 0.5 -> 0.99
    cat_tamper = json.loads((complete_mock_repo / "runs" / "if_episodes_catalog.json").read_text(encoding="utf-8"))
    test_sk_eps = [e for e in cat_tamper["episodes"] if e["split"] == "test" and e["skills"] is True]
    ep_pass = next(e for e in test_sk_eps if e["success"] is True)
    ep_fail = next(e for e in test_sk_eps if e["success"] is False)
    ep_pass["success"], ep_fail["success"] = False, True
    ep_fail["progress"] = 0.99
    (runs_copy / "if_episodes_catalog.json").write_text(json.dumps(cat_tamper), encoding="utf-8")
    errs_verdict = H.validate_if_visualizer(runs_copy, complete_mock_repo / "skills" / "geniesim")
    assert any("verdict mismatch" in e for e in errs_verdict)
    assert any("progress mismatch" in e for e in errs_verdict)


def test_f8_rejects_null_rollout_mp4_off_origin_vm_urls_and_incomplete_10_task_buckets(
    complete_mock_repo: Path,
    mock_gallery_server: str,
    tmp_path: Path,
) -> None:
    runs_copy = tmp_path / "runs"
    runs_copy.mkdir()
    for subdir in (
        "geniesim_if_demo_videos",
        "geniesim_if_train_noskills",
        "geniesim_if_train_skills",
        "geniesim_if_test_noskills",
        "geniesim_if_test_skills",
    ):
        (runs_copy / subdir).symlink_to(complete_mock_repo / "runs" / subdir)
    shutil.copy2(complete_mock_repo / "runs" / "if_episode_explorer.html", runs_copy / "if_episode_explorer.html")
    skills_dir = complete_mock_repo / "skills" / "geniesim"

    # (a) Pre-render catalog with tiled_mp4 = None on rollout episodes MUST NOT pass via demo_videos alone
    cat_null_mp4 = json.loads((complete_mock_repo / "runs" / "if_episodes_catalog.json").read_text(encoding="utf-8"))
    for ep in cat_null_mp4["episodes"]:
        ep["tiled_mp4"] = None
    (runs_copy / "if_episodes_catalog.json").write_text(json.dumps(cat_null_mp4), encoding="utf-8")
    errs_null = H.validate_if_visualizer(runs_copy, skills_dir, gallery_url=mock_gallery_server)
    assert any("missing valid rollout .mp4 URL" in e for e in errs_null)

    # (b) Off-origin SPOT-VM URL http://10.132.0.3:8000/... rejected, while allowed gallery origins pass
    assert H.normalize_runs_rel_url("http://10.132.0.3:8000/geniesim_if_demo_videos/pick_block_color_500/a.mp4") is None
    assert H.normalize_runs_rel_url(
        f"{H.DEFAULT_GALLERY_URL}/geniesim_if_demo_videos/pick_block_color_500/a.mp4"
    ) == "geniesim_if_demo_videos/pick_block_color_500/a.mp4"
    assert H.normalize_runs_rel_url(
        f"{mock_gallery_server}/geniesim_if_demo_videos/pick_block_color_500/a.mp4",
        allowed_gallery_url=mock_gallery_server,
    ) == "geniesim_if_demo_videos/pick_block_color_500/a.mp4"

    cat_spot = json.loads((complete_mock_repo / "runs" / "if_episodes_catalog.json").read_text(encoding="utf-8"))
    cat_spot["demo_videos"]["pick_block_color_500"][0] = (
        "http://10.132.0.3:8000/geniesim_if_demo_videos/pick_block_color_500/episode_000000_mosaic.mp4"
    )
    (runs_copy / "if_episodes_catalog.json").write_text(json.dumps(cat_spot), encoding="utf-8")
    errs_spot = H.validate_if_visualizer(runs_copy, skills_dir, gallery_url=mock_gallery_server)
    assert any("10.132.0.3:8000" in e for e in errs_spot)

    # (c) Omitting 8 of 10 IF tasks while query-cloning ?dup=i to 20 entries is deduplicated & rejected
    cat_dup = json.loads((complete_mock_repo / "runs" / "if_episodes_catalog.json").read_text(encoding="utf-8"))
    kept_non_test_sk = [e for e in cat_dup["episodes"] if not (e["split"] == "test" and e["skills"] is True)]
    two_task_src = [
        e for e in cat_dup["episodes"]
        if e["split"] == "test"
        and e["skills"] is True
        and e["sub_task"] in ("pick_billiards_color", "pick_block_color")
    ]
    clones = []
    for idx in range(20):
        base_ep = dict(two_task_src[idx % len(two_task_src)])
        base_ep["tiled_mp4"] = f"{base_ep['tiled_mp4']}?dup={idx}"
        clones.append(base_ep)
    cat_dup["episodes"] = kept_non_test_sk + clones
    (runs_copy / "if_episodes_catalog.json").write_text(json.dumps(cat_dup), encoding="utf-8")
    errs_dup = H.validate_if_visualizer(runs_copy, skills_dir)
    assert any("does not cover all 10 IF tasks" in e for e in errs_dup)
    assert any("distinct (sub_task, scene_instance_id) pairs (< 20)" in e for e in errs_dup)


def test_f8_rejects_reused_rollout_mp4_across_paired_splits_or_manipulation_video_prefixes(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    runs_copy = tmp_path / "runs"
    runs_copy.mkdir()
    for subdir in (
        "geniesim_if_demo_videos",
        "geniesim_if_train_noskills",
        "geniesim_if_train_skills",
        "geniesim_if_test_noskills",
        "geniesim_if_test_skills",
    ):
        (runs_copy / subdir).symlink_to(complete_mock_repo / "runs" / subdir)
    shutil.copy2(complete_mock_repo / "runs" / "if_episode_explorer.html", runs_copy / "if_episode_explorer.html")
    skills_dir = complete_mock_repo / "skills" / "geniesim"

    # (a) T3_05: All 80 episodes pointing to the same single rollout_tiled.mp4 MUST fail
    cat_one = json.loads((complete_mock_repo / "runs" / "if_episodes_catalog.json").read_text(encoding="utf-8"))
    single_mp4 = cat_one["episodes"][0]["tiled_mp4"]
    for ep in cat_one["episodes"]:
        ep["tiled_mp4"] = single_mp4
    (runs_copy / "if_episodes_catalog.json").write_text(json.dumps(cat_one), encoding="utf-8")
    errs_one = H.validate_if_visualizer(runs_copy, skills_dir)
    assert any("distinct rollout .mp4 URLs (< 20)" in e for e in errs_one)
    assert any("distinct rollout .mp4 URLs (< 80 required)" in e for e in errs_one)

    # (b) T3_05b: test_skills reusing test_noskills rollout_tiled.mp4 URLs (60 unique < 80) MUST fail
    cat_reuse = json.loads((complete_mock_repo / "runs" / "if_episodes_catalog.json").read_text(encoding="utf-8"))
    ns_url_by_pair = {
        (e["sub_task"], int(e["scene_instance_id"])): e["tiled_mp4"]
        for e in cat_reuse["episodes"]
        if e["split"] == "test" and e["skills"] is False
    }
    for ep in cat_reuse["episodes"]:
        if ep["split"] == "test" and ep["skills"] is True:
            ep["tiled_mp4"] = ns_url_by_pair[(ep["sub_task"], int(ep["scene_instance_id"]))]
    (runs_copy / "if_episodes_catalog.json").write_text(json.dumps(cat_reuse), encoding="utf-8")
    errs_reuse = H.validate_if_visualizer(runs_copy, skills_dir)
    assert any("60 distinct rollout .mp4 URLs (< 80 required)" in e for e in errs_reuse)

    # (c) Manipulation rollout prefixes on IF rollout tiled_mp4 MUST fail
    fake_manip = runs_copy / "geniesim_phase2_manip" / "clean_ep"
    fake_manip.mkdir(parents=True)
    (fake_manip / "rollout_tiled.mp4").write_bytes(b"fake_mp4")
    cat_manip = json.loads((complete_mock_repo / "runs" / "if_episodes_catalog.json").read_text(encoding="utf-8"))
    cat_manip["episodes"][0]["tiled_mp4"] = "geniesim_phase2_manip/clean_ep/rollout_tiled.mp4"
    (runs_copy / "if_episodes_catalog.json").write_text(json.dumps(cat_manip), encoding="utf-8")
    errs_manip = H.validate_if_visualizer(runs_copy, skills_dir)
    assert any("Manipulation artifact" in e for e in errs_manip)


# ===========================================================================
# Feature F9 Boundaries & Rejections (Tests 49..54)
# ===========================================================================


def test_f9_rejects_one_episode_solve_count_discrepancy_vs_result_json(complete_mock_repo: Path) -> None:
    runs_dir = complete_mock_repo / "runs"
    gt = H.compute_runs_ground_truth(runs_dir)["test_skills"]
    rep = H.make_synthetic_report_markdown(runs_dir)
    wrong = rep.replace(f"{gt['solved']} / 20", f"{int(gt['solved']) + 1} / 20", 1)
    errs = H.verify_report_against_runs(wrong, runs_dir)
    assert any("solve count" in e for e in errs)


def test_f9_rejects_half_percent_rate_or_progress_discrepancy_vs_result_json(complete_mock_repo: Path) -> None:
    runs_dir = complete_mock_repo / "runs"
    gt_sk = H.compute_runs_ground_truth(runs_dir)["test_skills"]
    rep = H.make_synthetic_report_markdown(runs_dir)
    assert H.verify_report_against_runs(rep, runs_dir) == []

    # Perturb test_skills E2E rate by +0.5 pp (e.g. 70.0% -> 70.5%)
    wrong_rate = rep.replace(f"({gt_sk['e2e_pct']:.1f}%)", f"({gt_sk['e2e_pct'] + 0.5:.1f}%)", 1)
    errs_rate = H.verify_report_against_runs(wrong_rate, runs_dir)
    assert any("E2E rate" in e for e in errs_rate)

    # Perturb stage progress by +0.5 pp (e.g. 85.0% -> 85.5%)
    wrong_prog = rep.replace(f"{gt_sk['progress_pct']:.1f}%", f"{gt_sk['progress_pct'] + 0.5:.1f}%", 1)
    errs_prog = H.verify_report_against_runs(wrong_prog, runs_dir)
    assert any("progress" in e for e in errs_prog)


def test_f9_rejects_report_missing_any_of_10_per_task_rows(complete_mock_repo: Path) -> None:
    runs_dir = complete_mock_repo / "runs"
    rep = H.make_synthetic_report_markdown(runs_dir)
    filtered = "\n".join(ln for ln in rep.splitlines() if "g2op_if_pick_common_sense" not in ln)
    errs = H.verify_report_against_runs(filtered, runs_dir)
    assert any("g2op_if_pick_common_sense" in e for e in errs)


def test_f9_rejects_per_task_swapped_noskills_and_skills_columns(complete_mock_repo: Path) -> None:
    runs_dir = complete_mock_repo / "runs"
    rep = H.make_synthetic_report_markdown(runs_dir)
    # On g2op_if_pick_billiards_color, noskills is 1/2 (50.0%) and skills is 2/2 (100.0%) -> swap them
    lines = []
    for ln in rep.splitlines():
        if "g2op_if_pick_billiards_color" in ln:
            ln = ln.replace("| 1 / 2 (50.0%) | 2 / 2 (100.0%) |", "| 2 / 2 (100.0%) | 1 / 2 (50.0%) |")
        lines.append(ln)
    errs = H.verify_report_against_runs("\n".join(lines), runs_dir)
    assert any("g2op_if_pick_billiards_color" in e for e in errs)


def test_f9_rejects_report_delta_sign_or_pp_arithmetic_error(complete_mock_repo: Path) -> None:
    runs_dir = complete_mock_repo / "runs"
    gt = H.compute_runs_ground_truth(runs_dir)
    true_delta = gt["test_skills"]["e2e_pct"] - gt["test_noskills"]["e2e_pct"]
    rep = H.make_synthetic_report_markdown(runs_dir)
    wrong_delta = rep.replace(f"{true_delta:+.1f} pp", f"{true_delta + 15.0:+.1f} pp", 1)
    errs = H.verify_report_against_runs(wrong_delta, runs_dir)
    assert any("delta" in e for e in errs)


def test_f9_rejects_report_missing_train_test_isolation_or_freeze_section(complete_mock_repo: Path) -> None:
    runs_dir = complete_mock_repo / "runs"
    full_rep = H.make_synthetic_report_markdown(runs_dir)
    # Strip the methodology narrative before the first ## table
    tables_only = "## " + full_rep.split("\n## ", 2)[2]
    errs = H.verify_report_against_runs(tables_only, runs_dir)
    assert any("manifest.json freeze" in e or "gemini-4-carbon" in e for e in errs)


def test_f9_accepts_hierarchical_train_test_headings_unified_4col_and_agibot_summary_rows(
    complete_mock_repo: Path,
) -> None:
    runs_dir = complete_mock_repo / "runs"
    gt = H.compute_runs_ground_truth(runs_dir)
    te_ns, te_sk = gt["test_noskills"], gt["test_skills"]
    tr_ns, tr_sk = gt["train_noskills"], gt["train_skills"]
    # Verify distinct train vs test counts in complete_mock_repo so swaps cannot hide
    assert (tr_ns["solved"], tr_sk["solved"]) != (te_ns["solved"], te_sk["solved"])

    unified_rows = []
    for t_key in H.CANONICAL_IF_TASKS:
        a = tr_ns["per_task"][t_key]
        b = tr_sk["per_task"][t_key]
        c = te_ns["per_task"][t_key]
        d = te_sk["per_task"][t_key]
        unified_rows.append(
            f"| `{t_key}` | {a['solved']} / {a['n']} ({a['e2e_pct']:.1f}%) | "
            f"{b['solved']} / {b['n']} ({b['e2e_pct']:.1f}%) | "
            f"{c['solved']} / {c['n']} ({c['e2e_pct']:.1f}%) | "
            f"{d['solved']} / {d['n']} ({d['e2e_pct']:.1f}%) |"
        )
    unified_md = "\n".join(unified_rows)

    # Hierarchical H1 ("Train & Held-Out Test") > H3 ("Held-Out Test" & "Training Split") in Orientation A
    hier_a = (
        "# HexaShell Gemini 4 (`google/gemini-4-carbon`): Train & Held-Out Test Benchmark Report\n\n"
        "Disjoint train/test split protocol with pre-test `manifest.json` freeze.\n\n"
        "## 2. Quantitative Results Across Train & Held-Out Test Splits\n\n"
        "### 2.1 Held-Out Test Split (`seed=1`)\n\n"
        "| Metric | Without Developed Skills | With Generalized Skills | Delta (`skills=true` vs. `skills=false`) |\n"
        "|---|---|---|---|\n"
        f"| E2E Solve Rate | {te_ns['solved']} / 20 ({te_ns['e2e_pct']:.1f}%) | "
        f"{te_sk['solved']} / 20 ({te_sk['e2e_pct']:.1f}%) | {te_sk['e2e_pct'] - te_ns['e2e_pct']:+.1f} pp |\n"
        f"| Episodes with 100% Stage Progress | {te_ns['solved']} / 20 ({te_ns['e2e_pct']:.1f}%) | "
        f"{te_sk['solved']} / 20 ({te_sk['e2e_pct']:.1f}%) | {te_sk['e2e_pct'] - te_ns['e2e_pct']:+.1f} pp |\n"
        f"| Mean Stage Progress | {te_ns['progress_pct']:.1f}% | {te_sk['progress_pct']:.1f}% | "
        f"{te_sk['progress_pct'] - te_ns['progress_pct']:+.1f} pp |\n\n"
        "### 2.2 Training Split (`seed=100`)\n\n"
        "| Metric | Without Developed Skills | With IF Skills | Gain |\n"
        "|---|---|---|---|\n"
        f"| E2E Solve Rate | {tr_ns['solved']} / 20 ({tr_ns['e2e_pct']:.1f}%) | "
        f"{tr_sk['solved']} / 20 ({tr_sk['e2e_pct']:.1f}%) | {tr_sk['e2e_pct'] - tr_ns['e2e_pct']:+.1f} pp |\n\n"
        "### 2.3 Unified Per-Task Train & Held-Out Test Comparison\n\n"
        "| Task | Train No-Skills | Train With-Skills | Test No-Skills | Test With-Skills |\n"
        "|---|---|---|---|---|\n"
        f"{unified_md}\n"
    )
    assert H.verify_report_against_runs(hier_a, runs_dir) == []

    # Hierarchical Orientation B with Condition in column 2 (| Split | Seed | Condition | E2E Solve Rate |)
    hier_b = (
        "# HexaShell Gemini 4 (`google/gemini-4-carbon`) Train & Test Evaluation Report\n\n"
        "Disjoint train/test split protocol with pre-test `manifest.json` freeze.\n\n"
        "### 1.1 Held-Out Test Aggregate\n\n"
        "| Split | Seed | Condition | E2E Solve Rate | Mean Stage Progress |\n"
        "|---|---|---|---|---|\n"
        f"| Held-Out | 1 | `skills=false` | {te_ns['solved']} / 20 ({te_ns['e2e_pct']:.1f}%) | {te_ns['progress_pct']:.1f}% |\n"
        f"| Held-Out | 1 | `skills=true` | {te_sk['solved']} / 20 ({te_sk['e2e_pct']:.1f}%) | {te_sk['progress_pct']:.1f}% |\n\n"
        "### 1.2 Training Split Aggregate\n\n"
        "| Split | Seed | Condition | E2E Solve Rate | Mean Stage Progress |\n"
        "|---|---|---|---|---|\n"
        f"| Train | 100 | `skills=false` | {tr_ns['solved']} / 20 ({tr_ns['e2e_pct']:.1f}%) | {tr_ns['progress_pct']:.1f}% |\n"
        f"| Train | 100 | `skills=true` | {tr_sk['solved']} / 20 ({tr_sk['e2e_pct']:.1f}%) | {tr_sk['progress_pct']:.1f}% |\n\n"
        "### 1.3 Per-Task Comparison\n\n"
        "| Task | Train No-Skills | Train With-Skills | Test No-Skills | Test With-Skills |\n"
        "|---|---|---|---|---|\n"
        f"{unified_md}\n"
    )
    assert H.verify_report_against_runs(hier_b, runs_dir) == []


def test_f9_rejects_report_omitting_pertask_perf_table_or_aggregate_e2e_row(
    complete_mock_repo: Path,
) -> None:
    runs_dir = complete_mock_repo / "runs"
    base_rep = H.make_synthetic_report_markdown(runs_dir)

    # (a) Replace 10-task performance table with a 10-task Split Protocol metadata table under a Test heading
    split_only_rows = "\n".join(
        f"| `{t_key}` | `0,1,2` | `3,4,5` | `6..11` |" for t_key in H.CANONICAL_IF_TASKS
    )
    no_pertask_perf = (
        base_rep.split("## Held-Out Test Per-Task Comparison", 1)[0]
        + "## Held-Out Test Split Protocol Table\n\n"
        + "| Task | Train IDs | Val IDs | Test IDs |\n|---|---|---|---|\n"
        + split_only_rows
        + "\n"
    )
    errs_no_pt = H.verify_report_against_runs(no_pertask_perf, runs_dir)
    assert any("per-task Held-Out Test comparison table" in e for e in errs_no_pt)

    # (b) Omit E2E Solve Rate row from Held-Out Test aggregate table (leaving only Mean Stage Progress & Steps)
    lines_no_e2e = []
    dropped_first_e2e = False
    for ln in base_rep.splitlines():
        if not dropped_first_e2e and ln.startswith("| E2E Solve Rate |"):
            dropped_first_e2e = True
            continue
        lines_no_e2e.append(ln)
    errs_no_e2e = H.verify_report_against_runs("\n".join(lines_no_e2e), runs_dir)
    assert any("Held-Out Test comparison table" in e for e in errs_no_e2e)


def test_f9_accepts_agibot_conditional_step_task_count_median_rows_and_col2_pertask_tables(
    complete_mock_repo: Path,
) -> None:
    runs_dir = complete_mock_repo / "runs"
    gt = H.compute_runs_ground_truth(runs_dir)
    te_ns, te_sk = gt["test_noskills"], gt["test_skills"]
    tr_ns, tr_sk = gt["train_noskills"], gt["train_skills"]

    col2_rows = []
    for idx, (t_key, meta) in enumerate(H.CANONICAL_IF_TASKS.items(), start=1):
        p_ns = te_ns["per_task"][t_key]
        p_sk = te_sk["per_task"][t_key]
        d_pp = float(p_sk["e2e_pct"]) - float(p_ns["e2e_pct"])
        col2_rows.append(
            f"| {idx} | `{meta['eval_task']}` | `{t_key}` | "
            f"{p_ns['solved']} / {p_ns['n']} ({p_ns['e2e_pct']:.1f}%) | "
            f"{p_sk['solved']} / {p_sk['n']} ({p_sk['e2e_pct']:.1f}%) | {d_pp:+.1f} pp |"
        )
    col2_table = "\n".join(col2_rows)

    agibot_style_report = (
        "# HexaShell Gemini 4 (`google/gemini-4-carbon`) GenieSim Instruction Following Summary\n\n"
        "Disjoint train/test split protocol with pre-test `manifest.json` freeze.\n\n"
        "## 2.1 Held-Out Test Aggregate Scoreboard (`seed=1`, `N=20`)\n\n"
        "| Metric | Without Skills (`skills=false`) | With Locked Skills (`skills=true`) | Delta |\n"
        "|---|---|---|---|\n"
        f"| **E2E Solve Rate** | {te_ns['solved']} / 20 ({te_ns['e2e_pct']:.1f}%) | "
        f"{te_sk['solved']} / 20 ({te_sk['e2e_pct']:.1f}%) | {te_sk['e2e_pct'] - te_ns['e2e_pct']:+.1f} pp |\n"
        "| Tasks Solved (>=1/2 Episodes) | 6 / 10 (60.0%) | 9 / 10 (90.0%) | +30.0 pp |\n"
        "| Stage 1 Pass Rate | 18 / 20 (90.0%) | 20 / 20 (100.0%) | +10.0 pp |\n"
        f"| Mean Stage Progress | {te_ns['progress_pct']:.1f}% | {te_sk['progress_pct']:.1f}% | "
        f"{te_sk['progress_pct'] - te_ns['progress_pct']:+.1f} pp |\n"
        f"| Mean Sim Steps | {te_ns['mean_steps']:.1f} | {te_sk['mean_steps']:.1f} | "
        f"{te_sk['mean_steps'] - te_ns['mean_steps']:+.1f} |\n"
        "| Mean Steps on Initially Solved Tasks | 195.0 steps | 172.5 steps | -22.5 steps |\n"
        "| Mean Steps on Solved Episodes | 180.0 steps | 180.0 steps | 0.0 steps |\n"
        "| Median Sim Steps | 180.0 | 180.0 | 0.0 |\n"
        "| Total Sim Steps | 5760 | 4680 | -1080 |\n"
        f"| Mean LLM Turns | {te_ns['mean_turns']:.2f} | {te_sk['mean_turns']:.2f} | "
        f"{te_sk['mean_turns'] - te_ns['mean_turns']:+.2f} |\n\n"
        "## 2.2 Training Split Aggregate Scoreboard (`seed=100`, `N=20`)\n\n"
        "| Metric | Without Skills | With Skills | Delta |\n"
        "|---|---|---|---|\n"
        f"| E2E Solve Rate | {tr_ns['solved']} / 20 ({tr_ns['e2e_pct']:.1f}%) | "
        f"{tr_sk['solved']} / 20 ({tr_sk['e2e_pct']:.1f}%) | {tr_sk['e2e_pct'] - tr_ns['e2e_pct']:+.1f} pp |\n\n"
        "## 2.3 Held-Out Test Per-Task Breakdown (`PROJECT.md` Column Layout)\n\n"
        "| # | Eval Task | Task | Without Skills (E2E / Stage) | With Skills (E2E / Stage) | E2E Delta |\n"
        "|---|---|---|---|---|---|\n"
        f"{col2_table}\n"
    )
    assert H.verify_report_against_runs(agibot_style_report, runs_dir) == []

    # Perturbing either the true E2E row or a Col-2 per-task row MUST still fail closed
    tampered_agg = agibot_style_report.replace(
        f"{te_sk['solved']} / 20", f"{int(te_sk['solved']) + 1} / 20", 1
    )
    assert any("aggregate test skills E2E" in e for e in H.verify_report_against_runs(tampered_agg, runs_dir))

    tampered_col2 = agibot_style_report.replace(
        "| 1 | `table_task_1_g2_op` | `g2op_if_pick_billiards_color` | 1 / 2 (50.0%) | 2 / 2 (100.0%) |",
        "| 1 | `table_task_1_g2_op` | `g2op_if_pick_billiards_color` | 2 / 2 (100.0%) | 1 / 2 (50.0%) |",
    )
    assert any("g2op_if_pick_billiards_color" in e for e in H.verify_report_against_runs(tampered_col2, runs_dir))


def test_f9_accepts_plan_termination_rows_unicode_minus_and_contextual_manip_tables(
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    # Create an isolated runs copy where 1 test task regresses (2/2 -> 1/2 = -50.0 pp) to test Unicode minus U+2212
    runs_neg = tmp_path / "runs_neg"
    runs_neg.mkdir()
    for rname in (
        "geniesim_if_train_noskills",
        "geniesim_if_train_skills",
        "geniesim_if_test_noskills",
        "geniesim_if_test_skills",
    ):
        shutil.copytree(complete_mock_repo / "runs" / rname, runs_neg / rname)

    for ep_d in sorted((runs_neg / "geniesim_if_test_noskills").iterdir()):
        if ep_d.is_dir() and ep_d.name.startswith("pick_billiards_color_"):
            r_obj = json.loads((ep_d / "result.json").read_text(encoding="utf-8"))
            r_obj["success"] = True
            r_obj["progress"] = 1.0
            r_obj["verdict"]["e2e"] = 1.0
            r_obj["verdict"]["progress"] = 1.0
            (ep_d / "result.json").write_text(json.dumps(r_obj), encoding="utf-8")
    billiards_sk = sorted(
        d for d in (runs_neg / "geniesim_if_test_skills").iterdir()
        if d.is_dir() and d.name.startswith("pick_billiards_color_")
    )
    for idx, ep_d in enumerate(billiards_sk):
        r_obj = json.loads((ep_d / "result.json").read_text(encoding="utf-8"))
        solved_flag = idx == 0
        r_obj["success"] = solved_flag
        r_obj["progress"] = 1.0 if solved_flag else 0.5
        r_obj["verdict"]["e2e"] = 1.0 if solved_flag else 0.0
        r_obj["verdict"]["progress"] = r_obj["progress"]
        (ep_d / "result.json").write_text(json.dumps(r_obj), encoding="utf-8")

    gt = H.compute_runs_ground_truth(runs_neg)
    te_ns, te_sk = gt["test_noskills"], gt["test_skills"]
    tr_ns, tr_sk = gt["train_noskills"], gt["train_skills"]
    assert te_sk["per_task"]["g2op_if_pick_billiards_color"]["e2e_pct"] - (
        te_ns["per_task"]["g2op_if_pick_billiards_color"]["e2e_pct"]
    ) == -50.0

    def _fmt_delta_unicode(val: float) -> str:
        return f"\u2212{abs(val):.1f} pp" if val < 0 else f"+{val:.1f} pp"

    pt_rows = []
    for t_key in H.CANONICAL_IF_TASKS:
        p_ns = te_ns["per_task"][t_key]
        p_sk = te_sk["per_task"][t_key]
        d_pp = float(p_sk["e2e_pct"]) - float(p_ns["e2e_pct"])
        pt_rows.append(
            f"| `{t_key}` (IDs 6\u201311) | {p_ns['solved']} / {p_ns['n']} ({p_ns['e2e_pct']:.1f}%) | "
            f"{p_sk['solved']} / {p_sk['n']} ({p_sk['e2e_pct']:.1f}%) | {_fmt_delta_unicode(d_pp)} |"
        )
    pt_md = "\n".join(pt_rows)

    plan_and_manip_report = (
        "# HexaShell Gemini 4 (`google/gemini-4-carbon`) GenieSim Instruction Following (`g2op_if`) Report\n\n"
        "Disjoint train/test split protocol (`6\u201311` test range) with pre-test `manifest.json` freeze.\n\n"
        "## 1. Prior Manipulation (`g2op_manip`) Reference Baseline\n\n"
        "| Metric | Without Skills (`skills=false`) | With Skills (`skills=true`) | Delta |\n"
        "|---|---|---|---|\n"
        "| E2E Solve Rate | 4 / 11 (36.4%) | 7 / 11 (63.6%) | +27.3 pp |\n\n"
        "## 2. Held-Out Test Aggregate Scoreboard (`seed=1`, `N=20`)\n\n"
        "| Metric | Without Skills (`skills=false`) | With Locked Skills (`skills=true`) | Delta |\n"
        "|---|---|---|---|\n"
        f"| E2E Solve Rate | {te_ns['solved']} / 20 ({te_ns['e2e_pct']:.1f}%) | "
        f"{te_sk['solved']} / 20 ({te_sk['e2e_pct']:.1f}%) | {_fmt_delta_unicode(te_sk['e2e_pct'] - te_ns['e2e_pct'])} |\n"
        f"| Mean Stage Progress | {te_ns['progress_pct']:.1f}% | {te_sk['progress_pct']:.1f}% | "
        f"{_fmt_delta_unicode(te_sk['progress_pct'] - te_ns['progress_pct'])} |\n"
        f"| Mean Sim Steps | {te_ns['mean_steps']:.1f} | {te_sk['mean_steps']:.1f} | \u221236.0 |\n"
        f"| Mean LLM Turns | {te_ns['mean_turns']:.2f} | {te_sk['mean_turns']:.2f} | \u22120.40 |\n"
        "| Termination (`episode_over` / `finish` / `max_turns`) | 18 / 2 / 0 | 19 / 1 / 0 | \u2013 |\n"
        "| Episodes Hitting `max_turns` | 2 / 20 (10.0%) | 0 / 20 (0.0%) | \u221210.0 pp |\n"
        "| Step Horizon (`step_limit`) Reached | 1 / 20 (5.0%) | 0 / 20 (0.0%) | \u20135.0 pp |\n"
        "| Sim Steps per LLM Turn | 68.6 | 56.2 | \u221212.4 |\n\n"
        "## 3. Cross-Benchmark Comparison: Manipulation vs. Instruction Following (Orientation B)\n\n"
        "| Condition | E2E Solve Rate | Mean Stage Progress | Mean Steps | Mean Turns | `max_turns` Reached |\n"
        "|---|---|---|---|---|---|\n"
        "| Manipulation `g2op_manip` (`skills=false`, `seed=100`) | 4 / 11 (36.4%) | 61.2% | 412.0 | 8.50 | 3 |\n"
        "| Manipulation `g2op_manip` (`skills=true`, `seed=100`) | 7 / 11 (63.6%) | 82.0% | 273.5 | 5.43 | 1 |\n"
        f"| Instruction Following `g2op_if` (`skills=false`, `seed=100`) | {tr_ns['solved']} / 20 ({tr_ns['e2e_pct']:.1f}%) | "
        f"{tr_ns['progress_pct']:.1f}% | {tr_ns['mean_steps']:.1f} | {tr_ns['mean_turns']:.2f} | 2 |\n"
        f"| Instruction Following `g2op_if` (`skills=true`, `seed=100`) | {tr_sk['solved']} / 20 ({tr_sk['e2e_pct']:.1f}%) | "
        f"{tr_sk['progress_pct']:.1f}% | {tr_sk['mean_steps']:.1f} | {tr_sk['mean_turns']:.2f} | 0 |\n\n"
        "## 4. Held-Out Test Per-Task Breakdown (`seed=1`)\n\n"
        "| Task | Without Skills | With Locked Skills | E2E Delta |\n"
        "|---|---|---|---|\n"
        f"{pt_md}\n"
    )
    assert H.verify_report_against_runs(plan_and_manip_report, runs_neg) == []

    # En-dash leading negative delta (–50.0 pp) also passes when accurate
    en_dash_report = plan_and_manip_report.replace("\u221250.0 pp", "\u201350.0 pp", 1)
    assert H.verify_report_against_runs(en_dash_report, runs_neg) == []

    # T3_01b: Flipping a true positive delta (+25.0 pp / +50.0 pp) to wrong-sign Unicode minus (−) MUST fail!
    pos_delta_val = te_sk["e2e_pct"] - te_ns["e2e_pct"]
    assert pos_delta_val > 0
    wrong_sign_unicode = plan_and_manip_report.replace(
        f"+{pos_delta_val:.1f} pp", f"\u2212{pos_delta_val:.1f} pp", 1
    )
    errs_sign = H.verify_report_against_runs(wrong_sign_unicode, runs_neg)
    assert any("delta" in e for e in errs_sign)

    # Corrupting Mean Sim Steps or the Instruction Following row in Orientation B MUST still fail closed!
    wrong_steps = plan_and_manip_report.replace(
        f"| Mean Sim Steps | {te_ns['mean_steps']:.1f} |",
        f"| Mean Sim Steps | {te_ns['mean_steps'] + 25.0:.1f} |",
        1,
    )
    assert any("steps" in e for e in H.verify_report_against_runs(wrong_steps, runs_neg))


# ===========================================================================
# Feature F10 Boundaries & Rejections (Tests 55..60)
# ===========================================================================


def test_f10_rejects_missing_live_artifacts_when_require_live_is_1(tmp_path: Path) -> None:
    if H.is_in_selftest():
        assert isinstance(H.is_require_live(), bool)
        return

    empty_root = tmp_path / "empty_repo"
    empty_root.mkdir()
    env = dict(os.environ)
    env["GENIESIM_IF_E2E_REQUIRE_LIVE"] = "1"
    env["GENIESIM_IF_E2E_REPO_ROOT"] = str(empty_root)
    env["GENIESIM_IF_REPO_ROOT"] = str(empty_root)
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
            f"cache_dir={tmp_path / 'cache'}",
            str(H.E2E_DIR / "test_tier1_features.py"),
            "-k",
            "test_f1_live_plan_exists_and_lists_all_10_if_tasks_and_eval_tasks",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0
    assert "GENIESIM_IF_E2E_REQUIRE_LIVE=1: missing required live artifact" in proc.stdout
    assert "skipped" not in proc.stdout.lower()


def test_f10_boundary_require_live_0_or_unset_skips_missing_without_failing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    for non_strict in (None, "", "0", "false"):
        if non_strict is None:
            monkeypatch.delenv("GENIESIM_IF_E2E_REQUIRE_LIVE", raising=False)
        else:
            monkeypatch.setenv("GENIESIM_IF_E2E_REQUIRE_LIVE", non_strict)
        with pytest.raises(pytest.skip.Exception):
            H.require_live_artifact("nonexistent_m4_artifact.md", repo_root=tmp_path)

    monkeypatch.setenv("GENIESIM_IF_E2E_REQUIRE_LIVE", "1")
    with pytest.raises(pytest.fail.Exception, match="GENIESIM_IF_E2E_REQUIRE_LIVE=1"):
        H.require_live_artifact("nonexistent_m4_artifact.md", repo_root=tmp_path)


def test_f10_rejects_corrupt_existing_live_artifact_even_when_require_live_is_0(
    incomplete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    if H.is_in_selftest():
        assert H.get_repo_root().is_dir()
        return

    bad_root = tmp_path / "corrupt_root"
    shutil.copytree(incomplete_mock_repo, bad_root, symlinks=True)
    # Create an existing but corrupt single-file M1 artifact on disk
    (bad_root / "hexashell_geniesim_if_plan.md").write_text("# Stub broken plan\n", encoding="utf-8")

    env = dict(os.environ)
    env["GENIESIM_IF_E2E_REQUIRE_LIVE"] = "0"
    env["GENIESIM_IF_E2E_REPO_ROOT"] = str(bad_root)
    env["GENIESIM_IF_REPO_ROOT"] = str(bad_root)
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
            f"cache_dir={tmp_path / 'cache'}",
            str(H.E2E_DIR / "test_tier1_features.py"),
            "-k",
            "test_f1_live_plan_exists_and_lists_all_10_if_tasks_and_eval_tasks",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0
    assert "failed" in proc.stdout.lower()


def test_f10_e2e_suite_never_mutates_repo_or_touches_episode_explorer(
    tiny_media_templates: dict[str, bytes],
    tmp_path: Path,
) -> None:
    html_p = H.REAL_REPO_ROOT / "runs" / "episode_explorer.html"
    cat_p = H.REAL_REPO_ROOT / "runs" / "episodes_catalog.json"

    def _snap(p: Path) -> tuple[int, str, int]:
        st = p.stat()
        return (st.st_size, hashlib.sha256(p.read_bytes()).hexdigest(), st.st_mtime_ns)

    before_html = _snap(html_p)
    before_cat = _snap(cat_p)

    H.build_complete_synthetic_if_workspace(tmp_path / "iso_check", tiny_media_templates)

    assert _snap(html_p) == before_html
    assert _snap(cat_p) == before_cat
    assert before_html[1] == H.EPISODE_EXPLORER_HTML_SHA256
    assert before_cat[1] == H.EPISODES_CATALOG_JSON_SHA256


def test_f10_static_audit_zero_vm_ssh_or_docker_calls_in_e2e_suite() -> None:
    forbidden_bins = {"ssh", "gcloud", "scp", "rsync", "docker"}
    py_files = sorted(H.E2E_DIR.glob("*.py"))
    assert len(py_files) >= 5

    for py_f in py_files:
        tree = ast.parse(py_f.read_text(encoding="utf-8"), filename=str(py_f))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func_name = ""
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                func_name = node.func.attr

            # Zero chmod calls anywhere in tests/e2e_if/
            assert func_name != "chmod", f"Forbidden chmod call in {py_f.name}:{node.lineno}"

            # Zero subprocess calls invoking ssh / gcloud / docker / scp / rsync
            if func_name in {"run", "Popen", "call", "check_call", "check_output", "system"} and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, (ast.List, ast.Tuple)) and arg0.elts:
                    first = arg0.elts[0]
                    if isinstance(first, ast.Constant) and isinstance(first.value, str):
                        exe = Path(first.value).name
                        assert exe not in forbidden_bins, f"Forbidden CLI {exe!r} in {py_f.name}:{node.lineno}"
                elif isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    tokens = set(arg0.value.split())
                    assert tokens.isdisjoint(forbidden_bins), f"Forbidden shell cmd in {py_f.name}:{node.lineno}"


def test_f10_rejects_nonexistent_repo_root_override_when_require_live_is_1(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    missing_root = tmp_path / "does_not_exist"
    monkeypatch.setenv("GENIESIM_IF_REPO_ROOT", str(missing_root))
    monkeypatch.delenv("GENIESIM_IF_E2E_REPO_ROOT", raising=False)
    monkeypatch.setenv("GENIESIM_IF_E2E_REQUIRE_LIVE", "1")

    with pytest.raises(pytest.fail.Exception) as exc_info:
        H.require_live_artifact("hexashell_geniesim_if_plan.md")
    assert str(missing_root / "hexashell_geniesim_if_plan.md") in str(exc_info.value)


def test_f10_subprocess_self_tests_honor_inner_root_even_when_outer_e2e_repo_root_is_set(
    complete_mock_repo: Path,
    mock_gallery_server: str,
    tmp_path: Path,
) -> None:
    if H.is_in_selftest():
        assert H.get_repo_root().is_dir()
        return

    env = dict(os.environ)
    env["GENIESIM_IF_E2E_REPO_ROOT"] = str(complete_mock_repo)
    env["GENIESIM_IF_REPO_ROOT"] = str(complete_mock_repo)
    env["GENIESIM_IF_E2E_GALLERY_URL"] = mock_gallery_server
    env["GENIESIM_IF_E2E_REQUIRE_LIVE"] = "1"
    env.pop("GENIESIM_IF_E2E_IN_SELFTEST", None)
    env.pop("GENIESIM_IF_E2E_SELFTEST_DEPTH", None)

    proc = subprocess.run(
        [
            str(H.VENV_PYTHON),
            "-m",
            "pytest",
            "-q",
            "-o",
            f"cache_dir={tmp_path / 'outer_e2e_cache'}",
            str(H.E2E_DIR / "test_tier2_boundaries.py"),
            "-k",
            (
                "test_f10_rejects_missing_live_artifacts_when_require_live_is_1 "
                "or test_f10_rejects_corrupt_existing_live_artifact_even_when_require_live_is_0"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Outer GENIESIM_IF_E2E_REPO_ROOT leaked into child:\n{proc.stdout}\n{proc.stderr}"
    assert "2 passed" in proc.stdout
