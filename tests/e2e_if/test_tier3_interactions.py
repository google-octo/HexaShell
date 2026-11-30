"""Tier 3: 18 pairwise and multi-way cross-feature interaction tests across F1..F10."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from hexashell.runtime import episode, records
import helpers as H


def test_t3_01_plan_split_spec_matches_protocol_registry_and_stratified_ids(
    repo_root: Path,
    complete_mock_repo: Path,
) -> None:
    # Hermetic cross-check between synthetic plan and synthetic protocol
    mock_p, _, _ = H.load_geniesim_modules(complete_mock_repo)
    mock_plan_txt = (complete_mock_repo / "hexashell_geniesim_if_plan.md").read_text(encoding="utf-8")
    mock_splits = H.parse_plan_split_table(mock_plan_txt)
    assert len(mock_splits) == 10
    for t_key, sp_map in mock_splits.items():
        assert tuple(sp_map["train"]) == tuple(mock_p.allowed_instances(t_key, "train"))
        assert tuple(sp_map["test"]) == tuple(mock_p.allowed_instances(t_key, "test"))

    # Live cross-check between workspace plan and live protocol.py
    plan_path = H.require_live_artifact("hexashell_geniesim_if_plan.md", repo_root=repo_root)
    p_mod, _, _ = H.require_live_if_protocol(repo_root)
    plan_txt = plan_path.read_text(encoding="utf-8")
    assert H.validate_if_plan_markdown(plan_txt) == []
    assert H.validate_if_task_registry(p_mod.TASKS, p_mod.IF_TASKS, p_mod.IF_STRATIFIED_EVAL_INSTANCES) == []

    live_splits = H.parse_plan_split_table(plan_txt)
    for t_key, sp_map in live_splits.items():
        assert tuple(sp_map["train"]) == tuple(p_mod.allowed_instances(t_key, "train"))
        assert tuple(sp_map["test"]) == tuple(p_mod.allowed_instances(t_key, "test"))


def test_t3_02_server_probe_detection_and_split_guard_for_if_payloads(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    p_mod, _, srv_mod = H.require_live_if_protocol(repo_root)
    srv_train = srv_mod.GenieSimServer(cfg={}, result_dir=tmp_path / "srv_train", split="train")
    srv_test = srv_mod.GenieSimServer(cfg={}, result_dir=tmp_path / "srv_test", split="test")

    for canon_key, meta in H.CANONICAL_IF_TASKS.items():
        sub = meta["sub_task"]
        assert srv_mod.is_probe_payload({"task_name": sub}) is False
        assert srv_mod.is_probe_payload({"task_name": canon_key}) is False

        tr_iids = meta["stratified_eval"]["train"]
        te_iids = meta["stratified_eval"]["test"]
        for iid in tr_iids:
            assert srv_train.resolve_instance_id(canon_key, {"scene_instance_id": iid}, 0) == iid
            with pytest.raises(RuntimeError, match="SPLIT GUARD VIOLATION"):
                srv_test.resolve_instance_id(canon_key, {"scene_instance_id": iid}, 0)
        for iid in te_iids:
            assert srv_test.resolve_instance_id(canon_key, {"scene_instance_id": iid}, 0) == iid
            with pytest.raises(RuntimeError, match="SPLIT GUARD VIOLATION"):
                srv_train.resolve_instance_id(canon_key, {"scene_instance_id": iid}, 0)

    assert p_mod.SPLIT_SEEDS == {"train": 100, "val": 200, "test": 1}


def test_t3_03_protocol_splits_interact_with_render_episode_videos_test_guard(
    repo_root: Path,
    tiny_media_templates: dict[str, bytes],
    tmp_path: Path,
) -> None:
    H.require_live_if_protocol(repo_root)
    render_mod = H.load_render_videos_module(repo_root)

    def _make_ep(name: str, iid: int, split: str, seed: int) -> Path:
        ep = tmp_path / name
        (ep / "pictures").mkdir(parents=True)
        (ep / "pictures" / "001_start_head.jpg").write_bytes(tiny_media_templates["jpg_160x120"])
        (ep / "result.json").write_text(
            json.dumps({
                "task": "g2op_if_pick_billiards_color",
                "sub_task_name": "pick_billiards_color",
                "scene_instance_id": iid,
                "seed": seed,
                "split": split,
                "step_limit": 900,
                "instruction": "Pick up the red billiard ball.",
            }),
            encoding="utf-8",
        )
        return ep

    ep_test = _make_ep("pick_billiards_color_i6_s1-20261118T203000", 6, "test", 1)
    with pytest.raises(RuntimeError, match="SPLIT GUARD VIOLATION"):
        render_mod.render_episode_dir(ep_test, allow_test=False)
    assert render_mod.render_episode_dir(ep_test, allow_test=True) is not None
    assert H.validate_h264_mp4(ep_test / "rollout_tiled.mp4", expected_size=(640, 702)) == []

    ep_train = _make_ep("pick_billiards_color_i0_s100-20261118T200000", 0, "train", 100)
    assert render_mod.render_episode_dir(ep_train, allow_test=False) is not None
    assert H.validate_h264_mp4(ep_train / "rollout_tiled.mp4", expected_size=(640, 702)) == []


def test_t3_04_lint_skills_manifest_writer_interacts_with_session_fail_closed_loader(
    repo_root: Path,
    complete_mock_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    lint_mod = H.load_lint_skills_module()
    active_p, _, _ = H.load_geniesim_modules(repo_root)
    target_root = repo_root if hasattr(active_p, "IF_TASKS") else complete_mock_repo
    _, s_mod, _ = H.load_geniesim_modules(target_root)

    sdir = tmp_path / "skills" / "geniesim"
    sdir.mkdir(parents=True)
    md_path = sdir / "pick_billiards_color.md"
    md_txt = H.make_synthetic_if_skill_markdown("pick_billiards_color")
    md_path.write_text(md_txt, encoding="utf-8")
    assert lint_mod.main([str(sdir), "--write-manifest"]) == 0
    assert lint_mod.main([str(sdir), "--check-manifest"]) == 0

    monkeypatch.setattr(s_mod, "SKILLS", sdir)
    assert s_mod.skill("g2op_if_pick_billiards_color") == md_txt.strip()

    # Mutate 1 byte -> fail-closed RuntimeError
    md_path.write_text(md_txt + " ", encoding="utf-8")
    with pytest.raises(RuntimeError):
        s_mod.skill("g2op_if_pick_billiards_color")

    # Restore file bytes, but remove key from manifest.json["files"] (expected is None) -> fail-closed!
    md_path.write_text(md_txt, encoding="utf-8")
    (sdir / "manifest.json").write_text(json.dumps({"files": {}}) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        s_mod.skill("g2op_if_pick_billiards_color")


def test_t3_05_session_card_observable_fields_and_skill_injection_to_prompt_md(
    repo_root: Path,
    complete_mock_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Hermetic GenieSimSession.card() check for skills=False vs skills=True
    _, mock_s, _ = H.load_geniesim_modules(complete_mock_repo)
    monkeypatch.setattr(mock_s, "SKILLS", complete_mock_repo / "skills" / "geniesim")
    params = H.make_fake_corobot_params(task_name="pick_billiards_color", episode_idx=0)

    for sk_flag in (False, True):
        bridge = mock_s.GenieSimBridge(params, poll_s=2.0)
        info = {
            "task_name": "g2op_if_pick_billiards_color",
            "sub_task_name": "pick_billiards_color",
            "scene_instance_id": 0,
            "eval_seed": 100,
            "split": "train",
        }
        sess = mock_s.GenieSimSession(bridge, info)
        rec = records.Records(tmp_path / f"ep_sk_{sk_flag}", info)
        st = episode.Settings(skills=sk_flag, sam3_url="")
        sess.open(st, rec, lambda *a, **kw: None)
        try:
            c_txt, used = sess.card(st)
        finally:
            sess.close()
            rec.close()
        assert H.validate_if_task_card(c_txt.split("\n## Notes for this task")[0]) == []
        assert used["skill"] is sk_flag
        assert ("## Notes for this task" in c_txt) is sk_flag

    # Live prompt.md cross-check across train_noskills vs train_skills
    ns_eps = H.require_live_run_dir(repo_root / "runs" / "geniesim_if_train_noskills", expected_episodes=20)
    sk_eps = H.require_live_run_dir(repo_root / "runs" / "geniesim_if_train_skills", expected_episodes=20)
    manifest = json.loads((repo_root / "skills" / "geniesim" / "manifest.json").read_text(encoding="utf-8"))["files"]

    for d in ns_eps:
        p_txt = (d / "prompt.md").read_text(encoding="utf-8")
        assert "## Notes for this task" not in p_txt
        task_card_sec = "# Task card" + p_txt.split("# Task card", 1)[1].split("\n\nYou have up to ", 1)[0]
        assert H.validate_if_task_card(task_card_sec) == []

    req_skill_sections = (
        "## Judging",
        "## Flow",
        "## Verified parameters",
        "## Common failures and fixes",
        "## Typical step costs",
    )
    for d in sk_eps:
        res = json.loads((d / "result.json").read_text(encoding="utf-8"))
        md_name = f"{res['sub_task_name']}.md"
        assert md_name in manifest
        p_txt = (d / "prompt.md").read_text(encoding="utf-8")
        task_card_sec = "# Task card" + p_txt.split("# Task card", 1)[1].split("\n\n## Notes for this task", 1)[0]
        assert H.validate_if_task_card(task_card_sec) == []
        note = H.extract_prompt_skill_note(p_txt)
        assert note is not None
        assert note.lstrip().startswith(f"# {res['sub_task_name']}")
        sec_lines = tuple(ln.strip() for ln in note.splitlines() if ln.startswith("## "))
        assert sec_lines == req_skill_sections
        assert H.find_observability_violations(note) == []


def test_t3_06_protocol_dataset_quirks_match_staged_demo_keyframes_and_videos(
    repo_root: Path,
) -> None:
    p_mod, _, _ = H.require_live_if_protocol(repo_root)
    kf_idx_path = H.require_live_artifact("runs/geniesim_if_demo_keyframes/index.json", repo_root=repo_root)
    vid_map = H.require_live_demo_videos(repo_root / "runs" / "geniesim_if_demo_videos")
    idx_data = json.loads(kf_idx_path.read_text(encoding="utf-8"))

    for canon_key in p_mod.IF_TASKS:
        ds = p_mod.TASKS[canon_key]["dataset"]
        assert ds in idx_data or p_mod.TASKS[canon_key]["sub_task"] in idx_data
        assert (repo_root / "runs" / "geniesim_if_demo_keyframes" / f"{ds}_keyframes.json").is_file()
        assert ds in vid_map and len(vid_map[ds]) >= 3
        for mp4 in vid_map[ds][:3]:
            assert H.validate_h264_mp4(mp4) == []


def test_t3_07_skill_provenance_citations_bounded_by_train_runs_and_staged_demos(
    repo_root: Path,
    complete_mock_repo: Path,
) -> None:
    # Hermetic check on complete_mock_repo
    for fname in H.CANONICAL_IF_SKILL_FILES:
        md_p = complete_mock_repo / "skills" / "geniesim" / fname
        assert H.validate_skill_provenance(md_p, md_p.read_text(encoding="utf-8"), max_train_eps=4, max_demos=500) == []

    # Live check across 10 IF skills + train_* runs + demo_keyframes
    paths = H.require_live_if_skills(repo_root / "skills" / "geniesim")
    H.require_live_run_dir(repo_root / "runs" / "geniesim_if_train_noskills", expected_episodes=20)
    H.require_live_artifact("runs/geniesim_if_demo_keyframes/index.json", repo_root=repo_root)

    counts: dict[str, int] = {sub: 0 for sub in H.CANONICAL_IF_SUB_TASKS}
    for rdir in (repo_root / "runs").iterdir():
        if rdir.is_dir() and rdir.name.startswith("geniesim_if_") and "test" not in rdir.name.lower():
            for ep in rdir.iterdir():
                rp = ep / "result.json"
                if ep.is_dir() and rp.is_file():
                    res = json.loads(rp.read_text(encoding="utf-8"))
                    if res.get("split") in {"train", "val"} and res.get("sub_task_name") in counts:
                        counts[res["sub_task_name"]] += 1

    for md in paths:
        meta = H.CANONICAL_IF_TASKS[f"g2op_if_{md.stem}"]
        max_eps = max(counts[md.stem], len(meta["splits"]["train"]))
        errs = H.validate_skill_provenance(
            md, md.read_text(encoding="utf-8"), max_train_eps=max_eps, max_demos=500
        )
        assert errs == [], f"{md.name}: {errs}"


def test_t3_08_lint_skills_and_audit_if_skills_orthogonal_rejection_matrix(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    lint_mod = H.load_lint_skills_module()
    base_clean = H.make_synthetic_if_skill_markdown("pick_block_color")

    leaky_variants = {
        "world_xyz": base_clean + "- Move directly to (0.74, 0.45, 0.84) before closing (2 eps).\n",
        "pixel_uv": base_clean + "- Click head (125, 224) to grasp block (2 eps).\n",
        "checker_cls": base_clean + "- Wait until PickUpOnGripper and StepOut pass (2 eps).\n",
        "usd_path": base_clean + "- Inspect /World/Objects/block_01 pose (2 eps).\n",
    }

    # 1. Hermetic matrix: every leaky variant PASSES lint_skills.py (0 errors) yet FAILS observability audit!
    for name, body in leaky_variants.items():
        p = tmp_path / f"{name}_pick_block_color.md"
        p.write_text(body, encoding="utf-8")
        assert lint_mod.lint_file(p) == [], f"{name} should pass structural lint_skills"
        assert len(H.find_observability_violations(body)) >= 1, f"{name} must fail observability audit"

    p_clean = tmp_path / "clean_pick_block_color.md"
    p_clean.write_text(base_clean, encoding="utf-8")
    assert lint_mod.lint_file(p_clean) == []
    assert H.find_observability_violations(base_clean) == []

    # 2. Live CLI matrix against scripts/audit_if_skills.py in an isolated sandbox
    audit_script = H.require_live_artifact("scripts/audit_if_skills.py", repo_root=repo_root)
    sandbox = tmp_path / "audit_sandbox"
    (sandbox / "scripts").mkdir(parents=True)
    (sandbox / "skills" / "geniesim").mkdir(parents=True)
    if (repo_root / "hexashell").is_dir():
        (sandbox / "hexashell").symlink_to(repo_root / "hexashell")
    shutil.copy2(H.REAL_REPO_ROOT / "scripts" / "lint_skills.py", sandbox / "scripts" / "lint_skills.py")
    shutil.copy2(audit_script, sandbox / "scripts" / "audit_if_skills.py")
    for manip_md in H.CANONICAL_MANIP_MANIFEST_FILES:
        shutil.copy2(
            H.REAL_REPO_ROOT / "skills" / "geniesim" / manip_md,
            sandbox / "skills" / "geniesim" / manip_md,
        )

    def _run_sandbox_audit(md_body: str) -> int:
        sdir = sandbox / "skills" / "geniesim"
        for sub in H.CANONICAL_IF_SUB_TASKS:
            txt = md_body.replace("# pick_block_color", f"# {sub}", 1) if sub == "pick_block_color" else H.make_synthetic_if_skill_markdown(sub)
            (sdir / f"{sub}.md").write_text(txt, encoding="utf-8")
        lint_mod.main([str(sdir), "--write-manifest"])
        proc = H.run_optional_cli_script(sandbox / "scripts" / "audit_if_skills.py", cwd=sandbox)
        if proc.returncode == 2:
            proc = H.run_optional_cli_script(
                sandbox / "scripts" / "audit_if_skills.py", cwd=sandbox, extra_args=[str(sdir)]
            )
        return proc.returncode

    assert _run_sandbox_audit(base_clean) == 0
    for name, body in leaky_variants.items():
        assert _run_sandbox_audit(body) != 0, f"audit_if_skills.py failed to reject {name}"


def test_t3_09_manifest_freeze_attestation_locks_manifest_and_precedes_all_test_runs(
    repo_root: Path,
    complete_mock_repo: Path,
) -> None:
    assert H.validate_manifest_freeze(
        complete_mock_repo / "runs" / "geniesim_if_manifest_freeze.json",
        complete_mock_repo / "skills" / "geniesim",
    ) == []

    freeze_path = H.require_live_artifact("runs/geniesim_if_manifest_freeze.json", repo_root=repo_root)
    ns_eps = H.require_live_run_dir(repo_root / "runs" / "geniesim_if_test_noskills", expected_episodes=20)
    sk_eps = H.require_live_run_dir(repo_root / "runs" / "geniesim_if_test_skills", expected_episodes=20)

    assert H.validate_manifest_freeze(freeze_path, repo_root / "skills" / "geniesim") == []
    freeze_data = json.loads(freeze_path.read_text(encoding="utf-8"))
    freeze_dt = H.parse_utc_iso(freeze_data["frozen_at_utc"])

    for d in ns_eps + sk_eps:
        stamp = H.parse_episode_utc_timestamp(d.name)
        assert stamp is not None and stamp >= freeze_dt.replace(microsecond=0)

    # Also check any ISO +08:00 start_time inside evaluate_ret_00.json files if stored locally
    for rname in ("geniesim_if_test_noskills", "geniesim_if_test_skills"):
        for eval_ret in (repo_root / "runs" / rname).rglob("evaluate_ret_00.json"):
            ev = json.loads(eval_ret.read_text(encoding="utf-8"))
            details = ev.get("details") or []
            if details and details[0].get("start_time"):
                st_utc = H.parse_utc_iso(str(details[0]["start_time"]))
                assert st_utc >= freeze_dt - dt.timedelta(seconds=1)


def test_t3_10_test_skills_prompt_md_embeds_exact_frozen_manifest_skills_and_noskills_omits(
    repo_root: Path,
    complete_mock_repo: Path,
) -> None:
    assert H.validate_paired_test_runs(
        complete_mock_repo / "runs" / "geniesim_if_test_noskills",
        complete_mock_repo / "runs" / "geniesim_if_test_skills",
        freeze_path=complete_mock_repo / "runs" / "geniesim_if_manifest_freeze.json",
        skills_md_dir=complete_mock_repo / "skills" / "geniesim",
    ) == []

    freeze_path = H.require_live_artifact("runs/geniesim_if_manifest_freeze.json", repo_root=repo_root)
    ns_eps = H.require_live_run_dir(repo_root / "runs" / "geniesim_if_test_noskills", expected_episodes=20)
    sk_eps = H.require_live_run_dir(repo_root / "runs" / "geniesim_if_test_skills", expected_episodes=20)
    if_hashes = json.loads(freeze_path.read_text(encoding="utf-8"))["if_skill_sha256"]

    for d in ns_eps:
        res = json.loads((d / "result.json").read_text(encoding="utf-8"))
        assert res["card"]["skill"] is False
        assert "## Notes for this task" not in (d / "prompt.md").read_text(encoding="utf-8")

    for d in sk_eps:
        res = json.loads((d / "result.json").read_text(encoding="utf-8"))
        assert res["card"]["skill"] is True
        md_name = f"{res['sub_task_name']}.md"
        note = H.extract_prompt_skill_note((d / "prompt.md").read_text(encoding="utf-8"))
        assert note is not None
        assert H.skill_sha256_matches(note, if_hashes[md_name])
        assert note.strip() == (repo_root / "skills" / "geniesim" / md_name).read_text(encoding="utf-8").strip()


def test_t3_11_paired_test_runs_match_protocol_stratified_split_and_task_identities(
    repo_root: Path,
) -> None:
    p_mod, _, _ = H.require_live_if_protocol(repo_root)
    ns_dir = repo_root / "runs" / "geniesim_if_test_noskills"
    sk_dir = repo_root / "runs" / "geniesim_if_test_skills"
    H.require_live_run_dir(ns_dir, expected_episodes=20)
    H.require_live_run_dir(sk_dir, expected_episodes=20)

    errs = H.validate_paired_test_runs(ns_dir, sk_dir)
    assert errs == []

    strat_test = p_mod.IF_STRATIFIED_EVAL_INSTANCES["test"]
    proto_keys = set()
    for k, pair in strat_test.items():
        canon, _ = p_mod.resolve_task(k)
        for iid in pair:
            proto_keys.add((canon, int(iid), 1))
    assert len(proto_keys) == 20


def test_t3_12_evaluate_ret_verdict_reconciliation_into_result_json_across_runs(
    repo_root: Path,
    complete_mock_repo: Path,
    tmp_path: Path,
) -> None:
    # Hermetic tamper check: unpatched progress=None rejected
    ep_tmp = tmp_path / "tampered_ep"
    src_ep = sorted(
        d for d in (complete_mock_repo / "runs" / "geniesim_if_test_skills").iterdir()
        if (d / "result.json").is_file()
    )[0]
    shutil.copytree(src_ep, ep_tmp)
    r_bad = json.loads((ep_tmp / "result.json").read_text(encoding="utf-8"))
    r_bad["progress"] = None
    (ep_tmp / "result.json").write_text(json.dumps(r_bad), encoding="utf-8")
    assert any("unsynced" in e for e in H.validate_episode_dir(ep_tmp, expected_split="test", expected_seed=1, expected_skills=True))

    # Live sweep across all 80 episodes in the 4 IF run directories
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
        v = res["verdict"]
        assert res["progress"] is not None
        assert {"code", "msg", "e2e", "progress", "step_scores", "steps_list", "duration"}.issubset(v.keys())
        assert res["success"] is bool(float(v["e2e"]) >= 0.99)
        assert abs(float(res["progress"]) - float(v["progress"])) <= 1e-3
        assert H.reconcile_episode_evaluate_ret(d, res) == []


def test_t3_13_episode_logs_cells_states_pictures_and_rendered_mp4_internal_consistency(
    repo_root: Path,
    complete_mock_repo: Path,
) -> None:
    def _verify_internal(ep_dirs: list[Path]) -> None:
        for d in ep_dirs:
            res = json.loads((d / "result.json").read_text(encoding="utf-8"))
            cells_lines = [
                json.loads(ln) for ln in (d / "cells.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
            ]
            has_err = (res.get("end") == "error") or bool(res.get("errors"))
            if has_err:
                assert int(res["cells"]) in (len(cells_lines), len(cells_lines) + 1)
            else:
                assert int(res["cells"]) == len(cells_lines)
            if (d / "cells").is_dir():
                py_files = list((d / "cells").glob("*.py"))
                if py_files:
                    assert len(py_files) in (len(cells_lines), int(res["cells"]))

            states_lines = [
                json.loads(ln) for ln in (d / "states.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
            ]
            assert len(states_lines) >= 1
            last_state_step = int(states_lines[-1]["step"])
            if cells_lines:
                if has_err:
                    assert int(cells_lines[-1]["step_after"]) <= last_state_step
                else:
                    assert int(cells_lines[-1]["step_after"]) == last_state_step
            assert int(res["step"]) >= last_state_step

            tr = json.loads((d / "transcript.json").read_text(encoding="utf-8"))
            assert len(tr) >= 2
            pic_refs = [
                item["file"]
                for item in tr[1].get("content", [])
                if isinstance(item, dict) and item.get("type") == "picture"
            ]
            assert len(pic_refs) == 3
            for rel_pic in pic_refs:
                assert (d / rel_pic).is_file()

            assert H.validate_h264_mp4(d / "rollout_tiled.mp4", expected_size=(640, 702)) == []

    # Hermetic check on complete_mock_repo
    mock_eps = [
        d for d in (complete_mock_repo / "runs" / "geniesim_if_test_skills").iterdir()
        if (d / "result.json").is_file()
    ]
    _verify_internal(mock_eps)

    # Live check across all 80 episodes
    live_eps: list[Path] = []
    for rname in (
        "geniesim_if_train_noskills",
        "geniesim_if_train_skills",
        "geniesim_if_test_noskills",
        "geniesim_if_test_skills",
    ):
        live_eps.extend(H.require_live_run_dir(repo_root / "runs" / rname, expected_episodes=20))
    _verify_internal(live_eps)


def test_t3_14_if_visualizer_catalog_matches_runs_result_json_and_frozen_skills(
    repo_root: Path,
    complete_mock_repo: Path,
) -> None:
    assert H.validate_if_visualizer(
        complete_mock_repo / "runs", complete_mock_repo / "skills" / "geniesim"
    ) == []

    H.require_live_artifact("runs/if_episodes_catalog.json", repo_root=repo_root)
    H.require_live_artifact("runs/if_episode_explorer.html", repo_root=repo_root)
    skills_dir = repo_root / "skills" / "geniesim"
    H.require_live_if_skills(skills_dir)

    errs = H.validate_if_visualizer(repo_root / "runs", skills_dir)
    assert errs == []

    bundle = H.extract_if_visualizer_bundle(repo_root / "runs")
    gt = H.compute_runs_ground_truth(repo_root / "runs")
    for sp, sk, key_name in (
        ("train", False, "train_noskills"),
        ("train", True, "train_skills"),
        ("test", False, "test_noskills"),
        ("test", True, "test_skills"),
    ):
        cat_eps = [e for e in bundle["episodes"] if e["split"] == sp and e["skills"] is sk]
        assert len(cat_eps) == 20
        cat_solved = sum(1 for e in cat_eps if e["success"])
        assert cat_solved == gt[key_name]["solved"]


def test_t3_15_if_visualizer_media_urls_resolve_on_disk_and_over_live_18765_range_http(
    repo_root: Path,
    gallery_base_url: str,
) -> None:
    # 1. Unconditional live baseline probe on :18765 / gallery_base_url
    st_head, hdr_head, _ = H.http_probe(gallery_base_url, "episode_explorer.html", method="HEAD")
    assert st_head == 200 and hdr_head.get("accept-ranges") == "bytes"
    st_oob, hdr_oob, _ = H.http_probe(
        gallery_base_url, "episode_explorer.html", method="HEAD", headers={"Range": "bytes=99999999-100000010"}
    )
    assert st_oob != 206 and st_oob in (200, 416)
    if st_oob == 200:
        assert "content-range" not in hdr_oob

    st_404, _, _ = H.http_probe(gallery_base_url, "__nonexistent_t3_15_probe__.mp4")
    assert st_404 == 404

    # 2. Live sweep across all web-served MP4s in if_episode_explorer.html & if_episodes_catalog.json
    H.require_live_artifact("runs/if_episode_explorer.html", repo_root=repo_root)
    H.require_live_artifact("runs/if_episodes_catalog.json", repo_root=repo_root)
    skills_dir = repo_root / "skills" / "geniesim"
    H.require_live_if_skills(skills_dir)

    errs = H.validate_if_visualizer(repo_root / "runs", skills_dir, gallery_url=gallery_base_url)
    assert errs == []


def test_t3_16_report_tables_reconcile_with_runs_result_json_and_visualizer_kpis(
    repo_root: Path,
    complete_mock_repo: Path,
) -> None:
    # Hermetic both-orientation acceptance + 1-ep tamper rejection
    mock_runs = complete_mock_repo / "runs"
    mock_test_sk_solved = int(H.compute_runs_ground_truth(mock_runs)["test_skills"]["solved"])
    for orient in ("A", "B"):
        rep = H.make_synthetic_report_markdown(mock_runs, orientation=orient)
        assert H.verify_report_against_runs(rep, mock_runs) == []
        tampered = rep.replace(f"{mock_test_sk_solved} / 20", f"{mock_test_sk_solved + 1} / 20", 1)
        assert len(H.verify_report_against_runs(tampered, mock_runs)) >= 1

    # Live cross-reconciliation across result.json, if_episodes_catalog.json, and report.md
    rep_path = H.require_live_artifact("hexashell_geniesim_if_report.md", repo_root=repo_root)
    H.require_live_artifact("runs/if_episodes_catalog.json", repo_root=repo_root)
    for rname in (
        "geniesim_if_train_noskills",
        "geniesim_if_train_skills",
        "geniesim_if_test_noskills",
        "geniesim_if_test_skills",
    ):
        H.require_live_run_dir(repo_root / "runs" / rname, expected_episodes=20)

    errs = H.verify_report_against_runs(rep_path.read_text(encoding="utf-8"), repo_root / "runs")
    assert errs == []

    gt = H.compute_runs_ground_truth(repo_root / "runs")
    bundle = H.extract_if_visualizer_bundle(repo_root / "runs")
    cat_test_sk = [e for e in bundle["episodes"] if e["split"] == "test" and e["skills"] is True]
    assert sum(1 for e in cat_test_sk if e["success"]) == gt["test_skills"]["solved"]


def test_t3_17_manipulation_visualizer_and_skills_remain_uncorrupted_alongside_if_artifacts(
    repo_root: Path,
) -> None:
    # Unconditional Manipulation immutability + skill manifest + protocol preservation check
    assert H.validate_manip_immutability(H.REAL_REPO_ROOT / "runs") == []
    if (repo_root / "runs").is_dir():
        assert H.validate_manip_immutability(repo_root / "runs") == []

    skills_dir = repo_root / "skills" / "geniesim"
    proc = subprocess.run(
        [
            str(H.VENV_PYTHON),
            str(H.REAL_REPO_ROOT / "scripts" / "lint_skills.py"),
            str(skills_dir),
            "--check-manifest",
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, f"lint_skills --check-manifest failed: {proc.stderr}"
    manifest_files = json.loads((skills_dir / "manifest.json").read_text(encoding="utf-8"))["files"]
    for m_md in H.CANONICAL_MANIP_MANIFEST_FILES:
        assert m_md in manifest_files
        assert manifest_files[m_md] == hashlib.sha256((skills_dir / m_md).read_bytes()).hexdigest()

    p_mod, _, _ = H.load_geniesim_modules(repo_root)
    for m_task in H.CANONICAL_MANIP_TASKS:
        assert m_task in p_mod.TASKS


def test_t3_18_repo_root_override_and_require_live_gate_interact_across_artifact_tiers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    partial_root = tmp_path / "partial_repo"
    partial_root.mkdir()
    (partial_root / "hexashell_geniesim_if_plan.md").write_text(
        H.make_synthetic_plan_markdown(), encoding="utf-8"
    )
    monkeypatch.setenv("GENIESIM_IF_REPO_ROOT", str(partial_root))
    monkeypatch.delenv("GENIESIM_IF_E2E_REPO_ROOT", raising=False)

    # In progressive mode (REQUIRE_LIVE=0): upstream plan validates cleanly, downstream missing report skips
    monkeypatch.setenv("GENIESIM_IF_E2E_REQUIRE_LIVE", "0")
    plan_p = H.require_live_artifact("hexashell_geniesim_if_plan.md")
    assert H.validate_if_plan_markdown(plan_p.read_text(encoding="utf-8")) == []
    with pytest.raises(pytest.skip.Exception, match="Awaiting M1-M4 live artifact"):
        H.require_live_artifact("hexashell_geniesim_if_report.md")

    # In strict M5 mode (REQUIRE_LIVE=1): missing downstream report fails hard naming the path
    monkeypatch.setenv("GENIESIM_IF_E2E_REQUIRE_LIVE", "1")
    assert H.require_live_artifact("hexashell_geniesim_if_plan.md") == plan_p
    with pytest.raises(pytest.fail.Exception) as exc_info:
        H.require_live_artifact("hexashell_geniesim_if_report.md")
    assert str(partial_root / "hexashell_geniesim_if_report.md") in str(exc_info.value)
