"""Unit tests for GenieSim Instruction Following (g2op_if_*) protocol, split guardrails, and fail-closed skills."""

from __future__ import annotations

import hashlib
import json

import cv2
import numpy as np
import pytest

from hexashell.benches.geniesim import protocol as P
from hexashell.benches.geniesim import session as S
from hexashell.benches.geniesim.server import GenieSimServer, is_probe_payload
from hexashell.runtime.episode import Settings
from hexashell.runtime.records import Records

DEFAULT_ARM_JOINTS = [
    0.739033, -0.717023, -1.524419, -1.537612, 0.27811, -0.925845, -0.839257,
    -0.739033, -0.717023, 1.524419, -1.537612, -0.27811, -0.925845, 0.839257,
]
DEFAULT_WAIST_JOINTS = [-0.83423, 1.2172, 0.10025, 0.0, 0.0]

EXPECTED_IF_SPECS = {
    "g2op_if_pick_billiards_color": ("table_task_1_g2_op", "pick_billiards_color", "pick_billards_color_500", 25),
    "g2op_if_pick_block_color": ("table_task_1_g2_op", "pick_block_color", "pick_block_color_500", 20),
    "g2op_if_pick_block_number": ("table_task_0_g2_op", "pick_block_number", "pick_block_number_500", 19),
    "g2op_if_pick_block_shape": ("table_task_0_g2_op", "pick_block_shape", "pick_block_shape_500", 20),
    "g2op_if_pick_block_size": ("table_task_1_g2_op", "pick_block_size", "pick_block_size_500", 50),
    "g2op_if_pick_common_sense": ("table_task_0_g2_op", "pick_common_sense", "pick_common_sense_500", 25),
    "g2op_if_pick_follow_logic_or": ("table_task_0_g2_op", "pick_follow_logic_or", "pick_follow_logic_(or)_500", 50),
    "g2op_if_pick_object_type": ("table_task_0_g2_op", "pick_object_type", "pick_object_type_500", 25),
    "g2op_if_pick_specific_object": ("table_task_0_g2_op", "pick_specific_object", "pick_specific_object_500", 25),
    "g2op_if_straighten_object": ("table_task_0_g2_op", "straighten_object", "straighten_object_500", 50),
}


def _make_fake_if_params(task_name: str = "pick_billiards_color") -> dict:
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    _, jpg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    depth_mm = np.full((120, 160), 650, dtype=np.uint16)
    cal = {
        "available": True,
        "snapshot_id": "snap_0",
        "width": 160,
        "height": 120,
        "fx": 120.0,
        "fy": 120.0,
        "cx": 79.5,
        "cy": 59.5,
        "frame": "base_link",
        "optical_to_frame": [
            [0.0, 0.0, 1.0, 0.20],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 1.30],
            [0.0, 0.0, 0.0, 1.0],
        ],
    }
    images = {}
    for cam in ("head", "hand_left", "hand_right"):
        images[cam] = {
            "encoding": "JPEG",
            "image_data": jpg.tobytes(),
            "height": 120,
            "width": 160,
            "calibration": cal,
            "snapshot_id": "snap_0",
        }
        images[f"{cam}_depth"] = {
            "encoding": "RAW_UINT16",
            "image_data": depth_mm.tobytes(),
            "height": 120,
            "width": 160,
            "snapshot_id": "snap_0",
        }
    return {
        "timestamps": {"head": 1, "states": 1},
        "images": images,
        "states": {
            "head_joint_states": [0.0, 0.3999, 0.0],
            "arm_joint_states": list(DEFAULT_ARM_JOINTS),
            "waist_joint_states": list(DEFAULT_WAIST_JOINTS),
            "gripper_states": [-0.785, -0.785],
        },
        "prompt": "Left arm picks up green billiard balls on the table.",
        "robot_type": "G2_omnipicker",
        "task_name": task_name,
        "episode_idx": 0,
        "episode_done": False,
    }


def test_if_task_registry_and_309_disjoint_splits():
    assert len(P.MANIP_TASKS) == 10
    assert len(P.IF_TASKS) == 10
    assert len(P.TASKS) == 20
    assert len(P.SUB_TO_TASK) == 20
    assert set(P.IF_TASKS) == set(EXPECTED_IF_SPECS)

    total_instances = 0
    total_train = 0
    total_val = 0
    total_test = 0
    eval_task_counts = {"table_task_0_g2_op": 0, "table_task_1_g2_op": 0}

    for task, (eval_task, sub_task, dataset, n_inst) in EXPECTED_IF_SPECS.items():
        meta = P.TASKS[task]
        assert meta["category"] == "if"
        assert meta["eval_task"] == eval_task
        assert meta["sub_task"] == sub_task
        assert meta["dataset"] == dataset
        assert meta["num_instances"] == n_inst
        assert meta["step_limit"] == 1200
        assert "problems_step_out" not in meta
        assert "instructions_step_out" not in meta
        eval_task_counts[eval_task] += 1

        tr = set(P.allowed_instances(task, "train"))
        va = set(P.allowed_instances(task, "val"))
        te = set(P.allowed_instances(task, "test"))
        assert tr.isdisjoint(va)
        assert tr.isdisjoint(te)
        assert va.isdisjoint(te)
        assert tr | va | te == set(range(n_inst))

        total_instances += n_inst
        total_train += len(tr)
        total_val += len(va)
        total_test += len(te)

    assert eval_task_counts == {"table_task_0_g2_op": 7, "table_task_1_g2_op": 3}
    assert total_instances == 309
    assert (total_train, total_val, total_test) == (75, 75, 159)


def test_if_stratified_eval_instances_and_resolve_task():
    assert set(P.IF_STRATIFIED_EVAL_INSTANCES) == {"train", "test"}
    for split in ("train", "test"):
        mapping = P.IF_STRATIFIED_EVAL_INSTANCES[split]
        assert set(mapping) == set(P.IF_TASKS)
        total_eps = 0
        for task, pair in mapping.items():
            assert len(pair) == 2
            assert pair[0] != pair[1]
            n_inst = P.TASKS[task]["num_instances"]
            # First-half and second-half stratification
            assert 0 <= pair[0] < (n_inst // 2)
            assert (n_inst // 2) <= pair[1] < n_inst
            for iid in pair:
                P.assert_split_allowed(split, task, iid)
            total_eps += len(pair)
        assert total_eps == 20

    for task in P.IF_TASKS:
        sub = P.TASKS[task]["sub_task"]
        assert P.resolve_task(task)[0] == task
        assert P.resolve_task(sub)[0] == task
        assert is_probe_payload({"task_name": task}) is False
        assert is_probe_payload({"task_name": sub}) is False

    assert is_probe_payload({"task_name": "pick_object_absolute_position"}) is True


def test_if_split_guardrail_blocks_test_instances_and_bools(tmp_path):
    for task in P.IF_TASKS:
        for test_iid in P.allowed_instances(task, "test"):
            for dev_split in ("train", "val"):
                with pytest.raises(RuntimeError, match="SPLIT GUARD VIOLATION"):
                    P.assert_split_allowed(dev_split, task, test_iid)
            P.assert_split_allowed("test", task, test_iid)

        with pytest.raises(ValueError, match="out of range"):
            P.instance_split(task, P.TASKS[task]["num_instances"])
        with pytest.raises(ValueError, match="not bool"):
            P.instance_split(task, True)
        with pytest.raises(ValueError, match="not bool"):
            P.assert_split_allowed("train", task, False)

    # Server-level split guardrail also rejects test instance under train split
    srv = GenieSimServer(cfg={}, result_dir=tmp_path, split="train", instance_ids=[6], seed=100)
    with pytest.raises(RuntimeError, match="SPLIT GUARD VIOLATION"):
        srv.resolve_instance_id("g2op_if_pick_billiards_color", {}, 0)


def test_if_task_card_is_observable_only_and_manip_card_preserved(tmp_path):
    # IF session card must omit problems.json / instructions.json / StepOut privileged metadata
    if_params = _make_fake_if_params("pick_billiards_color")
    if_bridge = S.GenieSimBridge(if_params, poll_s=2.0)
    if_info = {
        "task_name": "g2op_if_pick_billiards_color",
        "sub_task_name": "pick_billiards_color",
        "scene_instance_id": 0,
        "eval_seed": 100,
        "split": "train",
    }
    if_sess = S.GenieSimSession(if_bridge, if_info)
    rec_if = Records(tmp_path / "if_ep", if_info, name=if_sess.record_name())
    settings = Settings(skills=False, sam3_url="")
    if_sess.open(settings, rec_if, lambda _k, _i: None)
    if_card_text, if_used = if_sess.card(settings)
    if_sess.close()
    rec_if.close()

    assert "# Task card" in if_card_text
    assert "Step budget: up to 1200 steps at 30 Hz (40 s simulated time)." in if_card_text
    for forbidden in ("problems.json", "instructions.json", "StepOut"):
        assert forbidden not in if_card_text
    assert if_used == {
        "task": "g2op_if_pick_billiards_color",
        "sub_task": "pick_billiards_color",
        "scene_instance_id": 0,
        "split": "train",
        "skill": False,
    }

    # Manipulation session card keeps exact StepOut line format
    manip_params = _make_fake_if_params("place_block_into_box")
    manip_bridge = S.GenieSimBridge(manip_params, poll_s=2.0)
    manip_info = {
        "task_name": "g2op_manip_place_block_into_box",
        "sub_task_name": "place_block_into_box",
        "scene_instance_id": 0,
        "eval_seed": 100,
        "split": "train",
    }
    manip_sess = S.GenieSimSession(manip_bridge, manip_info)
    rec_manip = Records(tmp_path / "manip_ep", manip_info, name=manip_sess.record_name())
    manip_sess.open(settings, rec_manip, lambda _k, _i: None)
    manip_card_text, _ = manip_sess.card(settings)
    manip_sess.close()
    rec_manip.close()
    assert "problems.json [200 / 200 / 400], instructions.json [400 / 400]" in manip_card_text


def test_skill_loader_fails_closed_on_missing_or_mismatched_manifest(monkeypatch, tmp_path):
    monkeypatch.setattr(S, "SKILLS", tmp_path)
    skill_file = tmp_path / "pick_billiards_color.md"
    skill_bytes = b"# pick_billiards_color\n\n## Judging\nObservable completion.\n"
    skill_file.write_bytes(skill_bytes)
    actual_sha = hashlib.sha256(skill_bytes).hexdigest()

    # 1. Manifest exists, but file is missing from manifest["files"] -> expected is None -> RuntimeError (NOT TypeError!)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"files": {"other.md": "0" * 64}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="MISSING"):
        S.skill("g2op_if_pick_billiards_color")

    # 2. Manifest exists, SHA-256 mismatch -> RuntimeError
    manifest_path.write_text(json.dumps({"files": {"pick_billiards_color.md": "f" * 64}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="does not match"):
        S.skill("pick_billiards_color")

    # 3. Manifest exists, exact SHA-256 match -> returns stripped skill text
    manifest_path.write_text(json.dumps({"files": {"pick_billiards_color.md": actual_sha}}), encoding="utf-8")
    loaded = S.skill("g2op_if_pick_billiards_color")
    assert loaded == skill_bytes.decode("utf-8").strip()

    # 4. When settings.skills=False, card() does not invoke skill() even if manifest were missing the entry
    manifest_path.write_text(json.dumps({"files": {}}), encoding="utf-8")
    params = _make_fake_if_params("pick_billiards_color")
    bridge = S.GenieSimBridge(params, poll_s=2.0)
    ep_info = {
        "task_name": "g2op_if_pick_billiards_color",
        "sub_task_name": "pick_billiards_color",
        "scene_instance_id": 0,
        "eval_seed": 100,
        "split": "train",
    }
    sess = S.GenieSimSession(bridge, ep_info)
    rec = Records(tmp_path / "ep_noskills", ep_info, name=sess.record_name())
    settings_off = Settings(skills=False, sam3_url="")
    sess.open(settings_off, rec, lambda _k, _i: None)
    _, used = sess.card(settings_off)
    sess.close()
    rec.close()
    assert used["skill"] is False


def test_verdict_merger_runner_safety_and_demo_sanitization(tmp_path):
    from scripts.run_geniesim_if_eval import main as run_if_main, sync_evaluate_ret_into_result
    from scripts.stage_if_demos import _assert_no_forbidden_keys

    # 1. Verdict sync handles duplicate stage names and e2e >= 0.99 threshold
    eval_ret = tmp_path / "evaluate_ret_00.json"
    res_json = tmp_path / "result.json"
    eval_ret.write_text(
        json.dumps(
            {
                "details": [
                    {
                        "duration": 182.5,
                        "result": {
                            "code": 0,
                            "msg": "",
                            "scores": {
                                "E2E": 1,
                                "STEPS": [
                                    {"step": 0, "name": "Follow", "score": 1.0},
                                    {"step": 1, "name": "PickUpOnGripper", "score": 1.0},
                                    {"step": 2, "name": "Follow", "score": 0.0},
                                ],
                            },
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    res_json.write_text(
        json.dumps({"success": False, "progress": None, "verdict": {"success": None}}),
        encoding="utf-8",
    )
    synced = sync_evaluate_ret_into_result(eval_ret, res_json)
    assert synced["success"] is True
    assert synced["progress"] == pytest.approx(0.6667, abs=1e-4)
    assert synced["verdict"]["step_scores"] == {"Follow": 1.0, "PickUpOnGripper": 1.0, "2:Follow": 0.0}
    assert synced["verdict"]["duration"] == pytest.approx(182.5)

    # 2. Runner refuses --split test without --allow-test
    with pytest.raises(RuntimeError, match="SAFETY BLOCK"):
        run_if_main(["--split", "test", "--skills", "false", "--results", str(tmp_path / "forbidden_test")])

    # 3. Demo sanitizer blocks raw world XYZ keys and allows observable scalar/angle keys
    _assert_no_forbidden_keys({"left_angles_deg": [72.0, -48.0, 177.0], "left_lift_dz_m": 0.21})
    for bad_key in ("wrist_xyz", "tcp_xyz", "left_grasp_tcp", "right_z_range"):
        with pytest.raises(RuntimeError, match="Forbidden world-coordinate key"):
            _assert_no_forbidden_keys({"events": [{bad_key: [0.5, 0.2, 0.8]}]})
