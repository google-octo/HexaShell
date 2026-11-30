"""Unit tests for the AgiBot G2 (G2_omnipicker) GenieSim 3.5 / 3.6 benchmark adapter."""

from __future__ import annotations

import json
import math

import cv2
import msgpack
import numpy as np
import pytest

import fakes
from hexashell.benches.geniesim import protocol as P
from hexashell.benches.geniesim.host import GenieSimHost
from hexashell.benches.geniesim.rig import (
    G2Kinematics,
    from_hexashell_opening,
    tcp_from_wrist,
    to_hexashell_opening,
    wrist_from_tcp,
)
from hexashell.benches.geniesim.server import GenieSimServer, pack_msgpack, unpack_msgpack
from hexashell.benches.geniesim.session import GenieSimBridge, GenieSimSession, hold_still_reply
from hexashell.runtime import card, episode

DEFAULT_ARM_JOINTS = [
    0.739033, -0.717023, -1.524419, -1.537612, 0.27811, -0.925845, -0.839257,
    -0.739033, -0.717023, 1.524419, -1.537612, -0.27811, -0.925845, 0.839257,
]
DEFAULT_WAIST_JOINTS = [-0.83423, 1.2172, 0.10025, 0.0, 0.0]


def _make_fake_params(
    *,
    task_name: str = "place_block_into_box",
    episode_idx: int = 0,
    arm_joints: list[float] | None = None,
    waist_joints: list[float] | None = None,
    grippers: list[float] | None = None,
    episode_done: bool = False,
) -> dict:
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    rgb[40:80, 60:100] = (220, 200, 30)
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
            "arm_joint_states": list(arm_joints or DEFAULT_ARM_JOINTS),
            "waist_joint_states": list(waist_joints or DEFAULT_WAIST_JOINTS),
            "gripper_states": list(grippers or [-0.785, -0.785]),
        },
        "prompt": "The left arm picks up the yellow circular block from the table.",
        "robot_type": "G2_omnipicker",
        "task_name": task_name,
        "episode_idx": episode_idx,
        "episode_done": episode_done,
    }


def test_g2_fk_ik_and_gripper_roundtrip():
    kin = G2Kinematics()
    left = kin.tcp_state("left", DEFAULT_ARM_JOINTS, DEFAULT_WAIST_JOINTS)
    right = kin.tcp_state("right", DEFAULT_ARM_JOINTS, DEFAULT_WAIST_JOINTS)
    # Left and right arms should be symmetric across y=0 at default states
    assert left["tcp_xyz"][0] == pytest.approx(right["tcp_xyz"][0], abs=1e-3)
    assert left["tcp_xyz"][1] == pytest.approx(-right["tcp_xyz"][1], abs=1e-3)
    assert left["tcp_xyz"][2] == pytest.approx(right["tcp_xyz"][2], abs=1e-3)

    # TCP <-> wrist roundtrip
    target_xyz = np.array([0.62, 0.22, 0.92])
    w_mat, w_xyzquat = wrist_from_tcp(target_xyz, 90.0, 0.0, 0.0)
    rec_xyz, rec_angles, _ = tcp_from_wrist(w_mat)
    assert np.allclose(rec_xyz, target_xyz, atol=1e-6)
    assert np.allclose(rec_angles, (90.0, 0.0, 0.0), atol=1e-4)
    assert len(w_xyzquat) == 7

    # 7-DoF IK solves reachable target accurately
    ok, sol, pos_err, rot_err, reason = kin.solve_ik("left", w_mat, DEFAULT_ARM_JOINTS, DEFAULT_WAIST_JOINTS)
    assert ok and reason == "" and pos_err <= 0.005 and rot_err <= 1.5
    fk_check = kin.tcp_state("left", sol, DEFAULT_WAIST_JOINTS)
    assert np.allclose(fk_check["tcp_xyz"], target_xyz, atol=0.005)

    # Gripper conversion
    assert to_hexashell_opening(-0.785) == pytest.approx(1.0)
    assert to_hexashell_opening(0.0) == pytest.approx(0.0)
    assert from_hexashell_opening(1.0) == pytest.approx(-0.785)
    assert from_hexashell_opening(0.0) == pytest.approx(0.0)


def test_split_guardrail_blocks_test_instances_in_train_and_val():
    # Train instances for 20-instance task: 0, 1, 2, 10, 11
    for iid in (0, 1, 2, 10, 11):
        P.assert_split_allowed("train", "place_block_into_box", iid)
    # Test instance 5 must fail under train and val
    for split in ("train", "val"):
        with pytest.raises(RuntimeError, match="SPLIT GUARD VIOLATION"):
            P.assert_split_allowed(split, "place_block_into_box", 5)
        with pytest.raises(RuntimeError, match="SPLIT GUARD VIOLATION"):
            P.assert_split_allowed(split, "clean_the_desktop", 7)
    # Test instance 5 is allowed under test split
    P.assert_split_allowed("test", "place_block_into_box", 5)


def test_corobot_probe_and_msgpack_serialization(tmp_path):
    srv = GenieSimServer(cfg={}, result_dir=tmp_path, split="train")
    probe_params = _make_fake_params(task_name="pick_object_absolute_position")
    reply = srv.handle_infer({"method": "infer", "params": probe_params})
    packed = pack_msgpack(reply)
    # Must unpack with plain msgpack.unpackb(raw=False) as CoRobotPolicy.infer does
    unpacked = msgpack.unpackb(packed, raw=False)
    inner = unpacked["result"]
    assert inner["need_depth"] is True
    assert inner["left_arm"]["kind"] == "JOINT_ABS"
    assert len(inner["left_arm"]["values"]) == 5
    assert len(inner["left_arm"]["values"][0]) == 7
    assert len(inner["left_effector"]) == 5


def test_geniesim_scripted_episode(monkeypatch, tmp_path):
    class _Gateway(fakes.ScriptedGateway):
        pass

    _Gateway.script = [
        [
            fakes.python_call(
                "print(robot.task)\n"
                "st = robot.state()\n"
                "print(st)\n"
                "robot.look('all', tile=True)\n"
                "m_dry = robot.goto('left', by=(0.0, 0.0, 0.04), dry_run=True)\n"
                "assert m_dry.reached and not m_dry.moved\n"
                "m = robot.goto('left', by=(0.0, 0.0, 0.04))\n"
                "print(m)\n"
                "assert m.ok\n"
                "g = robot.gripper('left', 'close')\n"
                "print(g)\n"
                "w = robot.waist(yaw_deg=5.0)\n"
                "print(w)\n"
                "assert w.ok\n"
                "h = robot.home('left')\n"
                "print(h)\n"
            )
        ],
        [fakes.finish_call("keep_partial", "Completed smoke test motions.")],
    ]
    _Gateway.seen = []
    monkeypatch.setattr(episode, "Gateway", _Gateway)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")

    first_params = _make_fake_params(task_name="place_block_into_box", episode_idx=0)
    bridge = GenieSimBridge(first_params, poll_s=5.0)
    info = {
        "task_name": "g2op_manip_place_block_into_box",
        "sub_task_name": "place_block_into_box",
        "scene_instance_id": 0,
        "episode_idx": 0,
        "eval_seed": 100,
        "split": "train",
    }

    # Simulate CoRobotPolicy stepping on a background thread whenever bridge emits a chunk
    import threading

    cur_params = dict(first_params)

    def sim_driver():
        while not bridge.over:
            reply = bridge.next_reply(cur_params)
            inner = reply["result"]
            if inner.get("episode_done"):
                break
            left_v = inner["left_arm"]["values"][-1]
            right_v = inner["right_arm"]["values"][-1]
            if inner["left_arm"]["kind"] == "JOINT_ABS":
                cur_params["states"]["arm_joint_states"] = list(left_v) + list(right_v)
            if "waist" in inner:
                cur_params["states"]["waist_joint_states"] = list(inner["waist"]["values"][-1])
            cur_params["states"]["gripper_states"] = [
                inner["left_effector"][-1][0],
                inner["right_effector"][-1][0],
            ]
            bridge.offer_obs(cur_params)

    driver_thread = threading.Thread(target=sim_driver, daemon=True)
    driver_thread.start()

    sess = GenieSimSession(bridge, info)
    ep = episode.Episode(sess, episode.Settings(max_turns=5, budget_s=120), tmp_path)
    ep.run()
    driver_thread.join(timeout=5.0)

    res = json.loads((ep.rec.dir / "result.json").read_text())
    assert res["bench"] == "geniesim"
    assert res["sub_task_name"] == "place_block_into_box"
    assert res["scene_instance_id"] == 0
    assert res["split"] == "train"
    assert res["end"] == "finish"
    assert res["errors"] == []
    assert res["step"] > 0
    assert card.system_prompt("geniesim").startswith("# 1. Your job and the rules")
