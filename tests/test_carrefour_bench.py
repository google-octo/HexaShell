"""Hermetic + MuJoCo EGL unit and integration tests for the Dual-Mode Carrefour VLA benchmark package."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import fakes
from hexashell.benches import pose as B
from hexashell.benches import run as bench_run
from hexashell.benches.carrefour import protocol as P
from hexashell.benches.carrefour import rig as R_MOD
from hexashell.benches.carrefour import session as S_MOD
from hexashell.benches.carrefour import vla_service as V_MOD
from hexashell.benches.carrefour.host import CarrefourHost
from hexashell.kernel.host import Kernel
from hexashell.runtime import card as card_mod
from hexashell.runtime import episode as ep_mod
from scripts import audit_carrefour_skills as audit_mod
from scripts import lint_skills as lint_mod
from scripts import render_carrefour_videos as video_mod


class _FakeCarrefourSimBackend:
    """In-memory stand-in for `CarrefourSession` RPC calls so sandboxed `Kernel` tests run hermetically."""

    def __init__(self, task: str = "full_5sku_multiorder_mission", seed: int = 100) -> None:
        self.task, self.task_meta = P.resolve_task(task)
        self.seed = seed
        self.split = "train"
        self.instruction = self.task_meta["instruction"]
        self.rig = R_MOD.CarrefourG2Rig(prefer_mujoco=False)
        self.rig.set_planar_base(*self.task_meta["start_pose"])
        self.rig.set_head_gaze(*self.task_meta["start_gaze"])
        self.steps = 0
        self.horizon = int(self.task_meta["step_limit"])
        self.over = False
        self.visited_aisles: list[str] = ["Aisle_10"]
        self.holding = {"left": False, "right": False}

    def over_text(self) -> str:
        return "The episode is over."

    def make_obs(self) -> dict[str, Any]:
        rgb = np.full((112, 112, 3), 60, dtype=np.uint8)
        # Stamp emerald affordance reticle [0, 230, 118] at (56, 56)
        rgb[52:60, 52:60] = np.array([0, 230, 118], dtype=np.uint8)
        depth = np.full((112, 112), 0.72, dtype=np.float32)
        rmask = np.zeros((112, 112), dtype=bool)
        cams = {}
        for cname in P.CAMERAS:
            cam_obj = self.rig.camera_in_base(cname, width=112, height=112)
            cams[cname] = {
                "rgb": rgb.copy(),
                "depth": depth.copy(),
                "robot_mask": rmask.copy(),
                "camera": {
                    "pose": cam_obj.pose.tolist(),
                    "focal": float(cam_obj.fx),
                    "width": 112,
                    "height": 112,
                },
            }
        cams["overview"] = {"rgb": np.full((112, 200, 3), 40, dtype=np.uint8)}
        arms = {}
        q = self.rig.get_proprio_20d()
        for arm in P.ARMS:
            xyz, ang, _ = self.rig.arm_tcp_base(arm)
            g_idx = 15 if arm == "right" else 7
            arms[arm] = {
                "at": xyz.tolist(),
                "angles": list(ang),
                "raw_grip_q": float(q[g_idx]),
                "opening": R_MOD.opening_from_swiftpicker(float(q[g_idx])),
                "gap_m": R_MOD.gap_m_from_swiftpicker(float(q[g_idx])),
                "holding": self.holding[arm],
                "clamp_force_n": 10.6 if self.holding[arm] else 0.0,
                "joints": (q[8:15] if arm == "right" else q[0:7]).tolist(),
            }
        return {
            "step": self.steps,
            "horizon": self.horizon,
            "q_20d": q.tolist(),
            "base_pose": list(self.rig.get_planar_base()),
            "head_gaze": list(self.rig.get_head_gaze()),
            "arms": arms,
            "cams": cams,
        }

    def call(self, op: str, **kwargs: Any) -> dict[str, Any]:
        if op == "observe":
            return {"obs": self.make_obs()}
        if op == "step_chunk":
            arr = np.asarray(kwargs["q_rows"], dtype=np.float32)
            self.rig.set_proprio_20d(arr[-1])
            self.steps += len(arr)
            if float(arr[-1][15]) <= -0.30:
                self.holding["right"] = True
            elif float(arr[-1][15]) > -0.15:
                self.holding["right"] = False
            return {
                "obs": self.make_obs(),
                "chunk_info": {"steps_taken": len(arr), "chunk_collisions": 0, "placed_bags": {"SKU_CEREAL_CHOCO_750G": "Bag 1"}},
            }
        if op == "tool_action":
            act = kwargs["action"]
            if act == "mission_info":
                items = [
                    {
                        "sku_id": k,
                        "label_title": P.ORDER_CATALOG[k]["label_title"],
                        "aisle": P.ORDER_CATALOG[k]["aisle"],
                        "tier": P.ORDER_CATALOG[k]["tier"],
                        "waypoint_id": P.ORDER_CATALOG[k]["waypoint_id"],
                        "bag": self.task_meta["target_bags"].get(k),
                        "substitute_sku": P.ORDER_CATALOG[k]["substitute_sku"],
                    }
                    for k in self.task_meta["target_skus"]
                ]
                return {"obs": self.make_obs(), "result": {"mission_id": kwargs["mission_id"], "items": items, "visited_aisles": list(self.visited_aisles)}}
            if act == "navigate":
                wp = str(kwargs.get("waypoint_id") or "Aisle_10:Bay_1")
                aisle = wp.split(":")[0]
                if self.visited_aisles and aisle != self.visited_aisles[-1] and aisle in self.visited_aisles:
                    raise ValueError(f"Non-monotonic aisle revisit detected on {aisle}")
                self.visited_aisles.append(aisle)
                if wp in P.WAYPOINTS:
                    self.rig.set_planar_base(*P.WAYPOINTS[wp])
                self.steps += 5
                return {"obs": self.make_obs(), "result": {"ok": True, "waypoint_id": wp, "aisle": aisle, "visited_aisles": list(self.visited_aisles)}}
            if act == "local_search":
                rad = float(kwargs["radius_m"])
                direction = str(kwargs["direction"])
                if direction not in ("left", "right") or rad <= 0.0 or abs(rad) > 0.30 + 1e-6:
                    raise ValueError("search_radius_m must be <= 0.30")
                bx, by, bw = self.rig.get_planar_base()
                sgn = 1.0 if direction == "left" else -1.0
                self.rig.set_planar_base(bx - math.sin(bw) * sgn * rad, by + math.cos(bw) * sgn * rad, bw)
                self.steps += 4
                return {"obs": self.make_obs(), "result": {"ok": True, "direction": direction, "nudged_m": rad}}
            if act == "gaze":
                self.rig.set_head_gaze(float(kwargs["yaw_rad"]), float(kwargs["pitch_rad"]))
                self.steps += 2
                return {"obs": self.make_obs(), "result": {"ok": True, "yaw_deg": math.degrees(float(kwargs["yaw_rad"])), "pitch_deg": math.degrees(float(kwargs["pitch_rad"]))}}
            if act == "orient_scan":
                self.steps += 6
                return {"obs": self.make_obs(), "result": {"ok": True, "holding": True, "sku_id": "SKU_CEREAL_CHOCO_750G", "ean": "3245412567812", "observed_weight_g": 751.0, "expected_weight_g": 750.0, "expiry_valid": True}}
            if act == "check_compliance":
                self.steps += 1
                return {"obs": self.make_obs(), "result": {"ok": True, "compliant": True, "weight_ok": True, "expiry_valid": True}}
            if act == "recover_oos":
                self.steps += 1
                return {"obs": self.make_obs(), "result": {"ok": True, "substitute_sku": "SKU_POWDERED_SUGAR_500G", "escalate_to_human": bool(kwargs.get("escalate_to_human", True)), "substitute_waypoint_id": "Aisle_11:Bay_5_Sub"}}
            if act == "reject_distractor":
                self.steps += 1
                return {"obs": self.make_obs(), "result": {"ok": True, "distractor_rejected": True, "ocr_text": kwargs.get("ocr_text", "")}}
        raise AssertionError(f"Unexpected fake op {op!r}")


def test_carrefour_protocol_splits_and_run_cli_registration():
    assert "carrefour" in bench_run.BENCHES
    assert len(P.TASKS) == 6
    union_abilities = set()
    for tname, meta in P.TASKS.items():
        canon, resolved = P.resolve_task(tname)
        assert canon == tname and resolved["step_limit"] >= 300
        union_abilities.update(meta["abilities"])
    assert union_abilities == {"A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"}

    assert set(P.SPLIT_SEEDS["train"]).isdisjoint(P.SPLIT_SEEDS["val"])
    assert set(P.SPLIT_SEEDS["train"]).isdisjoint(P.SPLIT_SEEDS["test"])
    assert set(P.SPLIT_SEEDS["val"]).isdisjoint(P.SPLIT_SEEDS["test"])
    assert P.SPLIT_SEEDS["test"] == (0, 1, 2)

    P.assert_split_allowed("train", 100)
    P.assert_split_allowed("val", 200)
    P.assert_split_allowed("test", 0)
    for held_out in (0, 1, 2):
        with pytest.raises(RuntimeError, match="SPLIT GUARD VIOLATION"):
            P.assert_split_allowed("train", held_out)
        with pytest.raises(RuntimeError, match="SPLIT GUARD VIOLATION"):
            P.assert_split_allowed("val", held_out)
    with pytest.raises(ValueError):
        P.assert_split_allowed("train", True)  # type: ignore[arg-type]

    defs = bench_run.bench_defaults("carrefour", "tier3_nominal_pick_scan_bag")
    assert defs == {"max_turns": 16, "budget_s": 900.0, "ladder": False}
    sess = bench_run.make_session(
        "carrefour",
        "tier3_nominal_pick_scan_bag",
        100,
        python="/usr/bin/python3",
        env_file=None,
        egl="3",
        split="train",
    )
    assert sess.bench == "carrefour" and sess.seed == 100 and sess.split == "train"
    with pytest.raises(RuntimeError, match="SPLIT GUARD VIOLATION"):
        bench_run.make_session(
            "carrefour",
            "tier3_nominal_pick_scan_bag",
            0,
            python="/usr/bin/python3",
            env_file=None,
            egl="3",
            split="train",
        )


def test_swiftpicker_jaw_sign_tool_axes_and_emerald_reticle():
    assert R_MOD.swiftpicker_from_opening(1.0) == pytest.approx(0.0)
    assert R_MOD.swiftpicker_from_opening(0.0, gentle_clamp=True) == pytest.approx(-0.42)
    assert R_MOD.swiftpicker_from_opening(0.0, gentle_clamp=False) == pytest.approx(-0.91)
    assert R_MOD.swiftpicker_from_opening(0.54, gentle_clamp=True) == pytest.approx(-0.4186, abs=1e-3)

    assert R_MOD.opening_from_swiftpicker(0.0) == pytest.approx(1.0)
    assert R_MOD.opening_from_swiftpicker(-0.91) == pytest.approx(0.0)
    assert R_MOD.estimate_clamp_force_n(-0.42, holding=True) <= 12.0
    assert R_MOD.estimate_clamp_force_n(-0.91, holding=True) > 12.0

    assert np.linalg.det(R_MOD.SITE_TO_TOOL) == pytest.approx(1.0)
    site_eye = np.eye(4, dtype=float)
    site_eye[:3, :3] = B.rotation_of(0.0, 0.0, 0.0) @ R_MOD.TOOL_TO_SITE
    _, shown, _ = R_MOD.tcp_from_site_base(site_eye)
    assert shown == pytest.approx((0.0, 0.0, 0.0), abs=1e-2)

    img = np.zeros((448, 448, 3), dtype=np.uint8)
    assert R_MOD.detect_emerald_reticle_uv(img) is None
    img[220:229, 130:139] = np.array([0, 230, 118], dtype=np.uint8)
    uv = R_MOD.detect_emerald_reticle_uv(img)
    assert uv is not None
    assert uv[0] == pytest.approx(134.0 / 447.0, abs=0.01)
    assert uv[1] == pytest.approx(224.0 / 447.0, abs=0.01)


def test_prompts_and_fail_closed_skill_manifest(monkeypatch, tmp_path: Path):
    sys_prompt = card_mod.system_prompt("carrefour")
    assert "SwiftPicker" in sys_prompt
    assert "base_link" in sys_prompt
    assert "robot.reject_distractor" in sys_prompt

    monkeypatch.setattr(S_MOD, "SKILLS", tmp_path)
    # 1) Missing manifest.json -> fail closed
    with pytest.raises(RuntimeError, match="Missing required Carrefour skill manifest"):
        S_MOD.skill("tier3_nominal_pick_scan_bag")

    # 2) Malformed JSON -> fail closed
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text("{bad json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Invalid JSON"):
        S_MOD.skill("tier3_nominal_pick_scan_bag")

    # 3) Missing skill file -> fail closed
    manifest_p.write_text(json.dumps({"files": {}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Missing required skill file"):
        S_MOD.skill("tier3_nominal_pick_scan_bag")

    # 4) SHA-256 mismatch -> fail closed
    md_p = tmp_path / "tier3_nominal_pick_scan_bag.md"
    md_p.write_text("# tier3_nominal_pick_scan_bag\n", encoding="utf-8")
    manifest_p.write_text(
        json.dumps({"files": {"tier3_nominal_pick_scan_bag.md": "0" * 64}}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="does not match"):
        S_MOD.skill("tier3_nominal_pick_scan_bag")

    # 5) Valid SHA-256 -> loads cleanly
    good_sha = hashlib.sha256(md_p.read_bytes()).hexdigest()
    manifest_p.write_text(
        json.dumps({"files": {"tier3_nominal_pick_scan_bag.md": good_sha}}),
        encoding="utf-8",
    )
    assert S_MOD.skill("tier3_nominal_pick_scan_bag") == "# tier3_nominal_pick_scan_bag"


def test_sandbox_worker_all_robot_primitives_and_host_unpickler(tmp_path: Path):
    backend = _FakeCarrefourSimBackend("full_5sku_multiorder_mission", seed=100)
    attached: list[tuple[str, tuple[int, ...], str]] = []
    host = CarrefourHost(
        backend,
        backend.make_obs(),
        mode="sim",
        scene=None,
        attach=lambda k, im, cap: attached.append((k, im.shape, cap)),
        rig=backend.rig,
    )
    card_txt, _ = S_MOD._build_task_card(
        task=backend.task,
        split="train",
        seed=100,
        instruction=backend.instruction,
        step_limit=backend.horizon,
        host=host,
        first_pics=host.pictures(),
        settings=ep_mod.Settings(skills=False),
    )
    assert "pos_xyz" not in card_txt and "0.76" not in card_txt

    kernel = Kernel(tmp_path / "ws1", host.dispatch, proxy="hexashell.benches.carrefour.proxy")
    kernel.start()
    try:
        code = """
t = robot.task
s = robot.state()
mi = robot.mission_info()
assert 'pos_xyz' not in str(mi)
ret = robot.reticle('head')
assert ret['found'] is True
p1 = robot.look('head', crop='shelf_center')
p2 = robot.look('head', zoom=True)
p_ov = robot.look('overview')
ms0 = robot.find()
ms1 = robot.find('carton')
item = robot.measure(ms0)
px = robot.to_pixel(item)
sp = robot.to_world('head', px)
rc = robot.check_reachability(item.center, 'right')
g_open = robot.gripper('right', 'open')
mv = robot.goto('right', (0.58, -0.15, 0.62), pitch=-4, dry_run=False)
g_cl = robot.gripper('right', 0.54, gentle=True)
sq = robot.squat(depth='deep')
gz = robot.gaze(pitch_deg=24.0)
ws = robot.waist(yaw_deg=5.0)
ls = robot.local_search('left', 0.18)
sc = robot.orient_scan('right')
cc = robot.check_compliance('SKU_CEREAL_CHOCO_750G', observed_weight_g=751.0, expected_weight_g=750.0)
pb = robot.place_bag('Bag 1')
ro = robot.recover_oos('OUT_OF_STOCK_EMPTY_FACING', 'SKU_POWDERED_SUGAR_500G', True)
rd = robot.reject_distractor(ocr_text='FARINE DE BLE')
hm = robot.home('both')
wt = robot.wait(3)
print('ALL_OK', g_cl.holding, pb['container_id'], rd['distractor_rejected'])
"""
        res = kernel.run(code)
        assert res.error is None, res.error
        assert "ALL_OK True Bag 1 True" in res.output
        assert len(attached) >= 2
    finally:
        kernel.close()


def test_monotonic_aisle_and_local_search_radius_contracts(tmp_path: Path):
    backend = _FakeCarrefourSimBackend("full_5sku_multiorder_mission", seed=100)
    host = CarrefourHost(backend, backend.make_obs(), mode="sim", scene=None, rig=backend.rig)
    kernel = Kernel(tmp_path / "ws2", host.dispatch, proxy="hexashell.benches.carrefour.proxy")
    kernel.start()
    try:
        # Radius > 0.30 m raises ValueError inside cell
        r1 = kernel.run("robot.local_search('left', 0.35)")
        assert r1.error is not None and "ValueError" in r1.error

        # Monotonic Aisle_10 -> Aisle_11 succeeds, revisiting Aisle_10 raises ValueError
        r2 = kernel.run("robot.navigate('Aisle_11:Bay_3')")
        assert r2.error is None, r2.error
        cam_a11 = host.camera("head")
        assert cam_a11.position[0] == pytest.approx(host.rig.camera_in_base("head").pose[0, 3], abs=1e-3)

        r3 = kernel.run("robot.navigate('Aisle_10:Bay_1')")
        assert r3.error is not None and "Non-monotonic" in r3.error
    finally:
        kernel.close()


def test_mode_b_vla_service_health_multichunk_act_and_test_guard(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-dummy-key")
    monkeypatch.setattr(ep_mod, "Gateway", fakes.ScriptedGateway)

    fakes.ScriptedGateway.script = [
        [
            fakes.python_call(
                "robot.gripper('right', 'open')\n"
                "robot.goto('right', (0.60, -0.15, 0.88), pitch=5)\n"
                "robot.gripper('right', 0.54, gentle=True)\n"
                "robot.goto('right', (0.48, -0.15, 0.92), pitch=5)\n"
            )
        ]
    ]

    # Reject --split test without --allow-test
    with pytest.raises(RuntimeError, match="SAFETY BLOCK"):
        V_MOD.HexaShellCarrefourPolicy(
            settings=ep_mod.Settings(sam3_url="", max_turns=2),
            split="test",
            allow_test=False,
            results_dir=tmp_path / "blocked",
        )

    pol = V_MOD.HexaShellCarrefourPolicy(
        settings=ep_mod.Settings(sam3_url="", max_turns=2, skills=False),
        backend_name="hexashell_test_unit",
        split="train",
        allow_test=False,
        results_dir=tmp_path / "act_eps",
        chunk_timeout_s=30.0,
    )
    try:
        h = pol.health_dict()
        assert h["status"] == "ok" and h["chunk_shape"] == [30, 20] and h["split"] == "train"

        dummy_img = np.zeros((64, 64, 3), dtype=np.uint8).tolist()
        state20 = R_MOD.DEFAULT_READY_Q20.tolist()

        # Held-out seed=0 in episode_id must be blocked in train mode
        with pytest.raises(RuntimeError, match="SAFETY BLOCK"):
            pol.step_or_plan_chunk(
                {
                    "instruction": "grasp SKU_CEREAL_CHOCO_750G from the shelf",
                    "top": dummy_img,
                    "left": dummy_img,
                    "right": dummy_img,
                    "state": state20,
                    "episode_id": "config_d_s0",
                    "phase": "pick:SKU_CEREAL_CHOCO_750G",
                }
            )

        c1 = pol.step_or_plan_chunk(
            {
                "instruction": "grasp SKU_CEREAL_CHOCO_750G from the shelf",
                "top": dummy_img,
                "left": dummy_img,
                "right": dummy_img,
                "state": state20,
                "episode_id": "config_d_s100",
                "phase": "pick:SKU_CEREAL_CHOCO_750G",
            }
        )
        c2 = pol.step_or_plan_chunk(
            {
                "instruction": "grasp SKU_CEREAL_CHOCO_750G from the shelf",
                "top": dummy_img,
                "left": dummy_img,
                "right": dummy_img,
                "state": c1[-1].tolist(),
                "episode_id": "config_d_s100",
                "phase": "pick:SKU_CEREAL_CHOCO_750G",
            }
        )
        assert c1.shape == (30, 20) and np.all(np.isfinite(c1))
        assert c2.shape == (30, 20) and np.all(np.isfinite(c2))
    finally:
        pol.close_all()

    rjs = list((tmp_path / "act_eps").rglob("result.json"))
    assert len(rjs) == 1
    rdata = json.loads(rjs[0].read_text(encoding="utf-8"))
    assert rdata["seed"] == 100 and rdata["split"] == "train"


def test_audit_carrefour_skills_and_video_renderer(tmp_path: Path):
    mjcf = audit_mod.extract_carrefour_mjcf_names()
    assert len(mjcf["occurrences_6tag"]) == 178

    skills_dir = tmp_path / "skills_ok"
    skills_dir.mkdir()
    for tname in audit_mod.CARREFOUR_TASKS:
        txt = (
            f"# {tname}\n\n"
            "## Judging\n"
            "- Completes the retail task within `F <= 12.0 N` with zero shelf collisions.\n\n"
            "## Flow\n"
            "1. Call `robot.look(\"head\", zoom=True)` and `robot.find()` + `robot.measure()` (2 eps).\n"
            "2. Stand `16 cm` ahead of `item.center`, clamp gently, lift `+3.5 cm`, retract `-25 cm` (2 eps).\n\n"
            "## Verified parameters\n"
            "- Opening `1.0` (`94.8 mm`) pre-grasp and `0.54` (`<= 12 N`) clamp at `-5 deg` pitch (4 demos).\n\n"
            "## Common failures and fixes\n"
            "- Never call `finish` on success (`no_budget`, `stuck`, `keep_partial` only) (2 eps).\n\n"
            "## Typical step costs\n"
            "- Completes in 4 turns (~150 steps) within the 16-turn budget (2 eps, 4 demos).\n"
        )
        (skills_dir / f"{tname}.md").write_text(txt, encoding="utf-8")
    (skills_dir / "manifest.json").write_text(
        json.dumps(lint_mod.compute_manifest(skills_dir), indent=2),
        encoding="utf-8",
    )
    assert audit_mod.audit_carrefour_skills_dir(skills_dir) == []

    # Negative mutations: world XYZ, pixel UV, MJCF site/upright/joint, invalid finish enum, test seed 0
    bad_p = tmp_path / "tier3_nominal_pick_scan_bag.md"
    base_txt = (skills_dir / "tier3_nominal_pick_scan_bag.md").read_text(encoding="utf-8")
    for snippet, expected_tag in (
        ("move to `(0.76, 0.40, 0.99)` (2 eps)", "[R2-tuple3]"),
        ("click `at=(224, 224)` (2 eps)", "[R2-kw-px]"),
        ("align `site_ee_r` with carton (2 eps)", "[R3-mjcf]"),
        ("avoid `aisle10_upright_mid` post (2 eps)", "[R3-mjcf]"),
        ("rotate `body_joint1` down (2 eps)", "[R3-mjcf]"),
        ("call `finish(\"succeeded\", \"done\")` (2 eps)", "[R4-finish-enum]"),
        ("validated on `seed=0` (2 eps)", "[R5-test-leak]"),
    ):
        bad_p.write_text(base_txt.replace("retract `-25 cm` (2 eps).", snippet), encoding="utf-8")
        errs = audit_mod.audit_carrefour_skill_file(bad_p)
        assert any(expected_tag in e for e in errs), (snippet, errs)

    # Test video renderer fallback + test-seed block without --allow-test
    runs_d = tmp_path / "runs_s1"
    ep_d = runs_d / "tier2_distractor_ocr_gate_s100-20261123T230000"
    (ep_d / "pictures").mkdir(parents=True)
    import cv2

    im = np.full((448, 448, 3), 90, dtype=np.uint8)
    cv2.imwrite(str(ep_d / "pictures" / "00_start_head.jpg"), im)
    (ep_d / "cells.jsonl").write_text(
        json.dumps({"cell": 1, "code": "robot.reject_distractor(ocr_text='FARINE DE BLE')", "output": "ok"}) + "\n",
        encoding="utf-8",
    )
    (ep_d / "result.json").write_text(
        json.dumps(
            {
                "bench": "carrefour",
                "task": "tier2_distractor_ocr_gate",
                "seed": 100,
                "split": "train",
                "success": True,
                "step": 2,
                "step_limit": 300,
                "turns": 1,
                "end": "over",
                "instruction": "Inspect Aisle_11 Tier 2.",
                "settings": {"model": "google/gemini-4-carbon", "skills": False},
            }
        ),
        encoding="utf-8",
    )
    rc = video_mod.main(
        [
            "--runs-dir",
            str(runs_d),
            "--explorer-out",
            str(runs_d / "stage1_explorer.html"),
        ]
    )
    assert rc == 0
    assert (ep_d / "rollout_tiled.mp4").is_file()
    assert (ep_d / "rollout_4panel.mp4").is_file()
    assert (runs_d / "stage1_explorer.html").is_file()


def test_live_mujoco_carrefour_sim_and_mode_a_episode(tmp_path: Path):
    pytest.importorskip("mujoco")
    from hexashell.benches.carrefour.sim import CarrefourSim

    # 1) T3 distractor rejection -> success=True with 0 collisions
    sim_t3 = CarrefourSim(
        task="tier2_distractor_ocr_gate",
        seed=100,
        split="train",
        record_dir=tmp_path / "ep_t3",
    )
    try:
        obs = sim_t3.observe()
        assert obs["cams"]["head"]["rgb"].shape == (448, 448, 3)
        assert np.isfinite(obs["cams"]["head"]["depth"]).any()
        assert sim_t3.status()["shelf_collisions"] == 0
        sim_t3.tool_action("reject_distractor", ocr_text="FARINE DE BLE")
        st3 = sim_t3.status()
        assert st3["success"] is True and st3["over"] is True
    finally:
        sim_t3.close()
    assert (tmp_path / "ep_t3" / "sim_video" / "head.mp4").is_file()

    # 2) T1 nominal Tier-3 pick, wrist J7 scan, and Bag 1 release -> success=True, 0 collisions, F <= 12.0 N
    sim_t1 = CarrefourSim(
        task="tier3_nominal_pick_scan_bag",
        seed=100,
        split="train",
        record_dir=tmp_path / "ep_t1",
    )
    try:
        host = CarrefourHost(
            type(
                "_DirectProxy",
                (),
                {
                    "task": sim_t1.task,
                    "task_meta": sim_t1.task_meta,
                    "instruction": sim_t1.facts["instruction"],
                    "over": False,
                    "over_text": lambda self: "over",
                    "call": lambda self, op, **kw: (
                        {"obs": sim_t1.observe()}
                        if op == "observe"
                        else (
                            {"chunk_info": sim_t1.step_chunk_20d(kw["q_rows"], grip_raw_targets=kw.get("grip_raw_targets"), label=kw.get("label", "")), "obs": sim_t1.observe()}
                            if op == "step_chunk"
                            else {"result": sim_t1.tool_action(kw.pop("action"), **kw), "obs": sim_t1.observe()}
                        )
                    ),
                },
            )(),
            sim_t1.observe(),
            mode="sim",
            scene=None,
        )
        try:
            bid = sim_t1._mj.mj_name2id(sim_t1.model, sim_t1._mj.mjtObj.mjOBJ_BODY, "SKU_CEREAL_CHOCO_750G")
            p_w = sim_t1.data.xpos[bid].copy()
            p_b = (np.linalg.inv(sim_t1.base_matrix_world()) @ np.array([p_w[0], p_w[1], p_w[2], 1.0]))[:3]
            host.gripper("right", "open")
            host.goto("right", (float(p_b[0]) - 0.16, float(p_b[1]), float(p_b[2])), pitch=4)
            host.goto("right", (float(p_b[0]) + 0.006, float(p_b[1]), float(p_b[2])), pitch=4)
            g = host.gripper("right", 0.54, gentle=True)
            assert g.holding is True
            host.goto("right", by=(0.0, 0.0, 0.035))
            host.goto("right", by=(-0.25, 0.0, 0.01))
            sc = host.orient_scan("right")
            assert sc["ok"] is True
            host.check_compliance("SKU_CEREAL_CHOCO_750G", observed_weight_g=751.0, expected_weight_g=750.0)
            host.place_bag("Bag 1")
            st1 = sim_t1.status()
            assert st1["success"] is True, st1
            assert st1["shelf_collisions"] == 0
            assert 0.0 < st1["max_clamp_force_n"] <= 12.0
        finally:
            host.rig.close()
    finally:
        sim_t1.close()
