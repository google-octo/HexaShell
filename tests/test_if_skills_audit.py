"""Unit tests for scripts/audit_if_skills.py across all 5 observability and provenance rule groups."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from hexashell.benches.geniesim import protocol as P
from scripts import audit_if_skills as A
from scripts.lint_skills import compute_manifest

ROOT = Path(__file__).resolve().parents[1]
SKILLS_DIR = ROOT / "skills" / "geniesim"


def _make_clean_if_skill_text(sub_task: str = "pick_billiards_color", *, body_extra: str = "") -> str:
    extra_line = f"- {body_extra} (2 eps, 24 demos).\n" if body_extra else ""
    return (
        f"# {sub_task}\n"
        "\n"
        "## Judging\n"
        "- Follow the active arm named in `robot.task.instruction` and lift the target object cleanly\n"
        "  while leaving the idle arm untouched at home.\n"
        "- Stand items upright on their base or hold lifted inside the target zone as instructed (2 eps).\n"
        "\n"
        "## Flow\n"
        "1. Parse `arm` (`y > 0` left, `y < 0` right) and target attribute from `robot.task.instruction`,\n"
        "   then segment candidates in `head` via `robot.find` and `robot.measure` (2 eps, 24 demos).\n"
        "2. Hover `0.08` m above `t.top` (`pitch=90, yaw=0, roll=0`), descend to `t.on_z + 0.02`, close,\n"
        "   lift `by=(0, 0, 0.22)` (or `(dx, dy, dz)`), and call `robot.wait(25)` (2 eps, 24 demos).\n"
        f"{extra_line}"
        "\n"
        "## Verified parameters\n"
        "- Tabletop items (`0.06 x 0.05 m`) hold at `max(t.on_z + 0.015, t.top - 0.022)` with `x = 0`\n"
        "  or `x = laptop.center[0]` and `pitch` in `[90, 75, 65]` (`0.30` opening) (2 eps, 24 demos).\n"
        "\n"
        "## Common failures and fixes\n"
        "- Always check `dr.ok` on `dry_run=True` and project via `robot.to_world('head', (u, v))` or\n"
        "  `robot.find('head', at=px_uv)` rather than guessing wrist pixels (2 of 2 eps).\n"
        "\n"
        "## Typical step costs\n"
        "- Single-target localization, grasp, `0.22` m lift, and `wait(25)` finishes in `110..150` steps\n"
        "  across `1..2` turns within the `1200`-step budget (2 eps, 24 demos).\n"
    )


def _populate_temp_21_skills_dir(dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for manip_name in A.MANIP_BASELINE_SHA256:
        shutil.copy2(SKILLS_DIR / manip_name, dst / manip_name)
    for sub in A.IF_SUB_TASKS:
        (dst / f"{sub}.md").write_text(_make_clean_if_skill_text(sub), encoding="utf-8")
    manifest = compute_manifest(dst)
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_exemplar_clean_the_desktop_generalized_passes_zero_errors():
    exemplar = SKILLS_DIR / "clean_the_desktop_generalized.md"
    errs = A.audit_skill_file(
        exemplar,
        expected_stem="clean_the_desktop",
        enforce_if_provenance=False,
    )
    assert errs == []


def test_legacy_v1_backup_and_hold_pot_fail_with_coord_and_checker_errors():
    v1_bak = SKILLS_DIR / "clean_the_desktop_v1_backup.bak"
    bak_errs = A.audit_skill_file(
        v1_bak,
        expected_stem="clean_the_desktop",
        enforce_if_provenance=False,
    )
    joined_bak = "\n".join(bak_errs)
    assert "[R2-tuple3]" in joined_bak
    assert "[R2-axis]" in joined_bak
    assert "[R2-cam-px]" in joined_bak
    assert "[R2-toworld-px]" in joined_bak
    assert "[R4-eval]" in joined_bak
    assert "[R4-stepout-tuple]" in joined_bak

    hold_pot = SKILLS_DIR / "hold_pot.md"
    hp_errs = A.audit_skill_file(
        hold_pot,
        expected_stem="hold_pot",
        enforce_if_provenance=True,
    )
    joined_hp = "\n".join(hp_errs)
    assert "[R2-tuple3]" in joined_hp
    assert "[R2-axis]" in joined_hp
    assert "[R4-eval]" in joined_hp
    assert "[R4-quoted-checker]" in joined_hp
    assert "[R5-untested]" in joined_hp


def test_rule_group_1_structural_h1_stem_and_manifest_parity(tmp_path):
    sdir = tmp_path / "skills_geniesim"
    _populate_temp_21_skills_dir(sdir)

    assert A.audit_skills_dir(sdir, runs_root=None) == []
    assert A.main([str(sdir), "--runs-root", ""]) == 0

    # 1. Missing 1 IF skill -> [R1-inventory]
    (sdir / "straighten_object.md").unlink()
    errs = A.audit_skills_dir(sdir, runs_root=None, skip_manifest=True)
    assert any("[R1-inventory]" in e and "straighten_object.md" in e for e in errs)
    _populate_temp_21_skills_dir(sdir)

    # 2. Tampering with Manipulation skill -> [R1-manip-immutable]
    hp = sdir / "hold_pot.md"
    hp.write_text(hp.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    errs = A.audit_skills_dir(sdir, runs_root=None, skip_manifest=True)
    assert any("[R1-manip-immutable]" in e and "hold_pot.md" in e for e in errs)
    _populate_temp_21_skills_dir(sdir)

    # 3. Wrong H1 stem -> [R1-h1]
    bad_h1 = sdir / "pick_billiards_color.md"
    bad_h1.write_text(
        _make_clean_if_skill_text("pick_billiards_color").replace("# pick_billiards_color", "# wrong_name", 1),
        encoding="utf-8",
    )
    errs = A.audit_skill_file(bad_h1, expected_stem="pick_billiards_color")
    assert any("[R1-h1]" in e for e in errs)
    _populate_temp_21_skills_dir(sdir)

    # 4. >45 lines, >100 chars, code fence, CRLF, and manifest mismatch
    over_lines = sdir / "pick_block_color.md"
    over_lines.write_text(_make_clean_if_skill_text("pick_block_color") + ("- extra line (2 eps).\n" * 25), encoding="utf-8")
    assert any("exceeds maximum 45" in e for e in A.audit_skill_file(over_lines))

    over_chars = sdir / "pick_block_color.md"
    over_chars.write_text(_make_clean_if_skill_text("pick_block_color", body_extra="x" * 95), encoding="utf-8")
    assert any("exceeds 100 chars" in e for e in A.audit_skill_file(over_chars))

    fenced = sdir / "pick_block_color.md"
    fenced.write_text(_make_clean_if_skill_text("pick_block_color") + "```\ncode()\n```\n", encoding="utf-8")
    assert any("fenced code blocks" in e for e in A.audit_skill_file(fenced))

    crlf_file = sdir / "pick_block_color.md"
    crlf_file.write_bytes(_make_clean_if_skill_text("pick_block_color").replace("\n", "\r\n").encode("utf-8"))
    assert any("[R1-roundtrip]" in e for e in A.audit_skill_file(crlf_file))

    _populate_temp_21_skills_dir(sdir)
    # Modify an IF skill without updating manifest.json -> [R1-manifest] and CLI exit 1
    (sdir / "pick_block_color.md").write_text(
        _make_clean_if_skill_text("pick_block_color", body_extra="Keep idle arm at home"),
        encoding="utf-8",
    )
    errs = A.audit_skills_dir(sdir, runs_root=None)
    assert any("[R1-manifest]" in e for e in errs)
    assert A.main([str(sdir), "--runs-root", ""]) == 1


@pytest.mark.parametrize(
    "allowed_snippet",
    [
        "Move via `by=(0, 0, 0.22)` or `by=(0.0, 0.0, -0.05)`",
        "Compute `(dx, dy, dz)` and `(ball.x, ball.y, ball.top + 0.10)` from `(0, 0, 0)`",
        "Set `z = item.on_z + 0.02`, `x = laptop.center[0]`, `y >= 0`, `y < 0`, `x = 0`",
        "Use `pitch=90, yaw=0, roll=0` or `angles=(0, -65, 180)` deg on `0.06 x 0.05 m`",
        "Check `yaw` in `[t.grip_yaw, t.grip_yaw + 90, 0]` and `(dx, 0, dz)`",
        "Project `robot.to_world('head', (u, v))` and `robot.measure(('head', px_uv))`",
    ],
)
def test_rule_group_2_allows_generalizable_relative_and_symbolic_forms(tmp_path, allowed_snippet):
    p = tmp_path / "pick_billiards_color.md"
    p.write_text(_make_clean_if_skill_text("pick_billiards_color", body_extra=allowed_snippet), encoding="utf-8")
    assert A.audit_skill_file(p, recorded_train_eps={"g2op_if_pick_billiards_color": 2}) == []


@pytest.mark.parametrize(
    ("bad_snippet", "expected_tag"),
    [
        ("Target at `(0.54, 0.41, 0.76)` on desk", "[R2-tuple3]"),
        ("Target at `[0.54, 0.41, 0.76]` on desk", "[R2-tuple3]"),
        ("Hover `(ball.x, ball.y, 0.92)` above desk", "[R2-tuple3]"),
        ("Wrapped `(0.311,\n  0.507, 0.799)` target", "[R2-tuple3]"),
        ("Move to `x = 0.72` on table", "[R2-axis]"),
        ("Stove at `x ~ 0.60` and `y = -0.19`", "[R2-axis]"),
        ("Lower to `z` 0.84 on desk", "[R2-axis]"),
        ("Far ball when `x > 0.77` m", "[R2-axis]"),
        ("Sample pen at `head (116, 330)`", "[R2-cam-px]"),
        ("Click `robot.find('head', at=(320, 200))`", "[R2-kw-px]"),
        ("Back-project `robot.to_world('head', (250, 180))`", "[R2-toworld-px]"),
        ("Crop `crop=(100, 120, 300, 340)` in head", "[R2-box4]"),
        ("Keep handle at `u ~ 450` or `v=0`", "[R2-uv]"),
    ],
)
def test_rule_group_2_rejects_world_and_pixel_coordinates(tmp_path, bad_snippet, expected_tag):
    p = tmp_path / "pick_billiards_color.md"
    p.write_text(_make_clean_if_skill_text("pick_billiards_color", body_extra=bad_snippet), encoding="utf-8")
    errs = A.audit_skill_file(p, recorded_train_eps={"g2op_if_pick_billiards_color": 2})
    assert any(expected_tag in e for e in errs), (bad_snippet, errs)


@pytest.mark.parametrize(
    "usd_token",
    [
        "geniesim_2025_cup_01",
        "benchmark_box_0012",
        "/World/Objects/target",
        "Aligned.usda",
        "background.usda",
        "scene.usda",
        "mesh.usdc",
        "ml_body_01",
        "sft_bottle_02",
        "iros_mug_03",
        "table_task_0_g2_op",
        "table_task_1_g2_op",
        "saved_task",
        "llm_task",
    ],
)
def test_rule_group_3_rejects_usd_and_internal_simulator_names(tmp_path, usd_token):
    p = tmp_path / "pick_billiards_color.md"
    p.write_text(_make_clean_if_skill_text("pick_billiards_color", body_extra=f"Avoid {usd_token}"), encoding="utf-8")
    errs = A.audit_skill_file(p, recorded_train_eps={"g2op_if_pick_billiards_color": 2})
    assert any("[R3-usd]" in e for e in errs), (usd_token, errs)


@pytest.mark.parametrize(
    ("checker_snippet", "expected_tag"),
    [
        ("Pass PickUpOnGripper cleanly", "[R4-eval]"),
        ("Check RelativePositionChecker tolerance", "[R4-eval]"),
        ("Satisfy InBBox and LiftUp and PushPull", "[R4-eval]"),
        ("Avoid StepOut or ActionSetWaitAny", "[R4-eval]"),
        ("Never read problems.json or instructions.json", "[R4-eval]"),
        ("Do not inspect evaluate_ret_00.json or step_scores", "[R4-eval]"),
        ("Stage budgets `(600, 600, 300)` steps", "[R4-stepout-tuple]"),
        ("Stage budgets `(300, 400)` steps", "[R4-stepout-tuple]"),
        ("Satisfy `Follow` and `Upright` and `Inside`", "[R4-quoted-checker]"),
        ("Ensure Inside_2 and Upright=1.0 pass", "[R4-scored-checker]"),
        ("Follow checks the instructed arm", "[R4-checker-colloc]"),
        ("Complete stage Upright before ending", "[R4-pascal-checker]"),
    ],
)
def test_rule_group_4_rejects_checker_names_files_and_stepout_tuples(tmp_path, checker_snippet, expected_tag):
    p = tmp_path / "pick_billiards_color.md"
    p.write_text(_make_clean_if_skill_text("pick_billiards_color", body_extra=checker_snippet), encoding="utf-8")
    errs = A.audit_skill_file(p, recorded_train_eps={"g2op_if_pick_billiards_color": 2})
    assert any(expected_tag in e for e in errs), (checker_snippet, errs)


def test_rule_group_5_train_only_provenance_and_test_run_scoping(tmp_path):
    p = tmp_path / "pick_billiards_color.md"

    # Valid bounds pass when recorded_train_eps=2
    p.write_text(
        _make_clean_if_skill_text("pick_billiards_color", body_extra="Verified across demos (500 demos)"),
        encoding="utf-8",
    )
    assert A.audit_skill_file(p, recorded_train_eps={"g2op_if_pick_billiards_color": 2}) == []

    # Rejects 0 demos, 501 demos, 0 eps, 3 eps when recorded=2, 7 eps (>6 train split), K>M, untested, R1, test leak, test iid
    bad_cases = [
        ("Checked in `(0 demos)`", "[R5-demos-bound]"),
        ("Checked in `(501 demos)`", "[R5-demos-bound]"),
        ("Checked in `(0 eps)`", "[R5-eps-bound]"),
        ("Checked in `(3 eps)`", "[R5-eps-bound]"),
        ("Checked in `(3 of 2 eps)`", "[R5-k-of-m]"),
        ("Keep budget `(untested)`", "[R5-untested]"),
        ("Revised after round `(R1)`", "[R5-untested]"),
        ("Evaluated on `test split`", "[R5-test-leak]"),
        ("Evaluated on `held-out` scenes", "[R5-test-leak]"),
        ("Run with `seed=1`", "[R5-test-leak]"),
        ("From `pick_billiards_color_i6_s1`", "[R5-test-leak]"),
        ("Tuned on `instance 6`", "[R5-test-iid]"),
    ]
    for snippet, tag in bad_cases:
        p.write_text(_make_clean_if_skill_text("pick_billiards_color", body_extra=snippet), encoding="utf-8")
        errs = A.audit_skill_file(p, recorded_train_eps={"g2op_if_pick_billiards_color": 2})
        assert any(tag in e for e in errs), (snippet, errs)

    # Verify runs_root scanner ignores Manipulation geniesim_phase4_test_* while catching IF test runs
    runs_root = tmp_path / "runs"
    (runs_root / "geniesim_phase4_test_skills" / "hold_pot_i5_s1-20261110T000000").mkdir(parents=True)
    train_ep = runs_root / "geniesim_if_train_noskills" / "pick_billiards_color_i0_s100-20261118T200000"
    train_ep.mkdir(parents=True)
    (train_ep / "result.json").write_text(
        json.dumps(
            {
                "task": "g2op_if_pick_billiards_color",
                "sub_task_name": "pick_billiards_color",
                "scene_instance_id": 0,
                "seed": 100,
                "split": "train",
            }
        ),
        encoding="utf-8",
    )
    assert A.find_if_test_runs(runs_root) == []
    assert A.count_recorded_if_train_episodes(runs_root)["g2op_if_pick_billiards_color"] == 1

    # Adding an IF test run dir triggers find_if_test_runs without affecting count_recorded_if_train_episodes
    if_test_ep = runs_root / "geniesim_if_test_skills" / "pick_billiards_color_i6_s1-20261119T000000"
    if_test_ep.mkdir(parents=True)
    (if_test_ep / "result.json").write_text(
        json.dumps(
            {
                "task": "g2op_if_pick_billiards_color",
                "sub_task_name": "pick_billiards_color",
                "scene_instance_id": 6,
                "seed": 1,
                "split": "test",
            }
        ),
        encoding="utf-8",
    )
    assert len(A.find_if_test_runs(runs_root)) == 1
    assert A.count_recorded_if_train_episodes(runs_root)["g2op_if_pick_billiards_color"] == 1


def test_live_repository_if_skills_pass_audit_once_present():
    present = [SKILLS_DIR / fn for fn in A.IF_SKILL_FILES if (SKILLS_DIR / fn).is_file()]
    if len(present) == len(A.IF_SKILL_FILES):
        assert A.main([str(SKILLS_DIR)]) == 0
    for task in P.IF_TASKS:
        sub = P.TASKS[task]["sub_task"]
        assert f"{sub}.md" in A.IF_SKILL_FILES


def test_runner_watchpoint2_card_skill_and_prompt_parity(tmp_path):
    from scripts.run_geniesim_if_eval import extract_prompt_skill_text, is_valid_completed_ep_dir

    fake_root = tmp_path / "repo"
    skill_dir = fake_root / "skills" / "geniesim"
    skill_dir.mkdir(parents=True)
    skill_text = _make_clean_if_skill_text("pick_billiards_color").strip()
    (skill_dir / "pick_billiards_color.md").write_text(skill_text + "\n", encoding="utf-8")

    ep_dir = tmp_path / "pick_billiards_color_i0_s100-20261118T230000"
    ep_dir.mkdir(parents=True)
    for fn in ("transcript.json", "head.webm", "left_wrist.webm", "right_wrist.webm"):
        (ep_dir / fn).write_bytes(b"ok")

    prompt_with_skill = (
        "System prompt\n\n# Task card\n\nInstruction: 'Pick red ball'\n\n"
        f"## Notes for this task\n\n{skill_text}\n\n"
        "You have up to 60 replies and 90 minutes for this episode; 30 Hz.\n"
    )
    (ep_dir / "prompt.md").write_text(prompt_with_skill, encoding="utf-8")
    assert extract_prompt_skill_text(ep_dir / "prompt.md") == skill_text

    base_res = {
        "sub_task_name": "pick_billiards_color",
        "progress": 1.0,
        "turns": 2,
        "end": "episode_over",
        "verdict": {"e2e": 1.0, "steps_list": [], "step_scores": {}},
        "settings": {"skills": True},
        "card": {"skill": True},
    }
    (ep_dir / "result.json").write_text(json.dumps(base_res), encoding="utf-8")
    assert is_valid_completed_ep_dir(ep_dir, expected_skills=True, hexashell_root=fake_root) is True

    # Fails if card.skill is False even when settings.skills is True
    bad_card = dict(base_res, card={"skill": False})
    (ep_dir / "result.json").write_text(json.dumps(bad_card), encoding="utf-8")
    assert is_valid_completed_ep_dir(ep_dir, expected_skills=True, hexashell_root=fake_root) is False

    # Fails if on-disk skill file changed since episode ran (stale prompt.md)
    (ep_dir / "result.json").write_text(json.dumps(base_res), encoding="utf-8")
    (skill_dir / "pick_billiards_color.md").write_text(skill_text + "\n- updated (2 eps).\n", encoding="utf-8")
    assert is_valid_completed_ep_dir(ep_dir, expected_skills=True, hexashell_root=fake_root) is False

    # Noskills prompt must not contain ## Notes for this task
    prompt_noskills = (
        "System prompt\n\n# Task card\n\nInstruction: 'Pick red ball'\n\n"
        "You have up to 60 replies and 90 minutes for this episode; 30 Hz.\n"
    )
    (ep_dir / "prompt.md").write_text(prompt_noskills, encoding="utf-8")
    assert extract_prompt_skill_text(ep_dir / "prompt.md") is None
    res_noskills = dict(base_res, settings={"skills": False}, card={"skill": False})
    (ep_dir / "result.json").write_text(json.dumps(res_noskills), encoding="utf-8")
    assert is_valid_completed_ep_dir(ep_dir, expected_skills=False, hexashell_root=fake_root) is True
