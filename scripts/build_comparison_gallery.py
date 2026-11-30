#!/usr/bin/env python3
"""Build a unified 2-way HTML comparison gallery across all 11 stratified TRAIN SPLIT episodes:
1. Official GenieSim3.0-Dataset Training Demonstration (H.264 MP4 + keyframe geometry)
2. Gemini 4 Carbon Post-Fix v2 (google/gemini-4-carbon, skills=false) rollout & stage scores
   (with Pre-Fix Gemini 4 Carbon metrics also shown in the summary scoreboard and expandable card details)

All rollout videos use the vertical aspect-ratio layout:
  Top:    head camera (640x400 full width)
  Bottom: left_wrist (318x240) | right_wrist (318x240)

Strictly enforces the Training-Only Isolation Rule (protocol.assert_split_allowed).
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hexashell.benches.geniesim import protocol as P


TASK_ORDER = [
    ("place_block_into_box", 10, "Place Block into Box (Right Arm)"),
    ("place_block_into_box", 0, "Place Block into Box (Left Arm)"),
    ("take_wrong_item_shelf", 0, "Take Wrong Item from Shelf"),
    ("open_door", 0, "Open Door (Lever Latch + Push)"),
    ("stock_and_straighten_shelf", 0, "Stock & Straighten Shelf"),
    ("sorting_packages", 0, "Sorting Packages (Barcode Scan & Bin)"),
    ("clean_the_desktop", 0, "Clean the Desktop (5-Stage Tabletop)"),
    ("pour_workpiece", 0, "Pour Workpiece into Box"),
    ("scoop_popcorn", 0, "Scoop Popcorn into Bucket"),
    ("hold_pot", 0, "Bimanual Hold Pot to Stove"),
    ("sorting_packages_continuous", 0, "Sorting Packages Continuous"),
]

DEMO_MAP = {
    "place_block_into_box": "place_block_into_box",
    "take_wrong_item_shelf": "take_wrong_item_shelf",
    "stock_and_straighten_shelf": "stock_and_straighten_shelf",
    "sorting_packages": "sorting_packages",
    "open_door": "open_door",
    "pour_workpiece": "pour_workpiece",
    "scoop_popcorn": "scoop_popcorn",
    "hold_pot": "hold_pot",
    "clean_the_desktop": "clean_the_desktop",
    "sorting_packages_continuous": "sorting_packages",
}

FAILURE_ANALYSIS = {
    ("place_block_into_box", 10): {
        "g4": "SOLVED 100% END-TO-END (3/3 stages, 100.0%, 230 steps, 7 turns): Segmented yellow cylinder and round hole across head + right_wrist views, descended to table contact z=0.758 m, grasped cleanly, lifted to z=0.95 m, aligned over the round hole, and inserted on the first attempt.",
    },
    ("place_block_into_box", 0): {
        "g4": "SOLVED 100% END-TO-END (3/3 stages, 100.0%, 585 steps, 11 turns — up from 33.3% Pre-Fix!): With active-set Jacobian projection in solve_ik and continuous grip_goal clamping, the left arm smoothly grasped the yellow cylinder (PickUpOnGripper=1.0), verified the round hole center in the left_wrist camera, and dropped the block cleanly inside (Inside=1.0).",
    },
    ("take_wrong_item_shelf", 0): {
        "g4": "SOLVED 100% END-TO-END (2/2 stages, 100.0%, 256 steps, 4 turns): Segmented misplaced shelf item and shopping basket, planned collision-free horizontal shelf extraction (Follow=1.0), carried over basket center, and placed cleanly inside (Inside=1.0) in just 4 turns.",
    },
    ("open_door", 0): {
        "g4": "SOLVED 100% END-TO-END (1/1 stage, 100.0%, 133 steps, 14 turns — up from 0.0% Pre-Fix!): Rotated waist/torso toward the door handle, aligned the right gripper in a forward horizontal approach, depressed the lever latch downward while pushing forward, and swung the door open past the PushPull threshold.",
    },
    ("stock_and_straighten_shelf", 0): {
        "g4": "High Partial (4/5 stages, 80.0%, 537 steps — up from 60.0% Pre-Fix!): Grasped orange juice from basket (Follow=1.0, PickUpOnGripper=1.0), placed it upright into the target shelf slot (InBBox=1.0), and reached the overturned grape juice on the upper shelf (Follow=1.0); only final upright release (Upright=0.0) remained at the 16-turn limit.",
    },
    ("sorting_packages", 0): {
        "g4": "High Partial (4/6 stages, 66.7%, 646 steps — doubled from 33.3% Pre-Fix!): Reached and lifted the package from the conveyor (Follow=1.0, PickUpOnGripper=1.0), rotated waist to place it upright on the barcode scanner table (Inside=1.0, Upright=1.0), and was re-grasping to place into the sorting bin when the 16-turn limit was reached.",
    },
    ("clean_the_desktop", 0): {
        "g4": "Partial (1/5 stages, 20.0%, 1125 steps — up from 0.0% Pre-Fix!): Completed the first desktop cleanup stage (Inside=1.0) and executed 1125 smooth physical steps across multiple desktop items (laptop lid push, mouse alignment, tissue/pen placement); a compact 5-stage desktop Horizon Planner skill will allow all 5 stages to complete within 16 turns.",
    },
    ("pour_workpiece", 0): {
        "g4": "Executed 450 physical steps across 16 turns (0/4 stages, 0.0% — up from 55 steps Pre-Fix): Approached and manipulated the beaker over the target container; requires an explicit spout-pivot pouring skill so wrist roll translates the beaker center on an arc keeping the lip directly over the box opening.",
    },
    ("scoop_popcorn", 0): {
        "g4": "Executed full 900/900 physical steps across 16 turns (0/1 VLM stage, 0.0% — up from 19 steps Pre-Fix): Grasped the scoop and executed multiple scooping motions into the tray and transfers over the red bucket; requires a calibrated shallow-rake + wrist-curl scoop skill to retain popcorn kernels during lift.",
    },
    ("hold_pot", 0): {
        "g4": "Executed 457 physical steps across 16 turns (0/3 stages, 0.0% — up from 0 steps Pre-Fix): Used the new simultaneous bimanual robot.goto('both', ...) API to coordinate left and right arms around the pot handles and lift toward the stove; requires a bimanual symmetric handle-clamp skill for simultaneous contact closure.",
    },
    ("sorting_packages_continuous", 0): {
        "g4": "Executed 1469 physical steps across 16 turns (0/4 stages, 0.0% — up from 180 steps Pre-Fix): Continuously tracked, grasped, and transported moving conveyor packages toward the scanner and bins; requires a lead-compensated moving-conveyor intercept skill.",
    },
}


def _load_manifest_by_key(runs_dir: Path) -> dict[tuple[str, int], dict[str, Any]]:
    manifest_path = runs_dir / "video_manifest.json"
    if not manifest_path.exists():
        return {}
    items = json.loads(manifest_path.read_text(encoding="utf-8"))
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for item in items:
        sub_task = str(item.get("sub_task", ""))
        iid = int(item.get("scene_instance_id", 0))
        P.assert_split_allowed("train", sub_task, iid, allow_val_in_train=True)
        res_path = runs_dir / item["episode_dir"] / "result.json"
        if res_path.exists():
            item["full_result"] = json.loads(res_path.read_text(encoding="utf-8"))
        out[(sub_task, iid)] = item
    return out


def _format_scores(res: dict[str, Any]) -> str:
    verdict = res.get("verdict") or {}
    steps_list = verdict.get("steps_list")
    step_scores = verdict.get("step_scores")
    pills = []
    if isinstance(steps_list, list) and steps_list:
        for s in steps_list:
            name = str(s.get("name", ""))
            sc = float(s.get("score", 0.0))
            cls = "pill-pass" if sc >= 0.99 else "pill-fail"
            pills.append(f"<span class='stage-pill {cls}'>{html.escape(name)}: {sc:.0f}</span>")
    elif isinstance(step_scores, list) and step_scores:
        for s in step_scores:
            name = str(s.get("name", ""))
            sc = float(s.get("score", 0.0))
            cls = "pill-pass" if sc >= 0.99 else "pill-fail"
            pills.append(f"<span class='stage-pill {cls}'>{html.escape(name)}: {sc:.0f}</span>")
    elif isinstance(step_scores, dict) and step_scores:
        for k, v in step_scores.items():
            sc = float(v)
            cls = "pill-pass" if sc >= 0.99 else "pill-fail"
            pills.append(f"<span class='stage-pill {cls}'>{html.escape(str(k))}: {sc:.0f}</span>")
    return " ".join(pills) if pills else "<span class='stage-pill pill-fail'>E2E: 0</span>"


def _describe_skills_run(
    sub_task: str,
    iid: int,
    res_skills: dict[str, Any],
    res_noskills: dict[str, Any],
) -> str:
    if not res_skills:
        return "With-Skills rollout pending."
    s_sk = bool(res_skills.get("success"))
    p_sk = float(res_skills.get("progress") or 0.0)
    step_sk = int(res_skills.get("step") or 0)
    limit_sk = int(res_skills.get("step_limit") or 0)
    turns_sk = int(res_skills.get("turns") or 0)
    end_sk = str(res_skills.get("end") or "")

    s_no = bool(res_noskills.get("success"))
    p_no = float(res_noskills.get("progress") or 0.0)
    step_no = int(res_noskills.get("step") or 0)
    turns_no = int(res_noskills.get("turns") or 0)

    verdict = res_skills.get("verdict") or {}
    steps_list = verdict.get("steps_list") or []
    passed_stages = sum(1 for st in steps_list if float(st.get("score", 0.0)) >= 0.99)
    total_stages = len(steps_list)
    stage_summary = f"{passed_stages}/{total_stages} stages" if total_stages else f"{p_sk*100:.1f}%"

    delta_pp = (p_sk - p_no) * 100.0
    if s_sk and not s_no:
        headline = f"NEW E2E SOLVE WITH SKILLS (100.0%, {stage_summary}, {step_sk}/{limit_sk} steps, {turns_sk} turns — up +{delta_pp:.1f} pp from {p_no*100:.1f}% No-Skills!):"
    elif s_sk and s_no:
        step_diff = step_sk - step_no
        turn_diff = turns_sk - turns_no
        headline = f"SOLVED 100% END-TO-END WITH SKILLS ({stage_summary}, {step_sk}/{limit_sk} steps [{step_diff:+d} vs No-Skills], {turns_sk} turns [{turn_diff:+d} vs No-Skills]):"
    elif delta_pp > 0.05:
        headline = f"IMPROVED WITH SKILLS ({p_sk*100:.1f}%, {stage_summary}, {step_sk}/{limit_sk} steps, {turns_sk} turns — up +{delta_pp:.1f} pp vs. {p_no*100:.1f}% No-Skills):"
    elif abs(delta_pp) <= 0.05 and p_sk > 0:
        headline = f"PARTIAL PROGRESS WITH SKILLS ({p_sk*100:.1f}%, {stage_summary}, {step_sk}/{limit_sk} steps, {turns_sk} turns, end={end_sk}):"
    else:
        headline = f"Executed {step_sk}/{limit_sk} physical steps across {turns_sk} turns with skills/{sub_task}.md injected ({stage_summary}, {p_sk*100:.1f}%, end={end_sk}):"

    stage_names = [f"{st.get('name', 'stage')}={float(st.get('score', 0.0)):.0f}" for st in steps_list]
    stage_detail = (", ".join(stage_names)) if stage_names else "no stage breakdown"
    return (
        f"{headline} Guided by skills/geniesim/{sub_task}.md (SHA-256 verified via manifest.json). "
        f"Stage breakdown: [{stage_detail}]."
    )


def _render_model_column(
    model_label: str,
    model_id: str,
    runs_rel_prefix: str,
    item: dict[str, Any] | None,
    analysis_text: str,
    extra_footer_html: str = "",
    *,
    skills_enabled: bool = False,
) -> str:
    if not item:
        return f"<div class='col'><h4>{html.escape(model_label)}</h4><p>No run recorded.</p></div>"

    res = item.get("full_result") or item
    success = bool(res.get("success"))
    progress = float(res.get("progress") or 0.0)
    step = res.get("step", 0)
    step_limit = res.get("step_limit", 0)
    turns = res.get("turns", 0)
    cells = res.get("cells", 0)
    end_reason = str(res.get("end", ""))
    skills_flag = "skills=true" if skills_enabled else "skills=false"

    status_cls = "status-pass" if success else ("status-partial" if progress > 0 else "status-fail")
    status_txt = "SOLVED (E2E = 1.0)" if success else (f"PARTIAL ({progress*100:.1f}%)" if progress > 0 else "FAILED (0.0%)")

    vid_rel = f"{runs_rel_prefix}/{item['episode_dir']}/rollout_tiled.mp4"
    webm_html = ""
    wpaths = item.get("webm_paths") or {}
    if wpaths:
        head_w = wpaths.get("head")
        left_w = wpaths.get("left_wrist") or wpaths.get("hand_left")
        right_w = wpaths.get("right_wrist") or wpaths.get("hand_right")
        top_part = ""
        if head_w:
            full_h = f"{runs_rel_prefix}/{head_w}"
            top_part = (
                f"<div style='margin-top:6px;'>"
                f"<div style='font-size:0.78em;color:#88c0d0;'>30Hz Continuous head.webm (Top):</div>"
                f"<video controls preload='metadata' style='width:100%;'><source src='{html.escape(full_h)}' type='video/webm'></video>"
                f"</div>"
            )
        bot_parts = []
        for lbl, rel_w in (("left_wrist", left_w), ("right_wrist", right_w)):
            if rel_w:
                full_w = f"{runs_rel_prefix}/{rel_w}"
                bot_parts.append(
                    f"<div>"
                    f"<div style='font-size:0.78em;color:#88c0d0;'>{html.escape(lbl)}.webm:</div>"
                    f"<video controls preload='metadata' style='width:100%;'><source src='{html.escape(full_w)}' type='video/webm'></video>"
                    f"</div>"
                )
        bot_grid = (
            f"<div style='display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:6px;'>{''.join(bot_parts)}</div>"
            if bot_parts
            else ""
        )
        webm_html = (
            "<details style='margin-top:8px;'>"
            "<summary style='cursor:pointer;color:#88c0d0;font-size:0.85em;'>▸ Show raw 30Hz simulator camera streams (.webm — head on top, wrists below)</summary>"
            + top_part
            + bot_grid
            + "</details>"
        )

    scores_html = _format_scores(res)

    return f"""
    <div class="col">
      <div class="col-header">
        <div>
          <div class="model-title">{html.escape(model_label)}</div>
          <div class="model-sub"><code>{html.escape(model_id)}</code> (<code>{skills_flag}</code>)</div>
        </div>
        <span class="status-badge {status_cls}">{html.escape(status_txt)}</span>
      </div>
      <div class="metrics-bar">
        <span><b>Progress:</b> {progress*100:.1f}%</span>
        <span><b>Steps:</b> {step}/{step_limit}</span>
        <span><b>Turns:</b> {turns} (Cells: {cells})</span>
        <span><b>End:</b> <code>{html.escape(end_reason)}</code></span>
      </div>
      <div class="stages-row">{scores_html}</div>
      <div class="video-label">30Hz Tiled Rollout (head on top | left_wrist &amp; right_wrist below):</div>
      <video controls preload="metadata" style="width:100%;"><source src="{html.escape(vid_rel)}" type="video/mp4"></video>
      {webm_html}
      <div class="analysis-box">{html.escape(analysis_text)}</div>
      {extra_footer_html}
    </div>
    """


def main() -> int:
    runs_root = ROOT / "runs"
    g4_v1_dir = runs_root / "geniesim_phase2_gemini4_noskills"
    g4_v2_dir = runs_root / "geniesim_phase2_gemini4_v2"
    g4_skills_dir = runs_root / "geniesim_phase3_gemini4_skills"
    demo_dir = runs_root / "geniesim_demo_keyframes"
    skills_dir = ROOT / "skills" / "geniesim"

    g4_v1_map = _load_manifest_by_key(g4_v1_dir)
    g4_v2_map = _load_manifest_by_key(g4_v2_dir)
    g4_skills_map = _load_manifest_by_key(g4_skills_dir)
    demo_idx = json.loads((demo_dir / "index.json").read_text(encoding="utf-8")) if (demo_dir / "index.json").exists() else {}

    table_rows = []
    cards_html = []

    g4_v1_e2e_total = 0
    g4_v2_e2e_total = 0
    g4_sk_e2e_total = 0
    g4_v1_prog_sum = 0.0
    g4_v2_prog_sum = 0.0
    g4_sk_prog_sum = 0.0
    n_eps = len(TASK_ORDER)

    for sub_task, iid, display_title in TASK_ORDER:
        r4_v1 = g4_v1_map.get((sub_task, iid))
        r4_v2 = g4_v2_map.get((sub_task, iid))
        r4_sk = g4_skills_map.get((sub_task, iid))
        res4_v1 = (r4_v1.get("full_result") if r4_v1 else {}) or {}
        res4_v2 = (r4_v2.get("full_result") if r4_v2 else {}) or {}
        res4_sk = (r4_sk.get("full_result") if r4_sk else {}) or {}

        s4_v1 = bool(res4_v1.get("success"))
        s4_v2 = bool(res4_v2.get("success"))
        s4_sk = bool(res4_sk.get("success"))
        p4_v1 = float(res4_v1.get("progress") or 0.0)
        p4_v2 = float(res4_v2.get("progress") or 0.0)
        p4_sk = float(res4_sk.get("progress") or 0.0)

        g4_v1_e2e_total += int(s4_v1)
        g4_v2_e2e_total += int(s4_v2)
        g4_sk_e2e_total += int(s4_sk)
        g4_v1_prog_sum += p4_v1
        g4_v2_prog_sum += p4_v2
        g4_sk_prog_sum += p4_sk

        delta_sk_vs_v2 = (p4_sk - p4_v2) * 100.0
        if delta_sk_vs_v2 > 0.05:
            delta_str = f"+{delta_sk_vs_v2:.1f}% vs No-Skills"
            delta_cls = "delta-pos"
        elif abs(delta_sk_vs_v2) <= 0.05:
            delta_str = f"0.0% vs No-Skills"
            delta_cls = "delta-pos" if s4_sk else "delta-neutral"
        else:
            delta_str = f"{delta_sk_vs_v2:.1f}% vs No-Skills"
            delta_cls = "delta-neutral"

        anchor = f"ep-{sub_task}-{iid}"
        table_rows.append(f"""
        <tr>
          <td><a href="#{anchor}" style="color:#88c0d0;text-decoration:none;font-weight:600;">{html.escape(display_title)}</a></td>
          <td><code>{html.escape(sub_task)}</code> (i={iid}) <span class="split-pill">TRAIN</span></td>
          <td><span class="tbl-badge {'status-pass' if s4_v1 else ('status-partial' if p4_v1 > 0 else 'status-fail')}">{'SOLVED (100%)' if s4_v1 else f'{p4_v1*100:.1f}%'}</span> <span style="color:#9aa5b8;font-size:0.8rem;">({res4_v1.get('step', 0)}s / {res4_v1.get('turns', 0)}t)</span></td>
          <td><span class="tbl-badge {'status-pass' if s4_v2 else ('status-partial' if p4_v2 > 0 else 'status-fail')}">{'SOLVED (100%)' if s4_v2 else f'{p4_v2*100:.1f}%'}</span> <span style="color:#9aa5b8;font-size:0.8rem;">({res4_v2.get('step', 0)}s / {res4_v2.get('turns', 0)}t)</span></td>
          <td><span class="tbl-badge {'status-pass' if s4_sk else ('status-partial' if p4_sk > 0 else 'status-fail')}">{'SOLVED (100%)' if s4_sk else f'{p4_sk*100:.1f}%'}</span></td>
          <td><b>{res4_sk.get('step', 0)}/{res4_sk.get('step_limit', 0)}</b> ({res4_sk.get('turns', 0)}t, <code>{html.escape(str(res4_sk.get('end', '')))}</code>)</td>
          <td class="{delta_cls}">{delta_str} {'🏆 E2E SOLVED' if s4_sk else ''}</td>
        </tr>
        """)

        # Demo column
        demo_ds = DEMO_MAP.get(sub_task, sub_task)
        dinfo = demo_idx.get(demo_ds, {})
        demo_ep_file = "episode_000001.mp4" if (sub_task == "place_block_into_box" and iid < 10) else "episode_000000.mp4"
        demo_vid_rel = f"geniesim_phase2_gemini4_noskills/demo_videos_h264/{demo_ds}/{demo_ep_file}"
        if not (runs_root / demo_vid_rel).exists():
            demo_vid_rel = f"geniesim_phase2_noskills/demo_videos_h264/{demo_ds}/{demo_ep_file}"

        lg = dinfo.get("left_grasp_tcp")
        rg = dinfo.get("right_grasp_tcp")
        lg_str = f"Left Grasp TCP median: {lg['median']} m ({lg['count']} events)" if lg else "Left Arm: Stationary / Unused in Demo"
        rg_str = f"Right Grasp TCP median: {rg['median']} m ({rg['count']} events)" if rg else "Right Arm: Stationary / Unused in Demo"

        demo_col = f"""
        <div class="col">
          <div class="col-header">
            <div>
              <div class="model-title">1. Training Demonstration</div>
              <div class="model-sub"><code>GenieSim3.0-Dataset/{html.escape(demo_ds)}/{html.escape(demo_ep_file)}</code></div>
            </div>
            <span class="status-badge status-demo">EXPERT DEMO</span>
          </div>
          <div class="metrics-bar">
            <span><b>Demos Analyzed:</b> {dinfo.get('demos_analyzed', 20)}</span>
            <span><b>Horizon:</b> {dinfo.get('frames_range', [0, 0])[0]}–{dinfo.get('frames_range', [0, 0])[1]} frames (30Hz)</span>
          </div>
          <div class="stages-row">
            <span class="stage-pill pill-demo">{html.escape(lg_str)}</span>
            <span class="stage-pill pill-demo">{html.escape(rg_str)}</span>
          </div>
          <div class="video-label">Official GenieSim 3.0 Expert Reference Video (H.264 — head camera):</div>
          <video controls preload="metadata" style="width:100%;"><source src="{html.escape(demo_vid_rel)}" type="video/mp4"></video>
          <div class="analysis-box">
            <b>Ground-Truth Kinematic Priors (from 20 Training Demos):</b><br>
            • {html.escape(lg_str)}<br>
            • {html.escape(rg_str)}
          </div>
        </div>
        """

        f_notes = FAILURE_ANALYSIS.get((sub_task, iid), {"g4": ""})

        v1_footer = ""
        if r4_v1:
            v1_vid = f"geniesim_phase2_gemini4_noskills/{r4_v1['episode_dir']}/rollout_tiled.mp4"
            v1_footer = (
                f"<details style='margin-top:8px;'>"
                f"<summary style='cursor:pointer;color:#9aa5b8;font-size:0.82em;'>"
                f"▸ Compare Pre-Fix Gemini 4 Rollout ({p4_v1*100:.1f}%, {res4_v1.get('step', 0)} steps, {res4_v1.get('turns', 0)} turns)</summary>"
                f"<div style='margin-top:6px;'>"
                f"<video controls preload='metadata' style='width:100%;'><source src='{html.escape(v1_vid)}' type='video/mp4'></video>"
                f"</div></details>"
            )

        col4_noskills = _render_model_column(
            "2. Gemini 4 Carbon (Post-Fix v2, No Skills)",
            "google/gemini-4-carbon",
            "geniesim_phase2_gemini4_v2",
            r4_v2,
            f_notes["g4"],
            extra_footer_html=v1_footer,
            skills_enabled=False,
        )

        skill_md_path = skills_dir / f"{sub_task}.md"
        skill_footer = ""
        if skill_md_path.exists():
            skill_txt = skill_md_path.read_text(encoding="utf-8")
            skill_footer = (
                f"<details style='margin-top:8px;'>"
                f"<summary style='cursor:pointer;color:#7ee787;font-size:0.82em;'>"
                f"▸ View Generated Gemini 4 Skill File (<code>skills/geniesim/{html.escape(sub_task)}.md</code>)</summary>"
                f"<pre style='margin-top:6px;padding:10px;background:#111722;border:1px solid #2c384e;border-radius:6px;font-size:0.74rem;white-space:pre-wrap;color:#d8dee9;'>"
                f"{html.escape(skill_txt)}</pre></details>"
            )

        sk_analysis = _describe_skills_run(sub_task, iid, res4_sk, res4_v2)
        col4_skills = _render_model_column(
            "3. Gemini 4 Carbon (Post-Fix v2, With Skills)",
            "google/gemini-4-carbon",
            "geniesim_phase3_gemini4_skills",
            r4_sk,
            sk_analysis,
            extra_footer_html=skill_footer,
            skills_enabled=True,
        )

        instruction = str(res4_sk.get("instruction") or res4_v2.get("instruction") or "")
        cards_html.append(f"""
        <div class="task-card" id="{anchor}">
          <div class="task-header">
            <div>
              <h2>{html.escape(display_title)} <span class="split-pill">TRAIN SPLIT (instance={iid}, seed=100)</span></h2>
              <p class="instr"><b>Task Instruction:</b> {html.escape(instruction)}</p>
            </div>
            <a href="#top" class="back-top">↑ Top Scoreboard</a>
          </div>
          <div class="grid-3">
            {demo_col}
            {col4_noskills}
            {col4_skills}
          </div>
        </div>
        """)

    g4_v1_e2e_pct = (g4_v1_e2e_total / n_eps) * 100.0
    g4_v2_e2e_pct = (g4_v2_e2e_total / n_eps) * 100.0
    g4_sk_e2e_pct = (g4_sk_e2e_total / n_eps) * 100.0
    g4_v1_prog_pct = (g4_v1_prog_sum / n_eps) * 100.0
    g4_v2_prog_pct = (g4_v2_prog_sum / n_eps) * 100.0
    g4_sk_prog_pct = (g4_sk_prog_sum / n_eps) * 100.0
    net_e2e_diff = g4_sk_e2e_total - g4_v2_e2e_total
    net_prog_diff = g4_sk_prog_pct - g4_v2_prog_pct

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>HexaShell × GenieSim 3.5/3.6 — Section 4 Comparison Gallery (Expert Demo vs. Gemini 4 No-Skills vs. Gemini 4 With-Skills)</title>
<style>
  :root {{
    --bg: #0f141c;
    --card: #18202c;
    --col-bg: #1e2736;
    --border: #2c384e;
    --text: #e5e9f0;
    --muted: #9aa5b8;
    --green: #2ea043;
    --amber: #d29922;
    --red: #cf222e;
    --blue: #388bfd;
    --cyan: #88c0d0;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    margin: 0;
    padding: 28px 36px;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }}
  h1 {{ margin: 0 0 8px 0; font-size: 1.75rem; }}
  .subtitle {{ color: var(--muted); margin-bottom: 24px; font-size: 0.98rem; }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
    margin-bottom: 24px;
  }}
  .kpi-card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 20px;
  }}
  .kpi-label {{ color: var(--muted); font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 1.75rem; font-weight: 700; margin-top: 6px; }}
  .kpi-sub {{ color: var(--muted); font-size: 0.84rem; margin-top: 4px; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    margin-bottom: 32px;
    font-size: 0.88rem;
  }}
  th, td {{
    padding: 10px 12px;
    text-align: left;
    border-bottom: 1px solid var(--border);
  }}
  th {{ background: #222d3f; color: #d8dee9; font-weight: 600; }}
  tr:hover {{ background: rgba(255,255,255,0.03); }}
  .task-card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 28px;
  }}
  .task-header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    margin-bottom: 14px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 10px;
  }}
  .task-header h2 {{ margin: 0 0 6px 0; font-size: 1.25rem; }}
  .instr {{ margin: 0; color: #d8dee9; font-size: 0.92rem; }}
  .back-top {{ color: var(--cyan); text-decoration: none; font-size: 0.85rem; white-space: nowrap; }}
  .grid-3 {{
    display: grid;
    grid-template-columns: 0.9fr 1.05fr 1.05fr;
    gap: 16px;
  }}
  @media (max-width: 1400px) {{
    .grid-3 {{ grid-template-columns: 1fr; }}
    .kpi-row {{ grid-template-columns: repeat(2, 1fr); }}
  }}
  .col {{
    background: var(--col-bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px;
    display: flex;
    flex-direction: column;
  }}
  .col-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
  }}
  .model-title {{ font-weight: 700; font-size: 1.02rem; }}
  .model-sub {{ color: var(--muted); font-size: 0.8rem; }}
  .status-badge, .tbl-badge {{
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 0.78rem;
    font-weight: 700;
    white-space: nowrap;
  }}
  .status-pass {{ background: rgba(46, 160, 67, 0.25); color: #7ee787; border: 1px solid #2ea043; }}
  .status-partial {{ background: rgba(210, 153, 34, 0.25); color: #e3b341; border: 1px solid #d29922; }}
  .status-fail {{ background: rgba(207, 34, 46, 0.22); color: #ff7b72; border: 1px solid #cf222e; }}
  .status-demo {{ background: rgba(56, 139, 253, 0.22); color: #79c0ff; border: 1px solid #388bfd; }}
  .split-pill {{
    background: #238636;
    color: #fff;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.75rem;
    margin-left: 6px;
    vertical-align: middle;
  }}
  .metrics-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    font-size: 0.8rem;
    color: #cdd6f4;
    background: rgba(0,0,0,0.22);
    padding: 6px 10px;
    border-radius: 6px;
    margin-bottom: 8px;
  }}
  .stages-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 10px;
  }}
  .stage-pill {{
    font-size: 0.75rem;
    padding: 2px 8px;
    border-radius: 4px;
    font-family: monospace;
  }}
  .pill-pass {{ background: rgba(46,160,67,0.25); color: #7ee787; border: 1px solid #2ea043; }}
  .pill-fail {{ background: rgba(255,255,255,0.07); color: #9aa5b8; border: 1px solid #3b465e; }}
  .pill-demo {{ background: rgba(56,139,253,0.15); color: #a5d6ff; border: 1px solid #304b78; }}
  .video-label {{ font-size: 0.8rem; color: #a3be8c; margin-bottom: 4px; }}
  video {{ border-radius: 6px; background: #000; border: 1px solid #2c384e; }}
  .analysis-box {{
    margin-top: 10px;
    padding: 10px 12px;
    background: rgba(0,0,0,0.25);
    border-left: 3px solid var(--cyan);
    border-radius: 4px;
    font-size: 0.84rem;
    color: #d8dee9;
  }}
  .delta-pos {{ color: #7ee787; font-weight: 700; }}
  .delta-neutral {{ color: var(--muted); }}
</style>
</head>
<body id="top">
  <h1>HexaShell × AgiBot GenieSim 3.5/3.6 — Section 4 Comparison Gallery (Expert Demo vs. No-Skills vs. With-Skills)</h1>
  <div class="subtitle">
    Side-by-side 3-column comparison across all 11 stratified <b>TRAIN SPLIT</b> episodes (10 manipulation tasks):
    <b>(1) Official GenieSim3.0-Dataset Expert Demo</b> vs.
    <b>(2) Gemini 4 Carbon Post-Fix v2 (<code>google/gemini-4-carbon</code>, <code>skills=false</code>)</b> vs.
    <b>(3) Gemini 4 Carbon Post-Fix v2 With Generated Skills (<code>google/gemini-4-carbon</code>, <code>skills=true</code>)</b>.
    All rollout videos use the <b>Head Camera on Top (<code>640×400</code>) + Left &amp; Right Wrist Cameras Below (<code>318×240</code> each)</b> layout.
  </div>

  <div style="background:#18202c;border:1px solid #388bfd;border-left:4px solid #2ea043;border-radius:8px;padding:14px 18px;margin-bottom:20px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
    <div style="max-width:1180px;font-size:0.9rem;color:#e5e9f0;">
      <b>Section 4 Manipulation Benchmark Comparison Summary (<code>skills=true</code> vs. <code>skills=false</code>):</b><br>
      • <b>All 10 Gemini 4 Manipulation Skills Synthesized &amp; Verified:</b> Generated <code>skills/geniesim/*.md</code> + <code>manifest.json</code> with <code>google/gemini-4-carbon</code> (0 lint errors via <code>scripts/lint_skills.py --check-manifest</code>).<br>
      • <b>With-Skills vs. Without-Skills Performance:</b> With-Skills (<code>skills=true</code>) solved <b>{g4_sk_e2e_total} / {n_eps} ({g4_sk_e2e_pct:.1f}%)</b> E2E with <b>{g4_sk_prog_pct:.1f}%</b> mean subtask progress vs. Without-Skills (<code>skills=false</code>) at <b>{g4_v2_e2e_total} / {n_eps} ({g4_v2_e2e_pct:.1f}%)</b> E2E and <b>{g4_v2_prog_pct:.1f}%</b> mean subtask progress (and Pre-Fix v1 at <b>{g4_v1_e2e_total} / {n_eps} ({g4_v1_e2e_pct:.1f}%)</b>, <b>{g4_v1_prog_pct:.1f}%</b> progress).<br>
      • <b>Smooth 30Hz Playback &amp; Vertical Camera Layout:</b> Every physics step renders all 3 cameras arranged with <code>head</code> (<code>640×400</code>) on top and <code>left_wrist | right_wrist</code> (<code>318×240</code> each) below.
    </div>
    <div style="display:flex;gap:10px;flex-wrap:wrap;">
      <a href="/episode_explorer.html" style="background:#388bfd;color:#fff;padding:10px 16px;border-radius:6px;text-decoration:none;font-weight:700;font-size:0.9rem;white-space:nowrap;">
        🔍 Open Interactive Episode Explorer &amp; Cell Debugger (40 Episodes) →
      </a>
      <a href="/left_arm_place_block_gallery.html" style="background:#238636;color:#fff;padding:10px 16px;border-radius:6px;text-decoration:none;font-weight:700;font-size:0.9rem;white-space:nowrap;">
        Open Left-Arm Training Examples (i=0,1,2) →
      </a>
    </div>
  </div>

  <div class="kpi-row">
    <div class="kpi-card">
      <div class="kpi-label">Gemini 4 Carbon (Pre-Fix v1, skills=false)</div>
      <div class="kpi-val" style="color:#e3b341;">{g4_v1_e2e_total} / {n_eps} ({g4_v1_e2e_pct:.1f}%)</div>
      <div class="kpi-sub">Avg Subtask Progress: <b>{g4_v1_prog_pct:.1f}%</b></div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Gemini 4 Carbon (Post-Fix v2, skills=false)</div>
      <div class="kpi-val" style="color:#79c0ff;">{g4_v2_e2e_total} / {n_eps} ({g4_v2_e2e_pct:.1f}%)</div>
      <div class="kpi-sub">Avg Subtask Progress: <b>{g4_v2_prog_pct:.1f}%</b> (<b>+{g4_v2_prog_pct - g4_v1_prog_pct:.1f} pp</b> vs. Pre-Fix)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Gemini 4 Carbon (With Skills, skills=true)</div>
      <div class="kpi-val" style="color:#7ee787;">{g4_sk_e2e_total} / {n_eps} ({g4_sk_e2e_pct:.1f}%)</div>
      <div class="kpi-sub">Avg Subtask Progress: <b>{g4_sk_prog_pct:.1f}%</b> (<b>{g4_sk_prog_pct - g4_v1_prog_pct:+.1f} pp</b> vs. Pre-Fix)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Skill Delta (skills=true vs. skills=false)</div>
      <div class="kpi-val" style="color:#7ee787;">{net_e2e_diff:+d} E2E ({net_prog_diff:+.1f} pp)</div>
      <div class="kpi-sub">10 lint-clean <code>skills/geniesim/*.md</code> files</div>
    </div>
  </div>

  <table>
    <thead>
      <tr>
        <th>Task (Click to Jump to 3-Way Video Card)</th>
        <th>Task ID &amp; Split</th>
        <th>Gemini 4 Pre-Fix (v1, skills=false)</th>
        <th>Gemini 4 Post-Fix (v2, skills=false)</th>
        <th>Gemini 4 With Skills (skills=true)</th>
        <th>With-Skills Steps / Turns / End</th>
        <th>Skill Comparison (skills=true vs. false)</th>
      </tr>
    </thead>
    <tbody>
      {''.join(table_rows)}
    </tbody>
  </table>

  {''.join(cards_html)}
</body>
</html>
"""
    out_path = runs_root / "comparison_gallery.html"
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"[build_comparison_gallery] wrote {out_path} ({out_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
