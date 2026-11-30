#!/usr/bin/env python3
"""Build the dedicated 'Place Block into Box (Left Arm)' diagnostic & training-example gallery."""
from __future__ import annotations

import html
import json
from pathlib import Path

RUNS_ROOT = Path("/usr/local/google/home/sugnet/HexaShell/runs")
PRE_FIX_DIR = RUNS_ROOT / "geniesim_phase2_gemini4_noskills" / "place_block_into_box_i0_s100-20261113T175331"
POST_FIX_ROOT = RUNS_ROOT / "geniesim_left_arm_v2"
DEMO_ROOT = RUNS_ROOT / "geniesim_phase2_gemini4_noskills" / "demo_videos_h264" / "place_block_into_box"
OUT_HTML = RUNS_ROOT / "left_arm_place_block_gallery.html"


def _rel(path: Path) -> str:
    return path.relative_to(RUNS_ROOT).as_posix()


def _load_episode(ep_dir: Path) -> dict:
    res = json.loads((ep_dir / "result.json").read_text())
    cells = []
    cells_path = ep_dir / "cells.jsonl"
    if cells_path.exists():
        for line in cells_path.read_text().splitlines():
            if line.strip():
                cells.append(json.loads(line))
    return {"dir": ep_dir, "result": res, "cells": cells}


def _render_cells_details(ep: dict) -> str:
    cells = ep["cells"]
    ep_dir = ep["dir"]
    blocks = []
    for c in cells:
        idx = c.get("cell", 0)
        code = html.escape(c.get("code", ""))
        stdout = html.escape(c.get("stdout", "") or "")
        stderr = html.escape(c.get("stderr", "") or "")
        err = html.escape(str(c.get("error") or ""))
        dt = c.get("dt_s", 0.0)
        imgs_html = []
        for fn in c.get("images", []):
            p = ep_dir / fn
            if p.exists():
                imgs_html.append(
                    f'<a href="{_rel(p)}" target="_blank">'
                    f'<img src="{_rel(p)}" loading="lazy" alt="{html.escape(fn)}" '
                    f'style="height:125px;border-radius:6px;border:1px solid #334155;"></a>'
                )
        err_badge = (
            f'<span style="background:#7f1d1d;color:#fecaca;padding:2px 7px;border-radius:4px;font-size:11px;">ERROR</span>'
            if (err or stderr)
            else f'<span style="background:#064e3b;color:#a7f3d0;padding:2px 7px;border-radius:4px;font-size:11px;">OK ({dt:.1f}s)</span>'
        )
        blocks.append(f"""
        <div style="background:#0f172a;border:1px solid #1e293b;border-radius:8px;padding:10px;margin-bottom:8px;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
            <strong style="color:#93c5fd;font-size:12px;">Cell #{idx}</strong>
            {err_badge}
          </div>
          <pre style="background:#020617;color:#e2e8f0;padding:8px;border-radius:6px;font-size:11.5px;overflow-x:auto;margin:0 0 6px 0;">{code}</pre>
          {f'<pre style="background:#091929;color:#cbd5e1;padding:6px 8px;border-radius:6px;font-size:11px;overflow-x:auto;margin:0 0 6px 0;">{stdout}</pre>' if stdout else ''}
          {f'<pre style="background:#2d0a0a;color:#fca5a5;padding:6px 8px;border-radius:6px;font-size:11px;overflow-x:auto;margin:0 0 6px 0;">{stderr or err}</pre>' if (stderr or err) else ''}
          {f'<div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:6px;">{"".join(imgs_html)}</div>' if imgs_html else ''}
        </div>
        """)
    return f"""
    <details style="margin-top:10px;">
      <summary style="cursor:pointer;color:#60a5fa;font-size:12.5px;font-weight:600;">
        ▸ Inspect All {len(cells)} REPL Cells, Robot Outputs &amp; Camera Keyframes
      </summary>
      <div style="margin-top:8px;max-height:460px;overflow-y:auto;padding-right:4px;">
        {''.join(blocks)}
      </div>
    </details>
    """


def _render_episode_card(title: str, subtitle: str, badge_label: str, badge_style: str, ep: dict, note_html: str) -> str:
    res = ep["result"]
    ep_dir = ep["dir"]
    prog = float(res.get("progress", 0.0)) * 100.0
    steps = res.get("step", 0)
    turns = res.get("turns", 0)
    n_cells = len(ep["cells"])
    task_prog = res.get("verdict", {}).get("step_scores", {})
    instruction = html.escape(res.get("instruction", ""))

    pills = []
    for k, v in task_prog.items():
        ok = float(v) >= 0.99
        style = (
            "background:#064e3b;color:#6ee7b7;border:1px solid #059669;"
            if ok
            else "background:#1e293b;color:#94a3b8;border:1px solid #334155;"
        )
        pills.append(
            f'<span style="{style}padding:2px 8px;border-radius:5px;font-size:11.5px;font-family:monospace;">'
            f'{html.escape(k)}: {int(round(float(v)))}</span>'
        )

    mp4_path = ep_dir / "rollout_tiled.mp4"
    head_webm = ep_dir / "head.webm"
    lw_webm = ep_dir / "left_wrist.webm"
    rw_webm = ep_dir / "right_wrist.webm"

    return f"""
    <div style="background:#111827;border:1px solid #1f2937;border-radius:12px;padding:16px;display:flex;flex-direction:column;justify-content:space-between;">
      <div>
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;margin-bottom:8px;">
          <div>
            <div style="font-weight:700;font-size:15px;color:#f8fafc;">{html.escape(title)}</div>
            <div style="font-size:12px;color:#94a3b8;font-family:monospace;">{html.escape(subtitle)}</div>
          </div>
          <span style="{badge_style}padding:4px 10px;border-radius:6px;font-size:11.5px;font-weight:700;white-space:nowrap;">
            {html.escape(badge_label)}
          </span>
        </div>

        <div style="background:#0f172a;border:1px solid #1e293b;border-radius:8px;padding:10px;margin-bottom:10px;font-size:12.5px;color:#cbd5e1;">
          <div><strong>Progress:</strong> {prog:.1f}% &nbsp;|&nbsp; <strong>Steps:</strong> {steps}/800 &nbsp;|&nbsp; <strong>Turns:</strong> {turns} (Cells: {n_cells})</div>
          <div style="margin-top:4px;font-size:11.5px;color:#94a3b8;"><strong>Instruction:</strong> {instruction}</div>
        </div>

        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px;">
          {''.join(pills)}
        </div>

        <div style="font-size:12px;color:#94a3b8;margin-bottom:4px;">30Hz Tiled Rollout (head on top | left_wrist &amp; right_wrist below):</div>
        <video controls preload="metadata" style="width:100%;border-radius:8px;border:1px solid #334155;background:#000;">
          <source src="{_rel(mp4_path)}" type="video/mp4">
        </video>

        <details style="margin-top:8px;">
          <summary style="cursor:pointer;color:#60a5fa;font-size:12px;">▸ Show 30Hz continuous simulator camera streams (.webm)</summary>
          <div style="margin-top:8px;display:grid;gap:8px;">
            <div>
              <div style="font-size:11px;color:#94a3b8;margin-bottom:2px;">30Hz Continuous head.webm:</div>
              <video controls preload="metadata" style="width:100%;border-radius:6px;border:1px solid #334155;background:#000;">
                <source src="{_rel(head_webm)}" type="video/webm">
              </video>
            </div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;">
              <div>
                <div style="font-size:11px;color:#94a3b8;margin-bottom:2px;">left_wrist.webm:</div>
                <video controls preload="metadata" style="width:100%;border-radius:6px;border:1px solid #334155;background:#000;">
                  <source src="{_rel(lw_webm)}" type="video/webm">
                </video>
              </div>
              <div>
                <div style="font-size:11px;color:#94a3b8;margin-bottom:2px;">right_wrist.webm:</div>
                <video controls preload="metadata" style="width:100%;border-radius:6px;border:1px solid #334155;background:#000;">
                  <source src="{_rel(rw_webm)}" type="video/webm">
                </video>
              </div>
            </div>
          </div>
        </details>

        <div style="background:#0f172a;border-left:3px solid #3b82f6;padding:10px;border-radius:6px;margin-top:10px;font-size:12.5px;color:#e2e8f0;line-height:1.45;">
          {note_html}
        </div>

        {_render_cells_details(ep)}
      </div>
    </div>
    """


def main() -> None:
    pre_i0 = _load_episode(PRE_FIX_DIR)
    post_i0 = _load_episode(sorted(POST_FIX_ROOT.glob("place_block_into_box_i0_s*"))[-1])
    post_i1 = _load_episode(sorted(POST_FIX_ROOT.glob("place_block_into_box_i1_s*"))[-1])
    post_i2 = _load_episode(sorted(POST_FIX_ROOT.glob("place_block_into_box_i2_s*"))[-1])

    demo_left_1 = DEMO_ROOT / "episode_000001.mp4"
    demo_right_0 = DEMO_ROOT / "episode_000000.mp4"

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>HexaShell × GenieSim 3.5 — "Place Block into Box (Left Arm)" Diagnosis &amp; Training Examples</title>
  <style>
    body {{
      margin: 0;
      padding: 24px;
      background: #0b0f19;
      color: #e2e8f0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      line-height: 1.5;
    }}
    a {{ color: #60a5fa; text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    code {{
      background: #1e293b;
      color: #93c5fd;
      padding: 1px 5px;
      border-radius: 4px;
      font-size: 12px;
    }}
    .container {{ max-width: 1680px; margin: 0 auto; }}
    .card-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
      gap: 16px;
      margin-top: 16px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      margin-top: 10px;
    }}
    th, td {{
      border: 1px solid #1e293b;
      padding: 8px 10px;
      text-align: left;
    }}
    th {{ background: #0f172a; color: #93c5fd; }}
    tr:nth-child(even) {{ background: #0f172a; }}
  </style>
</head>
<body>
<div class="container">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;border-bottom:1px solid #1e293b;padding-bottom:16px;margin-bottom:20px;">
    <div>
      <h1 style="margin:0;font-size:22px;color:#f8fafc;">
        HexaShell × AgiBot GenieSim 3.5 — Root-Cause Diagnosis &amp; "Place Block into Box (Left Arm)" Training Examples
      </h1>
      <div style="color:#94a3b8;font-size:13.5px;margin-top:4px;">
        Strict Training Split Only (<code>instance_ids = 0, 1, 2</code>, <code>seed = 100</code>, <code>skills = false</code>, Model: <code>google/gemini-4-carbon</code>)
      </div>
    </div>
    <div style="display:flex;gap:10px;">
      <a href="/comparison_gallery.html" style="background:#1e293b;border:1px solid #334155;color:#e2e8f0;padding:8px 14px;border-radius:8px;font-size:13px;font-weight:600;">
        ← Full 11-Episode Comparison Gallery
      </a>
    </div>
  </div>

  <!-- Root Cause Diagnosis Section -->
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:24px;">
    <div style="background:#111827;border:1px solid #374151;border-left:4px solid #f59e0b;border-radius:10px;padding:16px;">
      <h2 style="margin:0 0 8px 0;font-size:16px;color:#fbbf24;">
        1. Why the Demo &amp; Rollout Videos Had Different Backgrounds (&amp; Opposite Arms)
      </h2>
      <ul style="margin:0;padding-left:18px;font-size:13px;color:#cbd5e1;display:grid;gap:8px;">
        <li>
          <strong>Intentional Dataset vs. Benchmark Scene Split in GenieSim 3.0/3.5:</strong>
          The HuggingFace training demonstrations (<code>GenieSim3.0-Dataset/task_suite/manipulation/place_block_into_box</code>, recorded with <code>g2a_sim</code> on task <code>"Insert the building block socket_2_SIM"</code>) use scene USD
          <code>background/home/home_b_with_table/background.usda</code> (a dark room with a <strong>green patterned tablecloth</strong>).
          In contrast, the GenieSim 3.5 evaluation benchmark (<code>g2op_manip_place_block_into_box.yaml</code> → <code>table_task_2_g2_op.json</code>) loads
          <code>background/room/room_3/background.usda</code> + <code>benchmark_table_019/Aligned.usda</code> (a bright room with a <strong>white tabletop</strong>) to test out-of-distribution visual generalization across room/table textures while keeping the robot base and tabletop workspace height identical (<code>z ≈ 0.745 m</code>).
        </li>
        <li>
          <strong>Active-Arm Pairing Mismatch in Previous Gallery (Fixed):</strong>
          Within <code>GenieSim3.0-Dataset/place_block_into_box</code>, episodes alternate active arms:
          <code>episode_000000.mp4</code> is a <strong>Right-Arm</strong> demonstration (<code>active_arms: ["right"]</code>), while
          <code>episode_000001.mp4</code> and <code>episode_000002.mp4</code> are <strong>Left-Arm</strong> demonstrations (<code>active_arms: ["left"]</code>).
          In the benchmark, <code>instance_ids 0..9</code> are Left-Arm tasks and <code>instance_ids 10..19</code> are Right-Arm tasks.
          Our previous gallery paired <code>instance=0</code> (Left Arm) with <code>episode_000000.mp4</code> (Right Arm) and <code>instance=10</code> (Right Arm) with <code>episode_000001.mp4</code> (Left Arm). Both galleries now pair every episode with the matching-arm demonstration.
        </li>
      </ul>
    </div>

    <div style="background:#111827;border:1px solid #374151;border-left:4px solid #10b981;border-radius:10px;padding:16px;">
      <h2 style="margin:0 0 8px 0;font-size:16px;color:#34d399;">
        2. Why Initial Results Were Lower Than Expected (5 Adapter Bugs Diagnosed &amp; Fixed)
      </h2>
      <ol style="margin:0;padding-left:18px;font-size:13px;color:#cbd5e1;display:grid;gap:6px;">
        <li>
          <strong>Left-Arm <code>roll=180</code> Wrist Joint-7 Saturation &amp; IK Branch Flip (<code>rig.py</code>):</strong>
          At episode start, the left arm rests near <code>roll ≈ 179°</code>. When the model called <code>goto('left', ..., pitch=90, yaw=0, roll=180)</code> at <code>z=0.965 m</code>, <code>solve_ik</code> pinned <code>idx27_arm_l_joint7</code> at its lower limit (<code>-1.5708 rad</code>), failing with <code>NotExecuted: IK off by 68.1 mm</code>. Fixed via nullspace joint-centering, seeding from <code>start_arm_joints</code>, symmetric parallel-jaw half-turn (<code>roll + 180°</code>) fallback, and branch continuity preference.
        </li>
        <li>
          <strong>Broken <code>EEF_ABS</code> Fallback in <code>GenieSimHost.goto</code> (<code>host.py</code>):</strong>
          When any intermediate Cartesian waypoint failed single-seed IK, <code>host.py</code> fell back to <code>kind="EEF_ABS"</code>. In GenieSim (<code>corobotpolicy.py:691</code>), <code>EEF_ABS</code> runs only 3 unseeded CPU IK iterations, stalling the arm 45 mm short (<code>Move left: BLOCKED</code>). Fixed by using multi-restart IK and smooth joint-space interpolation (<code>JOINT_ABS</code>).
        </li>
        <li>
          <strong>Gripper Clamping Relaxed Across Moves (<code>host.py</code>):</strong>
          Omitting <code>grip=</code> on subsequent <code>goto()</code> calls sent <code>self.raw_grippers</code> (the measured stall angle <code>-0.23 rad</code> on the block) instead of the target closed command (<code>0.0 rad</code>), dropping grip force during lift/carry. Fixed by continuously commanding <code>self.grip_goal[arm]</code>.
        </li>
        <li>
          <strong>Full-Tabletop SAM3 False Positive (<code>sam3_server.py</code>):</strong>
          GroundingDINO returned the entire white tabletop (<code>96,404 px</code>, <code>30%</code> of frame) as <code>Mask#1</code> for <code>'yellow block'</code>. Filtered out boxes/masks &gt; 25% of frame area.
        </li>
        <li>
          <strong>OpenCV Thread Pool Exhausting 1 GiB Worker Sandbox (<code>worker.py</code>):</strong>
          On the 192-vCPU VM, <code>cv2</code> tried to spawn 192 threads inside the 1 GiB <code>RLIMIT_AS</code> sandbox, crashing with <code>Can't spawn new thread: res = 11</code>. Fixed with <code>cv2.setNumThreads(0)</code> and <code>OMP_NUM_THREADS=1</code>.
        </li>
      </ol>
    </div>
  </div>

  <!-- Summary Table for Left-Arm Training Examples -->
  <div style="background:#111827;border:1px solid #1f2937;border-radius:10px;padding:16px;margin-bottom:24px;">
    <h2 style="margin:0 0 6px 0;font-size:16px;color:#f8fafc;">
      "Place Block into Box (Left Arm)" Training Examples (<code>instance_ids = 0, 1, 2</code>) — Before vs. After Low-Level Fixes
    </h2>
    <div style="font-size:13px;color:#94a3b8;margin-bottom:8px;">
      Across the 3 Left-Arm training instances (zero-skill <code>google/gemini-4-carbon</code>), <strong><code>PickUpOnGripper</code> jumped from 0% (0/1) to 100% (3/3)</strong>, <strong>average subtask progress jumped from 33.3% to 88.9% (+55.6 pp)</strong>, and <strong>both Instance 0 and Instance 1 solved 100% End-to-End (E2E = 1.0)</strong> without skills!
    </div>
    <table>
      <thead>
        <tr>
          <th>Run / Instance</th>
          <th>Follow</th>
          <th>PickUpOnGripper</th>
          <th>Inside</th>
          <th>Subtask Progress</th>
          <th>End-to-End (E2E)</th>
          <th>Steps / Turns</th>
          <th>Key Diagnostic Observation</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>Pre-Fix Instance 0</strong> (Baseline)</td>
          <td style="color:#6ee7b7;">1.0</td>
          <td style="color:#fca5a5;">0.0</td>
          <td style="color:#fca5a5;">0.0</td>
          <td><strong>33.3%</strong></td>
          <td style="color:#fca5a5;">0.0 (FAILED)</td>
          <td>250 / 8 turns</td>
          <td><code>roll=180</code> saturated <code>arm_l_joint7</code> at lift; intermediate waypoint fell back to <code>EEF_ABS</code> and stalled (<code>BLOCKED</code>), knocking the yellow cylinder away.</td>
        </tr>
        <tr>
          <td><strong>Post-Fix v2 Instance 0</strong> (<code>i=0</code>)</td>
          <td style="color:#6ee7b7;">1.0</td>
          <td style="color:#6ee7b7;">1.0</td>
          <td style="color:#6ee7b7;">1.0</td>
          <td><strong>100.0%</strong></td>
          <td style="color:#6ee7b7;font-weight:700;">1.0 (SOLVED)</td>
          <td>585 / 11 turns</td>
          <td><strong>Full Zero-Skill Left-Arm Solve!</strong> Active-set Jacobian projection resolved all <code>arm_l_joint6/7</code> saturation; left arm grasped the yellow cylinder, aligned over the round hole, and inserted cleanly inside (<code>Inside: 1.0</code>).</td>
        </tr>
        <tr>
          <td><strong>Post-Fix Instance 1</strong> (<code>i=1</code>)</td>
          <td style="color:#6ee7b7;">1.0</td>
          <td style="color:#6ee7b7;">1.0</td>
          <td style="color:#6ee7b7;">1.0</td>
          <td><strong>100.0%</strong></td>
          <td style="color:#6ee7b7;font-weight:700;">1.0 (SOLVED)</td>
          <td>399 / 15 turns</td>
          <td><strong>Full Zero-Skill Left-Arm Solve!</strong> Grasped yellow cylinder on first try (<code>grip=0.0</code> at <code>z=0.76 m</code>), carried to round hole (<code>[0.54, 0.21, 0.90]</code>), and dropped cleanly inside (<code>z=0.77 m</code>).</td>
        </tr>
        <tr>
          <td><strong>Post-Fix Instance 2</strong> (<code>i=2</code>)</td>
          <td style="color:#6ee7b7;">1.0</td>
          <td style="color:#6ee7b7;">1.0</td>
          <td style="color:#fca5a5;">0.0</td>
          <td><strong>66.7%</strong></td>
          <td style="color:#fcd34d;">0.0 (PARTIAL)</td>
          <td>274 / 9 turns</td>
          <td>Cleanly grasped and lifted yellow cylinder on first try and placed onto the round hole rim; exposed the OpenCV <code>RLIMIT_AS</code> thread-pool issue on turn 9 (now fixed via <code>cv2.setNumThreads(0)</code>).</td>
        </tr>
      </tbody>
    </table>
  </div>

  <!-- Expert Left-Arm Reference Videos -->
  <div style="background:#111827;border:1px solid #1f2937;border-radius:12px;padding:16px;margin-bottom:24px;">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
      <div>
        <span style="font-weight:700;font-size:15px;color:#f8fafc;">Official Left-Arm Training Demonstrations (<code>GenieSim3.0-Dataset/place_block_into_box</code>)</span>
        <span style="margin-left:10px;font-size:12px;color:#94a3b8;">Note: Recorded in <code>home_b_with_table</code> (green tablecloth), while benchmark evaluates in <code>room_3</code> (white tabletop)</span>
      </div>
      <span style="background:#1e3a8a;color:#bfdbfe;padding:4px 10px;border-radius:6px;font-size:11.5px;font-weight:700;">LEFT-ARM EXPERT DEMOS</span>
    </div>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;">
      <div>
        <div style="font-size:12px;color:#93c5fd;margin-bottom:4px;"><code>episode_000001.mp4</code> — <strong>Left Arm Demo</strong> (<code>active_arms: ["left"]</code>, matches <code>instance_ids = 0..9</code>):</div>
        <video controls preload="metadata" style="width:100%;border-radius:8px;border:1px solid #334155;background:#000;">
          <source src="{_rel(demo_left_1)}" type="video/mp4">
        </video>
      </div>
      <div>
        <div style="font-size:12px;color:#93c5fd;margin-bottom:4px;"><code>episode_000000.mp4</code> — <strong>Right Arm Demo</strong> (<code>active_arms: ["right"]</code>, matches <code>instance_ids = 10..19</code>):</div>
        <video controls preload="metadata" style="width:100%;border-radius:8px;border:1px solid #334155;background:#000;">
          <source src="{_rel(demo_right_0)}" type="video/mp4">
        </video>
      </div>
    </div>
  </div>

  <!-- 4-Card Comparison Grid: Pre-Fix i=0 vs Post-Fix i=0, i=1, i=2 -->
  <h2 style="margin:0 0 8px 0;font-size:18px;color:#f8fafc;">
    Side-by-Side Rollout Videos: "Place Block into Box (Left Arm)" Training Examples (<code>i=0, 1, 2</code>)
  </h2>
  <div class="card-grid">
    {_render_episode_card(
        "1. Pre-Fix Instance 0 (Before Adapter Fixes)",
        "place_block_into_box (instance=0, seed=100)",
        "PRE-FIX (33.3%)",
        "background:#7c2d12;color:#fed7aa;border:1px solid #ea580c;",
        pre_i0,
        "<strong>Why it failed before fixes:</strong> At Cell #2, <code>goto('left', [0.587, 0.251, 0.965], pitch=90, yaw=0, roll=180)</code> failed with <code>NotExecuted: saturated idx27_arm_l_joint7</code>. At Cell #3, intermediate waypoint IK fell back to GenieSim's 3-iteration <code>EEF_ABS</code> solver and stalled 45 mm above the block (<code>Move left: BLOCKED</code>)."
    )}
    {_render_episode_card(
        "2. Post-Fix v2 Instance 0 (Training Example #1)",
        "place_block_into_box (instance=0, seed=100)",
        "SOLVED (E2E = 1.0 / 100%)",
        "background:#064e3b;color:#6ee7b7;border:1px solid #059669;",
        post_i0,
        "<strong>Full Zero-Skill End-to-End Solve!</strong> With active-set Jacobian projection in <code>solve_ik</code>, the left arm smoothly grasped and lifted the yellow cylinder (<code>PickUpOnGripper: 1.0</code>), verified the round hole center in the wrist camera, and inserted the cylinder cleanly inside the box (<code>Follow: 1, PickUpOnGripper: 1, Inside: 1</code>)."
    )}
    {_render_episode_card(
        "3. Post-Fix Instance 1 (Training Example #2)",
        "place_block_into_box (instance=1, seed=100)",
        "SOLVED (E2E = 1.0 / 100%)",
        "background:#064e3b;color:#6ee7b7;border:1px solid #059669;",
        post_i1,
        "<strong>Full Zero-Skill End-to-End Solve!</strong> Left arm segmented the yellow cylinder (<code>[0.642, 0.244, 0.779]</code>), grasped it at <code>z=0.76 m</code>, lifted to <code>z=0.95 m</code>, aligned over the round hole (<code>[0.54, 0.21, 0.90]</code>), and released cleanly inside the box (<code>Follow: 1, PickUpOnGripper: 1, Inside: 1</code>)."
    )}
    {_render_episode_card(
        "4. Post-Fix Instance 2 (Training Example #3)",
        "place_block_into_box (instance=2, seed=100)",
        "PARTIAL (66.7% — PickUp=1)",
        "background:#78350f;color:#fde68a;border:1px solid #d97706;",
        post_i2,
        "<strong>Observed behavior:</strong> Left arm segmented, grasped, and lifted the yellow cylinder on the first attempt (<code>PickUpOnGripper: 1.0</code>) and carried it to the round hole rim. On Turn 9, importing <code>cv2</code> to inspect the hole triggered OpenCV's 192-thread pool allocation inside the 1 GiB worker sandbox (now fixed via <code>cv2.setNumThreads(0)</code>)."
    )}
  </div>
</div>
</body>
</html>
"""
    OUT_HTML.write_text(html_doc)
    print(f"Wrote {OUT_HTML} ({OUT_HTML.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
