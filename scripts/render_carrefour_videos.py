#!/usr/bin/env python3
"""Render browser-playable H.264 Carrefour rollout MP4s, side-by-side comparisons, and HTML explorers.

Enforces held-out test split isolation (seeds 0, 1, 2 require explicit ``--allow-test``) and
writes browser-streamable ``libx264 -pix_fmt yuv420p -movflags +faststart`` videos:
  - ``<ep_dir>/rollout_tiled.mp4`` (640x702 @ 30 fps)
  - ``<ep_dir>/rollout_4panel.mp4`` (1920x1080 @ 30 fps 4-panel HUD)
  - ``<comparisons_out>/comparison_<task>_s<seed>.mp4`` (1288x746 @ 30 fps, Stage 3)
  - Self-contained relative-path HTML explorer + JSON catalog (zero external URLs)
"""

from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hexashell.benches.carrefour import protocol as P

PROTECTED_OUTPUT_NAMES: frozenset[str] = frozenset(
    {
        "episode_explorer.html",
        "episodes_catalog.json",
        "if_episode_explorer.html",
        "if_episodes_catalog.json",
        "manifest.json",
        "carrefour_manifest_freeze.json",
    }
)


def _assert_safe_output_path(path: Path | None) -> None:
    if path is None:
        return
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink output path: {path}")
    if path.name in PROTECTED_OUTPUT_NAMES:
        raise ValueError(f"Refusing to overwrite protected pre-existing file name: {path.name}")


def resolve_ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe:
            return exe
    except Exception:
        pass
    raise RuntimeError("Neither system 'ffmpeg' nor 'imageio_ffmpeg' executable is available.")


def _load_fonts() -> dict[str, Any]:
    mono_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ]
    sans_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    mono_path = next((p for p in mono_candidates if os.path.isfile(p)), None)
    sans_path = next((p for p in sans_candidates if os.path.isfile(p)), None)

    def _font(path: str | None, sz: int) -> Any:
        if path:
            try:
                return ImageFont.truetype(path, sz)
            except Exception:
                pass
        return ImageFont.load_default()

    return {
        "h1": _font(sans_path, 20),
        "body_bold": _font(sans_path, 16),
        "body_sm": _font(sans_path, 14),
        "mono_sm": _font(mono_path, 13),
        "mono_xs": _font(mono_path, 12),
    }


def _encode_h264_mp4(frames_rgb: list[np.ndarray], out_mp4: Path, *, fps: float = 30.0) -> None:
    if not frames_rgb:
        raise ValueError(f"Cannot encode empty frame list for {out_mp4}")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_name(out_mp4.stem + "_raw_tmp.mp4")
    h, w = frames_rgb[0].shape[:2]
    assert h % 2 == 0 and w % 2 == 0, f"Even dimensions required for yuv420p, got {(w, h)}"

    writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"cv2.VideoWriter failed to open {tmp_mp4}")
    try:
        for fr in frames_rgb:
            if fr.shape[:2] != (h, w):
                fr = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)
            writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()

    ffmpeg_exe = resolve_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(tmp_mp4),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ],
        check=True,
    )
    tmp_mp4.unlink(missing_ok=True)


def _valid_h264_mp4(path: Path, expected_wh: tuple[int, int]) -> bool:
    if not path.is_file() or path.stat().st_size <= 1024:
        return False
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return False
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return (w, h) == expected_wh and n >= 20


def _draw_banner(canvas: np.ndarray, lines: list[str], *, split: str) -> np.ndarray:
    w = canvas.shape[1]
    lines_2 = (lines + ["", ""])[:2]
    banner_h = 58
    banner = np.zeros((banner_h, w, 3), dtype=np.uint8)
    banner[:] = (24, 28, 38)
    badge_color = (
        (38, 166, 91)
        if split == "train"
        else ((168, 85, 247) if split == "test" else (217, 119, 6))
    )
    cv2.rectangle(banner, (w - 128, 6), (w - 8, 30), badge_color, -1)
    cv2.putText(
        banner,
        f"SPLIT: {split.upper()}",
        (w - 120, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    for i, text in enumerate(lines_2):
        cv2.putText(
            banner,
            str(text)[:84],
            (10, 21 + i * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.41,
            (240, 244, 248),
            1,
            cv2.LINE_AA,
        )
    return np.vstack([banner, canvas])


def _tile_three(head: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    total_w = 640
    head_h = 400
    wrist_w = 318
    wrist_h = 240

    def _fit(im: np.ndarray | None, w_out: int, h_out: int, label: str) -> np.ndarray:
        if im is None or im.size == 0:
            out = np.zeros((h_out, w_out, 3), dtype=np.uint8)
        else:
            out = cv2.resize(im, (w_out, h_out), interpolation=cv2.INTER_AREA)
        cv2.rectangle(out, (4, 4), (4 + len(label) * 8 + 10, 22), (15, 23, 42), -1)
        cv2.putText(
            out,
            label,
            (9, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (147, 197, 253),
            1,
            cv2.LINE_AA,
        )
        return out

    im_h = _fit(head, total_w, head_h, "head")
    im_l = _fit(left, wrist_w, wrist_h, "left_wrist")
    im_r = _fit(right, wrist_w, wrist_h, "right_wrist")
    v_sep = np.full((wrist_h, 4, 3), 180, dtype=np.uint8)
    h_sep = np.full((4, total_w, 3), 180, dtype=np.uint8)
    bottom_row = np.hstack([im_l, v_sep, im_r])
    out = np.vstack([im_h, h_sep, bottom_row])
    assert out.shape == (644, 640, 3), out.shape
    return out


def _synthesize_overview(head: np.ndarray, res: dict[str, Any], step: int) -> np.ndarray:
    ov = np.zeros((444, 906, 3), dtype=np.uint8)
    ov[:] = (18, 22, 30)
    for gx in range(0, 906, 60):
        cv2.line(ov, (gx, 0), (gx, 444), (28, 34, 46), 1)
    for gy in range(0, 444, 60):
        cv2.line(ov, (0, gy), (906, gy), (28, 34, 46), 1)
    if head is not None and head.size > 0:
        inset = cv2.resize(head, (360, 360), interpolation=cv2.INTER_AREA)
        ov[42:402, 48:408] = inset
        cv2.rectangle(ov, (48, 42), (408, 402), (74, 222, 128), 2)
    cv2.putText(
        ov,
        f"TASK: {res.get('task', '')} (seed={res.get('seed')}, split={res.get('split')})",
        (436, 96),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (226, 232, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        ov,
        f"Step: {step}/{res.get('step_limit', 600)}  |  Turns: {res.get('turns', 0)}",
        (436, 136),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (148, 163, 184),
        1,
        cv2.LINE_AA,
    )
    placed = res.get("placed_bags") or {}
    cv2.putText(
        ov,
        f"Placed bags: {json.dumps(placed)[:44]}",
        (436, 176),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (74, 222, 128) if res.get("success") else (250, 204, 21),
        1,
        cv2.LINE_AA,
    )
    return ov


def _compose_carrefour_4panel_hud(
    *,
    overview_rgb: np.ndarray,
    head_rgb: np.ndarray,
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    res: dict[str, Any],
    telem: dict[str, Any],
    cell_info: dict[str, Any] | None,
    frame_idx: int,
    total_frames: int,
    fonts: dict[str, Any],
) -> np.ndarray:
    canvas = Image.new("RGB", (1920, 1080), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    task = str(res.get("task") or "")
    seed = res.get("seed")
    split = str(res.get("split") or "train").upper()
    settings = res.get("settings") or {}
    skills = bool(settings.get("skills", False))
    success = bool(res.get("success", False))
    step = int(telem.get("step", res.get("step") or 0))
    step_limit = int(res.get("step_limit") or 600)
    jaw_gap_mm = float(telem.get("jaw_gap_mm", 94.8))
    clamp_force_n = float(telem.get("clamp_force_n", 0.0))
    weld_active = bool(telem.get("weld_active", False))
    bag1_count = int(telem.get("bag1_count", 0))
    bag2_count = int(telem.get("bag2_count", 0))
    shelf_col = int(telem.get("shelf_collisions", res.get("shelf_collisions") or 0))
    reject_mode = bool(telem.get("reject_mode", res.get("distractor_rejected") or False))
    active_tool = str(telem.get("tool") or (cell_info or {}).get("last_call") or "python_repl")
    sku_id = str(telem.get("sku_id") or "")

    badge_color = (74, 222, 128) if success else ((250, 204, 21) if shelf_col == 0 else (248, 113, 113))
    status_badge = (
        f"PASS · {task[:28]}"
        if success
        else f"{'REJECTED' if reject_mode else 'BASELINE'} · end={res.get('end', 'episode_over')}"
    )

    draw.rectangle([0, 0, 1919, 56], fill=(13, 13, 13), outline=(34, 34, 34))
    draw.text(
        (24, 15),
        f"CARREFOUR VLA BENCHMARK · HEXASHELL GEMINI-4 · SKILLS={'ON' if skills else 'OFF'}",
        fill=(220, 224, 230),
        font=fonts["h1"],
    )
    cur_s = frame_idx / 30.0
    tot_s = max(total_frames, frame_idx + 1) / 30.0
    draw.text(
        (980, 18),
        f"SPLIT: {split} (s{seed})  |  STEP {step}/{step_limit}  |  BAG 1: {bag1_count}  BAG 2: {bag2_count}  |  TIME {int(cur_s)//60:02d}:{int(cur_s)%60:02d}/{int(tot_s)//60:02d}:{int(tot_s)%60:02d}",
        fill=(168, 176, 188),
        font=fonts["mono_sm"],
    )
    prog_w = int(np.clip((frame_idx + 1) / float(max(total_frames, 1)), 0.0, 1.0) * 1920)
    if prog_w > 0:
        draw.rectangle([0, 53, prog_w, 56], fill=badge_color)

    panels = [
        (18, 68, 948, 558, "01 · STORE ISOMETRIC OVERVIEW (AISLE 11 LEFT  <->  AISLE 10 RIGHT)"),
        (972, 68, 1902, 558, "02 · ROBOT HEAD CAMERA (head) + 220x220 CENTER/RETICLE ROI ZOOM"),
        (18, 574, 948, 1064, "03 · SWIFTPICKER 4-BAR PARALLEL JAWS (left_wrist / right_wrist) & FORCE SHIELD"),
        (972, 574, 1902, 1064, "04 · HEXASHELL GEMINI-4 REPL <-> AGIBOT G2 SIM INSPECTOR"),
    ]
    for x1, y1, x2, y2, label in panels:
        draw.rectangle([x1, y1, x2, y2], fill=(13, 13, 13), outline=(34, 34, 34), width=1)
        draw.rectangle([x1, y1, x2, y1 + 32], fill=(21, 21, 21), outline=(34, 34, 34), width=1)
        draw.text((x1 + 14, y1 + 8), label, fill=(206, 206, 206), font=fonts["mono_sm"])

    ov_im = Image.fromarray(overview_rgb).resize((906, 444), Image.Resampling.BILINEAR)
    canvas.paste(ov_im, (30, 106))
    draw.rectangle([38, 482, 930, 546], fill=(10, 10, 10), outline=badge_color, width=1)
    draw.text(
        (52, 490),
        f"{task} · seed={seed} · {'SUCCESS' if success else 'FAILED / INCOMPLETE'}",
        fill=badge_color,
        font=fonts["body_bold"],
    )
    instr_short = str(res.get("instruction") or "")[:98]
    draw.text((52, 517), instr_short, fill=(206, 206, 206), font=fonts["body_sm"])

    head_disp = head_rgb.copy()
    hh, hw = head_disp.shape[:2]
    ret_uv = telem.get("reticle_uv")
    u_c, v_c = (float(ret_uv[0]), float(ret_uv[1])) if isinstance(ret_uv, (list, tuple)) and len(ret_uv) == 2 else (0.50, 0.52)
    px, py = int(np.clip(u_c * hw, 0, hw - 1)), int(np.clip(v_c * hh, 0, hh - 1))
    if reject_mode:
        cv2.line(head_disp, (px - 14, py - 14), (px + 14, py + 14), (248, 113, 113), 3, cv2.LINE_AA)
        cv2.line(head_disp, (px - 14, py + 14), (px + 14, py - 14), (248, 113, 113), 3, cv2.LINE_AA)
    elif ret_uv is not None:
        cv2.circle(head_disp, (px, py), 13, (74, 222, 128), 2, cv2.LINE_AA)

    head_im = Image.fromarray(head_disp).resize((444, 444), Image.Resampling.BILINEAR)
    canvas.paste(head_im, (986, 106))

    draw.rectangle([1448, 106, 1888, 550], fill=(18, 18, 18), outline=(34, 34, 34))
    draw.text((1464, 118), "HIGH-RES 220x220 OCR ROI", fill=(142, 142, 142), font=fonts["mono_sm"])
    crop_span = max(64, min(hh, hw) // 3)
    rx1 = int(np.clip(u_c * hw - crop_span // 2, 0, max(0, hw - crop_span)))
    ry1 = int(np.clip(v_c * hh - crop_span // 2, 0, max(0, hh - crop_span)))
    roi_crop = Image.fromarray(head_rgb[ry1 : ry1 + crop_span, rx1 : rx1 + crop_span]).resize(
        (220, 220), Image.Resampling.BILINEAR
    )
    canvas.paste(roi_crop, (1464, 144))
    draw.rectangle([1464, 144, 1684, 364], outline=badge_color, width=2)

    draw.rectangle([1464, 382, 1874, 434], fill=(13, 13, 13), outline=badge_color, width=1)
    draw.text((1476, 399), status_badge[:42], fill=badge_color, font=fonts["mono_sm"])
    draw.text(
        (1464, 452),
        f"Active Call  : robot.{active_tool}",
        fill=(206, 206, 206),
        font=fonts["mono_sm"],
    )
    draw.text(
        (1464, 480),
        f"Jaw Aperture : {jaw_gap_mm:4.1f} mm ({'LOCKED' if weld_active else 'OPEN/FREE'})",
        fill=(74, 222, 128) if weld_active else (180, 180, 180),
        font=fonts["mono_sm"],
    )
    draw.text(
        (1464, 508),
        f"Shelf Collisions: {shelf_col}",
        fill=(74, 222, 128) if shelf_col == 0 else (248, 113, 113),
        font=fonts["mono_sm"],
    )

    l_im = Image.fromarray(left_rgb).resize((356, 356), Image.Resampling.BILINEAR)
    r_im = Image.fromarray(right_rgb).resize((356, 356), Image.Resampling.BILINEAR)
    canvas.paste(l_im, (34, 614))
    canvas.paste(r_im, (408, 614))
    draw.text((44, 976), "left_wrist", fill=(142, 142, 142), font=fonts["mono_sm"])
    draw.text(
        (418, 976),
        f"right_wrist (Gap: {jaw_gap_mm:4.1f} mm)",
        fill=(74, 222, 128),
        font=fonts["mono_sm"],
    )

    draw.rectangle([780, 614, 934, 970], fill=(18, 18, 18), outline=(34, 34, 34))
    draw.text((792, 626), "CLAMP FORCE", fill=(142, 142, 142), font=fonts["mono_sm"])
    f_col = (74, 222, 128) if clamp_force_n <= 12.0 else (248, 113, 113)
    draw.text((792, 650), f"{clamp_force_n:4.1f} N", fill=f_col, font=fonts["h1"])
    draw.text((792, 682), "Cap <= 12.0 N", fill=(110, 110, 110), font=fonts["mono_sm"])
    bar_h = int(np.clip(clamp_force_n / 12.0, 0.0, 1.0) * 208)
    draw.rectangle([826, 720, 886, 930], fill=(10, 10, 10), outline=(42, 42, 42))
    if bar_h > 0:
        draw.rectangle([828, 928 - bar_h, 884, 928], fill=f_col)
    draw.text(
        (34, 1014),
        "4-BAR PARALLEL JAWS: 94.8mm OPEN -> 54mm GENTLE CLAMP  |  FORCE <= 12.0 N",
        fill=(206, 206, 206),
        font=fonts["mono_sm"],
    )

    c_num = int((cell_info or {}).get("cell") or 0)
    turn_num = int((cell_info or {}).get("turn") or res.get("turns") or 0)
    tok = res.get("tokens") or {}
    draw.rectangle([986, 612, 1888, 816], fill=(16, 18, 22), outline=badge_color, width=1)
    draw.rectangle([986, 612, 1888, 638], fill=(24, 28, 34), outline=(38, 38, 38))
    draw.text(
        (998, 618),
        f"MODEL: {settings.get('model', 'google/gemini-4-carbon')}  |  TURN {turn_num} · CELL {c_num}  |  SKILLS={'ON' if skills else 'OFF'}",
        fill=badge_color,
        font=fonts["mono_xs"],
    )

    abilities = res.get("abilities") or {}
    ab_str = (
        " ".join(f"{k}:{'Y' if v else 'N'}" for k, v in sorted(abilities.items()))
        if isinstance(abilities, dict)
        else " ".join(str(x) for x in abilities)
    )
    info_rows = [
        f"active_call : robot.{active_tool}   sku={sku_id or '(none)'}",
        f"tokens      : prompt={tok.get('prompt', 0)}  completion={tok.get('completion', 0)}  cached={tok.get('cached', 0)}",
        f"placed_bags : {json.dumps(res.get('placed_bags') or {})[:68]}",
        f"abilities   : {(ab_str or 'A1..A8 tracked')[:72]}",
        f"faults      : shelf_collisions={shelf_col}  brain_faults={res.get('brain_faults', 0)}  vla_faults={res.get('vla_faults', 0)}",
    ]
    iy = 648
    for rtxt in info_rows:
        draw.text((998, iy), rtxt[:96], fill=(212, 216, 224), font=fonts["mono_xs"])
        iy += 31

    trace_lines: list[str] = list(telem.get("trace_tail") or [])
    if not trace_lines and cell_info:
        trace_lines = list(cell_info.get("summary_lines") or [])
    if not trace_lines:
        trace_lines = [f"[step={step}] task={task} success={success} end={res.get('end')}"]

    y_cursor = 828
    for line in trace_lines[-5:]:
        is_latest = line == trace_lines[-1]
        prefix_col = (74, 222, 128) if is_latest else (156, 163, 175)
        bg_col = (20, 30, 24) if is_latest else (16, 16, 18)
        draw.rectangle([986, y_cursor, 1888, y_cursor + 30], fill=bg_col, outline=(30, 30, 34))
        draw.text((998, y_cursor + 7), str(line)[:98], fill=prefix_col, font=fonts["mono_xs"])
        y_cursor += 34

    draw.rectangle([986, 1012, 1888, 1050], fill=(18, 18, 18), outline=(34, 34, 34))
    draw.text(
        (1000, 1023),
        f"OUTCOME: {'SUCCESS' if success else 'FAILURE'}  ·  PROGRESS: {float(res.get('progress') or 0.0):.2f}  ·  MAX FORCE: {float(res.get('max_clamp_force_n') or clamp_force_n):.1f} N",
        fill=badge_color,
        font=fonts["mono_xs"],
    )

    arr = np.asarray(canvas, dtype=np.uint8)
    assert arr.shape == (1080, 1920, 3), arr.shape
    return arr


def _find_video_source(ep_dir: Path, cam: str) -> Path | None:
    cands = [
        ep_dir / "sim_video" / f"{cam}.mp4",
        ep_dir / f"raw_{cam}.mp4",
        ep_dir / f"{cam}.mp4",
        ep_dir / f"{cam}.webm",
    ]
    for c in cands:
        if c.is_file() and c.stat().st_size > 256:
            return c
    return None


def _load_telemetry(ep_dir: Path) -> list[dict[str, Any]]:
    for tp in (ep_dir / "sim_video" / "sim_telemetry.jsonl", ep_dir / "sim_telemetry.jsonl"):
        if tp.is_file():
            out = []
            for ln in tp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    try:
                        out.append(json.loads(ln))
                    except Exception:
                        pass
            if out:
                return out
    return []


def _cell_lookup_by_step(cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for c in cells:
        calls = c.get("calls") or []
        last_call = calls[-1].get("name") if calls else "python"
        lines: list[str] = []
        for cl in calls[-3:]:
            lines.append(f"cell#{c.get('cell')}: robot.{cl.get('name')}({str(cl.get('args', ''))[:56]})")
        out_lines = [ln.strip() for ln in str(c.get("output") or "").splitlines() if ln.strip()]
        for ol in out_lines[-2:]:
            lines.append(f"  -> {ol[:78]}")
        if c.get("error"):
            err_last = str(c["error"]).strip().splitlines()[-1]
            lines.append(f"  ERR: {err_last[:76]}")
        enriched.append(
            {
                "cell": int(c.get("cell") or 0),
                "turn": int(c.get("turn") or c.get("cell") or 0),
                "step_before": int(c.get("step_before") or 0),
                "step_after": int(c.get("step_after") or 0),
                "last_call": last_call,
                "summary_lines": lines,
            }
        )
    return enriched


def _match_cell_for_step(enriched_cells: list[dict[str, Any]], step: int) -> dict[str, Any] | None:
    if not enriched_cells:
        return None
    for ec in enriched_cells:
        if ec["step_before"] <= step <= max(ec["step_after"], ec["step_before"]):
            return ec
    return enriched_cells[-1]


def render_carrefour_episode_dir(
    ep_dir: Path,
    *,
    allow_val: bool = True,
    allow_test: bool = False,
    force: bool = False,
) -> dict[str, Any] | None:
    res_path = ep_dir / "result.json"
    if not res_path.is_file():
        return None
    res = json.loads(res_path.read_text(encoding="utf-8"))
    task = str(res.get("task") or "")
    raw_seed = res.get("seed")
    if isinstance(raw_seed, bool) or raw_seed is None:
        raise ValueError(f"Episode {ep_dir} has invalid seed={raw_seed!r}")
    seed = int(raw_seed)
    actual_split = P.seed_split(seed)
    raw_split = str(res.get("split") or "").strip().lower()
    if raw_split and raw_split != actual_split:
        raise RuntimeError(
            f"SPLIT GUARD VIOLATION: {ep_dir} result.json split={raw_split!r} != seed_split({seed})={actual_split!r}"
        )
    split = raw_split or actual_split
    if split == "test" and not allow_test:
        raise RuntimeError(f"SPLIT GUARD VIOLATION: test seed={seed} in {ep_dir} without --allow-test")
    P.assert_split_allowed(split if allow_test else "train", seed, allow_val_in_train=allow_val)

    tiled_mp4 = ep_dir / "rollout_tiled.mp4"
    panel_mp4 = ep_dir / "rollout_4panel.mp4"

    cells_path = ep_dir / "cells.jsonl"
    cells = (
        [json.loads(ln) for ln in cells_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if cells_path.is_file()
        else []
    )
    enriched_cells = _cell_lookup_by_step(cells)

    if not force and _valid_h264_mp4(tiled_mp4, (640, 702)) and _valid_h264_mp4(panel_mp4, (1920, 1080)):
        return _build_episode_record(ep_dir, res, cells, tiled_mp4, panel_mp4)

    v_head = _find_video_source(ep_dir, "head")
    v_left = _find_video_source(ep_dir, "left_wrist")
    v_right = _find_video_source(ep_dir, "right_wrist")
    v_ov = _find_video_source(ep_dir, "overview")
    telem_rows = _load_telemetry(ep_dir)

    raw_samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, dict[str, Any]]] = []

    if v_head and v_left and v_right:
        cap_h = cv2.VideoCapture(str(v_head))
        cap_l = cv2.VideoCapture(str(v_left))
        cap_r = cv2.VideoCapture(str(v_right))
        cap_o = cv2.VideoCapture(str(v_ov)) if v_ov else None
        prev_small: np.ndarray | None = None
        idle_run = 0
        idx = 0
        try:
            while True:
                rh, fh = cap_h.read()
                rl, fl = cap_l.read()
                rr, fr = cap_r.read()
                if not (rh and rl and rr and fh is not None and fl is not None and fr is not None):
                    break
                fo_rgb: np.ndarray | None = None
                if cap_o is not None:
                    ro, fo = cap_o.read()
                    if ro and fo is not None:
                        fo_rgb = cv2.cvtColor(fo, cv2.COLOR_BGR2RGB)
                fh_rgb = cv2.cvtColor(fh, cv2.COLOR_BGR2RGB)
                fl_rgb = cv2.cvtColor(fl, cv2.COLOR_BGR2RGB)
                fr_rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)

                small = np.hstack(
                    [
                        cv2.resize(fl_rgb, (160, 120)),
                        cv2.resize(fh_rgb, (160, 120)),
                        cv2.resize(fr_rgb, (160, 120)),
                    ]
                ).astype(np.int16)
                if prev_small is not None:
                    diff = float(np.mean(np.abs(small - prev_small)))
                    idle_run = idle_run + 1 if diff < 0.22 else 0
                prev_small = small
                t_row = telem_rows[min(idx, len(telem_rows) - 1)] if telem_rows else {"step": idx}
                idx += 1
                if idle_run > 8:
                    continue
                raw_samples.append((fh_rgb, fl_rgb, fr_rgb, fo_rgb, t_row))
        finally:
            cap_h.release()
            cap_l.release()
            cap_r.release()
            if cap_o is not None:
                cap_o.release()

    if not raw_samples:
        def _read_img(p: Path | None, wh: tuple[int, int] = (448, 448)) -> np.ndarray:
            if p is not None and p.is_file():
                bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if bgr is not None:
                    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return np.zeros((wh[1], wh[0], 3), dtype=np.uint8)

        pics_dir = ep_dir / "pictures"
        frames_dir = ep_dir / "frames"
        keyframes: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, dict[str, Any]]] = []

        if pics_dir.is_dir():
            sh = next(iter(sorted(pics_dir.glob("*_start_head.*"))), None)
            sl = next(iter(sorted(pics_dir.glob("*_start_left_wrist.*"))), None)
            sr = next(iter(sorted(pics_dir.glob("*_start_right_wrist.*"))), None)
            so = next(iter(sorted(pics_dir.glob("*_start_overview.*"))), None)
            if sh or sl or sr:
                keyframes.append(
                    (
                        _read_img(sh),
                        _read_img(sl),
                        _read_img(sr),
                        _read_img(so, (906, 444)) if so else None,
                        {"step": 0},
                    )
                )

        for c in cells:
            c_num = int(c.get("cell") or 0)
            fh_p = frames_dir / f"cell{c_num:03d}_head.jpg"
            fl_p = frames_dir / f"cell{c_num:03d}_left_wrist.jpg"
            fr_p = frames_dir / f"cell{c_num:03d}_right_wrist.jpg"
            fo_p = frames_dir / f"cell{c_num:03d}_overview.jpg"
            if fh_p.is_file() or fl_p.is_file() or fr_p.is_file():
                keyframes.append(
                    (
                        _read_img(fh_p),
                        _read_img(fl_p),
                        _read_img(fr_p),
                        _read_img(fo_p, (906, 444)) if fo_p.is_file() else None,
                        {"step": int(c.get("step_after") or 0)},
                    )
                )

        if not keyframes and pics_dir.is_dir():
            any_pics = sorted(pics_dir.glob("*.jpg")) + sorted(pics_dir.glob("*.png"))
            if any_pics:
                im0 = _read_img(any_pics[0])
                keyframes.append((im0, np.zeros_like(im0), np.zeros_like(im0), None, {"step": int(res.get("step") or 0)}))

        if not keyframes:
            blank = np.zeros((448, 448, 3), dtype=np.uint8)
            keyframes.append((blank, blank.copy(), blank.copy(), None, {"step": int(res.get("step") or 0)}))

        for kf in keyframes:
            for _ in range(15):
                raw_samples.append(kf)

    while len(raw_samples) < 30:
        raw_samples.append(raw_samples[-1])

    fonts = _load_fonts()
    skills_flag = bool((res.get("settings") or {}).get("skills", False))
    step_limit = int(res.get("step_limit") or 600)
    instruction = str(res.get("instruction") or "")

    tiled_frames: list[np.ndarray] = []
    panel_frames: list[np.ndarray] = []
    total_n = len(raw_samples)

    for f_idx, (fh_rgb, fl_rgb, fr_rgb, fo_rgb, t_row) in enumerate(raw_samples):
        cur_step = int(t_row.get("step", res.get("step") or 0))
        tiled = _tile_three(fh_rgb, fl_rgb, fr_rgb)
        framed_tiled = _draw_banner(
            tiled,
            [
                f"{task} | seed={seed} | steps={cur_step}/{step_limit} | skills={'ON' if skills_flag else 'OFF'}",
                f"Instruction: {instruction}",
            ],
            split=split,
        )
        assert framed_tiled.shape == (702, 640, 3), framed_tiled.shape
        tiled_frames.append(framed_tiled)

        ov_use = fo_rgb if fo_rgb is not None else _synthesize_overview(fh_rgb, res, cur_step)
        c_match = _match_cell_for_step(enriched_cells, cur_step)
        hud = _compose_carrefour_4panel_hud(
            overview_rgb=ov_use,
            head_rgb=fh_rgb,
            left_rgb=fl_rgb,
            right_rgb=fr_rgb,
            res=res,
            telem=t_row,
            cell_info=c_match,
            frame_idx=f_idx,
            total_frames=total_n,
            fonts=fonts,
        )
        panel_frames.append(hud)

    _encode_h264_mp4(tiled_frames, tiled_mp4, fps=30.0)
    _encode_h264_mp4(panel_frames, panel_mp4, fps=30.0)
    return _build_episode_record(ep_dir, res, cells, tiled_mp4, panel_mp4)


def _build_episode_record(
    ep_dir: Path,
    res: dict[str, Any],
    cells: list[dict[str, Any]],
    tiled_mp4: Path,
    panel_mp4: Path,
) -> dict[str, Any]:
    frames_dir = ep_dir / "frames"
    pics_dir = ep_dir / "pictures"
    cell_summaries = []
    for c in cells:
        c_num = int(c.get("cell") or 0)
        f_head = frames_dir / f"cell{c_num:03d}_head.jpg"
        cell_summaries.append(
            {
                "cell": c_num,
                "turn": c.get("turn"),
                "step_before": c.get("step_before"),
                "step_after": c.get("step_after"),
                "seconds": c.get("seconds"),
                "code": c.get("code") or "",
                "output": c.get("output") or "",
                "error": c.get("error"),
                "head_frame_abs": str(f_head.resolve()) if f_head.is_file() else "",
            }
        )
    start_head = next(iter(sorted(pics_dir.glob("*_start_head.*"))), None) if pics_dir.is_dir() else None
    return {
        "episode_dir": ep_dir.name,
        "episode_abs": str(ep_dir.resolve()),
        "task": str(res.get("task") or ""),
        "seed": int(res["seed"]),
        "split": str(res.get("split") or "train"),
        "skills": bool((res.get("settings") or {}).get("skills", False)),
        "model": str((res.get("settings") or {}).get("model") or ""),
        "success": bool(res.get("success", False)),
        "progress": float(res.get("progress") or 0.0),
        "step": int(res.get("step") or 0),
        "step_limit": int(res.get("step_limit") or 600),
        "turns": int(res.get("turns") or 0),
        "cells_count": int(res.get("cells") or len(cells)),
        "end": str(res.get("end") or ""),
        "instruction": str(res.get("instruction") or ""),
        "max_clamp_force_n": float(res.get("max_clamp_force_n") or 0.0),
        "shelf_collisions": int(res.get("shelf_collisions") or 0),
        "placed_bags": res.get("placed_bags") or {},
        "abilities": res.get("abilities") or {},
        "tiled_mp4_abs": str(tiled_mp4.resolve()),
        "panel_mp4_abs": str(panel_mp4.resolve()),
        "start_head_abs": str(start_head.resolve()) if start_head else "",
        "cells": cell_summaries,
    }


def _read_all_rgb_frames(mp4_path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(mp4_path))
    out: list[np.ndarray] = []
    try:
        while True:
            ret, bgr = cap.read()
            if not ret or bgr is None:
                break
            out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return out


def render_side_by_side_comparison(
    noskills_ep_dir: Path,
    skills_ep_dir: Path,
    out_mp4: Path,
    *,
    allow_test: bool = False,
    force: bool = False,
) -> Path:
    rec_no = render_carrefour_episode_dir(noskills_ep_dir, allow_test=allow_test, force=force)
    rec_sk = render_carrefour_episode_dir(skills_ep_dir, allow_test=allow_test, force=force)
    if rec_no is None or rec_sk is None:
        raise RuntimeError(f"Missing result.json in {noskills_ep_dir} or {skills_ep_dir}")

    if not force and _valid_h264_mp4(out_mp4, (1288, 746)):
        return out_mp4

    left_frames = _read_all_rgb_frames(Path(rec_no["tiled_mp4_abs"]))
    right_frames = _read_all_rgb_frames(Path(rec_sk["tiled_mp4_abs"]))
    n_max = max(len(left_frames), len(right_frames), 30)

    header = np.zeros((44, 1288, 3), dtype=np.uint8)
    header[:] = (17, 24, 39)
    title = (
        f"COMPARE {rec_no['task']} (seed={rec_no['seed']}, split={rec_no['split'].upper()})  |  "
        f"LEFT: skills=false ({'PASS' if rec_no['success'] else 'FAIL'}, {rec_no['step']} steps)  vs  "
        f"RIGHT: skills=true ({'PASS' if rec_sk['success'] else 'FAIL'}, {rec_sk['step']} steps)"
    )
    cv2.putText(header, title[:136], (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (241, 245, 249), 1, cv2.LINE_AA)
    divider = np.full((702, 8, 3), 90, dtype=np.uint8)

    comp_frames: list[np.ndarray] = []
    for i in range(n_max):
        lf = left_frames[min(i, len(left_frames) - 1)]
        rf = right_frames[min(i, len(right_frames) - 1)]
        if lf.shape[:2] != (702, 640):
            lf = cv2.resize(lf, (640, 702))
        if rf.shape[:2] != (702, 640):
            rf = cv2.resize(rf, (640, 702))
        row = np.hstack([lf, divider, rf])
        full = np.vstack([header, row])
        assert full.shape == (746, 1288, 3), full.shape
        comp_frames.append(full)

    _encode_h264_mp4(comp_frames, out_mp4, fps=30.0)
    return out_mp4


def _rel_url(target_abs: str | Path, base_dir: Path) -> str:
    if not target_abs:
        return ""
    p = Path(target_abs)
    if not p.exists():
        return ""
    return Path(os.path.relpath(p.resolve(), start=base_dir.resolve())).as_posix()


def _relativize_records(records: list[dict[str, Any]], base_dir: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in records:
        rc = dict(r)
        rc["tiled_url"] = _rel_url(r.get("tiled_mp4_abs", ""), base_dir)
        rc["panel_url"] = _rel_url(r.get("panel_mp4_abs", ""), base_dir)
        rc["start_head_url"] = _rel_url(r.get("start_head_abs", ""), base_dir)
        cells_rel = []
        for c in r.get("cells", []):
            cc = dict(c)
            cc["head_frame_url"] = _rel_url(c.get("head_frame_abs", ""), base_dir)
            cc.pop("head_frame_abs", None)
            cells_rel.append(cc)
        rc["cells"] = cells_rel
        for k in ("episode_abs", "tiled_mp4_abs", "panel_mp4_abs", "start_head_abs"):
            rc.pop(k, None)
        out.append(rc)
    return out


def _scan_dir_episodes(
    runs_dir: Path | None,
    *,
    allow_test: bool,
    force: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if runs_dir is None or not runs_dir.is_dir():
        return [], []
    mode_a: list[dict[str, Any]] = []
    mode_b: list[dict[str, Any]] = []
    for sub in sorted(runs_dir.iterdir()):
        if not sub.is_dir():
            continue
        if sub.name == "act_episodes":
            for act_ep in sorted(sub.iterdir()):
                if act_ep.is_dir() and (act_ep / "result.json").is_file():
                    rec = render_carrefour_episode_dir(act_ep, allow_test=allow_test, force=force)
                    if rec is not None:
                        mode_b.append(rec)
            continue
        if (sub / "result.json").is_file():
            rec = render_carrefour_episode_dir(sub, allow_test=allow_test, force=force)
            if rec is not None:
                mode_a.append(rec)
    return mode_a, mode_b


def write_carrefour_explorer_html(
    explorer_out: Path,
    *,
    catalog_out: Path | None,
    mode_a_records: list[dict[str, Any]],
    mode_b_records: list[dict[str, Any]],
    paired_records: list[dict[str, Any]] | None = None,
    skills_md_dir: Path | None = None,
    freeze_json: Path | None = None,
) -> Path:
    _assert_safe_output_path(explorer_out)
    explorer_out.parent.mkdir(parents=True, exist_ok=True)
    base_dir = explorer_out.parent.resolve()

    rel_a = _relativize_records(mode_a_records, base_dir)
    rel_b = _relativize_records(mode_b_records, base_dir)

    skills_map: dict[str, str] = {}
    if skills_md_dir and skills_md_dir.is_dir():
        for md in sorted(skills_md_dir.glob("*.md")):
            if md.name.lower() != "readme.md":
                skills_map[md.stem] = md.read_text(encoding="utf-8")

    freeze_data: dict[str, Any] = {}
    if freeze_json and freeze_json.is_file():
        try:
            freeze_data = json.loads(freeze_json.read_text(encoding="utf-8"))
        except Exception:
            freeze_data = {}

    catalog = {
        "explorer": explorer_out.name,
        "mode_a_count": len(rel_a),
        "mode_b_count": len(rel_b),
        "paired_count": len(paired_records or []),
        "mode_a_episodes": rel_a,
        "mode_b_episodes": rel_b,
        "paired_comparisons": paired_records or [],
        "skills_markdown": skills_map,
        "freeze_attestation": freeze_data,
    }
    cat_path = catalog_out or explorer_out.with_name(f"{explorer_out.stem}_catalog.json")
    _assert_safe_output_path(cat_path)
    cat_path.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")

    def _render_ep_card(r: dict[str, Any], idx: int, prefix: str) -> str:
        t_url = html.escape(r["tiled_url"])
        p_url = html.escape(r["panel_url"])
        pass_cls = "pass" if r["success"] else "fail"
        pass_txt = "PASS" if r["success"] else f"FAIL ({html.escape(r['end'])})"
        cells_html = []
        for c in r.get("cells", []):
            img_tag = (
                f"<img src='{html.escape(c['head_frame_url'])}' loading='lazy' style='max-width:220px;border-radius:4px;margin-top:6px;'>"
                if c.get("head_frame_url")
                else ""
            )
            err_block = (
                f"<pre class='err'>{html.escape(str(c['error']))}</pre>"
                if c.get("error")
                else ""
            )
            cells_html.append(
                f"<div class='cell-box'>"
                f"<div class='cell-hdr'>Cell #{c['cell']} (Turn {c.get('turn')}) · steps {c.get('step_before')}→{c.get('step_after')} · {c.get('seconds')}s</div>"
                f"<pre class='code'>{html.escape(c.get('code') or '')}</pre>"
                f"<pre class='out'>{html.escape(c.get('output') or '')}</pre>"
                f"{err_block}{img_tag}"
                f"</div>"
            )
        vid_id = f"vid_{prefix}_{idx}"
        return (
            f"<div class='card' data-task='{html.escape(r['task'])}' data-split='{html.escape(r['split'])}'>"
            f"<div class='card-hdr'>"
            f"<h3>{html.escape(r['task'])} <span class='seed'>s{r['seed']}</span> "
            f"<span class='split-pill'>{html.escape(r['split'].upper())}</span> "
            f"<span class='skills-pill'>skills={'ON' if r['skills'] else 'OFF'}</span> "
            f"<span class='status-pill {pass_cls}'>{pass_txt}</span></h3>"
            f"<div class='meta'>Steps: {r['step']}/{r['step_limit']} · Turns: {r['turns']} · "
            f"Max Force: {r['max_clamp_force_n']:.1f} N · Collisions: {r['shelf_collisions']}</div>"
            f"<p class='instr'>{html.escape(r['instruction'])}</p>"
            f"<div class='btn-row'>"
            f"<button type='button' onclick=\"switchVid('{vid_id}', '{t_url}')\">Tiled (640×702)</button>"
            f"<button type='button' onclick=\"switchVid('{vid_id}', '{p_url}')\">4-Panel HUD (1920×1080)</button>"
            f"</div>"
            f"</div>"
            f"<video id='{vid_id}' controls preload='metadata' data-video-path='{t_url}' style='max-width:100%;max-height:540px;'>"
            f"<source src='{t_url}#t=0.2' type='video/mp4'>"
            f"</video>"
            f"<details class='repl-details'><summary>Inspect {len(r.get('cells', []))} REPL Cells & Tool Outputs</summary>"
            f"{''.join(cells_html)}</details>"
            f"</div>"
        )

    paired_html = ""
    if paired_records:
        p_cards = []
        for pr in paired_records:
            c_url = html.escape(pr["comparison_url"])
            p_cards.append(
                f"<div class='card'>"
                f"<h3>{html.escape(pr['task'])} · seed s{pr['seed']} "
                f"<span class='split-pill'>{html.escape(pr['split'].upper())}</span> "
                f"<span class='status-pill'>No-Skills: {'PASS' if pr['noskills_success'] else 'FAIL'} → Skills: {'PASS' if pr['skills_success'] else 'FAIL'}</span></h3>"
                f"<video controls preload='metadata' data-video-path='{c_url}' style='max-width:100%;'>"
                f"<source src='{c_url}#t=0.2' type='video/mp4'></video>"
                f"</div>"
            )
        paired_html = f"<section id='tab-paired'><h2>Side-by-Side Comparisons ({len(paired_records)})</h2><div class='grid single'>{''.join(p_cards)}</div></section>"

    mode_a_cards = "".join(_render_ep_card(r, i, "a") for i, r in enumerate(rel_a))
    mode_b_cards = "".join(_render_ep_card(r, i, "b") for i, r in enumerate(rel_b))
    pass_a = sum(1 for r in rel_a if r["success"])

    paired_tab_btn = (
        "<button type=\"button\" onclick=\"showSection('tab-paired')\">Side-by-Side Comparisons</button>"
        if paired_records
        else ""
    )
    safe_json = json.dumps(catalog).replace("</script>", "\\u003c/script>")

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HexaShell × Carrefour G2 Rollout Explorer</title>
<style>
body {{ font-family: system-ui, -apple-system, sans-serif; margin: 0; padding: 24px; background: #0b0f17; color: #e2e8f0; }}
header {{ margin-bottom: 24px; border-bottom: 1px solid #1e293b; padding-bottom: 16px; }}
h1 {{ margin: 0 0 8px 0; font-size: 1.5rem; color: #f8fafc; }}
.summary {{ color: #94a3b8; font-size: 0.95rem; }}
.tabs {{ display: flex; gap: 10px; margin: 16px 0; }}
.tabs button, .btn-row button {{ background: #1e293b; color: #e2e8f0; border: 1px solid #334155; border-radius: 6px; padding: 6px 12px; cursor: pointer; font-size: 0.85rem; }}
.tabs button:hover, .btn-row button:hover {{ background: #334155; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(560px, 1fr)); gap: 20px; }}
.grid.single {{ grid-template-columns: 1fr; }}
.card {{ background: #111827; border: 1px solid #1f2937; border-radius: 10px; padding: 16px; }}
.card h3 {{ margin: 0 0 6px 0; font-size: 1.05rem; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
.seed {{ color: #38bdf8; font-family: monospace; }}
.split-pill {{ background: #065f46; color: #d1fae5; padding: 2px 8px; border-radius: 4px; font-size: 0.75rem; }}
.skills-pill {{ background: #374151; color: #f3f4f6; padding: 2px 8px; border-radius: 4px; font-size: 0.75rem; }}
.status-pill {{ padding: 2px 8px; border-radius: 4px; font-size: 0.75rem; font-weight: 600; }}
.status-pill.pass {{ background: #14532d; color: #86efac; }}
.status-pill.fail {{ background: #7f1d1d; color: #fca5a5; }}
.meta {{ font-size: 0.82rem; color: #94a3b8; font-family: monospace; margin-bottom: 6px; }}
.instr {{ font-size: 0.88rem; color: #cbd5e1; margin: 6px 0 10px 0; }}
.btn-row {{ display: flex; gap: 8px; margin-bottom: 10px; }}
video {{ background: #000; border-radius: 6px; border: 1px solid #1e293b; display: block; }}
.repl-details {{ margin-top: 12px; font-size: 0.85rem; }}
.repl-details summary {{ cursor: pointer; color: #93c5fd; font-weight: 500; }}
.cell-box {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 6px; padding: 10px; margin-top: 8px; }}
.cell-hdr {{ font-family: monospace; color: #38bdf8; margin-bottom: 6px; font-size: 0.8rem; }}
pre {{ white-space: pre-wrap; word-break: break-word; margin: 4px 0; padding: 8px; border-radius: 4px; font-size: 0.78rem; }}
pre.code {{ background: #020617; color: #e2e8f0; border: 1px solid #1e293b; }}
pre.out {{ background: #091510; color: #a7f3d0; }}
pre.err {{ background: #250b0e; color: #fecaca; }}
</style>
</head>
<body>
<header>
  <h1>HexaShell × Carrefour AgiBot G2 Rollout Explorer</h1>
  <div class="summary">Mode A (T1..T6) Episodes: <b>{pass_a}/{len(rel_a)} PASS</b> · Mode B (/act) Episodes: <b>{len(rel_b)}</b> · All videos H.264 yuv420p +faststart</div>
  <div class="tabs">
    <button type="button" onclick="showSection('sec-a')">Mode A (T1..T6) Episodes ({len(rel_a)})</button>
    <button type="button" onclick="showSection('sec-b')">Mode B (/act) Episodes ({len(rel_b)})</button>
    {paired_tab_btn}
  </div>
</header>
{paired_html}
<section id="sec-a">
  <h2>Mode A (T1..T6) Episodes ({len(rel_a)})</h2>
  <div class="grid">{mode_a_cards}</div>
</section>
<section id="sec-b" style="display:none;">
  <h2>Mode B (/act) Episodes ({len(rel_b)})</h2>
  <div class="grid">{mode_b_cards}</div>
</section>
<script>
const CATALOG = {safe_json};
function showSection(id) {{
  for (const sid of ['sec-a', 'sec-b', 'tab-paired']) {{
    const el = document.getElementById(sid);
    if (el) el.style.display = (sid === id) ? 'block' : 'none';
  }}
}}
function switchVid(vidId, relUrl) {{
  const v = document.getElementById(vidId);
  if (!v || !relUrl) return;
  v.setAttribute('data-video-path', relUrl);
  v.src = relUrl + '#t=0.2';
  v.load();
}}
document.querySelectorAll('video').forEach((v) => {{
  v.addEventListener('loadedmetadata', () => {{
    if (v.currentTime < 0.05 && v.duration > 0.25) {{
      try {{ v.currentTime = 0.2; }} catch (_e) {{}}
    }}
  }}, {{ once: true }});
}});
</script>
</body>
</html>
"""
    explorer_out.write_text(doc, encoding="utf-8")
    return explorer_out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Render browser-playable H.264 Carrefour rollout MP4s, side-by-side comparisons, and HTML explorers."
    )
    ap.add_argument("--runs-dir", type=Path, default=None, help="Single Carrefour runs directory (Stage 1 or Stage 2)")
    ap.add_argument("--noskills-dir", type=Path, default=None, help="Held-out or train noskills runs directory")
    ap.add_argument("--skills-dir", type=Path, default=None, help="Held-out or train skills runs directory")
    ap.add_argument("--comparisons-out", type=Path, default=None, help="Output directory for comparison_<task>_s<seed>.mp4")
    ap.add_argument("--train-noskills-dir", type=Path, default=None)
    ap.add_argument("--train-skills-dir", type=Path, default=None)
    ap.add_argument("--skills-md-dir", type=Path, default=None, help="Optional skills/carrefour directory")
    ap.add_argument("--freeze-json", type=Path, default=None, help="Optional carrefour_manifest_freeze.json path")
    ap.add_argument("--explorer-out", type=Path, default=None, help="Output standalone HTML explorer path")
    ap.add_argument("--catalog-out", type=Path, default=None, help="Optional JSON catalog path")
    ap.add_argument("--allow-test", action="store_true", help="Required safety flag to render held-out test seeds (0, 1, 2)")
    ap.add_argument("--force", action="store_true", help="Re-encode MP4s even if valid H.264 outputs already exist")
    args = ap.parse_args(argv)

    if args.runs_dir is None and args.noskills_dir is None and args.skills_dir is None:
        ap.error("Provide --runs-dir or (--noskills-dir and --skills-dir)")

    _assert_safe_output_path(args.explorer_out)
    _assert_safe_output_path(args.catalog_out)

    mode_a_all: list[dict[str, Any]] = []
    mode_b_all: list[dict[str, Any]] = []
    paired_records: list[dict[str, Any]] = []

    if args.runs_dir is not None:
        ma, mb = _scan_dir_episodes(args.runs_dir, allow_test=args.allow_test, force=args.force)
        mode_a_all.extend(ma)
        mode_b_all.extend(mb)
        manifest_dir = args.runs_dir.resolve()
        manifest_rels = _relativize_records(ma, manifest_dir)
        (args.runs_dir / "video_manifest.json").write_text(
            json.dumps(manifest_rels, indent=2) + "\n", encoding="utf-8"
        )

    if args.noskills_dir is not None or args.skills_dir is not None:
        ma_no, mb_no = _scan_dir_episodes(args.noskills_dir, allow_test=args.allow_test, force=args.force)
        ma_sk, mb_sk = _scan_dir_episodes(args.skills_dir, allow_test=args.allow_test, force=args.force)
        mode_a_all.extend(ma_no + ma_sk)
        mode_b_all.extend(mb_no + mb_sk)

        if args.comparisons_out is not None and ma_no and ma_sk:
            args.comparisons_out.mkdir(parents=True, exist_ok=True)
            by_key_no = {(r["task"], r["seed"]): r for r in ma_no}
            by_key_sk = {(r["task"], r["seed"]): r for r in ma_sk}
            base_for_rel = (args.explorer_out.parent if args.explorer_out else args.comparisons_out).resolve()
            for (task, seed), r_no in sorted(by_key_no.items()):
                r_sk = by_key_sk.get((task, seed))
                if r_sk is None:
                    continue
                comp_mp4 = args.comparisons_out / f"comparison_{task}_s{seed}.mp4"
                render_side_by_side_comparison(
                    Path(r_no["episode_abs"]),
                    Path(r_sk["episode_abs"]),
                    comp_mp4,
                    allow_test=args.allow_test,
                    force=args.force,
                )
                paired_records.append(
                    {
                        "task": task,
                        "seed": seed,
                        "split": r_no["split"],
                        "noskills_success": r_no["success"],
                        "skills_success": r_sk["success"],
                        "comparison_url": _rel_url(comp_mp4, base_for_rel),
                    }
                )

    for extra_dir in (args.train_noskills_dir, args.train_skills_dir):
        if extra_dir is not None and extra_dir.is_dir():
            ma_e, mb_e = _scan_dir_episodes(extra_dir, allow_test=False, force=False)
            mode_a_all.extend(ma_e)
            mode_b_all.extend(mb_e)

    if args.explorer_out is not None:
        write_carrefour_explorer_html(
            args.explorer_out,
            catalog_out=args.catalog_out,
            mode_a_records=mode_a_all,
            mode_b_records=mode_b_all,
            paired_records=paired_records,
            skills_md_dir=args.skills_md_dir,
            freeze_json=args.freeze_json,
        )
        print(f"[render_carrefour_videos] wrote explorer {args.explorer_out} (Mode A={len(mode_a_all)}, Mode B={len(mode_b_all)})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
