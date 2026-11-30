#!/usr/bin/env python3
"""Render tiled MP4 rollout videos and an HTML review gallery from HexaShell GenieSim episode dirs.

Training/Validation Isolation Rule:
- Strictly verifies that every episode directory belongs to the 'train' or 'val' split
  (via protocol.assert_split_allowed). Aborts immediately if a 'test' instance is encountered.

Usage:
    python scripts/render_episode_videos.py \
        --runs-dir runs/geniesim_phase2_noskills \
        --demo-dir runs/geniesim_demo_keyframes
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hexashell.benches.geniesim import protocol as P


def _draw_banner(canvas: np.ndarray, lines: list[str], *, split: str) -> np.ndarray:
    h, w = canvas.shape[:2]
    banner_h = 24 * max(1, len(lines)) + 10
    banner = np.zeros((banner_h, w, 3), dtype=np.uint8)
    banner[:] = (28, 32, 42)
    badge_color = (40, 170, 80) if split == "train" else ((180, 70, 210) if split == "test" else (210, 140, 30))
    cv2.rectangle(banner, (w - 130, 5), (w - 8, 29), badge_color, -1)
    cv2.putText(
        banner,
        f"SPLIT: {split.upper()}",
        (w - 122, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    for i, text in enumerate(lines):
        cv2.putText(
            banner,
            text[:82],
            (10, 20 + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
    return np.vstack([banner, canvas])


def _tile_three(head: np.ndarray, left: np.ndarray, right: np.ndarray, target_h: int = 360) -> np.ndarray:
    """Arrange head camera on top (full 640px width) and left_wrist | right_wrist below it."""
    total_w = 640
    head_h = 400
    wrist_w = (total_w - 4) // 2  # 318
    wrist_h = 240

    def _fit(im: np.ndarray, w_out: int, h_out: int, label: str) -> np.ndarray:
        if im is None or im.size == 0:
            out = np.zeros((h_out, w_out, 3), dtype=np.uint8)
        else:
            out = cv2.resize(im, (w_out, h_out), interpolation=cv2.INTER_AREA)
        cv2.rectangle(out, (4, 4), (4 + len(label) * 8 + 8, 22), (15, 23, 42), -1)
        cv2.putText(out, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (147, 197, 253), 1, cv2.LINE_AA)
        return out

    im_h = _fit(head, total_w, head_h, "head")
    im_l = _fit(left, wrist_w, wrist_h, "left_wrist")
    im_r = _fit(right, wrist_w, wrist_h, "right_wrist")
    v_sep = np.full((wrist_h, 4, 3), 200, dtype=np.uint8)
    h_sep = np.full((4, total_w, 3), 200, dtype=np.uint8)
    bottom_row = np.hstack([im_l, v_sep, im_r])
    return np.vstack([im_h, h_sep, bottom_row])


def render_episode_dir(ep_dir: Path, *, allow_val: bool = True, allow_test: bool = False) -> dict[str, Any] | None:
    res_path = ep_dir / "result.json"
    if not res_path.exists():
        return None
    res = json.loads(res_path.read_text(encoding="utf-8"))
    task = str(res.get("task") or res.get("sub_task_name") or "")
    sub_task = str(res.get("sub_task_name") or task)
    raw_iid = res.get("scene_instance_id", 0)
    if isinstance(raw_iid, bool) or raw_iid is None:
        raise ValueError(f"scene_instance_id must be int, not {type(raw_iid).__name__}")
    iid = int(raw_iid)
    actual_split = P.instance_split(task, iid)
    raw_split = str(res.get("split") or "").strip()
    if raw_split:
        if raw_split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train', 'val', or 'test', got {raw_split!r}")
        if raw_split != actual_split:
            raise RuntimeError(
                f"SPLIT GUARD VIOLATION: result.json split={raw_split!r} contradicts "
                f"instance_split({task!r}, {iid})={actual_split!r}"
            )
    split = raw_split or actual_split

    # Hard split guardrail: abort immediately if any test-split instance is passed unless allow_test=True
    if allow_test and split == "test":
        P.assert_split_allowed("test", task, iid)
    else:
        P.assert_split_allowed("train", task, iid, allow_val_in_train=allow_val)

    cells_path = ep_dir / "cells.jsonl"
    cells = (
        [json.loads(line) for line in cells_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if cells_path.exists()
        else []
    )

    frames_dir = ep_dir / "frames"
    pics_dir = ep_dir / "pictures"

    # Collect frame triplets (start pictures + after each moving cell + look pictures)
    slides: list[tuple[np.ndarray, list[str]]] = []

    def _read_rgb(p: Path | None) -> np.ndarray:
        if p is None or not p.exists():
            return np.zeros((360, 480, 3), dtype=np.uint8)
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        return np.zeros((360, 480, 3), dtype=np.uint8) if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # Start pictures
    start_pics = {}
    if pics_dir.exists():
        for cam in ("head", "left_wrist", "right_wrist"):
            matches = list(pics_dir.glob(f"*_start_{cam}.*"))
            if matches:
                start_pics[cam] = _read_rgb(matches[0])
    if start_pics:
        tiled = _tile_three(
            start_pics.get("head"),
            start_pics.get("left_wrist"),
            start_pics.get("right_wrist"),
        )
        slides.append((
            tiled,
            [
                f"{sub_task} | instance={iid} | step=0/{res.get('step_limit')} | START",
                f"Instruction: {res.get('instruction', '')}",
            ],
        ))

    for c in cells:
        c_num = int(c.get("cell", 0))
        step_after = c.get("step_after")
        out_line = (c.get("output") or "").strip().splitlines()
        out_summary = out_line[-1] if out_line else "(no output)"
        if c.get("error"):
            out_summary = f"ERROR: {c['error'].splitlines()[-1]}"

        f_head = frames_dir / f"cell{c_num:03d}_head.jpg"
        f_left = frames_dir / f"cell{c_num:03d}_left_wrist.jpg"
        f_right = frames_dir / f"cell{c_num:03d}_right_wrist.jpg"
        if f_head.exists() or f_left.exists() or f_right.exists():
            tiled = _tile_three(_read_rgb(f_head), _read_rgb(f_left), _read_rgb(f_right))
            slides.append((
                tiled,
                [
                    f"{sub_task} | instance={iid} | cell={c_num} | step={step_after}/{res.get('step_limit')} | calls={len(c.get('calls', []))}",
                    f"Result: {out_summary}",
                ],
            ))

    out_mp4 = ep_dir / "rollout_tiled.mp4"
    w_head = ep_dir / "head.webm"
    w_left = ep_dir / "left_wrist.webm"
    w_right = ep_dir / "right_wrist.webm"
    if not (w_head.exists() and w_left.exists() and w_right.exists()):
        genie_out = ep_dir.parent / "geniesim_output"
        if genie_out.exists():
            matches = list(genie_out.glob(f"**/{sub_task}/head.webm"))
            if matches:
                wdir = matches[-1].parent
                if (wdir / "head.webm").exists() and (wdir / "hand_left.webm").exists() and (wdir / "hand_right.webm").exists():
                    w_head = wdir / "head.webm"
                    w_left = wdir / "hand_left.webm"
                    w_right = wdir / "hand_right.webm"
    if w_head.exists() and w_left.exists() and w_right.exists():
        # Render smooth 30Hz continuous side-by-side rollout (left_wrist | head | right_wrist),
        # trimming out motionless dead-air frames recorded while waiting for LLM HTTP inference
        # (keeping every moving frame plus at most 8 frames / 0.27s per pause).
        caps = [cv2.VideoCapture(str(p)) for p in (w_left, w_head, w_right)]
        tmp_mp4 = ep_dir / "rollout_tiled_raw.mp4"
        writer = None
        prev_small = None
        idle_run = 0
        kept_frames = 0
        while True:
            rets_frames = [c.read() for c in caps]
            if not all(r and f is not None for r, f in rets_frames):
                break
            fl, fh_im, fr = (
                cv2.cvtColor(rets_frames[0][1], cv2.COLOR_BGR2RGB),
                cv2.cvtColor(rets_frames[1][1], cv2.COLOR_BGR2RGB),
                cv2.cvtColor(rets_frames[2][1], cv2.COLOR_BGR2RGB),
            )
            small = np.hstack([
                cv2.resize(fl, (160, 120)),
                cv2.resize(fh_im, (160, 120)),
                cv2.resize(fr, (160, 120)),
            ]).astype(np.int16)
            if prev_small is not None:
                diff = float(np.mean(np.abs(small - prev_small)))
                if diff < 0.22:
                    idle_run += 1
                else:
                    idle_run = 0
            prev_small = small
            if idle_run > 8:
                continue
            tiled = _tile_three(fh_im, fl, fr, target_h=360)
            framed = _draw_banner(
                tiled,
                [
                    f"{sub_task} | instance={iid} | steps={res.get('step')}/{res.get('step_limit')} | 30Hz Continuous Rollout (LLM wait pauses trimmed)",
                    f"Instruction: {res.get('instruction', '')}",
                ],
                split=split,
            )
            if framed.shape[0] % 2 != 0:
                framed = np.vstack([framed, np.zeros((1, framed.shape[1], 3), dtype=np.uint8)])
            if framed.shape[1] % 2 != 0:
                framed = np.hstack([framed, np.zeros((framed.shape[0], 1, 3), dtype=np.uint8)])
            bgr = cv2.cvtColor(framed, cv2.COLOR_RGB2BGR)
            if writer is None:
                vh, vw = bgr.shape[:2]
                writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (vw, vh))
            writer.write(bgr)
            kept_frames += 1
        for c in caps:
            c.release()
        if writer is not None:
            writer.release()
            if shutil.which("ffmpeg"):
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-loglevel", "error",
                        "-i", str(tmp_mp4),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        str(out_mp4),
                    ],
                    check=True,
                )
                tmp_mp4.unlink(missing_ok=True)
            else:
                tmp_mp4.replace(out_mp4)
            print(f"  [30Hz trimmed] kept {kept_frames} active frames ({kept_frames/30:.1f}s) -> {out_mp4.name}")
    else:
        if not slides:
            return None

        # Normalize widths across slides (ensure even dimensions for yuv420p H.264)
        max_w = max(s[0].shape[1] for s in slides)
        if max_w % 2 != 0:
            max_w += 1
        frames_bgr: list[np.ndarray] = []
        for img_rgb, text_lines in slides:
            if img_rgb.shape[1] < max_w:
                pad = np.zeros((img_rgb.shape[0], max_w - img_rgb.shape[1], 3), dtype=np.uint8)
                img_rgb = np.hstack([img_rgb, pad])
            framed = _draw_banner(img_rgb, text_lines, split=split)
            if framed.shape[0] % 2 != 0:
                framed = np.vstack([framed, np.zeros((1, framed.shape[1], 3), dtype=np.uint8)])
            bgr = cv2.cvtColor(framed, cv2.COLOR_RGB2BGR)
            frames_bgr.extend([bgr] * 10)

        tmp_mp4 = ep_dir / "rollout_tiled_raw.mp4"
        fh, fw = frames_bgr[0].shape[:2]
        writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (fw, fh))
        for frame in frames_bgr:
            writer.write(frame)
        writer.release()

        if shutil.which("ffmpeg"):
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-i", str(tmp_mp4),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(out_mp4),
                ],
                check=True,
            )
            tmp_mp4.unlink(missing_ok=True)
        else:
            tmp_mp4.replace(out_mp4)

    # Locate matching GenieSim WebM recordings (either directly inside ep_dir or under runs_dir/geniesim_output)
    webm_rels: dict[str, str] = {}
    for cam_key, fn in (("head", "head.webm"), ("left_wrist", "left_wrist.webm"), ("right_wrist", "right_wrist.webm")):
        wf = ep_dir / fn
        if wf.exists():
            webm_rels[cam_key] = str(wf.relative_to(ep_dir.parent))
    if not webm_rels:
        genie_out = ep_dir.parent / "geniesim_output"
        if genie_out.exists():
            matches = list(genie_out.glob(f"**/{sub_task}/head.webm"))
            if matches:
                wdir = matches[0].parent
                for cam_key, cam_name in (("head", "head"), ("left_wrist", "hand_left"), ("right_wrist", "hand_right")):
                    wf = wdir / f"{cam_name}.webm"
                    if wf.exists():
                        webm_rels[cam_key] = str(wf.relative_to(ep_dir.parent))

    return {
        "episode_dir": ep_dir.name,
        "video_path": str(out_mp4),
        "webm_paths": webm_rels,
        "sub_task": sub_task,
        "scene_instance_id": iid,
        "split": split,
        "success": res.get("success"),
        "progress": res.get("progress"),
        "step": res.get("step"),
        "step_limit": res.get("step_limit"),
        "end": res.get("end"),
        "turns": res.get("turns"),
        "cells": res.get("cells"),
        "instruction": res.get("instruction"),
    }


def transcode_demo_videos(runs_dir: Path, demo_dir: Path | None) -> dict[str, list[str]]:
    """Transcode sample HEVC demo MP4s into browser-playable H.264 MP4s inside runs_dir/demo_videos_h264/."""
    out_map: dict[str, list[str]] = {}
    if not demo_dir or not (demo_dir / "index.json").exists():
        return out_map
    demo_idx = json.loads((demo_dir / "index.json").read_text(encoding="utf-8"))
    dst_root = runs_dir / "demo_videos_h264"
    dst_root.mkdir(parents=True, exist_ok=True)

    for ds, info in sorted(demo_idx.items()):
        ds_out = dst_root / ds
        ds_out.mkdir(parents=True, exist_ok=True)
        rels: list[str] = []
        # Find local demo videos under demo_dir/demo_videos/<ds>/
        local_ds_dir = demo_dir / "demo_videos" / ds
        src_files = sorted(local_ds_dir.glob("*.mp4"))[:2] if local_ds_dir.exists() else []
        for src in src_files:
            dst = ds_out / src.name
            if not dst.exists() and shutil.which("ffmpeg"):
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-loglevel", "error",
                        "-i", str(src),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        str(dst),
                    ],
                    check=False,
                )
            if dst.exists():
                rels.append(str(dst.relative_to(runs_dir)))
        out_map[ds] = rels
    return out_map


def write_gallery_html(runs_dir: Path, records: list[dict[str, Any]], demo_dir: Path | None = None) -> Path:
    gallery_path = runs_dir / "review_gallery.html"
    demo_h264_map = transcode_demo_videos(runs_dir, demo_dir)
    rows_html = []
    for r in records:
        rel_vid = Path(r["video_path"]).relative_to(runs_dir)
        badge = "PASS" if r.get("success") else ("END: " + str(r.get("end")))
        prog_str = f" | Progress: {float(r['progress']):.3f}" if r.get("progress") is not None else ""
        webm_html = ""
        if r.get("webm_paths"):
            w_items = []
            for cam, wrel in r["webm_paths"].items():
                w_items.append(
                    f"<div style='display:inline-block;margin-right:12px;vertical-align:top;'>"
                    f"<div style='font-size:0.85em;color:#88c0d0;margin-top:6px;'>Continuous 30Hz {html.escape(cam)}.webm</div>"
                    f"<video controls preload='metadata' width='360'><source src='{html.escape(wrel)}' type='video/webm'></video>"
                    f"</div>"
                )
            webm_html = "<details style='margin-top:10px;'><summary style='cursor:pointer;color:#88c0d0;'>Show continuous 30Hz GenieSim camera recordings (.webm)</summary>" + "".join(w_items) + "</details>"
        rows_html.append(
            f"<div class='card'>"
            f"<h3>{html.escape(r['sub_task'])} — instance {r['scene_instance_id']} "
            f"<span class='split'>{html.escape(r['split'].upper())}</span> "
            f"<span class='badge'>{html.escape(badge)}{html.escape(prog_str)}</span></h3>"
            f"<p><b>Instruction:</b> {html.escape(str(r.get('instruction') or ''))}</p>"
            f"<p>Steps: {r.get('step')}/{r.get('step_limit')} | Turns: {r.get('turns')} | Cells: {r.get('cells')}</p>"
            f"<div style='font-size:0.85em;color:#a3be8c;'>HexaShell Cell-by-Cell Tiled Rollout (left_wrist | head | right_wrist + SAM3 overlays):</div>"
            f"<video controls preload='metadata' width='960'><source src='{html.escape(str(rel_vid))}' type='video/mp4'></video>"
            f"{webm_html}"
            f"</div>"
        )

    demo_html = ""
    if demo_dir and (demo_dir / "index.json").exists():
        demo_idx = json.loads((demo_dir / "index.json").read_text(encoding="utf-8"))
        demo_cards = []
        for ds, info in sorted(demo_idx.items()):
            h264_rels = demo_h264_map.get(ds) or []
            vid_tags = "".join(
                f"<video controls preload='metadata' width='420' style='margin-right:12px;'><source src='{html.escape(rel)}' type='video/mp4'></video>"
                for rel in h264_rels
            )
            demo_cards.append(
                f"<div class='card'>"
                f"<h3>Dataset Demo: {html.escape(ds)} <span class='split'>TRAIN DEMO</span> "
                f"<span class='badge'>{info.get('demos_analyzed')} demos | frames {info.get('frames_range')}</span></h3>"
                f"{vid_tags}"
                f"</div>"
            )
        demo_html = "<h2>Training Dataset Demonstrations (GenieSim3.0-Dataset — H.264 Browser Playable)</h2>" + "".join(demo_cards)

    doc = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>HexaShell GenieSim Training Review Gallery</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 24px; background: #11151c; color: #e5e9f0; }}
.card {{ background: #1b222d; border: 1px solid #2e3846; border-radius: 8px; padding: 16px; margin-bottom: 20px; }}
.split {{ background: #2a7b4c; color: #fff; padding: 2px 8px; border-radius: 4px; font-size: 0.8em; margin-left: 8px; }}
.badge {{ background: #3b4252; color: #eceff4; padding: 2px 8px; border-radius: 4px; font-size: 0.8em; margin-left: 8px; }}
video {{ border-radius: 6px; margin-top: 8px; background: #000; }}
</style>
</head>
<body>
<h1>HexaShell × GenieSim 3.5/3.6 Training Rollout Review Gallery</h1>
{demo_html}
<h2>Rollout Episodes ({len(records)})</h2>
{''.join(rows_html)}
</body>
</html>
"""
    gallery_path.write_text(doc, encoding="utf-8")
    return gallery_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render tiled MP4 rollout videos and HTML gallery for GenieSim runs.")
    ap.add_argument("--runs-dir", required=True, help="Directory containing HexaShell episode subfolders")
    ap.add_argument("--demo-dir", default="", help="Optional directory from extract_demo_keyframes.py")
    ap.add_argument("--allow-test", action="store_true", help="Allow rendering Phase 4 held-out test split episodes")
    args = ap.parse_args(argv)

    runs_dir = Path(args.runs_dir)
    records = []
    for sub in sorted(runs_dir.iterdir()):
        if sub.is_dir() and (sub / "result.json").exists():
            rec = render_episode_dir(sub, allow_test=args.allow_test)
            if rec is not None:
                records.append(rec)
                print(
                    f"[render_episode_videos] {rec['episode_dir']} -> {rec['video_path']} "
                    f"(split={rec['split']}, steps={rec['step']}/{rec['step_limit']})"
                )

    demo_dir = Path(args.demo_dir) if args.demo_dir else None
    gallery = write_gallery_html(runs_dir, records, demo_dir=demo_dir)
    (runs_dir / "video_manifest.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(f"[render_episode_videos] wrote {gallery} ({len(records)} videos)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
