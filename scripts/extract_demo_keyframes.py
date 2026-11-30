#!/usr/bin/env python3
"""Extract quantitative G2 demonstration keyframes and sample training demo MP4s from GenieSim3.0-Dataset.

Training-Isolation Rule:
- Reads ONLY from the public LeRobot v2.1 training dataset (/mnt/disks/agibot/datasets/manipulation/<task>).
- Never touches any benchmark test split or held-out evaluation recordings.

Usage:
    python scripts/extract_demo_keyframes.py \
        --dataset-root /mnt/disks/agibot/datasets/manipulation \
        --output-dir runs/geniesim_demo_keyframes \
        --max-episodes 20 \
        --videos-per-task 5
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hexashell.benches.geniesim import protocol as P
from hexashell.benches.geniesim.rig import quat_xyzw_to_mat, tcp_from_wrist, to_hexashell_opening


def _pose_to_tcp(pos_xyz: list[float], quat_xyzw: list[float]) -> dict[str, Any]:
    w_mat = np.eye(4)
    w_mat[:3, :3] = quat_xyzw_to_mat(quat_xyzw)
    w_mat[:3, 3] = np.asarray(pos_xyz, dtype=float)
    tcp_xyz, angles, _ = tcp_from_wrist(w_mat)
    return {
        "wrist_xyz": [round(float(v), 4) for v in pos_xyz],
        "tcp_xyz": [round(float(v), 4) for v in tcp_xyz],
        "angles_deg": [round(float(v), 1) for v in angles],
    }


def analyze_parquet(parquet_path: Path) -> dict[str, Any]:
    tbl = pq.read_table(parquet_path, columns=["observation.state", "action", "frame_index", "timestamp"])
    states = [row.as_py() for row in tbl["observation.state"]]
    n_frames = len(states)
    if n_frames == 0:
        return {"frames": 0, "events": []}

    left_open = [to_hexashell_opening(s[0]) for s in states]
    right_open = [to_hexashell_opening(s[1]) for s in states]

    def extract_frame(idx: int, tag: str) -> dict[str, Any]:
        s = states[idx]
        l_pose = _pose_to_tcp(s[2:5], s[8:12])
        r_pose = _pose_to_tcp(s[5:8], s[12:16])
        waist = [round(float(v), 4) for v in s[61:66]]
        return {
            "frame": int(idx),
            "tag": tag,
            "left_opening": round(left_open[idx], 3),
            "right_opening": round(right_open[idx], 3),
            "left": l_pose,
            "right": r_pose,
            "waist_rad": waist,
            "waist_pitch_deg": round(math.degrees(waist[3]), 1),
            "waist_yaw_deg": round(math.degrees(waist[4]), 1),
        }

    events: list[dict[str, Any]] = [extract_frame(0, "start")]
    last_l_closed = left_open[0] < 0.75
    last_r_closed = right_open[0] < 0.75

    for idx in range(1, n_frames):
        l_closed = left_open[idx] < 0.75
        r_closed = right_open[idx] < 0.75
        if l_closed != last_l_closed:
            events.append(extract_frame(idx, "left_close" if l_closed else "left_open"))
            last_l_closed = l_closed
        if r_closed != last_r_closed:
            events.append(extract_frame(idx, "right_close" if r_closed else "right_open"))
            last_r_closed = r_closed

    # Also capture min-Z and max-Z keyframes for whichever arm was active
    l_zs = [_pose_to_tcp(s[2:5], s[8:12])["tcp_xyz"][2] for s in states]
    r_zs = [_pose_to_tcp(s[5:8], s[12:16])["tcp_xyz"][2] for s in states]
    l_span = max(l_zs) - min(l_zs)
    r_span = max(r_zs) - min(r_zs)
    if l_span >= 0.04:
        events.append(extract_frame(int(np.argmin(l_zs)), "left_lowest_z"))
        events.append(extract_frame(int(np.argmax(l_zs)), "left_highest_z"))
    if r_span >= 0.04:
        events.append(extract_frame(int(np.argmin(r_zs)), "right_lowest_z"))
        events.append(extract_frame(int(np.argmax(r_zs)), "right_highest_z"))

    events.append(extract_frame(n_frames - 1, "end"))
    events.sort(key=lambda e: e["frame"])

    active_arms = []
    if l_span >= 0.04 or any(o < 0.85 for o in left_open):
        active_arms.append("left")
    if r_span >= 0.04 or any(o < 0.85 for o in right_open):
        active_arms.append("right")

    return {
        "episode_file": parquet_path.name,
        "frames": n_frames,
        "duration_s": round(n_frames / 30.0, 1),
        "active_arms": active_arms,
        "left_z_range": [round(min(l_zs), 4), round(max(l_zs), 4)],
        "right_z_range": [round(min(r_zs), 4), round(max(r_zs), 4)],
        "left_min_opening": round(min(left_open), 3),
        "right_min_opening": round(min(right_open), 3),
        "events": events,
    }


def summarize_dataset_task(
    dataset_dir: Path,
    out_dir: Path,
    *,
    max_episodes: int = 20,
    videos_per_task: int = 5,
) -> dict[str, Any]:
    chunk_dir = dataset_dir / "data" / "chunk-000"
    parquets = sorted(chunk_dir.glob("episode_*.parquet"))[:max_episodes]
    episodes = [analyze_parquet(p) for p in parquets]

    # Aggregate statistics across analyzed demo episodes
    grasp_xyz_l, grasp_xyz_r = [], []
    grasp_angles_l, grasp_angles_r = [], []
    frames_list = [ep["frames"] for ep in episodes if ep["frames"] > 0]

    for ep in episodes:
        for ev in ep["events"]:
            if ev["tag"] in ("left_close", "left_lowest_z"):
                grasp_xyz_l.append(ev["left"]["tcp_xyz"])
                grasp_angles_l.append(ev["left"]["angles_deg"])
            if ev["tag"] in ("right_close", "right_lowest_z"):
                grasp_xyz_r.append(ev["right"]["tcp_xyz"])
                grasp_angles_r.append(ev["right"]["angles_deg"])

    def _stats_3d(pts: list[list[float]]) -> dict[str, Any] | None:
        if not pts:
            return None
        arr = np.asarray(pts, dtype=float)
        return {
            "count": len(pts),
            "median": [round(float(v), 4) for v in np.median(arr, axis=0)],
            "min": [round(float(v), 4) for v in np.min(arr, axis=0)],
            "max": [round(float(v), 4) for v in np.max(arr, axis=0)],
        }

    # Copy sample training demo videos (top_head) for Human Review Checkpoint V1
    video_out_dir = out_dir / "demo_videos" / dataset_dir.name
    video_out_dir.mkdir(parents=True, exist_ok=True)
    copied_videos: list[str] = []
    head_video_dir = dataset_dir / "videos" / "chunk-000" / "observation.images.top_head"
    if head_video_dir.exists():
        for mp4 in sorted(head_video_dir.glob("episode_*.mp4"))[:videos_per_task]:
            dst = video_out_dir / mp4.name
            if not dst.exists():
                shutil.copy2(mp4, dst)
            copied_videos.append(str(dst))

    summary = {
        "dataset": dataset_dir.name,
        "demos_analyzed": len(episodes),
        "frames_median": int(np.median(frames_list)) if frames_list else 0,
        "frames_range": [int(min(frames_list)), int(max(frames_list))] if frames_list else [0, 0],
        "left_grasp_tcp_stats": _stats_3d(grasp_xyz_l),
        "left_grasp_angles_stats": _stats_3d(grasp_angles_l),
        "right_grasp_tcp_stats": _stats_3d(grasp_xyz_r),
        "right_grasp_angles_stats": _stats_3d(grasp_angles_r),
        "sample_demo_videos": copied_videos,
        "episodes": episodes[:8],  # keep detailed event traces for first 8 episodes in JSON
    }
    out_file = out_dir / f"{dataset_dir.name}_keyframes.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract G2 demo keyframes and sample MP4s from GenieSim3.0-Dataset.")
    ap.add_argument("--dataset-root", default="/mnt/disks/agibot/datasets/manipulation")
    ap.add_argument("--output-dir", default="runs/geniesim_demo_keyframes")
    ap.add_argument("--tasks", default="", help="Comma-separated dataset names (default: all 9 manip datasets)")
    ap.add_argument("--max-episodes", type=int, default=20)
    ap.add_argument("--videos-per-task", type=int, default=5)
    args = ap.parse_args(argv)

    root = Path(args.dataset_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = sorted({meta["dataset"] for meta in P.TASKS.values()})
    if args.tasks.strip():
        datasets = [t.strip() for t in args.tasks.split(",") if t.strip()]

    index = {}
    for ds_name in datasets:
        ds_path = root / ds_name
        if not ds_path.exists():
            print(f"WARNING: dataset folder {ds_path} not found, skipping", file=sys.stderr)
            continue
        summary = summarize_dataset_task(
            ds_path, out_dir, max_episodes=args.max_episodes, videos_per_task=args.videos_per_task
        )
        index[ds_name] = {
            "demos_analyzed": summary["demos_analyzed"],
            "frames_range": summary["frames_range"],
            "left_grasp_tcp": summary["left_grasp_tcp_stats"],
            "right_grasp_tcp": summary["right_grasp_tcp_stats"],
            "sample_demo_videos": summary["sample_demo_videos"],
        }
        print(
            f"[extract_demo_keyframes] {ds_name}: {summary['demos_analyzed']} demos, "
            f"frames={summary['frames_range']}, videos={len(summary['sample_demo_videos'])}"
        )

    (out_dir / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
