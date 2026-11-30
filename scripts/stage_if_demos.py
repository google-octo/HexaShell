#!/usr/bin/env python3
"""Stage observable-only IF training demo summaries and H.264 3-camera mosaic MP4s.

Observability & Anti-Leakage Guarantees:
- Reads ONLY from LeRobot v2.1 training demonstrations (`instruction_and_robust/<dataset>`).
- Emits ZERO raw world (x, y, z) coordinates: no `wrist_xyz`, `tcp_xyz`, `grasp_tcp`, or `z_range`.
- Records only observable kinematics (wrist angles_deg, waist angles_deg, gripper openings,
  scalar lift_dz_m / dz_from_lowest_m, frame counts, active arms, natural-language instructions)
  and portable `runs/`-relative paths to H.264 `yuv420p` `+faststart` 3-camera mosaic MP4s.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hexashell.benches import pose as B
from hexashell.benches.geniesim import protocol as P
from hexashell.benches.geniesim.rig import C_G_P, TCP_OFFSET, quat_xyzw_to_mat, to_hexashell_opening

CANDIDATE_DATASET_ROOTS = (
    Path("/mnt/disks/agibot/datasets/task_suite/instruction_and_robust"),
    Path("/mnt/disks/agibot/datasets/instruction_and_robust"),
)

FORBIDDEN_KEY_SUBSTRINGS = ("xyz", "grasp_tcp", "z_range")

MOSAIC_FILTER = (
    "[0:v]scale=640:400:flags=fast_bilinear,setsar=1[h];"
    "[1:v]scale=320:264:flags=fast_bilinear,setsar=1[l];"
    "[2:v]scale=320:264:flags=fast_bilinear,setsar=1[r];"
    "[l][r]hstack=inputs=2[w];"
    "[h][w]vstack=inputs=2,fps=30,format=yuv420p[o]"
)


def _assert_no_forbidden_keys(obj: Any, trail: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k).lower()
            for bad in FORBIDDEN_KEY_SUBSTRINGS:
                if bad in ks:
                    raise RuntimeError(f"Forbidden world-coordinate key {k!r} at {trail}")
            _assert_no_forbidden_keys(v, f"{trail}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_forbidden_keys(item, f"{trail}[{idx}]")


def _quat_to_angles_deg(quat_xyzw: list[float]) -> list[float]:
    r_wrist = quat_xyzw_to_mat(quat_xyzw)
    r_tool = r_wrist @ C_G_P.T
    angles = B.shown_angles(r_tool)
    return [round(float(v), 1) for v in angles]


def _tcp_z(pos_xyz: list[float], quat_xyzw: list[float]) -> float:
    r_wrist = quat_xyzw_to_mat(quat_xyzw)
    return float(pos_xyz[2] + (r_wrist @ TCP_OFFSET)[2])


def _resolve_waist_indices(state_names: list[str] | None, dim: int) -> tuple[int, int]:
    """Locate body_joint4 (waist pitch) and body_joint5 (waist yaw) in observation.state."""
    if state_names:
        p_idx = next((i for i, n in enumerate(state_names) if "body_joint4" in str(n)), None)
        y_idx = next((i for i, n in enumerate(state_names) if "body_joint5" in str(n)), None)
        if p_idx is not None and y_idx is not None and p_idx < dim and y_idx < dim:
            return p_idx, y_idx
    if dim >= 80:
        return 78, 79
    return min(64, dim - 2), min(65, dim - 1)


def _load_instruction_map(dataset_dir: Path) -> tuple[dict[int, str], dict[int, list[dict[str, Any]]]]:
    hl_map: dict[int, str] = {}
    seg_map: dict[int, list[dict[str, Any]]] = {}

    info_path = dataset_dir / "meta" / "info.json"
    if info_path.is_file():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        hl_block = info.get("high_level_instruction")
        if isinstance(hl_block, dict):
            for k, v in hl_block.items():
                try:
                    ep_idx = int(k)
                except (TypeError, ValueError):
                    continue
                if isinstance(v, dict):
                    hl = str(v.get("high_level_instruction") or v.get("instruction") or "").strip()
                    segs = v.get("instruction_segments") or []
                    if hl:
                        hl_map[ep_idx] = hl
                    if isinstance(segs, list):
                        seg_map[ep_idx] = segs
                elif isinstance(v, str) and v.strip():
                    hl_map[ep_idx] = v.strip()
        seg_block = info.get("instruction_segments")
        if isinstance(seg_block, dict):
            for k, v in seg_block.items():
                try:
                    ep_idx = int(k)
                except (TypeError, ValueError):
                    continue
                if isinstance(v, list) and ep_idx not in seg_map:
                    seg_map[ep_idx] = v

    ep_jsonl = dataset_dir / "meta" / "episodes.jsonl"
    if ep_jsonl.is_file():
        for line in ep_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ep_idx = int(row.get("episode_index", -1))
            if ep_idx >= 0 and ep_idx not in hl_map:
                tasks = row.get("tasks") or []
                if tasks and str(tasks[0]).strip():
                    hl_map[ep_idx] = str(tasks[0]).strip()
    return hl_map, seg_map


def analyze_demo_parquet(
    parquet_path: Path,
    *,
    ep_idx: int,
    hl_instruction: str,
    instruction_segments: list[dict[str, Any]],
    waist_pitch_idx: int,
    waist_yaw_idx: int,
) -> dict[str, Any]:
    tbl = pq.read_table(parquet_path, columns=["observation.state"])
    states = [row.as_py() for row in tbl["observation.state"]]
    n_frames = len(states)
    if n_frames == 0:
        return {
            "episode_index": ep_idx,
            "episode_file": parquet_path.name,
            "high_level_instruction": hl_instruction,
            "instruction_segments": instruction_segments,
            "frames": 0,
            "duration_s": 0.0,
            "active_arms": [],
            "left_min_opening": 1.0,
            "right_min_opening": 1.0,
            "left_lift_dz_m": 0.0,
            "right_lift_dz_m": 0.0,
            "events": [],
        }

    left_open = [to_hexashell_opening(s[0]) for s in states]
    right_open = [to_hexashell_opening(s[1]) for s in states]
    l_zs = [_tcp_z(s[2:5], s[8:12]) for s in states]
    r_zs = [_tcp_z(s[5:8], s[12:16]) for s in states]
    l_min_z, r_min_z = min(l_zs), min(r_zs)
    l_span = max(l_zs) - l_min_z
    r_span = max(r_zs) - r_min_z

    def extract_event(idx: int, tag: str) -> dict[str, Any]:
        s = states[idx]
        wp = math.degrees(float(s[waist_pitch_idx])) if waist_pitch_idx < len(s) else 0.0
        wy = math.degrees(float(s[waist_yaw_idx])) if waist_yaw_idx < len(s) else 0.0
        return {
            "frame": int(idx),
            "tag": tag,
            "left_opening": round(left_open[idx], 3),
            "right_opening": round(right_open[idx], 3),
            "left_angles_deg": _quat_to_angles_deg(s[8:12]),
            "right_angles_deg": _quat_to_angles_deg(s[12:16]),
            "waist_pitch_deg": round(wp, 1),
            "waist_yaw_deg": round(wy, 1),
            "left_dz_from_lowest_m": round(float(l_zs[idx] - l_min_z), 4),
            "right_dz_from_lowest_m": round(float(r_zs[idx] - r_min_z), 4),
        }

    events_by_frame_tag: list[dict[str, Any]] = [extract_event(0, "start")]
    last_l_closed = left_open[0] < 0.75
    last_r_closed = right_open[0] < 0.75
    for idx in range(1, n_frames):
        l_closed = left_open[idx] < 0.75
        r_closed = right_open[idx] < 0.75
        if l_closed != last_l_closed:
            events_by_frame_tag.append(extract_event(idx, "left_close" if l_closed else "left_open"))
            last_l_closed = l_closed
        if r_closed != last_r_closed:
            events_by_frame_tag.append(extract_event(idx, "right_close" if r_closed else "right_open"))
            last_r_closed = r_closed

    if l_span >= 0.03:
        events_by_frame_tag.append(extract_event(int(np.argmin(l_zs)), "left_lowest_z"))
        events_by_frame_tag.append(extract_event(int(np.argmax(l_zs)), "left_highest_z"))
    if r_span >= 0.03:
        events_by_frame_tag.append(extract_event(int(np.argmin(r_zs)), "right_lowest_z"))
        events_by_frame_tag.append(extract_event(int(np.argmax(r_zs)), "right_highest_z"))
    events_by_frame_tag.append(extract_event(n_frames - 1, "end"))
    events_by_frame_tag.sort(key=lambda e: (e["frame"], e["tag"]))

    inst_low = hl_instruction.lower()
    active_arms: list[str] = []
    if l_span >= 0.035 or any(o < 0.85 for o in left_open):
        active_arms.append("left")
    if r_span >= 0.035 or any(o < 0.85 for o in right_open):
        active_arms.append("right")
    if not active_arms:
        if "left arm" in inst_low or "left hand" in inst_low:
            active_arms.append("left")
        elif "right arm" in inst_low or "right hand" in inst_low:
            active_arms.append("right")

    return {
        "episode_index": int(ep_idx),
        "episode_file": parquet_path.name,
        "high_level_instruction": hl_instruction,
        "instruction_segments": instruction_segments,
        "frames": int(n_frames),
        "duration_s": round(n_frames / 30.0, 1),
        "active_arms": active_arms,
        "left_min_opening": round(float(min(left_open)), 3),
        "right_min_opening": round(float(min(right_open)), 3),
        "left_lift_dz_m": round(float(l_span), 4),
        "right_lift_dz_m": round(float(r_span), 4),
        "events": events_by_frame_tag,
    }


def _stats_vec(pts: list[list[float]], ndigits: int = 1) -> dict[str, Any] | None:
    if not pts:
        return None
    arr = np.asarray(pts, dtype=float)
    return {
        "count": len(pts),
        "median": [round(float(v), ndigits) for v in np.median(arr, axis=0)],
        "min": [round(float(v), ndigits) for v in np.min(arr, axis=0)],
        "max": [round(float(v), ndigits) for v in np.max(arr, axis=0)],
    }


def _stats_scalar(vals: list[float], ndigits: int = 3) -> dict[str, Any] | None:
    if not vals:
        return None
    arr = np.asarray(vals, dtype=float)
    return {
        "count": len(vals),
        "median": round(float(np.median(arr)), ndigits),
        "min": round(float(np.min(arr)), ndigits),
        "max": round(float(np.max(arr)), ndigits),
    }


def select_stratified_demo_indices(
    dataset_dir: Path,
    analyzed_episodes: list[dict[str, Any]],
    hl_map: dict[int, str],
    videos_per_task: int,
) -> list[int]:
    """Select >= videos_per_task demo indices balancing left-arm, right-arm, and distinct instructions."""
    vid_base = dataset_dir / "videos" / "chunk-000"
    def has_all_cams(idx: int) -> bool:
        fn = f"episode_{idx:06d}.mp4"
        return all(
            (vid_base / cam / fn).is_file()
            for cam in ("observation.images.top_head", "observation.images.hand_left", "observation.images.hand_right")
        )

    left_cands: list[int] = []
    right_cands: list[int] = []
    other_cands: list[int] = []

    by_idx = {ep["episode_index"]: ep for ep in analyzed_episodes}
    all_candidate_indices = sorted(set(by_idx) | set(list(hl_map.keys())[:120]))
    for idx in all_candidate_indices:
        if not has_all_cams(idx):
            continue
        ep = by_idx.get(idx)
        inst = (ep["high_level_instruction"] if ep else hl_map.get(idx, "")).lower()
        arms = ep["active_arms"] if ep else []
        if arms == ["left"] or ("left" in inst and "right" not in inst):
            left_cands.append(idx)
        elif arms == ["right"] or ("right" in inst and "left" not in inst):
            right_cands.append(idx)
        else:
            other_cands.append(idx)

    chosen: list[int] = []
    seen_insts: set[str] = set()

    def _pick_from(pool: list[int], target_count: int) -> None:
        # First pass: distinct instructions
        for idx in pool:
            if len(chosen) >= videos_per_task or target_count <= 0:
                break
            inst = hl_map.get(idx, "")
            if idx not in chosen and inst not in seen_insts:
                chosen.append(idx)
                if inst:
                    seen_insts.add(inst)
                target_count -= 1
        # Second pass: any remaining from pool
        for idx in pool:
            if len(chosen) >= videos_per_task or target_count <= 0:
                break
            if idx not in chosen:
                chosen.append(idx)
                target_count -= 1

    half = max(1, videos_per_task // 2)
    if left_cands and right_cands:
        _pick_from(left_cands, half)
        _pick_from(right_cands, videos_per_task - len(chosen))
    _pick_from(left_cands + right_cands + other_cands, videos_per_task - len(chosen))
    return sorted(chosen[:videos_per_task])


def encode_and_verify_mosaic(dataset_dir: Path, ep_idx: int, out_mp4: Path) -> None:
    fn = f"episode_{ep_idx:06d}.mp4"
    vid_base = dataset_dir / "videos" / "chunk-000"
    in_head = vid_base / "observation.images.top_head" / fn
    in_left = vid_base / "observation.images.hand_left" / fn
    in_right = vid_base / "observation.images.hand_right" / fn
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    if not out_mp4.is_file() or out_mp4.stat().st_size == 0:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(in_head),
                "-i",
                str(in_left),
                "-i",
                str(in_right),
                "-filter_complex",
                MOSAIC_FILTER,
                "-map",
                "[o]",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "23",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ],
            check=True,
        )

    probe_raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames",
            "-of",
            "json",
            str(out_mp4),
        ],
        text=True,
    )
    st = (json.loads(probe_raw).get("streams") or [{}])[0]
    nb_frames = int(st.get("nb_read_frames") or 0)
    if (
        st.get("codec_name") != "h264"
        or st.get("pix_fmt") != "yuv420p"
        or int(st.get("width", 0)) != 640
        or int(st.get("height", 0)) != 664
        or st.get("r_frame_rate") != "30/1"
        or nb_frames <= 0
    ):
        raise RuntimeError(f"Invalid encoded mosaic {out_mp4}: {st}")


def stage_one_if_task(
    task: str,
    dataset_root: Path,
    keyframes_dir: Path,
    videos_dir: Path,
    *,
    max_episodes: int = 24,
    videos_per_task: int = 4,
) -> dict[str, Any]:
    meta = P.TASKS[task]
    sub_task = meta["sub_task"]
    ds_name = meta["dataset"]
    dataset_dir = dataset_root / ds_name
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    info_path = dataset_dir / "meta" / "info.json"
    state_names: list[str] | None = None
    if info_path.is_file():
        info_obj = json.loads(info_path.read_text(encoding="utf-8"))
        state_names = ((info_obj.get("features") or {}).get("observation.state") or {}).get("names")

    hl_map, seg_map = _load_instruction_map(dataset_dir)
    parquets_all = sorted((dataset_dir / "data" / "chunk-000").glob("episode_*.parquet"))
    if not parquets_all:
        raise RuntimeError(f"No episode_*.parquet files found in {dataset_dir / 'data/chunk-000'}")

    # Stratify analyzed parquets across early and middle indices so both arms/variants are sampled
    if len(parquets_all) > max_episodes:
        half = max_episodes // 2
        mid = len(parquets_all) // 2
        selected_parquets = parquets_all[:half] + parquets_all[mid : mid + (max_episodes - half)]
    else:
        selected_parquets = parquets_all

    sample_tbl = pq.read_table(selected_parquets[0], columns=["observation.state"])
    dim = len(sample_tbl["observation.state"][0].as_py())
    wp_idx, wy_idx = _resolve_waist_indices(state_names, dim)

    episodes: list[dict[str, Any]] = []
    for p_path in selected_parquets:
        ep_idx = int(p_path.stem.split("_")[-1])
        episodes.append(
            analyze_demo_parquet(
                p_path,
                ep_idx=ep_idx,
                hl_instruction=hl_map.get(ep_idx, ""),
                instruction_segments=seg_map.get(ep_idx, []),
                waist_pitch_idx=wp_idx,
                waist_yaw_idx=wy_idx,
            )
        )

    chosen_vid_indices = select_stratified_demo_indices(dataset_dir, episodes, hl_map, videos_per_task)
    if len(chosen_vid_indices) < 3:
        raise RuntimeError(f"Expected >= 3 demo videos for {ds_name}, found {len(chosen_vid_indices)}")

    sample_demo_videos: list[str] = []
    for ep_idx in chosen_vid_indices:
        out_mp4 = videos_dir / ds_name / f"episode_{ep_idx:06d}_mosaic.mp4"
        encode_and_verify_mosaic(dataset_dir, ep_idx, out_mp4)
        sample_demo_videos.append(f"geniesim_if_demo_videos/{ds_name}/episode_{ep_idx:06d}_mosaic.mp4")

    frames_list = [ep["frames"] for ep in episodes if ep["frames"] > 0]
    durs_list = [ep["duration_s"] for ep in episodes if ep["frames"] > 0]
    arm_counts = {"left": 0, "right": 0, "both": 0}
    grasp_angles_l: list[list[float]] = []
    grasp_angles_r: list[list[float]] = []
    min_open_l: list[float] = []
    min_open_r: list[float] = []
    lift_l: list[float] = []
    lift_r: list[float] = []
    waist_pitches: list[float] = []
    waist_yaws: list[float] = []
    inst_examples: list[str] = []

    for ep in episodes:
        arms = ep["active_arms"]
        if "left" in arms and "right" in arms:
            arm_counts["both"] += 1
        elif "left" in arms:
            arm_counts["left"] += 1
        elif "right" in arms:
            arm_counts["right"] += 1

        inst = ep["high_level_instruction"]
        if inst and inst not in inst_examples and len(inst_examples) < 8:
            inst_examples.append(inst)

        if "left" in arms:
            min_open_l.append(ep["left_min_opening"])
            lift_l.append(ep["left_lift_dz_m"])
        if "right" in arms:
            min_open_r.append(ep["right_min_opening"])
            lift_r.append(ep["right_lift_dz_m"])

        for ev in ep["events"]:
            waist_pitches.append(ev["waist_pitch_deg"])
            waist_yaws.append(ev["waist_yaw_deg"])
            if ev["tag"] in ("left_close", "left_lowest_z"):
                grasp_angles_l.append(ev["left_angles_deg"])
            if ev["tag"] in ("right_close", "right_lowest_z"):
                grasp_angles_r.append(ev["right_angles_deg"])

    index_entry: dict[str, Any] = {
        "task": task,
        "sub_task": sub_task,
        "dataset": ds_name,
        "demos_analyzed": len(episodes),
        "frames_median": int(round(float(np.median(frames_list)))) if frames_list else 0,
        "frames_range": [int(min(frames_list)), int(max(frames_list))] if frames_list else [0, 0],
        "duration_s_range": [round(float(min(durs_list)), 1), round(float(max(durs_list)), 1)] if durs_list else [0.0, 0.0],
        "active_arm_counts": arm_counts,
        "instruction_examples": inst_examples,
        "left_grasp_angles_deg": _stats_vec(grasp_angles_l, ndigits=1),
        "right_grasp_angles_deg": _stats_vec(grasp_angles_r, ndigits=1),
        "left_min_opening_stats": _stats_scalar(min_open_l, ndigits=3),
        "right_min_opening_stats": _stats_scalar(min_open_r, ndigits=3),
        "waist_angles_deg": {
            "pitch_median": round(float(np.median(waist_pitches)), 1) if waist_pitches else 0.0,
            "pitch_range": [round(float(min(waist_pitches)), 1), round(float(max(waist_pitches)), 1)] if waist_pitches else [0.0, 0.0],
            "yaw_median": round(float(np.median(waist_yaws)), 1) if waist_yaws else 0.0,
            "yaw_range": [round(float(min(waist_yaws)), 1), round(float(max(waist_yaws)), 1)] if waist_yaws else [0.0, 0.0],
        },
        "lift_dz_m_stats": {
            "left": _stats_scalar(lift_l, ndigits=4),
            "right": _stats_scalar(lift_r, ndigits=4),
        },
        "sample_demo_videos": sample_demo_videos,
    }

    full_summary = {**index_entry, "episodes": episodes[:10]}
    _assert_no_forbidden_keys(index_entry, f"index.{ds_name}")
    _assert_no_forbidden_keys(full_summary, f"keyframes.{ds_name}")

    keyframes_dir.mkdir(parents=True, exist_ok=True)
    out_kf = keyframes_dir / f"{ds_name}_keyframes.json"
    out_kf.write_text(json.dumps(full_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[stage_if_demos] {ds_name}: analyzed={len(episodes)} frames={index_entry['frames_range']} "
        f"arms={arm_counts} videos={len(sample_demo_videos)}",
        flush=True,
    )
    return index_entry


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage observable-only IF demo keyframes and 3-camera H.264 mosaics.")
    ap.add_argument("--dataset-root", type=Path, default=None)
    ap.add_argument("--keyframes-dir", type=Path, default=ROOT / "runs" / "geniesim_if_demo_keyframes")
    ap.add_argument("--videos-dir", type=Path, default=ROOT / "runs" / "geniesim_if_demo_videos")
    ap.add_argument("--max-episodes", type=int, default=24)
    ap.add_argument("--videos-per-task", type=int, default=4)
    args = ap.parse_args(argv)

    ds_root = args.dataset_root
    if ds_root is None:
        for cand in CANDIDATE_DATASET_ROOTS:
            if (cand / "pick_billards_color_500").is_dir():
                ds_root = cand
                break
    if ds_root is None or not ds_root.is_dir():
        raise FileNotFoundError(
            f"Could not locate instruction_and_robust dataset root (checked {CANDIDATE_DATASET_ROOTS}; pass --dataset-root)"
        )

    index: dict[str, Any] = {}
    for task in P.IF_TASKS:
        entry = stage_one_if_task(
            task,
            ds_root,
            args.keyframes_dir,
            args.videos_dir,
            max_episodes=args.max_episodes,
            videos_per_task=args.videos_per_task,
        )
        index[entry["dataset"]] = entry

    _assert_no_forbidden_keys(index, "index")
    args.keyframes_dir.mkdir(parents=True, exist_ok=True)
    (args.keyframes_dir / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[stage_if_demos] COMPLETE: wrote {len(index)} tasks to {args.keyframes_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
