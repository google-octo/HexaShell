#!/usr/bin/env python3
"""Parallel GPU worker runner and ADER verdict/video syncer for GenieSim g2op_if_* evaluations.

Safety & Isolation Invariants:
- Runs strictly on isolated sibling containers `geniesim3_if_gpu2` .. `geniesim3_if_gpu7` (GPUs 2..7),
  leaving GPU 0 (SAM3), GPU 1, and container `geniesim3` untouched.
- Never sets `CUDA_VISIBLE_DEVICES=$gpu` inside `--gpus '"device=$gpu"'` containers (in-container GPU is ordinal 0).
- Refuses `--split test` unless `--allow-test` is explicitly supplied, and validates every `(task, iid)`
  against `protocol.assert_split_allowed`.
- Cleans per-GPU `/workspace/output/benchmark/<eval_task>/<sub_task>` and `saved_task/<eval_task>` before each
  episode, merges `details[-1]` of `evaluate_ret_00.json` into `<ep_dir>/result.json`, and copies
  `{head, hand_left->left_wrist, hand_right->right_wrist}.webm` directly into `<ep_dir>/`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hexashell.benches.geniesim import protocol as P

DEFAULT_HEXASHELL_VM = Path("/mnt/disks/agibot/src/HexaShell")
DEFAULT_PYTHON_VM = Path("/mnt/disks/agibot/src/opendm/.venv/bin/python")
DEFAULT_IF_WORKERS_ROOT = Path("/mnt/disks/agibot/if_workers")
DEFAULT_LOGS_DIR = Path("/mnt/disks/agibot/logs/hexashell_if")
FAILED_ARCHIVE_DIR = Path("/tmp/hexashell_if_failed_attempts")


def parse_bool_str(val: str) -> bool:
    v = val.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean string ('true'/'false'), got {val!r}")


def sync_evaluate_ret_into_result(
    eval_ret_path: Path,
    result_json_path: Path,
    *,
    detail_index: int | None = None,
) -> dict[str, Any]:
    ev = json.loads(eval_ret_path.read_text(encoding="utf-8"))
    res = json.loads(result_json_path.read_text(encoding="utf-8"))
    details = ev.get("details") or []
    if not details:
        raise ValueError(f"No details[] entries in {eval_ret_path}")
    if detail_index is not None:
        detail = details[detail_index]
    else:
        want_inst = str(res.get("instruction") or "").strip()
        matched = (
            next((d for d in details if str(d.get("task_instruction") or "").strip() == want_inst), None)
            if want_inst
            else None
        )
        detail = matched if matched is not None else details[-1]
    r_block = detail.get("result") or {}
    scores = r_block.get("scores") or {}
    raw_steps = scores.get("STEPS") or ev.get("statistics", {}).get("weighted_step_scores") or []
    steps_list = [
        {
            "step": int(s.get("step", idx)),
            "name": str(s.get("name", f"stage_{idx}")),
            "score": float(s.get("score", 0.0)),
        }
        for idx, s in enumerate(raw_steps)
    ]
    step_scores: dict[str, float] = {}
    for s in steps_list:
        key = s["name"] if s["name"] not in step_scores else f"{s['step']}:{s['name']}"
        step_scores[key] = float(s["score"])
    e2e = float(scores.get("E2E", ev.get("statistics", {}).get("average_e2e", 0.0)))
    progress = round(sum(s["score"] for s in steps_list) / len(steps_list), 4) if steps_list else float(e2e)
    duration = float(detail.get("duration") or ev.get("statistics", {}).get("timecost") or 0.0)
    res["success"] = bool(e2e >= 0.99)
    res["progress"] = progress
    res["verdict"] = {
        "code": int(r_block.get("code", 0)),
        "msg": str(r_block.get("msg", "")),
        "e2e": e2e,
        "progress": progress,
        "step_scores": step_scores,
        "steps_list": steps_list,
        "duration": duration,
    }
    result_json_path.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return res


def extract_prompt_skill_text(prompt_path: Path) -> str | None:
    text = prompt_path.read_text(encoding="utf-8")
    if "# Task card\n" not in text:
        return None
    card_part = text.split("# Task card\n", 1)[1]
    marker = "\n## Notes for this task\n\n"
    if marker not in card_part:
        return None
    notes_part = card_part.split(marker, 1)[1]
    return notes_part.split("\n\nYou have up to ", 1)[0].strip()


def is_valid_completed_ep_dir(
    ep_dir: Path,
    *,
    expected_skills: bool,
    hexashell_root: Path | None = None,
) -> bool:
    res_path = ep_dir / "result.json"
    if not res_path.is_file():
        return False
    try:
        res = json.loads(res_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return False
    verdict = res.get("verdict")
    if (
        not isinstance(verdict, dict)
        or "e2e" not in verdict
        or "steps_list" not in verdict
        or "step_scores" not in verdict
    ):
        return False
    raw_e2e = verdict.get("e2e")
    if raw_e2e is None or isinstance(raw_e2e, bool) or not isinstance(raw_e2e, (int, float)):
        return False
    prog = res.get("progress")
    if prog is None or isinstance(prog, bool) or not isinstance(prog, (int, float)):
        return False
    if res.get("end") == "gateway_error" or int(res.get("turns") or 0) <= 0:
        return False
    settings = res.get("settings")
    card = res.get("card")
    if not isinstance(settings, dict) or settings.get("skills") is not expected_skills:
        return False
    if not isinstance(card, dict) or card.get("skill") is not expected_skills:
        return False
    for fn in ("prompt.md", "transcript.json", "head.webm", "left_wrist.webm", "right_wrist.webm"):
        p = ep_dir / fn
        if not p.is_file() or p.stat().st_size == 0:
            return False
    try:
        prompt_txt = (ep_dir / "prompt.md").read_text(encoding="utf-8")
        embedded = extract_prompt_skill_text(ep_dir / "prompt.md")
    except Exception:  # noqa: BLE001
        return False
    if "# Task card\n" not in prompt_txt or "\n\nYou have up to " not in prompt_txt:
        return False
    if expected_skills:
        if not embedded:
            return False
        if hexashell_root is not None:
            sub_task = str(res.get("sub_task_name") or card.get("sub_task") or "")
            skill_path = hexashell_root / "skills" / "geniesim" / f"{sub_task}.md"
            if not skill_path.is_file():
                return False
            if embedded != skill_path.read_text(encoding="utf-8").strip():
                return False
    else:
        if embedded is not None or "## Notes for this task" in prompt_txt:
            return False
    return True


def find_existing_ep_dirs(out_root: Path, sub_task: str, iid: int, seed: int) -> list[Path]:
    prefix = f"{sub_task}_i{iid}_s{seed}-"
    if not out_root.is_dir():
        return []
    return sorted(d for d in out_root.iterdir() if d.is_dir() and d.name.startswith(prefix))


def archive_incomplete_dirs(dirs: list[Path]) -> None:
    if not dirs:
        return
    FAILED_ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    for d in dirs:
        dst = FAILED_ARCHIVE_DIR / f"{d.name}_{int(time.time())}"
        shutil.move(str(d), str(dst))


def kill_port_listener(port: int) -> None:
    subprocess.run(
        ["bash", "-lc", f"fuser -k {port}/tcp >/dev/null 2>&1 || true"],
        check=False,
    )


def terminate_process(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=8.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass


def stop_container_benchmark(container: str) -> None:
    """Stop any running geniesim benchmark / Isaac Sim app.py inside ``container`` cleanly."""
    subprocess.run(
        [
            "docker",
            "exec",
            "-u",
            "isaac-sim",
            container,
            "bash",
            "-lc",
            'pkill -TERM -f "[g]eniesim_benchmark|[a]pp/app.py" >/dev/null 2>&1 || true',
        ],
        check=False,
    )
    for _ in range(8):
        chk = subprocess.run(
            [
                "docker",
                "exec",
                "-u",
                "isaac-sim",
                container,
                "bash",
                "-lc",
                'pgrep -f "[g]eniesim_benchmark|[a]pp/app.py" >/dev/null 2>&1',
            ],
            check=False,
        )
        if chk.returncode != 0:
            return
        time.sleep(0.5)
    subprocess.run(
        [
            "docker",
            "exec",
            "-u",
            "isaac-sim",
            container,
            "bash",
            "-lc",
            'pkill -KILL -f "[g]eniesim_benchmark|[a]pp/app.py" >/dev/null 2>&1 || true',
        ],
        check=False,
    )


def locate_episode0_webms(worker_out_sub: Path) -> Path | None:
    """Return directory containing finalized head/hand_left/hand_right.webm for episode_id=0."""
    flat_r0 = worker_out_sub / "recording_0000"
    if (flat_r0 / "instructions_raw.json").is_file() and all(
        (flat_r0 / fn).is_file() and (flat_r0 / fn).stat().st_size > 0
        for fn in ("head.webm", "hand_left.webm", "hand_right.webm")
    ):
        return flat_r0
    for r0 in sorted(worker_out_sub.glob("recording_0000_*")):
        vdir = r0 / "video"
        if (r0 / "instructions_raw.json").is_file() and all(
            (vdir / fn).is_file() and (vdir / fn).stat().st_size > 0
            for fn in ("head.webm", "hand_left.webm", "hand_right.webm")
        ):
            return vdir
    if all(
        (worker_out_sub / fn).is_file() and (worker_out_sub / fn).stat().st_size > 0
        for fn in ("head.webm", "hand_left.webm", "hand_right.webm")
    ):
        return worker_out_sub
    return None


def run_single_episode_attempt(
    *,
    gpu: int,
    port: int,
    task: str,
    iid: int,
    split: str,
    seed: int,
    skills: bool,
    out_root: Path,
    hexashell_root: Path,
    python_bin: Path,
    workers_root: Path,
    logs_dir: Path,
    attempt: int,
) -> dict[str, Any]:
    meta = P.TASKS[task]
    eval_task = meta["eval_task"]
    sub_task = meta["sub_task"]
    container = f"geniesim3_if_gpu{gpu}"
    worker_out_sub = workers_root / f"gpu{gpu}" / "output" / "benchmark" / eval_task / sub_task

    logs_dir.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    srv_log = logs_dir / f"srv_{sub_task}_i{iid}_s{seed}_gpu{gpu}_a{attempt}_{stamp}.log"
    sim_log = logs_dir / f"sim_{sub_task}_i{iid}_s{seed}_gpu{gpu}_a{attempt}_{stamp}.log"

    # Archive any incomplete remnants for this exact (sub_task, iid, seed) before launching
    existing_before = find_existing_ep_dirs(out_root, sub_task, iid, seed)
    archive_incomplete_dirs(
        [
            d
            for d in existing_before
            if not is_valid_completed_ep_dir(d, expected_skills=skills, hexashell_root=hexashell_root)
        ]
    )

    kill_port_listener(port)
    stop_container_benchmark(container)
    time.sleep(0.5)

    # Clean container output/benchmark/<eval_task>/<sub_task> and saved_task/<eval_task>
    subprocess.run(
        [
            "docker",
            "exec",
            "-u",
            "isaac-sim",
            container,
            "bash",
            "-lc",
            (
                f"rm -rf /workspace/output/benchmark/{eval_task}/{sub_task} "
                f"/workspace/source/geniesim_benchmark/src/geniesim_benchmark/benchmark/saved_task/{eval_task}"
            ),
        ],
        check=True,
    )

    srv_env = dict(
        os.environ,
        PYTHONPATH=str(hexashell_root),
        GOOGLE_APPLICATION_CREDENTIALS=str(hexashell_root / "octo-physical-ai-1c2d3bb209eb.json"),
        HEXASHELL_GENIESIM_SPLIT=split,
        HEXASHELL_SKILLS="true" if skills else "false",
        HEXASHELL_IMAGES_BYTES_MAX="180000",
        HEXASHELL_IMAGES_MAX="6",
        HEXASHELL_IMAGES_LOW="4",
        HEXASHELL_JPEG_QUALITY="65",
        PYTHONUNBUFFERED="1",
    )
    srv_cmd = [
        str(python_bin),
        "-m",
        "hexashell.benches.geniesim.server",
        "--listen",
        f"0.0.0.0:{port}",
        "--config",
        str(hexashell_root / "config" / "geniesim_vertex.yml"),
        "--results",
        str(out_root),
        "--split",
        split,
        "--instance-ids",
        str(iid),
        "--seed",
        str(seed),
        "--poll-s",
        "95.0",
    ]

    srv_proc: subprocess.Popen[Any] | None = None
    sim_proc: subprocess.Popen[Any] | None = None
    try:
        with srv_log.open("w", encoding="utf-8") as srv_fh:
            srv_proc = subprocess.Popen(
                srv_cmd,
                env=srv_env,
                stdout=srv_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        ready = False
        for _ in range(40):
            if srv_proc.poll() is not None:
                raise RuntimeError(f"Policy server exited prematurely (rc={srv_proc.returncode}); see {srv_log}")
            if srv_log.is_file() and "listening on ws://" in srv_log.read_text(encoding="utf-8", errors="ignore"):
                ready = True
                break
            time.sleep(0.5)
        if not ready:
            raise RuntimeError(f"Policy server on port {port} did not become ready within 20s; see {srv_log}")

        # Run simulator inside per-GPU container (NO CUDA_VISIBLE_DEVICES — bound GPU is ordinal 0!).
        # Note: GenieSim IF scenes store multiple instructions per instance_id; we stop cleanly as soon as
        # episode_id=0 writes result.json + evaluate_ret_00.json (details[0]) + recording_0000_*/video/*.webm
        # so every (task, instance_id, seed) produces strictly 1 deterministic episode folder.
        sim_inner_cmd = (
            f"geniesim benchmark run {task} "
            f"--policy=corobot "
            f"--infer-host=127.0.0.1:{port} "
            f"--benchmark.instance_ids={iid} "
            f"--benchmark.seed={seed} "
            f"--benchmark.record=true "
            f"--benchmark.record_world_camera=true"
        )
        with sim_log.open("w", encoding="utf-8") as sim_fh:
            sim_proc = subprocess.Popen(
                [
                    "docker",
                    "exec",
                    "-u",
                    "isaac-sim",
                    "-e",
                    "GENIESIM_KEEP_EPISODE_VIDEOS=1",
                    container,
                    "bash",
                    "-lc",
                    sim_inner_cmd,
                ],
                stdout=sim_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

            deadline = time.monotonic() + 1800.0
            post_exit_polls = 0
            while time.monotonic() < deadline:
                cands = find_existing_ep_dirs(out_root, sub_task, iid, seed)
                ep0_ready = bool(cands and (cands[0] / "result.json").is_file())
                eval_rets = sorted(worker_out_sub.glob("evaluate_ret_*.json"))
                eval_ready = False
                if eval_rets:
                    try:
                        ev_chk = json.loads(eval_rets[0].read_text(encoding="utf-8"))
                        eval_ready = len(ev_chk.get("details") or []) >= 1
                    except Exception:  # noqa: BLE001
                        eval_ready = False
                webm_dir = locate_episode0_webms(worker_out_sub)
                if ep0_ready and eval_ready and webm_dir is not None:
                    break
                if sim_proc.poll() is not None:
                    post_exit_polls += 1
                    if post_exit_polls >= 15:
                        break
                time.sleep(1.0)

        terminate_process(srv_proc)
        srv_proc = None
        stop_container_benchmark(container)
        terminate_process(sim_proc)
        sim_proc = None

        cands = find_existing_ep_dirs(out_root, sub_task, iid, seed)
        if not cands or not (cands[0] / "result.json").is_file():
            raise RuntimeError(f"No episode_id=0 result.json written for {task} i={iid}; logs: {srv_log}, {sim_log}")
        ep_dir = cands[0]
        if len(cands) > 1:
            archive_incomplete_dirs(cands[1:])

        eval_rets = sorted(worker_out_sub.glob("evaluate_ret_*.json"))
        if not eval_rets:
            raise RuntimeError(f"Missing evaluate_ret_*.json in {worker_out_sub}; log: {sim_log}")
        eval_ret_path = eval_rets[0]
        synced = sync_evaluate_ret_into_result(eval_ret_path, ep_dir / "result.json", detail_index=0)
        shutil.copy2(eval_ret_path, ep_dir / "evaluate_ret_00.json")

        genie_arch = out_root / "geniesim_output" / f"{sub_task}_i{iid}"
        genie_arch.mkdir(parents=True, exist_ok=True)
        shutil.copy2(eval_ret_path, genie_arch / "evaluate_ret_00.json")

        webm_dir = locate_episode0_webms(worker_out_sub)
        if webm_dir is None:
            raise RuntimeError(f"Missing finalized episode_id=0 camera WebMs in {worker_out_sub}; log: {sim_log}")
        for src_name, dst_name in (
            ("head.webm", "head.webm"),
            ("hand_left.webm", "left_wrist.webm"),
            ("hand_right.webm", "right_wrist.webm"),
        ):
            src_w = webm_dir / src_name
            shutil.copy2(src_w, ep_dir / dst_name)

        if not is_valid_completed_ep_dir(ep_dir, expected_skills=skills, hexashell_root=hexashell_root):
            raise RuntimeError(f"Post-sync validation failed for {ep_dir}")

        return {
            "task": task,
            "sub_task": sub_task,
            "iid": iid,
            "seed": seed,
            "gpu": gpu,
            "ep_dir": ep_dir.name,
            "success": synced["success"],
            "progress": synced["progress"],
            "step": synced.get("step"),
            "turns": synced.get("turns"),
            "end": synced.get("end"),
        }
    finally:
        terminate_process(srv_proc)
        if sim_proc is not None:
            stop_container_benchmark(container)
            terminate_process(sim_proc)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run GenieSim g2op_if_* stratified evaluation across GPUs 2..7.")
    ap.add_argument("--split", choices=("train", "val", "test"), default="train")
    ap.add_argument("--allow-test", action="store_true", help="Required safety flag when --split=test")
    ap.add_argument("--skills", type=parse_bool_str, required=True, help="'true' or 'false'")
    ap.add_argument("--results", type=Path, required=True, help="Output runs directory")
    ap.add_argument("--gpus", default="2,3,4,5,6,7", help="Comma-separated GPU IDs in 2..7")
    ap.add_argument("--base-port", type=int, default=8970, help="Host port = base_port + gpu")
    ap.add_argument("--tasks", default="", help="Optional comma-separated subset of IF tasks")
    ap.add_argument("--max-retries", type=int, default=2, help="Retries per episode on transient crash")
    ap.add_argument("--hexashell-root", type=Path, default=DEFAULT_HEXASHELL_VM)
    ap.add_argument("--python-bin", type=Path, default=DEFAULT_PYTHON_VM)
    ap.add_argument("--workers-root", type=Path, default=DEFAULT_IF_WORKERS_ROOT)
    ap.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS_DIR)
    ap.add_argument("--force-rerun", action="store_true", help="Archive and re-run matching episodes even if valid")
    ap.add_argument("--render-videos", action="store_true", help="Render rollout_tiled.mp4 after all episodes finish")
    args = ap.parse_args(argv)

    if args.split == "test" and not args.allow_test:
        raise RuntimeError("SAFETY BLOCK: --split=test is forbidden unless --allow-test is explicitly passed.")

    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    if not gpus or any(g not in (2, 3, 4, 5, 6, 7) for g in gpus):
        raise ValueError(f"GPUs must be a non-empty subset of 2..7 (never GPU 0 or 1!), got {gpus}")

    seed = P.SPLIT_SEEDS[args.split]
    wanted_tasks = (
        [P.resolve_task(t.strip())[0] for t in args.tasks.split(",") if t.strip()]
        if args.tasks.strip()
        else list(P.IF_TASKS)
    )
    non_if = [t for t in wanted_tasks if t not in P.IF_TASKS]
    if non_if:
        raise ValueError(f"--tasks must belong to Instruction Following P.IF_TASKS, got non-IF {non_if}")

    jobs: list[tuple[str, int]] = []
    for task in wanted_tasks:
        if args.split in P.IF_STRATIFIED_EVAL_INSTANCES:
            iids = P.IF_STRATIFIED_EVAL_INSTANCES[args.split][task]
        else:
            iids = P.allowed_instances(task, args.split)[:2]
        for iid in iids:
            P.assert_split_allowed(args.split, task, iid)
            jobs.append((task, int(iid)))

    out_root = args.results.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    pending_jobs: list[tuple[str, int]] = []
    completed_summaries: list[dict[str, Any]] = []
    for task, iid in jobs:
        sub_task = P.TASKS[task]["sub_task"]
        existing = find_existing_ep_dirs(out_root, sub_task, iid, seed)
        valid = [
            d
            for d in existing
            if is_valid_completed_ep_dir(d, expected_skills=args.skills, hexashell_root=args.hexashell_root)
        ]
        if valid and not args.force_rerun:
            # Keep the latest valid dir and archive any duplicates
            keep = valid[-1]
            archive_incomplete_dirs([d for d in existing if d != keep])
            res = json.loads((keep / "result.json").read_text(encoding="utf-8"))
            print(
                f"[run_if_eval] SKIP-EXISTING {keep.name}: success={res.get('success')} progress={res.get('progress')}",
                flush=True,
            )
            completed_summaries.append(
                {
                    "task": task,
                    "sub_task": sub_task,
                    "iid": iid,
                    "seed": seed,
                    "ep_dir": keep.name,
                    "success": res.get("success"),
                    "progress": res.get("progress"),
                    "step": res.get("step"),
                    "turns": res.get("turns"),
                    "end": res.get("end"),
                }
            )
        else:
            archive_incomplete_dirs(existing)
            pending_jobs.append((task, iid))

    print(
        f"[run_if_eval] split={args.split} seed={seed} skills={args.skills} "
        f"total_jobs={len(jobs)} pending={len(pending_jobs)} gpus={gpus}",
        flush=True,
    )

    slot_queue: queue.Queue[tuple[int, int]] = queue.Queue()
    for g in gpus:
        slot_queue.put((g, args.base_port + g))

    def worker_exec(job: tuple[str, int]) -> dict[str, Any]:
        task, iid = job
        gpu, port = slot_queue.get()
        try:
            last_err: Exception | None = None
            for attempt in range(1, args.max_retries + 2):
                t0 = time.time()
                print(
                    f"[{time.strftime('%H:%M:%S', time.gmtime())}] START gpu={gpu} port={port} "
                    f"task={task} i={iid} seed={seed} skills={args.skills} attempt={attempt}",
                    flush=True,
                )
                try:
                    summary = run_single_episode_attempt(
                        gpu=gpu,
                        port=port,
                        task=task,
                        iid=iid,
                        split=args.split,
                        seed=seed,
                        skills=args.skills,
                        out_root=out_root,
                        hexashell_root=args.hexashell_root,
                        python_bin=args.python_bin,
                        workers_root=args.workers_root,
                        logs_dir=args.logs_dir,
                        attempt=attempt,
                    )
                    dt = time.time() - t0
                    print(
                        f"[{time.strftime('%H:%M:%S', time.gmtime())}] DONE  gpu={gpu} {summary['ep_dir']} "
                        f"success={summary['success']} progress={summary['progress']} "
                        f"steps={summary['step']} turns={summary['turns']} ({dt:.1f}s)",
                        flush=True,
                    )
                    return summary
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    print(
                        f"[{time.strftime('%H:%M:%S', time.gmtime())}] WARN  gpu={gpu} task={task} i={iid} "
                        f"attempt={attempt} failed: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(3.0)
            assert last_err is not None
            raise last_err
        finally:
            slot_queue.put((gpu, port))

    failures: list[str] = []
    if pending_jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            fut_to_job = {pool.submit(worker_exec, jb): jb for jb in pending_jobs}
            for fut in concurrent.futures.as_completed(fut_to_job):
                jb = fut_to_job[fut]
                try:
                    completed_summaries.append(fut.result())
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"{jb[0]} i={jb[1]}: {exc}")

    if failures:
        print(f"[run_if_eval] FAILED ({len(failures)} episodes):", file=sys.stderr, flush=True)
        for f in failures:
            print(f"  - {f}", file=sys.stderr, flush=True)
        return 1

    if args.render_videos:
        render_cmd = [
            str(args.python_bin),
            str(args.hexashell_root / "scripts" / "render_episode_videos.py"),
            "--runs-dir",
            str(out_root),
        ]
        if args.split == "test" and args.allow_test:
            render_cmd.append("--allow-test")
        subprocess.run(render_cmd, check=True)

    solved = sum(1 for s in completed_summaries if s.get("success"))
    mean_prog = (
        sum(float(s.get("progress") or 0.0) for s in completed_summaries) / len(completed_summaries)
        if completed_summaries
        else 0.0
    )
    print(
        f"[run_if_eval] ALL {len(completed_summaries)} EPISODES COMPLETE: "
        f"solved={solved}/{len(completed_summaries)} mean_progress={mean_prog:.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
