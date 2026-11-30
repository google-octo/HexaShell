"""Shared canonical constants, dual-mode gates, opaque-box validators, and synthetic workspace builders."""

from __future__ import annotations

import ast
import datetime as dt
import functools
import hashlib
import html
import http.client
import importlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

REAL_REPO_ROOT = Path("/usr/local/google/home/sugnet/HexaShell").resolve()
E2E_DIR = Path(__file__).resolve().parent
VENV_PYTHON = REAL_REPO_ROOT / ".venvs" / "hexashell" / "bin" / "python"
DEFAULT_GALLERY_URL = "http://ski-sugnet.c.googlers.com:18765"

EPISODE_EXPLORER_HTML_SHA256 = "9cc1f08e0d6d68e4595c85fc79513d4416e2e9e454fac0104a2add237cd6f751"
EPISODE_EXPLORER_HTML_SIZE = 6_112_915
EPISODES_CATALOG_JSON_SHA256 = "e32f65fe91fbee8af1993597b55686aaba77f9e91ca5678142d8812bfa0c7aa3"
EPISODES_CATALOG_JSON_SIZE = 7_126_580

CANONICAL_MANIP_MANIFEST_FILES = (
    "clean_the_desktop.md",
    "clean_the_desktop_generalized.md",
    "hold_pot.md",
    "open_door.md",
    "place_block_into_box.md",
    "pour_workpiece.md",
    "scoop_popcorn.md",
    "sorting_packages.md",
    "sorting_packages_continuous.md",
    "stock_and_straighten_shelf.md",
    "take_wrong_item_shelf.md",
)

CANONICAL_MANIP_TASKS = (
    "g2op_manip_place_block_into_box",
    "g2op_manip_bimanual_hold_pot",
    "g2op_manip_pour_workpiece",
    "g2op_manip_scoop_popcorn",
    "g2op_manip_open_door",
    "g2op_manip_clean_the_desktop",
    "g2op_manip_stock_and_straighten_shelf",
    "g2op_manip_take_wrong_item_shelf",
    "g2op_manip_sorting_packages",
    "g2op_manip_sorting_packages_continuous",
)

SPLIT_SEEDS = {"train": 100, "val": 200, "test": 1}

CANONICAL_IF_TASKS: dict[str, dict[str, Any]] = {
    "g2op_if_pick_billiards_color": {
        "category": "if",
        "eval_task": "table_task_1_g2_op",
        "sub_task": "pick_billiards_color",
        "dataset": "pick_billards_color_500",
        "num_instances": 25,
        "step_limit": 900,
        "splits": {
            "train": (0, 1, 2, 12, 13, 14),
            "val": (3, 4, 5, 15, 16, 17),
            "test": (6, 7, 8, 9, 10, 11, 18, 19, 20, 21, 22, 23, 24),
        },
        "stratified_eval": {"train": (0, 12), "test": (6, 18)},
    },
    "g2op_if_pick_block_color": {
        "category": "if",
        "eval_task": "table_task_1_g2_op",
        "sub_task": "pick_block_color",
        "dataset": "pick_block_color_500",
        "num_instances": 20,
        "step_limit": 900,
        "splits": {
            "train": (0, 1, 2, 10, 11),
            "val": (3, 4, 12, 13, 14),
            "test": (5, 6, 7, 8, 9, 15, 16, 17, 18, 19),
        },
        "stratified_eval": {"train": (0, 10), "test": (5, 15)},
    },
    "g2op_if_pick_block_number": {
        "category": "if",
        "eval_task": "table_task_0_g2_op",
        "sub_task": "pick_block_number",
        "dataset": "pick_block_number_500",
        "num_instances": 19,
        "step_limit": 900,
        "splits": {
            "train": (0, 1, 2, 10, 11),
            "val": (3, 4, 12, 13, 14),
            "test": (5, 6, 7, 8, 9, 15, 16, 17, 18),
        },
        "stratified_eval": {"train": (0, 10), "test": (5, 15)},
    },
    "g2op_if_pick_block_shape": {
        "category": "if",
        "eval_task": "table_task_0_g2_op",
        "sub_task": "pick_block_shape",
        "dataset": "pick_block_shape_500",
        "num_instances": 20,
        "step_limit": 900,
        "splits": {
            "train": (0, 1, 2, 10, 11),
            "val": (3, 4, 12, 13, 14),
            "test": (5, 6, 7, 8, 9, 15, 16, 17, 18, 19),
        },
        "stratified_eval": {"train": (0, 10), "test": (5, 15)},
    },
    "g2op_if_pick_block_size": {
        "category": "if",
        "eval_task": "table_task_1_g2_op",
        "sub_task": "pick_block_size",
        "dataset": "pick_block_size_500",
        "num_instances": 50,
        "step_limit": 900,
        "splits": {
            "train": (0, 1, 2, 3, 4, 5, 25, 26, 27, 28, 29, 30),
            "val": (6, 7, 8, 9, 10, 11, 31, 32, 33, 34, 35, 36),
            "test": (
                12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
                37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
            ),
        },
        "stratified_eval": {"train": (0, 25), "test": (12, 37)},
    },
    "g2op_if_pick_common_sense": {
        "category": "if",
        "eval_task": "table_task_0_g2_op",
        "sub_task": "pick_common_sense",
        "dataset": "pick_common_sense_500",
        "num_instances": 25,
        "step_limit": 900,
        "splits": {
            "train": (0, 1, 2, 12, 13, 14),
            "val": (3, 4, 5, 15, 16, 17),
            "test": (6, 7, 8, 9, 10, 11, 18, 19, 20, 21, 22, 23, 24),
        },
        "stratified_eval": {"train": (0, 12), "test": (6, 18)},
    },
    "g2op_if_pick_follow_logic_or": {
        "category": "if",
        "eval_task": "table_task_0_g2_op",
        "sub_task": "pick_follow_logic_or",
        "dataset": "pick_follow_logic_(or)_500",
        "num_instances": 50,
        "step_limit": 900,
        "splits": {
            "train": (0, 1, 2, 3, 4, 5, 25, 26, 27, 28, 29, 30),
            "val": (6, 7, 8, 9, 10, 11, 31, 32, 33, 34, 35, 36),
            "test": (
                12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
                37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
            ),
        },
        "stratified_eval": {"train": (0, 25), "test": (12, 37)},
    },
    "g2op_if_pick_object_type": {
        "category": "if",
        "eval_task": "table_task_0_g2_op",
        "sub_task": "pick_object_type",
        "dataset": "pick_object_type_500",
        "num_instances": 25,
        "step_limit": 900,
        "splits": {
            "train": (0, 1, 2, 12, 13, 14),
            "val": (3, 4, 5, 15, 16, 17),
            "test": (6, 7, 8, 9, 10, 11, 18, 19, 20, 21, 22, 23, 24),
        },
        "stratified_eval": {"train": (0, 12), "test": (6, 18)},
    },
    "g2op_if_pick_specific_object": {
        "category": "if",
        "eval_task": "table_task_0_g2_op",
        "sub_task": "pick_specific_object",
        "dataset": "pick_specific_object_500",
        "num_instances": 25,
        "step_limit": 900,
        "splits": {
            "train": (0, 1, 2, 12, 13, 14),
            "val": (3, 4, 5, 15, 16, 17),
            "test": (6, 7, 8, 9, 10, 11, 18, 19, 20, 21, 22, 23, 24),
        },
        "stratified_eval": {"train": (0, 12), "test": (6, 18)},
    },
    "g2op_if_straighten_object": {
        "category": "if",
        "eval_task": "table_task_0_g2_op",
        "sub_task": "straighten_object",
        "dataset": "straighten_object_500",
        "num_instances": 50,
        "step_limit": 900,
        "splits": {
            "train": (0, 1, 2, 3, 4, 5, 25, 26, 27, 28, 29, 30),
            "val": (6, 7, 8, 9, 10, 11, 31, 32, 33, 34, 35, 36),
            "test": (
                12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
                37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
            ),
        },
        "stratified_eval": {"train": (0, 25), "test": (12, 37)},
    },
}

CANONICAL_IF_SUB_TASKS = tuple(v["sub_task"] for v in CANONICAL_IF_TASKS.values())
CANONICAL_IF_SKILL_FILES = tuple(f"{s}.md" for s in CANONICAL_IF_SUB_TASKS)
CANONICAL_IF_DATASETS = tuple(v["dataset"] for v in CANONICAL_IF_TASKS.values())


# ---------------------------------------------------------------------------
# Dual-mode & dynamic repo-root / gallery URL resolution
# ---------------------------------------------------------------------------


def is_require_live() -> bool:
    return os.environ.get("GENIESIM_IF_E2E_REQUIRE_LIVE", "").strip() == "1"


def is_in_selftest() -> bool:
    if os.environ.get("GENIESIM_IF_E2E_IN_SELFTEST", "").strip() == "1":
        return True
    raw_depth = os.environ.get("GENIESIM_IF_E2E_SELFTEST_DEPTH", "0").strip() or "0"
    try:
        return int(raw_depth) >= 1
    except ValueError:
        return False


def get_repo_root() -> Path:
    raw = (
        os.environ.get("GENIESIM_IF_E2E_REPO_ROOT")
        or os.environ.get("GENIESIM_IF_REPO_ROOT")
        or ""
    ).strip()
    return Path(raw).resolve() if raw else REAL_REPO_ROOT


def get_gallery_base_url() -> str:
    raw = (
        os.environ.get("GENIESIM_IF_E2E_GALLERY_URL")
        or os.environ.get("GENIESIM_IF_GALLERY_BASE_URL")
        or ""
    ).strip()
    return (raw or DEFAULT_GALLERY_URL).rstrip("/")


def configure_sys_path(repo_root: Path | None = None) -> None:
    active_root = (repo_root or get_repo_root()).resolve()
    # Remove any prior e2e/repo roots first to maintain deterministic ordering
    to_strip = {str(E2E_DIR), str(REAL_REPO_ROOT / "tests"), str(REAL_REPO_ROOT), str(active_root)}
    sys.path[:] = [
        p for p in sys.path
        if p not in to_strip and not (p.startswith("/tmp/") and (Path(p) / "hexashell").exists())
    ]
    sys.path.insert(0, str(E2E_DIR))
    sys.path.insert(0, str(REAL_REPO_ROOT / "tests"))
    sys.path.insert(0, str(REAL_REPO_ROOT))
    if active_root != REAL_REPO_ROOT and (active_root / "hexashell").is_dir():
        sys.path.insert(0, str(active_root))


def load_geniesim_modules(repo_root: Path | None = None) -> tuple[Any, Any, Any]:
    """Load (protocol, session, server) bound to ``repo_root`` (or ``REAL_REPO_ROOT`` fallback)."""
    active_root = (repo_root or get_repo_root()).resolve()
    target_root = active_root if (active_root / "hexashell").is_dir() else REAL_REPO_ROOT
    configure_sys_path(target_root)

    mod_names = (
        "hexashell",
        "hexashell.benches",
        "hexashell.benches.geniesim",
        "hexashell.benches.geniesim.protocol",
        "hexashell.benches.geniesim.host",
        "hexashell.benches.geniesim.session",
        "hexashell.benches.geniesim.server",
    )
    proto_mod = sys.modules.get("hexashell.benches.geniesim.protocol")
    proto_file = Path(getattr(proto_mod, "__file__", "") or "")
    expected_proto = (target_root / "hexashell" / "benches" / "geniesim" / "protocol.py").resolve()
    if proto_mod is None or not proto_file.exists() or proto_file.resolve() != expected_proto:
        for m in mod_names:
            sys.modules.pop(m, None)
        importlib.invalidate_caches()

    p_mod = importlib.import_module("hexashell.benches.geniesim.protocol")
    s_mod = importlib.import_module("hexashell.benches.geniesim.session")
    srv_mod = importlib.import_module("hexashell.benches.geniesim.server")
    return p_mod, s_mod, srv_mod


@functools.lru_cache(maxsize=1)
def load_lint_skills_module() -> Any:
    lint_path = REAL_REPO_ROOT / "scripts" / "lint_skills.py"
    spec = importlib.util.spec_from_file_location("hexashell_lint_skills", lint_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_render_videos_module(repo_root: Path | None = None) -> Any:
    p_mod, _, _ = load_geniesim_modules(repo_root)
    active_root = (repo_root or get_repo_root()).resolve()
    render_path = active_root / "scripts" / "render_episode_videos.py"
    if not render_path.is_file():
        render_path = REAL_REPO_ROOT / "scripts" / "render_episode_videos.py"
    spec = importlib.util.spec_from_file_location("hexashell_render_episode_videos", render_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.P = p_mod
    return mod


def require_live_artifact(
    path: Path | str,
    description: str = "",
    *,
    repo_root: Path | None = None,
) -> Path:
    """Return existing target ``Path`` immediately; skip in progressive mode; fail hard in M5 mode."""
    root = (repo_root or get_repo_root()).resolve()
    target = Path(path)
    if not target.is_absolute():
        target = root / target
    if target.exists():
        return target
    desc = description or str(path)
    msg = f"Awaiting M1-M4 live artifact: {desc} ({target})"
    if is_require_live():
        pytest.fail(f"GENIESIM_IF_E2E_REQUIRE_LIVE=1: missing required live artifact — {msg}")
    pytest.skip(msg)


def require_live_condition(ok: bool, description: str, detail: str = "") -> None:
    """Dual-mode readiness gate that never skips when ``GENIESIM_IF_E2E_REQUIRE_LIVE=1``."""
    if ok:
        return
    suffix = f" ({detail})" if detail else ""
    msg = f"Awaiting M1-M4 live artifact: {description}{suffix}"
    if is_require_live():
        pytest.fail(f"GENIESIM_IF_E2E_REQUIRE_LIVE=1: missing required live artifact — {msg}")
    pytest.skip(msg)


def require_live_if_protocol(repo_root: Path | None = None) -> tuple[Any, Any, Any]:
    root = (repo_root or get_repo_root()).resolve()
    require_live_condition(root.is_dir(), "repository root directory", str(root))
    p_mod, s_mod, srv_mod = load_geniesim_modules(root)
    has_if = hasattr(p_mod, "IF_TASKS") or any(k.startswith("g2op_if_") for k in getattr(p_mod, "TASKS", {}))
    require_live_condition(
        has_if,
        "M1 GenieSim IF task registration (protocol.IF_TASKS / g2op_if_* in TASKS)",
        str(Path(getattr(p_mod, "__file__", root))),
    )
    return p_mod, s_mod, srv_mod


def require_live_if_skills(skills_dir: Path) -> list[Path]:
    require_live_artifact(skills_dir, "skills/geniesim directory")
    paths = [skills_dir / fname for fname in CANONICAL_IF_SKILL_FILES]
    missing = [p.name for p in paths if not p.is_file()]
    require_live_condition(
        not missing,
        f"10 IF skill files in {skills_dir} (missing: {missing})",
        str(skills_dir),
    )
    return paths


def require_live_demo_videos(demo_videos_dir: Path) -> dict[str, list[Path]]:
    require_live_artifact(demo_videos_dir, "runs/geniesim_if_demo_videos")
    found: dict[str, list[Path]] = {}
    missing: list[str] = []
    for ds in CANONICAL_IF_DATASETS:
        ds_dir = demo_videos_dir / ds
        mp4s = sorted(ds_dir.glob("*.mp4")) if ds_dir.is_dir() else []
        if len(mp4s) < 3:
            missing.append(f"{ds} ({len(mp4s)}/3)")
        else:
            found[ds] = mp4s
    require_live_condition(
        not missing,
        f"staged H.264 demo mosaic videos >=3/task (incomplete: {missing})",
        str(demo_videos_dir),
    )
    return found


def require_live_run_dir(
    run_dir: Path,
    *,
    expected_episodes: int = 20,
    description: str = "",
) -> list[Path]:
    desc = description or run_dir.name
    require_live_artifact(run_dir, desc)
    ep_dirs = sorted(
        d for d in run_dir.iterdir()
        if d.is_dir()
        and (d / "result.json").is_file()
        and (d / "rollout_tiled.mp4").is_file()
        and (d / "transcript.json").is_file()
        and (d / "states.jsonl").is_file()
    )
    require_live_condition(
        len(ep_dirs) >= expected_episodes,
        (
            f"{desc} complete ({len(ep_dirs)}/{expected_episodes} episodes with "
            "result.json + transcript.json + states.jsonl + rollout_tiled.mp4)"
        ),
        str(run_dir),
    )
    return ep_dirs


# ---------------------------------------------------------------------------
# Proxy-free HTTP probe & Ephemeral Range Servers
# ---------------------------------------------------------------------------


def http_probe(
    base_url: str,
    rel_path: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
) -> tuple[int, dict[str, str], bytes]:
    """Perform a direct HTTP request bypassing environment HTTP proxies."""
    parsed = urllib.parse.urlsplit(base_url.rstrip("/"))
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    clean_rel = "/" + rel_path.lstrip("/")
    encoded_path = urllib.parse.quote(clean_rel, safe="/:@!$&'()*+,;=-._~%")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(method, encoded_path, headers=headers or {})
        resp = conn.getresponse()
        body = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, body
    finally:
        conn.close()


class ServeGalleryRangeHandler(SimpleHTTPRequestHandler):
    """Mirrors live ``serve_gallery.py`` HTTP 200 / 206 Range / 404 behavior without os.chdir()."""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def send_head(self) -> Any:
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.send_error(404, "File not found")
            return None
        size = path.stat().st_size
        ctype = self.guess_type(str(path))
        range_hdr = self.headers.get("Range")
        if range_hdr and range_hdr.startswith("bytes="):
            spec = range_hdr[len("bytes="):].split(",")[0].strip()
            if "-" in spec:
                s_str, e_str = spec.split("-", 1)
                try:
                    start = int(s_str) if s_str else 0
                    end = int(e_str) if e_str else size - 1
                except ValueError:
                    start, end = -1, -2
                if start >= 0:
                    end = min(end, size - 1)
                    if start <= end and start < size:
                        length = end - start + 1
                        f = path.open("rb")
                        f.seek(start)
                        self._range_remaining: int | None = length
                        self.send_response(206)
                        self.send_header("Content-type", ctype)
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                        self.send_header("Content-Length", str(length))
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.end_headers()
                        return f
        self._range_remaining = None
        f = path.open("rb")
        self.send_response(200)
        self.send_header("Content-type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(size))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        return f

    def copyfile(self, source: Any, outputfile: Any) -> None:
        rem = getattr(self, "_range_remaining", None)
        if rem is None:
            super().copyfile(source, outputfile)
            return
        while rem > 0:
            chunk = source.read(min(65536, rem))
            if not chunk:
                break
            outputfile.write(chunk)
            rem -= len(chunk)


class StrictRfcRangeHandler(ServeGalleryRangeHandler):
    """RFC 9110 §14.1.2 strict handler returning HTTP 416 on unsatisfiable byte ranges."""

    def send_head(self) -> Any:
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.send_error(404, "File not found")
            return None
        size = path.stat().st_size
        range_hdr = self.headers.get("Range")
        if range_hdr and range_hdr.startswith("bytes="):
            spec = range_hdr[len("bytes="):].split(",")[0].strip()
            if "-" in spec:
                s_str, e_str = spec.split("-", 1)
                try:
                    start = int(s_str) if s_str else 0
                    end = int(e_str) if e_str else size - 1
                except ValueError:
                    start, end = size + 1, 0
                if start < 0 or start >= size or (e_str and start > int(e_str)):
                    self.send_response(416, "Range Not Satisfiable")
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return None
        return super().send_head()


def start_ephemeral_range_server(
    directory: Path,
    *,
    strict_416: bool = False,
) -> tuple[ThreadingHTTPServer, str]:
    handler_cls = StrictRfcRangeHandler if strict_416 else ServeGalleryRangeHandler
    handler = functools.partial(handler_cls, directory=str(directory))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host, port = httpd.server_address[:2]
    return httpd, f"http://{host}:{port}"


# ---------------------------------------------------------------------------
# Video & ffprobe validators
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1024)
def _ffprobe_cached_by_digest(sha256_hex: str, sample_path: str) -> dict[str, Any]:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,nb_frames,r_frame_rate:format=format_name,duration,size",
            "-of",
            "json",
            sample_path,
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {sample_path} ({sha256_hex[:12]}): {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def ffprobe_video(mp4_path: Path) -> dict[str, Any]:
    digest = hashlib.sha256(mp4_path.read_bytes()).hexdigest()
    return _ffprobe_cached_by_digest(digest, str(mp4_path))


def validate_h264_mp4(
    mp4_path: Path,
    *,
    expected_size: tuple[int, int] | None = None,
) -> list[str]:
    errs: list[str] = []
    if not mp4_path.is_file():
        return [f"missing video file: {mp4_path}"]
    if mp4_path.stat().st_size <= 0:
        return [f"empty 0-byte video file: {mp4_path}"]
    try:
        info = ffprobe_video(mp4_path)
    except Exception as exc:  # noqa: BLE001
        return [f"corrupt video {mp4_path.name}: {exc}"]

    streams = info.get("streams") or []
    if not streams:
        return [f"no video stream in {mp4_path.name}"]
    st = streams[0]
    if st.get("codec_name") != "h264":
        errs.append(f"{mp4_path.name}: codec_name={st.get('codec_name')!r} != 'h264'")
    if st.get("pix_fmt") != "yuv420p":
        errs.append(f"{mp4_path.name}: pix_fmt={st.get('pix_fmt')!r} != 'yuv420p'")
    w = int(st.get("width") or 0)
    h = int(st.get("height") or 0)
    if w <= 0 or h <= 0 or (w % 2 != 0) or (h % 2 != 0):
        errs.append(f"{mp4_path.name}: invalid dimensions {w}x{h}")
    if expected_size is not None and (w, h) != expected_size:
        errs.append(f"{mp4_path.name}: dimensions {(w, h)} != expected {expected_size}")
    nb_raw = st.get("nb_frames")
    dur_raw = (info.get("format") or {}).get("duration")
    nb_frames = int(nb_raw) if nb_raw is not None and str(nb_raw).isdigit() else 0
    dur = float(dur_raw) if dur_raw is not None else 0.0
    if nb_frames <= 0 and dur <= 0.0:
        errs.append(f"{mp4_path.name}: zero frames / duration (nb_frames={nb_raw}, duration={dur_raw})")
    return errs


# ---------------------------------------------------------------------------
# Feature F1: Plan Markdown Validator & Split Table Parser
# ---------------------------------------------------------------------------


def expand_index_spec(spec: str) -> list[int]:
    """Expand compact index specs like '0..5,25..30 (12)', '`0,1,2,10,11` (**5**)', or '[0, 1, 2]'."""
    cleaned = spec.replace("**", "").replace("*", "").replace("`", "").strip()
    cleaned = re.sub(r"\(\s*\d+\s*\)\s*$", "", cleaned)
    cleaned = cleaned.strip("[](){} ")
    out: list[int] = []
    for part in cleaned.split(","):
        tok = part.strip()
        if not tok:
            continue
        m_rng = re.match(r"^(\d+)\s*(?:\.\.|[-–])\s*(\d+)$", tok)
        if m_rng:
            lo, hi = int(m_rng.group(1)), int(m_rng.group(2))
            if lo <= hi:
                out.extend(range(lo, hi + 1))
        elif re.match(r"^\d+$", tok):
            out.append(int(tok))
    return out


def parse_plan_split_table(text: str) -> dict[str, dict[str, list[int]]]:
    """Extract per-task train/val/test index lists from Markdown pipe tables when present."""
    parsed: dict[str, dict[str, list[int]]] = {}
    lines = text.splitlines()
    idx = 0
    while idx < len(lines):
        if "|" in lines[idx] and idx + 1 < len(lines) and re.search(r"\|\s*:?-{2,}", lines[idx + 1]):
            headers = [
                c.replace("**", "").replace("*", "").replace("`", "").strip().lower()
                for c in lines[idx].strip().strip("|").split("|")
            ]
            train_col = next(
                (
                    i
                    for i, h in enumerate(headers)
                    if re.search(r"\btrain(?:ing)?\b", h) and "strat" not in h and "pass" not in h
                ),
                None,
            )
            val_col = next(
                (
                    i
                    for i, h in enumerate(headers)
                    if re.search(r"\bval(?:idation)?\b", h) and "strat" not in h and "pass" not in h
                ),
                None,
            )
            test_col = next(
                (
                    i
                    for i, h in enumerate(headers)
                    if re.search(r"\btest(?:ing)?\b", h) and "strat" not in h and "pass" not in h
                ),
                None,
            )
            idx += 2
            while idx < len(lines) and "|" in lines[idx]:
                cells = [c.strip() for c in lines[idx].strip().strip("|").split("|")]
                row_txt = " ".join(cells)
                matched_tasks: list[str] = []
                for canon_key in sorted(CANONICAL_IF_TASKS, key=len, reverse=True):
                    sub = CANONICAL_IF_TASKS[canon_key]["sub_task"]
                    if canon_key in row_txt or re.search(rf"\b{re.escape(sub)}\b", row_txt):
                        matched_tasks.append(canon_key)
                if matched_tasks and train_col is not None and test_col is not None:
                    req_cols = [c for c in (train_col, val_col, test_col) if c is not None]
                    if max(req_cols) < len(cells):
                        entry: dict[str, list[int]] = {
                            "train": expand_index_spec(cells[train_col]),
                            "test": expand_index_spec(cells[test_col]),
                        }
                        if val_col is not None:
                            entry["val"] = expand_index_spec(cells[val_col])
                        if entry["train"] or entry["test"]:
                            for m_task in matched_tasks:
                                parsed[m_task] = dict(entry)
                idx += 1
            continue
        idx += 1
    return parsed


def validate_if_plan_markdown(text: str) -> list[str]:
    errs: list[str] = []
    if len(text.strip()) < 300:
        errs.append(f"plan markdown is empty or stub ({len(text.strip())} chars < 300)")

    for canon_key, meta in CANONICAL_IF_TASKS.items():
        sub = meta["sub_task"]
        ds = meta["dataset"]
        if canon_key not in text:
            errs.append(f"plan missing canonical task key {canon_key!r}")
        if sub not in text:
            errs.append(f"plan missing sub_task {sub!r}")
        if ds not in text:
            errs.append(f"plan missing exact dataset folder {ds!r}")

    if "pick_billiards_color_500" in text:
        errs.append("plan contains dataset typo 'pick_billiards_color_500' (must be 'pick_billards_color_500')")
    if "pick_follow_logic_or_500" in text:
        errs.append("plan contains dataset typo 'pick_follow_logic_or_500' (must be 'pick_follow_logic_(or)_500')")

    for eval_task in ("table_task_0_g2_op", "table_task_1_g2_op"):
        if eval_task not in text:
            errs.append(f"plan missing eval_task {eval_task!r}")

    if not re.search(r"\b309\b", text):
        errs.append("plan missing total benchmark instance count 309")
    if not re.search(r"\b75\b", text) or not re.search(r"\b159\b", text):
        errs.append("plan missing disjoint split cardinalities 75 / 75 / 159")
    for seed_num in ("100", "200", "1"):
        if not re.search(rf"\b{seed_num}\b", text):
            errs.append(f"plan missing split seed {seed_num}")

    split_rows = parse_plan_split_table(text)
    if not split_rows:
        errs.append("plan missing parseable Markdown split table covering g2op_if_* tasks")
    else:
        missing_split_tasks = sorted(set(CANONICAL_IF_TASKS) - set(split_rows))
        if missing_split_tasks:
            errs.append(f"plan split table missing tasks: {missing_split_tasks}")
        tot_train = 0
        tot_val = 0
        tot_test = 0
        for t_key, splits in split_rows.items():
            s_tr = set(splits.get("train", []))
            s_va = set(splits.get("val", []))
            s_te = set(splits.get("test", []))
            if s_tr & s_te:
                errs.append(f"plan split overlap on {t_key}: train ∩ test = {sorted(s_tr & s_te)}")
            if s_tr & s_va:
                errs.append(f"plan split overlap on {t_key}: train ∩ val = {sorted(s_tr & s_va)}")
            if s_va & s_te:
                errs.append(f"plan split overlap on {t_key}: val ∩ test = {sorted(s_va & s_te)}")
            exp_meta = CANONICAL_IF_TASKS[t_key]
            if (
                len(splits.get("train", [])) != len(exp_meta["splits"]["train"])
                or len(splits.get("val", [])) != len(exp_meta["splits"]["val"])
                or len(splits.get("test", [])) != len(exp_meta["splits"]["test"])
            ):
                errs.append(f"plan split cardinalities mismatch canonical spec for {t_key}")
            elif (
                s_tr != set(exp_meta["splits"]["train"])
                or s_va != set(exp_meta["splits"]["val"])
                or s_te != set(exp_meta["splits"]["test"])
            ):
                errs.append(f"plan split indices mismatch canonical spec for {t_key}")
            tot_train += len(s_tr)
            tot_val += len(s_va)
            tot_test += len(s_te)
        if len(split_rows) == 10 and (tot_train, tot_val, tot_test) != (75, 75, 159):
            errs.append(f"plan split totals {(tot_train, tot_val, tot_test)} != (75, 75, 159)")

    required_tokens = (
        "sugnet-dm05-genie-vm",
        "sugnet-go1-genie-vm",
        "instruction_and_robust",
        "google/gemini-4-carbon",
        "HEXASHELL_IMAGES_BYTES_MAX",
        "180000",
        "HEXASHELL_IMAGES_MAX",
        "HEXASHELL_IMAGES_LOW",
        "HEXASHELL_JPEG_QUALITY",
        "lint_skills.py",
        "manifest.json",
        "episode_explorer.html",
    )
    for tok in required_tokens:
        if tok not in text:
            errs.append(f"plan missing required operational/protocol token {tok!r}")

    if "chmod 777" not in text.lower():
        errs.append("plan must explicitly state the prohibition on chmod 777")
    for line_no, line in enumerate(text.splitlines(), start=1):
        low = line.lower()
        if "chmod" in low and "777" in low:
            if not re.search(r"\b(?:never|no|not|without|prohibit\w*|forbid\w*|avoid\w*|ban\w*|zero|don't|do\s+not)\b", low):
                errs.append(f"plan line {line_no} advocates unsafe chmod 777: {line.strip()!r}")

    if not re.search(r"report", text, re.IGNORECASE):
        errs.append("plan missing benchmark comparison report specification")
    return errs


# ---------------------------------------------------------------------------
# Feature F2 & F3: Protocol, Task Card, Demo Staging & Script Hygiene Validators
# ---------------------------------------------------------------------------


def validate_if_task_registry(
    tasks_dict: dict[str, Any],
    if_tasks: Any,
    stratified: Any,
) -> list[str]:
    errs: list[str] = []
    if tuple(if_tasks) != tuple(CANONICAL_IF_TASKS.keys()):
        errs.append(f"IF_TASKS mismatch: {tuple(if_tasks)} != {tuple(CANONICAL_IF_TASKS.keys())}")
    for canon_key, exp in CANONICAL_IF_TASKS.items():
        if canon_key not in tasks_dict:
            errs.append(f"missing task {canon_key!r} in TASKS")
            continue
        meta = tasks_dict[canon_key]
        for field in ("category", "eval_task", "sub_task", "dataset", "num_instances"):
            if meta.get(field) != exp[field]:
                errs.append(f"{canon_key}.{field}={meta.get(field)!r} != {exp[field]!r}")
        splits = meta.get("splits") or {}
        for s_name in ("train", "val", "test"):
            if tuple(splits.get(s_name, ())) != exp["splits"][s_name]:
                errs.append(f"{canon_key}.splits[{s_name!r}] mismatch")
    for s_name in ("train", "test"):
        s_map = (stratified or {}).get(s_name) or {}
        if len(s_map) != 10:
            errs.append(f"IF_STRATIFIED_EVAL_INSTANCES[{s_name!r}] has {len(s_map)} entries != 10")
        for canon_key, exp in CANONICAL_IF_TASKS.items():
            sub = exp["sub_task"]
            pair = s_map.get(canon_key) if canon_key in s_map else s_map.get(sub)
            if pair is None or tuple(pair) != exp["stratified_eval"][s_name]:
                errs.append(f"stratified[{s_name!r}][{canon_key!r}]={pair!r} != {exp['stratified_eval'][s_name]!r}")
    return errs


def validate_if_task_card(card_text: str) -> list[str]:
    errs: list[str] = []
    if not card_text.startswith("# Task card"):
        errs.append("IF task card must start with '# Task card'")
    if "problems.json" in card_text or "stage StepOut limits" in card_text:
        errs.append("IF task card leaks privileged problems.json stage StepOut limits")
    for chk in find_checker_violations(card_text):
        errs.append(f"IF task card leaks checker class name {chk!r}")
    return errs


def validate_demo_staging(keyframes_dir: Path, videos_dir: Path) -> list[str]:
    errs: list[str] = []
    idx_path = keyframes_dir / "index.json"
    if not idx_path.is_file():
        errs.append(f"missing demo keyframes index: {idx_path}")
    else:
        try:
            idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            errs.append(f"invalid JSON in {idx_path}: {exc}")
            idx_data = {}
        if not isinstance(idx_data, dict):
            errs.append("index.json root must be a JSON object")
            idx_data = {}
        for canon_key, meta in CANONICAL_IF_TASKS.items():
            ds = meta["dataset"]
            sub = meta["sub_task"]
            entry = idx_data.get(ds) or idx_data.get(sub) or idx_data.get(canon_key)
            if not isinstance(entry, dict):
                errs.append(f"index.json missing entry for dataset {ds!r}")
            else:
                if int(entry.get("demos_analyzed") or 0) <= 0:
                    errs.append(f"index.json[{ds!r}] demos_analyzed <= 0")
                fr = entry.get("frames_range")
                if not (isinstance(fr, list) and len(fr) == 2 and int(fr[1]) > 0):
                    errs.append(f"index.json[{ds!r}] invalid frames_range={fr!r}")

    for ds in CANONICAL_IF_DATASETS:
        kf_path = keyframes_dir / f"{ds}_keyframes.json"
        if not kf_path.is_file():
            errs.append(f"missing keyframe summary file {kf_path.name}")
        else:
            raw_txt = kf_path.read_text(encoding="utf-8")
            try:
                kf = json.loads(raw_txt)
            except Exception as exc:  # noqa: BLE001
                errs.append(f"corrupt JSON in {kf_path.name}: {exc}")
                continue
            if int(kf.get("demos_analyzed") or 0) <= 0:
                errs.append(f"{kf_path.name}: demos_analyzed <= 0")
            if float(kf.get("frames_median") or 0) <= 0:
                errs.append(f"{kf_path.name}: frames_median <= 0")
            if kf.get("split") == "test" or '"split": "test"' in raw_txt:
                errs.append(f"{kf_path.name}: forbidden test-split reference in demo summary")
            for chk in find_checker_violations(raw_txt):
                errs.append(f"{kf_path.name}: leaks evaluator checker name {chk!r}")

        ds_vid_dir = videos_dir / ds
        mp4s = sorted(ds_vid_dir.glob("*.mp4")) if ds_vid_dir.is_dir() else []
        if len(mp4s) < 3:
            errs.append(f"{ds}: found {len(mp4s)} demo MP4s (< 3 required)")
        for mp4 in mp4s:
            errs.extend(validate_h264_mp4(mp4))
    return errs


_CHMOD_PROHIBITION_RE = re.compile(
    r"\b(?:never|ban\w*|forbid\w*|avoid\w*|prohibit\w*|no[-_\s]+chmod)\b",
    re.IGNORECASE,
)
_CHMOD_EXEC_CALL_RE = re.compile(
    r"(?:\bos\.chmod\b|\.chmod\s*\(|\bsubprocess\b|\bos\.system\b|\bpopen\b|\bcheck_call\b|\bcheck_output\b)",
    re.IGNORECASE,
)


def _strip_python_docstrings_preserving_lines(
    script_text: str,
    source_name: str,
) -> tuple[str, ast.AST | None]:
    if source_name.lower().endswith(".sh"):
        return script_text, None
    try:
        tree = ast.parse(script_text)
    except SyntaxError:
        return script_text, None

    lines = script_text.splitlines(keepends=True)
    if not lines:
        return script_text, tree

    line_offsets = [0]
    for ln in lines:
        line_offsets.append(line_offsets[-1] + len(ln))

    chars = list(script_text)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                doc_expr = node.body[0]
                if (
                    doc_expr.lineno is not None
                    and doc_expr.end_lineno is not None
                    and doc_expr.col_offset is not None
                    and doc_expr.end_col_offset is not None
                ):
                    for lno in range(doc_expr.lineno, doc_expr.end_lineno + 1):
                        raw_ln = lines[lno - 1]
                        raw_b = raw_ln.encode("utf-8")
                        b_start = doc_expr.col_offset if lno == doc_expr.lineno else 0
                        b_end = doc_expr.end_col_offset if lno == doc_expr.end_lineno else len(raw_b)
                        c_start = len(raw_b[:b_start].decode("utf-8", errors="ignore"))
                        c_end = len(raw_b[:b_end].decode("utf-8", errors="ignore"))
                        base = line_offsets[lno - 1]
                        for idx in range(base + c_start, min(base + c_end, line_offsets[lno])):
                            if chars[idx] != "\n":
                                chars[idx] = " "
    return "".join(chars), tree


def find_chmod_777_violations(script_text: str, source_name: str = "<script>") -> list[str]:
    errs: list[str] = []
    cleaned_text, py_tree = _strip_python_docstrings_preserving_lines(script_text, source_name)
    flagged_lines: set[int] = set()

    for line_no, (orig_line, clean_line) in enumerate(
        zip(script_text.splitlines(), cleaned_text.splitlines()), start=1
    ):
        stripped = clean_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        code_part = clean_line.split("#", 1)[0]
        if py_tree is not None and not _CHMOD_EXEC_CALL_RE.search(code_part):
            code_stripped = code_part.strip()
            if (
                code_stripped.startswith("assert ")
                or code_stripped.startswith("assert(")
                or _CHMOD_PROHIBITION_RE.search(code_part)
            ):
                continue
        if (
            re.search(r"\bchmod\b[^\n]*(?:\b0?[oO]?1?777\b|\b(?:a|ugo)[+=]rwx\b)", code_part)
            or re.search(r"\b0[oO]1?777\b", code_part)
            or re.search(r"\.chmod\s*\([^)\n]*\b0?[oO]?1?777\b", code_part)
            or re.search(
                r"""['"]chmod['"]\s*,\s*(?:['"]-[A-Za-z0-9-]+['"]\s*,\s*)*['"](?:0?[oO]?1?777|(?:a|ugo)[+=]rwx)['"]""",
                code_part,
            )
        ):
            flagged_lines.add(line_no)
            errs.append(f"{source_name}:{line_no}: forbidden chmod 777 invocation: {orig_line.strip()!r}")

    if py_tree is not None:
        raw_lines = script_text.splitlines()
        for call_node in ast.walk(py_tree):
            if not isinstance(call_node, ast.Call):
                continue
            for arg in call_node.args:
                if isinstance(arg, (ast.List, ast.Tuple)) and len(arg.elts) >= 2:
                    str_elts = [
                        e.value.strip()
                        for e in arg.elts
                        if isinstance(e, ast.Constant) and isinstance(e.value, str)
                    ]
                    if (
                        str_elts
                        and Path(str_elts[0]).name == "chmod"
                        and any(
                            re.fullmatch(r"0?[oO]?1?777|(?:a|ugo)[+=]rwx", tok)
                            for tok in str_elts[1:]
                        )
                        and arg.lineno not in flagged_lines
                    ):
                        flagged_lines.add(arg.lineno)
                        snippet = (
                            raw_lines[arg.lineno - 1].strip()
                            if 1 <= arg.lineno <= len(raw_lines)
                            else "chmod"
                        )
                        errs.append(f"{source_name}:{arg.lineno}: forbidden chmod 777 invocation: {snippet!r}")
    return errs


def validate_worker_isolation_plan(workers: list[dict[str, Any]]) -> list[str]:
    """Validate GPU 2..7 restriction and per-container saved_task/output isolation."""
    errs: list[str] = []
    seen_containers: dict[str, str] = {}
    seen_outputs: dict[str, str] = {}
    for w in workers:
        gpu = int(w.get("gpu", -1))
        container = str(w.get("container") or "")
        output_mount = str(w.get("output_mount") or "")
        task = str(w.get("task") or "")
        if gpu not in {2, 3, 4, 5, 6, 7}:
            errs.append(f"worker {container or task}: forbidden GPU {gpu} (must use GPUs 2..7 only)")
        if container == "geniesim3":
            errs.append("worker must use sibling container geniesim3_if_gpu2..7, not shared 'geniesim3'")
        if container in seen_containers:
            errs.append(f"concurrent collision on container {container!r} ({seen_containers[container]} vs {task})")
        seen_containers[container] = task
        if output_mount in seen_outputs:
            errs.append(f"concurrent collision on output mount {output_mount!r} ({seen_outputs[output_mount]} vs {task})")
        seen_outputs[output_mount] = task
    return errs


# ---------------------------------------------------------------------------
# Feature F5 & F6: Skill Observability, Generalizability, Provenance & Freeze
# ---------------------------------------------------------------------------

FORBIDDEN_USD_PRIM_RE = re.compile(
    r"\bgeniesim_2025_[A-Za-z0-9_]+\b"
    r"|\bbenchmark_[A-Za-z0-9_]{4,}\b"
    r"|/World/[A-Za-z0-9_/]+"
    r"|\b[A-Za-z0-9_/-]+\.usd[ac]?\b"
    r"|\b(?:ml_body|sft|iros)_[A-Za-z0-9_]+\b"
    r"|\b(?:problems|instructions|evaluate_ret_\d+)\.json\b"
)

FORBIDDEN_CHECKER_UNCOND_RE = re.compile(
    r"\b(?:InBBox|LiftUp|PushPull|PickUpOnGripper|"
    r"RelativePositionChecker|StepOut|ActionSetWaitAny|ActionSetWaitAll|ActionList)(?:_\d+)?\b"
)

FORBIDDEN_CHECKER_AMBIG_RE = re.compile(r"\b(?:Inside|Upright|Follow)(?:_\d+)?\b")

FORBIDDEN_CHECKER_RE = re.compile(
    r"\b(?:Inside|InBBox|LiftUp|Upright|PushPull|Follow|PickUpOnGripper|"
    r"RelativePositionChecker|StepOut|ActionSetWaitAny|ActionSetWaitAll|ActionList)(?:_\d+)?\b"
)

_FLOAT_COMP_PAT = r"(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
_STRICT_DEC_COMP_PAT = r"(?:\d+\.\d+|\.\d+|(?:\d+(?:\.\d+)?|\.\d+)[eE][+-]?\d+)"

_NUM_COMP_RE = re.compile(
    rf"^`?[+-]?{_FLOAT_COMP_PAT}(?:\s*(?:\.\.|[-–]|\bto\b)\s*[+-]?{_FLOAT_COMP_PAT})?\s*(?:m\b)?`?$"
)

_NUM_OR_RANGE_PAT = rf"[+-]?{_STRICT_DEC_COMP_PAT}(?:\s*(?:\.\.|[-–]|\bto\b)\s*[+-]?{_STRICT_DEC_COMP_PAT})?"
_AXIS_SPEC_PAT = rf"`?\b[xyz]`?\s*(?:=|~|≈)\s*`?{_NUM_OR_RANGE_PAT}\s*(?:m\b)?`?"

FORBIDDEN_AXIS_PAIR_RE = re.compile(
    rf"{_AXIS_SPEC_PAT}\s*(?:,|;|/|\band\b)\s*{_AXIS_SPEC_PAT}"
)

FORBIDDEN_STANDALONE_WORLD_AXIS_RE = re.compile(
    rf"(?<![A-Za-z0-9_.])`?[xz]`?\s*(?:=|~|≈)\s*`?(?P<v1>[+-]?{_STRICT_DEC_COMP_PAT})"
    rf"(?:\s*(?:\.\.|[-–]|\bto\b)\s*(?P<v2>[+-]?{_STRICT_DEC_COMP_PAT}))?(?!\d)\s*(?:m\b)?`?"
    r"(?!`?\s*(?:deg|°|px|s\b|sec\b|%|\*(?!\*)))"
)

_UV_PAIR_PAT = r"[\(\[]\s*\d{1,4}(?:\.\d+)?\s*,\s*\d{1,4}(?:\.\d+)?\s*[\)\]]"
_UV_NAMED_PAIR_PAT = (
    r"[\(\[]?\s*`?\bu`?\s*(?:=|==|:|~|≈)\s*`?[+-]?\d{1,4}(?:\.\d+)?`?"
    r"\s*,\s*`?\bv`?\s*(?:=|==|:|~|≈)\s*`?[+-]?\d{1,4}(?:\.\d+)?`?\s*[\)\]]?"
)
FORBIDDEN_PIXEL_UV_RE = re.compile(
    r"(?:[`'\"]?\b(?:head|left_wrist|right_wrist|hand_left|hand_right|cam_head|cam_left_wrist|cam_right_wrist)\b[`'\"]?\s*,?\s*`?"
    + _UV_PAIR_PAT
    + r")"
    + r"|(?:`?\bat`?\s*=\s*`?(?:"
    + _UV_PAIR_PAT
    + r"|"
    + _UV_NAMED_PAIR_PAT
    + r"))"
    + r"|(?:`?\bpoints`?\s*=\s*`?[\(\[]?\s*(?:"
    + _UV_PAIR_PAT
    + r"|"
    + _UV_NAMED_PAIR_PAT
    + r"))"
    + r"|(?:"
    + _UV_NAMED_PAIR_PAT
    + r")"
    + r"|(?:\b(?:to_world|measure)\s*\([^)\n]*"
    + _UV_PAIR_PAT
    + r")"
    + r"|(?:\b(?:to_world|measure)\s*\(\s*(?:cam\s*=\s*)?(?:['\"][^'\"]+['\"]|[A-Za-z_]\w*)\s*,\s*\d{1,4}(?:\.\d+)?\s*,\s*\d{1,4}(?:\.\d+)?\s*(?=[,\)])(?!\s*,\s*\d))"
    + r"|(?<![A-Za-z0-9_.])`?[uv]`?\s*(?:=|==|~|≈)\s*`?[~≈+-]?\d{1,4}\b(?!\.\d)"
)


def find_checker_violations(text: str) -> list[str]:
    """Detect forbidden GenieSim checker class names while exempting un-backticked sentence-initial English."""
    violations: list[str] = []
    for m in FORBIDDEN_CHECKER_UNCOND_RE.finditer(text):
        violations.append(m.group(0))
    for m in FORBIDDEN_CHECKER_AMBIG_RE.finditer(text):
        tok = m.group(0)
        start, end = m.start(), m.end()
        if "_" in tok:
            violations.append(tok)
            continue
        char_before = text[start - 1] if start > 0 else ""
        char_after = text[end] if end < len(text) else ""
        if char_before in ("`", "'", '"') or char_after in ("`", "'", '"'):
            violations.append(tok)
            continue
        after_slice = text[end : end + 32]
        if re.match(
            r"^\s*(?:[:=/]|\b(?:stage|checker|score|timer|pass(?:es|ed)?|threshold)\b)",
            after_slice,
            re.IGNORECASE,
        ):
            violations.append(tok)
            continue
        line_start = text.rfind("\n", 0, start) + 1
        before_on_line = text[line_start:start]
        is_clause_initial = bool(
            re.fullmatch(r"\s*(?:(?:[-*+]|>|\d+[.)])\s+)*", before_on_line)
            or re.search(r"(?:[.!?;:—]|--|\()\s*$", before_on_line)
        )
        if not is_clause_initial:
            violations.append(tok)
    return violations


def _extract_comp_floats(part: str) -> list[str]:
    protected = re.sub(r"(?<=[eE])([+-])(?=\d)", r"__EXP\1__", part)
    normalized = re.sub(r"(?<=\d)\s*(?:\.\.|[-–]|\bto\b)\s*", " ", protected)
    restored = normalized.replace("__EXP+__", "+").replace("__EXP-__", "-")
    return re.findall(rf"[+-]?{_FLOAT_COMP_PAT}", restored)


def _iter_balanced_3d_candidates(text: str) -> list[tuple[int, int, list[str]]]:
    stack: list[tuple[str, int]] = []
    spans: list[tuple[int, int, str]] = []
    matching = {")": "(", "]": "["}
    for idx, ch in enumerate(text):
        if ch in ("(", "["):
            stack.append((ch, idx))
        elif ch in (")", "]"):
            want = matching[ch]
            while stack and stack[-1][0] != want:
                stack.pop()
            if stack and stack[-1][0] == want:
                _, o_idx = stack.pop()
                spans.append((o_idx, idx + 1, text[o_idx + 1 : idx]))
    spans.sort(key=lambda item: item[0])

    out: list[tuple[int, int, list[str]]] = []
    for s_idx, e_idx, inner in spans:
        if "\n" in inner and len(inner) > 120:
            continue
        parts_raw: list[str] = []
        depth = 0
        cur: list[str] = []
        in_q: str | None = None
        k = 0
        while k < len(inner):
            c = inner[k]
            if in_q is not None:
                cur.append(c)
                if c == "\\" and k + 1 < len(inner):
                    k += 1
                    cur.append(inner[k])
                elif c == in_q:
                    in_q = None
                k += 1
                continue
            if c in ("'", '"'):
                in_q = c
                cur.append(c)
            elif c in ("(", "[", "{"):
                depth += 1
                cur.append(c)
            elif c in (")", "]", "}"):
                depth = max(0, depth - 1)
                cur.append(c)
            elif c == "," and depth == 0:
                parts_raw.append("".join(cur))
                cur = []
            else:
                cur.append(c)
            k += 1
        parts_raw.append("".join(cur))
        if len(parts_raw) == 4 and not parts_raw[3].strip().strip("`").strip():
            parts_raw = parts_raw[:3]
        if len(parts_raw) != 3:
            continue
        cleaned: list[str] = []
        for p_raw in parts_raw:
            s_tok = p_raw.strip().strip("`").strip()
            while len(s_tok) >= 2 and s_tok[0] == "(" and s_tok[-1] == ")":
                sub_in = s_tok[1:-1].strip().strip("`").strip()
                d_sub = 0
                ok_sub = True
                for ch_s in sub_in:
                    if ch_s in ("(", "["):
                        d_sub += 1
                    elif ch_s in (")", "]"):
                        d_sub -= 1
                        if d_sub < 0:
                            ok_sub = False
                            break
                    elif ch_s == "," and d_sub == 0:
                        ok_sub = False
                        break
                if ok_sub and d_sub == 0:
                    s_tok = sub_in
                else:
                    break
            cleaned.append(s_tok)
        out.append((s_idx, e_idx, cleaned))
    return out


def find_observability_violations(text: str) -> list[str]:
    errs: list[str] = []
    for m in FORBIDDEN_USD_PRIM_RE.finditer(text):
        errs.append(f"forbidden USD/internal identifier: {m.group(0)!r}")
    for chk in find_checker_violations(text):
        errs.append(f"forbidden checker class name: {chk!r}")

    for s_idx, e_idx, parts in _iter_balanced_3d_candidates(text):
        suffix = text[e_idx : min(len(text), e_idx + 16)]
        if re.match(r"^`?\s*(?:deg(?:rees?)?|°|px)\b", suffix, re.IGNORECASE):
            continue
        prefix_wide = text[max(0, s_idx - 36) : s_idx]
        if re.search(
            r"\b`?(?:angles?|euler|rpy|pyr|deg|degrees|pitch|yaw|roll)`?\s*(?:in\s+|median\s*)?[=:~]?\s*[~≈`]?$",
            prefix_wide,
            re.IGNORECASE,
        ):
            continue
        prefix = text[max(0, s_idx - 28) : s_idx]
        by_kw = bool(re.search(r"(?:`?\bby`?\s*=\s*`?|\bby\s+`?)$", prefix))
        abs_kw = bool(
            re.search(
                r"`?\b(?:at|pos|position|xyz|world|tcp|tcp_xyz)`?\s*(?:=|~|≈|:|\bis\b|\bat\b)?\s*`?$",
                prefix,
                re.IGNORECASE,
            )
        )
        raw_span = text[s_idx:e_idx]

        if all(_NUM_COMP_RE.match(p) for p in parts):
            part_toks = [_extract_comp_floats(p) for p in parts]
            all_toks = [t for sub_t in part_toks for t in sub_t]
            if not all_toks or not any(("." in t or "e" in t.lower()) for t in all_toks):
                continue
            part_maxes = [max(abs(float(t)) for t in toks) for toks in part_toks if toks]
            max_val = max(part_maxes)
            if max_val > 2.5 or max_val == 0.0:
                continue
            non_zero = sum(1 for v in part_maxes if v > 0.0)
            if by_kw and max_val <= 0.45:
                continue
            if not by_kw and not abs_kw and max_val <= 0.25:
                continue
            if not by_kw and not abs_kw and non_zero == 1 and max_val <= 0.35:
                continue
            errs.append(f"forbidden hardcoded world (x, y, z) coordinate: {raw_span!r}")
        else:
            decimal_vals: list[float] = []
            for p in parts:
                if _NUM_COMP_RE.match(p):
                    toks = _extract_comp_floats(p)
                    if any(("." in t or "e" in t.lower()) for t in toks):
                        decimal_vals.append(max(abs(float(t)) for t in toks))
            if (
                len(decimal_vals) >= 2
                and all(v <= 2.5 for v in decimal_vals)
                and max(decimal_vals) > 0.35
                and not (by_kw and max(decimal_vals) <= 0.45)
            ) or (len(decimal_vals) == 1 and 0.45 <= decimal_vals[0] <= 2.5 and not by_kw):
                errs.append(f"forbidden hardcoded world (x, y, z) coordinate: {raw_span!r}")

    axis_pair_spans: list[tuple[int, int]] = []
    for m in FORBIDDEN_AXIS_PAIR_RE.finditer(text):
        floats = [abs(float(v)) for v in re.findall(rf"[+-]?{_STRICT_DEC_COMP_PAT}", m.group(0))]
        if floats and max(floats) > 0.15:
            axis_pair_spans.append((m.start(), m.end()))
            errs.append(f"forbidden hardcoded world axis coordinates: {m.group(0)!r}")

    for m in FORBIDDEN_STANDALONE_WORLD_AXIS_RE.finditer(text):
        if any(s <= m.start() and m.end() <= e for s, e in axis_pair_spans):
            continue
        v1 = float(m.group("v1"))
        v2 = float(m.group("v2")) if m.group("v2") is not None else v1
        if 0.45 <= v1 <= 1.25 and 0.45 <= v2 <= 1.25:
            errs.append(f"forbidden hardcoded world axis coordinates: {m.group(0)!r}")

    for m in FORBIDDEN_PIXEL_UV_RE.finditer(text):
        errs.append(f"forbidden hardcoded pixel (u, v) coordinate: {m.group(0)!r}")
    return errs


def audit_if_skill_markdown(path: Path, *, expected_sub_task: str | None = None) -> list[str]:
    lint_mod = load_lint_skills_module()
    errs = list(lint_mod.lint_file(path))
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    sub = expected_sub_task or path.stem
    if not lines or lines[0].strip() != f"# {sub}":
        errs.append(f"{path.name}:1: title {lines[0] if lines else ''!r} != '# {sub}'")

    # Ensure ## Judging is non-empty for authored IF skills
    sec_text: dict[str, list[str]] = {}
    cur = None
    for ln in lines:
        if ln.startswith("## "):
            cur = ln.strip()
            sec_text[cur] = []
        elif cur is not None:
            sec_text[cur].append(ln)
    if not "\n".join(sec_text.get("## Judging", [])).strip():
        errs.append(f"{path.name}: section '## Judging' is empty")

    errs.extend(f"{path.name}: {v}" for v in find_observability_violations(text))

    if not re.search(
        r"(?:\b(?:robot\.)?(?:find|measure|to_world)\b|\.(?:center|top|on_z|size|grip_yaw)\b)",
        text,
    ):
        errs.append(f"{path.name}: missing dynamic perception/measurement primitives (robot.find/measure)")
    if not re.search(
        r"(?:\b(?:robot\.)?(?:look|state|image|depth|to_pixel)\b|\.(?:holding|ok|opening)\b|\b(?:holding|opening|dry_run)\b)",
        text,
    ):
        errs.append(f"{path.name}: missing closed-loop verification primitives (robot.look/.holding/state)")
    if not re.search(r"\b(?:instruction|robot\.task|left|right)\b", text, re.IGNORECASE):
        errs.append(f"{path.name}: missing dynamic instruction/arm parameterization")
    return errs


_PROSE_TEST_LEAK_RE = re.compile(
    r"\bsplit\s*(?:=|:)\s*['\"]?test['\"]?\b"
    r"|\bseed\s*(?:=|==|:|~|\bis\b)\s*1\b(?!\d)"
    r"|\bheld[-_\s]?out\b"
    r"|\btest[-_\s]*(?:split|set|episodes?|eps?|runs?|instances?|pass|seeds?|eval\w*)\b"
    r"|_s1\b",
    re.IGNORECASE,
)

_EP_DIR_NAME_RE = re.compile(
    r"^(?:g2op_if_)?(?P<sub>[a-z0-9_]+?)_i(?P<iid>\d+)_s(?P<seed>\d+)(?:-|$)"
)


def validate_skill_provenance(
    skill_path: Path,
    text: str,
    *,
    max_train_eps: int | None = None,
    max_demos: int = 500,
) -> list[str]:
    errs: list[str] = []
    sub_task = skill_path.stem
    canon_key = f"g2op_if_{sub_task}"
    meta = CANONICAL_IF_TASKS.get(canon_key)
    has_positive_citation = any(
        int(m_pos.group(1)) > 0
        for m_pos in re.finditer(r"\b(\d+)\s+(?:eps?|runs?|demos?)\b", text)
    )

    for m in re.finditer(r"\b(\d+)\s+(eps?|runs?)\b", text):
        n_eps = int(m.group(1))
        if n_eps <= 0:
            line_start = text.rfind("\n", 0, m.start()) + 1
            line_end_raw = text.find("\n", m.end())
            line_end = len(text) if line_end_raw == -1 else line_end_raw
            line_txt = text[line_start:line_end]
            rel_s = m.start() - line_start
            rel_e = m.end() - line_start

            stack: list[int] = []
            enclosing_spans: list[tuple[int, int]] = []
            for idx, ch in enumerate(line_txt):
                if ch == "(":
                    stack.append(idx)
                elif ch == ")" and stack:
                    o_idx = stack.pop()
                    if o_idx <= rel_s and rel_e <= idx + 1:
                        enclosing_spans.append((o_idx, idx + 1))
            unclosed_before = any(o_idx <= rel_s for o_idx in stack)

            if enclosing_spans:
                outer_o, outer_c = enclosing_spans[-1]
                paren_slice = line_txt[outer_o:outer_c]
                has_pos_in_paren = bool(
                    re.search(r"\b[1-9]\d*\s+(?:eps?|runs?|demos?)\b", paren_slice)
                )
                if has_positive_citation and has_pos_in_paren:
                    continue
            elif not unclosed_before and has_positive_citation:
                continue
            errs.append(f"{skill_path.name}: invalid 0 episode citation {m.group(0)!r}")
        if max_train_eps is not None and n_eps > max_train_eps:
            errs.append(
                f"{skill_path.name}: cites {n_eps} eps > {max_train_eps} recorded non-test episodes"
            )
    for m in re.finditer(r"\b(\d+)\s+demos?\b", text):
        n_demos = int(m.group(1))
        if n_demos <= 0 or n_demos > max_demos:
            errs.append(f"{skill_path.name}: demo citation {n_demos} outside 1..{max_demos}")

    if _PROSE_TEST_LEAK_RE.search(text):
        errs.append(f"{skill_path.name}: references held-out test split or test seed=1")

    if meta is not None:
        test_ids = set(meta["splits"]["test"])
        iid_pat = re.compile(
            r"\b(?:(?:scene_)?instances?(?:_id)?|iid)\s*(?:=|:|#)?\s*(\d+(?:\s*(?:,|\band\b)\s*\d+)*)\b"
            r"|\bi\s*=\s*(\d{1,2})\b"
            r"|\bi(\d{1,2})\b",
            re.IGNORECASE,
        )
        for m_iid in iid_pat.finditer(text):
            if m_iid.group(1):
                cand_iids = [int(x) for x in re.findall(r"\d+", m_iid.group(1))]
            else:
                cand_iids = [int(m_iid.group(2) or m_iid.group(3))]
            for iid in cand_iids:
                if iid in test_ids:
                    errs.append(f"{skill_path.name}: cites held-out test instance id {iid}")
    return errs


def parse_utc_iso(ts_str: str) -> dt.datetime:
    cleaned = ts_str.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    parsed = dt.datetime.fromisoformat(cleaned)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def scan_prefreeze_test_episodes_in_runs(runs_dir: Path, freeze_dt: dt.datetime) -> list[str]:
    """Scan runs/*/* on disk to reject any held-out IF test episode created prior to frozen_at_utc."""
    errs: list[str] = []
    if not runs_dir.is_dir():
        return errs
    floor_dt = freeze_dt.replace(microsecond=0)
    for sub_run in sorted(runs_dir.iterdir()):
        if not sub_run.is_dir() or sub_run.is_symlink():
            continue
        for ep_dir in sorted(sub_run.iterdir()):
            if not ep_dir.is_dir() or ep_dir.is_symlink():
                continue
            res_p = ep_dir / "result.json"
            prompt_p = ep_dir / "prompt.md"
            canon_t: str | None = None
            iids_seen: set[int] = set()
            splits_seen: set[str] = set()
            ref_file: Path | None = None

            if res_p.is_file():
                ref_file = res_p
                try:
                    res = json.loads(res_p.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    res = {}
                if isinstance(res, dict):
                    raw_t = str(res.get("task") or "")
                    sub_t = str(res.get("sub_task_name") or "")
                    if raw_t in CANONICAL_IF_TASKS:
                        canon_t = raw_t
                    elif f"g2op_if_{sub_t}" in CANONICAL_IF_TASKS:
                        canon_t = f"g2op_if_{sub_t}"
                    raw_iid = res.get("scene_instance_id")
                    if isinstance(raw_iid, int) and not isinstance(raw_iid, bool):
                        iids_seen.add(raw_iid)
                    sp_res = str(res.get("split") or "").strip().lower()
                    if sp_res:
                        splits_seen.add(sp_res)

            is_test = bool(
                canon_t is not None
                and (
                    "test" in splits_seen
                    or any(i in CANONICAL_IF_TASKS[canon_t]["splits"]["test"] for i in iids_seen)
                )
            )

            if not is_test and prompt_p.is_file():
                if ref_file is None:
                    ref_file = prompt_p
                p_txt = prompt_p.read_text(encoding="utf-8", errors="replace")
                m_card = re.search(
                    r"Task:\s*(g2op_if_[a-z0-9_]+)\s*\([^)]*scene_instance_id:\s*(\d+)\s*,\s*split:\s*([a-z]+)\)",
                    p_txt,
                )
                if m_card and m_card.group(1) in CANONICAL_IF_TASKS:
                    if canon_t is None:
                        canon_t = m_card.group(1)
                    iids_seen.add(int(m_card.group(2)))
                    splits_seen.add(m_card.group(3).lower())
                    ref_file = prompt_p

            if canon_t is None or not iids_seen:
                m_dir = _EP_DIR_NAME_RE.match(ep_dir.name)
                if m_dir:
                    cand_canon = f"g2op_if_{m_dir.group('sub')}"
                    if cand_canon in CANONICAL_IF_TASKS:
                        if canon_t is None:
                            canon_t = cand_canon
                        if canon_t == cand_canon:
                            iids_seen.add(int(m_dir.group("iid")))
                            if int(m_dir.group("seed")) == SPLIT_SEEDS["test"]:
                                splits_seen.add("test")

            if ref_file is None:
                ref_file = next((p for p in sorted(ep_dir.iterdir()) if p.is_file()), None)

            if canon_t is None:
                continue
            is_test = ("test" in splits_seen) or any(
                i in CANONICAL_IF_TASKS[canon_t]["splits"]["test"] for i in iids_seen
            )
            if not is_test:
                continue

            rel_label = f"{sub_run.name}/{ep_dir.name}"
            stamp = parse_episode_utc_timestamp(ep_dir.name)
            if stamp is None:
                errs.append(f"{rel_label}: held-out test episode missing -YYYYMMDDTHHMMSS UTC timestamp")
            elif stamp < floor_dt:
                errs.append(
                    f"pre-freeze held-out test episode in {rel_label}: "
                    f"stamp {stamp.isoformat()} precedes frozen_at_utc {freeze_dt.isoformat()}"
                )
            if ref_file is not None and ref_file.stat().st_mtime < freeze_dt.timestamp() - 1.0:
                errs.append(
                    f"pre-freeze held-out test artifact mtime in {rel_label}: "
                    f"mtime precedes frozen_at_utc {freeze_dt.isoformat()}"
                )
    return errs


def validate_manifest_freeze(freeze_path: Path, skills_dir: Path) -> list[str]:
    errs: list[str] = []
    if not freeze_path.is_file():
        return [f"missing manifest freeze file: {freeze_path}"]
    manifest_path = skills_dir / "manifest.json"
    if not manifest_path.is_file():
        return [f"missing skills manifest: {manifest_path}"]

    try:
        freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return [f"invalid JSON in {freeze_path}: {exc}"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return [f"invalid JSON in {manifest_path}: {exc}"]

    freeze_dt: dt.datetime | None = None
    try:
        freeze_dt = parse_utc_iso(str(freeze.get("frozen_at_utc") or ""))
    except Exception as exc:  # noqa: BLE001
        errs.append(f"invalid frozen_at_utc {freeze.get('frozen_at_utc')!r}: {exc}")

    if freeze.get("manifest_path") != "skills/geniesim/manifest.json":
        errs.append(f"unexpected manifest_path={freeze.get('manifest_path')!r}")

    actual_manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if freeze.get("manifest_sha256") != actual_manifest_sha:
        errs.append(
            f"manifest_sha256 drift: freeze={freeze.get('manifest_sha256')!r} != disk={actual_manifest_sha!r}"
        )

    if_hashes = freeze.get("if_skill_sha256")
    manifest_files = manifest.get("files") or {}
    if not isinstance(if_hashes, dict) or set(if_hashes.keys()) != set(CANONICAL_IF_SKILL_FILES):
        errs.append(f"if_skill_sha256 keys mismatch 10 canonical IF skill files: {sorted(if_hashes or {})}")
    else:
        for fname in CANONICAL_IF_SKILL_FILES:
            md_path = skills_dir / fname
            if not md_path.is_file():
                errs.append(f"missing skill file on disk: {md_path}")
                continue
            disk_sha = hashlib.sha256(md_path.read_bytes()).hexdigest()
            if if_hashes[fname] != disk_sha:
                errs.append(f"{fname} SHA-256 drift vs freeze: {if_hashes[fname]} != {disk_sha}")
            if manifest_files.get(fname) != disk_sha:
                errs.append(f"{fname} SHA-256 drift vs manifest.json: {manifest_files.get(fname)} != {disk_sha}")

    local_pre = freeze.get("local_test_runs_before_freeze")
    vm_pre = freeze.get("vm_test_runs_before_freeze")
    if local_pre != []:
        errs.append(f"non-empty local_test_runs_before_freeze: {local_pre!r}")
    if vm_pre != []:
        errs.append(f"non-empty vm_test_runs_before_freeze: {vm_pre!r}")

    if freeze_dt is not None:
        errs.extend(scan_prefreeze_test_episodes_in_runs(freeze_path.parent, freeze_dt))
    return errs


def run_optional_cli_script(
    script_path: Path,
    *,
    cwd: Path,
    extra_args: list[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    cmd = [str(VENV_PYTHON), "-B", str(script_path)] + (extra_args or [])
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=30)
    return proc


# ---------------------------------------------------------------------------
# Feature F4, F6 & F7: Episode Dir, Verdict Sync, Prompt Skill & Paired Runs
# ---------------------------------------------------------------------------

PROMPT_SKILL_RE = re.compile(
    r"\n## Notes for this task\n\n(.*?)\n\nYou have up to \d+ replies",
    re.DOTALL,
)


def extract_prompt_skill_note(prompt_text: str) -> str | None:
    m = PROMPT_SKILL_RE.search(prompt_text)
    if m:
        return m.group(1)
    marker = "\n## Notes for this task\n\n"
    if marker in prompt_text:
        after = prompt_text.split(marker, 1)[1]
        return after.split("\n\nYou have up to ", 1)[0]
    return None


def skill_sha256_matches(extracted_note: str, expected_sha256: str) -> bool:
    """Account for session.py:47 .strip() stripping trailing newline vs raw file SHA-256."""
    stripped = extracted_note.strip()
    candidates = (
        extracted_note,
        extracted_note + "\n",
        stripped,
        stripped + "\n",
        stripped + "\r\n",
    )
    return any(hashlib.sha256(c.encode("utf-8")).hexdigest() == expected_sha256 for c in candidates)


def parse_episode_utc_timestamp(ep_dir_name: str) -> dt.datetime | None:
    m = re.search(r"-(\d{8}T\d{6})(?:-\d+)?$", ep_dir_name)
    if not m:
        return None
    return dt.datetime.strptime(m.group(1), "%Y%m%dT%H%M%S").replace(tzinfo=dt.timezone.utc)


def reconcile_episode_evaluate_ret(ep_dir: Path, res: dict[str, Any]) -> list[str]:
    """Reconcile result.json progress/verdict.e2e/success against evaluate_ret_00.json when present."""
    errs: list[str] = []
    task = str(res.get("task") or "")
    sub_task = str(res.get("sub_task_name") or "")
    iid = res.get("scene_instance_id")
    eval_task = CANONICAL_IF_TASKS.get(task, {}).get("eval_task", "")
    run_dir = ep_dir.parent

    candidates: list[Path] = [ep_dir / "evaluate_ret_00.json"]
    if sub_task and isinstance(iid, int) and not isinstance(iid, bool):
        if eval_task:
            candidates.append(
                run_dir / "geniesim_output" / "benchmark" / eval_task / f"{sub_task}_i{iid}" / "evaluate_ret_00.json"
            )
            candidates.append(
                run_dir / "geniesim_output" / eval_task / f"{sub_task}_i{iid}" / "evaluate_ret_00.json"
            )
        candidates.append(run_dir / "geniesim_output" / f"{sub_task}_i{iid}" / "evaluate_ret_00.json")

    existing = [p for p in candidates if p.is_file()]
    if not existing and sub_task and eval_task and run_dir.is_dir():
        same_sub_eps = [
            d for d in run_dir.iterdir()
            if d.is_dir() and d.name.startswith(f"{sub_task}_i") and (d / "result.json").is_file()
        ]
        if len(same_sub_eps) <= 1:
            for shared_p in (
                run_dir / "geniesim_output" / "benchmark" / eval_task / sub_task / "evaluate_ret_00.json",
                run_dir / "geniesim_output" / eval_task / sub_task / "evaluate_ret_00.json",
            ):
                if shared_p.is_file():
                    existing.append(shared_p)

    verdict = res.get("verdict") if isinstance(res.get("verdict"), dict) else {}
    res_prog = res.get("progress")
    if not isinstance(res_prog, (int, float)) or isinstance(res_prog, bool) or "e2e" not in verdict:
        return errs

    want_inst = str(res.get("instruction") or "").strip()
    for ev_path in existing:
        try:
            ev = json.loads(ev_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            errs.append(f"{ep_dir.name}: invalid JSON in {ev_path.name}: {exc}")
            continue
        details = ev.get("details")
        stats = ev.get("statistics") if isinstance(ev.get("statistics"), dict) else {}
        if isinstance(details, list) and len(details) == 1 and isinstance(details[0], dict):
            d0 = details[0]
            scores = (d0.get("result") or {}).get("scores") or {}
            raw_steps = scores.get("STEPS") or stats.get("weighted_step_scores") or []
            exp_e2e = (
                float(scores["E2E"])
                if "E2E" in scores
                else (float(stats["average_e2e"]) if "average_e2e" in stats else None)
            )
            stat_avg = float(stats["average"]) if "average" in stats else None
            steps_mean = (
                sum(float(s.get("score", 0.0)) for s in raw_steps) / len(raw_steps)
                if raw_steps
                else stat_avg
            )
            prog_cands = [v for v in (stat_avg, steps_mean) if v is not None]
            if prog_cands and min(abs(float(res_prog) - v) for v in prog_cands) > 2e-3:
                errs.append(
                    f"{ep_dir.name}: progress={res_prog} contradicts {ev_path.name} ({prog_cands})"
                )
            if exp_e2e is not None:
                if abs(float(verdict["e2e"]) - exp_e2e) > 1e-3:
                    errs.append(
                        f"{ep_dir.name}: verdict.e2e={verdict['e2e']} contradicts {ev_path.name} E2E={exp_e2e}"
                    )
                if res.get("success") is not bool(exp_e2e >= 0.99):
                    errs.append(
                        f"{ep_dir.name}: success={res.get('success')!r} contradicts {ev_path.name} E2E={exp_e2e}"
                    )
        elif isinstance(details, list) and len(details) >= 2 and all(isinstance(x, dict) for x in details):
            matched = (
                next((d for d in details if str(d.get("task_instruction") or "").strip() == want_inst), None)
                if want_inst
                else None
            )
            detail = matched if matched is not None else details[0]
            scores = (detail.get("result") or {}).get("scores") or {}
            raw_steps = scores.get("STEPS") or []
            exp_e2e = float(scores["E2E"]) if "E2E" in scores else None
            exp_prog = (
                sum(float(s.get("score", 0.0)) for s in raw_steps) / len(raw_steps)
                if raw_steps
                else exp_e2e
            )
            if exp_prog is not None and abs(float(res_prog) - exp_prog) > 2e-3:
                errs.append(
                    f"{ep_dir.name}: progress={res_prog} contradicts matched detail in {ev_path.name} ({exp_prog})"
                )
            if exp_e2e is not None:
                if abs(float(verdict["e2e"]) - exp_e2e) > 1e-3:
                    errs.append(
                        f"{ep_dir.name}: verdict.e2e={verdict['e2e']} contradicts matched detail E2E={exp_e2e}"
                    )
                if res.get("success") is not bool(exp_e2e >= 0.99):
                    errs.append(
                        f"{ep_dir.name}: success={res.get('success')!r} contradicts matched detail E2E={exp_e2e}"
                    )
        else:
            errs.append(f"{ep_dir.name}: empty or invalid details in {ev_path.name}")
    return errs


def validate_episode_dir(
    ep_dir: Path,
    *,
    expected_split: str,
    expected_seed: int,
    expected_skills: bool,
    check_video: bool = True,
) -> list[str]:
    errs: list[str] = []
    res_path = ep_dir / "result.json"
    if not res_path.is_file():
        return [f"{ep_dir.name}: missing result.json"]
    try:
        res = json.loads(res_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return [f"{ep_dir.name}: invalid JSON in result.json: {exc}"]

    task = str(res.get("task") or "")
    sub_task = str(res.get("sub_task_name") or "")
    if task not in CANONICAL_IF_TASKS:
        errs.append(f"{ep_dir.name}: unknown IF task {task!r}")
    else:
        meta = CANONICAL_IF_TASKS[task]
        if sub_task != meta["sub_task"]:
            errs.append(f"{ep_dir.name}: sub_task_name={sub_task!r} != {meta['sub_task']!r}")
        iid = res.get("scene_instance_id")
        if isinstance(iid, bool) or not isinstance(iid, int) or iid not in meta["splits"][expected_split]:
            errs.append(
                f"{ep_dir.name}: scene_instance_id={iid!r} not in {expected_split} split for {task}"
            )

    if res.get("split") != expected_split:
        errs.append(f"{ep_dir.name}: split={res.get('split')!r} != {expected_split!r}")
    raw_seed = res.get("seed")
    if isinstance(raw_seed, bool) or not isinstance(raw_seed, int) or raw_seed != expected_seed:
        errs.append(f"{ep_dir.name}: seed={raw_seed!r} != {expected_seed}")

    settings = res.get("settings") or {}
    card = res.get("card") or {}
    if settings.get("model") != "google/gemini-4-carbon":
        errs.append(f"{ep_dir.name}: settings.model={settings.get('model')!r} != 'google/gemini-4-carbon'")
    if settings.get("skills") is not expected_skills:
        errs.append(f"{ep_dir.name}: settings.skills={settings.get('skills')!r} != {expected_skills}")
    if card.get("skill") is not expected_skills:
        errs.append(f"{ep_dir.name}: card.skill={card.get('skill')!r} != {expected_skills}")

    if int(settings.get("images_bytes_max") or 999999) > 180000:
        errs.append(f"{ep_dir.name}: images_bytes_max={settings.get('images_bytes_max')} > 180000")
    if int(settings.get("images_max") or 99) > 6:
        errs.append(f"{ep_dir.name}: images_max={settings.get('images_max')} > 6")
    if int(settings.get("images_low") or 99) > 4:
        errs.append(f"{ep_dir.name}: images_low={settings.get('images_low')} > 4")
    if int(settings.get("jpeg_quality") or 100) > 65:
        errs.append(f"{ep_dir.name}: jpeg_quality={settings.get('jpeg_quality')} > 65")

    progress = res.get("progress")
    verdict = res.get("verdict")
    if progress is None or not isinstance(progress, (int, float)) or isinstance(progress, bool):
        errs.append(f"{ep_dir.name}: unsynced or invalid progress={progress!r}")
    elif not (0.0 - 1e-6 <= float(progress) <= 1.0 + 1e-6):
        errs.append(f"{ep_dir.name}: progress={progress} outside [0.0, 1.0]")

    req_verdict_keys = {"code", "msg", "e2e", "progress", "step_scores", "steps_list", "duration"}
    if not isinstance(verdict, dict) or not req_verdict_keys.issubset(verdict.keys()):
        errs.append(
            f"{ep_dir.name}: verdict missing required evaluate_ret_00.json keys "
            f"(got {sorted(verdict.keys()) if isinstance(verdict, dict) else type(verdict).__name__})"
        )
    else:
        e2e_val = float(verdict["e2e"])
        expected_success = bool(e2e_val >= 0.99)
        if res.get("success") is not expected_success:
            errs.append(
                f"{ep_dir.name}: success={res.get('success')!r} contradicts verdict.e2e={e2e_val}"
            )
        if isinstance(progress, (int, float)) and abs(float(progress) - float(verdict["progress"])) > 1e-3:
            errs.append(
                f"{ep_dir.name}: progress={progress} != verdict.progress={verdict['progress']}"
            )
        errs.extend(reconcile_episode_evaluate_ret(ep_dir, res))

    for fname in ("prompt.md", "transcript.json", "events.jsonl", "states.jsonl"):
        fpath = ep_dir / fname
        if not fpath.is_file() or fpath.stat().st_size == 0:
            errs.append(f"{ep_dir.name}: missing or empty {fname}")
    if not (ep_dir / "cells.jsonl").is_file():
        errs.append(f"{ep_dir.name}: missing cells.jsonl")

    prompt_path = ep_dir / "prompt.md"
    if prompt_path.is_file():
        p_txt = prompt_path.read_text(encoding="utf-8")
        has_notes = "## Notes for this task" in p_txt
        if expected_skills and not has_notes:
            errs.append(f"{ep_dir.name}: skills=True but prompt.md lacks '## Notes for this task'")
        if not expected_skills and has_notes:
            errs.append(f"{ep_dir.name}: skills=False but prompt.md contains '## Notes for this task'")

    pics_dir = ep_dir / "pictures"
    jpgs = list(pics_dir.glob("*.jpg")) if pics_dir.is_dir() else []
    if len(jpgs) < 3:
        errs.append(f"{ep_dir.name}: expected >=3 JPEGs in pictures/, found {len(jpgs)}")

    if check_video:
        errs.extend(validate_h264_mp4(ep_dir / "rollout_tiled.mp4", expected_size=(640, 702)))
    return errs


def validate_if_run_directory(
    run_dir: Path,
    *,
    split: str,
    seed: int,
    skills: bool,
    expected_count: int = 20,
    check_videos: bool = True,
) -> list[str]:
    errs: list[str] = []
    if not run_dir.is_dir():
        return [f"missing run directory: {run_dir}"]
    ep_dirs = sorted(
        d for d in run_dir.iterdir()
        if d.is_dir() and (d / "result.json").is_file()
    )
    if len(ep_dirs) != expected_count:
        errs.append(f"{run_dir.name}: expected {expected_count} episodes, found {len(ep_dirs)}")

    seen_keys: set[tuple[str, int, int]] = set()
    expected_keys = {
        (t_key, iid, seed)
        for t_key, meta in CANONICAL_IF_TASKS.items()
        for iid in meta["stratified_eval"][split]
    }
    for ep_dir in ep_dirs:
        errs.extend(
            validate_episode_dir(
                ep_dir,
                expected_split=split,
                expected_seed=seed,
                expected_skills=skills,
                check_video=check_videos,
            )
        )
        try:
            res = json.loads((ep_dir / "result.json").read_text(encoding="utf-8"))
            key = (str(res.get("task")), int(res.get("scene_instance_id", -1)), int(res.get("seed", -1)))
            if key in seen_keys:
                errs.append(f"{run_dir.name}: duplicate episode key {key}")
            seen_keys.add(key)
        except Exception:  # noqa: BLE001
            pass

    if seen_keys != expected_keys:
        missing = sorted(expected_keys - seen_keys)
        extra = sorted(seen_keys - expected_keys)
        if missing:
            errs.append(f"{run_dir.name}: missing stratified {split} keys {missing}")
        if extra:
            errs.append(f"{run_dir.name}: unexpected episode keys {extra}")
    return errs


def validate_paired_test_runs(
    noskills_dir: Path,
    skills_dir_runs: Path,
    *,
    freeze_path: Path | None = None,
    skills_md_dir: Path | None = None,
) -> list[str]:
    errs: list[str] = []
    errs.extend(validate_if_run_directory(noskills_dir, split="test", seed=1, skills=False))
    errs.extend(validate_if_run_directory(skills_dir_runs, split="test", seed=1, skills=True))

    def _collect(rdir: Path) -> dict[tuple[str, int, int], tuple[Path, dict[str, Any]]]:
        out: dict[tuple[str, int, int], tuple[Path, dict[str, Any]]] = {}
        if not rdir.is_dir():
            return out
        for d in sorted(rdir.iterdir()):
            rp = d / "result.json"
            if d.is_dir() and rp.is_file():
                res = json.loads(rp.read_text(encoding="utf-8"))
                k = (str(res.get("task")), int(res.get("scene_instance_id", -1)), int(res.get("seed", -1)))
                if k in out:
                    errs.append(f"{rdir.name}: duplicate test episode for {k}")
                out[k] = (d, res)
        return out

    ns_map = _collect(noskills_dir)
    sk_map = _collect(skills_dir_runs)
    if set(ns_map.keys()) != set(sk_map.keys()):
        errs.append(
            f"paired test key mismatch: noskills-only={sorted(set(ns_map) - set(sk_map))}, "
            f"skills-only={sorted(set(sk_map) - set(ns_map))}"
        )
    for k in sorted(set(ns_map) & set(sk_map)):
        _, r_ns = ns_map[k]
        _, r_sk = sk_map[k]
        if str(r_ns.get("instruction") or "").strip() != str(r_sk.get("instruction") or "").strip():
            errs.append(f"instruction mismatch on paired test key {k}")

    freeze_dt: dt.datetime | None = None
    freeze_hashes: dict[str, str] = {}
    if freeze_path is not None and freeze_path.is_file():
        freeze_data = json.loads(freeze_path.read_text(encoding="utf-8"))
        freeze_dt = parse_utc_iso(str(freeze_data["frozen_at_utc"]))
        freeze_hashes = dict(freeze_data.get("if_skill_sha256") or {})

    for label, ep_map in (("test_noskills", ns_map), ("test_skills", sk_map)):
        for k, (ep_dir, res) in ep_map.items():
            if freeze_dt is not None:
                stamp = parse_episode_utc_timestamp(ep_dir.name)
                if stamp is None:
                    errs.append(
                        f"{label}/{ep_dir.name}: missing -YYYYMMDDTHHMMSS UTC timestamp in episode directory name"
                    )
                elif stamp < freeze_dt.replace(microsecond=0):
                    errs.append(
                        f"{label}/{ep_dir.name}: episode UTC stamp {stamp.isoformat()} precedes "
                        f"frozen_at_utc {freeze_dt.isoformat()}"
                    )
            if label == "test_skills":
                p_txt = (ep_dir / "prompt.md").read_text(encoding="utf-8")
                note = extract_prompt_skill_note(p_txt)
                sub = str(res.get("sub_task_name") or "")
                md_name = f"{sub}.md"
                if note is None:
                    errs.append(f"{ep_dir.name}: missing embedded skill in prompt.md")
                else:
                    if md_name in freeze_hashes and not skill_sha256_matches(note, freeze_hashes[md_name]):
                        errs.append(f"{ep_dir.name}: embedded skill SHA-256 does not match frozen {md_name}")
                    if skills_md_dir is not None and (skills_md_dir / md_name).is_file():
                        disk_txt = (skills_md_dir / md_name).read_text(encoding="utf-8").strip()
                        if note.strip() != disk_txt:
                            errs.append(f"{ep_dir.name}: embedded skill text differs from {md_name}")
    return errs


# ---------------------------------------------------------------------------
# Feature F8: Manipulation Immutability & Flexible IF Visualizer Extractor
# ---------------------------------------------------------------------------


def validate_manip_immutability(runs_dir: Path) -> list[str]:
    errs: list[str] = []
    html_p = runs_dir / "episode_explorer.html"
    cat_p = runs_dir / "episodes_catalog.json"
    if not html_p.is_file():
        errs.append(f"missing Manipulation visualizer: {html_p}")
    else:
        raw = html_p.read_bytes()
        if len(raw) != EPISODE_EXPLORER_HTML_SIZE:
            errs.append(f"episode_explorer.html size {len(raw)} != {EPISODE_EXPLORER_HTML_SIZE}")
        sha = hashlib.sha256(raw).hexdigest()
        if sha != EPISODE_EXPLORER_HTML_SHA256:
            errs.append(f"episode_explorer.html SHA-256 {sha} != {EPISODE_EXPLORER_HTML_SHA256}")
    if not cat_p.is_file():
        errs.append(f"missing Manipulation catalog: {cat_p}")
    else:
        raw_c = cat_p.read_bytes()
        if len(raw_c) != EPISODES_CATALOG_JSON_SIZE:
            errs.append(f"episodes_catalog.json size {len(raw_c)} != {EPISODES_CATALOG_JSON_SIZE}")
        sha_c = hashlib.sha256(raw_c).hexdigest()
        if sha_c != EPISODES_CATALOG_JSON_SHA256:
            errs.append(f"episodes_catalog.json SHA-256 {sha_c} != {EPISODES_CATALOG_JSON_SHA256}")
    return errs


def validate_if_builder_script_safety(script_text: str) -> list[str]:
    errs: list[str] = []
    try:
        tree = ast.parse(script_text)
    except SyntaxError as exc:
        return [f"syntax error in builder script: {exc}"]

    # Ignore module/function docstrings when scanning string literals for forbidden output filenames
    docstring_nodes: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                docstring_nodes.add(id(node.body[0].value))

    forbidden_targets = {"episode_explorer.html", "episodes_catalog.json", "runs/episode_explorer.html", "runs/episodes_catalog.json"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstring_nodes:
            val = node.value.strip().lstrip("./")
            if val in forbidden_targets:
                errs.append(f"builder script references Manipulation output filename {node.value!r}")
    return errs


MP4_URL_RE = re.compile(r"\.mp4(?:[?#][^\"'\s]*)?$", re.IGNORECASE)

NON_URL_DEMO_KEYS = {
    "demo_label",
    "label",
    "title",
    "name",
    "filename",
    "source",
    "dataset_path",
    "source_path",
    "vm_path",
    "orig_path",
    "raw_path",
}


def _infer_condition_flags(hint: str) -> tuple[str | None, bool | None]:
    low = hint.lower()
    if re.search(r"(?:^|[^a-z])test(?:ing)?(?:$|[^a-z])", low):
        sp: str | None = "test"
    elif re.search(r"(?:^|[^a-z])train(?:ing)?(?:$|[^a-z])", low):
        sp = "train"
    elif re.search(r"(?:^|[^a-z])val(?:idation)?(?:$|[^a-z])", low):
        sp = "val"
    else:
        sp = None

    if re.search(
        r"(?:^|[^a-z])(?:no|without|zero)[-_=\s]*skills?(?:$|[^a-z])"
        r"|skills?\s*[:=_]\s*(?:false|0|off|no)(?:$|[^a-z])",
        low,
    ):
        sk: bool | None = False
    elif re.search(
        r"(?:^|[^a-z])(?:with[-_=\s]*skills?|skills?)(?:$|[^a-z])"
        r"|skills?\s*[:=_]\s*(?:true|1|on|yes)(?:$|[^a-z])",
        low,
    ):
        sk = True
    else:
        sk = None
    return sp, sk


def _is_skill_markdown_container(obj: Any) -> bool:
    if not isinstance(obj, dict) or not obj:
        return False
    sample_vals = list(obj.values())[:3]
    if all(isinstance(v, str) for v in sample_vals):
        return True
    if all(
        isinstance(v, dict)
        and any(sk in v for sk in ("markdown", "text", "content", "sha256"))
        and not any(ek in v for ek in ("scene_instance_id", "iid", "instance_id", "episodes"))
        for v in sample_vals
    ):
        return True
    return False


def extract_if_visualizer_bundle(runs_dir: Path) -> dict[str, Any]:
    html_path = runs_dir / "if_episode_explorer.html"
    cat_path = runs_dir / "if_episodes_catalog.json"
    html_text = html_path.read_text(encoding="utf-8") if html_path.is_file() else ""
    catalog: dict[str, Any] = {}
    if cat_path.is_file():
        catalog = json.loads(cat_path.read_text(encoding="utf-8"))
    elif html_text:
        m = re.search(
            r"(?:const|let|var)\s+\w*CATALOG\w*\s*=\s*(\{.*?\});\s*(?:\n|</script>)",
            html_text,
            re.DOTALL | re.IGNORECASE,
        )
        if m:
            catalog = json.loads(m.group(1))

    # 1. Normalize episodes
    episodes: list[dict[str, Any]] = []
    seen_ep_ids: set[tuple[Any, ...]] = set()
    root_skip_keys = {
        "demo_index",
        "demo_keyframes",
        "demo_videos",
        "demos",
        "training_demos",
        "demo_mosaic_videos",
        "split_reference",
        "skills",
        "skills_markdown",
        "if_skills",
        "skill_files",
        "if_skill_sha256",
        "skill_sha256",
        "skills_sha256",
        "manifest",
    }
    nested_skip_keys = {
        "demo_index",
        "demo_keyframes",
        "split_reference",
        "skills_markdown",
        "if_skills",
        "skill_files",
        "if_skill_sha256",
        "skill_sha256",
        "skills_sha256",
        "manifest",
    }

    def _walk_eps(obj: Any, parent_hint: str = "") -> None:
        if isinstance(obj, list):
            for item in obj:
                _walk_eps(item, parent_hint)
        elif isinstance(obj, dict):
            has_task = any(k in obj for k in ("sub_task", "sub_task_name", "task", "task_cli"))
            has_iid = any(k in obj for k in ("scene_instance_id", "iid", "instance_id"))
            has_outcome = any(
                k in obj for k in ("success", "progress", "verdict", "videos", "tiled_mp4", "rollout_mp4")
            )
            if has_task and has_iid and has_outcome:
                raw_t = str(
                    obj.get("task") or obj.get("task_cli") or obj.get("sub_task") or obj.get("sub_task_name") or ""
                )
                sub = raw_t.removeprefix("g2op_if_").removeprefix("g2op_manip_")
                canon = raw_t if raw_t.startswith(("g2op_if_", "g2op_manip_")) else f"g2op_if_{sub}"
                iid = int(
                    obj.get("scene_instance_id")
                    if obj.get("scene_instance_id") is not None
                    else (obj.get("iid") if obj.get("iid") is not None else obj.get("instance_id", -1))
                )
                str_sk_hint = " ".join(
                    f"{k}={obj[k]}"
                    for k in ("skills", "skill", "with_skills")
                    if isinstance(obj.get(k), str)
                )
                hint_sp, hint_sk = _infer_condition_flags(
                    f"{parent_hint} {obj.get('run_group', '')} {obj.get('iter_id', '')} "
                    f"{obj.get('condition', '')} {obj.get('run_dir', '')} {obj.get('rel_dir', '')} {str_sk_hint}"
                )
                split = str(obj.get("split") or hint_sp or "").lower()
                seed = int(obj.get("seed") if obj.get("seed") is not None else SPLIT_SEEDS.get(split, 0))
                if isinstance(obj.get("skills"), bool):
                    skills = obj["skills"]
                elif isinstance(obj.get("skill"), bool):
                    skills = obj["skill"]
                elif isinstance(obj.get("with_skills"), bool):
                    skills = obj["with_skills"]
                elif isinstance(obj.get("card"), dict) and isinstance(obj["card"].get("skill"), bool):
                    skills = obj["card"]["skill"]
                elif isinstance(obj.get("settings"), dict) and isinstance(obj["settings"].get("skills"), bool):
                    skills = obj["settings"]["skills"]
                else:
                    skills = bool(hint_sk)
                vids = obj.get("videos") if isinstance(obj.get("videos"), dict) else {}
                tiled_mp4 = (
                    obj.get("tiled_mp4")
                    or obj.get("rollout_mp4")
                    or obj.get("video_url")
                    or obj.get("video")
                    or vids.get("tiled_mp4")
                    or vids.get("rollout_mp4")
                )
                demo_mp4 = obj.get("demo_mp4") or vids.get("demo_mp4")
                cells = obj.get("cells_list") or obj.get("repl_cells")
                if cells is None and isinstance(obj.get("cells"), list):
                    cells = obj["cells"]
                tiled_dedup = (
                    urllib.parse.urlsplit(tiled_mp4.strip()).path
                    if isinstance(tiled_mp4, str)
                    else ""
                )
                dedup_key = (canon, sub, iid, seed, split, skills, tiled_dedup)
                if dedup_key not in seen_ep_ids:
                    seen_ep_ids.add(dedup_key)
                    episodes.append({
                        "task": canon,
                        "sub_task": sub,
                        "scene_instance_id": iid,
                        "seed": seed,
                        "split": split,
                        "skills": skills,
                        "success": bool(obj.get("success")),
                        "progress": float(obj.get("progress") if obj.get("progress") is not None else 0.0),
                        "step": int(obj.get("step") or 0),
                        "turns": int(obj.get("turns") or 0),
                        "tiled_mp4": tiled_mp4,
                        "demo_mp4": demo_mp4,
                        "videos": vids,
                        "cells": cells if isinstance(cells, list) else [],
                    })
                return
            for k, v in obj.items():
                if parent_hint == "" and k in root_skip_keys:
                    continue
                if parent_hint != "" and k in nested_skip_keys:
                    continue
                if parent_hint != "" and k == "skills" and _is_skill_markdown_container(v):
                    continue
                _walk_eps(v, f"{parent_hint}/{k}" if parent_hint else k)

    if isinstance(catalog.get("episodes"), list) and catalog["episodes"]:
        _walk_eps(catalog["episodes"], "episodes")
    if not episodes:
        _walk_eps(catalog, "")

    # 2. Normalize skills & SHA-256 digests
    skills_map: dict[str, dict[str, str]] = {}
    hash_lookup: dict[str, str] = {}
    for h_key in ("if_skill_sha256", "skill_sha256", "skills_sha256", "manifest"):
        hv = catalog.get(h_key)
        if isinstance(hv, dict):
            inner = hv.get("files") if isinstance(hv.get("files"), dict) else hv
            for fk, fv in inner.items():
                if isinstance(fv, str):
                    stem = fk.removesuffix(".md").removeprefix("g2op_if_")
                    hash_lookup[stem] = fv

    for s_key in ("skills_markdown", "skills", "if_skills", "skill_files"):
        sv = catalog.get(s_key)
        if isinstance(sv, dict):
            for k, v in sv.items():
                stem = k.removesuffix(".md").removeprefix("g2op_if_")
                if isinstance(v, str):
                    skills_map[stem] = {"text": v, "sha256": hash_lookup.get(stem, "")}
                elif isinstance(v, dict):
                    txt = str(v.get("markdown") or v.get("text") or v.get("content") or "")
                    sha = str(v.get("sha256") or v.get("hash") or hash_lookup.get(stem, ""))
                    skills_map[stem] = {"text": txt, "sha256": sha}
        elif isinstance(sv, list):
            for item in sv:
                if isinstance(item, dict):
                    raw_n = str(item.get("sub_task") or item.get("name") or item.get("file") or "")
                    stem = raw_n.removesuffix(".md").removeprefix("g2op_if_")
                    txt = str(item.get("markdown") or item.get("text") or item.get("content") or "")
                    sha = str(item.get("sha256") or item.get("hash") or hash_lookup.get(stem, ""))
                    if stem:
                        skills_map[stem] = {"text": txt, "sha256": sha}

    # 3. Extract web-served MP4 URLs (strip <script> blocks so JS ${...} templates are never scanned)
    raw_mp4s: set[str] = set()
    html_no_scripts = re.sub(r"<script\b[^>]*>.*?</script>", "", html_text, flags=re.IGNORECASE | re.DOTALL)
    for m_src in re.finditer(
        r"""<(?:video|source)\b[^>]*\bsrc=["']([^"']+\.mp4(?:[?#][^"']*)?)["']""",
        html_no_scripts,
        re.IGNORECASE,
    ):
        cand_src = m_src.group(1).strip()
        if "${" not in cand_src and "{{" not in cand_src:
            raw_mp4s.add(cand_src)

    for ep in episodes:
        for vk in ("tiled_mp4", "demo_mp4"):
            val = ep.get(vk)
            if isinstance(val, str) and MP4_URL_RE.search(val) and "${" not in val:
                raw_mp4s.add(val)
        vids_dict = ep.get("videos")
        if isinstance(vids_dict, dict):
            for vk, vv in vids_dict.items():
                if vk not in NON_URL_DEMO_KEYS and isinstance(vv, str) and MP4_URL_RE.search(vv) and "${" not in vv:
                    raw_mp4s.add(vv)

    def _collect_demo_urls(obj: Any, *, inside_demo_index: bool = False) -> None:
        if isinstance(obj, str) and MP4_URL_RE.search(obj) and "${" not in obj:
            if inside_demo_index:
                u_clean = urllib.parse.urlsplit(obj.strip()).path.lstrip("./")
                if u_clean.startswith(("geniesim_if_demo_videos/", "runs/geniesim_if_demo_videos/")):
                    raw_mp4s.add(obj)
            else:
                raw_mp4s.add(obj)
        elif isinstance(obj, list):
            for x in obj:
                _collect_demo_urls(x, inside_demo_index=inside_demo_index)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if k in NON_URL_DEMO_KEYS:
                    continue
                if k in ("demo_index", "demo_keyframes"):
                    _collect_demo_urls(v, inside_demo_index=True)
                else:
                    _collect_demo_urls(v, inside_demo_index=inside_demo_index)

    for dk in ("demo_videos", "demos", "training_demos", "demo_mosaic_videos"):
        if dk in catalog:
            _collect_demo_urls(catalog[dk], inside_demo_index=False)
    for idx_k in ("demo_index", "demo_keyframes"):
        if idx_k in catalog:
            _collect_demo_urls(catalog[idx_k], inside_demo_index=True)

    return {
        "html_text": html_text,
        "catalog": catalog,
        "episodes": episodes,
        "skills": skills_map,
        "raw_mp4_urls": sorted(raw_mp4s),
    }


def normalize_runs_rel_url(
    raw_url: str,
    *,
    allowed_gallery_url: str | None = None,
) -> str | None:
    """Convert a web URL to a path relative to ``runs/``; return None on off-origin, traversal, or host paths."""
    u = raw_url.strip()
    if not u or "${" in u:
        return None
    split_u = urllib.parse.urlsplit(u)
    if split_u.scheme or split_u.netloc:
        if split_u.scheme.lower() not in ("", "http", "https") or not split_u.netloc:
            return None
        cand_origin = f"{(split_u.scheme or 'http').lower()}://{split_u.netloc.lower()}".rstrip("/")
        allowed_origins = {
            DEFAULT_GALLERY_URL.lower().rstrip("/"),
            "http://127.0.0.1:18765",
            "http://localhost:18765",
            get_gallery_base_url().lower().rstrip("/"),
        }
        if allowed_gallery_url:
            allowed_origins.add(allowed_gallery_url.strip().lower().rstrip("/"))
        if cand_origin not in allowed_origins:
            return None
    u = urllib.parse.unquote(split_u.path)
    if u.startswith(("/mnt/", "/usr/", "/home/", "/workspace/", "/tmp/", "/var/", "/etc/", "/opt/", "/root/")):
        return None
    while u.startswith("./"):
        u = u[2:]
    if u.startswith("/"):
        u = u.lstrip("/")
    # Do NOT strip leading "runs/": serve_gallery.py serves runs/ as document root "/",
    # so "runs/geniesim_if_..." returns HTTP 404 in the browser and must fail validation.
    parts = Path(u).parts
    if not parts or ".." in parts:
        return None
    return "/".join(parts)


def _collect_disk_episode_verdicts(runs_dir: Path) -> dict[tuple[str, int, str, bool], tuple[bool, float]]:
    out: dict[tuple[str, int, str, bool], tuple[bool, float]] = {}
    for rname, sp, sk in (
        ("geniesim_if_train_noskills", "train", False),
        ("geniesim_if_train_skills", "train", True),
        ("geniesim_if_test_noskills", "test", False),
        ("geniesim_if_test_skills", "test", True),
    ):
        rdir = runs_dir / rname
        if not rdir.is_dir():
            continue
        for ep_d in sorted(rdir.iterdir()):
            rp = ep_d / "result.json"
            if not ep_d.is_dir() or not rp.is_file():
                continue
            try:
                res = json.loads(rp.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            sub = str(res.get("sub_task_name") or str(res.get("task") or "").removeprefix("g2op_if_"))
            iid = res.get("scene_instance_id")
            if sub and isinstance(iid, int) and not isinstance(iid, bool):
                out[(sub, iid, sp, sk)] = (
                    bool(res.get("success")),
                    float(res.get("progress") if res.get("progress") is not None else 0.0),
                )
    return out


def validate_if_visualizer(
    runs_dir: Path,
    skills_dir: Path,
    *,
    gallery_url: str | None = None,
) -> list[str]:
    errs: list[str] = []
    html_path = runs_dir / "if_episode_explorer.html"
    cat_path = runs_dir / "if_episodes_catalog.json"
    if not html_path.is_file() or html_path.stat().st_size == 0:
        errs.append(f"missing or empty {html_path}")
    if not cat_path.is_file() or cat_path.stat().st_size == 0:
        errs.append(f"missing or empty {cat_path}")
    if errs:
        return errs

    bundle = extract_if_visualizer_bundle(runs_dir)
    html_text = bundle["html_text"]
    unescaped_html = html.unescape(html_text)
    cat_json_utf8 = json.dumps(bundle["catalog"], ensure_ascii=False)
    if "<!doctype html>" not in html_text.lower() or "</html>" not in html_text.lower():
        errs.append("if_episode_explorer.html is not a complete HTML document")

    # Verify all 10 IF skills + SHA-256 digests + manifest_freeze integrity when present
    manifest_files = {}
    manifest_p = skills_dir / "manifest.json"
    if manifest_p.is_file():
        manifest_files = json.loads(manifest_p.read_text(encoding="utf-8")).get("files") or {}

    mf = bundle["catalog"].get("manifest_freeze")
    if isinstance(mf, dict):
        if mf.get("verified_manifest_match") is False:
            errs.append("visualizer catalog manifest_freeze.verified_manifest_match is False")
        if mf.get("local_test_runs_before_freeze") != []:
            errs.append(
                f"visualizer catalog manifest_freeze has non-empty local_test_runs_before_freeze: "
                f"{mf.get('local_test_runs_before_freeze')!r}"
            )
        if mf.get("vm_test_runs_before_freeze") != []:
            errs.append(
                f"visualizer catalog manifest_freeze has non-empty vm_test_runs_before_freeze: "
                f"{mf.get('vm_test_runs_before_freeze')!r}"
            )
        if not str(mf.get("frozen_at_utc") or "").strip():
            errs.append("visualizer catalog manifest_freeze.frozen_at_utc is empty")
        if manifest_p.is_file():
            disk_manifest_sha = hashlib.sha256(manifest_p.read_bytes()).hexdigest()
            if mf.get("manifest_sha256") != disk_manifest_sha:
                errs.append(
                    f"visualizer catalog manifest_freeze.manifest_sha256={mf.get('manifest_sha256')!r} "
                    f"!= disk {disk_manifest_sha!r}"
                )

    fetches_catalog = "if_episodes_catalog.json" in html_text
    for sub in CANONICAL_IF_SUB_TASKS:
        md_p = skills_dir / f"{sub}.md"
        if not md_p.is_file():
            errs.append(f"missing skill file {md_p}")
            continue
        expected_body = md_p.read_text(encoding="utf-8").strip()
        expected_sha = manifest_files.get(f"{sub}.md") or hashlib.sha256(md_p.read_bytes()).hexdigest()
        cat_skill = bundle["skills"].get(sub)
        cat_text_matches = bool(cat_skill and cat_skill["text"].strip() == expected_body)
        if not cat_text_matches:
            errs.append(f"visualizer catalog missing verbatim skill text for {sub!r}")
        if cat_skill and cat_skill["sha256"]:
            raw_sha = cat_skill["sha256"].strip()
            if len(raw_sha) < 8 or not expected_sha.startswith(raw_sha[: min(len(raw_sha), 64)]):
                errs.append(
                    f"visualizer catalog SHA-256 mismatch for {sub!r}: {cat_skill['sha256']} != {expected_sha}"
                )
        json_ascii = json.dumps(expected_body)[1:-1]
        json_utf8 = json.dumps(expected_body, ensure_ascii=False)[1:-1]
        embedded_in_html = any(
            cand in html_text
            for cand in (
                expected_body,
                json_ascii,
                json_ascii.replace("</", "<\\/"),
                json_utf8,
                json_utf8.replace("</", "<\\/"),
            )
        ) or (expected_body in unescaped_html)
        if not embedded_in_html and not (cat_text_matches and fetches_catalog):
            errs.append(f"if_episode_explorer.html does not embed verbatim skill text for {sub!r}")
        if expected_sha[:12] not in html_text and expected_sha[:12] not in cat_json_utf8:
            errs.append(f"visualizer missing SHA-256 digest ({expected_sha[:12]}...) for {sub!r}")

    # Verify episodes cover train_noskills (20), train_skills (20), test_noskills (20), test_skills (20), zero manip
    eps = bundle["episodes"]
    disk_verdicts = _collect_disk_episode_verdicts(runs_dir)
    for ep in eps:
        if str(ep["task"]).startswith("g2op_manip_"):
            errs.append(f"Manipulation episode {ep['task']!r} leaked into IF visualizer catalog")
        v_key = (str(ep["sub_task"]), int(ep["scene_instance_id"]), str(ep["split"]), bool(ep["skills"]))
        if v_key in disk_verdicts:
            exp_succ, exp_prog = disk_verdicts[v_key]
            if bool(ep["success"]) is not exp_succ:
                errs.append(
                    f"visualizer catalog verdict mismatch on {v_key}: success={ep['success']} != result.json {exp_succ}"
                )
            if abs(float(ep["progress"]) - exp_prog) > 1e-2:
                errs.append(
                    f"visualizer catalog progress mismatch on {v_key}: progress={ep['progress']} != result.json {exp_prog}"
                )

    by_bucket: dict[tuple[str, bool], list[dict[str, Any]]] = {
        ("train", False): [],
        ("train", True): [],
        ("test", False): [],
        ("test", True): [],
    }
    for ep in eps:
        key = (ep["split"], ep["skills"])
        if key in by_bucket:
            by_bucket[key].append(ep)
    expected_sub_tasks = set(CANONICAL_IF_SUB_TASKS)
    rollout_rel_urls: list[str] = []
    forbidden_manip_prefixes = (
        "geniesim_phase",
        "runs/geniesim_phase",
        "geniesim_left_arm",
        "runs/geniesim_left_arm",
        "geniesim_clean_desktop",
        "runs/geniesim_clean_desktop",
        "episodes_catalog",
        "runs/episodes_catalog",
    )
    for bucket, b_eps in by_bucket.items():
        if len(b_eps) < 20:
            errs.append(f"visualizer bucket split={bucket[0]!r} skills={bucket[1]} has {len(b_eps)} episodes (< 20)")
        bucket_subs = {str(ep["sub_task"]) for ep in b_eps}
        if bucket_subs != expected_sub_tasks:
            errs.append(
                f"visualizer bucket split={bucket[0]!r} skills={bucket[1]} does not cover all 10 IF tasks "
                f"(missing={sorted(expected_sub_tasks - bucket_subs)}, "
                f"extra={sorted(bucket_subs - expected_sub_tasks)})"
            )
        distinct_pairs = {(str(ep["sub_task"]), int(ep["scene_instance_id"])) for ep in b_eps}
        if len(distinct_pairs) < 20:
            errs.append(
                f"visualizer bucket split={bucket[0]!r} skills={bucket[1]} has only "
                f"{len(distinct_pairs)} distinct (sub_task, scene_instance_id) pairs (< 20)"
            )
        bucket_rel_urls: set[str] = set()
        for ep in b_eps:
            ep_label = f"{ep['sub_task']}_i{ep['scene_instance_id']}_{bucket[0]}_skills={bucket[1]}"
            t_mp4 = ep.get("tiled_mp4")
            if not (
                isinstance(t_mp4, str)
                and t_mp4.strip()
                and MP4_URL_RE.search(t_mp4.strip())
                and "${" not in t_mp4
            ):
                errs.append(f"visualizer episode {ep_label} missing valid rollout .mp4 URL (got {t_mp4!r})")
                continue
            rel_t = normalize_runs_rel_url(t_mp4, allowed_gallery_url=gallery_url)
            if rel_t is None:
                errs.append(
                    f"illegal traversal, off-origin, or host-filesystem rollout video URL on {ep_label}: {t_mp4!r}"
                )
                continue
            if rel_t.startswith(("geniesim_if_demo_videos/", "runs/geniesim_if_demo_videos/")):
                errs.append(f"visualizer episode {ep_label} points rollout tiled_mp4 to demo video {rel_t!r}")
                continue
            if rel_t.startswith(forbidden_manip_prefixes):
                errs.append(
                    f"visualizer episode {ep_label} points rollout tiled_mp4 to Manipulation artifact {rel_t!r}"
                )
                continue
            bucket_rel_urls.add(rel_t)
            rollout_rel_urls.append(rel_t)
            disk_rollout = runs_dir / rel_t
            if not disk_rollout.is_file() or disk_rollout.stat().st_size == 0:
                errs.append(f"broken rollout video path on {ep_label} (missing on disk): {rel_t!r}")
        if len(bucket_rel_urls) < 20:
            errs.append(
                f"visualizer bucket split={bucket[0]!r} skills={bucket[1]} has only "
                f"{len(bucket_rel_urls)} distinct rollout .mp4 URLs (< 20)"
            )
    if len(set(rollout_rel_urls)) < 80:
        errs.append(
            f"visualizer reuses rollout .mp4 URLs across episodes/splits: only "
            f"{len(set(rollout_rel_urls))} distinct rollout .mp4 URLs (< 80 required)"
        )

    # Verify demo videos & rollout MP4 paths
    raw_urls = bundle["raw_mp4_urls"]
    if not raw_urls:
        errs.append("visualizer exposes zero web-served .mp4 video URLs")

    norm_urls: list[str] = list(rollout_rel_urls)
    has_demo = False
    for raw_u in raw_urls:
        rel = normalize_runs_rel_url(raw_u, allowed_gallery_url=gallery_url)
        if rel is None:
            errs.append(f"illegal traversal, off-origin, or host-filesystem video URL in visualizer: {raw_u!r}")
            continue
        norm_urls.append(rel)
        if "demo" in rel:
            has_demo = True
        disk_mp4 = runs_dir / rel
        if not disk_mp4.is_file() or disk_mp4.stat().st_size == 0:
            errs.append(f"broken video path in visualizer (missing on disk): {rel!r}")
    if not has_demo:
        errs.append("visualizer does not reference any training demo .mp4 videos")

    if gallery_url:
        st_html, _, body_html = http_probe(gallery_url, "if_episode_explorer.html")
        if st_html != 200 or len(body_html) != html_path.stat().st_size:
            errs.append(f"HTTP GET if_episode_explorer.html returned status={st_html}, bytes={len(body_html)}")
        if fetches_catalog:
            st_cat, _, _ = http_probe(gallery_url, "if_episodes_catalog.json", method="HEAD")
            if st_cat != 200:
                errs.append(f"HTTP HEAD /if_episodes_catalog.json returned {st_cat} (!= 200)")
        for rel in sorted(set(norm_urls)):
            st_head, _, _ = http_probe(gallery_url, rel, method="HEAD")
            if st_head != 200:
                errs.append(f"HTTP HEAD /{rel} returned {st_head} (!= 200)")
                continue
            st_rng, hdrs_rng, body_rng = http_probe(
                gallery_url, rel, method="GET", headers={"Range": "bytes=0-15"}
            )
            if st_rng != 206 or len(body_rng) != 16 or body_rng[4:8] != b"ftyp":
                errs.append(
                    f"HTTP Range /{rel} returned status={st_rng}, len={len(body_rng)}, "
                    f"ftyp={body_rng[4:8]!r}, content-range={hdrs_rng.get('content-range')!r}"
                )
    return errs


# ---------------------------------------------------------------------------
# Feature F9: Two-Orientation Markdown Report Metric Verifier
# ---------------------------------------------------------------------------

DELTA_LABEL_RE = re.compile(
    r"\b(?:delta|diff|gain|vs\.?|versus|improvement|change)\b|Δ",
    re.IGNORECASE,
)
NOSKILLS_RE = re.compile(
    r"\bwithout\b[^|]*\bskills?\b"
    r"|\b(?:no|zero)[-\s]?skills?\b"
    r"|\bbaseline\s*\(\s*(?:no[-\s]?skills?|skills\s*=\s*false)\s*\)"
    r"|skills\s*=\s*false",
    re.IGNORECASE,
)
SKILLS_RE = re.compile(
    r"\bwith\b[^|]*\bskills?\b"
    r"|\+\s*skills?\b"
    r"|\bskill[-\s]+guided\b"
    r"|\b(?:locked|frozen|developed|generated|generalized|observable|induced|synthesized|authored|if)[-\s]+skills?\b"
    r"|skills\s*=\s*true",
    re.IGNORECASE,
)


_OTHER_BENCH_RE = re.compile(
    r"\b(?:g2op_manip\w*|manipulation|robodojo\w*|robocasa\w*|libero\w*|robotwin\w*)\b",
    re.IGNORECASE,
)
_IF_BENCH_RE = re.compile(
    r"\b(?:g2op_if\w*|instruction[-\s]+following)\b",
    re.IGNORECASE,
)


def _clean_md_cell(cell: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", cell)
    txt = txt.replace("**", "").replace("*", "").replace("`", "")
    txt = txt.replace("\u2212", "-")
    txt = re.sub(r"(?<![\w\d])\u2013(?=\s*\d)", "-", txt)
    txt = re.sub(r"(?<![\w\d])-\s+(?=\d)", "-", txt)
    return re.sub(r"\s+", " ", txt).strip()


def _is_other_benchmark_only(text: str) -> bool:
    cleaned = _clean_md_cell(text)
    return bool(_OTHER_BENCH_RE.search(cleaned) and not _IF_BENCH_RE.search(cleaned))


def _is_noskills_label(text: str) -> bool:
    cleaned = _clean_md_cell(text)
    if DELTA_LABEL_RE.search(cleaned):
        return False
    return bool(NOSKILLS_RE.search(cleaned))


def _is_skills_label(text: str) -> bool:
    cleaned = _clean_md_cell(text)
    if DELTA_LABEL_RE.search(cleaned) or NOSKILLS_RE.search(cleaned):
        return False
    return bool(SKILLS_RE.search(cleaned))


def _label_split_qualifier(text: str) -> str | None:
    low = _clean_md_cell(text).lower()
    has_train = bool(re.search(r"\btrain(?:ing)?\b|\bseed\s*[=:]\s*100\b", low))
    has_test = bool(re.search(r"\btest(?:ing)?\b|\bheld[-\s]?out\b|\bseed\s*[=:]\s*1\b(?!\d)", low))
    if has_train and not has_test:
        return "train"
    if has_test and not has_train:
        return "test"
    return None


def _resolve_split_from_headings(heading_chain: list[str], *, default: str = "test") -> str:
    """Resolve table split from the deepest heading (H6 -> H1) that mentions train vs test."""
    for h in heading_chain:
        low = h.lower()
        has_train = bool(re.search(r"\btrain(?:ing)?\b", low))
        has_test = bool(re.search(r"\btest(?:ing)?\b|\bheld[-\s]?out\b", low))
        has_seed_100 = bool(re.search(r"\bseed\s*[=:]\s*100\b", low))
        has_seed_1 = bool(re.search(r"\bseed\s*[=:]\s*1\b(?!\d)", low))
        if has_train and not has_test:
            return "train"
        if has_test and not has_train:
            return "test"
        if has_seed_100 and not has_seed_1:
            return "train"
        if has_seed_1 and not has_seed_100:
            return "test"
    return default


def compute_runs_ground_truth(runs_dir: Path) -> dict[str, Any]:
    """Compute exact aggregate & per-task ground-truth metrics from runs/geniesim_if_*/**/result.json."""
    mapping = {
        "train_noskills": runs_dir / "geniesim_if_train_noskills",
        "train_skills": runs_dir / "geniesim_if_train_skills",
        "test_noskills": runs_dir / "geniesim_if_test_noskills",
        "test_skills": runs_dir / "geniesim_if_test_skills",
    }
    gt: dict[str, Any] = {}
    for cond_name, rdir in mapping.items():
        records: list[dict[str, Any]] = []
        if rdir.is_dir():
            for d in sorted(rdir.iterdir()):
                rp = d / "result.json"
                if d.is_dir() and rp.is_file():
                    records.append(json.loads(rp.read_text(encoding="utf-8")))
        n = len(records)
        solved = sum(1 for r in records if bool(r.get("success")))
        e2e_pct = (100.0 * solved / n) if n else 0.0
        prog_pct = (100.0 * sum(float(r.get("progress") or 0.0) for r in records) / n) if n else 0.0
        mean_steps = (sum(int(r.get("step") or 0) for r in records) / n) if n else 0.0
        mean_turns = (sum(int(r.get("turns") or 0) for r in records) / n) if n else 0.0

        per_task: dict[str, dict[str, float | int]] = {}
        for t_key, meta in CANONICAL_IF_TASKS.items():
            sub = meta["sub_task"]
            t_recs = [r for r in records if r.get("task") == t_key or r.get("sub_task_name") == sub]
            nt = len(t_recs)
            t_solved = sum(1 for r in t_recs if bool(r.get("success")))
            per_task[t_key] = {
                "n": nt,
                "solved": t_solved,
                "e2e_pct": (100.0 * t_solved / nt) if nt else 0.0,
                "progress_pct": (100.0 * sum(float(r.get("progress") or 0.0) for r in t_recs) / nt) if nt else 0.0,
                "mean_steps": (sum(int(r.get("step") or 0) for r in t_recs) / nt) if nt else 0.0,
                "mean_turns": (sum(int(r.get("turns") or 0) for r in t_recs) / nt) if nt else 0.0,
            }
        gt[cond_name] = {
            "n": n,
            "solved": solved,
            "e2e_pct": e2e_pct,
            "progress_pct": prog_pct,
            "mean_steps": mean_steps,
            "mean_turns": mean_turns,
            "per_task": per_task,
        }
    return gt


def _parse_markdown_tables(report_text: str) -> list[dict[str, Any]]:
    tables: list[dict[str, Any]] = []
    headings: dict[int, str] = {}
    lines = report_text.splitlines()
    i = 0
    while i < len(lines):
        m_h = re.match(r"^(#{1,6})\s+(.*)$", lines[i].strip())
        if m_h:
            lvl = len(m_h.group(1))
            headings[lvl] = _clean_md_cell(m_h.group(2))
            for k in list(headings):
                if k > lvl:
                    del headings[k]
            i += 1
            continue
        if "|" in lines[i] and i + 1 < len(lines) and re.search(r"\|\s*:?-{2,}", lines[i + 1]):
            hdr = [_clean_md_cell(c) for c in lines[i].strip().strip("|").split("|")]
            i += 2
            rows: list[list[str]] = []
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows.append([_clean_md_cell(c) for c in lines[i].strip().strip("|").split("|")])
                i += 1
            heading_ctx = " > ".join(headings[k] for k in sorted(headings))
            heading_chain = [headings[k] for k in sorted(headings, reverse=True)]
            tables.append({
                "heading": heading_ctx,
                "heading_chain": heading_chain,
                "headers": hdr,
                "rows": rows,
            })
            continue
        i += 1
    return tables


def _check_e2e_cell(cell: str, exp_solved: int, exp_n: int, exp_pct: float, ctx: str) -> list[str]:
    cell = _clean_md_cell(cell)
    errs: list[str] = []
    m_frac = re.search(r"([+-]?\d+)\s*/\s*(\d+)", cell)
    m_pct = re.search(r"([+-]?\d+(?:\.\d+)?)\s*%", cell)
    if not m_frac and not m_pct:
        return [f"{ctx}: could not parse solve fraction or percentage from {cell!r}"]
    if m_frac:
        k, n = int(m_frac.group(1)), int(m_frac.group(2))
        if (k, n) != (exp_solved, exp_n):
            errs.append(f"{ctx}: solve count {k}/{n} != ground truth {exp_solved}/{exp_n}")
    if m_pct:
        tok = m_pct.group(1)
        val = float(tok)
        tol = 0.15 if "." in tok else 0.6
        if abs(val - exp_pct) > tol:
            errs.append(f"{ctx}: E2E rate {val}% != ground truth {exp_pct:.2f}% (tol ±{tol})")
    return errs


def _check_pct_cell(cell: str, exp_pct: float, ctx: str) -> list[str]:
    cell = _clean_md_cell(cell)
    m_pct = re.search(r"([+-]?\d+(?:\.\d+)?)\s*%", cell)
    if m_pct:
        tok = m_pct.group(1)
        val = float(tok)
        tol = 0.15 if "." in tok else 0.6
        if abs(val - exp_pct) > tol:
            return [f"{ctx}: progress {val}% != ground truth {exp_pct:.2f}% (tol ±{tol})"]
        return []
    m_dec = re.search(r"\b(0\.\d+|1\.0+|0|1)\b", cell)
    if m_dec:
        val_pct = float(m_dec.group(1)) * 100.0
        if abs(val_pct - exp_pct) > 0.2:
            return [f"{ctx}: decimal progress {val_pct:.2f}% != ground truth {exp_pct:.2f}%"]
        return []
    return [f"{ctx}: could not parse stage progress from {cell!r}"]


def _check_delta_cell(cell: str, exp_delta_pp: float, ctx: str) -> list[str]:
    cell = _clean_md_cell(cell)
    m_pp = re.search(r"([+-]?\d+(?:\.\d+)?)\s*(?:pp|%|percentage)", cell, re.IGNORECASE)
    if m_pp:
        val = float(m_pp.group(1))
        if abs(val - exp_delta_pp) > 0.25:
            return [f"{ctx}: delta {val} pp != expected {exp_delta_pp:+.2f} pp"]
    return []


_NON_MEAN_SUBSET_RE = re.compile(
    r"\b(?:median|total|sum|min|max|std|stdev|iqr|p50|p90|p95|p99|"
    r"solved|unsolved|failed|completed|initial(?:ly)?|saved|reduction|"
    r"limit|budget|cap)\b"
    r"|\bstage[\s_-]*\d+\b",
    re.IGNORECASE,
)

_NON_MEAN_STEP_TURN_EXTRA_RE = re.compile(
    r"\b(?:termination|terminated|end|finish\w*|reasons?|breakdown|timeouts?|horizons?|"
    r"reached|hitting|exceed\w*|episodes?|counts?|rates?|per|ratio)\b",
    re.IGNORECASE,
)


def _has_non_mean_subset(text: str) -> bool:
    return bool(_NON_MEAN_SUBSET_RE.search(text.replace("_", " ")))


def _is_mean_steps_label(lbl: str) -> bool:
    norm = _clean_md_cell(lbl).lower().replace("_", " ")
    if not re.search(r"\bsteps?\b", norm):
        return False
    if "/" in norm or re.search(r"\bturns?\b", norm):
        return False
    if _NON_MEAN_SUBSET_RE.search(norm) or _NON_MEAN_STEP_TURN_EXTRA_RE.search(norm):
        return False
    return True


def _is_mean_turns_label(lbl: str) -> bool:
    norm = _clean_md_cell(lbl).lower().replace("_", " ")
    if not re.search(r"\bturns?\b", norm):
        return False
    if "/" in norm or re.search(r"\bsteps?\b", norm):
        return False
    if _NON_MEAN_SUBSET_RE.search(norm) or _NON_MEAN_STEP_TURN_EXTRA_RE.search(norm):
        return False
    return True


def _is_e2e_metric_label(lbl: str) -> bool:
    low = lbl.lower()
    if not re.search(r"\b(?:e2e|solve|solved|success)\b", low):
        return False
    if re.search(r"\b(?:steps?|turns?|time|duration|latency|tokens?|newly|promoted|gain)\b", low):
        return False
    if re.search(r"\bstage[\s_-]*\d+\b", low):
        return False
    if re.search(
        r"\btasks?\s+(?:solved|with|passing|completed|reaching)\b|\bsolved\s+tasks?\b|\bnumber\s+of\s+tasks?\b",
        low,
    ):
        return False
    no_parens = re.sub(r"\([^)]*\)", " ", low)
    if re.search(r"\btasks?\b", no_parens) and not re.search(r"\b(?:episodes?|e2e|rate)\b", no_parens):
        return False
    if re.search(r"\btasks?\b", low) and not re.search(r"\b(?:episodes?|e2e|rate)\b", low):
        return False
    return True


def _extract_split_column_specs(
    hdrs: list[str],
    table_split: str,
    *,
    is_per_task: bool,
) -> list[tuple[str, int, int, int | None, int | None, int | None]]:
    """Identify (split_kind, ns_e2e_col, sk_e2e_col, ns_prog_col, sk_prog_col, delta_col) pairs."""
    col_quals = [_label_split_qualifier(h) for h in hdrs]

    def _is_secondary_metric(h: str) -> bool:
        if not is_per_task:
            return False
        if re.search(r"\be2e\b|solve\s+rate", h, re.IGNORECASE):
            return False
        return bool(re.search(r"prog|stage|step|turn", h, re.IGNORECASE))

    specs: list[tuple[str, int, int, int | None, int | None, int | None]] = []
    for sp_qual in ("train", "test"):
        ns_e2e = next(
            (
                i for i, h in enumerate(hdrs)
                if not _is_other_benchmark_only(h)
                and col_quals[i] == sp_qual
                and _is_noskills_label(h)
                and not _is_secondary_metric(h)
            ),
            None,
        )
        sk_e2e = next(
            (
                i for i, h in enumerate(hdrs)
                if not _is_other_benchmark_only(h)
                and col_quals[i] == sp_qual
                and _is_skills_label(h)
                and not _is_secondary_metric(h)
            ),
            None,
        )
        if ns_e2e is not None and sk_e2e is not None:
            ns_prog = (
                next(
                    (
                        i for i, h in enumerate(hdrs)
                        if i not in (ns_e2e, sk_e2e)
                        and not _is_other_benchmark_only(h)
                        and col_quals[i] == sp_qual
                        and _is_noskills_label(h)
                        and re.search(r"prog|stage", h, re.I)
                        and not _has_non_mean_subset(h)
                    ),
                    None,
                )
                if is_per_task
                else None
            )
            sk_prog = (
                next(
                    (
                        i for i, h in enumerate(hdrs)
                        if i not in (ns_e2e, sk_e2e)
                        and not _is_other_benchmark_only(h)
                        and col_quals[i] == sp_qual
                        and _is_skills_label(h)
                        and re.search(r"prog|stage", h, re.I)
                        and not _has_non_mean_subset(h)
                    ),
                    None,
                )
                if is_per_task
                else None
            )
            d_col = next(
                (
                    i for i, h in enumerate(hdrs)
                    if not _is_other_benchmark_only(h)
                    and col_quals[i] == sp_qual
                    and DELTA_LABEL_RE.search(h)
                    and not re.search(r"prog|stage|step|turn", h, re.I)
                ),
                None,
            )
            specs.append((sp_qual, ns_e2e, sk_e2e, ns_prog, sk_prog, d_col))

    if specs:
        if len(specs) == 1 and specs[0][5] is None:
            sp_q, ns_e, sk_e, ns_p, sk_p, _ = specs[0]
            unqual_delta = next(
                (
                    i for i, h in enumerate(hdrs)
                    if not _is_other_benchmark_only(h)
                    and col_quals[i] is None
                    and DELTA_LABEL_RE.search(h)
                    and not re.search(r"prog|stage|step|turn", h, re.I)
                ),
                None,
            )
            specs[0] = (sp_q, ns_e, sk_e, ns_p, sk_p, unqual_delta)
        return specs

    ns_e2e_u = next(
        (
            i for i, h in enumerate(hdrs)
            if not _is_other_benchmark_only(h) and _is_noskills_label(h) and not _is_secondary_metric(h)
        ),
        None,
    )
    sk_e2e_u = next(
        (
            i for i, h in enumerate(hdrs)
            if not _is_other_benchmark_only(h) and _is_skills_label(h) and not _is_secondary_metric(h)
        ),
        None,
    )
    if ns_e2e_u is not None and sk_e2e_u is not None:
        ns_prog_u = (
            next(
                (
                    i for i, h in enumerate(hdrs)
                    if i not in (ns_e2e_u, sk_e2e_u)
                    and not _is_other_benchmark_only(h)
                    and _is_noskills_label(h)
                    and re.search(r"prog|stage", h, re.I)
                    and not _has_non_mean_subset(h)
                ),
                None,
            )
            if is_per_task
            else None
        )
        sk_prog_u = (
            next(
                (
                    i for i, h in enumerate(hdrs)
                    if i not in (ns_e2e_u, sk_e2e_u)
                    and not _is_other_benchmark_only(h)
                    and _is_skills_label(h)
                    and re.search(r"prog|stage", h, re.I)
                    and not _has_non_mean_subset(h)
                ),
                None,
            )
            if is_per_task
            else None
        )
        delta_u = next(
            (
                i for i, h in enumerate(hdrs)
                if not _is_other_benchmark_only(h)
                and DELTA_LABEL_RE.search(h)
                and not re.search(r"prog|stage|step|turn", h, re.I)
            ),
            None,
        )
        return [(table_split, ns_e2e_u, sk_e2e_u, ns_prog_u, sk_prog_u, delta_u)]
    return []


def verify_report_against_runs(report_text: str, runs_dir: Path) -> list[str]:
    errs: list[str] = []
    if len(report_text.strip()) < 300:
        errs.append("report markdown is empty or too short (< 300 chars)")

    # Narrative / methodology checks (Requirement R4)
    low = report_text.lower()
    if "train" not in low or "test" not in low or "split" not in low:
        errs.append("report missing train/test split protocol documentation")
    if not re.search(r"\b(?:manifest|freeze|frozen|locked|lock)\b", low):
        errs.append("report missing pre-test manifest.json freeze / isolation documentation")
    if "gemini-4-carbon" not in low:
        errs.append("report missing google/gemini-4-carbon model documentation")

    gt = compute_runs_ground_truth(runs_dir)
    tables = _parse_markdown_tables(report_text)
    if not tables:
        return errs + ["report contains zero Markdown pipe tables"]

    verified_splits: set[str] = set()
    verified_per_task_test = False
    incomplete_per_task_test_missing: list[str] | None = None

    for tbl in tables:
        hdrs = tbl["headers"]
        rows = tbl["rows"]
        table_split = _resolve_split_from_headings(tbl["heading_chain"], default="test")

        # Check if this is a per-task table (matches >= 2 canonical IF tasks, <= 1 row per task)
        per_task_specs = _extract_split_column_specs(hdrs, table_split, is_per_task=True)
        metric_cols = [c for sp in per_task_specs for c in sp[1:] if isinstance(c, int)]
        scan_cols = min(metric_cols) if (metric_cols and min(metric_cols) >= 1) else 4
        matched_rows: dict[str, list[str]] = {}
        task_counts: dict[str, int] = {}
        for r in rows:
            if not r:
                continue
            r_text = " ".join(r[: min(len(r), scan_cols)])
            for t_key in sorted(CANONICAL_IF_TASKS, key=len, reverse=True):
                sub = CANONICAL_IF_TASKS[t_key]["sub_task"]
                if t_key in r_text or re.search(rf"\b{re.escape(sub)}\b", r_text):
                    matched_rows[t_key] = r
                    task_counts[t_key] = task_counts.get(t_key, 0) + 1
                    break

        if len(matched_rows) >= 2:
            # Ignore 20-row per-instance tables where tasks appear multiple times
            if any(c > 1 for c in task_counts.values()):
                continue
            # Ignore Split Protocol / Skills Inventory / metadata tables lacking both noskills & skills E2E cols
            if not per_task_specs:
                continue

            for split_kind, ns_e2e_col, sk_e2e_col, ns_prog_col, sk_prog_col, delta_col in per_task_specs:
                gt_ns = gt[f"{split_kind}_noskills"]["per_task"]
                gt_sk = gt[f"{split_kind}_skills"]["per_task"]
                if gt[f"{split_kind}_noskills"]["n"] == 0 or gt[f"{split_kind}_skills"]["n"] == 0:
                    continue

                if split_kind == "test":
                    missing_tasks = sorted(set(CANONICAL_IF_TASKS) - set(matched_rows))
                    if not missing_tasks:
                        verified_per_task_test = True
                    else:
                        incomplete_per_task_test_missing = missing_tasks

                for t_key, r in matched_rows.items():
                    if ns_e2e_col < len(r) and sk_e2e_col < len(r):
                        errs.extend(_check_e2e_cell(
                            r[ns_e2e_col],
                            int(gt_ns[t_key]["solved"]),
                            int(gt_ns[t_key]["n"]),
                            float(gt_ns[t_key]["e2e_pct"]),
                            f"per-task {split_kind} {t_key} noskills",
                        ))
                        errs.extend(_check_e2e_cell(
                            r[sk_e2e_col],
                            int(gt_sk[t_key]["solved"]),
                            int(gt_sk[t_key]["n"]),
                            float(gt_sk[t_key]["e2e_pct"]),
                            f"per-task {split_kind} {t_key} skills",
                        ))
                    else:
                        errs.append(f"per-task {split_kind} {t_key}: truncated row missing E2E cells")
                    if ns_prog_col is not None and ns_prog_col < len(r):
                        errs.extend(_check_pct_cell(
                            r[ns_prog_col],
                            float(gt_ns[t_key]["progress_pct"]),
                            f"per-task {split_kind} {t_key} noskills progress",
                        ))
                    if sk_prog_col is not None and sk_prog_col < len(r):
                        errs.extend(_check_pct_cell(
                            r[sk_prog_col],
                            float(gt_sk[t_key]["progress_pct"]),
                            f"per-task {split_kind} {t_key} skills progress",
                        ))
                    if delta_col is not None and delta_col < len(r) and (
                        ns_prog_col is None
                        or re.search(r"\be2e\b|\bsolve\b", hdrs[delta_col], re.I)
                        or delta_col < ns_prog_col
                    ):
                        errs.extend(_check_delta_cell(
                            r[delta_col],
                            float(gt_sk[t_key]["e2e_pct"]) - float(gt_ns[t_key]["e2e_pct"]),
                            f"per-task {split_kind} {t_key} delta",
                        ))
            continue

        # Skip contextual tables whose heading explicitly names another benchmark without naming g2op_if / IF
        nearest_heading = tbl["heading_chain"][0] if tbl["heading_chain"] else tbl["heading"]
        if not matched_rows and (
            _is_other_benchmark_only(nearest_heading) or _is_other_benchmark_only(tbl["heading"])
        ):
            continue

        # Orientation A: Metric-as-Row, Condition-as-Column (supports single-split and unified 4-col Train+Test)
        agg_specs = _extract_split_column_specs(hdrs, table_split, is_per_task=False)
        if agg_specs:
            for split_kind, ns_col, sk_col, _, _, delta_col in agg_specs:
                gt_ns_agg = gt[f"{split_kind}_noskills"]
                gt_sk_agg = gt[f"{split_kind}_skills"]
                if gt_ns_agg["n"] == 0 or gt_sk_agg["n"] == 0:
                    continue
                e2e_row_verified = False
                for r in rows:
                    if len(r) <= max(ns_col, sk_col):
                        continue
                    if _is_other_benchmark_only(r[0]):
                        continue
                    metric_lbl = r[0].lower()
                    if _is_e2e_metric_label(metric_lbl):
                        e2e_row_verified = True
                        errs.extend(_check_e2e_cell(
                            r[ns_col], gt_ns_agg["solved"], gt_ns_agg["n"], gt_ns_agg["e2e_pct"],
                            f"aggregate {split_kind} noskills E2E",
                        ))
                        errs.extend(_check_e2e_cell(
                            r[sk_col], gt_sk_agg["solved"], gt_sk_agg["n"], gt_sk_agg["e2e_pct"],
                            f"aggregate {split_kind} skills E2E",
                        ))
                        if delta_col is not None and delta_col < len(r):
                            errs.extend(_check_delta_cell(
                                r[delta_col],
                                gt_sk_agg["e2e_pct"] - gt_ns_agg["e2e_pct"],
                                f"aggregate {split_kind} E2E delta",
                            ))
                    elif (
                        re.search(r"progress|stage", metric_lbl)
                        and "100%" not in metric_lbl
                        and "episodes" not in metric_lbl
                        and "count" not in metric_lbl
                        and not _has_non_mean_subset(metric_lbl)
                    ):
                        errs.extend(_check_pct_cell(
                            r[ns_col], gt_ns_agg["progress_pct"], f"aggregate {split_kind} noskills progress"
                        ))
                        errs.extend(_check_pct_cell(
                            r[sk_col], gt_sk_agg["progress_pct"], f"aggregate {split_kind} skills progress"
                        ))
                        if delta_col is not None and delta_col < len(r):
                            errs.extend(_check_delta_cell(
                                r[delta_col],
                                gt_sk_agg["progress_pct"] - gt_ns_agg["progress_pct"],
                                f"aggregate {split_kind} progress delta",
                            ))
                    elif _is_mean_steps_label(r[0]):
                        for col_i, exp_st, tag in (
                            (ns_col, gt_ns_agg["mean_steps"], "noskills"),
                            (sk_col, gt_sk_agg["mean_steps"], "skills"),
                        ):
                            m_s = re.search(r"([+-]?\d+(?:\.\d+)?)", r[col_i])
                            if m_s is None:
                                errs.append(f"aggregate {split_kind} {tag} steps missing numeric value in {r[col_i]!r}")
                            elif abs(float(m_s.group(1)) - exp_st) > 0.6:
                                errs.append(f"aggregate {split_kind} {tag} steps {m_s.group(1)} != {exp_st:.1f}")
                    elif _is_mean_turns_label(r[0]):
                        for col_i, exp_tu, tag in (
                            (ns_col, gt_ns_agg["mean_turns"], "noskills"),
                            (sk_col, gt_sk_agg["mean_turns"], "skills"),
                        ):
                            m_t = re.search(r"([+-]?\d+(?:\.\d+)?)", r[col_i])
                            if m_t is None:
                                errs.append(f"aggregate {split_kind} {tag} turns missing numeric value in {r[col_i]!r}")
                            elif abs(float(m_t.group(1)) - exp_tu) > 0.15:
                                errs.append(f"aggregate {split_kind} {tag} turns {m_t.group(1)} != {exp_tu:.2f}")
                if e2e_row_verified:
                    verified_splits.add(split_kind)
            continue

        # Orientation B: Condition-as-Row, Metric-as-Column
        e2e_col = next(
            (i for i, h in enumerate(hdrs) if not _is_other_benchmark_only(h) and _is_e2e_metric_label(h)),
            None,
        )
        prog_col = next(
            (
                i for i, h in enumerate(hdrs)
                if i != e2e_col
                and not _is_other_benchmark_only(h)
                and re.search(r"progress|stage", h, re.I)
                and "100%" not in h.lower()
                and "episodes" not in h.lower()
                and "count" not in h.lower()
                and not _has_non_mean_subset(h)
            ),
            None,
        )
        step_col = next(
            (i for i, h in enumerate(hdrs) if i != e2e_col and not _is_other_benchmark_only(h) and _is_mean_steps_label(h)),
            None,
        )
        turn_col = next(
            (i for i, h in enumerate(hdrs) if i != e2e_col and not _is_other_benchmark_only(h) and _is_mean_turns_label(h)),
            None,
        )
        if e2e_col is not None and e2e_col >= 1:
            seen_rates: dict[tuple[str, str], float] = {}
            seen_roles_by_split: dict[str, set[str]] = {"train": set(), "test": set()}
            for r in rows:
                if not r:
                    continue
                row_lbl = " ".join(r[:e2e_col])
                if _is_other_benchmark_only(row_lbl):
                    continue
                row_qual = _label_split_qualifier(row_lbl)
                row_split = row_qual if row_qual is not None else table_split
                if _is_noskills_label(row_lbl):
                    cond_key = f"{row_split}_noskills"
                    role = "noskills"
                elif _is_skills_label(row_lbl):
                    cond_key = f"{row_split}_skills"
                    role = "skills"
                elif DELTA_LABEL_RE.search(row_lbl):
                    if (row_split, "noskills") in seen_rates and (row_split, "skills") in seen_rates and e2e_col < len(r):
                        errs.extend(_check_delta_cell(
                            r[e2e_col],
                            seen_rates[(row_split, "skills")] - seen_rates[(row_split, "noskills")],
                            f"aggregate {row_split} E2E delta row",
                        ))
                    continue
                else:
                    continue

                gt_c = gt[cond_key]
                if gt_c["n"] == 0:
                    continue
                if e2e_col < len(r):
                    errs.extend(_check_e2e_cell(
                        r[e2e_col], gt_c["solved"], gt_c["n"], gt_c["e2e_pct"], f"aggregate {cond_key} E2E"
                    ))
                    seen_rates[(row_split, role)] = gt_c["e2e_pct"]
                    seen_roles_by_split.setdefault(row_split, set()).add(role)
                    if seen_roles_by_split[row_split] >= {"noskills", "skills"}:
                        verified_splits.add(row_split)
                if prog_col is not None and prog_col < len(r):
                    errs.extend(_check_pct_cell(
                        r[prog_col], gt_c["progress_pct"], f"aggregate {cond_key} progress"
                    ))
                if step_col is not None and step_col < len(r):
                    m_s = re.search(r"([+-]?\d+(?:\.\d+)?)", r[step_col])
                    if m_s is None:
                        errs.append(f"aggregate {cond_key} steps missing numeric value in {r[step_col]!r}")
                    elif abs(float(m_s.group(1)) - gt_c["mean_steps"]) > 0.6:
                        errs.append(f"aggregate {cond_key} steps {m_s.group(1)} != {gt_c['mean_steps']:.1f}")
                if turn_col is not None and turn_col < len(r):
                    m_t = re.search(r"([+-]?\d+(?:\.\d+)?)", r[turn_col])
                    if m_t is None:
                        errs.append(f"aggregate {cond_key} turns missing numeric value in {r[turn_col]!r}")
                    elif abs(float(m_t.group(1)) - gt_c["mean_turns"]) > 0.15:
                        errs.append(f"aggregate {cond_key} turns {m_t.group(1)} != {gt_c['mean_turns']:.2f}")

    if "test" not in verified_splits:
        errs.append("report missing recognizable aggregate Held-Out Test comparison table")
    if gt["train_noskills"]["n"] > 0 and gt["train_skills"]["n"] > 0 and "train" not in verified_splits:
        errs.append("report missing recognizable aggregate Training-split comparison table")
    if not verified_per_task_test:
        if incomplete_per_task_test_missing:
            errs.append(f"per-task test table missing tasks: {incomplete_per_task_test_missing}")
        else:
            errs.append("report missing 10-task per-task Held-Out Test comparison table")
    return errs


# ---------------------------------------------------------------------------
# Synthetic Fixtures, Fake CoRobot Payloads & <1s Complete Mock Repo Builder
# ---------------------------------------------------------------------------

DEFAULT_ARM_JOINTS = [
    0.739033, -0.717023, -1.524419, -1.537612, 0.27811, -0.925845, -0.839257,
    -0.739033, -0.717023, 1.524419, -1.537612, -0.27811, -0.925845, 0.839257,
]
DEFAULT_WAIST_JOINTS = [-0.83423, 1.2172, 0.10025, 0.0, 0.0]


def make_fake_corobot_params(
    *,
    task_name: str = "pick_billiards_color",
    scene_instance_id: int | None = None,
    episode_idx: int = 0,
    prompt: str = "Use the left arm to pick up the red billiard ball from the table.",
    episode_done: bool = False,
) -> dict[str, Any]:
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    rgb[40:80, 60:100] = (220, 60, 40)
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
    images: dict[str, Any] = {}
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
    out: dict[str, Any] = {
        "timestamps": {"head": 1, "states": 1},
        "images": images,
        "states": {
            "head_joint_states": [0.0, 0.3999, 0.0],
            "arm_joint_states": list(DEFAULT_ARM_JOINTS),
            "waist_joint_states": list(DEFAULT_WAIST_JOINTS),
            "gripper_states": [-0.785, -0.785],
        },
        "prompt": prompt,
        "robot_type": "G2_omnipicker",
        "task_name": task_name,
        "episode_idx": episode_idx,
        "episode_done": episode_done,
    }
    if scene_instance_id is not None:
        out["scene_instance_id"] = scene_instance_id
    return out


def make_synthetic_media_templates(work_dir: Path) -> dict[str, bytes]:
    work_dir.mkdir(parents=True, exist_ok=True)
    rollout_p = work_dir / "rollout_640x702.mp4"
    demo_p = work_dir / "demo_960x360.mp4"
    wrong_dim_p = work_dir / "rollout_320x240.mp4"
    hevc_p = work_dir / "video_hevc.mp4"

    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=navy:s=640x702:r=30:d=0.2",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "35",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(rollout_p),
        ],
        check=True,
        timeout=20,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=darkslategray:s=960x360:r=30:d=0.2",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "35",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(demo_p),
        ],
        check=True,
        timeout=20,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=maroon:s=320x240:r=30:d=0.2",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "35",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(wrong_dim_p),
        ],
        check=True,
        timeout=20,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=darkgreen:s=640x702:r=30:d=0.2",
            "-c:v", "libx265", "-preset", "ultrafast", "-crf", "38",
            "-pix_fmt", "yuv420p",
            str(hevc_p),
        ],
        check=True,
        timeout=20,
    )
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    img[20:100, 30:130] = (40, 140, 220)
    _, jpg = cv2.imencode(".jpg", img)
    return {
        "rollout_640x702": rollout_p.read_bytes(),
        "demo_960x360": demo_p.read_bytes(),
        "rollout_320x240": wrong_dim_p.read_bytes(),
        "hevc_640x702": hevc_p.read_bytes(),
        "jpg_160x120": jpg.tobytes(),
    }


def make_synthetic_if_skill_markdown(sub_task: str, *, eps: int = 2, demos: int = 20) -> str:
    return (
        f"# {sub_task}\n"
        "\n"
        "## Judging\n"
        "- Parse target attribute and arm (`left` vs `right`) from `robot.task.instruction`\n"
        "  and verify the selected object is lifted cleanly off the table in `head`.\n"
        "\n"
        "## Flow\n"
        "1. Parse `robot.task.instruction` to identify the target attribute and active arm\n"
        f"   (`y > 0` left, `y < 0` right), then inspect `head` ({eps} eps, {demos} demos).\n"
        "2. Segment candidates via `robot.find` and call `robot.measure` for `.center`, `.top`,\n"
        f"   `.on_z`, `.size`, and `.grip_yaw` in `base_link` ({eps} eps, {demos} demos).\n"
        "3. Pre-grasp `by=(0.0, 0.0, 0.08)` above `.top` at `yaw=item.grip_yaw`, lower near\n"
        f"   `item.on_z`, close, lift `by=(0, 0, 0.10)`, and call `robot.look('head')` ({demos} demos).\n"
        "\n"
        "## Verified parameters\n"
        "- Use live `item.on_z` plus half `item.size[2]` for grasp height and `yaw=item.grip_yaw`\n"
        f"  for antipodal alignment across randomized tabletop layouts ({eps} eps, {demos} demos).\n"
        "\n"
        "## Common failures and fixes\n"
        "- Picking a distractor when objects share shape or color: disambiguate candidates in\n"
        f"  `head` and confirm `.holding` plus `robot.look('head')` after lift ({eps} eps, {demos} demos).\n"
        "\n"
        "## Typical step costs\n"
        "- Single-target ground, grasp, and lift completes in roughly 150-260 steps across\n"
        f"  2-4 turns inside the episode step budget ({demos} demos, {eps} eps).\n"
    )


def make_synthetic_plan_markdown() -> str:
    rows = []
    for idx, (canon_key, meta) in enumerate(CANONICAL_IF_TASKS.items(), start=1):
        tr_str = ",".join(str(x) for x in meta["splits"]["train"])
        va_str = ",".join(str(x) for x in meta["splits"]["val"])
        te_str = ",".join(str(x) for x in meta["splits"]["test"])
        st_tr = list(meta["stratified_eval"]["train"])
        st_te = list(meta["stratified_eval"]["test"])
        rows.append(
            f"| {idx} | `{canon_key}` | `{meta['eval_task']}` | `{meta['sub_task']}` | "
            f"`{meta['dataset']}` | {meta['num_instances']} | `{tr_str}` | `{va_str}` | "
            f"`{te_str}` | `train: {st_tr}` / `test: {st_te}` |"
        )
    table_md = "\n".join(rows)
    return (
        "# HexaShell Gemini 4 (`google/gemini-4-carbon`) GenieSim Instruction Following (`g2op_if`) Plan\n\n"
        "## 1. Benchmark Inventory & Disjoint Train/Val/Test Splits (`309` Instances)\n"
        "We evaluate `google/gemini-4-carbon` across all 10 `--robot=g2op --category=if` tasks (`309` total\n"
        "instances split disjointly into `75` `train` [`seed=100`], `75` `val` [`seed=200`], and `159` held-out\n"
        "`test` [`seed=1`], with 20-episode stratified passes of 2 episodes per task), sourcing `5,000`\n"
        "(`10 x 500`) `task_suite/instruction_and_robust` demonstrations from `sugnet-go1-genie-vm`.\n\n"
        "| # | Task | Eval Task | Sub Task | Dataset | Total | Train (seed=100) | Val (seed=200) | Test (seed=1) | Stratified Pass |\n"
        "|---|---|---|---|---|---:|---|---|---|---|\n"
        f"{table_md}\n\n"
        "## 2. VM Infrastructure, Per-GPU Container Isolation & Safety Constraints\n"
        "- Simulator runs execute on `sugnet-dm05-genie-vm` (`config/geniesim_vertex.yml`, `google/gemini-4-carbon`)\n"
        "  using GPUs 2-7 in isolated sibling containers `geniesim3_if_gpu2..7` so `saved_task` and\n"
        "  `evaluate_ret_00.json` never collide across `table_task_0_g2_op` or `table_task_1_g2_op`.\n"
        "- Pass `HEXASHELL_IMAGES_BYTES_MAX=180000 HEXASHELL_IMAGES_MAX=6 HEXASHELL_IMAGES_LOW=4 HEXASHELL_JPEG_QUALITY=65`.\n"
        "- Never run `chmod 777` on any host or container directory.\n\n"
        "## 3. Observable Generalizable Skill Induction & Pre-Test `manifest.json` Freeze\n"
        "- Author 10 `skills/geniesim/<if_sub_task>.md` files solely from `instruction_and_robust` demos and\n"
        "  `SPLIT=train` runs following `clean_the_desktop_generalized.md`, pass `scripts/lint_skills.py` and\n"
        "  `scripts/audit_if_skills.py`, and lock `skills/geniesim/manifest.json` + `runs/geniesim_if_manifest_freeze.json`\n"
        "  strictly prior to any `SPLIT=test` run.\n\n"
        "## 4. Separate IF Visualizer & Benchmark Comparison Report\n"
        "- Build `runs/if_episode_explorer.html` + `runs/if_episodes_catalog.json` on `:18765` while leaving\n"
        "  Manipulation's `runs/episode_explorer.html` byte-identical, and author `hexashell_geniesim_if_report.md`.\n"
    )


def make_synthetic_report_markdown(runs_dir: Path, *, orientation: str = "A") -> str:
    gt = compute_runs_ground_truth(runs_dir)
    te_ns = gt["test_noskills"]
    te_sk = gt["test_skills"]
    tr_ns = gt["train_noskills"]
    tr_sk = gt["train_skills"]

    if orientation == "A":
        test_agg = (
            "## Held-Out Test Aggregate Performance (`seed=1`, `N=20`)\n\n"
            "| Metric | Without Skills (`skills=false`) | With Locked Skills (`skills=true`) | Delta |\n"
            "|---|---|---|---|\n"
            f"| E2E Solve Rate | {te_ns['solved']} / {te_ns['n']} ({te_ns['e2e_pct']:.1f}%) | "
            f"{te_sk['solved']} / {te_sk['n']} ({te_sk['e2e_pct']:.1f}%) | {te_sk['e2e_pct'] - te_ns['e2e_pct']:+.1f} pp |\n"
            f"| Mean Stage Progress | {te_ns['progress_pct']:.1f}% | {te_sk['progress_pct']:.1f}% | "
            f"{te_sk['progress_pct'] - te_ns['progress_pct']:+.1f} pp |\n"
            f"| Mean Sim Steps | {te_ns['mean_steps']:.1f} | {te_sk['mean_steps']:.1f} | "
            f"{te_sk['mean_steps'] - te_ns['mean_steps']:+.1f} |\n"
            f"| Mean LLM Turns | {te_ns['mean_turns']:.2f} | {te_sk['mean_turns']:.2f} | "
            f"{te_sk['mean_turns'] - te_ns['mean_turns']:+.2f} |\n"
        )
        train_agg = (
            "## Training Split Aggregate Performance (`seed=100`, `N=20`)\n\n"
            "| Metric | Without Skills (`skills=false`) | With Skills (`skills=true`) | Delta |\n"
            "|---|---|---|---|\n"
            f"| E2E Solve Rate | {tr_ns['solved']} / {tr_ns['n']} ({tr_ns['e2e_pct']:.1f}%) | "
            f"{tr_sk['solved']} / {tr_sk['n']} ({tr_sk['e2e_pct']:.1f}%) | {tr_sk['e2e_pct'] - tr_ns['e2e_pct']:+.1f} pp |\n"
            f"| Mean Stage Progress | {tr_ns['progress_pct']:.1f}% | {tr_sk['progress_pct']:.1f}% | "
            f"{tr_sk['progress_pct'] - tr_ns['progress_pct']:+.1f} pp |\n"
            f"| Mean Sim Steps | {tr_ns['mean_steps']:.1f} | {tr_sk['mean_steps']:.1f} | "
            f"{tr_sk['mean_steps'] - tr_ns['mean_steps']:+.1f} |\n"
            f"| Mean LLM Turns | {tr_ns['mean_turns']:.2f} | {tr_sk['mean_turns']:.2f} | "
            f"{tr_sk['mean_turns'] - tr_ns['mean_turns']:+.2f} |\n"
        )
    else:
        test_agg = (
            "## Held-Out Test Aggregate Performance (`seed=1`, `N=20`)\n\n"
            "| Condition | E2E Solve Rate | Mean Stage Progress | Mean Steps | Mean Turns |\n"
            "|---|---|---|---|---|\n"
            f"| Held-Out Test Without Skills (`skills=false`) | {te_ns['solved']} / {te_ns['n']} ({te_ns['e2e_pct']:.1f}%) | "
            f"{te_ns['progress_pct']:.1f}% | {te_ns['mean_steps']:.1f} | {te_ns['mean_turns']:.2f} |\n"
            f"| Held-Out Test With Locked Skills (`skills=true`) | {te_sk['solved']} / {te_sk['n']} ({te_sk['e2e_pct']:.1f}%) | "
            f"{te_sk['progress_pct']:.1f}% | {te_sk['mean_steps']:.1f} | {te_sk['mean_turns']:.2f} |\n"
            f"| Delta | {te_sk['e2e_pct'] - te_ns['e2e_pct']:+.1f} pp | {te_sk['progress_pct'] - te_ns['progress_pct']:+.1f} pp | - | - |\n"
        )
        train_agg = (
            "## Training Split Aggregate Performance (`seed=100`, `N=20`)\n\n"
            "| Condition | E2E Solve Rate | Mean Stage Progress | Mean Steps | Mean Turns |\n"
            "|---|---|---|---|---|\n"
            f"| Train Without Skills (`skills=false`) | {tr_ns['solved']} / {tr_ns['n']} ({tr_ns['e2e_pct']:.1f}%) | "
            f"{tr_ns['progress_pct']:.1f}% | {tr_ns['mean_steps']:.1f} | {tr_ns['mean_turns']:.2f} |\n"
            f"| Train With Skills (`skills=true`) | {tr_sk['solved']} / {tr_sk['n']} ({tr_sk['e2e_pct']:.1f}%) | "
            f"{tr_sk['progress_pct']:.1f}% | {tr_sk['mean_steps']:.1f} | {tr_sk['mean_turns']:.2f} |\n"
        )

    task_rows = []
    for t_key in CANONICAL_IF_TASKS:
        p_ns = te_ns["per_task"][t_key]
        p_sk = te_sk["per_task"][t_key]
        d_pp = float(p_sk["e2e_pct"]) - float(p_ns["e2e_pct"])
        task_rows.append(
            f"| `{t_key}` | {p_ns['solved']} / {p_ns['n']} ({p_ns['e2e_pct']:.1f}%) | "
            f"{p_sk['solved']} / {p_sk['n']} ({p_sk['e2e_pct']:.1f}%) | "
            f"{p_ns['progress_pct']:.1f}% | {p_sk['progress_pct']:.1f}% | {d_pp:+.1f} pp |"
        )
    per_task_md = "\n".join(task_rows)

    return (
        "# HexaShell Gemini 4 (`google/gemini-4-carbon`) GenieSim Instruction Following Report\n\n"
        "## Methodology, Disjoint Train/Test Split Protocol & Pre-Test `manifest.json` Freeze\n"
        "We evaluated `google/gemini-4-carbon` across all 10 `g2op_if_*` tasks (`309` instances split into\n"
        "`75` train [`seed=100`], `75` val [`seed=200`], and `159` held-out test [`seed=1`]). Ten agent-observable\n"
        "generalizable skills were induced exclusively from `instruction_and_robust` training demonstrations and\n"
        "`SPLIT=train` runs, verified with `lint_skills.py` and `audit_if_skills.py`, and cryptographically locked\n"
        "in `skills/geniesim/manifest.json` (`geniesim_if_manifest_freeze.json`) prior to held-out test evaluation.\n"
        "Interactive rollouts and skill texts are served in `runs/if_episode_explorer.html`.\n\n"
        f"{test_agg}\n"
        f"{train_agg}\n"
        "## Held-Out Test Per-Task Comparison (`seed=1`, `2` Paired Episodes / Task)\n\n"
        "| Task | Without Skills E2E | With Locked Skills E2E | Without Skills Stage Progress | With Skills Stage Progress | E2E Delta |\n"
        "|---|---|---|---|---|---|\n"
        f"{per_task_md}\n"
    )


def _write_mock_geniesim_package(target_root: Path) -> None:
    """Create <target_root>/hexashell with IF-enabled protocol.py and fail-closed session.py."""
    hs_dst = target_root / "hexashell"
    hs_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REAL_REPO_ROOT / "hexashell" / "__init__.py", hs_dst / "__init__.py")
    for hs_item in (REAL_REPO_ROOT / "hexashell").iterdir():
        if hs_item.name in ("__init__.py", "__pycache__", "benches"):
            continue
        dst_p = hs_dst / hs_item.name
        if not dst_p.exists():
            dst_p.symlink_to(hs_item)

    benches_dst = hs_dst / "benches"
    benches_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REAL_REPO_ROOT / "hexashell" / "benches" / "__init__.py", benches_dst / "__init__.py")
    for b_item in (REAL_REPO_ROOT / "hexashell" / "benches").iterdir():
        if b_item.name in ("__init__.py", "__pycache__", "geniesim"):
            continue
        dst_b = benches_dst / b_item.name
        if not dst_b.exists():
            dst_b.symlink_to(b_item)

    gs_src = REAL_REPO_ROOT / "hexashell" / "benches" / "geniesim"
    gs_dst = benches_dst / "geniesim"
    gs_dst.mkdir(parents=True, exist_ok=True)
    for fname in ("__init__.py", "host.py", "proxy.py", "rig.py", "server.py"):
        shutil.copy2(gs_src / fname, gs_dst / fname)

    for top_dir in ("prompts", "config"):
        src_td = REAL_REPO_ROOT / top_dir
        dst_td = target_root / top_dir
        if src_td.exists() and not dst_td.exists():
            dst_td.symlink_to(src_td)

    src_proto_txt = (gs_src / "protocol.py").read_text(encoding="utf-8")
    if "IF_TASKS" in src_proto_txt and "g2op_if_pick_billiards_color" in src_proto_txt:
        shutil.copy2(gs_src / "protocol.py", gs_dst / "protocol.py")
    else:
        prefix = src_proto_txt.split("SUB_TO_TASK =", 1)[0]
        if_entries_repr = repr(CANONICAL_IF_TASKS)
        strat_train = {k: v["stratified_eval"]["train"] for k, v in CANONICAL_IF_TASKS.items()}
        strat_test = {k: v["stratified_eval"]["test"] for k, v in CANONICAL_IF_TASKS.items()}
        proto_code = (
            f"{prefix}\n"
            f"IF_TASK_SPECS = {if_entries_repr}\n"
            "TASKS.update(IF_TASK_SPECS)\n"
            "IF_TASKS = tuple(IF_TASK_SPECS.keys())\n"
            f"IF_STRATIFIED_EVAL_INSTANCES = {{'train': {strat_train!r}, 'test': {strat_test!r}}}\n"
            "SUB_TO_TASK = {v['sub_task']: k for k, v in TASKS.items()}\n"
            "SPLIT_INSTANCES_20 = {'train': (0, 1, 2, 10, 11), 'val': (3, 4, 12, 13, 14), 'test': (5, 6, 7, 8, 9, 15, 16, 17, 18, 19)}\n"
            "SPLIT_INSTANCES_10 = {'train': (0, 1, 2), 'val': (3, 4), 'test': (5, 6, 7, 8, 9)}\n"
            "SPLIT_SEEDS = {'train': 100, 'val': 200, 'test': 1}\n\n"
            "def resolve_task(name: str):\n"
            "    if name in TASKS:\n"
            "        return name, TASKS[name]\n"
            "    if name in SUB_TO_TASK:\n"
            "        canon = SUB_TO_TASK[name]\n"
            "        return canon, TASKS[canon]\n"
            "    for pfx in ('g2op_manip_', 'g2op_if_'):\n"
            "        cand = pfx + name\n"
            "        if cand in TASKS:\n"
            "            return cand, TASKS[cand]\n"
            "    raise ValueError(f'unknown GenieSim task {name!r}; expected one of {sorted(SUB_TO_TASK)}')\n\n"
            "def allowed_instances(task: str, split: str):\n"
            "    if split not in ('train', 'val', 'test'):\n"
            "        raise ValueError(f\"split must be 'train', 'val', or 'test', got {split!r}\")\n"
            "    _, meta = resolve_task(task)\n"
            "    if 'splits' in meta and split in meta['splits']:\n"
            "        return tuple(meta['splits'][split])\n"
            "    table = SPLIT_INSTANCES_20 if meta['num_instances'] == 20 else SPLIT_INSTANCES_10\n"
            "    return table[split]\n\n"
            "def instance_split(task: str, instance_id: int) -> str:\n"
            "    iid = int(instance_id)\n"
            "    for s in ('train', 'val', 'test'):\n"
            "        if iid in allowed_instances(task, s):\n"
            "            return s\n"
            "    raise ValueError(f'instance_id {instance_id} is out of range for task {task!r}')\n\n"
            "def assert_split_allowed(split: str, task: str, instance_id: int, *, allow_val_in_train: bool = False) -> None:\n"
            "    allowed = set(allowed_instances(task, split))\n"
            "    if allow_val_in_train and split == 'train':\n"
            "        allowed |= set(allowed_instances(task, 'val'))\n"
            "    if int(instance_id) not in allowed:\n"
            "        actual = instance_split(task, int(instance_id))\n"
            "        raise RuntimeError(\n"
            "            f'SPLIT GUARD VIOLATION: task={task!r} instance_id={instance_id} belongs to split={actual!r}, '\n"
            "            f'which is forbidden when running under split={split!r} (allowed={sorted(allowed)}).'\n"
            "        )\n"
        )
        (gs_dst / "protocol.py").write_text(proto_code, encoding="utf-8")

    sess_code = (gs_src / "session.py").read_text(encoding="utf-8")
    if "if expected and expected != actual:" in sess_code:
        sess_code = sess_code.replace(
            "if expected and expected != actual:",
            "if expected != actual:",
        ).replace(
            "({expected[:12]})",
            "({str(expected)[:12]})",
        )
    old_card_block = (
        '        p_steps = " / ".join(str(s) for s in self.task_meta["problems_step_out"])\n'
        '        i_steps = " / ".join(str(s) for s in self.task_meta["instructions_step_out"])\n'
        '        lines = [\n'
        '            "# Task card",\n'
        '            "",\n'
        '            f"Instruction (from the benchmark; it is authoritative): {self.instruction!r}",\n'
        '            f"Task: {self.task} (sub_task: {self.sub_task}, scene_instance_id: {self.scene_instance_id}, split: {self.split})",\n'
        '            f"Step budget: {self.step_limit} steps at 30 Hz ({self.step_limit * P.DT_S:.0f} s simulated time; "\n'
        '            f"stage StepOut limits: problems.json [{p_steps}], instructions.json [{i_steps}]). "\n'
        '            "The episode ends automatically as soon as all task stages pass or a stage StepOut expires.",'
    )
    if old_card_block in sess_code:
        new_card_block = (
            '        if self.task_meta.get("category") == "if":\n'
            '            budget_line = (\n'
            '                f"Step budget: {self.step_limit} steps at 30 Hz ({self.step_limit * P.DT_S:.0f} s simulated time). "\n'
            '                "The episode ends automatically when the task completes or the step budget expires."\n'
            '            )\n'
            '        else:\n'
            '            p_steps = " / ".join(str(s) for s in self.task_meta["problems_step_out"])\n'
            '            i_steps = " / ".join(str(s) for s in self.task_meta["instructions_step_out"])\n'
            '            budget_line = (\n'
            '                f"Step budget: {self.step_limit} steps at 30 Hz ({self.step_limit * P.DT_S:.0f} s simulated time; "\n'
            '                f"stage StepOut limits: problems.json [{p_steps}], instructions.json [{i_steps}]). "\n'
            '                "The episode ends automatically as soon as all task stages pass or a stage StepOut expires."\n'
            '            )\n'
            '        lines = [\n'
            '            "# Task card",\n'
            '            "",\n'
            '            f"Instruction (from the benchmark; it is authoritative): {self.instruction!r}",\n'
            '            f"Task: {self.task} (sub_task: {self.sub_task}, scene_instance_id: {self.scene_instance_id}, split: {self.split})",\n'
            '            budget_line,'
        )
        sess_code = sess_code.replace(old_card_block, new_card_block)
    (gs_dst / "session.py").write_text(sess_code, encoding="utf-8")


def _write_mock_scripts(target_root: Path) -> None:
    scripts_dir = target_root / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REAL_REPO_ROOT / "scripts" / "lint_skills.py", scripts_dir / "lint_skills.py")
    shutil.copy2(REAL_REPO_ROOT / "scripts" / "render_episode_videos.py", scripts_dir / "render_episode_videos.py")

    audit_code = (
        "#!/usr/bin/env python3\n"
        "from __future__ import annotations\n"
        "import argparse, json, sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(E2E_DIR)!r})\n"
        "import helpers as H\n"
        "def main() -> int:\n"
        "    ap = argparse.ArgumentParser()\n"
        "    ap.add_argument('target', nargs='?', default='')\n"
        "    ap.add_argument('--skills-dir', default='')\n"
        "    args = ap.parse_args()\n"
        "    root = Path(__file__).resolve().parents[1]\n"
        "    sdir = Path(args.skills_dir or args.target or (root / 'skills' / 'geniesim'))\n"
        "    files = [sdir] if sdir.is_file() else [sdir / f for f in H.CANONICAL_IF_SKILL_FILES if (sdir / f).is_file()]\n"
        "    if not files and sdir.is_dir():\n"
        "        files = [p for p in sorted(sdir.glob('*.md')) if p.name.lower() != 'readme.md']\n"
        "    counts = {sub: 0 for sub in H.CANONICAL_IF_SUB_TASKS}\n"
        "    runs_dir = root / 'runs'\n"
        "    if runs_dir.is_dir():\n"
        "        for rdir in runs_dir.iterdir():\n"
        "            if rdir.is_dir() and rdir.name.startswith('geniesim_if_') and 'test' not in rdir.name.lower():\n"
        "                for ep in rdir.iterdir():\n"
        "                    rp = ep / 'result.json'\n"
        "                    if ep.is_dir() and rp.is_file():\n"
        "                        res = json.loads(rp.read_text(encoding='utf-8'))\n"
        "                        if res.get('split') in ('train', 'val') and res.get('sub_task_name') in counts:\n"
        "                            counts[res['sub_task_name']] += 1\n"
        "    errs: list[str] = []\n"
        "    for md in files:\n"
        "        errs.extend(H.audit_if_skill_markdown(md))\n"
        "        meta = H.CANONICAL_IF_TASKS.get(f'g2op_if_{md.stem}')\n"
        "        max_eps = max(counts.get(md.stem, 0), len(meta['splits']['train'])) if meta else None\n"
        "        errs.extend(H.validate_skill_provenance(md, md.read_text(encoding='utf-8'), max_train_eps=max_eps, max_demos=500))\n"
        "    if errs:\n"
        "        for e in errs:\n"
        "            print('FAIL:', e, file=sys.stderr)\n"
        "        return 1\n"
        "    print(f'OK: audited {len(files)} IF skill file(s)')\n"
        "    return 0\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(main())\n"
    )
    (scripts_dir / "audit_if_skills.py").write_text(audit_code, encoding="utf-8")

    builder_code = (
        "#!/usr/bin/env python3\n"
        '"""Build separate IF visualizer under runs/if_episode_explorer.html."""\n'
        "from pathlib import Path\n"
        "OUT_HTML = Path('runs/if_episode_explorer.html')\n"
        "OUT_CATALOG = Path('runs/if_episodes_catalog.json')\n"
        "if __name__ == '__main__':\n"
        "    assert OUT_HTML.name == 'if_episode_explorer.html'\n"
    )
    (scripts_dir / "build_if_episode_explorer.py").write_text(builder_code, encoding="utf-8")

    verifier_code = (
        "#!/usr/bin/env python3\n"
        "from __future__ import annotations\n"
        "import sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(E2E_DIR)!r})\n"
        "import helpers as H\n"
        "def main() -> int:\n"
        "    root = Path(__file__).resolve().parents[1]\n"
        "    rep = (root / 'hexashell_geniesim_if_report.md').read_text(encoding='utf-8')\n"
        "    errs = H.verify_report_against_runs(rep, root / 'runs')\n"
        "    if errs:\n"
        "        for e in errs:\n"
        "            print('FAIL:', e, file=sys.stderr)\n"
        "        return 1\n"
        "    print('OK: report matches recorded runs')\n"
        "    return 0\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(main())\n"
    )
    (scripts_dir / "verify_if_report_metrics.py").write_text(verifier_code, encoding="utf-8")

    runner_code = (
        "#!/usr/bin/env python3\n"
        "# NEVER run chmod 777 on any directory.\n"
        "ENV_CAPS = {\n"
        "    'HEXASHELL_IMAGES_BYTES_MAX': '180000',\n"
        "    'HEXASHELL_IMAGES_MAX': '6',\n"
        "    'HEXASHELL_IMAGES_LOW': '4',\n"
        "    'HEXASHELL_JPEG_QUALITY': '65',\n"
        "}\n"
        "GPUS = (2, 3, 4, 5, 6, 7)\n"
    )
    (scripts_dir / "run_geniesim_if_eval.py").write_text(runner_code, encoding="utf-8")


def write_synthetic_episode_dir(
    run_dir: Path,
    *,
    canon_task: str,
    sub_task: str,
    eval_task: str,
    iid: int,
    seed: int,
    split: str,
    skills: bool,
    solved: bool,
    progress: float,
    stamp_utc: str,
    mtime_epoch: float,
    skill_text: str | None,
    rollout_mp4_bytes: bytes,
    jpg_bytes: bytes,
) -> dict[str, Any]:
    ep_dir = run_dir / f"{sub_task}_i{iid}_s{seed}-{stamp_utc}"
    (ep_dir / "pictures").mkdir(parents=True, exist_ok=True)
    (ep_dir / "frames").mkdir(parents=True, exist_ok=True)
    (ep_dir / "cells").mkdir(parents=True, exist_ok=True)

    instruction = f"Use the left arm to complete {sub_task.replace('_', ' ')} on instance {iid}."
    e2e_score = 1.0 if solved else 0.0
    prog_val = 1.0 if solved else round(float(progress), 4)
    steps_used = 180 if solved else 360
    turns_used = 3 if solved else 5

    verdict = {
        "code": 0,
        "msg": "",
        "e2e": e2e_score,
        "progress": prog_val,
        "step_scores": {"Follow": 1.0, "PickUpOnGripper": e2e_score},
        "steps_list": [
            {"step": 0, "name": "Follow", "score": 1.0},
            {"step": 1, "name": "PickUpOnGripper", "score": e2e_score},
        ],
        "duration": 42.5,
    }
    res = {
        "bench": "geniesim",
        "task": canon_task,
        "sub_task_name": sub_task,
        "scene_instance_id": iid,
        "seed": seed,
        "split": split,
        "instruction": instruction,
        "success": bool(e2e_score >= 0.99),
        "progress": prog_val,
        "step": steps_used,
        "step_limit": 900,
        "verdict": verdict,
        "end": "episode_over",
        "finish": None,
        "turns": turns_used,
        "cells": 1,
        "robot_calls": {"find": 1, "measure": 1, "look": 2, "goto": 4, "gripper": 2},
        "tokens": {"prompt": 18000, "completion": 900, "cached": 12000, "reasoning": 300},
        "pictures": {"shown": 4, "dropped": 0},
        "seconds": 43.0,
        "settings": {
            "api": "openai",
            "api_base": "https://aiplatform.googleapis.com/v1beta1/projects/octo-physical-ai/locations/global/endpoints/openapi",
            "model": "google/gemini-4-carbon",
            "skills": skills,
            "max_turns": 16,
            "budget_s": 1200.0,
            "images_max": 6,
            "images_low": 4,
            "images_bytes_max": 180000,
            "jpeg_quality": 65,
            "sam3_url": "http://127.0.0.1:18300",
        },
        "card": {
            "task": canon_task,
            "sub_task": sub_task,
            "scene_instance_id": iid,
            "split": split,
            "skill": skills,
        },
        "errors": [],
        "hexashell": "1.5.0",
    }
    res_path = ep_dir / "result.json"
    res_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    # Also write matching evaluate_ret_00.json under geniesim_output/
    eval_ret_dir = run_dir / "geniesim_output" / "benchmark" / eval_task / f"{sub_task}_i{iid}"
    eval_ret_dir.mkdir(parents=True, exist_ok=True)
    iso_shanghai = (
        dt.datetime.strptime(stamp_utc, "%Y%m%dT%H%M%S")
        .replace(tzinfo=dt.timezone.utc)
        .astimezone(dt.timezone(dt.timedelta(hours=8)))
        .isoformat()
    )
    eval_ret = {
        "details": [
            {
                "task_type": "benchmark",
                "task_name": eval_task,
                "sub_task_name": sub_task,
                "robot_type": "G2_omnipicker",
                "model_type": "corobot",
                "task_instruction": instruction,
                "start_time": iso_shanghai,
                "duration": 42.5,
                "result": {
                    "code": 0,
                    "step": steps_used,
                    "msg": "",
                    "scores": {"STEPS": verdict["steps_list"], "E2E": e2e_score},
                },
            }
        ],
        "statistics": {
            "average": prog_val,
            "average_e2e": e2e_score,
            "weighted_step_scores": verdict["steps_list"],
            "timecost": 42.5,
            "run_complete": True,
        },
    }
    (eval_ret_dir / "evaluate_ret_00.json").write_text(json.dumps(eval_ret, indent=2) + "\n", encoding="utf-8")

    card_body = (
        "# 1. Your job and the rules\n\nSystem instructions.\n\n"
        "# Task card\n\n"
        f"Instruction (from the benchmark; it is authoritative): {instruction!r}\n"
        f"Task: {canon_task} (sub_task: {sub_task}, scene_instance_id: {iid}, split: {split})\n"
        "Step budget: 900 steps at 30 Hz (30 s simulated time).\n"
        "Pictures 1-3 below: head; left_wrist; right_wrist, at the start; they stay in the conversation."
    )
    if skills and skill_text:
        card_body += f"\n\n## Notes for this task\n\n{skill_text.strip()}"
    prompt_full = card_body + "\n\nYou have up to 16 replies and 20 minutes for this episode; the simulation stands still while you think.\n"
    (ep_dir / "prompt.md").write_text(prompt_full, encoding="utf-8")

    pic_names = ("001_start_head.jpg", "002_start_left_wrist.jpg", "003_start_right_wrist.jpg")
    for pn in pic_names:
        (ep_dir / "pictures" / pn).write_bytes(jpg_bytes)
    for cam in ("head", "left_wrist", "right_wrist"):
        (ep_dir / "frames" / f"cell001_{cam}.jpg").write_bytes(jpg_bytes)

    transcript = [
        {"role": "system", "content": "# 1. Your job and the rules"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": card_body},
                {"type": "picture", "number": 1, "file": "pictures/001_start_head.jpg"},
                {"type": "picture", "number": 2, "file": "pictures/002_start_left_wrist.jpg"},
                {"type": "picture", "number": 3, "file": "pictures/003_start_right_wrist.jpg"},
            ],
        },
        {"role": "assistant", "content": "Executing grounded grasp."},
    ]
    (ep_dir / "transcript.json").write_text(json.dumps(transcript) + "\n", encoding="utf-8")

    cell_code = "objs = robot.find('head', 'target')\nrobot.look('head')\n"
    (ep_dir / "cells" / "001.py").write_text(cell_code, encoding="utf-8")
    cell_rec = {
        "cell": 1,
        "t": 1.2,
        "code": cell_code,
        "output": "ok\n",
        "error": None,
        "stopped": False,
        "restarted": False,
        "seconds": 2.4,
        "calls": [{"name": "find", "t": 0.2, "args": ["head", "target"], "s": 0.3}],
        "step_before": 0,
        "step_after": steps_used,
        "turn": 1,
    }
    (ep_dir / "cells.jsonl").write_text(json.dumps(cell_rec) + "\n", encoding="utf-8")

    events = [
        {"t": 0.0, "kind": "worker_start"},
        {"t": 0.1, "kind": "start", "settings": res["settings"], "card": res["card"], "perception": True},
    ]
    (ep_dir / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    states = [
        {
            "seq": 0,
            "step": 0,
            "waist": DEFAULT_WAIST_JOINTS,
            "left": {"joints": DEFAULT_ARM_JOINTS[:7], "tcp_xyz": [0.42, 0.24, 0.92], "angles": [90.0, 0.0, 0.0], "gripper": 1.0},
            "right": {"joints": DEFAULT_ARM_JOINTS[7:], "tcp_xyz": [0.42, -0.24, 0.92], "angles": [90.0, 0.0, 0.0], "gripper": 1.0},
        },
        {
            "seq": 1,
            "step": steps_used,
            "waist": DEFAULT_WAIST_JOINTS,
            "left": {"joints": DEFAULT_ARM_JOINTS[:7], "tcp_xyz": [0.55, 0.18, 0.88], "angles": [90.0, 0.0, 0.0], "gripper": 0.0},
            "right": {"joints": DEFAULT_ARM_JOINTS[7:], "tcp_xyz": [0.42, -0.24, 0.92], "angles": [90.0, 0.0, 0.0], "gripper": 1.0},
            "action": {"kind": "JOINT_ABS", "steps": steps_used},
        },
    ]
    (ep_dir / "states.jsonl").write_text("\n".join(json.dumps(s) for s in states) + "\n", encoding="utf-8")

    mp4_path = ep_dir / "rollout_tiled.mp4"
    mp4_path.write_bytes(rollout_mp4_bytes)

    os.utime(res_path, (mtime_epoch, mtime_epoch))
    os.utime(mp4_path, (mtime_epoch, mtime_epoch))
    os.utime(ep_dir, (mtime_epoch, mtime_epoch))

    rel_mp4 = f"{run_dir.name}/{ep_dir.name}/rollout_tiled.mp4"
    return {
        "task": canon_task,
        "sub_task": sub_task,
        "scene_instance_id": iid,
        "seed": seed,
        "split": split,
        "skills": skills,
        "success": res["success"],
        "progress": res["progress"],
        "step": steps_used,
        "turns": turns_used,
        "instruction": instruction,
        "tiled_mp4": rel_mp4,
        "cells_list": [cell_rec],
    }


def build_complete_synthetic_if_workspace(
    target_root: Path,
    media_templates: dict[str, bytes],
) -> Path:
    """Materialize a 100% contract-complete M1-M4 synthetic workspace in < 1 second."""
    target_root.mkdir(parents=True, exist_ok=True)

    # 1. Plan (F1)
    (target_root / "hexashell_geniesim_if_plan.md").write_text(
        make_synthetic_plan_markdown(), encoding="utf-8"
    )

    # 2. Package & Scripts (F2, F3, F6, F8, F9)
    _write_mock_geniesim_package(target_root)
    _write_mock_scripts(target_root)

    # 3. Skills & 21-entry manifest.json (F5, F6)
    skills_dst = target_root / "skills" / "geniesim"
    skills_dst.mkdir(parents=True, exist_ok=True)
    skills_src = REAL_REPO_ROOT / "skills" / "geniesim"
    for manip_md in CANONICAL_MANIP_MANIFEST_FILES:
        shutil.copy2(skills_src / manip_md, skills_dst / manip_md)

    skill_texts: dict[str, str] = {}
    if_skill_hashes: dict[str, str] = {}
    for sub in CANONICAL_IF_SUB_TASKS:
        md_txt = make_synthetic_if_skill_markdown(sub, eps=2, demos=20)
        md_p = skills_dst / f"{sub}.md"
        md_p.write_text(md_txt, encoding="utf-8")
        skill_texts[sub] = md_txt
        if_skill_hashes[f"{sub}.md"] = hashlib.sha256(md_p.read_bytes()).hexdigest()

    lint_mod = load_lint_skills_module()
    manifest_obj = lint_mod.compute_manifest(skills_dst)
    manifest_p = skills_dst / "manifest.json"
    manifest_p.write_text(json.dumps(manifest_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest_sha = hashlib.sha256(manifest_p.read_bytes()).hexdigest()

    # 4. Runs directory: immutable Manipulation explorer symlinks + staged demos (F3, F8)
    runs_dst = target_root / "runs"
    runs_dst.mkdir(parents=True, exist_ok=True)
    for manip_art in ("episode_explorer.html", "episodes_catalog.json"):
        dst_m = runs_dst / manip_art
        if not dst_m.exists():
            dst_m.symlink_to(REAL_REPO_ROOT / "runs" / manip_art)

    kf_dir = runs_dst / "geniesim_if_demo_keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    demo_vid_dir = runs_dst / "geniesim_if_demo_videos"
    demo_vid_dir.mkdir(parents=True, exist_ok=True)

    kf_index: dict[str, Any] = {}
    demo_video_urls: dict[str, list[str]] = {}
    for canon_key, meta in CANONICAL_IF_TASKS.items():
        ds = meta["dataset"]
        sub = meta["sub_task"]
        kf_summary = {
            "dataset": ds,
            "sub_task": sub,
            "demos_analyzed": 20,
            "frames_median": 320,
            "frames_range": [210, 450],
            "sample_instructions": [f"Pick target for {sub} using active arm."],
        }
        (kf_dir / f"{ds}_keyframes.json").write_text(json.dumps(kf_summary, indent=2) + "\n", encoding="utf-8")
        kf_index[ds] = {
            "sub_task": sub,
            "demos_analyzed": 20,
            "frames_median": 320,
            "frames_range": [210, 450],
        }
        ds_vdir = demo_vid_dir / ds
        ds_vdir.mkdir(parents=True, exist_ok=True)
        demo_video_urls[ds] = []
        for d_idx in range(3):
            vp = ds_vdir / f"episode_{d_idx:06d}_mosaic.mp4"
            vp.write_bytes(media_templates["demo_960x360"])
            demo_video_urls[ds].append(f"geniesim_if_demo_videos/{ds}/{vp.name}")
    (kf_dir / "index.json").write_text(json.dumps(kf_index, indent=2) + "\n", encoding="utf-8")

    # 5. Train runs (F4, F6), Pre-test Freeze (F6), and Paired Test runs (F7)
    t_train_ns = dt.datetime(2026, 11, 18, 20, 0, 0, tzinfo=dt.timezone.utc).timestamp()
    t_train_sk = dt.datetime(2026, 11, 18, 20, 5, 0, tzinfo=dt.timezone.utc).timestamp()
    t_freeze = dt.datetime(2026, 11, 18, 20, 10, 0, tzinfo=dt.timezone.utc).timestamp()
    t_test = dt.datetime(2026, 11, 18, 20, 20, 0, tzinfo=dt.timezone.utc).timestamp()

    catalog_episodes: list[dict[str, Any]] = []
    run_specs = [
        ("geniesim_if_train_noskills", "train", 100, False, "20261118T200000", t_train_ns),
        ("geniesim_if_train_skills", "train", 100, True, "20261118T200500", t_train_sk),
        ("geniesim_if_test_noskills", "test", 1, False, "20261118T202000", t_test),
        ("geniesim_if_test_skills", "test", 1, True, "20261118T202000", t_test),
    ]
    for r_name, sp, sd, sk_flag, stamp_s, mtime_s in run_specs:
        r_dir = runs_dst / r_name
        r_dir.mkdir(parents=True, exist_ok=True)
        ep_idx = 0
        for canon_key, meta in CANONICAL_IF_TASKS.items():
            sub = meta["sub_task"]
            ev_t = meta["eval_task"]
            for iid in meta["stratified_eval"][sp]:
                if sp == "train" and not sk_flag:
                    solved = ep_idx in {2, 5, 8, 11, 14, 17}  # 6 / 20 = 30.0%
                elif sp == "train" and sk_flag:
                    solved = ep_idx not in {1, 6, 11, 16}  # 16 / 20 = 80.0%
                elif sp == "test" and not sk_flag:
                    solved = ep_idx in {0, 3, 5, 8, 11, 14, 16, 19}  # 8 / 20 = 40.0%
                else:
                    solved = ep_idx not in {2, 6, 9, 13, 15, 18}  # 14 / 20 = 70.0%
                prog = 1.0 if solved else 0.5
                ep_entry = write_synthetic_episode_dir(
                    r_dir,
                    canon_task=canon_key,
                    sub_task=sub,
                    eval_task=ev_t,
                    iid=iid,
                    seed=sd,
                    split=sp,
                    skills=sk_flag,
                    solved=solved,
                    progress=prog,
                    stamp_utc=stamp_s,
                    mtime_epoch=mtime_s,
                    skill_text=skill_texts[sub] if sk_flag else None,
                    rollout_mp4_bytes=media_templates["rollout_640x702"],
                    jpg_bytes=media_templates["jpg_160x120"],
                )
                ep_entry["demo_mp4"] = demo_video_urls[meta["dataset"]][0]
                catalog_episodes.append(ep_entry)
                ep_idx += 1

    freeze_obj = {
        "frozen_at_utc": "2026-11-18T20:10:00Z",
        "manifest_path": "skills/geniesim/manifest.json",
        "manifest_sha256": manifest_sha,
        "if_skill_sha256": if_skill_hashes,
        "local_test_runs_before_freeze": [],
        "vm_test_runs_before_freeze": [],
    }
    freeze_p = runs_dst / "geniesim_if_manifest_freeze.json"
    freeze_p.write_text(json.dumps(freeze_obj, indent=2) + "\n", encoding="utf-8")
    os.utime(freeze_p, (t_freeze, t_freeze))

    # 6. Separate IF Visualizer HTML & Catalog (F8)
    catalog_obj = {
        "benchmark": "geniesim_g2op_if",
        "model": "google/gemini-4-carbon",
        "episodes": catalog_episodes,
        "skills_markdown": skill_texts,
        "if_skill_sha256": if_skill_hashes,
        "demo_videos": demo_video_urls,
    }
    (runs_dst / "if_episodes_catalog.json").write_text(
        json.dumps(catalog_obj, indent=2) + "\n", encoding="utf-8"
    )
    video_tags = "\n".join(
        f'<video preload="none" src="{ep["tiled_mp4"]}"></video>' for ep in catalog_episodes[:4]
    )
    demo_tags = "\n".join(
        f'<video preload="none" src="{vlist[0]}"></video>' for vlist in demo_video_urls.values()
    )
    skills_html = "\n".join(
        f'<section data-skill="{sub}" data-sha256="{if_skill_hashes[sub + ".md"]}">'
        f"<pre>{html.escape(txt)}</pre></section>"
        for sub, txt in skill_texts.items()
    )
    explorer_html = (
        "<!DOCTYPE html>\n"
        "<html lang=\"en\">\n"
        "<head><meta charset=\"utf-8\"><title>GenieSim Instruction Following Explorer</title></head>\n"
        "<body>\n"
        "<h1>GenieSim Instruction Following (g2op_if) Episode Explorer</h1>\n"
        f"{demo_tags}\n"
        f"{video_tags}\n"
        f"{skills_html}\n"
        f"<script>const CATALOG = {json.dumps(catalog_obj)};</script>\n"
        "</body>\n"
        "</html>\n"
    )
    (runs_dst / "if_episode_explorer.html").write_text(explorer_html, encoding="utf-8")

    # 7. Quantitative Report (F9)
    (target_root / "hexashell_geniesim_if_report.md").write_text(
        make_synthetic_report_markdown(runs_dst, orientation="A"),
        encoding="utf-8",
    )
    return target_root


def build_incomplete_synthetic_if_workspace(target_root: Path) -> Path:
    """Build a minimal pre-M1 workspace missing M1-M4 deliverables while preserving Manip baseline."""
    target_root.mkdir(parents=True, exist_ok=True)
    runs_dst = target_root / "runs"
    runs_dst.mkdir(parents=True, exist_ok=True)
    for manip_art in ("episode_explorer.html", "episodes_catalog.json"):
        dst_m = runs_dst / manip_art
        if not dst_m.exists():
            dst_m.symlink_to(REAL_REPO_ROOT / "runs" / manip_art)

    skills_dst = target_root / "skills" / "geniesim"
    skills_dst.mkdir(parents=True, exist_ok=True)
    skills_src = REAL_REPO_ROOT / "skills" / "geniesim"
    for manip_md in CANONICAL_MANIP_MANIFEST_FILES:
        shutil.copy2(skills_src / manip_md, skills_dst / manip_md)
    manip_manifest = load_lint_skills_module().compute_manifest(skills_dst)
    (skills_dst / "manifest.json").write_text(
        json.dumps(manip_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    scripts_dst = target_root / "scripts"
    scripts_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REAL_REPO_ROOT / "scripts" / "lint_skills.py", scripts_dst / "lint_skills.py")
    shutil.copy2(REAL_REPO_ROOT / "scripts" / "render_episode_videos.py", scripts_dst / "render_episode_videos.py")

    # Symlink unmodified manip-only hexashell only if REAL_REPO_ROOT has not yet added IF_TASKS;
    # otherwise construct a manip-only hexashell copy so incomplete_mock_repo is deterministically pre-M1.
    hs_dst = target_root / "hexashell"
    hs_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REAL_REPO_ROOT / "hexashell" / "__init__.py", hs_dst / "__init__.py")
    for hs_item in (REAL_REPO_ROOT / "hexashell").iterdir():
        if hs_item.name in ("__init__.py", "__pycache__", "benches"):
            continue
        dst_p = hs_dst / hs_item.name
        if not dst_p.exists():
            dst_p.symlink_to(hs_item)
    benches_dst = hs_dst / "benches"
    benches_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REAL_REPO_ROOT / "hexashell" / "benches" / "__init__.py", benches_dst / "__init__.py")
    for b_item in (REAL_REPO_ROOT / "hexashell" / "benches").iterdir():
        if b_item.name in ("__init__.py", "__pycache__", "geniesim"):
            continue
        dst_b = benches_dst / b_item.name
        if not dst_b.exists():
            dst_b.symlink_to(b_item)
    for top_dir in ("prompts", "config"):
        src_td = REAL_REPO_ROOT / top_dir
        dst_td = target_root / top_dir
        if src_td.exists() and not dst_td.exists():
            dst_td.symlink_to(src_td)
    gs_src = REAL_REPO_ROOT / "hexashell" / "benches" / "geniesim"
    gs_dst = benches_dst / "geniesim"
    gs_dst.mkdir(parents=True, exist_ok=True)
    for fname in ("__init__.py", "host.py", "proxy.py", "rig.py", "server.py", "session.py"):
        shutil.copy2(gs_src / fname, gs_dst / fname)
    # Write a strictly manip-only protocol.py so incomplete_mock_repo remains incomplete even after M1 lands!
    manip_only_proto = (
        "from __future__ import annotations\n"
        "from typing import Any\n"
        "CAMERAS = ('head', 'left_wrist', 'right_wrist')\n"
        "CAMERA_TO_GENIESIM = {'head': 'head', 'left_wrist': 'hand_left', 'right_wrist': 'hand_right'}\n"
        "GENIESIM_TO_CAMERA = {v: k for k, v in CAMERA_TO_GENIESIM.items()}\n"
        "ARMS = ('left', 'right')\n"
        "DT_S = 1.0 / 30.0\n"
        "REPLIES = 60\n"
        "EPISODE_S = 5400.0\n"
        "TASKS: dict[str, dict[str, Any]] = {\n"
        "    'g2op_manip_place_block_into_box': {'sub_task': 'place_block_into_box', 'dataset': 'place_block_into_box', 'num_instances': 20, 'problems_step_out': (200, 200, 400), 'instructions_step_out': (400, 400), 'step_limit': 800},\n"
        "    'g2op_manip_bimanual_hold_pot': {'sub_task': 'hold_pot', 'dataset': 'hold_pot', 'num_instances': 20, 'problems_step_out': (900, 900), 'instructions_step_out': (900, 900), 'step_limit': 1800},\n"
        "    'g2op_manip_pour_workpiece': {'sub_task': 'pour_workpiece', 'dataset': 'pour_workpiece', 'num_instances': 20, 'problems_step_out': (900,), 'instructions_step_out': (900,), 'step_limit': 900},\n"
        "    'g2op_manip_scoop_popcorn': {'sub_task': 'scoop_popcorn', 'dataset': 'scoop_popcorn', 'num_instances': 20, 'problems_step_out': (900,), 'instructions_step_out': (900,), 'step_limit': 900},\n"
        "    'g2op_manip_open_door': {'sub_task': 'open_door', 'dataset': 'open_door', 'num_instances': 20, 'problems_step_out': (450,), 'instructions_step_out': (450,), 'step_limit': 450},\n"
        "    'g2op_manip_clean_the_desktop': {'sub_task': 'clean_the_desktop', 'dataset': 'clean_the_desktop', 'num_instances': 10, 'problems_step_out': (600, 600, 600, 600, 300), 'instructions_step_out': (600, 600, 600, 600, 300), 'step_limit': 2700},\n"
        "    'g2op_manip_stock_and_straighten_shelf': {'sub_task': 'stock_and_straighten_shelf', 'dataset': 'stock_and_straighten_shelf', 'num_instances': 10, 'problems_step_out': (300, 300, 600, 600, 300), 'instructions_step_out': (400, 600, 600), 'step_limit': 2100},\n"
        "    'g2op_manip_take_wrong_item_shelf': {'sub_task': 'take_wrong_item_shelf', 'dataset': 'take_wrong_item_shelf', 'num_instances': 20, 'problems_step_out': (300, 400), 'instructions_step_out': (300, 400), 'step_limit': 700},\n"
        "    'g2op_manip_sorting_packages': {'sub_task': 'sorting_packages', 'dataset': 'sorting_packages', 'num_instances': 10, 'problems_step_out': (600, 300, 900, 900, 900), 'instructions_step_out': (600, 900, 900, 900), 'step_limit': 3600},\n"
        "    'g2op_manip_sorting_packages_continuous': {'sub_task': 'sorting_packages_continuous', 'dataset': 'sorting_packages', 'num_instances': 10, 'problems_step_out': (1500, 1500, 1500, 1500), 'instructions_step_out': (600, 900, 900, 900) * 4, 'step_limit': 6000},\n"
        "}\n"
        "SUB_TO_TASK = {v['sub_task']: k for k, v in TASKS.items()}\n"
        "SPLIT_INSTANCES_20 = {'train': (0, 1, 2, 10, 11), 'val': (3, 4, 12, 13, 14), 'test': (5, 6, 7, 8, 9, 15, 16, 17, 18, 19)}\n"
        "SPLIT_INSTANCES_10 = {'train': (0, 1, 2), 'val': (3, 4), 'test': (5, 6, 7, 8, 9)}\n"
        "SPLIT_SEEDS = {'train': 100, 'val': 200, 'test': 1}\n"
        "def resolve_task(name: str):\n"
        "    if name in TASKS: return name, TASKS[name]\n"
        "    if name in SUB_TO_TASK: return SUB_TO_TASK[name], TASKS[SUB_TO_TASK[name]]\n"
        "    if f'g2op_manip_{name}' in TASKS: return f'g2op_manip_{name}', TASKS[f'g2op_manip_{name}']\n"
        "    raise ValueError(f'unknown task {name!r}')\n"
        "def allowed_instances(task: str, split: str):\n"
        "    if split not in ('train', 'val', 'test'): raise ValueError(f\"split must be 'train', 'val', or 'test', got {split!r}\")\n"
        "    _, meta = resolve_task(task)\n"
        "    return (SPLIT_INSTANCES_20 if meta['num_instances'] == 20 else SPLIT_INSTANCES_10)[split]\n"
        "def instance_split(task: str, instance_id: int) -> str:\n"
        "    for s in ('train', 'val', 'test'):\n"
        "        if int(instance_id) in allowed_instances(task, s): return s\n"
        "    raise ValueError(f'instance_id {instance_id} is out of range')\n"
        "def assert_split_allowed(split: str, task: str, instance_id: int, *, allow_val_in_train: bool = False) -> None:\n"
        "    allowed = set(allowed_instances(task, split))\n"
        "    if allow_val_in_train and split == 'train': allowed |= set(allowed_instances(task, 'val'))\n"
        "    if int(instance_id) not in allowed:\n"
        "        actual = instance_split(task, int(instance_id))\n"
        "        raise RuntimeError(f'SPLIT GUARD VIOLATION: {task} {instance_id} in {actual}')\n"
    )
    (gs_dst / "protocol.py").write_text(manip_only_proto, encoding="utf-8")
    return target_root
