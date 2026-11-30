#!/usr/bin/env python3
"""Materialize and verify all GenieSimAssets Git LFS files for g2op_if_* without reading scene poses."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

DEFAULT_GENIE_ROOT = Path("/mnt/disks/agibot/src/genie_sim/source/geniesim_benchmark/src/geniesim_benchmark")
DEFAULT_ASSETS_ROOT = Path("/mnt/disks/agibot/assets/GenieSimAssets")
LFS_HEADER = b"version https://git-lfs.github.com/spec/v1"
USDC_HEADER = b"PXR-USDC"
ASSET_REF_RE = re.compile(r"@([^\s@\x00\"'<>]+)@")


def is_lfs_stub(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size > 1024:
            return False
        with path.open("rb") as f:
            return f.read(64).startswith(LFS_HEADER)
    except OSError:
        return False


def discover_if_asset_globs(genie_root: Path, assets_root: Path) -> tuple[list[str], set[Path]]:
    assets_root = assets_root.resolve()
    if_yamls = sorted((genie_root / "config").glob("g2op_if_*.yaml"))
    if len(if_yamls) != 10:
        raise RuntimeError(f"Expected 10 g2op_if_*.yaml configs under {genie_root / 'config'}, found {len(if_yamls)}")

    task_names: set[str] = set()
    sub_tasks: set[str] = set()
    for ypath in if_yamls:
        cfg = yaml.safe_load(ypath.read_text(encoding="utf-8")) or {}
        bm = cfg.get("benchmark") or {}
        if bm.get("task_name"):
            task_names.add(str(bm["task_name"]))
        if bm.get("sub_task_name"):
            sub_tasks.add(str(bm["sub_task_name"]))

    usda_queue: list[Path] = []
    dirs_to_pull: set[str] = {"robot/**", "scenes/**", "interaction/**", "real2sim/**"}

    for tn in sorted(task_names):
        jf = genie_root / "benchmark/config/eval_tasks" / f"{tn}.json"
        if jf.is_file():
            data = json.loads(jf.read_text(encoding="utf-8"))
            scene = data.get("scene") or {}
            if scene.get("scene_info_dir"):
                rel_dir = str(scene["scene_info_dir"]).lstrip("/").rstrip("/")
                if rel_dir:
                    dirs_to_pull.add(f"{rel_dir}/**")
                    dpath = assets_root / rel_dir
                    if dpath.is_dir():
                        usda_queue.extend(sorted(dpath.rglob("*.usda")))
            if scene.get("scene_usd"):
                rel_usd = str(scene["scene_usd"]).lstrip("/")
                p = assets_root / rel_usd
                if p.is_file():
                    usda_queue.append(p)
                parent_rel = str(Path(rel_usd).parent).strip(".")
                if parent_rel:
                    dirs_to_pull.add(f"{parent_rel}/**")

    for st in sorted(sub_tasks):
        st_dir = genie_root / "benchmark/config/llm_task" / st
        if st_dir.is_dir():
            usda_queue.extend(sorted(st_dir.rglob("*.usda")))

    visited: set[Path] = set()
    direct_files: set[Path] = set()
    while usda_queue:
        cur = usda_queue.pop()
        if cur in visited or not cur.is_file():
            continue
        visited.add(cur)
        try:
            with cur.open("rb") as f:
                head = f.read(16)
            if head.startswith(USDC_HEADER) or b"\x00" in head:
                continue
            txt = cur.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for ref_raw in ASSET_REF_RE.findall(txt):
            ref = ref_raw.strip()
            if "\x00" in ref:
                continue
            if ref.startswith("/geniesim_assets/"):
                target = (assets_root / ref[len("/geniesim_assets/") :].lstrip("/")).resolve()
            elif ref.startswith("."):
                target = (cur.parent / ref).resolve()
            else:
                continue
            if str(target).startswith(str(assets_root)):
                if target.is_file():
                    direct_files.add(target)
                rel_parts = target.relative_to(assets_root).parts
                if len(rel_parts) >= 3 and rel_parts[0] in ("objects", "background"):
                    dirs_to_pull.add("/".join(rel_parts[: min(len(rel_parts) - 1, 4)]) + "/**")
                elif len(rel_parts) >= 2:
                    dirs_to_pull.add("/".join(rel_parts[:-1]) + "/**")
                if target.suffix == ".usda" and target.is_file() and target not in visited:
                    usda_queue.append(target)

    return sorted(dirs_to_pull), direct_files


def count_stubs(assets_root: Path, globs: list[str], direct_files: set[Path]) -> tuple[int, list[Path]]:
    assets_root = assets_root.resolve()
    files: set[Path] = set(direct_files)
    for pat in globs:
        base = assets_root / (pat[:-3] if pat.endswith("/**") else pat)
        if base.is_dir():
            files.update(f for f in base.rglob("*") if f.is_file())
        elif base.is_file():
            files.add(base)
    stubs = sorted(f for f in files if is_lfs_stub(f))
    return len(files), stubs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pull and verify Git LFS 3D assets for GenieSim g2op_if_* tasks.")
    ap.add_argument("--genie-root", type=Path, default=DEFAULT_GENIE_ROOT)
    ap.add_argument("--assets-root", type=Path, default=DEFAULT_ASSETS_ROOT)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args(argv)

    globs, direct_files = discover_if_asset_globs(args.genie_root, args.assets_root)
    total_before, stubs_before = count_stubs(args.assets_root, globs, direct_files)
    print(f"[pull_if_assets] globs={len(globs)} files={total_before} stubs_before={len(stubs_before)}", flush=True)

    if not args.verify_only and stubs_before:
        for i in range(0, len(globs), 20):
            batch = globs[i : i + 20]
            inc = ",".join(batch)
            print(f"[pull_if_assets] git lfs pull batch {i // 20 + 1}/{(len(globs) + 19) // 20}", flush=True)
            subprocess.run(["git", "lfs", "pull", f"--include={inc}"], cwd=args.assets_root, check=True)

    total_after, stubs_after = count_stubs(args.assets_root, globs, direct_files)
    print(f"[pull_if_assets] VERIFY files={total_after} stub_count={len(stubs_after)}", flush=True)
    if stubs_after:
        for s in stubs_after[:20]:
            print(f"  STUB REMAINING: {s}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
