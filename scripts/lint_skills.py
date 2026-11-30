#!/usr/bin/env python3
"""Structural, provenance, and SHA-256 manifest linter for HexaShell skill markdown files.

Usage:
    python scripts/lint_skills.py skills/geniesim --write-manifest
    python scripts/lint_skills.py skills/geniesim --check-manifest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

REQUIRED_SECTIONS = [
    "## Judging",
    "## Flow",
    "## Verified parameters",
    "## Common failures and fixes",
    "## Typical step costs",
]

MAX_LINES = 45
MAX_LINE_CHARS = 100
CITATION_RE = re.compile(r"\((?:\d+\s+(?:eps?|runs?|demos?|of\s+\d+)|untested|R\d)[^)]*\)")
FORBIDDEN_TOKEN_RE = re.compile(r"\bgeniesim_2025_[a-zA-Z0-9_]+\b|\bbenchmark_[a-zA-Z0-9_]{6,}\b")


def lint_file(path: Path, *, max_lines: int = MAX_LINES, max_chars: int = MAX_LINE_CHARS) -> list[str]:
    errors: list[str] = []
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()

    if len(lines) > max_lines:
        errors.append(f"{path.name}: {len(lines)} lines exceeds maximum {max_lines}")

    for idx, line in enumerate(lines, start=1):
        if len(line) > max_chars:
            errors.append(f"{path.name}:{idx}: line length {len(line)} exceeds {max_chars} chars")
        if line.strip().startswith("```"):
            errors.append(f"{path.name}:{idx}: fenced code blocks (```) are forbidden in skills")
        m_forbid = FORBIDDEN_TOKEN_RE.search(line)
        if m_forbid:
            errors.append(f"{path.name}:{idx}: forbidden simulator internal prim ID {m_forbid.group(0)!r}")

    if not lines or not lines[0].startswith("# "):
        errors.append(f"{path.name}:1: must start with '# <task_name>' title")

    headings = [line.strip() for line in lines if line.startswith("## ")]
    if headings != REQUIRED_SECTIONS:
        errors.append(
            f"{path.name}: headings {headings} do not match required {REQUIRED_SECTIONS}"
        )

    # Check provenance tags in Flow, Verified parameters, Common failures and fixes, Typical step costs
    current_sec = None
    sec_text: dict[str, list[str]] = {}
    for line in lines:
        if line.startswith("## "):
            current_sec = line.strip()
            sec_text[current_sec] = []
        elif current_sec is not None:
            sec_text[current_sec].append(line)

    for sec in ("## Flow", "## Verified parameters", "## Common failures and fixes", "## Typical step costs"):
        body = "\n".join(sec_text.get(sec, [])).strip()
        if not body:
            errors.append(f"{path.name}: section {sec!r} is empty")
            continue
        if not CITATION_RE.search(body):
            errors.append(
                f"{path.name}: section {sec!r} must include at least one provenance citation "
                "like '(N eps)', '(N demos)', or '(untested)'"
            )

    return errors


def compute_manifest(folder: Path) -> dict:
    files = {}
    for md in sorted(folder.glob("*.md")):
        if md.name.lower() == "readme.md":
            continue
        files[md.name] = hashlib.sha256(md.read_bytes()).hexdigest()
    return {"files": files}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Lint HexaShell skill markdown files and manage manifest.json.")
    ap.add_argument("target", help="Skill directory or markdown file to lint (e.g. skills/geniesim)")
    ap.add_argument("--max-lines", type=int, default=MAX_LINES)
    ap.add_argument("--max-chars", type=int, default=MAX_LINE_CHARS)
    ap.add_argument("--write-manifest", action="store_true", help="Write/update manifest.json in target directory")
    ap.add_argument("--check-manifest", action="store_true", help="Verify manifest.json matches all .md files")
    args = ap.parse_args(argv)

    target = Path(args.target)
    if target.is_file():
        md_files = [target]
        folder = target.parent
    else:
        folder = target
        md_files = [p for p in sorted(folder.glob("*.md")) if p.name.lower() != "readme.md"]

    all_errors: list[str] = []
    for md in md_files:
        all_errors.extend(lint_file(md, max_lines=args.max_lines, max_chars=args.max_chars))

    if args.write_manifest and folder.is_dir():
        manifest = compute_manifest(folder)
        manifest_path = folder / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote {manifest_path} ({len(manifest['files'])} skill files)")

    if args.check_manifest and folder.is_dir():
        manifest_path = folder / "manifest.json"
        if not manifest_path.exists():
            all_errors.append(f"{manifest_path}: manifest.json does not exist")
        else:
            expected = json.loads(manifest_path.read_text(encoding="utf-8")).get("files") or {}
            actual = compute_manifest(folder)["files"]
            if expected != actual:
                all_errors.append(f"{manifest_path}: SHA-256 mismatch between manifest and disk files")

    if all_errors:
        for err in all_errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1

    print(f"OK: linted {len(md_files)} skill file(s) in {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
