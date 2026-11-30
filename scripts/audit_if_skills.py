#!/usr/bin/env python3
"""Independent observability, generalizability, and train-only provenance auditor for GenieSim IF skills.

Enforces 5 rule groups across ``skills/geniesim/``:
  1. Structural & manifest parity via ``lint_skills.py`` (<=45 lines, <=100 chars/line, exact
     ``# <sub_task>`` H1, exact 5 ``##`` sections, valid provenance citations in sections 2-5,
     zero code fences, clean single-LF UTF-8 round-trip, exact 21-file inventory, Manipulation
     baseline SHA-256 immutability, and ``manifest.json`` SHA-256 parity).
  2. Zero simulator-read positions, zero hardcoded 3D world ``(x, y, z)`` coordinate tuples
     (including line-wrapped, range, and mixed tuples), zero fixed world ``x/y/z`` coordinates,
     and zero fixed image pixel ``(u, v)`` coordinates, while permitting ``by=(dx, dy, dz)``,
     ``y >= 0`` / ``y < 0`` / ``x = 0``, relative offsets from live ``.center`` / ``.top`` /
     ``.on_z`` / ``.size`` / ``.grip_yaw``, dimension strings, and degree angles.
  3. Zero internal simulator or USD prim/asset names (``geniesim_2025_*``, ``benchmark_*``,
     ``/World/...``, ``*.usd*``, ``ml_body_*``, ``sft_*``, ``iros_*``, ``table_task_*``,
     ``llm_task``, ``saved_task``).
  4. Zero internal evaluator checker class names, checker config files, or raw ``StepOut`` tuples.
  5. Strict train-only provenance bounds (``1 <= N_demos <= 500``, ``1 <= N_eps <= max_train_eps``,
     ``0 <= K <= M``, zero ``untested`` / ``R\\d``, zero ``test`` split / ``held-out`` / ``seed=1``
     / test ``scene_instance_id`` mentions, plus optional ``--assert-no-test-runs``).

Usage:
    python scripts/audit_if_skills.py
    python scripts/audit_if_skills.py skills/geniesim --assert-no-test-runs
    python scripts/audit_if_skills.py skills/geniesim/pick_billiards_color.md --skip-manifest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hexashell.benches.geniesim import protocol as P
from scripts.lint_skills import (
    CITATION_RE,
    MAX_LINE_CHARS,
    MAX_LINES,
    compute_manifest,
    lint_file,
)

MANIP_BASELINE_SHA256: dict[str, str] = {
    "clean_the_desktop.md": "610ea44543ccf7190bd1b33d6471b36cd7042a14926d7c2116f7c684b49665e4",
    "clean_the_desktop_generalized.md": "610ea44543ccf7190bd1b33d6471b36cd7042a14926d7c2116f7c684b49665e4",
    "hold_pot.md": "4ddbcd051149d953a7855c11aaa8a9fc0e41e1f50d72c95b872f9518722e98b1",
    "open_door.md": "971ebf3036374eb30781d1374f6ad208bea467f5b3a08b15b5c45b3a95cd488e",
    "place_block_into_box.md": "f580fcf885e80285f53ba6a0d6b7944e6ec1b056304db691d6f3ed7dd4ca6f84",
    "pour_workpiece.md": "ad43a91c408c9d7cec995959b95ea6b5a22ade33947c2264a8c737131a87d487",
    "scoop_popcorn.md": "c8f5e4ce11d51f3f434882a3339da402badf5d573af8621047ab842aea9e40d9",
    "sorting_packages.md": "8dc7035bc80209524abbac03f64e4bfee9edc8a2b3040ed0fa262906aa6c9fb1",
    "sorting_packages_continuous.md": "f198ca6aaa05425f5514f9d8f82a4f5493e3c351809ed58f19a57b795ecba4bc",
    "stock_and_straighten_shelf.md": "5cf74511eeed73172a8ba2ba99032e639aa658ef4041f1b5c02c0def952874d5",
    "take_wrong_item_shelf.md": "d259e018be4ca3bb13f6ee9c18bcae10621720e7a91ca0efd4b2491646e9cd06",
}

IF_SUB_TASKS: tuple[str, ...] = tuple(P.TASKS[t]["sub_task"] for t in P.IF_TASKS)
IF_SKILL_FILES: frozenset[str] = frozenset(f"{sub}.md" for sub in IF_SUB_TASKS)
EXPECTED_21_FILES: frozenset[str] = frozenset(MANIP_BASELINE_SHA256) | IF_SKILL_FILES
MAX_DEMOS_PER_TASK = 500

# --- Rule Group 2: World (x, y, z) & Pixel (u, v) Coordinate Patterns ---
_FLOAT_TOK_PAT = r"(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
_STRICT_FLOAT_TOK_PAT = r"(?:\d+\.\d+|\.\d+|(?:\d+(?:\.\d+)?|\.\d+)[eE][+-]?\d+)"

NUM_ELEM_RE = re.compile(
    rf"^[~≈±+-]?{_FLOAT_TOK_PAT}(?:\s*(?:\.\.|-|–|to)\s*[~≈±+-]?{_FLOAT_TOK_PAT})?(?:\s*(?:m|cm|mm))?$"
)
EXACT_ZERO_RE = re.compile(r"^[+-]?(?:0(?:\.0+)?|\.0+)(?:[eE][+-]?\d+)?$")
INT_ANGLE_ELEM_RE = re.compile(r"^[+-]?\d+$")
SMALL_DELTA_RE = re.compile(rf"^[+-]?{_FLOAT_TOK_PAT}$")
BY_PREFIX_RE = re.compile(r"\bby\s*=\s*[~≈`]?\s*$")
ANGLE_PREFIX_RE = re.compile(
    r"\b`?(?:pitch|yaw|roll|angles?|rpy|pyr)`?\s*(?:in\s+|median\s*)?(?:=|:|~|≈)?\s*[~≈`]?\s*$",
    re.IGNORECASE,
)
ANGLE_SUFFIX_RE = re.compile(r"^`?\s*(?:deg(?:rees?)?\b|°)", re.IGNORECASE)
COORD_PREFIX_RE = re.compile(r"\b(?:tcp|center|xyz|pos|goal|point|at)\b[^,;()\[\]]*$", re.IGNORECASE)

AXIS_OP_COORD_RE = re.compile(
    r"(?<![A-Za-z0-9_.])"
    r"(?!(?:d|delta_|diff_|tol_|std_)[xyz]\b)"
    r"(?:(?:[A-Za-z0-9_]+_)?`?[+-]?[xyz]`?|`?c[xyz]`?)"
    r"\s*(?:=|==|~|≈|:|<=|>=|<|>|\bis\s*~?)\s*`?"
    rf"([~≈+-]?{_FLOAT_TOK_PAT}(?:\s*(?:\.\.|-|–|to)\s*[~≈+-]?{_FLOAT_TOK_PAT})?)"
)
DICT_AXIS_COORD_RE = re.compile(rf"['\"][xyz]['\"]\s*:\s*`?([~≈+-]?{_FLOAT_TOK_PAT})")
BACKTICK_AXIS_SPACE_NUM_RE = re.compile(
    rf"`[+-]?[xyz]`\s+`?([~≈+-]?{_FLOAT_TOK_PAT}(?:\s*(?:\.\.|-|–|to)\s*[~≈+-]?{_FLOAT_TOK_PAT})?)"
)
BARE_AXIS_SPACE_FLOAT_RE = re.compile(
    rf"(?<![A-Za-z0-9_.])([+-]?[xyz])\s+([~≈+-]?{_STRICT_FLOAT_TOK_PAT}(?:\s*(?:\.\.|-|–|to)\s*[~≈+-]?{_FLOAT_TOK_PAT})?)"
)
DIM_MULT_PREFIX_RE = re.compile(r"\d(?:\s*(?:m|cm|mm|px))?\s*$", re.IGNORECASE)

CAM_PIXEL_RE = re.compile(
    r"\b(?:head|left_wrist|right_wrist|hand_left|hand_right|wrist)\s*[(\[]\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?\s*[)\]]"
)
KW_PIXEL_RE = re.compile(
    r"\b(?:at|crop|box|points)\s*=\s*[(\[]\s*\d+(?:\.\d+)?(?:\s*,\s*\d+(?:\.\d+)?)+(?:\s*,)?\s*[)\]]"
)
TO_WORLD_PIXEL_RE = re.compile(
    r"\b(?:to_world|measure)\s*\([^)]*[(\[]\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?\s*[)\]]"
    r"|\b(?:to_world|measure)\s*\(\s*['\"][^'\"]+['\"]\s*,\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?"
)
TWO_INT_TUPLE_RE = re.compile(r"[(\[]\s*(\d{2,4}(?:\.\d+)?)\s*,\s*(\d{2,4}(?:\.\d+)?)\s*[)\]]")
FOUR_NUM_TUPLE_RE = re.compile(
    r"[(\[]\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?\s*[)\]]"
)
UV_AXIS_RE = re.compile(
    r"(?<![A-Za-z0-9_.])`?[uv]`?\s*(?:=|==|~|≈|<=|>=|<|>)\s*`?[~≈+-]?\d+"
    r"|(?<![A-Za-z0-9_.])`?u`?\s*:\s*`?\d+\s*,\s*`?v`?\s*:\s*`?\d+"
    r"|`[uv]`\s+`?[~≈+-]?\d+"
)

# --- Rule Group 3: Simulator / USD Internal Prim & File Identifiers ---
USD_PRIM_RE = re.compile(
    r"\bgeniesim_\d{4}_[A-Za-z0-9_]*\b"
    r"|\bbenchmark_[A-Za-z0-9_]+\b"
    r"|(?<![A-Za-z0-9_])/World(?:/[A-Za-z0-9_./-]*)?\b"
    r"|\b[A-Za-z0-9_.-]*\.usd(?:a|c|z)?\b"
    r"|\bml_body_[A-Za-z0-9_]*\b"
    r"|\bsft_[A-Za-z0-9_]+\b"
    r"|\biros_[A-Za-z0-9_]+\b"
    r"|\btable_task_\d+[A-Za-z0-9_]*\b"
    r"|\b(?:llm_task|saved_task)\b",
    re.IGNORECASE,
)

# --- Rule Group 4: Evaluator Checker Names, Files, & Raw StepOut Tuples ---
EVAL_CI_RE = re.compile(
    r"\b(?:"
    r"(?:PickUpOnGripper|RelativePositionChecker|InBBox|LiftUp|PushPull|"
    r"StepOut|step_out|ActionSetWaitAny|ActionSetWaitAll|ActionList)(?:_\d+)?|"
    r"problems\.json|instructions(?:_raw)?\.json|evaluate_ret[A-Za-z0-9_.]*|"
    r"step_scores|steps_list|weighted_step_scores|average_e2e"
    r")\b"
    r"|\b(?:checker|evaluator)\s+(?:threshold|tolerance|limit|window|score|bbox)s?\b",
    re.IGNORECASE,
)
QUOTED_CHECKER_RE = re.compile(
    r"[`'\"](?:Follow|Upright|Inside)(?:_\d+)?(?:\s*=\s*[\d.]+)?[`'\"]"
    r"|`(?:follow|upright|inside)(?:_\d+)?(?:\s*=\s*[\d.]+)?`"
)
INDEXED_OR_SCORED_CHECKER_RE = re.compile(
    r"\b(?:Follow|Upright|Inside)(?:_\d+|\s*=\s*[\d.]+)\b|\b\d+:(?:Follow|Upright|Inside)\b",
    re.IGNORECASE,
)
CHECKER_COLLOC_RE = re.compile(
    r"\b(?:Follow|Upright|Inside)\s+(?:stage|checker|check|checks|score|scores|pass|passes|passed|fails|failed|condition|timer|requires|tolerance|threshold)\b"
)
PASCAL_CHECKER_RE = re.compile(r"\b(Follow|Upright|Inside)\b")
MULTI_INT_STEPOUT_RE = re.compile(
    r"[(\[]\s*\d{3,4}(?:\s*,\s*\d{3,4}){2,}\s*[)\]]"
    r"|[(\[]\s*[1-9]\d?[05]0(?:\s*,\s*[1-9]\d?[05]0)+\s*[)\]]"
    r"|\b\d{3,4}\s*/\s*\d{3,4}(?:\s*/\s*\d{3,4})+\b"
)

# --- Rule Group 5: Train-Only Provenance & Non-Test Isolation ---
UNTESTED_OR_ROUND_RE = re.compile(
    r"\buntested\b|\([^)]*\bR\d+\b[^)]*\)",
    re.IGNORECASE,
)
TEST_MENTION_RE = re.compile(
    r"\btest\s*[-_]?\s*(?:split|set|episodes?|eps?|runs?|instances?|pass|seeds?|eval(?:uation)?)\b"
    r"|\b(?:split|HEXASHELL_GENIESIM_SPLIT)\s*(?:=|:)\s*['\"]?test['\"]?\b"
    r"|\bheld[-_\s]?out\b"
    r"|\bseed\s*(?:=|==|:|~|\bis\b)?\s*1\b"
    r"|(?:^|[\s`'\"])(?:[a-z_]+_)?i\d+_s1\b"
    r"|\b_s1\b",
    re.IGNORECASE,
)
DEMO_COUNT_RE = re.compile(r"(?:(\d+)\s+of\s+)?(\d+)\s+demos?\b", re.IGNORECASE)
EP_COUNT_RE = re.compile(r"(?:(\d+)\s+of\s+)?(\d+)\s+(?:eps?|episodes?|runs?)\b", re.IGNORECASE)
BARE_K_OF_M_RE = re.compile(
    r"\b(\d+)\s+of\s+(\d+)\b(?!\s+(?:demos?|eps?|episodes?|runs?|steps?|turns?|replies|frames?|stages?|items?|blocks?|balls?|objects?|arms?|views?|cameras?))",
    re.IGNORECASE,
)
INSTANCE_MENTION_RE = re.compile(
    r"\b(?:(?:scene_)?instances?(?:_id)?|iid)\s*(?:=|:|#)?\s*(\d+(?:\s*(?:,|\band\b)\s*\d+)*)\b"
    r"|\bi\s*=\s*(\d+)\b"
    r"|\bi(\d{1,2})\b"
    r"|\b[a-z_]+_i(\d+)_s\d+\b",
    re.IGNORECASE,
)


def is_exact_zero(num_str: str) -> bool:
    return bool(EXACT_ZERO_RE.match(num_str.strip()))


def _line_no(text: str, offset: int) -> int:
    return 1 + text[:offset].count("\n")


def _compact_snippet(snippet: str) -> str:
    return re.sub(r"\s+", " ", snippet.strip())


def _iter_balanced_groups(text: str) -> list[tuple[int, int, str]]:
    """Return `(start, end, inner)` for every balanced `(...)` or `[...]` span in `text`."""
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
                _, open_idx = stack.pop()
                spans.append((open_idx, idx + 1, text[open_idx + 1 : idx]))
    spans.sort(key=lambda item: item[0])
    return spans


def _split_top_level_commas(inner: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    in_quote: str | None = None
    idx = 0
    while idx < len(inner):
        ch = inner[idx]
        if in_quote is not None:
            cur.append(ch)
            if ch == "\\" and idx + 1 < len(inner):
                idx += 1
                cur.append(inner[idx])
            elif ch == in_quote:
                in_quote = None
            idx += 1
            continue
        if ch in ("'", '"'):
            in_quote = ch
            cur.append(ch)
        elif ch in ("(", "[", "{"):
            depth += 1
            cur.append(ch)
        elif ch in (")", "]", "}"):
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
        idx += 1
    parts.append("".join(cur))
    return parts


def _unwrap_scalar_parens(tok: str) -> str:
    s = tok.strip().strip("`").strip()
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        inner = s[1:-1].strip().strip("`").strip()
        depth = 0
        ok = True
        for ch in inner:
            if ch in ("(", "["):
                depth += 1
            elif ch in (")", "]"):
                depth -= 1
                if depth < 0:
                    ok = False
                    break
            elif ch == "," and depth == 0:
                ok = False
                break
        if ok and depth == 0:
            s = inner
        else:
            break
    return s


def _is_sentence_or_bullet_start(text: str, pos: int) -> bool:
    ls = text.rfind("\n", 0, pos) + 1
    before_on_line = text[ls:pos]
    if re.search(r"[.!?;:—(]\s*$", before_on_line):
        return True
    if re.fullmatch(r"\s*(?:[-*+>]|(?:\(\d+\)|\d+[.)]))\s+", before_on_line):
        return True
    if re.fullmatch(r"\s*", before_on_line):
        if ls == 0:
            return True
        prev_end = ls - 1
        prev_ls = text.rfind("\n", 0, prev_end) + 1
        prev_line = text[prev_ls:prev_end].strip()
        if not prev_line or prev_line.startswith("#") or re.search(r"[.!?;:]\s*$", prev_line):
            return True
    return False


def _is_allowed_angle_triple(text: str, start: int, end: int, parts: list[str]) -> bool:
    prefix = text[max(0, start - 40) : start]
    suffix = text[end : min(len(text), end + 20)]
    if COORD_PREFIX_RE.search(prefix):
        return False
    if not (ANGLE_PREFIX_RE.search(prefix) or ANGLE_SUFFIX_RE.search(suffix)):
        return False
    for p in parts:
        if not INT_ANGLE_ELEM_RE.match(p):
            return False
        val = int(p)
        if not (-180 <= val <= 360):
            return False
    return True


def _is_allowed_by_delta(text: str, start: int, parts: list[str]) -> bool:
    prefix = text[max(0, start - 24) : start]
    if not BY_PREFIX_RE.search(prefix):
        return False
    for p in parts:
        if NUM_ELEM_RE.match(p):
            if not SMALL_DELTA_RE.match(p):
                return False
            if abs(float(p)) > 0.50:
                return False
    return True


def count_recorded_if_train_episodes(runs_root: Path | None) -> dict[str, int]:
    """Count recorded non-test ``split == 'train'`` episodes per canonical IF task under ``runs_root``."""
    counts: dict[str, int] = {t: 0 for t in P.IF_TASKS}
    if runs_root is None or not runs_root.is_dir():
        return counts
    for run_dir in sorted(runs_root.glob("geniesim_if_*")):
        if not run_dir.is_dir():
            continue
        lname = run_dir.name.lower()
        if "test" in lname or lname in ("geniesim_if_demo_keyframes", "geniesim_if_demo_videos"):
            continue
        for ep_dir in sorted(run_dir.iterdir()):
            res_path = ep_dir / "result.json"
            if not (ep_dir.is_dir() and res_path.is_file()):
                continue
            try:
                res = json.loads(res_path.read_text(encoding="utf-8"))
                raw_task = str(res.get("task") or res.get("sub_task_name") or "")
                canon_task, meta = P.resolve_task(raw_task)
            except Exception:  # noqa: BLE001
                continue
            if meta.get("category") != "if":
                continue
            iid = res.get("scene_instance_id")
            seed = res.get("seed")
            split = str(res.get("split") or "")
            if isinstance(iid, bool) or iid is None or isinstance(seed, bool):
                continue
            if split != "train" or seed == 1:
                continue
            try:
                if P.instance_split(canon_task, int(iid)) != "train":
                    continue
            except Exception:  # noqa: BLE001
                continue
            counts[canon_task] = counts.get(canon_task, 0) + 1
    return counts


def find_if_test_runs(runs_root: Path | None) -> list[str]:
    """Return paths (as strings) of any GenieSim IF test-split run directories or episodes under ``runs_root``."""
    found: list[str] = []
    if runs_root is None or not runs_root.is_dir():
        return found
    for run_dir in sorted(runs_root.iterdir()):
        if not run_dir.is_dir():
            continue
        lname = run_dir.name.lower()
        # Skip prior Manipulation runs and demo staging folders
        if lname.startswith("geniesim_phase") or lname in (
            "geniesim_demo_keyframes",
            "geniesim_if_demo_keyframes",
            "geniesim_if_demo_videos",
        ):
            continue
        is_if_dir = lname.startswith("geniesim_if_")
        if is_if_dir and "test" in lname:
            found.append(str(run_dir))
            continue
        for ep_dir in sorted(run_dir.iterdir()):
            if not ep_dir.is_dir():
                continue
            ep_name = ep_dir.name
            if is_if_dir and ("_s1-" in ep_name or ep_name.endswith("_s1")):
                found.append(str(ep_dir))
                continue
            for sub in IF_SUB_TASKS:
                if ep_name.startswith(f"{sub}_") and ("_s1-" in ep_name or ep_name.endswith("_s1")):
                    found.append(str(ep_dir))
                    break
            else:
                res_path = ep_dir / "result.json"
                if not res_path.is_file():
                    continue
                try:
                    res = json.loads(res_path.read_text(encoding="utf-8"))
                    raw_task = str(res.get("task") or res.get("sub_task_name") or "")
                    canon_task, meta = P.resolve_task(raw_task)
                except Exception:  # noqa: BLE001
                    continue
                if meta.get("category") != "if":
                    continue
                split = str(res.get("split") or "")
                seed = res.get("seed")
                iid = res.get("scene_instance_id")
                is_test_iid = False
                if isinstance(iid, int) and not isinstance(iid, bool):
                    try:
                        is_test_iid = P.instance_split(canon_task, iid) == "test"
                    except Exception:  # noqa: BLE001
                        is_test_iid = False
                if split == "test" or seed == 1 or is_test_iid:
                    found.append(str(ep_dir))
    return sorted(set(found))


def audit_skill_file(
    path: Path,
    *,
    expected_stem: str | None = None,
    enforce_if_provenance: bool | None = None,
    recorded_train_eps: dict[str, int] | None = None,
    max_lines: int = MAX_LINES,
    max_chars: int = MAX_LINE_CHARS,
) -> list[str]:
    """Audit a single skill file across Rule Groups 1-5 and return a list of violation strings."""
    errors: list[str] = []
    name = path.name
    stem = expected_stem if expected_stem is not None else path.stem
    if enforce_if_provenance is None:
        enforce_if_provenance = stem in IF_SUB_TASKS

    try:
        raw_bytes = path.read_bytes()
        text = raw_bytes.decode("utf-8")
    except Exception as exc:  # noqa: BLE001
        return [f"{name}:1: [R1-encoding] cannot read UTF-8 file: {exc}"]

    # --- Rule Group 1: Structural & Round-Trip Checks ---
    if "\r" in text:
        errors.append(f"{name}:1: [R1-roundtrip] CRLF ('\\r') line endings are forbidden")
    if raw_bytes != (text.strip() + "\n").encode("utf-8"):
        errors.append(
            f"{name}:1: [R1-roundtrip] file must equal text.strip() + '\\n' for clean session.skill() round-trip"
        )

    for lerr in lint_file(path, max_lines=max_lines, max_chars=max_chars):
        errors.append(f"[R1-lint] {lerr}")

    lines = text.splitlines()
    if lines and lines[0].strip() != f"# {stem}":
        errors.append(f"{name}:1: [R1-h1] H1 title {lines[0].strip()!r} must exactly equal '# {stem}'")

    # --- Rule Group 2: World (x, y, z) & Pixel (u, v) Coordinates ---
    for g_start, g_end, inner in _iter_balanced_groups(text):
        raw_parts = _split_top_level_commas(inner)
        if len(raw_parts) == 4 and not raw_parts[3].strip().strip("`").strip():
            raw_parts = raw_parts[:3]
        if len(raw_parts) == 3:
            parts = [_unwrap_scalar_parens(p) for p in raw_parts]
            num_flags = [bool(NUM_ELEM_RE.match(p)) for p in parts]
            if any(num_flags):
                if all(is_exact_zero(p) for p, is_num in zip(parts, num_flags) if is_num):
                    continue
                if _is_allowed_by_delta(text, g_start, parts):
                    continue
                if _is_allowed_angle_triple(text, g_start, g_end, parts):
                    continue
                ln = _line_no(text, g_start)
                errors.append(
                    f"{name}:{ln}: [R2-tuple3] hardcoded 3-element coordinate/numeric tuple {_compact_snippet(text[g_start:g_end])!r}"
                )

    for m in AXIS_OP_COORD_RE.finditer(text):
        num_part = m.group(1)
        if is_exact_zero(num_part):
            continue
        ln = _line_no(text, m.start())
        errors.append(
            f"{name}:{ln}: [R2-axis] hardcoded world axis coordinate {_compact_snippet(m.group(0))!r}"
        )

    for m in DICT_AXIS_COORD_RE.finditer(text):
        num_part = m.group(1)
        if is_exact_zero(num_part):
            continue
        ln = _line_no(text, m.start())
        errors.append(
            f"{name}:{ln}: [R2-axis] hardcoded dict axis coordinate {_compact_snippet(m.group(0))!r}"
        )

    for m in BACKTICK_AXIS_SPACE_NUM_RE.finditer(text):
        num_part = m.group(1)
        if is_exact_zero(num_part):
            continue
        ln = _line_no(text, m.start())
        errors.append(
            f"{name}:{ln}: [R2-axis] hardcoded backticked axis coordinate {_compact_snippet(m.group(0))!r}"
        )

    for m in BARE_AXIS_SPACE_FLOAT_RE.finditer(text):
        axis_tok = m.group(1)
        num_part = m.group(2)
        prefix = text[max(0, m.start() - 16) : m.start()]
        if axis_tok == "x" and DIM_MULT_PREFIX_RE.search(prefix):
            continue
        if is_exact_zero(num_part):
            continue
        ln = _line_no(text, m.start())
        errors.append(
            f"{name}:{ln}: [R2-axis] hardcoded bare axis coordinate {_compact_snippet(m.group(0))!r}"
        )

    for m in CAM_PIXEL_RE.finditer(text):
        ln = _line_no(text, m.start())
        errors.append(f"{name}:{ln}: [R2-cam-px] hardcoded camera pixel coordinate {_compact_snippet(m.group(0))!r}")

    for m in KW_PIXEL_RE.finditer(text):
        ln = _line_no(text, m.start())
        errors.append(f"{name}:{ln}: [R2-kw-px] hardcoded pixel/box argument {_compact_snippet(m.group(0))!r}")

    for m in TO_WORLD_PIXEL_RE.finditer(text):
        ln = _line_no(text, m.start())
        errors.append(
            f"{name}:{ln}: [R2-toworld-px] hardcoded pixel tuple in to_world/measure {_compact_snippet(m.group(0))!r}"
        )

    for m in TWO_INT_TUPLE_RE.finditer(text):
        g1, g2 = m.group(1), m.group(2)
        prefix = text[max(0, m.start() - 32) : m.start()]
        suffix = text[m.end() : min(len(text), m.end() + 16)]
        if (
            "." not in g1
            and "." not in g2
            and (ANGLE_PREFIX_RE.search(prefix) or ANGLE_SUFFIX_RE.search(suffix))
            and int(g1) <= 180
            and int(g2) <= 180
        ):
            continue
        ln = _line_no(text, m.start())
        errors.append(f"{name}:{ln}: [R2-px-tuple] hardcoded 2D integer tuple {_compact_snippet(m.group(0))!r}")

    for m in FOUR_NUM_TUPLE_RE.finditer(text):
        ln = _line_no(text, m.start())
        errors.append(f"{name}:{ln}: [R2-box4] hardcoded 4-number crop/box tuple {_compact_snippet(m.group(0))!r}")

    for m in UV_AXIS_RE.finditer(text):
        ln = _line_no(text, m.start())
        errors.append(f"{name}:{ln}: [R2-uv] hardcoded pixel u/v coordinate {_compact_snippet(m.group(0))!r}")

    # --- Rule Group 3: Simulator / USD Internal Prim Names ---
    for m in USD_PRIM_RE.finditer(text):
        ln = _line_no(text, m.start())
        errors.append(f"{name}:{ln}: [R3-usd] forbidden simulator/USD identifier {_compact_snippet(m.group(0))!r}")

    # --- Rule Group 4: Evaluator Checker Names, Files & StepOut Tuples ---
    for m in EVAL_CI_RE.finditer(text):
        ln = _line_no(text, m.start())
        errors.append(f"{name}:{ln}: [R4-eval] forbidden evaluator/checker token {_compact_snippet(m.group(0))!r}")

    for m in QUOTED_CHECKER_RE.finditer(text):
        ln = _line_no(text, m.start())
        errors.append(
            f"{name}:{ln}: [R4-quoted-checker] forbidden quoted/backticked checker name {_compact_snippet(m.group(0))!r}"
        )

    for m in INDEXED_OR_SCORED_CHECKER_RE.finditer(text):
        ln = _line_no(text, m.start())
        errors.append(
            f"{name}:{ln}: [R4-scored-checker] forbidden indexed/scored checker token {_compact_snippet(m.group(0))!r}"
        )

    for m in CHECKER_COLLOC_RE.finditer(text):
        ln = _line_no(text, m.start())
        errors.append(
            f"{name}:{ln}: [R4-checker-colloc] forbidden checker collocation {_compact_snippet(m.group(0))!r}"
        )

    for m in PASCAL_CHECKER_RE.finditer(text):
        if _is_sentence_or_bullet_start(text, m.start()):
            continue
        ln = _line_no(text, m.start())
        errors.append(
            f"{name}:{ln}: [R4-pascal-checker] forbidden mid-sentence PascalCase checker token {m.group(0)!r}"
        )

    for m in MULTI_INT_STEPOUT_RE.finditer(text):
        ln = _line_no(text, m.start())
        errors.append(
            f"{name}:{ln}: [R4-stepout-tuple] forbidden raw multi-stage step tuple {_compact_snippet(m.group(0))!r}"
        )

    # --- Rule Group 5: Train-Only Provenance & Non-Test Isolation ---
    for m in TEST_MENTION_RE.finditer(text):
        ln = _line_no(text, m.start())
        errors.append(
            f"{name}:{ln}: [R5-test-leak] forbidden test-split/held-out/seed=1 reference {_compact_snippet(m.group(0))!r}"
        )

    if enforce_if_provenance:
        canon_task = f"g2op_if_{stem}"
        train_split_len = len(P.TASKS[canon_task]["splits"]["train"]) if canon_task in P.TASKS else 12
        max_train_eps = train_split_len
        if recorded_train_eps is not None and canon_task in recorded_train_eps:
            max_train_eps = min(train_split_len, recorded_train_eps[canon_task])

        for m in UNTESTED_OR_ROUND_RE.finditer(text):
            ln = _line_no(text, m.start())
            errors.append(
                f"{name}:{ln}: [R5-untested] forbidden '(untested)' or round citation {_compact_snippet(m.group(0))!r}"
            )

        for m in DEMO_COUNT_RE.finditer(text):
            k_str, n_str = m.group(1), m.group(2)
            n_val = int(n_str)
            ln = _line_no(text, m.start())
            if not (1 <= n_val <= MAX_DEMOS_PER_TASK):
                errors.append(
                    f"{name}:{ln}: [R5-demos-bound] demo citation {m.group(0)!r} out of range 1..{MAX_DEMOS_PER_TASK}"
                )
            if k_str is not None and not (0 <= int(k_str) <= n_val):
                errors.append(f"{name}:{ln}: [R5-k-of-m] invalid ratio {m.group(0)!r}")

        for m in EP_COUNT_RE.finditer(text):
            k_str, n_str = m.group(1), m.group(2)
            n_val = int(n_str)
            ln = _line_no(text, m.start())
            if not (1 <= n_val <= max_train_eps):
                errors.append(
                    f"{name}:{ln}: [R5-eps-bound] episode citation {m.group(0)!r} exceeds train bound 1..{max_train_eps}"
                )
            if k_str is not None and not (0 <= int(k_str) <= n_val):
                errors.append(f"{name}:{ln}: [R5-k-of-m] invalid ratio {m.group(0)!r}")

        for m_cit in CITATION_RE.finditer(text):
            for m_km in BARE_K_OF_M_RE.finditer(m_cit.group(0)):
                k_val, m_val = int(m_km.group(1)), int(m_km.group(2))
                if m_val < 1 or not (0 <= k_val <= m_val):
                    ln = _line_no(text, m_cit.start())
                    errors.append(f"{name}:{ln}: [R5-k-of-m] invalid citation ratio {m_km.group(0)!r}")

        if canon_task in P.TASKS:
            test_iids = set(P.allowed_instances(canon_task, "test"))
            train_iids = set(P.allowed_instances(canon_task, "train"))
            for m in INSTANCE_MENTION_RE.finditer(text):
                if m.group(1):
                    cand_iids = [int(x) for x in re.findall(r"\d+", m.group(1))]
                else:
                    cand_iids = [int(m.group(2) or m.group(3) or m.group(4))]
                ln = _line_no(text, m.start())
                for iid in cand_iids:
                    if iid in test_iids or iid not in train_iids:
                        errors.append(
                            f"{name}:{ln}: [R5-test-iid] non-train instance reference {_compact_snippet(m.group(0))!r}"
                        )
                        break

    return errors


def audit_skills_dir(
    skills_dir: Path,
    *,
    runs_root: Path | None = None,
    skip_manifest: bool = False,
    assert_no_test_runs: bool = False,
    max_lines: int = MAX_LINES,
    max_chars: int = MAX_LINE_CHARS,
) -> list[str]:
    """Audit ``skills/geniesim`` directory (21-file inventory, Manipulation immutability, manifest, and all 10 IF skills)."""
    errors: list[str] = []
    if not skills_dir.is_dir():
        return [f"{skills_dir}: [R1-dir] skills directory does not exist"]

    md_files = [p for p in sorted(skills_dir.glob("*.md")) if p.name.lower() != "readme.md"]
    actual_names = {p.name for p in md_files}

    missing = sorted(EXPECTED_21_FILES - actual_names)
    extra = sorted(actual_names - EXPECTED_21_FILES)
    if missing:
        errors.append(f"{skills_dir}: [R1-inventory] missing expected skill files: {missing}")
    if extra:
        errors.append(f"{skills_dir}: [R1-inventory] unexpected extra skill files: {extra}")

    # Lint all .md files and verify Manipulation baseline SHA-256 immutability
    for md in md_files:
        try:
            lint_errs = lint_file(md, max_lines=max_lines, max_chars=max_chars)
        except UnicodeDecodeError as exc:
            lint_errs = []
            if md.name not in IF_SKILL_FILES:
                errors.append(f"{md.name}:1: [R1-encoding] cannot read UTF-8 file: {exc}")
        for lerr in lint_errs:
            if md.name not in IF_SKILL_FILES:
                errors.append(f"[R1-lint] {lerr}")
        if md.name in MANIP_BASELINE_SHA256:
            actual_sha = hashlib.sha256(md.read_bytes()).hexdigest()
            expected_sha = MANIP_BASELINE_SHA256[md.name]
            if actual_sha != expected_sha:
                errors.append(
                    f"{md.name}: [R1-manip-immutable] Manipulation skill modified "
                    f"(expected {expected_sha[:12]}, got {actual_sha[:12]})"
                )

    if not skip_manifest:
        manifest_path = skills_dir / "manifest.json"
        if not manifest_path.is_file():
            errors.append(f"{manifest_path}: [R1-manifest] manifest.json does not exist")
        else:
            try:
                manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
                expected_files = manifest_data.get("files") or {}
            except Exception as exc:  # noqa: BLE001
                expected_files = {}
                errors.append(f"{manifest_path}: [R1-manifest] invalid JSON: {exc}")
            computed_files = compute_manifest(skills_dir)["files"]
            if expected_files != computed_files:
                errors.append(
                    f"{manifest_path}: [R1-manifest] SHA-256 mismatch between manifest.json "
                    f"({len(expected_files)} entries) and disk ({len(computed_files)} entries)"
                )

    # Verify generalized exemplar stays clean
    for exemplar_name in ("clean_the_desktop.md", "clean_the_desktop_generalized.md"):
        ex_path = skills_dir / exemplar_name
        if ex_path.is_file():
            errors.extend(
                audit_skill_file(
                    ex_path,
                    expected_stem="clean_the_desktop",
                    enforce_if_provenance=False,
                    max_lines=max_lines,
                    max_chars=max_chars,
                )
            )

    recorded_train_eps = (
        count_recorded_if_train_episodes(runs_root)
        if (runs_root is not None and runs_root.is_dir())
        else None
    )
    for sub in IF_SUB_TASKS:
        if_path = skills_dir / f"{sub}.md"
        if if_path.is_file():
            errors.extend(
                audit_skill_file(
                    if_path,
                    expected_stem=sub,
                    enforce_if_provenance=True,
                    recorded_train_eps=recorded_train_eps,
                    max_lines=max_lines,
                    max_chars=max_chars,
                )
            )

    if assert_no_test_runs:
        test_runs = find_if_test_runs(runs_root)
        if test_runs:
            errors.append(
                f"{runs_root}: [R5-no-test-runs] found pre-freeze IF test run artifacts: {test_runs}"
            )

    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Audit GenieSim Instruction Following skills for observability, generalizability, and provenance."
    )
    ap.add_argument(
        "target",
        nargs="?",
        default=str(ROOT / "skills" / "geniesim"),
        help="Skill directory or single skill file to audit (default: skills/geniesim)",
    )
    ap.add_argument(
        "--runs-root",
        default=str(ROOT / "runs"),
        help="Runs root for train episode provenance bounds (pass '' to disable recorded run cap)",
    )
    ap.add_argument("--skip-manifest", action="store_true", help="Skip manifest.json check")
    ap.add_argument(
        "--assert-no-test-runs",
        action="store_true",
        help="Fail if any GenieSim IF test-split run directory or episode exists under --runs-root",
    )
    ap.add_argument("--max-lines", type=int, default=MAX_LINES)
    ap.add_argument("--max-chars", type=int, default=MAX_LINE_CHARS)
    args = ap.parse_args(argv)

    target = Path(args.target)
    runs_root = Path(args.runs_root) if args.runs_root else None

    if target.is_file():
        recorded = (
            count_recorded_if_train_episodes(runs_root)
            if (runs_root is not None and runs_root.is_dir())
            else None
        )
        expected_stem = (
            "clean_the_desktop"
            if target.name in ("clean_the_desktop_generalized.md", "clean_the_desktop_v1_backup.bak")
            else target.stem
        )
        errors = audit_skill_file(
            target,
            expected_stem=expected_stem,
            recorded_train_eps=recorded,
            max_lines=args.max_lines,
            max_chars=args.max_chars,
        )
        if args.assert_no_test_runs:
            test_runs = find_if_test_runs(runs_root)
            if test_runs:
                errors.append(
                    f"{runs_root}: [R5-no-test-runs] found pre-freeze IF test run artifacts: {test_runs}"
                )
        checked_desc = f"1 skill file ({target})"
    else:
        errors = audit_skills_dir(
            target,
            runs_root=runs_root,
            skip_manifest=args.skip_manifest,
            assert_no_test_runs=args.assert_no_test_runs,
            max_lines=args.max_lines,
            max_chars=args.max_chars,
        )
        checked_desc = f"skills directory {target} (21 total files, 10 IF skills)"

    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1

    print(f"OK: audited {checked_desc} with 0 observability/leakage errors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
