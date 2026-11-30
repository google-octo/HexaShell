#!/usr/bin/env python3
"""Programmatic metric and cryptographic reconciler for hexashell_geniesim_if_report.md.

Dynamically recomputes ground-truth aggregate, per-task (test & train), paired-episode (test & train),
and 10-skill SHA-256 / line-count metrics from ``runs/geniesim_if_*/**/result.json``,
``skills/geniesim/*.md``, ``skills/geniesim/manifest.json``, and
``runs/geniesim_if_manifest_freeze.json``, then parses all Markdown tables in
``hexashell_geniesim_if_report.md`` (supporting both conditions-as-rows and metrics-as-rows
aggregate table orientations) and asserts 100% cell-by-cell consistency.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

_SCRIPT_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_REPO_ROOT))

from hexashell.benches.geniesim import protocol as P

RUN_PASS_SPECS: tuple[tuple[str, str, bool, str], ...] = (
    ("test_noskills", "test", False, "geniesim_if_test_noskills"),
    ("test_skills", "test", True, "geniesim_if_test_skills"),
    ("train_noskills", "train", False, "geniesim_if_train_noskills"),
    ("train_skills", "train", True, "geniesim_if_train_skills"),
)

TABLE_SEP_CELL_RE = re.compile(r"^:?-{2,}:?$")
RATIO_RE = re.compile(r"([+-]?\d+)\s*/\s*(\d+)")
PCT_OR_PP_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*(?:%|pp\b)", re.IGNORECASE)
NUMBER_TOKEN_RE = re.compile(r"[+-]?\d[\d,]*(?:\.\d+)?")
HEX_DIGEST_RE = re.compile(r"\b([0-9a-fA-F]{12,64})\b")
TASK_KEY_RE = re.compile(r"\b(g2op_if_[a-z0-9_]+)\b")
SKILL_FILENAME_RE = re.compile(r"\b([a-z0-9_]+\.md)\b")


@dataclass(frozen=True)
class MarkdownTable:
    heading: str
    headers: list[str]
    rows: list[list[str]]
    start_line: int
    leaf_heading: str = ""
    section_headings: tuple[str, ...] = ()
    malformed_rows: tuple[tuple[int, int, str], ...] = ()


def default_repo_root() -> Path:
    """Resolve default repository root, honoring hermetic test environment overrides."""
    for env_key in ("GENIESIM_IF_REPO_ROOT", "GENIESIM_IF_E2E_REPO_ROOT"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            return Path(raw).absolute()
    return Path(__file__).absolute().parents[1]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _strip_md(cell: str) -> str:
    """Strip inline Markdown emphasis/backticks while preserving text & numbers."""
    out = cell.strip()
    out = out.replace("**", "").replace("`", "")
    out = re.sub(r"(?<!\w)__(.+?)__(?!\w)", r"\1", out)
    out = out.replace("\u2212", "-")
    out = re.sub(r"(?<![A-Za-z0-9])\u2013(?=\s*\d)", "-", out)
    return re.sub(r"\s+", " ", out).strip()


def _split_pipe_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith(r"\|"):
        s = s[:-1]
    parts = re.split(r"(?<!\\)\|", s)
    return [p.replace(r"\|", "|").strip() for p in parts]


def _is_separator_row(cells: list[str]) -> bool:
    return len(cells) >= 2 and all(bool(TABLE_SEP_CELL_RE.match(c.strip())) for c in cells)


def extract_markdown_tables(md_text: str) -> list[MarkdownTable]:
    """Parse all pipe-delimited Markdown tables outside fenced code blocks."""
    lines = md_text.splitlines()
    tables: list[MarkdownTable] = []
    in_fence = False
    headings: dict[int, str] = {}
    idx = 0
    n = len(lines)

    while idx < n:
        raw = lines[idx]
        stripped = raw.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            idx += 1
            continue
        if in_fence:
            idx += 1
            continue

        m_h = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if m_h:
            lvl = len(m_h.group(1))
            headings = {k: v for k, v in headings.items() if k < lvl}
            headings[lvl] = _strip_md(m_h.group(2))
            idx += 1
            continue

        if "|" in stripped and idx + 1 < n and "|" in lines[idx + 1]:
            hdr_cells = _split_pipe_row(stripped)
            sep_cells = _split_pipe_row(lines[idx + 1])
            if len(hdr_cells) >= 2 and len(sep_cells) == len(hdr_cells) and _is_separator_row(sep_cells):
                start_ln = idx + 1
                idx += 2
                data_rows: list[list[str]] = []
                malformed: list[tuple[int, int, str]] = []
                while idx < n:
                    row_line = lines[idx].strip()
                    if not row_line or "|" not in row_line or row_line.startswith(("```", "~~~", "#", ">")):
                        break
                    row_cells = _split_pipe_row(row_line)
                    if len(row_cells) != len(hdr_cells):
                        malformed.append((idx + 1, len(row_cells), row_line))
                        idx += 1
                        continue
                    data_rows.append(row_cells)
                    idx += 1
                heading_path = " > ".join(headings[k] for k in sorted(headings))
                leaf_h = headings[max(headings)] if headings else ""
                non_h1_desc = tuple(
                    headings[k] for k in sorted((k for k in headings if k > 1), reverse=True)
                )
                tables.append(
                    MarkdownTable(
                        heading=heading_path,
                        headers=hdr_cells,
                        rows=data_rows,
                        start_line=start_ln,
                        leaf_heading=leaf_h,
                        section_headings=non_h1_desc,
                        malformed_rows=tuple(malformed),
                    )
                )
                continue
        idx += 1

    return tables


def _summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        raise ValueError("Cannot summarize empty episode record list")
    solved = sum(1 for r in records if r["success"])
    prog_sum = sum(float(r["progress"]) for r in records)
    steps_sum = sum(int(r["step"]) for r in records)
    turns_sum = sum(int(r["turns"]) for r in records)
    wall_sum = sum(float(r["seconds"]) for r in records)
    dur_sum = sum(float(r["verdict_duration"]) for r in records)
    ptok = sum(int(r["prompt_tokens"]) for r in records)
    ctok = sum(int(r["completion_tokens"]) for r in records)
    catok = sum(int(r["cached_tokens"]) for r in records)
    rtok = sum(int(r["reasoning_tokens"]) for r in records)
    return {
        "episodes": n,
        "solved": solved,
        "solve_rate_pct": 100.0 * solved / n,
        "stage_progress_pct": 100.0 * prog_sum / n,
        "mean_steps": steps_sum / n,
        "mean_turns": turns_sum / n,
        "mean_wall_seconds": wall_sum / n,
        "mean_verdict_duration": dur_sum / n,
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "cached_tokens": catok,
        "reasoning_tokens": rtok,
        "total_tokens": ptok + ctok,
    }


def _compute_summary_delta(no_s: dict[str, Any], sk_s: dict[str, Any]) -> dict[str, Any]:
    return {
        "episodes": sk_s["episodes"],
        "solved_delta": sk_s["solved"] - no_s["solved"],
        "solve_rate_delta_pp": sk_s["solve_rate_pct"] - no_s["solve_rate_pct"],
        "stage_progress_delta_pp": sk_s["stage_progress_pct"] - no_s["stage_progress_pct"],
        "mean_steps_delta": sk_s["mean_steps"] - no_s["mean_steps"],
        "mean_turns_delta": sk_s["mean_turns"] - no_s["mean_turns"],
        "mean_wall_seconds_delta": sk_s["mean_wall_seconds"] - no_s["mean_wall_seconds"],
        "mean_verdict_duration_delta": sk_s["mean_verdict_duration"] - no_s["mean_verdict_duration"],
        "prompt_tokens_delta": sk_s["prompt_tokens"] - no_s["prompt_tokens"],
        "completion_tokens_delta": sk_s["completion_tokens"] - no_s["completion_tokens"],
        "cached_tokens_delta": sk_s["cached_tokens"] - no_s["cached_tokens"],
        "reasoning_tokens_delta": sk_s["reasoning_tokens"] - no_s["reasoning_tokens"],
        "total_tokens_delta": sk_s["total_tokens"] - no_s["total_tokens"],
        "mean_steps_round2_delta": round(sk_s["mean_steps"], 2) - round(no_s["mean_steps"], 2),
        "mean_turns_round2_delta": round(sk_s["mean_turns"], 2) - round(no_s["mean_turns"], 2),
        "mean_wall_round2_delta": round(sk_s["mean_wall_seconds"], 2) - round(no_s["mean_wall_seconds"], 2),
        "mean_dur_round2_delta": round(sk_s["mean_verdict_duration"], 2)
        - round(no_s["mean_verdict_duration"], 2),
    }


def load_ground_truth(
    *,
    repo_root: Path | None = None,
    runs_root: Path | None = None,
    skills_dir: Path | None = None,
    manifest_path: Path | None = None,
    freeze_json: Path | None = None,
) -> dict[str, Any]:
    """Load and validate ground-truth IF rollout verdicts, skill files, manifest, and freeze JSON."""
    root = (repo_root if repo_root is not None else default_repo_root()).absolute()
    rroot = (runs_root if runs_root is not None else root / "runs").absolute()
    sdir = (skills_dir if skills_dir is not None else root / "skills" / "geniesim").absolute()
    mpath = (manifest_path if manifest_path is not None else sdir / "manifest.json").absolute()
    fpath = (
        freeze_json if freeze_json is not None else rroot / "geniesim_if_manifest_freeze.json"
    ).absolute()

    errors: list[str] = []
    pass_maps: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}

    for key, split_expected, skills_expected, dir_name in RUN_PASS_SPECS:
        pdir = rroot / dir_name
        if not pdir.is_dir():
            errors.append(f"missing required run directory: {pdir}")
            continue
        ep_dirs = sorted(d for d in pdir.iterdir() if d.is_dir() and (d / "result.json").is_file())
        if not ep_dirs:
            errors.append(f"no episode result.json directories found in {pdir}")
            continue

        by_pair: dict[tuple[str, int], dict[str, Any]] = {}
        for d in ep_dirs:
            res = json.loads((d / "result.json").read_text(encoding="utf-8"))
            raw_task = str(res.get("task") or res.get("sub_task_name") or "")
            canon_task, _ = P.resolve_task(raw_task)
            raw_iid = res.get("scene_instance_id")
            raw_seed = res.get("seed")
            if isinstance(raw_iid, bool) or not isinstance(raw_iid, int):
                raise ValueError(f"{d}: scene_instance_id must be int (not bool), got {raw_iid!r}")
            if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
                raise ValueError(f"{d}: seed must be int (not bool), got {raw_seed!r}")
            iid = int(raw_iid)
            seed = int(raw_seed)
            split_val = str(res.get("split") or "").strip().lower()
            if split_val != split_expected:
                errors.append(f"{d}: split={split_val!r} != expected {split_expected!r}")
            P.assert_split_allowed(split_expected, canon_task, iid)

            settings_skills = bool((res.get("settings") or {}).get("skills"))
            if settings_skills != skills_expected:
                errors.append(f"{d}: settings.skills={settings_skills} != expected {skills_expected}")

            verdict = res.get("verdict") or {}
            e2e = float(verdict.get("e2e", 0.0))
            success = bool(res.get("success"))
            if success != (e2e >= 0.99):
                errors.append(f"{d}: success={success} inconsistent with verdict.e2e={e2e}")

            tok = res.get("tokens") or {}
            pair_key = (canon_task, iid)
            if pair_key in by_pair:
                errors.append(f"{pdir}: duplicate episode pair {pair_key}")
            by_pair[pair_key] = {
                "ep_dir": d.name,
                "task": canon_task,
                "iid": iid,
                "seed": seed,
                "split": split_expected,
                "skills": skills_expected,
                "instruction": str(res.get("instruction") or "").strip(),
                "success": success,
                "progress": float(res.get("progress") or 0.0),
                "progress_pct": 100.0 * float(res.get("progress") or 0.0),
                "step": int(res["step"]),
                "turns": int(res["turns"]),
                "seconds": float(res["seconds"]),
                "verdict_duration": float(verdict["duration"]),
                "prompt_tokens": int(tok.get("prompt") or 0),
                "completion_tokens": int(tok.get("completion") or 0),
                "cached_tokens": int(tok.get("cached") or 0),
                "reasoning_tokens": int(tok.get("reasoning") or 0),
                "total_tokens": int(tok.get("prompt") or 0) + int(tok.get("completion") or 0),
            }
        pass_maps[key] = by_pair

    if errors:
        raise RuntimeError("; ".join(errors))

    for split_name in ("test", "train"):
        no_m = pass_maps[f"{split_name}_noskills"]
        sk_m = pass_maps[f"{split_name}_skills"]
        if set(no_m) != set(sk_m):
            raise RuntimeError(
                f"{split_name} paired key mismatch: noskills={sorted(no_m)} vs skills={sorted(sk_m)}"
            )
        seen_tasks = {t for t, _ in no_m}
        if seen_tasks != set(P.IF_TASKS):
            raise RuntimeError(
                f"{split_name} missing IF tasks: expected 10 tasks, got {sorted(seen_tasks)}"
            )
        for pk in sorted(no_m):
            if no_m[pk]["seed"] != sk_m[pk]["seed"]:
                raise RuntimeError(f"{split_name} {pk}: seed mismatch")
            if no_m[pk]["instruction"] != sk_m[pk]["instruction"]:
                raise RuntimeError(f"{split_name} {pk}: instruction mismatch")

    agg_test_no = _summarize_records(list(pass_maps["test_noskills"].values()))
    agg_test_sk = _summarize_records(list(pass_maps["test_skills"].values()))
    agg_train_no = _summarize_records(list(pass_maps["train_noskills"].values()))
    agg_train_sk = _summarize_records(list(pass_maps["train_skills"].values()))
    agg_comb_no = _summarize_records(
        list(pass_maps["test_noskills"].values()) + list(pass_maps["train_noskills"].values())
    )
    agg_comb_sk = _summarize_records(
        list(pass_maps["test_skills"].values()) + list(pass_maps["train_skills"].values())
    )

    aggregates: dict[tuple[str, str], dict[str, Any]] = {
        ("test", "noskills"): agg_test_no,
        ("test", "skills"): agg_test_sk,
        ("test", "delta"): _compute_summary_delta(agg_test_no, agg_test_sk),
        ("train", "noskills"): agg_train_no,
        ("train", "skills"): agg_train_sk,
        ("train", "delta"): _compute_summary_delta(agg_train_no, agg_train_sk),
        ("combined", "noskills"): agg_comb_no,
        ("combined", "skills"): agg_comb_sk,
        ("combined", "delta"): _compute_summary_delta(agg_comb_no, agg_comb_sk),
    }

    per_task: dict[str, dict[str, dict[str, Any]]] = {"test": {}, "train": {}}
    for split_name in ("test", "train"):
        no_m = pass_maps[f"{split_name}_noskills"]
        sk_m = pass_maps[f"{split_name}_skills"]
        for task_key in P.IF_TASKS:
            t_no_recs = [r for (t, _), r in sorted(no_m.items()) if t == task_key]
            t_sk_recs = [r for (t, _), r in sorted(sk_m.items()) if t == task_key]
            s_no = _summarize_records(t_no_recs)
            s_sk = _summarize_records(t_sk_recs)
            per_task[split_name][task_key] = {
                "iids": [r["iid"] for r in t_no_recs],
                "noskills": s_no,
                "skills": s_sk,
                "delta": _compute_summary_delta(s_no, s_sk),
            }

    pairs: dict[str, dict[tuple[str, int], dict[str, Any]]] = {"test": {}, "train": {}}
    for split_name in ("test", "train"):
        no_m = pass_maps[f"{split_name}_noskills"]
        sk_m = pass_maps[f"{split_name}_skills"]
        for pk in sorted(no_m):
            pairs[split_name][pk] = {"noskills": no_m[pk], "skills": sk_m[pk]}

    if not mpath.is_file():
        raise RuntimeError(f"missing manifest.json: {mpath}")
    if not fpath.is_file():
        raise RuntimeError(f"missing freeze attestation JSON: {fpath}")

    manifest_sha256 = _sha256_file(mpath)
    manifest_files = dict((json.loads(mpath.read_text(encoding="utf-8")).get("files") or {}))
    freeze_sha256 = _sha256_file(fpath)
    freeze_data = json.loads(fpath.read_text(encoding="utf-8"))
    if not isinstance(freeze_data, dict):
        raise RuntimeError(f"freeze JSON root must be a dict: {fpath}")
    frozen_at_utc = str(freeze_data.get("frozen_at_utc") or "").strip()
    if not frozen_at_utc:
        raise RuntimeError(f"freeze JSON has empty or missing frozen_at_utc: {fpath}")
    if freeze_data.get("local_test_runs_before_freeze") != []:
        raise RuntimeError(
            f"freeze JSON has non-empty local_test_runs_before_freeze: "
            f"{freeze_data.get('local_test_runs_before_freeze')!r}"
        )
    if freeze_data.get("vm_test_runs_before_freeze") != []:
        raise RuntimeError(
            f"freeze JSON has non-empty vm_test_runs_before_freeze: "
            f"{freeze_data.get('vm_test_runs_before_freeze')!r}"
        )
    if freeze_data.get("manifest_sha256") != manifest_sha256:
        raise RuntimeError(
            f"freeze manifest_sha256 {freeze_data.get('manifest_sha256')} != disk {manifest_sha256}"
        )

    skills_inventory: dict[str, dict[str, Any]] = {}
    freeze_skills = dict(freeze_data.get("if_skill_sha256") or {})
    for task_key in P.IF_TASKS:
        sub = str(P.TASKS[task_key]["sub_task"])
        fname = f"{sub}.md"
        sk_path = sdir / fname
        if not sk_path.is_file():
            raise RuntimeError(f"missing IF skill file: {sk_path}")
        raw_bytes = sk_path.read_bytes()
        disk_sha = hashlib.sha256(raw_bytes).hexdigest()
        if manifest_files.get(fname) != disk_sha:
            raise RuntimeError(f"{fname}: disk SHA-256 != manifest.json")
        if freeze_skills.get(fname) != disk_sha:
            raise RuntimeError(f"{fname}: disk SHA-256 != geniesim_if_manifest_freeze.json")
        text_utf8 = raw_bytes.decode("utf-8")
        lines = text_utf8.splitlines()
        ep_cites: set[int] = set()
        demo_cites: set[int] = set()
        for p_grp in re.findall(r"\([^)]*\)", text_utf8):
            for m_ep in re.finditer(
                r"(?:(\d+)\s+of\s+)?(\d+)\s+(?:eps?|episodes?|runs?)\b", p_grp, re.I
            ):
                ep_cites.add(int(m_ep.group(2)))
            for m_dm in re.finditer(r"(?:(\d+)\s+of\s+)?(\d+)\s+demos?\b", p_grp, re.I):
                demo_cites.add(int(m_dm.group(2)))
        skills_inventory[fname] = {
            "task": task_key,
            "sub_task": sub,
            "filename": fname,
            "lines": len(lines),
            "max_line_chars": max((len(ln) for ln in lines), default=0),
            "ep_counts": sorted(ep_cites),
            "demo_counts": sorted(demo_cites),
            "sha256": disk_sha,
        }

    return {
        "aggregates": aggregates,
        "per_task": per_task,
        "pairs": pairs,
        "skills_inventory": skills_inventory,
        "manifest_sha256": manifest_sha256,
        "freeze_sha256": freeze_sha256,
        "frozen_at_utc": frozen_at_utc,
    }


def _float_tol_for_token(num_str: str) -> float:
    clean = num_str.replace(",", "").lstrip("+-")
    if "." not in clean:
        return 0.505
    decimals = len(clean.split(".", 1)[1])
    if decimals == 1:
        return 0.056
    return max(0.011, 0.5 * (10.0 ** (-decimals)) + 0.006)


def _parse_single_int(cell: str) -> int | None:
    s = _strip_md(cell)
    m = re.search(r"([+-]?\d[\d,]*)", s)
    if not m:
        return None
    tok = m.group(1).replace(",", "")
    return int(tok)


def _parse_first_float_with_tol(cell: str) -> tuple[float, float] | None:
    s = _strip_md(cell)
    m = NUMBER_TOKEN_RE.search(s)
    if not m:
        return None
    raw = m.group(0)
    return float(raw.replace(",", "")), _float_tol_for_token(raw)


def _check_solve_rate_cell(
    cell: str,
    expected_k: int,
    expected_n: int,
    expected_pct: float,
    ctx: str,
    errors: list[str],
) -> None:
    s = _strip_md(cell)
    m_rat = RATIO_RE.search(s)
    m_pct = PCT_OR_PP_RE.search(s)
    if not m_rat and not m_pct:
        errors.append(f"{ctx}: cannot parse E2E solve rate from cell {cell!r}")
        return
    if m_rat:
        got_k = int(m_rat.group(1))
        got_n = int(m_rat.group(2))
        if got_k != expected_k or got_n != expected_n:
            errors.append(
                f"{ctx}: E2E count ratio expected {expected_k}/{expected_n}, got {got_k}/{got_n} in {cell!r}"
            )
    if m_pct:
        raw_p = m_pct.group(1)
        got_p = float(raw_p)
        tol = _float_tol_for_token(raw_p)
        if abs(got_p - expected_pct) > tol:
            errors.append(
                f"{ctx}: E2E percentage expected {expected_pct:.2f}%, got {got_p}% in {cell!r}"
            )


def _check_solve_delta_cell(
    cell: str,
    expected_dk: int,
    expected_n: int,
    expected_dpp: float,
    ctx: str,
    errors: list[str],
) -> None:
    s = _strip_md(cell)
    m_rat = RATIO_RE.search(s)
    m_pp = PCT_OR_PP_RE.search(s)
    if not m_rat and not m_pp:
        num = _parse_first_float_with_tol(s)
        if num is None:
            errors.append(f"{ctx}: cannot parse E2E delta from cell {cell!r}")
            return
        val, tol = num
        if abs(val - expected_dpp) > tol:
            errors.append(f"{ctx}: E2E delta expected {expected_dpp:+.2f} pp, got {val:+.2f} in {cell!r}")
        return
    if m_rat:
        got_dk = int(m_rat.group(1))
        got_n = int(m_rat.group(2))
        if got_dk != expected_dk or got_n != expected_n:
            errors.append(
                f"{ctx}: E2E delta count expected {expected_dk:+d}/{expected_n}, got {got_dk:+d}/{got_n} in {cell!r}"
            )
    if m_pp:
        raw_pp = m_pp.group(1)
        got_pp = float(raw_pp)
        tol = _float_tol_for_token(raw_pp)
        if abs(got_pp - expected_dpp) > tol:
            errors.append(
                f"{ctx}: E2E delta pp expected {expected_dpp:+.2f} pp, got {got_pp:+.2f} pp in {cell!r}"
            )


def _check_float_cell(
    cell: str,
    expected_val: float,
    ctx: str,
    errors: list[str],
    *,
    alt_expected: float | None = None,
) -> None:
    s = _strip_md(cell)
    m_pct = PCT_OR_PP_RE.search(s)
    if m_pct:
        raw = m_pct.group(1)
        got = float(raw)
        tol = _float_tol_for_token(raw)
    else:
        parsed = _parse_first_float_with_tol(s)
        if parsed is None:
            errors.append(f"{ctx}: expected numeric value {expected_val:.2f}, got unparseable {cell!r}")
            return
        got, tol = parsed

    if abs(got - expected_val) <= tol:
        return
    if alt_expected is not None and abs(got - alt_expected) <= tol:
        return
    errors.append(f"{ctx}: expected {expected_val:.2f}, got {got} in {cell!r}")


def _check_int_cell(cell: str, expected_int: int, ctx: str, errors: list[str]) -> None:
    s = _strip_md(cell)
    m = re.fullmatch(r"[+-]?\d[\d,]*(?:\s*(?:tokens?|tok|steps?|turns?|episodes?|eps?|lines?|chars?))?", s, re.I)
    if not m:
        m_num = NUMBER_TOKEN_RE.search(s)
        if not m_num or "." in m_num.group(0):
            errors.append(f"{ctx}: expected exact integer {expected_int}, got {cell!r}")
            return
        got = int(m_num.group(0).replace(",", ""))
    else:
        m_num = NUMBER_TOKEN_RE.search(s)
        assert m_num is not None
        got = int(m_num.group(0).replace(",", ""))
    if got != expected_int:
        errors.append(f"{ctx}: expected integer {expected_int}, got {got} in {cell!r}")


def _check_ep_e2e_verdict_cell(cell: str, expected_pass: bool, ctx: str, errors: list[str]) -> None:
    s = _strip_md(cell).upper()
    has_pass = bool(re.search(r"\b(?:PASS(?:ED)?|SOLVED|TRUE)\b", s))
    has_fail = bool(re.search(r"\b(?:FAIL(?:ED)?|FALSE|UNSOLVED)\b", s))
    if has_pass and has_fail:
        errors.append(f"{ctx}: contradictory pass/fail tokens in episode E2E cell {cell!r}")
        return
    if has_pass:
        got = True
    elif has_fail:
        got = False
    else:
        num = _parse_first_float_with_tol(s)
        if num is None:
            errors.append(f"{ctx}: cannot parse episode E2E pass/fail from {cell!r}")
            return
        val, _ = num
        got = (val >= 99.0) if "%" in s else (val >= 0.99)
    if got != expected_pass:
        errors.append(
            f"{ctx}: episode E2E verdict expected {'PASS' if expected_pass else 'FAIL'}, got {cell!r}"
        )


def _classify_condition_label(label: str) -> tuple[str | None, str | None]:
    """Classify a row/column label into (split: test|train|combined, cond: noskills|skills|delta)."""
    low = _strip_md(label).lower()

    split: str | None = None
    if "combined" in low or "all splits" in low or "40 episodes" in low or "40-ep" in low:
        split = "combined"
    elif "held-out" in low or "split=test" in low or "test" in low:
        split = "test"
    elif "training" in low or "split=train" in low or "train" in low:
        split = "train"

    cond: str | None = None
    if any(w in low for w in ("delta", "gain", "improvement", "diff")) and not (
        "skills=false" in low and "skills=true" not in low
    ):
        cond = "delta"
    elif "skills=false" in low or "without skills" in low or "no-skills" in low or "noskills" in low:
        cond = "noskills"
    elif "skills=true" in low or "with skills" in low or "with locked skills" in low or "locked skills" in low:
        cond = "skills"

    return split, cond


def _split_flags_in_text(text: str) -> tuple[bool, bool, bool]:
    """Return (has_test, has_train, has_combined) for a heading or header label."""
    low = re.sub(r"\b(?:pre|non)-test\b", "", _strip_md(text).lower())
    has_comb = bool(
        re.search(r"\b(?:combined|all splits|pooled)\b|\b40[- ]ep(?:isode)?s?\b", low)
    )
    has_test = bool(
        re.search(r"\bheld[- ]out\b|\bsplit\s*=\s*['\"]?test['\"]?\b|\btest\b", low)
    )
    has_train = bool(
        re.search(r"\bsplit\s*=\s*['\"]?train['\"]?\b|\btrain(?:ing)?\b", low)
    )
    return has_test, has_train, has_comb


def _infer_single_split_from_text(text: str) -> str | None:
    """Return 'test', 'train', or 'combined' iff `text` names exactly one split."""
    has_test, has_train, has_comb = _split_flags_in_text(text)
    if int(has_test) + int(has_train) + int(has_comb) != 1:
        return None
    if has_comb:
        return "combined"
    if has_test:
        return "test"
    return "train"


def _infer_non_h1_table_split(tbl: MarkdownTable) -> str | None:
    """Infer split from the deepest active non-H1 heading (stopping at multi-split umbrella headings)."""
    if tbl.section_headings:
        for h_txt in tbl.section_headings:
            has_test, has_train, has_comb = _split_flags_in_text(h_txt)
            cnt = int(has_test) + int(has_train) + int(has_comb)
            if cnt == 1:
                return "combined" if has_comb else ("test" if has_test else "train")
            if cnt > 1:
                return None
        return None
    if tbl.leaf_heading:
        return _infer_single_split_from_text(tbl.leaf_heading)
    return None


def _classify_metric_label(label: str) -> str | None:
    """Classify a metric column/row header into canonical metric key."""
    low = _strip_md(label).lower()
    if low in ("#", "task", "split", "evaluation split & condition", "metric"):
        return None
    if low in ("run directory", "run dir", "runs directory"):
        return "run_dir"
    if "episode" in low and "director" in low:
        return "ep_dir"
    if "instance" in low or low in ("iid", "iids", "pass ids"):
        return "iids"
    if low == "seed":
        return "seed"
    if "instruction" in low:
        return "instruction"
    if low in ("episodes", "episodes evaluated", "count"):
        return "episodes"
    if "e2e" in low or "solve rate" in low or "episodes solved" in low:
        return "e2e"
    if "stage progress" in low or "subtask stage" in low or low.endswith("progress"):
        return "stage_progress"
    if "step" in low and "score" not in low:
        return "steps"
    if "turn" in low:
        return "turns"
    if "verdict.duration" in low or "ader duration" in low or ("ader" in low and "duration" in low):
        return "verdict_duration"
    if "result.seconds" in low or "wall time" in low or "wall-clock" in low or low.endswith("seconds (s)"):
        return "wall_seconds"
    if "prompt token" in low:
        return "prompt_tokens"
    if "completion token" in low:
        return "completion_tokens"
    if "cached token" in low:
        return "cached_tokens"
    if "reasoning token" in low:
        return "reasoning_tokens"
    if "total token" in low or low.endswith("tokens"):
        return "total_tokens"
    return None


def _verify_aggregate_run_dir_cell(
    sp: str,
    cd: str,
    cell: str,
    ctx: str,
    errors: list[str],
) -> None:
    s = _strip_md(cell).strip()
    norm = s.removeprefix("runs/").rstrip("/")
    if cd == "delta":
        if norm not in ("—", "-", "N/A", ""):
            errors.append(f"{ctx}: expected placeholder '—' for delta run directory, got {cell!r}")
        return
    if sp in ("test", "train") and cd in ("noskills", "skills"):
        expected_dir = f"geniesim_if_{sp}_{cd}"
        if norm != expected_dir:
            errors.append(f"{ctx}: expected run directory {expected_dir!r}, got {cell!r}")
    elif sp == "combined" and cd in ("noskills", "skills"):
        expected_wild = f"geniesim_if_*_{cd}"
        other_cd = "skills" if cd == "noskills" else "noskills"
        both_explicit = (
            f"geniesim_if_test_{cd}" in norm
            and f"geniesim_if_train_{cd}" in norm
            and f"_{other_cd}" not in norm
        )
        if norm != expected_wild and not both_explicit:
            errors.append(f"{ctx}: expected combined run directory {expected_wild!r}, got {cell!r}")


def _verify_aggregate_metric_cell(
    metric: str,
    cond: str,
    cell: str,
    gt_entry: dict[str, Any],
    ctx: str,
    errors: list[str],
    *,
    split_name: str | None = None,
) -> None:
    if metric == "run_dir":
        _verify_aggregate_run_dir_cell(split_name or "", cond, cell, ctx, errors)
        return
    if cond in ("noskills", "skills"):
        if metric == "episodes":
            _check_int_cell(cell, gt_entry["episodes"], ctx, errors)
        elif metric == "e2e":
            _check_solve_rate_cell(
                cell, gt_entry["solved"], gt_entry["episodes"], gt_entry["solve_rate_pct"], ctx, errors
            )
        elif metric == "stage_progress":
            _check_float_cell(cell, gt_entry["stage_progress_pct"], ctx, errors)
        elif metric == "steps":
            _check_float_cell(cell, gt_entry["mean_steps"], ctx, errors)
        elif metric == "turns":
            _check_float_cell(cell, gt_entry["mean_turns"], ctx, errors)
        elif metric == "wall_seconds":
            _check_float_cell(cell, gt_entry["mean_wall_seconds"], ctx, errors)
        elif metric == "verdict_duration":
            _check_float_cell(cell, gt_entry["mean_verdict_duration"], ctx, errors)
        elif metric == "prompt_tokens":
            _check_int_cell(cell, gt_entry["prompt_tokens"], ctx, errors)
        elif metric == "completion_tokens":
            _check_int_cell(cell, gt_entry["completion_tokens"], ctx, errors)
        elif metric == "cached_tokens":
            _check_int_cell(cell, gt_entry["cached_tokens"], ctx, errors)
        elif metric == "reasoning_tokens":
            _check_int_cell(cell, gt_entry["reasoning_tokens"], ctx, errors)
        elif metric == "total_tokens":
            _check_int_cell(cell, gt_entry["total_tokens"], ctx, errors)
    elif cond == "delta":
        s_clean = _strip_md(cell)
        if metric == "episodes":
            if s_clean in ("—", "-", "N/A", ""):
                return
            got = _parse_single_int(cell)
            if got not in (0, gt_entry["episodes"]):
                errors.append(f"{ctx}: delta episodes expected 0 or {gt_entry['episodes']}, got {cell!r}")
        elif metric == "e2e":
            _check_solve_delta_cell(
                cell,
                gt_entry["solved_delta"],
                gt_entry["episodes"],
                gt_entry["solve_rate_delta_pp"],
                ctx,
                errors,
            )
        elif metric == "stage_progress":
            _check_float_cell(cell, gt_entry["stage_progress_delta_pp"], ctx, errors)
        elif metric == "steps":
            _check_float_cell(
                cell,
                gt_entry["mean_steps_delta"],
                ctx,
                errors,
                alt_expected=gt_entry["mean_steps_round2_delta"],
            )
        elif metric == "turns":
            _check_float_cell(
                cell,
                gt_entry["mean_turns_delta"],
                ctx,
                errors,
                alt_expected=gt_entry["mean_turns_round2_delta"],
            )
        elif metric == "wall_seconds":
            _check_float_cell(
                cell,
                gt_entry["mean_wall_seconds_delta"],
                ctx,
                errors,
                alt_expected=gt_entry["mean_wall_round2_delta"],
            )
        elif metric == "verdict_duration":
            _check_float_cell(
                cell,
                gt_entry["mean_verdict_duration_delta"],
                ctx,
                errors,
                alt_expected=gt_entry["mean_dur_round2_delta"],
            )
        elif metric == "prompt_tokens":
            _check_int_cell(cell, gt_entry["prompt_tokens_delta"], ctx, errors)
        elif metric == "completion_tokens":
            _check_int_cell(cell, gt_entry["completion_tokens_delta"], ctx, errors)
        elif metric == "cached_tokens":
            _check_int_cell(cell, gt_entry.get("cached_tokens_delta", 0), ctx, errors)
        elif metric == "reasoning_tokens":
            _check_int_cell(cell, gt_entry.get("reasoning_tokens_delta", 0), ctx, errors)
        elif metric == "total_tokens":
            _check_int_cell(cell, gt_entry["total_tokens_delta"], ctx, errors)


def _is_task_table(tbl: MarkdownTable) -> bool:
    return any(TASK_KEY_RE.search(r[0]) for r in tbl.rows if r)


def _is_skill_inventory_table(tbl: MarkdownTable) -> bool:
    hdr_joined = " ".join(_strip_md(h).lower() for h in tbl.headers)
    if "sha-256" not in hdr_joined and "sha256" not in hdr_joined and "digest" not in hdr_joined:
        return False
    return any(SKILL_FILENAME_RE.search(" ".join(r)) for r in tbl.rows)


def _verify_aggregate_tables(
    tables: list[MarkdownTable],
    gt_agg: dict[tuple[str, str], dict[str, Any]],
    errors: list[str],
) -> None:
    seen_cond_metrics: dict[tuple[str, str], set[str]] = {}
    present_delta_conds: set[tuple[str, str]] = set()

    for tbl in tables:
        if _is_task_table(tbl) or _is_skill_inventory_table(tbl):
            continue

        inferred_split = _infer_non_h1_table_split(tbl)

        # Try Orientation A: rows = (split, cond), cols = metrics
        col_metrics = [_classify_metric_label(h) for h in tbl.headers]
        raw_row_conds = [_classify_condition_label(r[0]) if r else (None, None) for r in tbl.rows]
        resolved_row_conds: list[tuple[str | None, str | None]] = []
        last_split = inferred_split
        for sp_raw, cd_raw in raw_row_conds:
            sp_eff = sp_raw if sp_raw is not None else (inferred_split or last_split)
            if sp_eff is not None:
                last_split = sp_eff
            resolved_row_conds.append((sp_eff, cd_raw))

        valid_row_conds = sum(
            1 for sp, cd in resolved_row_conds if sp is not None and cd is not None
        )
        valid_col_metrics = sum(1 for m in col_metrics[1:] if m is not None)

        if valid_row_conds >= 2 and valid_col_metrics >= 3:
            seen_cols_in_tbl: set[str] = set()
            for c_idx in range(1, len(tbl.headers)):
                m_key = col_metrics[c_idx]
                if m_key is not None:
                    if m_key in seen_cols_in_tbl:
                        errors.append(
                            f"Aggregate table (line {tbl.start_line}): duplicate metric column {tbl.headers[c_idx]!r}"
                        )
                    seen_cols_in_tbl.add(m_key)

            seen_rows_in_tbl: set[tuple[str, str]] = set()
            for r_idx, row in enumerate(tbl.rows):
                sp_raw, _ = raw_row_conds[r_idx]
                sp, cd = resolved_row_conds[r_idx]
                if inferred_split is not None and sp_raw is not None and sp_raw != inferred_split:
                    errors.append(
                        f"Aggregate table (line {tbl.start_line}): row {row[0]!r} split {sp_raw!r} "
                        f"contradicts heading split {inferred_split!r} ({tbl.leaf_heading!r})"
                    )
                if sp is None or cd is None or (sp, cd) not in gt_agg:
                    continue
                if (sp, cd) in seen_rows_in_tbl:
                    errors.append(
                        f"Aggregate table (line {tbl.start_line}): duplicate condition row ({sp}, {cd})"
                    )
                seen_rows_in_tbl.add((sp, cd))
                if cd == "delta":
                    present_delta_conds.add((sp, cd))
                gt_entry = gt_agg[(sp, cd)]
                for c_idx in range(1, len(tbl.headers)):
                    m_key = col_metrics[c_idx]
                    if m_key is None:
                        continue
                    ctx = f"Aggregate table (line {tbl.start_line}) [{sp} {cd}] col {tbl.headers[c_idx]!r}"
                    errs_before = len(errors)
                    _verify_aggregate_metric_cell(
                        m_key, cd, row[c_idx], gt_entry, ctx, errors, split_name=sp
                    )
                    if len(errors) == errs_before:
                        seen_cond_metrics.setdefault((sp, cd), set()).add(m_key)
            continue

        # Try Orientation B: rows = metrics, cols = (split, cond)
        hdr_conds: list[tuple[str | None, str | None]] = []
        raw_hdr_splits: list[str | None] = []
        last_col_split = inferred_split
        for h in tbl.headers:
            sp_raw, cd = _classify_condition_label(h)
            raw_hdr_splits.append(sp_raw)
            if sp_raw is None:
                sp = last_col_split
            else:
                sp = sp_raw
                last_col_split = sp_raw
            hdr_conds.append((sp, cd))

        row_metrics = [_classify_metric_label(r[0]) if r else None for r in tbl.rows]
        valid_hdr_conds = sum(1 for sp, cd in hdr_conds[1:] if sp is not None and cd is not None)
        valid_row_metrics = sum(1 for m in row_metrics if m is not None)

        if valid_hdr_conds >= 2 and valid_row_metrics >= 3:
            seen_hdr_conds_in_tbl: set[tuple[str, str]] = set()
            for c_idx in range(1, len(tbl.headers)):
                sp_raw = raw_hdr_splits[c_idx]
                sp, cd = hdr_conds[c_idx]
                if inferred_split is not None and sp_raw is not None and sp_raw != inferred_split:
                    errors.append(
                        f"Aggregate transposed table (line {tbl.start_line}): column {tbl.headers[c_idx]!r} "
                        f"split {sp_raw!r} contradicts heading split {inferred_split!r} ({tbl.leaf_heading!r})"
                    )
                if sp is not None and cd is not None and (sp, cd) in gt_agg:
                    if (sp, cd) in seen_hdr_conds_in_tbl:
                        errors.append(
                            f"Aggregate transposed table (line {tbl.start_line}): duplicate condition column ({sp}, {cd})"
                        )
                    seen_hdr_conds_in_tbl.add((sp, cd))
                    if cd == "delta":
                        present_delta_conds.add((sp, cd))

            seen_row_metrics_in_tbl: set[str] = set()
            for r_idx, row in enumerate(tbl.rows):
                m_key = row_metrics[r_idx]
                if m_key is None:
                    continue
                if m_key in seen_row_metrics_in_tbl:
                    errors.append(
                        f"Aggregate transposed table (line {tbl.start_line}): duplicate metric row {row[0]!r}"
                    )
                seen_row_metrics_in_tbl.add(m_key)
                for c_idx in range(1, len(tbl.headers)):
                    sp, cd = hdr_conds[c_idx]
                    if sp is None or cd is None or (sp, cd) not in gt_agg:
                        continue
                    gt_entry = gt_agg[(sp, cd)]
                    ctx = f"Aggregate transposed table (line {tbl.start_line}) [{sp} {cd}] row {row[0]!r}"
                    errs_before = len(errors)
                    _verify_aggregate_metric_cell(
                        m_key, cd, row[c_idx], gt_entry, ctx, errors, split_name=sp
                    )
                    if len(errors) == errs_before:
                        seen_cond_metrics.setdefault((sp, cd), set()).add(m_key)

    required_conds = [
        ("test", "noskills"),
        ("test", "skills"),
        ("train", "noskills"),
        ("train", "skills"),
        ("combined", "noskills"),
        ("combined", "skills"),
    ]
    required_core_metrics = {"e2e", "stage_progress", "steps", "turns"}
    for sp_cd in required_conds:
        covered = seen_cond_metrics.get(sp_cd, set())
        if not covered:
            errors.append(
                f"Aggregate summary missing required split/condition {sp_cd[0]} ({sp_cd[1]})"
            )
        else:
            missing_m = sorted(required_core_metrics - covered)
            if missing_m:
                errors.append(
                    f"Aggregate summary {sp_cd[0]} ({sp_cd[1]}) missing core metrics: {missing_m}"
                )
    for sp_cd in sorted(present_delta_conds):
        covered = seen_cond_metrics.get(sp_cd, set())
        missing_m = sorted(required_core_metrics - covered)
        if missing_m:
            errors.append(
                f"Aggregate summary delta {sp_cd[0]} ({sp_cd[1]}) missing or empty core metrics: {missing_m}"
            )


def _classify_conditioned_headers(headers: list[str]) -> list[tuple[str | None, str | None]]:
    """Classify each column header into (cond: noskills|skills|delta|None, metric_key)."""
    out: list[tuple[str | None, str | None]] = []
    for h in headers:
        _, cond = _classify_condition_label(h)
        m_key = _classify_metric_label(h)
        out.append((cond, m_key))
    return out


def _infer_table_split(
    tbl: MarkdownTable,
    errors: list[str] | None = None,
) -> str | None:
    """Resolve and cross-validate the evaluation split ('test' or 'train') for a task/pair table."""
    heading_split = _infer_non_h1_table_split(tbl)
    if heading_split not in ("test", "train"):
        heading_split = None

    split_col_idx = next(
        (i for i, h in enumerate(tbl.headers) if _strip_md(h).lower() == "split"),
        None,
    )
    iid_hdr_split = next(
        (
            hs
            for h in tbl.headers
            if _classify_metric_label(h) == "iids"
            for hs in (_infer_single_split_from_text(h),)
            if hs in ("test", "train")
        ),
        None,
    )

    row_splits: list[str] = []
    if split_col_idx is not None:
        row_splits = [
            _strip_md(r[split_col_idx]).lower()
            for r in tbl.rows
            if len(r) > split_col_idx and _strip_md(r[split_col_idx])
        ]
    unique_row_splits = set(row_splits)

    split_name: str | None = None
    if heading_split in ("test", "train"):
        split_name = heading_split
    elif iid_hdr_split in ("test", "train"):
        split_name = iid_hdr_split
    elif unique_row_splits in ({"test"}, {"train"}):
        split_name = next(iter(unique_row_splits))
    elif unique_row_splits & {"test", "train"}:
        split_name = "test" if row_splits.count("test") >= row_splits.count("train") else "train"

    if errors is not None and split_name in ("test", "train"):
        if (
            heading_split in ("test", "train")
            and iid_hdr_split in ("test", "train")
            and heading_split != iid_hdr_split
        ):
            errors.append(
                f"Table at line {tbl.start_line}: leaf heading split {heading_split!r} ({tbl.leaf_heading!r}) "
                f"contradicts Instance IDs column header split {iid_hdr_split!r}"
            )
        if split_col_idx is not None:
            for r in tbl.rows:
                if not r:
                    continue
                cell_raw = r[split_col_idx] if len(r) > split_col_idx else ""
                cell_sp = _strip_md(cell_raw).lower()
                if TASK_KEY_RE.search(r[0]) or cell_sp:
                    if cell_sp != split_name:
                        errors.append(
                            f"Table at line {tbl.start_line} ({tbl.leaf_heading or split_name}): "
                            f"row {r[0]!r} Split cell expected {split_name!r}, got {cell_raw!r}"
                        )

    return split_name


def _verify_per_task_and_pair_tables(
    tables: list[MarkdownTable],
    gt: dict[str, Any],
    errors: list[str],
    *,
    require_all_live_tables: bool = False,
) -> None:
    verified_per_task_splits: set[str] = set()
    verified_pair_splits: set[str] = set()
    verified_split_spec = False

    for tbl in tables:
        if _is_skill_inventory_table(tbl) or not _is_task_table(tbl):
            continue

        col_specs = _classify_conditioned_headers(tbl.headers)
        has_cond_cols = any(c in ("noskills", "skills") and m is not None for c, m in col_specs)

        # Check if this is a Split Specification table (no skills=false/true metric columns)
        if not has_cond_cols:
            hdr_low = [_strip_md(h).lower() for h in tbl.headers]
            if any("total instances" in h for h in hdr_low):
                _verify_split_spec_table(tbl, errors)
                verified_split_spec = True
            continue

        task_rows = [r for r in tbl.rows if r and TASK_KEY_RE.search(r[0])]
        unique_tasks = {TASK_KEY_RE.search(r[0]).group(1) for r in task_rows if TASK_KEY_RE.search(r[0])}
        split_name = _infer_table_split(tbl, errors)
        if split_name not in ("test", "train"):
            continue

        has_both_e2e_cols = {("noskills", "e2e"), ("skills", "e2e")}.issubset(set(col_specs))

        # Distinguish Per-Task table (<= 1 row per task) vs Paired-Episode table (an Instance ID scalar int column + per-instance rows)
        iid_col_idx = next(
            (
                i
                for i, h in enumerate(tbl.headers)
                if _strip_md(h).lower() in ("instance id", "iid", "scene_instance_id")
            ),
            None,
        )
        is_pair_table = iid_col_idx is not None and (
            len(task_rows) > len(unique_tasks)
            or any(m == "instruction" or m == "ep_dir" for _, m in col_specs)
        )

        if is_pair_table:
            assert iid_col_idx is not None
            if not has_both_e2e_cols:
                errors.append(
                    f"Episode pair table ({split_name}, line {tbl.start_line}) must include both noskills and skills E2E columns"
                )
            expected_pairs = gt["pairs"][split_name]
            seen_pairs: set[tuple[str, int]] = set()
            for r in task_rows:
                m_t = TASK_KEY_RE.search(r[0])
                assert m_t is not None
                t_key = m_t.group(1)
                iid_val = _parse_single_int(r[iid_col_idx])
                if iid_val is None:
                    errors.append(
                        f"Episode pair table ({split_name}, line {tbl.start_line}): invalid instance id {r[iid_col_idx]!r}"
                    )
                    continue
                pk = (t_key, iid_val)
                if pk in seen_pairs:
                    errors.append(
                        f"Episode pair table ({split_name}, line {tbl.start_line}): duplicate pair {pk}"
                    )
                    continue
                seen_pairs.add(pk)
                if pk not in expected_pairs:
                    errors.append(
                        f"Episode pair table ({split_name}, line {tbl.start_line}): unexpected pair {pk}"
                    )
                    continue

                gt_no = expected_pairs[pk]["noskills"]
                gt_sk = expected_pairs[pk]["skills"]
                for c_idx, (cond, m_key) in enumerate(col_specs):
                    if c_idx == 0 or c_idx == iid_col_idx or m_key is None:
                        continue
                    ctx = f"Episode pair table ({split_name}, line {tbl.start_line}) [{t_key} i={iid_val}] col {tbl.headers[c_idx]!r}"
                    cell = r[c_idx]
                    if m_key == "seed":
                        _check_int_cell(cell, gt_no["seed"], ctx, errors)
                    elif m_key == "instruction":
                        if _strip_md(cell) != gt_no["instruction"]:
                            errors.append(
                                f"{ctx}: instruction expected {gt_no['instruction']!r}, got {_strip_md(cell)!r}"
                            )
                    elif cond in ("noskills", "skills"):
                        rec = gt_no if cond == "noskills" else gt_sk
                        if m_key == "e2e":
                            _check_ep_e2e_verdict_cell(cell, rec["success"], ctx, errors)
                        elif m_key == "stage_progress":
                            val_pct = rec["progress_pct"]
                            if "%" in cell:
                                _check_float_cell(cell, val_pct, ctx, errors)
                            else:
                                _check_float_cell(cell, rec["progress"], ctx, errors)
                        elif m_key == "steps":
                            _check_int_cell(cell, rec["step"], ctx, errors)
                        elif m_key == "turns":
                            _check_int_cell(cell, rec["turns"], ctx, errors)
                        elif m_key == "wall_seconds":
                            _check_float_cell(cell, rec["seconds"], ctx, errors)
                        elif m_key == "verdict_duration":
                            _check_float_cell(cell, rec["verdict_duration"], ctx, errors)
                        elif m_key == "total_tokens":
                            _check_int_cell(cell, rec["total_tokens"], ctx, errors)
                        elif m_key == "ep_dir":
                            if _strip_md(cell) != rec["ep_dir"]:
                                errors.append(
                                    f"{ctx}: episode dir expected {rec['ep_dir']!r}, got {_strip_md(cell)!r}"
                                )

            missing_pairs = sorted(set(expected_pairs) - seen_pairs)
            if missing_pairs:
                errors.append(
                    f"Episode pair table ({split_name}, line {tbl.start_line}) missing pairs: {missing_pairs}"
                )
            if has_both_e2e_cols:
                verified_pair_splits.add(split_name)

        else:
            # Per-Task Summary Table
            if not has_both_e2e_cols:
                errors.append(
                    f"Per-task table ({split_name}, line {tbl.start_line}) must include both noskills and skills E2E Solve Rate columns"
                )
            expected_tasks = gt["per_task"][split_name]
            seen_tasks: set[str] = set()
            for r in tbl.rows:
                if not r:
                    continue
                m_t = TASK_KEY_RE.search(r[0])
                if m_t:
                    t_key = m_t.group(1)
                    if t_key in seen_tasks:
                        errors.append(
                            f"Per-task table ({split_name}, line {tbl.start_line}): duplicate task {t_key}"
                        )
                        continue
                    seen_tasks.add(t_key)
                    if t_key not in expected_tasks:
                        errors.append(
                            f"Per-task table ({split_name}, line {tbl.start_line}): unknown task {t_key}"
                        )
                        continue
                    t_gt = expected_tasks[t_key]
                    for c_idx, (cond, m_key) in enumerate(col_specs):
                        if c_idx == 0 or m_key is None:
                            continue
                        ctx = f"Per-task table ({split_name}, line {tbl.start_line}) [{t_key}] col {tbl.headers[c_idx]!r}"
                        cell = r[c_idx]
                        if m_key == "iids" and cond is None:
                            got_iids = [int(x) for x in re.findall(r"[+-]?\d+", _strip_md(cell))]
                            if got_iids != t_gt["iids"]:
                                errors.append(
                                    f"{ctx}: expected instance IDs {t_gt['iids']}, got {got_iids} in {cell!r}"
                                )
                        elif cond in ("noskills", "skills", "delta"):
                            _verify_aggregate_metric_cell(
                                m_key, cond, cell, t_gt[cond], ctx, errors, split_name=split_name
                            )
                else:
                    # Summary / Aggregate bottom row inside Per-Task table
                    r0_low = _strip_md(r[0]).lower()
                    if any(w in r0_low for w in ("aggregate", "total", "mean")):
                        for c_idx, (cond, m_key) in enumerate(col_specs):
                            if c_idx == 0 or m_key is None:
                                continue
                            ctx = f"Per-task summary row ({split_name}, line {tbl.start_line}) col {tbl.headers[c_idx]!r}"
                            if m_key == "iids" and cond is None:
                                s_iids = _strip_md(r[c_idx])
                                if s_iids not in ("—", "-", "N/A", ""):
                                    got_nums = [int(x) for x in re.findall(r"[+-]?\d+", s_iids)]
                                    exp_eps = gt["aggregates"][(split_name, "noskills")]["episodes"]
                                    if got_nums != [exp_eps]:
                                        errors.append(
                                            f"{ctx}: expected {exp_eps} paired episodes, got {got_nums} in {r[c_idx]!r}"
                                        )
                                continue
                            if cond not in ("noskills", "skills", "delta"):
                                continue
                            _verify_aggregate_metric_cell(
                                m_key,
                                cond,
                                r[c_idx],
                                gt["aggregates"][(split_name, cond)],
                                ctx,
                                errors,
                                split_name=split_name,
                            )

            missing_tasks = sorted(set(P.IF_TASKS) - seen_tasks)
            if missing_tasks:
                errors.append(
                    f"Per-task table ({split_name}, line {tbl.start_line}) missing tasks: {missing_tasks}"
                )
            if has_both_e2e_cols:
                verified_per_task_splits.add(split_name)

    for req_split in ("test", "train"):
        if req_split not in verified_per_task_splits:
            errors.append(f"Report missing 10-task Per-Task performance table for split={req_split!r}")
    if "test" not in verified_pair_splits:
        errors.append("Report missing Paired Held-Out Test episode breakdown table (split='test')")
    if require_all_live_tables:
        if not verified_split_spec:
            errors.append(
                "Report missing 10-task Disjoint Stratified Split Specification table (Table 1.2)"
            )
        if "train" not in verified_pair_splits:
            errors.append(
                "Report missing Paired Training Split episode breakdown table (split='train', Table 2.5)"
            )


def _verify_split_spec_table(tbl: MarkdownTable, errors: list[str]) -> None:
    hdr_low = [_strip_md(h).lower() for h in tbl.headers]
    eval_scene_col = next(
        (i for i, h in enumerate(hdr_low) if "eval scene" in h or "eval_task" in h), None
    )
    sub_task_col = next(
        (i for i, h in enumerate(hdr_low) if "sub-task" in h or "sub_task" in h), None
    )
    dataset_col = next((i for i, h in enumerate(hdr_low) if "dataset" in h), None)
    tot_col = next((i for i, h in enumerate(hdr_low) if "total" in h), None)
    tr_col = next(
        (
            i
            for i, h in enumerate(hdr_low)
            if re.search(r"\btrain(?:ing)?\b", h) and "pass" not in h and "id" not in h
        ),
        None,
    )
    va_col = next(
        (
            i
            for i, h in enumerate(hdr_low)
            if re.search(r"\bval(?:idation)?\b", h) and "pass" not in h and "id" not in h
        ),
        None,
    )
    te_col = next(
        (
            i
            for i, h in enumerate(hdr_low)
            if re.search(r"\btest\b", h) and "pass" not in h and "id" not in h
        ),
        None,
    )
    tr_pass_col = next(
        (i for i, h in enumerate(hdr_low) if "train" in h and ("pass" in h or "id" in h)), None
    )
    te_pass_col = next(
        (i for i, h in enumerate(hdr_low) if "test" in h and ("pass" in h or "id" in h)), None
    )

    exp_tot_sum = sum(int(P.TASKS[t]["num_instances"]) for t in P.IF_TASKS)
    exp_tr_sum = sum(len(P.allowed_instances(t, "train")) for t in P.IF_TASKS)
    exp_va_sum = sum(len(P.allowed_instances(t, "val")) for t in P.IF_TASKS)
    exp_te_sum = sum(len(P.allowed_instances(t, "test")) for t in P.IF_TASKS)
    exp_tr_pass_sum = sum(len(P.IF_STRATIFIED_EVAL_INSTANCES["train"][t]) for t in P.IF_TASKS)
    exp_te_pass_sum = sum(len(P.IF_STRATIFIED_EVAL_INSTANCES["test"][t]) for t in P.IF_TASKS)

    seen: set[str] = set()
    for r in tbl.rows:
        m_t = TASK_KEY_RE.search(r[0]) if r else None
        if m_t:
            t_key = m_t.group(1)
            if t_key in seen:
                errors.append(f"Split table (line {tbl.start_line}): duplicate task {t_key}")
                continue
            seen.add(t_key)
            if t_key not in P.TASKS:
                errors.append(f"Split table (line {tbl.start_line}): unknown task {t_key}")
                continue
            meta = P.TASKS[t_key]
            ctx = f"Split table (line {tbl.start_line}) [{t_key}]"
            if eval_scene_col is not None and _strip_md(r[eval_scene_col]) != str(meta["eval_task"]):
                errors.append(
                    f"{ctx} Eval Scene: expected {meta['eval_task']!r}, got {r[eval_scene_col]!r}"
                )
            if sub_task_col is not None and _strip_md(r[sub_task_col]) != str(meta["sub_task"]):
                errors.append(
                    f"{ctx} Sub-Task: expected {meta['sub_task']!r}, got {r[sub_task_col]!r}"
                )
            if dataset_col is not None and _strip_md(r[dataset_col]) != str(meta["dataset"]):
                errors.append(
                    f"{ctx} Dataset Folder: expected {meta['dataset']!r}, got {r[dataset_col]!r}"
                )
            if tot_col is not None:
                _check_int_cell(r[tot_col], int(meta["num_instances"]), f"{ctx} Total", errors)
            if tr_col is not None:
                _check_int_cell(
                    r[tr_col], len(P.allowed_instances(t_key, "train")), f"{ctx} Train", errors
                )
            if va_col is not None:
                _check_int_cell(
                    r[va_col], len(P.allowed_instances(t_key, "val")), f"{ctx} Val", errors
                )
            if te_col is not None:
                _check_int_cell(
                    r[te_col], len(P.allowed_instances(t_key, "test")), f"{ctx} Test", errors
                )
            if tr_pass_col is not None:
                got_tr_ids = [int(x) for x in re.findall(r"-?\d+", _strip_md(r[tr_pass_col]))]
                exp_tr_ids = list(P.IF_STRATIFIED_EVAL_INSTANCES["train"][t_key])
                if got_tr_ids != exp_tr_ids:
                    errors.append(
                        f"{ctx} Train Pass IDs: expected {exp_tr_ids}, got {got_tr_ids} in {r[tr_pass_col]!r}"
                    )
            if te_pass_col is not None:
                got_te_ids = [int(x) for x in re.findall(r"-?\d+", _strip_md(r[te_pass_col]))]
                exp_te_ids = list(P.IF_STRATIFIED_EVAL_INSTANCES["test"][t_key])
                if got_te_ids != exp_te_ids:
                    errors.append(
                        f"{ctx} Held-Out Test Pass IDs: expected {exp_te_ids}, got {got_te_ids} in {r[te_pass_col]!r}"
                    )
        elif r and any(w in _strip_md(r[0]).lower() for w in ("total", "sum")):
            ctx = f"Split table total row (line {tbl.start_line})"
            if tot_col is not None:
                _check_int_cell(r[tot_col], exp_tot_sum, f"{ctx} Total", errors)
            if tr_col is not None:
                _check_int_cell(r[tr_col], exp_tr_sum, f"{ctx} Train", errors)
            if va_col is not None:
                _check_int_cell(r[va_col], exp_va_sum, f"{ctx} Val", errors)
            if te_col is not None:
                _check_int_cell(r[te_col], exp_te_sum, f"{ctx} Test", errors)
            if tr_pass_col is not None:
                _check_int_cell(r[tr_pass_col], exp_tr_pass_sum, f"{ctx} Train Pass Total", errors)
            if te_pass_col is not None:
                _check_int_cell(
                    r[te_pass_col], exp_te_pass_sum, f"{ctx} Held-Out Test Pass Total", errors
                )

    missing = sorted(set(P.IF_TASKS) - seen)
    if missing:
        errors.append(f"Split table (line {tbl.start_line}) missing tasks: {missing}")


def _verify_skills_inventory_and_freeze(
    md_text: str,
    tables: list[MarkdownTable],
    gt: dict[str, Any],
    errors: list[str],
) -> None:
    inv_tables = [t for t in tables if _is_skill_inventory_table(t)]
    if not inv_tables:
        errors.append("Report missing 10-Skill Cryptographic Inventory table")
    else:
        tbl = inv_tables[0]
        hdr_low = [_strip_md(h).lower() for h in tbl.headers]
        lines_col = next((i for i, h in enumerate(hdr_low) if "line" in h and "char" not in h), None)
        chars_col = next((i for i, h in enumerate(hdr_low) if "char" in h), None)
        prov_col = next((i for i, h in enumerate(hdr_low) if "provenance" in h), None)
        sha_col = next(
            (i for i, h in enumerate(hdr_low) if "sha-256" in h or "sha256" in h or "digest" in h),
            None,
        )
        if lines_col is None or sha_col is None:
            errors.append(
                f"Skill inventory table (line {tbl.start_line}) must include Lines and SHA-256 columns"
            )
        else:
            seen_skills: set[str] = set()
            expected_inv = gt["skills_inventory"]
            for r in tbl.rows:
                joined = " ".join(r)
                m_t = TASK_KEY_RE.search(joined)
                m_f = SKILL_FILENAME_RE.search(joined)
                if m_t and m_f:
                    t_key = m_t.group(1)
                    if t_key not in P.TASKS:
                        errors.append(
                            f"Skill inventory table (line {tbl.start_line}): unknown task {t_key!r}"
                        )
                        continue
                    expected_fname = f"{P.TASKS[t_key]['sub_task']}.md"
                    if expected_fname != m_f.group(1):
                        errors.append(
                            f"Skill inventory table (line {tbl.start_line}): task {t_key!r} "
                            f"does not match skill file {m_f.group(1)!r} (expected {expected_fname!r})"
                        )
                        continue
                    fname = m_f.group(1)
                elif m_f:
                    fname = m_f.group(1)
                elif m_t:
                    if m_t.group(1) not in P.TASKS:
                        errors.append(
                            f"Skill inventory table (line {tbl.start_line}): unknown task {m_t.group(1)!r}"
                        )
                        continue
                    fname = f"{P.TASKS[m_t.group(1)]['sub_task']}.md"
                else:
                    continue

                if fname in seen_skills:
                    errors.append(f"Skill inventory table (line {tbl.start_line}): duplicate {fname}")
                    continue
                seen_skills.add(fname)
                if fname not in expected_inv:
                    errors.append(f"Skill inventory table (line {tbl.start_line}): unexpected {fname}")
                    continue

                sk_gt = expected_inv[fname]
                ctx = f"Skill inventory table (line {tbl.start_line}) [{fname}]"
                _check_int_cell(r[lines_col], sk_gt["lines"], f"{ctx} Lines", errors)
                if chars_col is not None:
                    _check_int_cell(r[chars_col], sk_gt["max_line_chars"], f"{ctx} Max Chars", errors)
                if prov_col is not None:
                    p_txt = _strip_md(r[prov_col])
                    exp_eps = sk_gt.get("ep_counts") or []
                    exp_dms = sk_gt.get("demo_counts") or []
                    m_ep_rng = re.search(
                        r"(\d+)(?:\s*(?:\.\.|-|–)\s*(\d+))?\s*(?:eps?|episodes?|runs?)\b",
                        p_txt,
                        re.I,
                    )
                    if exp_eps:
                        if not m_ep_rng:
                            errors.append(
                                f"{ctx} Provenance: missing episode count citation in {r[prov_col]!r}"
                            )
                        else:
                            got_ep_rng = (
                                int(m_ep_rng.group(1)),
                                int(m_ep_rng.group(2) or m_ep_rng.group(1)),
                            )
                            exp_ep_rng = (min(exp_eps), max(exp_eps))
                            if got_ep_rng != exp_ep_rng:
                                errors.append(
                                    f"{ctx} Provenance: episode count range expected {exp_ep_rng}, got {got_ep_rng} in {r[prov_col]!r}"
                                )
                    m_dm_rng = re.search(
                        r"(\d+)(?:\s*(?:\.\.|-|–)\s*(\d+))?\s*demos?\b", p_txt, re.I
                    )
                    if exp_dms:
                        if not m_dm_rng:
                            errors.append(
                                f"{ctx} Provenance: missing demo count citation in {r[prov_col]!r}"
                            )
                        else:
                            got_dm_rng = (
                                int(m_dm_rng.group(1)),
                                int(m_dm_rng.group(2) or m_dm_rng.group(1)),
                            )
                            exp_dm_rng = (min(exp_dms), max(exp_dms))
                            if got_dm_rng != exp_dm_rng:
                                errors.append(
                                    f"{ctx} Provenance: demo count range expected {exp_dm_rng}, got {got_dm_rng} in {r[prov_col]!r}"
                                )

                sha_clean = _strip_md(r[sha_col]).strip()
                m_tok = re.search(r"([0-9a-zA-Z]+)", sha_clean)
                if not m_tok or not re.fullmatch(r"[0-9a-fA-F]+", m_tok.group(1)):
                    errors.append(f"{ctx} SHA-256: invalid hex digest in {r[sha_col]!r}")
                else:
                    got_hex = m_tok.group(1).lower()
                    has_ellipsis = "…" in sha_clean or "..." in sha_clean
                    if len(got_hex) == 64:
                        if got_hex != sk_gt["sha256"]:
                            errors.append(
                                f"{ctx} SHA-256: expected {sk_gt['sha256']}, got {got_hex}"
                            )
                    elif (has_ellipsis and len(got_hex) >= 12) or (12 <= len(got_hex) <= 16):
                        if not sk_gt["sha256"].startswith(got_hex):
                            errors.append(
                                f"{ctx} SHA-256: expected prefix of {sk_gt['sha256']}, got {got_hex}"
                            )
                    else:
                        errors.append(
                            f"{ctx} SHA-256: expected full 64-hex digest {sk_gt['sha256']}, got {got_hex!r}"
                        )

            missing_sk = sorted(set(expected_inv) - seen_skills)
            if missing_sk:
                errors.append(
                    f"Skill inventory table (line {tbl.start_line}) missing skills: {missing_sk}"
                )

    m_sha = gt["manifest_sha256"].lower()
    f_sha = gt["freeze_sha256"].lower()
    md_low = md_text.lower()
    if m_sha not in md_low and m_sha[:12] not in md_low:
        errors.append(f"Report does not cite manifest.json SHA-256 ({m_sha})")
    for m_cite in re.finditer(
        r"(?:manifest\.json[^.\n;]{0,50}?(?:sha-?256\s*[:=]\s*)?|manifest_sha256\s*[:=]\s*)[`'\"*]*([0-9a-f]{12,64})\b",
        md_low,
    ):
        cited = m_cite.group(1)
        if (len(cited) == 64 and cited != m_sha) or not m_sha.startswith(cited):
            errors.append(
                f"Report cites mismatched manifest.json SHA-256 {cited!r} (expected {m_sha})"
            )
    for m_cite_raw in re.finditer(
        r"(?:manifest\.json[^.\n;]{0,40}?sha-?256\s*[:=]\s*|manifest_sha256\s*[:=]\s*)[`'\"*]*([0-9a-z]{12,70})\b",
        md_low,
    ):
        cited_raw = m_cite_raw.group(1)
        if not re.fullmatch(r"[0-9a-f]+", cited_raw) or (
            len(cited_raw) not in (12, 16, 64) or not m_sha.startswith(cited_raw)
        ):
            errors.append(
                f"Report cites invalid manifest.json SHA-256 {cited_raw!r} (expected {m_sha})"
            )

    # Verify every geniesim_if_manifest_freeze.json SHA-256 citation when present (optional if omitted)
    for m_fcite in re.finditer(
        r"(?:geniesim_if_manifest_freeze\.json[^.\n;]{0,50}?(?:sha-?256\s*[:=]\s*)?|freeze(?:_json)?_sha256\s*[:=]\s*)[`'\"*]*([0-9a-f]{12,64})\b",
        md_low,
    ):
        cited_f = m_fcite.group(1)
        if cited_f != f_sha:
            errors.append(
                f"Report cites mismatched geniesim_if_manifest_freeze.json SHA-256 {cited_f!r} (expected {f_sha})"
            )
    for m_fcite_raw in re.finditer(
        r"(?:geniesim_if_manifest_freeze\.json[^.\n;]{0,40}?sha-?256\s*[:=]\s*|freeze(?:_json)?_sha256\s*[:=]\s*)[`'\"*]*([0-9a-z]{12,70})\b",
        md_low,
    ):
        cited_fraw = m_fcite_raw.group(1)
        if cited_fraw != f_sha:
            errors.append(
                f"Report cites invalid geniesim_if_manifest_freeze.json SHA-256 {cited_fraw!r} (expected {f_sha})"
            )

    frz_utc = gt["frozen_at_utc"]
    if frz_utc:
        if frz_utc not in md_text:
            errors.append(f"Report does not cite pre-test frozen_at_utc timestamp {frz_utc!r}")
        for frz_pat in (
            r"frozen_at_utc[*`'\"\s:=]+([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z)",
            r"\bfrozen\s+at\s+(?:[*`'\"]+|frozen_at_utc[*`'\"\s:=]+)*([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z)",
            r"\blocked\b[^\n;]{0,200}?\bat\s+[*`'\"]*([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z)",
            r"([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z)[*`'\")\s]{0,24}(?:and\s+wrote\s+|\()[`'\"]*(?:runs/)?geniesim_if_manifest_freeze\.json",
        ):
            for m_ts in re.finditer(frz_pat, md_text, re.I):
                got_ts = m_ts.group(1)
                if got_ts != frz_utc:
                    errors.append(
                        f"Report cites mismatched pre-test freeze timestamp {got_ts!r} (expected {frz_utc!r})"
                    )


_PROSE_SOLVE_TRANSITION_RE = re.compile(
    r"solve\s+rate[^;\n]{0,80}?"
    r"(?:from\s+)?([+-]?\d+)\s*/\s*(\d+)"
    r"(?:\s*\(\s*([+-]?\d+(?:\.\d+)?)\s*%\s*\))?"
    r"\s*(?:\bto\b|->|→)\s*"
    r"([+-]?\d+)\s*/\s*(\d+)"
    r"(?:\s*\(\s*([+-]?\d+(?:\.\d+)?)\s*%)?",
    re.IGNORECASE,
)


def _verify_prose_solve_transitions(
    md_text: str,
    gt_agg: dict[tuple[str, str], dict[str, Any]],
    errors: list[str],
) -> None:
    """Verify executive-summary / [!IMPORTANT] prose solve-rate transitions against ground truth."""
    in_fence = False
    for line_no, raw_ln in enumerate(md_text.splitlines(), start=1):
        stripped = raw_ln.strip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if in_fence or not stripped or stripped.startswith("|"):
            continue
        clean_ln = _strip_md(stripped)
        for sent in re.split(r"\.\s+(?=[A-Z*`>\[])", clean_ln):
            if "g2op_manip" in sent.lower():
                continue
            for m in _PROSE_SOLVE_TRANSITION_RE.finditer(sent):
                k1, n1 = int(m.group(1)), int(m.group(2))
                p1_raw = m.group(3)
                k2, n2 = int(m.group(4)), int(m.group(5))
                p2_raw = m.group(6)

                local_before = sent[max(0, m.start() - 160) : m.start()].lower()
                best_pos = -1
                sp_target: str | None = None
                for sp_cand, pat in (
                    (
                        "test",
                        r"\bheld[- ]out\b|\bsplit\s*=\s*['\"]?test['\"]?\b|\bseed\s*=\s*1\b(?!\d)|\btest\s+split\b|\btest\b",
                    ),
                    (
                        "train",
                        r"\bsplit\s*=\s*['\"]?train['\"]?\b|\bseed\s*=\s*100\b|\btrain(?:ing)?\s+split\b|\btrain(?:ing)?\b",
                    ),
                    (
                        "combined",
                        r"\bcombined\b|\ball\s+splits\b|\ball\s+\d+\s+paired\s+episodes\b|\b\d+\s+total\s+rollouts\b",
                    ),
                ):
                    for m_sp in re.finditer(pat, local_before):
                        if m_sp.end() > best_pos:
                            best_pos = m_sp.end()
                            sp_target = sp_cand

                if sp_target is None:
                    comb_eps = gt_agg[("combined", "noskills")]["episodes"]
                    test_eps = gt_agg[("test", "noskills")]["episodes"]
                    if n1 == comb_eps and n2 == comb_eps:
                        sp_target = "combined"
                    elif n1 == test_eps and n2 == test_eps:
                        sp_target = "test"
                if sp_target is None or (sp_target, "noskills") not in gt_agg:
                    continue

                exp_no = gt_agg[(sp_target, "noskills")]
                exp_sk = gt_agg[(sp_target, "skills")]
                if (k1, n1) != (exp_no["solved"], exp_no["episodes"]) or (k2, n2) != (
                    exp_sk["solved"],
                    exp_sk["episodes"],
                ):
                    errors.append(
                        f"Prose {sp_target} solve-rate transition mismatch at line {line_no}: "
                        f"expected {exp_no['solved']}/{exp_no['episodes']} -> {exp_sk['solved']}/{exp_sk['episodes']}, "
                        f"got {k1}/{n1} -> {k2}/{n2} in {m.group(0)!r}"
                    )
                if p1_raw is not None:
                    tol1 = _float_tol_for_token(p1_raw)
                    if abs(float(p1_raw) - exp_no["solve_rate_pct"]) > tol1:
                        errors.append(
                            f"Prose {sp_target} noskills solve-rate pct mismatch at line {line_no}: "
                            f"expected {exp_no['solve_rate_pct']:.2f}%, got {p1_raw}% in {m.group(0)!r}"
                        )
                if p2_raw is not None:
                    tol2 = _float_tol_for_token(p2_raw)
                    if abs(float(p2_raw) - exp_sk["solve_rate_pct"]) > tol2:
                        errors.append(
                            f"Prose {sp_target} skills solve-rate pct mismatch at line {line_no}: "
                            f"expected {exp_sk['solve_rate_pct']:.2f}%, got {p2_raw}% in {m.group(0)!r}"
                        )


def verify_report(
    report_path: Path,
    *,
    repo_root: Path | None = None,
    runs_root: Path | None = None,
    skills_dir: Path | None = None,
    manifest_path: Path | None = None,
    freeze_json: Path | None = None,
    ground_truth: dict[str, Any] | None = None,
    require_all_live_tables: bool = False,
) -> list[str]:
    """Verify every metric and cryptographic digest in `report_path` against disk ground truth."""
    if not report_path.is_file():
        return [f"report file does not exist: {report_path}"]

    try:
        gt = (
            ground_truth
            if ground_truth is not None
            else load_ground_truth(
                repo_root=repo_root,
                runs_root=runs_root,
                skills_dir=skills_dir,
                manifest_path=manifest_path,
                freeze_json=freeze_json,
            )
        )
    except Exception as exc:  # noqa: BLE001
        return [f"ground-truth validation failed: {exc}"]

    md_text = report_path.read_text(encoding="utf-8")
    tables = extract_markdown_tables(md_text)
    if not tables:
        return [f"{report_path}: no Markdown tables found in report"]

    errors: list[str] = []
    for tbl in tables:
        for ln_no, got_cols, raw_row in tbl.malformed_rows:
            errors.append(
                f"Table at line {tbl.start_line}: malformed pipe row at line {ln_no} has {got_cols} cells, "
                f"expected {len(tbl.headers)}: {raw_row!r}"
            )
    _verify_aggregate_tables(tables, gt["aggregates"], errors)
    _verify_per_task_and_pair_tables(
        tables, gt, errors, require_all_live_tables=require_all_live_tables
    )
    _verify_skills_inventory_and_freeze(md_text, tables, gt, errors)
    _verify_prose_solve_transitions(md_text, gt["aggregates"], errors)
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Verify hexashell_geniesim_if_report.md against runs/**/result.json, manifest.json, and freeze attestation."
    )
    ap.add_argument(
        "--repo-root",
        "--root",
        dest="repo_root",
        type=Path,
        default=None,
        help="Repository root (default: GENIESIM_IF_REPO_ROOT or parent of scripts/).",
    )
    ap.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Markdown report path (default: <repo-root>/hexashell_geniesim_if_report.md).",
    )
    ap.add_argument(
        "--runs-root",
        "--runs-dir",
        dest="runs_root",
        type=Path,
        default=None,
        help="Runs directory (default: <repo-root>/runs).",
    )
    ap.add_argument(
        "--skills-dir",
        type=Path,
        default=None,
        help="Skills directory (default: <repo-root>/skills/geniesim).",
    )
    ap.add_argument(
        "--manifest",
        dest="manifest_path",
        type=Path,
        default=None,
        help="Manifest JSON path (default: <skills-dir>/manifest.json).",
    )
    ap.add_argument(
        "--freeze-json",
        type=Path,
        default=None,
        help="Pre-test freeze JSON path (default: <runs-root>/geniesim_if_manifest_freeze.json).",
    )
    ap.add_argument(
        "--require-all-live-tables",
        action="store_true",
        help="Require auxiliary Table 1.2 (Split Spec) and Table 2.5 (Paired Train) in addition to the 5 core tables.",
    )
    args = ap.parse_args(argv)

    root = (args.repo_root if args.repo_root is not None else default_repo_root()).absolute()
    rroot = (args.runs_root if args.runs_root is not None else root / "runs").absolute()
    sdir = (args.skills_dir if args.skills_dir is not None else root / "skills" / "geniesim").absolute()
    mpath = (args.manifest_path if args.manifest_path is not None else sdir / "manifest.json").absolute()
    fpath = (
        args.freeze_json if args.freeze_json is not None else rroot / "geniesim_if_manifest_freeze.json"
    ).absolute()
    report_path = (
        args.report if args.report is not None else root / "hexashell_geniesim_if_report.md"
    ).absolute()

    errors = verify_report(
        report_path,
        repo_root=root,
        runs_root=rroot,
        skills_dir=sdir,
        manifest_path=mpath,
        freeze_json=fpath,
        require_all_live_tables=bool(args.require_all_live_tables),
    )
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1

    print(
        f"OK: verified {report_path} against {rroot}, {mpath}, and {fpath} "
        "(100% aggregate, per-task, paired-episode, and 10-skill SHA-256 parity)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
