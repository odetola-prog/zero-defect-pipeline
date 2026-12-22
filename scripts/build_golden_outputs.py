#!/usr/bin/env python3
"""Deterministic Tracker-Ready Exporter for `golden-rubric` deliverables.

Given a task specification (`TASK.md`) and a verified `deliverable/` directory
containing `deliverable.md`, `rubric.json`, `verify.py` (and optional `grounding.json`),
this script deterministically generates:
1. `golden_solution.txt` — 100% pure ASCII plain text (zero LaTeX or Unicode symbols)
   containing Golden Solution + Verification Record + Verification Script + Verification Results.
2. `score_summary.txt` — Compact 5-line score summary:
     Shape - <A|B|C>
     Raw Baseline Score - <int>
     Total Possible Score - <int>
     Check 1: Golden scores 100%? - <Yes|No>
     Check 2: Baseline score (0 to 100) - <0..100>
3. `tracker_aggregate.md` — Complete 20-field aggregated tracker document with 100% pure
   ASCII Golden Solution and Notes.
4. `tracker_row.tsv` — Single-row TSV with all 20 exact columns for 1-click sheet import.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path
from typing import Any

UNICODE_TO_ASCII: dict[str, str] = {
    "\u2014": ", ",    # em dash -> comma separator (no ASCII em dashes)
    "\u2013": "-",     # en dash
    "\u2212": "-",     # minus sign
    "\u00d7": "x",     # multiplication sign
    "\u00f7": "/",     # division sign
    "\u2264": "<=",    # <=
    "\u2265": ">=",    # >=
    "\u2260": "!=",    # !=
    "\u2248": "~=",    # approx
    "\u2192": "->",    # right arrow
    "\u2190": "<-",    # left arrow
    "\u21d2": "=>",    # double right arrow
    "\u2018": "'",     # left single quote
    "\u2019": "'",     # right single quote
    "\u201c": '"',     # left double quote
    "\u201d": '"',     # right double quote
    "\u2026": "...",   # ellipsis
    "\u00a0": " ",     # non-breaking space
    "\u2022": "-",     # bullet
    "\u221a": "sqrt",  # square root
    "\u221e": "inf",   # infinity
    "\u03c0": "pi",
    "\u03bc": "mu",
    "\u03c3": "sigma",
    "\u03b1": "alpha",
    "\u03b2": "beta",
    "\u03b3": "gamma",
    "\u03c4": "tau",
}

LATEX_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\\text\{([^}]*)\}"), r"\1"),
    (re.compile(r"\\mathrm\{([^}]*)\}"), r"\1"),
    (re.compile(r"\\frac\{([^}]*)\}\{([^}]*)\}"), r"(\1)/(\2)"),
    (re.compile(r"\\sqrt\{([^}]*)\}"), r"sqrt(\1)"),
    (re.compile(r"\\left|\\right"), ""),
    (re.compile(r"\\approx"), "~="),
    (re.compile(r"\\times"), "x"),
    (re.compile(r"\\leq|\\le\b"), "<="),
    (re.compile(r"\\geq|\\ge\b"), ">="),
    (re.compile(r"\\neq|\\ne\b"), "!="),
    (re.compile(r"\\rightarrow|\\to\b"), "->"),
]

TRACKER_COLUMNS = (
    "UID",
    "Category",
    "Prompt (full text incl. code)",
    "Sub category",
    "Model Result",
    "Has code",
    "Failure Note",
    "Model Output",
    "Expected Results",
    "Source (URL / repo path)",
    "Difficulty",
    "Shape (A/B/C)",
    "Golden Solution",
    "Grounding",
    "Rubric",
    "Raw Baseline Score",
    "Total Possible Score",
    "Check 1: Golden scores 100%?",
    "Check 2: Baseline score (0 to 100)",
    "Notes",
)


def to_pure_ascii(text: str, strip_latex: bool = True, strip_markdown_emphasis: bool = False) -> str:
    """Convert text to strict 7-bit printable ASCII with zero Unicode or LaTeX."""
    out = text
    for uni, asc in UNICODE_TO_ASCII.items():
        out = out.replace(uni, asc)
    if strip_latex:
        for pat, repl in LATEX_PATTERNS:
            out = pat.sub(repl, out)
        # Strip inline/display math delimiters $...$ and \(...\) / \[...\]
        out = re.sub(r"\$\$(.*?)\$\$", r"\1", out, flags=re.DOTALL)
        out = re.sub(r"\\\((.*?)\\\)", r"\1", out, flags=re.DOTALL)
        out = re.sub(r"\\\[(.*?)\\\]", r"\1", out, flags=re.DOTALL)
    if strip_markdown_emphasis:
        out = re.sub(r"\*\*([^*]+)\*\*", r"\1", out)
        out = re.sub(r"\*([^*\n]+)\*", r"\1", out)
    # Remove any remaining non-ASCII bytes defensively
    out = out.encode("ascii", errors="ignore").decode("ascii")
    return out


def _extract_meta(text: str, label_variants: tuple[str, ...]) -> str:
    for label in label_variants:
        pat = re.compile(
            rf"(?:^|\n)\s*(?:[-*]\s*)?(?:\*\*)?{re.escape(label)}(?:\s*:\s*\*\*|\*\*\s*:|\s*:)\s*`?([^\n`]+?)`?(?:\s*\([^)]*\))?(?:\n|$)",
            re.IGNORECASE,
        )
        m = pat.search(text)
        if m:
            return m.group(1).strip().strip("`")
    return ""


def _extract_section(md: str, heading_regex: str) -> str:
    heading_pat = re.compile(rf"^(##+)\s+{heading_regex}\s*$", flags=re.IGNORECASE)
    lines = md.splitlines()
    in_fence = False
    start_idx = -1
    start_level = 0
    for idx, ln in enumerate(lines):
        stripped = ln.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = heading_pat.match(ln)
        if m:
            start_idx = idx + 1
            start_level = len(m.group(1))
            break
    if start_idx == -1:
        return ""

    end_idx = len(lines)
    in_fence = False
    next_heading_pat = re.compile(rf"^#{{1,{start_level}}}\s+")
    for idx in range(start_idx, len(lines)):
        stripped = lines[idx].strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if next_heading_pat.match(lines[idx]):
            end_idx = idx
            break

    body = "\n".join(lines[start_idx:end_idx]).strip()
    body = re.sub(r"\n---\s*$", "", body)
    return body.strip()


def _extract_first_fenced_block(section_text: str) -> str:
    m = re.search(r"```[a-zA-Z0-9_-]*\n(.*?)```", section_text, flags=re.DOTALL)
    return m.group(1).strip() if m else section_text.strip()


def _extract_blockquote_or_text(section_text: str) -> str:
    lines = []
    for ln in section_text.splitlines():
        if ln.startswith("> "):
            lines.append(ln[2:])
        elif ln.strip() == ">":
            lines.append("")
        else:
            lines.append(ln)
    return "\n".join(lines).strip()


def _parse_check_table(section_text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ln in section_text.splitlines():
        if not ln.strip().startswith("|"):
            continue
        cells = [c.strip().strip("`") for c in ln.strip().strip("|").split("|")]
        if len(cells) < 4:
            continue
        if cells[0].lower() in ("id", "---", ":---") or set(cells[0]) <= {"-", ":"}:
            continue
        try:
            weight = int(cells[1])
        except ValueError:
            continue
        req = cells[2].lower() == "true"
        result = cells[3].upper()
        why = cells[4] if len(cells) > 4 else ""
        rows.append({"id": cells[0], "weight": weight, "required": req, "result": result, "why": why})
    return rows


def _normalize_shape(raw_shape: str) -> str:
    s = raw_shape.strip().upper()
    if s.startswith("A"):
        return "A"
    if s.startswith("B"):
        return "B"
    if s.startswith("C1"):
        return "C1"
    if s.startswith("C2"):
        return "C2"
    if s.startswith("C"):
        return "C"
    return raw_shape.strip()


def compute_scores(deliverable_md: str, rubric_items: list[dict[str, Any]]) -> dict[str, Any]:
    total_possible = sum(int(item["score"]) for item in rubric_items)

    c1_sec = _extract_section(deliverable_md, r"Check\s*1[^\n]*")
    c2_sec = _extract_section(deliverable_md, r"Check\s*2[^\n]*")
    c1_rows = _parse_check_table(c1_sec)
    c2_rows = _parse_check_table(c2_sec)

    # Check 1: Golden scores 100%?
    if c1_rows:
        c1_all_pass = all(r["result"] in ("PASS", "SKIP") for r in c1_rows)
        c1_earned = sum(r["weight"] for r in c1_rows if r["result"] == "PASS")
        c1_app = sum(r["weight"] for r in c1_rows if r["result"] != "SKIP")
        check1_100 = c1_all_pass and c1_app > 0 and c1_earned == c1_app
    else:
        check1_100 = bool(re.search(r"100(?:\.0)?%", c1_sec))

    # Check 2: Baseline raw & post-gate score (0..100)
    if c2_rows:
        raw_baseline = sum(r["weight"] for r in c2_rows if r["result"] == "PASS")
        applicable_den = sum(r["weight"] for r in c2_rows if r["result"] != "SKIP")
        failed_required = any(r["required"] and r["result"] == "FAIL" for r in c2_rows)
        if failed_required or applicable_den == 0:
            check2_score = 0
        else:
            check2_score = round(100.0 * raw_baseline / applicable_den)
    else:
        raw_baseline = 0
        check2_score = 0

    return {
        "raw_baseline_score": raw_baseline,
        "total_possible_score": total_possible,
        "check1_golden_100": "Yes" if check1_100 else "No",
        "check2_baseline_score_0_100": check2_score,
    }


def build_golden_outputs(task_md_path: Path, deliverable_dir: Path) -> dict[str, Any]:
    task_md = task_md_path.read_text(encoding="utf-8") if task_md_path.is_file() else ""
    deliv_md_path = deliverable_dir / "deliverable.md"
    rubric_path = deliverable_dir / "rubric.json"
    grounding_path = deliverable_dir / "grounding.json"
    verify_py_path = deliverable_dir / "verify.py"

    deliv_md = deliv_md_path.read_text(encoding="utf-8")
    rubric_items = json.loads(rubric_path.read_text(encoding="utf-8"))
    rubric_raw = json.dumps(rubric_items, indent=2, ensure_ascii=True)
    grounding_raw = ""
    if grounding_path.is_file():
        grounding_raw = json.dumps(json.loads(grounding_path.read_text(encoding="utf-8")), indent=2, ensure_ascii=True)
    verify_py_text = verify_py_path.read_text(encoding="utf-8").strip() if verify_py_path.is_file() else ""

    # 1. Parse metadata from TASK.md / deliverable.md
    combined_meta = task_md + "\n" + deliv_md
    uid = _extract_meta(combined_meta, ("Task UID", "UID"))
    category = _extract_meta(combined_meta, ("Category",))
    sub_category = _extract_meta(combined_meta, ("Subcategory", "Sub category"))
    difficulty = _extract_meta(combined_meta, ("Difficulty",))
    has_code = _extract_meta(combined_meta, ("Prompt Has Starter Code", "Has code"))
    model_result = _extract_meta(combined_meta, ("Baseline Model Result", "Model Result"))
    source_url = _extract_meta(combined_meta, ("Upstream Source URL", "Source (URL / repo path)", "Source"))
    shape = _normalize_shape(_extract_meta(combined_meta, ("Answer Shape", "Shape (A/B/C)", "Shape")))

    prompt_text = _extract_first_fenced_block(_extract_section(task_md, r"(?:\d+\.\s*)?(?:Verbatim\s+)?Prompt[^\n]*"))

    # Prefer revised/corrected Expected Results and Failure Note in deliverable.md (per G-2.12);
    # fall back cleanly to TASK.md when no revision section is present.
    revised_expected_raw = _extract_section(
        deliv_md, r"(?:Revised|Corrected|Updated)\s+Expected\s+Results[^\n]*"
    )
    if not revised_expected_raw:
        revised_expected_raw = _extract_section(deliv_md, r"Expected\s+Results[^\n]*")
    expected_results_revised = bool(revised_expected_raw.strip())
    if expected_results_revised:
        expected_results = _extract_blockquote_or_text(_extract_first_fenced_block(revised_expected_raw))
    else:
        expected_results = _extract_blockquote_or_text(
            _extract_section(task_md, r"(?:\d+\.\s*)?(?:Verbatim\s+)?Expected\s+Results[^\n]*")
        )

    revised_failure_raw = _extract_section(
        deliv_md, r"(?:Revised|Corrected|Updated)\s+Failure\s+Note[^\n]*"
    )
    if not revised_failure_raw:
        revised_failure_raw = _extract_section(deliv_md, r"Failure\s+Note[^\n]*")
    failure_note_revised = bool(revised_failure_raw.strip())
    if failure_note_revised:
        failure_note = _extract_blockquote_or_text(_extract_first_fenced_block(revised_failure_raw))
    else:
        failure_note = _extract_blockquote_or_text(
            _extract_section(task_md, r"(?:\d+\.\s*)?(?:Verbatim\s+)?Failure\s+Note[^\n]*")
        )

    model_output = _extract_first_fenced_block(
        _extract_section(task_md, r"(?:\d+\.\s*)?(?:Verbatim\s+)?(?:Baseline\s+)?Model\s+(?:Failure\s+)?Output[^\n]*")
    )

    # 2. Extract Golden Solution + Verification Block + Observed Results -> golden_solution.txt (100% pure ASCII)
    golden_body = _extract_section(deliv_md, r"Golden\s+Solution")
    verif_section = _extract_section(deliv_md, r"Verification\s+Block")

    # Find 1-line Verification Record
    rec_match = re.search(
        r"Hardware:\s*.+\|\s*Software:\s*.+\|\s*Code:\s*.+\|\s*Command:\s*.+\|\s*Date:\s*\d{4}-\d{2}-\d{2}",
        verif_section,
    )
    verif_record = rec_match.group(0).strip() if rec_match else ""

    # Find verbatim observed output block inside Verification Block
    obs_section = _extract_section(deliv_md, r"Verbatim\s+Observed[^\n]*")
    if not obs_section:
        obs_section = _extract_section(deliv_md, r"Observed\s+(?:Output|Results)[^\n]*")
    obs_output = _extract_first_fenced_block(obs_section) if obs_section else ""

    golden_parts = [
        to_pure_ascii(golden_body, strip_latex=True, strip_markdown_emphasis=True),
        "",
        "========================================================================",
        "VERIFICATION BLOCK",
        "========================================================================",
    ]
    if verif_record:
        golden_parts.extend([to_pure_ascii(verif_record, strip_latex=True), ""])
    if verify_py_text:
        golden_parts.extend(
            [
                "--- Verification Script (verify.py) ---",
                to_pure_ascii(verify_py_text, strip_latex=False),
                "",
            ]
        )
    if obs_output:
        golden_parts.extend(
            [
                "--- Verification Results (Verbatim Observed Output) ---",
                to_pure_ascii(obs_output, strip_latex=False),
            ]
        )
    golden_solution_txt = "\n".join(golden_parts).strip() + "\n"

    # 3. Build score_summary.txt (exact 5-line format)
    scores = compute_scores(deliv_md, rubric_items)
    score_summary_txt = "\n".join(
        [
            f"Shape - {shape}",
            f"Raw Baseline Score - {scores['raw_baseline_score']}",
            f"Total Possible Score - {scores['total_possible_score']}",
            f"Check 1: Golden scores 100%? - {scores['check1_golden_100']}",
            f"Check 2: Baseline score (0 to 100) - {scores['check2_baseline_score_0_100']}",
        ]
    ) + "\n"

    # 4. Extract pure-ASCII Notes
    notes_raw = _extract_section(deliv_md, r"Tracker\s+Ready[^\n]*")
    if not notes_raw:
        notes_raw = _extract_section(deliv_md, r"Check\s*3[^\n]*")
    notes_ascii = to_pure_ascii(notes_raw, strip_latex=True, strip_markdown_emphasis=True)

    # 5. Build 20-field tracker_aggregate.md and tracker_row.tsv
    record: dict[str, str] = {
        "UID": uid,
        "Category": category,
        "Prompt (full text incl. code)": prompt_text,
        "Sub category": sub_category,
        "Model Result": model_result,
        "Has code": has_code,
        "Failure Note": failure_note,
        "Model Output": model_output,
        "Expected Results": expected_results,
        "Source (URL / repo path)": source_url,
        "Difficulty": difficulty,
        "Shape (A/B/C)": shape,
        "Golden Solution": golden_solution_txt.strip(),
        "Grounding": grounding_raw,
        "Rubric": rubric_raw,
        "Raw Baseline Score": str(scores["raw_baseline_score"]),
        "Total Possible Score": str(scores["total_possible_score"]),
        "Check 1: Golden scores 100%?": scores["check1_golden_100"],
        "Check 2: Baseline score (0 to 100)": str(scores["check2_baseline_score_0_100"]),
        "Notes": notes_ascii,
    }

    agg_lines = [f"# Aggregated Tracker Output - {uid}", ""]
    for col in TRACKER_COLUMNS:
        agg_lines.append(f"## {col}")
        val = record[col]
        fence = "````" if "```" in val else "```"
        if col in ("Grounding", "Rubric") and val:
            agg_lines.extend([f"{fence}json", val, fence, ""])
        elif "\n" in val or col in ("Prompt (full text incl. code)", "Model Output", "Golden Solution"):
            agg_lines.extend([f"{fence}text", val, fence, ""])
        else:
            agg_lines.extend([val, ""])
    tracker_agg_md = "\n".join(agg_lines).rstrip() + "\n"

    # Build 1-row TSV for direct Google Sheets paste
    tsv_buf = io.StringIO()
    writer = csv.writer(tsv_buf, delimiter="\t", lineterminator="\n")
    writer.writerow(list(TRACKER_COLUMNS))
    writer.writerow([record[col] for col in TRACKER_COLUMNS])
    tracker_row_tsv = tsv_buf.getvalue()

    # Write all generated files into deliverable_dir
    (deliverable_dir / "golden_solution.txt").write_text(golden_solution_txt, encoding="utf-8")
    (deliverable_dir / "score_summary.txt").write_text(score_summary_txt, encoding="utf-8")
    (deliverable_dir / "tracker_aggregate.md").write_text(tracker_agg_md, encoding="utf-8")
    (deliverable_dir / "tracker_row.tsv").write_text(tracker_row_tsv, encoding="utf-8")

    return {
        "uid": uid,
        "deliverable_dir": str(deliverable_dir),
        "generated_files": [
            "golden_solution.txt",
            "score_summary.txt",
            "tracker_aggregate.md",
            "tracker_row.tsv",
        ],
        "scores": scores,
        "expected_results_revised": expected_results_revised,
        "failure_note_revised": failure_note_revised,
        "golden_solution_pure_ascii": all(ord(c) < 128 for c in golden_solution_txt),
        "notes_pure_ascii": all(ord(c) < 128 for c in notes_ascii),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build pure-ASCII golden_solution.txt, score_summary.txt, tracker_aggregate.md, and tracker_row.tsv."
    )
    parser.add_argument("task_md", help="Path to TASK.md")
    parser.add_argument("deliverable_dir", help="Path to deliverable/ directory")
    args = parser.parse_args(argv)

    result = build_golden_outputs(Path(args.task_md).resolve(), Path(args.deliverable_dir).resolve())
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
