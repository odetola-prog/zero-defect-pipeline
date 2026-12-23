#!/usr/bin/env python3
"""Deterministic Version 2.0 (2026-12-17) CSAT Golden Solution, Grounding & Rubric QC Linter.

Enforces machine-verifiable clauses from inputs/GUIDELINES.md:
- G-1.1: Ban internal code `v7e`
- G-1.3: Ban deprecated `torch_xla`, `xm.*`, and legacy `XLA_USE_BF16` in new code
- G-2.9: Verify 1-line Verification Record format in deliverable.md
- G-2.10: Ban Nexus KB paths across Golden Solution, Grounding, and Rubric
- G-3.2 / G-3.3 / G-3.4: Validate Grounding JSON braces, pinned primary URLs (no /blob/main/), 2-3 facts
- G-3.5 / G-3.6: Mandatory negative gnd-XX hallucination item, single tag on Grounding, zero filename/URL citation rules
- G-4.1..G-4.5, G-4.14, G-4.16: Exact rubric JSON schema, prefixes, positive 1-5 scores, exact official tags, <=20% Format cap
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ASPECT_PREFIXES: dict[str, str] = {
    "Correctness": "cor-",
    "Completeness": "cmp-",
    "Diagnosis": "dia-",
    "Reasoning": "rea-",
    "Code validity": "cod-",
    "Numerical equivalence": "num-",
    "Performance reasoning": "prf-",
    "Grounding": "gnd-",
    "Pitfall": "pit-",
    "Format": "fmt-",
}

OFFICIAL_TAGS: dict[str, frozenset[str]] = {
    "Grounding": frozenset({"retrieval", "hallucination"}),
    "Pitfall": frozenset(
        {"false-premise", "scope", "api-existence", "dynamic-shape", "overclaim", "misattribution"}
    ),
    "Correctness": frozenset(
        {
            "verdict",
            "hardware-spec",
            "compiler-semantics",
            "api-semantics",
            "numerics",
            "hardware-contrast",
            "version",
        }
    ),
    "Completeness": frozenset({"fix", "verification", "trade-off", "assumption", "code"}),
    "Diagnosis": frozenset({"localization", "mechanism", "primary", "secondary"}),
    "Reasoning": frozenset({"arithmetic", "divisibility", "roofline", "uncertainty"}),
    "Code validity": frozenset(
        {"alignment", "coverage", "memory-fit", "api-signature", "semantics-preserved"}
    ),
    "Numerical equivalence": frozenset({"tolerance", "accumulation-dtype", "determinism"}),
    "Performance reasoning": frozenset(
        {"memory-bound", "compute-bound", "overhead-bound", "trade-off", "speedup"}
    ),
    "Format": frozenset(),
}

REQUIRED_RUBRIC_KEYS = frozenset({"id", "aspect", "criterion", "score", "required", "tags"})

V7E_RE = re.compile(r"\bv7e\b", re.IGNORECASE)
NEXUS_KB_RE = re.compile(
    r"(?:nexus://|nexus_kb|/nexus/|internal\s+kb\s+path|data/knowledgebase/|knowledgebase/wiki/)",
    re.IGNORECASE,
)
DEPRECATED_XLA_RE = re.compile(
    r"\b(?:torch_xla|xm\.mark_step|xm\.xrt_world_size|xm\.xla_device|xmp\.spawn|XLA_USE_BF16)\b"
)
UNPINNED_GITHUB_RE = re.compile(r"https?://github\.com/[^/]+/[^/]+/blob/(?:main|master)/", re.IGNORECASE)
VERIFICATION_RECORD_RE = re.compile(
    r"Hardware:\s*.+\|\s*Software:\s*.+\|\s*Code:\s*.+\|\s*Command:\s*.+\|\s*Date:\s*\d{4}-\d{2}-\d{2}"
)
CIRCULAR_CITATION_RE = re.compile(
    r"\b(?:cite|name|reference|include|mention)\b.{0,40}(?:\.md\b|filename|url\b|uri\b|nexus)",
    re.IGNORECASE,
)


def lint_grounding_file(grounding_path: Path) -> list[str]:
    errors: list[str] = []
    raw = grounding_path.read_text(encoding="utf-8").strip()
    if not (raw.startswith("{") and raw.endswith("}")):
        return ["[G-3.2] grounding.json must be a JSON object wrapped in outer `{ }` braces."]
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return [f"[G-3.2] grounding.json failed json.loads(): {exc}"]

    if not isinstance(data, dict) or "grounding" not in data or not isinstance(data["grounding"], dict):
        return ["[G-3.2] grounding.json must have top-level key 'grounding' mapping to an object."]

    sources = data["grounding"].get("sources")
    if not isinstance(sources, list) or not sources:
        return ["[G-3.1/G-3.2] grounding.sources must be a non-empty list (or omit grounding.json if unused)."]

    seen_ids: set[str] = set()
    for idx, src in enumerate(sources):
        if not isinstance(src, dict):
            errors.append(f"[G-3.2] grounding.sources[{idx}] must be an object.")
            continue
        sid = src.get("id", "")
        uri = str(src.get("uri", ""))
        facts = src.get("facts")

        if not isinstance(sid, str) or not sid.startswith("src-"):
            errors.append(f"[G-3.2] grounding.sources[{idx}].id must start with 'src-' (got {sid!r}).")
        elif sid in seen_ids:
            errors.append(f"[G-3.2] Duplicate grounding source id: {sid!r}.")
        seen_ids.add(sid)

        if NEXUS_KB_RE.search(uri):
            errors.append(f"[G-2.10/G-3.3] Grounding source '{sid}' cites a Nexus KB path: {uri!r}.")
        if not uri.startswith(("https://", "http://")):
            errors.append(f"[G-3.3] Grounding source '{sid}' uri must be a primary HTTP(S) URL (got {uri!r}).")
        if UNPINNED_GITHUB_RE.search(uri):
            errors.append(
                f"[G-3.3] Grounding source '{sid}' uses unpinned GitHub branch URL (/blob/main/ or /blob/master/): {uri}"
            )

        if not isinstance(facts, list) or not (2 <= len(facts) <= 3):
            errors.append(
                f"[G-3.4] Grounding source '{sid}' must include 2 to 3 direct quotes in 'facts' (got {len(facts) if isinstance(facts, list) else type(facts).__name__})."
            )
        elif any(not isinstance(f, str) or not f.strip() for f in facts):
            errors.append(f"[G-3.4] Grounding source '{sid}' contains an empty or non-string fact quote.")

    return errors


def lint_rubric_file(rubric_path: Path) -> list[str]:
    errors: list[str] = []
    raw = rubric_path.read_text(encoding="utf-8")
    try:
        items = json.loads(raw)
    except json.JSONDecodeError as exc:
        return [f"[G-4.2] rubric.json failed json.loads(): {exc}"]

    if not isinstance(items, list):
        return ["[G-4.2] rubric.json must be a top-level JSON array."]

    if len(items) < 6 or len(items) > 17:
        errors.append(f"[G-4.1] Rubric item count must be 6–14 (max 17 when justified); got {len(items)}.")

    seen_ids: set[str] = set()
    total_score = 0
    format_score = 0
    required_count = 0
    has_gnd_hallucination = False

    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            errors.append(f"[G-4.2] Rubric item [{idx}] must be a JSON object.")
            continue

        keys = set(item.keys())
        if keys != REQUIRED_RUBRIC_KEYS:
            errors.append(
                f"[G-4.2] Rubric item [{idx}] keys must be exactly {sorted(REQUIRED_RUBRIC_KEYS)}; got {sorted(keys)}."
            )
            continue

        item_id = item["id"]
        aspect = item["aspect"]
        criterion = item["criterion"]
        score = item["score"]
        required = item["required"]
        tags = item["tags"]

        if not isinstance(item_id, str) or item_id in seen_ids:
            errors.append(f"[G-4.3] Invalid or duplicate rubric id: {item_id!r}.")
        seen_ids.add(str(item_id))

        if aspect not in ASPECT_PREFIXES:
            errors.append(f"[G-4.3] Item '{item_id}' has unknown aspect {aspect!r}.")
            continue

        expected_prefix = ASPECT_PREFIXES[aspect]
        if not str(item_id).startswith(expected_prefix):
            errors.append(
                f"[G-4.3] Item '{item_id}' has aspect '{aspect}' which requires prefix '{expected_prefix}'."
            )

        if not isinstance(score, int) or isinstance(score, bool) or not (1 <= score <= 5):
            errors.append(f"[G-4.4] Item '{item_id}' score must be an integer 1–5 (got {score!r}).")
        else:
            total_score += score
            if aspect == "Format":
                format_score += score

        if not isinstance(required, bool):
            errors.append(f"[G-4.2] Item '{item_id}' required must be a boolean.")
        elif required:
            required_count += 1

        if not isinstance(tags, list) or any(not isinstance(t, str) for t in tags):
            errors.append(f"[G-4.5] Item '{item_id}' tags must be a list of strings.")
        else:
            allowed = OFFICIAL_TAGS[aspect]
            for tag in tags:
                if tag.lower() == aspect.lower():
                    errors.append(f"[G-4.5] Item '{item_id}' tag '{tag}' repeats its aspect name.")
                elif tag not in allowed:
                    errors.append(
                        f"[G-4.5] Item '{item_id}' uses disallowed tag {tag!r} for aspect '{aspect}' "
                        f"(allowed: {sorted(allowed)})."
                    )
            if aspect == "Grounding":
                if len(tags) != 1:
                    errors.append(
                        f"[G-3.6/G-4.5] Grounding item '{item_id}' must have EXACTLY ONE tag "
                        f"('retrieval' or 'hallucination'); got {tags!r}."
                    )
                elif tags == ["hallucination"]:
                    has_gnd_hallucination = True

        if isinstance(criterion, str):
            if V7E_RE.search(criterion):
                errors.append(f"[G-1.1] Rubric item '{item_id}' uses banned internal code 'v7e'.")
            if NEXUS_KB_RE.search(criterion):
                errors.append(f"[G-2.10] Rubric item '{item_id}' references Nexus KB path.")
            if CIRCULAR_CITATION_RE.search(criterion):
                errors.append(
                    f"[G-3.6] Rubric item '{item_id}' appears to grade filename/URL citation instead of factual content."
                )

    if not has_gnd_hallucination:
        errors.append(
            "[G-3.5/G-4.15] Rubric must include at least one negative Grounding item (`gnd-XX`) with tags `['hallucination']`."
        )

    if required_count > 2:
        errors.append(
            f"[G-4.16] Rubric has {required_count} required:true items (limit is 1–2 rare fatal checks)."
        )

    if total_score > 0 and (format_score / total_score) > 0.20:
        errors.append(
            f"[G-4.14] Format items account for {format_score}/{total_score} "
            f"({format_score / total_score:.1%}), exceeding the 20% cap."
        )

    return errors


LATEX_MATH_RE = re.compile(
    r"(?:\\(?:frac|sqrt|text|mathrm|approx|times|leq|geq|neq|rightarrow|left|right)\b|\$\$|\\\(|\\\[)"
)
REQUIRED_SCORE_SUMMARY_PREFIXES = (
    "Shape - ",
    "Raw Baseline Score - ",
    "Total Possible Score - ",
    "Check 1: Golden scores 100%? - ",
    "Check 2: Baseline score (0 to 100) - ",
)
REQUIRED_AGGREGATE_SECTIONS = (
    "## UID",
    "## Category",
    "## Prompt (full text incl. code)",
    "## Sub category",
    "## Model Result",
    "## Has code",
    "## Failure Note",
    "## Model Output",
    "## Expected Results",
    "## Source (URL / repo path)",
    "## Difficulty",
    "## Shape (A/B/C)",
    "## Golden Solution",
    "## Grounding",
    "## Rubric",
    "## Raw Baseline Score",
    "## Total Possible Score",
    "## Check 1: Golden scores 100%?",
    "## Check 2: Baseline score (0 to 100)",
    "## Notes",
)


def _check_pure_ascii_and_no_latex(text: str, label: str) -> list[str]:
    errs: list[str] = []
    non_ascii = sorted({ch for ch in text if ord(ch) >= 128})
    if non_ascii:
        preview = ", ".join(f"{ch!r} (U+{ord(ch):04X})" for ch in non_ascii[:5])
        errs.append(f"[G-0.2] {label} must be 100% pure ASCII plain text; found non-ASCII character(s): {preview}.")
    lm = LATEX_MATH_RE.search(text)
    if lm:
        errs.append(f"[G-0.2] {label} must contain zero LaTeX math symbols; found {lm.group(0)!r}.")
    return errs


def _extract_md_section_h2(md_text: str, heading: str) -> str:
    marker = f"## {heading}\n"
    idx = md_text.find(marker)
    if idx == -1:
        return ""
    start = idx + len(marker)
    nxt = md_text.find("\n## ", start)
    return md_text[start:nxt] if nxt != -1 else md_text[start:]


def lint_deliverable_dir(
    target_dir: Path,
    require_export_files: bool = False,
    check_ai_slop: bool = True,
) -> list[str]:
    errors: list[str] = []
    if not target_dir.is_dir():
        return [f"Deliverable directory does not exist: {target_dir}"]

    rubric_path = target_dir / "rubric.json"
    if not rubric_path.exists():
        errors.append("[G-0.2/G-4.2] Missing required file: rubric.json")
    else:
        errors.extend(lint_rubric_file(rubric_path))

    grounding_path = target_dir / "grounding.json"
    if grounding_path.exists():
        errors.extend(lint_grounding_file(grounding_path))

    deliverable_md = target_dir / "deliverable.md"
    if not deliverable_md.exists():
        errors.append("[G-0.2] Missing required file: deliverable.md")
    else:
        md_text = deliverable_md.read_text(encoding="utf-8")
        if V7E_RE.search(md_text):
            errors.append("[G-1.1] deliverable.md uses banned internal chip code 'v7e' (use TPU7x or v7x).")
        if NEXUS_KB_RE.search(md_text):
            errors.append("[G-2.10] deliverable.md references an internal Nexus KB path.")
        if not VERIFICATION_RECORD_RE.search(md_text):
            errors.append(
                "[G-2.9] deliverable.md is missing the required 1-line Verification Record "
                "('Hardware: ... | Software: ... | Code: ... | Command: ... | Date: YYYY-MM-DD')."
            )
        if check_ai_slop:
            from scripts.lint_no_ai_slop import lint_prose_text

            for slop in lint_prose_text(md_text, filename="deliverable.md"):
                errors.append(
                    f"[NO-SLOP:{slop['rule']}] deliverable.md:L{slop['line']} {slop['message']}"
                )

    verify_py = target_dir / "verify.py"
    if verify_py.exists():
        py_text = verify_py.read_text(encoding="utf-8")
        try:
            ast.parse(py_text, filename=str(verify_py))
        except SyntaxError as exc:
            errors.append(f"[G-2.6] verify.py has a syntax error: {exc}")
        if V7E_RE.search(py_text):
            errors.append("[G-1.1] verify.py uses banned internal chip code 'v7e'.")
        dep_match = DEPRECATED_XLA_RE.search(py_text)
        if dep_match:
            errors.append(
                f"[G-1.3] verify.py uses deprecated torch_xla/XRT symbol '{dep_match.group(0)}' "
                f"(use native torch_tpu backend='tpu')."
            )
    elif require_export_files:
        errors.append("[G-0.2/G-2.9/G-5.5] Missing required standalone verification script: verify.py")

    # Validate dedicated pure-ASCII golden_solution.txt (Golden Solution + Verification Script + Results)
    golden_txt = target_dir / "golden_solution.txt"
    if golden_txt.exists():
        g_body = golden_txt.read_text(encoding="utf-8")
        errors.extend(_check_pure_ascii_and_no_latex(g_body, "golden_solution.txt"))
        if V7E_RE.search(g_body):
            errors.append("[G-1.1] golden_solution.txt uses banned internal chip code 'v7e'.")
        if NEXUS_KB_RE.search(g_body):
            errors.append("[G-2.10] golden_solution.txt references an internal Nexus KB path.")
        if not VERIFICATION_RECORD_RE.search(g_body):
            errors.append("[G-2.9] golden_solution.txt is missing the 1-line Verification Record.")
        if "VERIFICATION" not in g_body.upper():
            errors.append("[G-0.2] golden_solution.txt must include the Verification Block (script + results).")
        if "VERIFICATION SCRIPT" not in g_body.upper():
            errors.append("[G-0.2/G-5.5] golden_solution.txt must include the Verification Script section.")
        if "VERIFICATION RESULTS" not in g_body.upper():
            errors.append("[G-0.2/G-5.5] golden_solution.txt must include the Verification Results section.")
        if check_ai_slop:
            from scripts.lint_no_ai_slop import lint_prose_text

            for slop in lint_prose_text(g_body, filename="golden_solution.txt"):
                errors.append(
                    f"[NO-SLOP:{slop['rule']}] golden_solution.txt:L{slop['line']} {slop['message']}"
                )
    elif require_export_files:
        errors.append("[G-0.2] Missing required export file: golden_solution.txt")

    # Validate compact score_summary.txt
    score_txt = target_dir / "score_summary.txt"
    if score_txt.exists():
        s_body = score_txt.read_text(encoding="utf-8")
        errors.extend(_check_pure_ascii_and_no_latex(s_body, "score_summary.txt"))
        for prefix in REQUIRED_SCORE_SUMMARY_PREFIXES:
            if prefix not in s_body:
                errors.append(f"[G-0.2] score_summary.txt is missing required line starting with '{prefix}'.")
    elif require_export_files:
        errors.append("[G-0.2] Missing required export file: score_summary.txt")

    # Validate 20-column tracker_aggregate.md (pure ASCII Golden Solution & Notes)
    agg_md = target_dir / "tracker_aggregate.md"
    if agg_md.exists():
        a_body = agg_md.read_text(encoding="utf-8")
        for heading in REQUIRED_AGGREGATE_SECTIONS:
            if heading not in a_body:
                errors.append(f"[G-0.2] tracker_aggregate.md is missing required section '{heading}'.")
        gs_sec = _extract_md_section_h2(a_body, "Golden Solution")
        if gs_sec:
            errors.extend(_check_pure_ascii_and_no_latex(gs_sec, "tracker_aggregate.md (Golden Solution)"))
        notes_sec = _extract_md_section_h2(a_body, "Notes")
        if notes_sec:
            errors.extend(_check_pure_ascii_and_no_latex(notes_sec, "tracker_aggregate.md (Notes)"))
    elif require_export_files:
        errors.append("[G-0.2] Missing required export file: tracker_aggregate.md")

    return errors


def main(argv: list[str]) -> int:
    flags = {"--require-export-files", "--skip-ai-slop"}
    args = [a for a in argv[1:] if a not in flags]
    require_exports = "--require-export-files" in argv[1:]
    skip_ai_slop = "--skip-ai-slop" in argv[1:]
    if len(args) != 1:
        print(
            "Usage: python3 scripts/lint_csat_deliverable.py [--require-export-files] [--skip-ai-slop] <deliverable_dir>",
            file=sys.stderr,
        )
        return 2
    target = Path(args[0]).resolve()
    errors = lint_deliverable_dir(
        target,
        require_export_files=require_exports,
        check_ai_slop=not skip_ai_slop,
    )
    report = {
        "target_dir": str(target),
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors,
    }
    print(json.dumps(report, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
