#!/usr/bin/env python3
"""Deterministic CSAT Prompt Authoring & Reviewing QC Linter.

Used by both `profiles/csat-authoring/lint.py` and `profiles/csat-review/lint.py`.
Checks machine-verifiable rules across CSAT tracker records and standalone `.py` scripts:
- Bans internal chip code `v7e`
- Verifies required tracker fields (Category, Subcategory, Difficulty, Prompt, Expected Results,
  Failure Note, Model Output, Model Result, Source)
- Enforces `Model Result` is `Stumped` or `Partially Solved` (never `Solved`)
- Flags unpinned GitHub `/blob/main/` or `/blob/master/` source links
- Enforces 3-section starter code (`# Imports`, `# Initialization`, `# Computation`,
  `def get_inputs`, `def computation`) for `Kernel optimization` prompts
- Syntax-checks all `.py` files and flags deprecated `torch_xla` / `xm.*` symbols in new code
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

V7E_RE = re.compile(r"\bv7e\b", re.IGNORECASE)
UNPINNED_GITHUB_RE = re.compile(
    r"https?://github\.com/[^/\s]+/[^/\s]+/blob/(?:main|master)/", re.IGNORECASE
)
DEPRECATED_XLA_RE = re.compile(
    r"\b(?:torch_xla|xm\.mark_step|xm\.xrt_world_size|xm\.xla_device|xmp\.spawn|XLA_USE_BF16)\b"
)
MODEL_RESULT_RE = re.compile(
    r"(?:^|\n)\s*(?:[-*]\s*)?(?:\*\*)?Model\s+Result(?:\s*:\s*\*\*|\*\*\s*:|\s*[:|\t])\s*`?([A-Za-z ]+?)`?(?:\n|$)",
    re.IGNORECASE,
)
CATEGORY_RE = re.compile(
    r"(?:^|\n)\s*(?:[-*]\s*)?(?:\*\*)?Category(?:\s*:\s*\*\*|\*\*\s*:|\s*[:|\t])\s*`?([^\n`|]+?)`?(?:\n|$)",
    re.IGNORECASE,
)

REQUIRED_FIELDS = (
    "Category",
    "Subcategory",
    "Difficulty",
    "Prompt",
    "Expected Results",
    "Failure Note",
    "Model Output",
    "Model Result",
    "Source",
)


def _find_primary_markdown(target_dir: Path) -> Path | None:
    preferred = target_dir / "deliverable.md"
    if preferred.is_file():
        return preferred
    md_files = sorted(p for p in target_dir.glob("*.md") if not p.name.startswith("."))
    return md_files[0] if md_files else None


def lint_csat_prompt_dir(
    target_dir: Path,
    profile: str = "csat-authoring",
    check_ai_slop: bool | None = None,
) -> list[str]:
    errors: list[str] = []
    if not target_dir.is_dir():
        return [f"Deliverable directory does not exist: {target_dir}"]

    # External author submissions reviewed under `csat-review` are never penalized for AI slop.
    enforce_ai_slop = (profile != "csat-review") if check_ai_slop is None else check_ai_slop

    v7e_clause = "G-0.2" if profile == "csat-authoring" else "G-0.3"
    field_clause = "G-0.4" if profile == "csat-authoring" else "G-2.5"
    kernel_clause = "G-1.8" if profile == "csat-authoring" else "G-1.4"
    xla_clause = "G-0.3"

    md_path = _find_primary_markdown(target_dir)
    if md_path is None:
        errors.append(f"[{field_clause}] Missing required deliverable Markdown file (`deliverable.md`).")
    else:
        text = md_path.read_text(encoding="utf-8", errors="replace")
        if V7E_RE.search(text):
            errors.append(f"[{v7e_clause}] {md_path.name} uses banned internal chip code 'v7e' (use TPU7x or v7x).")

        # Required CSAT tracker fields
        for field in REQUIRED_FIELDS:
            pat = re.compile(rf"(?:^|\n)\s*(?:#+\s*|[-*]\s*)?(?:\*\*)?{re.escape(field)}(?:\*\*)?\b", re.IGNORECASE)
            if not pat.search(text):
                errors.append(f"[{field_clause}] Missing required CSAT tracker field/section: '{field}'.")

        # Model Result must be Stumped or Partially Solved (never Solved)
        m_res = MODEL_RESULT_RE.search(text)
        if m_res:
            val = m_res.group(1).strip().lower()
            if val == "solved":
                errors.append(
                    "[G-2.3] Model Result is 'Solved' — prompt must stump or partially stump the baseline ('Stumped' or 'Partially Solved')."
                )
            elif val not in ("stumped", "partially solved", "partially stumped"):
                errors.append(
                    f"[G-2.3] Unexpected Model Result value {m_res.group(1).strip()!r}; expected 'Stumped' or 'Partially Solved'."
                )

        # Source links must not use unpinned /blob/main/ or /blob/master/
        for match in UNPINNED_GITHUB_RE.finditer(text):
            errors.append(
                f"[G-2.4] Unpinned GitHub branch URL detected ({match.group(0)}...) — pin to a specific commit SHA or tag."
            )

        # Kernel optimization 3-section structure check
        m_cat = CATEGORY_RE.search(text)
        if m_cat and "kernel optim" in m_cat.group(1).lower():
            for required_token in ("# Imports", "# Initialization", "# Computation", "def get_inputs", "def computation"):
                if required_token not in text:
                    errors.append(
                        f"[{kernel_clause}] Kernel optimization prompt missing required 3-section marker: `{required_token}`."
                    )

        # Anti-AI-slop prose check applies only to our own authored outputs, never external submissions under review.
        if enforce_ai_slop:
            from scripts.lint_no_ai_slop import lint_prose_text

            for slop in lint_prose_text(text, filename=md_path.name):
                errors.append(
                    f"[NO-SLOP:{slop['rule']}] {md_path.name}:L{slop['line']} {slop['message']}"
                )

    # Syntax & deprecation checks on all .py files in deliverable dir
    for py_path in sorted(target_dir.rglob("*.py")):
        if py_path.name.startswith("."):
            continue
        py_text = py_path.read_text(encoding="utf-8", errors="replace")
        rel = py_path.relative_to(target_dir)
        try:
            ast.parse(py_text, filename=str(py_path))
        except SyntaxError as exc:
            errors.append(f"[G-2.1] {rel} has a Python syntax error: {exc}")
        if V7E_RE.search(py_text):
            errors.append(f"[{v7e_clause}] {rel} uses banned internal chip code 'v7e'.")
        dep = DEPRECATED_XLA_RE.search(py_text)
        if dep:
            errors.append(
                f"[{xla_clause}] {rel} uses deprecated torch_xla/XRT symbol '{dep.group(0)}' (use native torch_tpu backend='tpu')."
            )

    return errors


def run_cli(argv: list[str], profile: str) -> int:
    skip_ai_slop = "--skip-ai-slop" in argv[1:]
    args = [a for a in argv[1:] if a != "--skip-ai-slop"]
    if len(args) != 1:
        print(f"Usage: python3 profiles/{profile}/lint.py [--skip-ai-slop] <deliverable_dir>", file=sys.stderr)
        return 2
    target = Path(args[0]).resolve()
    check_ai_slop = False if skip_ai_slop else None
    errors = lint_csat_prompt_dir(target, profile=profile, check_ai_slop=check_ai_slop)
    report = {
        "target_dir": str(target),
        "profile": profile,
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors,
    }
    print(json.dumps(report, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(run_cli(sys.argv, profile="csat-authoring"))
