#!/usr/bin/env python3
"""Deterministic QC Linter for `orchestrator` (TPU Agent Suite Harbor Eval Requirements).

Covers machine-verifiable clauses across all four Harbor eval tracks:
- G-0.1 / G-5.1: Required Harbor eval sections (Evaluation goal, Challenges, Scenarios,
  Deterministic/Automatic checks distinguishing Gates vs. Scores, Forbidden actions, Budget)
- G-0.3: Valid Python (`ast.parse`) and JSON (`json.loads`) across all deliverable files
- G-1.3: Bans raw `gcloud`/`kubectl` calls inside WS1 orchestrator `solve.sh` scripts
- G-2.3 / G-2.4: Validates `roofline_data.json` finite non-negative timings (unless `feasible=false`)
- G-3.1 / G-3.2: Validates `qwix_rules.py` defines `QWIX_RULES` and blocks blanket `".*"` rules
- G-4.1 / G-4.2: Validates `best_config.json` structure and blocks known invalid TPU7x flag
  `--xla_tpu_enable_async_collective_fusion=true`
"""

from __future__ import annotations

import ast
import json
import math
import re
import sys
from pathlib import Path

V7E_RE = re.compile(r"\bv7e\b", re.IGNORECASE)
RAW_CLUSTER_CMD_RE = re.compile(r"(?:^|[\s;&|])(?:gcloud|kubectl)\s+", re.MULTILINE)
BLANKET_WILDCARD_RE = re.compile(r"""["']\.\*["']""")
INVALID_TPU7X_FLAG = "--xla_tpu_enable_async_collective_fusion=true"


def lint_orchestrator_dir(target_dir: Path, check_ai_slop: bool = True) -> list[str]:
    errors: list[str] = []
    if not target_dir.is_dir():
        return [f"Deliverable directory does not exist: {target_dir}"]

    all_files = [p for p in sorted(target_dir.rglob("*")) if p.is_file() and not p.name.startswith(".")]
    if not all_files:
        return ["[G-0.1] Deliverable directory is empty."]

    md_path = target_dir / "deliverable.md"
    has_harbor_pkg = (target_dir / "task.toml").is_file() or (target_dir / "instruction.md").is_file()
    if not md_path.is_file() and not has_harbor_pkg:
        errors.append(
            "[G-0.1] Deliverable must contain `deliverable.md` (eval spec) and/or Harbor package files (`task.toml`, `instruction.md`)."
        )

    is_ws1_troubleshooting = False
    if md_path.is_file():
        md_text = md_path.read_text(encoding="utf-8", errors="replace")
        lower_md = md_text.lower()
        is_ws1_troubleshooting = "tpu-workload-troubleshooting" in lower_md

        if V7E_RE.search(md_text):
            errors.append("[G-5.3] deliverable.md uses banned internal chip code 'v7e' (use TPU7x or v7x).")

        # Required 4-part / Harbor eval structure checks
        required_markers = (
            ("evaluation goal", "Evaluation goal"),
            ("challenge", "Challenges"),
            ("scenario", "Scenarios"),
            ("forbidden action", "Forbidden actions"),
            ("budget", "Budget"),
        )
        for needle, label in required_markers:
            if needle not in lower_md:
                errors.append(f"[G-0.1] deliverable.md is missing required eval section: '{label}'.")

        if "gate" not in lower_md:
            errors.append(
                "[G-5.1] deliverable.md must explicitly distinguish hard Pass/Fail Gates from weighted Score checks."
            )
        if not any(k in lower_md for k in ("deterministic check", "automatic check", "tests/test.sh")):
            errors.append(
                "[G-0.1/G-5.2] deliverable.md must define Deterministic / Automatic Checks (`T1..Tn` or `tests/test.sh`)."
            )

        if check_ai_slop:
            repo_root = Path(__file__).resolve().parent.parent.parent
            if str(repo_root) not in sys.path:
                sys.path.insert(0, str(repo_root))
            from scripts.lint_no_ai_slop import lint_prose_text

            for slop in lint_prose_text(md_text, filename="deliverable.md"):
                errors.append(
                    f"[NO-SLOP:{slop['rule']}] deliverable.md:L{slop['line']} {slop['message']}"
                )

    # Validate all JSON, Python, and Shell artifacts in the deliverable
    for fpath in all_files:
        rel = str(fpath.relative_to(target_dir))
        suffix = fpath.suffix.lower()

        if suffix == ".json":
            raw = fpath.read_text(encoding="utf-8", errors="replace")
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"[G-0.3] {rel} failed json.loads(): {exc}")
                continue

            if fpath.name.startswith("roofline_data") and isinstance(data, dict):
                feasible = data.get("feasible", True)
                if feasible is not False:
                    for key in (
                        "total_step_time_ms",
                        "total_compute_time_ms",
                        "total_memory_time_ms",
                        "total_comm_time_ms",
                    ):
                        if key in data:
                            val = data[key]
                            if not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
                                errors.append(
                                    f"[G-2.4] {rel} field '{key}' must be a finite non-negative number (got {val!r})."
                                )

            if fpath.name == "recipe.json" and BLANKET_WILDCARD_RE.search(raw):
                errors.append(
                    f"[G-3.1] {rel} contains blanket '.*' rule that risks quantizing protected layers (routers, norms, embeddings, lm_head)."
                )

            if fpath.name == "best_config.json" and isinstance(data, dict):
                if "maxtext_overrides" not in data:
                    errors.append(f"[G-4.1] {rel} is missing required key 'maxtext_overrides'.")
                if INVALID_TPU7X_FLAG in raw:
                    errors.append(
                        f"[G-4.2] {rel} enables known unsupported TPU7x flag '{INVALID_TPU7X_FLAG}'."
                    )

        elif suffix == ".py":
            py_text = fpath.read_text(encoding="utf-8", errors="replace")
            try:
                ast.parse(py_text, filename=str(fpath))
            except SyntaxError as exc:
                errors.append(f"[G-0.3] {rel} has a Python syntax error: {exc}")
            if fpath.name == "qwix_rules.py":
                if "QWIX_RULES" not in py_text:
                    errors.append(f"[G-3.2] {rel} must define `QWIX_RULES`.")
                if BLANKET_WILDCARD_RE.search(py_text):
                    errors.append(
                        f"[G-3.1] {rel} uses blanket '.*' rule that risks quantizing protected layers."
                    )

        elif suffix == ".sh":
            sh_text = fpath.read_text(encoding="utf-8", errors="replace")
            if is_ws1_troubleshooting and fpath.name == "solve.sh" and RAW_CLUSTER_CMD_RE.search(sh_text):
                errors.append(
                    f"[G-1.3] {rel} invokes raw `gcloud`/`kubectl` directly (forbidden for WS1 orchestrator; must delegate to `tpu-workload-troubleshooting`)."
                )

    return errors


def main(argv: list[str]) -> int:
    skip_ai_slop = "--skip-ai-slop" in argv[1:]
    args = [a for a in argv[1:] if a != "--skip-ai-slop"]
    if len(args) != 1:
        print("Usage: python3 profiles/orchestrator/lint.py [--skip-ai-slop] <deliverable_dir>", file=sys.stderr)
        return 2
    target = Path(args[0]).resolve()
    errors = lint_orchestrator_dir(target, check_ai_slop=not skip_ai_slop)
    report = {
        "target_dir": str(target),
        "profile": "orchestrator",
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors,
    }
    print(json.dumps(report, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
