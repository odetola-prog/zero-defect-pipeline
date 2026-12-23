"""Tests for Anti-AI-Slop prose linting, profile linter wiring, ASCII export safety, and NL routing."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from orchestrator.validators import parse_guideline_clauses
from scripts.build_golden_outputs import to_pure_ascii
from scripts.lint_no_ai_slop import lint_path_for_ai_slop, lint_prose_text
from scripts.route_command import route_natural_language

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestNoAiSlopLinter(unittest.TestCase):
    def test_catches_all_hard_prose_violations(self) -> None:
        cases = [
            ("EM_DASH", "The kernel failed \u2014 causing a NaN."),
            ("ASCII_EM_DASH", "The kernel failed--causing a NaN."),
            ("ASCII_EM_DASH", "The kernel failed -- causing a NaN."),
            ("SPACED_EN_DASH", "The kernel failed \u2013 causing a NaN."),
            ("PROSE_SEMICOLON", "The compiler failed; check the logs."),
            ("PROSE_ARROW", "Run stage 1 \u2192 stage 2."),
            ("PROSE_ARROW", "Run stage 1 -> stage 2."),
            ("INLINE_BULLET_DOT", "Fast \u2022 Accurate \u2022 Clean"),
            ("INLINE_BULLET_DOT", "Fast \u00b7 Accurate"),
            ("PROSE_VERTICAL_BAR", "Option A | Option B"),
            ("STOCK_CONTRAST", "This isn't just a bug, it's a design failure."),
            ("STOCK_CONTRAST", "Not only did it crash, but also it leaked memory."),
            ("STOCK_CONTRAST", "No guesswork, no delays, just speed."),
            ("AI_SLOP_BUZZWORD", "Let us delve into the pivotal tapestry of TPU execution."),
            ("AI_SLOP_BUZZWORD", "We holistically build synergistic capabilities for transformative excellence."),
            ("AI_SLOP_BUZZWORD", "In today's fast-paced world, this is a testament to heavy lifting."),
            ("AI_SLOP_BUZZWORD", "Value-led teams saw a structurally lower commute base."),
            ("AI_SLOP_BUZZWORD", "In conclusion, this unlocks value across scalable spans and layers."),
        ]
        for expected_rule, line in cases:
            findings = lint_prose_text(line, filename="sample.md")
            rules = {f["rule"] for f in findings}
            self.assertIn(
                expected_rule,
                rules,
                f"Expected rule {expected_rule} for {line!r}, got {findings}",
            )

    def test_exemptions_produce_zero_false_positives(self) -> None:
        sample = "\n".join(
            [
                "# Clean Technical Report",
                "",
                "The bug is in the layout transposition, not the scaling factor.",
                "Pass --dry-run or check `G-3.1`\u2013`G-3.4` and `a; b -> c` inline.",
                "See https://example.com/a--b?x=1;y=2 for reference.",
                "",
                "Hardware: TPU v6e, 2x2 | Software: jax 0.12.2, libtpu 0.0.54 | Code: golden verification block | Command: python3 verify.py | Date: 2026-12-22",
                "",
                "> Verbatim external quote \u2014 includes semicolons; arrows -> and delve.",
                "",
                "| Col A | Col B |",
                "| :--- | :--- |",
                "| Item 1 \u2014 verbatim | a -> b; delve |",
                "",
                "```python",
                "# Code block with em dash \u2014 semicolons; arrows -> and delve",
                "x = 1; y = 2  # robust tapestry",
                "```",
                "",
                "## Model Output",
                "",
                "This isn't just a bug \u2014 let us delve into this pivotal tapestry; a -> b.",
                "",
                "## Grounding",
                "",
                '{"quote": "Verbatim quote \u2014 with semicolon;"}',
                "",
                "## Rubric",
                "",
                '{"note": "Raw json \u2014 untouched;"}',
                "",
                "## Post-Verbatim Authored Section",
                "",
                "This section is clean plain English with zero violations.",
            ]
        )
        findings = lint_prose_text(sample, filename="deliverable.md")
        self.assertEqual(findings, [], f"Unexpected false positives: {findings}")

    def test_resumes_checking_after_verbatim_model_output_section(self) -> None:
        sample = "\n".join(
            [
                "## Model Output",
                "Baseline failure \u2014 skipped verbatim; delve.",
                "",
                "## Failure Note",
                "Authored failure note \u2014 must be flagged.",
            ]
        )
        findings = lint_prose_text(sample, filename="deliverable.md")
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["rule"], "EM_DASH")
        self.assertEqual(findings[0]["line"], 5)

    def test_txt_stops_at_verification_script_banner(self) -> None:
        txt = "\n".join(
            [
                "Clean golden answer with zero em dashes.",
                "",
                "--- Verification Script (verify.py) ---",
                '"""Docstring \u2014 with semicolon; -> delve"""',
                "x = 1; y = 2",
                "",
                "--- Verification Results ---",
                "$ python3 -c 'import sys; print(sys.version)'",
            ]
        )
        self.assertEqual(lint_prose_text(txt, filename="golden_solution.txt"), [])

    def test_to_pure_ascii_replaces_em_dash_without_double_hyphen(self) -> None:
        cleaned = to_pure_ascii("The layout was transposed \u2014 causing NaN.")
        self.assertNotIn("\u2014", cleaned)
        self.assertNotIn("--", cleaned)
        self.assertEqual(lint_prose_text(cleaned, filename="golden_solution.txt"), [])

    def test_no_ai_slop_clause_accepted_by_validator(self) -> None:
        clauses = parse_guideline_clauses(REPO_ROOT / "profiles" / "golden-rubric" / "GUIDELINES.md")
        self.assertIn("NO_AI_SLOP", clauses)
        self.assertIn("G-1.1", clauses)

    def test_authoring_linters_reject_ai_slop_and_external_reviews_exempt_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. golden-rubric linter rejects em dash on our own output, skips with --skip-ai-slop for external review
            gr_copy = tmp_path / "gr_deliverable"
            shutil.copytree(REPO_ROOT / "deliverables" / "golden-rubric" / "CSAT051" / "deliverable", gr_copy)
            dm = gr_copy / "deliverable.md"
            dm.write_text(dm.read_text(encoding="utf-8") + "\nExtra note \u2014 with em dash.\n", encoding="utf-8")
            proc_gr = subprocess.run(
                [sys.executable, str(REPO_ROOT / "profiles" / "golden-rubric" / "lint.py"), str(gr_copy)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc_gr.returncode, 0)
            self.assertIn("NO-SLOP:EM_DASH", proc_gr.stdout)

            proc_gr_ext = subprocess.run(
                [sys.executable, str(REPO_ROOT / "profiles" / "golden-rubric" / "lint.py"), "--skip-ai-slop", str(gr_copy)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_gr_ext.returncode, 0, proc_gr_ext.stdout)

            # 2. csat-authoring rejects AI slop; csat-review NEVER flags AI slop on external submissions
            csat_dir = tmp_path / "csat_deliverable"
            csat_dir.mkdir()
            (csat_dir / "deliverable.md").write_text(
                "\n".join(
                    [
                        "# CSAT999",
                        "- **Category:** Hardware profiling and debugging",
                        "- **Subcategory:** Compilation cache and runtime failures",
                        "- **Difficulty:** Hard",
                        "- **Model Result:** Stumped",
                        "- **Source:** https://github.com/jax-ml/jax/issues/35925",
                        "## Prompt",
                        "Valid prompt text.",
                        "## Expected Results",
                        "Expected result \u2014 delve into pivotal root cause.",
                        "## Failure Note",
                        "The model failed; it missed the flag.",
                        "## Model Output",
                        "Model output text.",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            proc_auth = subprocess.run(
                [sys.executable, str(REPO_ROOT / "profiles" / "csat-authoring" / "lint.py"), str(csat_dir)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc_auth.returncode, 0)
            self.assertIn("NO-SLOP:EM_DASH", proc_auth.stdout)
            self.assertIn("NO-SLOP:AI_SLOP_BUZZWORD", proc_auth.stdout)

            proc_rev = subprocess.run(
                [sys.executable, str(REPO_ROOT / "profiles" / "csat-review" / "lint.py"), str(csat_dir)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_rev.returncode, 0, proc_rev.stdout)
            self.assertNotIn("NO-SLOP", proc_rev.stdout)

            # 3. orchestrator linter rejects AI slop by default and skips with --skip-ai-slop
            orch_dir = tmp_path / "orch_deliverable"
            orch_dir.mkdir()
            (orch_dir / "deliverable.md").write_text(
                "# Orchestrator Eval\n\nSummary \u2014 this isn't just slow, it's broken.\n",
                encoding="utf-8",
            )
            proc_orch = subprocess.run(
                [sys.executable, str(REPO_ROOT / "profiles" / "orchestrator" / "lint.py"), str(orch_dir)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc_orch.returncode, 0)
            self.assertIn("NO-SLOP:EM_DASH", proc_orch.stdout)
            self.assertIn("NO-SLOP:STOCK_CONTRAST", proc_orch.stdout)

            proc_orch_ext = subprocess.run(
                [sys.executable, str(REPO_ROOT / "profiles" / "orchestrator" / "lint.py"), "--skip-ai-slop", str(orch_dir)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            self.assertNotIn("NO-SLOP", proc_orch_ext.stdout)

            # 4. Tracked external review submissions pass csat-review linter with zero AI-slop errors
            for ext_tid in ("Pre-CSAT068_Train2", "CSAT068"):
                ext_sub = REPO_ROOT / "profiles" / "csat-review" / "tasks" / ext_tid / "EXTERNAL_SUBMISSION"
                proc_ext = subprocess.run(
                    [sys.executable, str(REPO_ROOT / "profiles" / "csat-review" / "lint.py"), str(ext_sub)],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc_ext.returncode, 0, f"{ext_tid} failed lint: {proc_ext.stdout}")
                self.assertNotIn("NO-SLOP", proc_ext.stdout)

            # 5. external_review_workflow.py must never add NO_AI_SLOP to valid_clauses
            ext_wf = (REPO_ROOT / "workflows" / "external_review_workflow.py").read_text(encoding="utf-8")
            self.assertNotIn('valid_clauses.add("NO_AI_SLOP")', ext_wf)
            self.assertIn("--skip-ai-slop", ext_wf)

    def test_tracked_docs_and_csat051_pass_cleanly(self) -> None:
        targets = [
            REPO_ROOT / "deliverables" / "golden-rubric" / "CSAT051" / "deliverable",
            REPO_ROOT / "COMMAND_GUIDE.md",
            REPO_ROOT / "AGENTS.md",
            REPO_ROOT / "GEMINI.md",
            REPO_ROOT / "README.md",
            REPO_ROOT / "SHORTCUTS.md",
            REPO_ROOT / ".agents" / "rules" / "no-ai-slop.md",
            REPO_ROOT / ".agents" / "rules" / "universal-standards.md",
        ]
        for target in targets:
            errors = lint_path_for_ai_slop(target)
            self.assertEqual(errors, [], f"Expected zero AI-slop errors in {target}, got: {errors}")

        # Verify multi-target CLI exit 0 and valid JSON payload
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "lint_no_ai_slop.py"),
                str(REPO_ROOT / "COMMAND_GUIDE.md"),
                str(REPO_ROOT / "AGENTS.md"),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["passed"])
        self.assertEqual(payload["error_count"], 0)
        self.assertEqual(len(payload["targets"]), 2)

    def test_nl_router_selects_no_ai_slop_linter(self) -> None:
        r1 = route_natural_language("Check CSAT051 for AI slop and em dashes", repo_root=REPO_ROOT)
        self.assertEqual(r1["intent_id"], "cli_lint_no_ai_slop")
        self.assertIn("lint_no_ai_slop.py", r1["cli_command"])
        self.assertIn("CSAT051", r1["cli_command"])

        r2 = route_natural_language("Scan COMMAND_GUIDE.md for em dashes", repo_root=REPO_ROOT)
        self.assertEqual(r2["intent_id"], "cli_lint_no_ai_slop")
        self.assertIn("lint_no_ai_slop.py COMMAND_GUIDE.md", r2["cli_command"])


if __name__ == "__main__":
    unittest.main()
