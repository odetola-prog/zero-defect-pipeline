"""Tests for the Version 2.0 CSAT QC linter and canonical inputs/GUIDELINES.md parsing."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from orchestrator.validators import parse_guideline_clauses
from scripts.lint_csat_deliverable import lint_deliverable_dir

REPO_ROOT = Path(__file__).resolve().parent.parent


def _valid_rubric() -> list[dict]:
    return [
        {
            "id": "cod-01",
            "aspect": "Code validity",
            "criterion": "Padding tokens leave every cache entry unchanged.",
            "score": 5,
            "required": True,
            "tags": ["semantics-preserved"],
        },
        {
            "id": "cor-01",
            "aspect": "Correctness",
            "criterion": "Writes real tokens to key_cache and value_cache at exact block layout.",
            "score": 5,
            "required": True,
            "tags": ["api-semantics"],
        },
        {
            "id": "dia-01",
            "aspect": "Diagnosis",
            "criterion": "Explains negative index wraparound to block 1023.",
            "score": 4,
            "required": False,
            "tags": ["mechanism"],
        },
        {
            "id": "pit-01",
            "aspect": "Pitfall",
            "criterion": "Does not claim negative indices are skipped by PyTorch indexing.",
            "score": 4,
            "required": False,
            "tags": ["overclaim"],
        },
        {
            "id": "cmp-01",
            "aspect": "Completeness",
            "criterion": "Provides complete in-place function.",
            "score": 3,
            "required": False,
            "tags": ["code"],
        },
        {
            "id": "gnd-01",
            "aspect": "Grounding",
            "criterion": "Must not invent nonexistent torch.ops.tpu.reshape_and_cache APIs.",
            "score": 3,
            "required": False,
            "tags": ["hallucination"],
        },
    ]


def _valid_grounding() -> dict:
    return {
        "grounding": {
            "sources": [
                {
                    "id": "src-01",
                    "uri": "https://github.com/vllm-project/vllm/blob/v0.6.3/csrc/cache_kernels.cu#L140-L210",
                    "facts": [
                        "// Padding token that should be ignored.",
                        "const int64_t block_idx = slot_idx / block_size;",
                    ],
                }
            ]
        }
    }


VALID_MD = """# Golden Solution (Shape: A)

Direct answer text explaining the TPU7x (v7x) torch_tpu solution.

## Verification Block
Hardware: TPU7x (v7x), 2x2x1 | Software: torch 2.14.0+cpu, libtpu 0.0.50 | Code: golden verification block | Command: python3 verify.py | Date: 2026-12-17
"""


class TestCSATLinterAndGuidelines(unittest.TestCase):
    def test_canonical_guidelines_parse_all_sections(self) -> None:
        clauses = parse_guideline_clauses(REPO_ROOT / "inputs" / "GUIDELINES.md")
        for expected in ("G-0.1", "G-1.1", "G-1.3", "G-2.9", "G-3.2", "G-3.6", "G-4.5", "G-5.4", "G-6.8"):
            self.assertIn(expected, clauses)
        self.assertGreaterEqual(len(clauses), 45)

    def test_linter_passes_valid_v2_deliverable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "deliverable.md").write_text(VALID_MD, encoding="utf-8")
            (d / "grounding.json").write_text(json.dumps(_valid_grounding(), indent=2), encoding="utf-8")
            (d / "rubric.json").write_text(json.dumps(_valid_rubric(), indent=2), encoding="utf-8")
            (d / "verify.py").write_text("import math\nassert math.isclose(1.0, 1.0)\n", encoding="utf-8")

            self.assertEqual(lint_deliverable_dir(d), [])
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts" / "lint_csat_deliverable.py"), str(d)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout)
            self.assertTrue(json.loads(proc.stdout)["passed"])

    def test_linter_catches_v2_policy_violations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # 1. Uses banned v7e, Nexus KB, and missing verification record
            (d / "deliverable.md").write_text("Running on v7e using nexus://kb/doc.md\n", encoding="utf-8")
            # 2. Unpinned /blob/main/ URL and only 1 fact quote
            bad_grounding = {
                "grounding": {
                    "sources": [
                        {
                            "id": "src-01",
                            "uri": "https://github.com/org/repo/blob/main/file.py",
                            "facts": ["only one quote"],
                        }
                    ]
                }
            }
            (d / "grounding.json").write_text(json.dumps(bad_grounding), encoding="utf-8")
            # 3. Bad tag ('grounding'), missing hallucination item, negative score, deprecated torch_xla in verify.py
            bad_rubric = _valid_rubric()
            bad_rubric[-1]["tags"] = ["grounding", "retrieval"]
            bad_rubric[0]["score"] = -2
            (d / "rubric.json").write_text(json.dumps(bad_rubric), encoding="utf-8")
            (d / "verify.py").write_text("import torch_xla.core.xla_model as xm\nxm.mark_step()\n", encoding="utf-8")

            errors = lint_deliverable_dir(d)
            joined = "\n".join(errors)
            self.assertIn("[G-1.1]", joined)
            self.assertIn("[G-1.3]", joined)
            self.assertIn("[G-2.9]", joined)
            self.assertIn("[G-2.10]", joined)
            self.assertIn("[G-3.3]", joined)
            self.assertIn("[G-3.4]", joined)
            self.assertIn("[G-3.5/G-4.15]", joined)
            self.assertIn("[G-4.4]", joined)
            self.assertIn("[G-4.5]", joined)

    def test_linter_catches_data_knowledgebase_wiki_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            md_with_kb = VALID_MD + "\n- src-01: data/knowledgebase/wiki/concepts/mxu.md\n"
            (d / "deliverable.md").write_text(md_with_kb, encoding="utf-8")
            (d / "grounding.json").write_text(json.dumps(_valid_grounding(), indent=2), encoding="utf-8")
            (d / "rubric.json").write_text(json.dumps(_valid_rubric(), indent=2), encoding="utf-8")

            errors = lint_deliverable_dir(d)
            self.assertTrue(any("[G-2.10]" in e for e in errors), errors)

    def test_build_golden_outputs_and_strict_pure_ascii_linter(self) -> None:
        import csv
        import shutil
        from scripts.build_golden_outputs import TRACKER_COLUMNS, build_golden_outputs

        csat_task = REPO_ROOT / "profiles" / "golden-rubric" / "tasks" / "CSAT051" / "TASK.md"
        csat_deliv = REPO_ROOT / "deliverables" / "golden-rubric" / "CSAT051" / "deliverable"
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "deliverable"
            shutil.copytree(csat_deliv, work)
            res = build_golden_outputs(csat_task, work)
            self.assertTrue(res["golden_solution_pure_ascii"])
            self.assertTrue(res["notes_pure_ascii"])
            self.assertEqual(res["scores"]["raw_baseline_score"], 14)
            self.assertEqual(res["scores"]["total_possible_score"], 47)
            self.assertEqual(res["scores"]["check1_golden_100"], "Yes")
            self.assertEqual(res["scores"]["check2_baseline_score_0_100"], 0)
            self.assertEqual(lint_deliverable_dir(work, require_export_files=True), [])

            # Verify TSV has exact 20 columns and 1 data row
            with (work / "tracker_row.tsv").open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh, delimiter="\t"))
            self.assertEqual(len(rows), 2)
            self.assertEqual(tuple(rows[0]), TRACKER_COLUMNS)
            self.assertEqual(rows[1][0], "CSAT051")
            self.assertIn("By pre-scaling the queries", rows[1][7])  # full Model Output intact

            # Inject non-ASCII + LaTeX into golden_solution.txt & Notes -> linter catches both
            (work / "golden_solution.txt").write_text(
                (work / "golden_solution.txt").read_text(encoding="utf-8") + "\nBad: 2× \\frac{1}{2}\n",
                encoding="utf-8",
            )
            (work / "score_summary.txt").write_text("Shape - B\n", encoding="utf-8")
            bad_errs = "\n".join(lint_deliverable_dir(work, require_export_files=True))
            self.assertIn("must be 100% pure ASCII", bad_errs)
            self.assertIn("must contain zero LaTeX", bad_errs)
            self.assertIn("score_summary.txt is missing required line", bad_errs)

    def test_g212_revised_failure_note_and_expected_results_and_g55_checks(self) -> None:
        import csv
        import shutil
        from scripts.build_golden_outputs import build_golden_outputs

        # Both canonical guideline files stay byte-identical and parse G-2.12 and G-5.5
        prof_g = REPO_ROOT / "profiles" / "golden-rubric" / "GUIDELINES.md"
        root_g = REPO_ROOT / "inputs" / "GUIDELINES.md"
        self.assertEqual(prof_g.read_text(encoding="utf-8"), root_g.read_text(encoding="utf-8"))
        clauses = parse_guideline_clauses(prof_g)
        self.assertIn("G-2.12", clauses)
        self.assertIn("G-5.5", clauses)

        csat_task = REPO_ROOT / "profiles" / "golden-rubric" / "tasks" / "CSAT051" / "TASK.md"
        csat_deliv = REPO_ROOT / "deliverables" / "golden-rubric" / "CSAT051" / "deliverable"
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "deliverable"
            shutil.copytree(csat_deliv, work)

            # Without revised sections, flags are False and TASK.md values are used
            res_orig = build_golden_outputs(csat_task, work)
            self.assertFalse(res_orig["expected_results_revised"])
            self.assertFalse(res_orig["failure_note_revised"])

            # Add ## Revised Expected Results and ## Revised Failure Note to deliverable.md
            dm = work / "deliverable.md"
            dm.write_text(
                dm.read_text(encoding="utf-8")
                + "\n## Revised Expected Results\nCorrected expected results anchored to verified execution.\n"
                + "\n## Revised Failure Note\nCorrected failure note matching verbatim Model Output and Check 2.\n",
                encoding="utf-8",
            )
            res_rev = build_golden_outputs(csat_task, work)
            self.assertTrue(res_rev["expected_results_revised"])
            self.assertTrue(res_rev["failure_note_revised"])
            self.assertEqual(lint_deliverable_dir(work, require_export_files=True), [])

            agg = (work / "tracker_aggregate.md").read_text(encoding="utf-8")
            self.assertIn("Corrected expected results anchored to verified execution.", agg)
            self.assertIn("Corrected failure note matching verbatim Model Output and Check 2.", agg)
            with (work / "tracker_row.tsv").open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh, delimiter="\t"))
            self.assertEqual(rows[1][6], "Corrected failure note matching verbatim Model Output and Check 2.")
            self.assertEqual(rows[1][8], "Corrected expected results anchored to verified execution.")

            # Removing verify.py or stripping Verification Script / Results fails G-5.5 linter gate
            (work / "verify.py").unlink()
            (work / "golden_solution.txt").write_text(
                "Clean golden text.\n\nVERIFICATION BLOCK\n"
                "Hardware: TPU v6e, 2x2 | Software: jax 0.12.2 | Code: golden verification block | Command: python3 verify.py | Date: 2026-12-22\n",
                encoding="utf-8",
            )
            missing_errs = "\n".join(lint_deliverable_dir(work, require_export_files=True))
            self.assertIn("[G-0.2/G-2.9/G-5.5] Missing required standalone verification script: verify.py", missing_errs)
            self.assertIn("must include the Verification Script section", missing_errs)
            self.assertIn("must include the Verification Results section", missing_errs)


if __name__ == "__main__":
    unittest.main()
