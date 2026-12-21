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


if __name__ == "__main__":
    unittest.main()
