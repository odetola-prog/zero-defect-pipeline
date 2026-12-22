"""Tests for Natural-Language Command Router (`scripts/route_command.py`) and Auto-Synced `COMMAND_GUIDE.md`."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

from scripts.generate_command_guide import generate_and_write
from scripts.route_command import INTENT_CATALOG, route_natural_language

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestCommandGuideAndNLRouter(unittest.TestCase):
    def test_every_catalog_nl_example_routes_to_its_own_intent(self) -> None:
        for spec in INTENT_CATALOG:
            expected_id = spec["id"]
            for example in spec.get("nl_examples", []):
                routed = route_natural_language(example, repo_root=REPO_ROOT)
                self.assertEqual(
                    routed["intent_id"],
                    expected_id,
                    f"Example {example!r} routed to {routed['intent_id']!r} instead of {expected_id!r} (alts={routed['alternatives']})",
                )
                self.assertIn(
                    routed["confidence"],
                    ("high", "medium"),
                    f"Low confidence on canonical example {example!r}: {routed}",
                )

    def test_explicit_shorthand_codes_run_0_through_run_8(self) -> None:
        cases = [
            ("Run 0 CSAT161 runs=5", "run_0_csat_scout"),
            ("/run-workflow Run 1 golden-rubric CSAT051", "run_1_author_verify"),
            ("Run 2 csat-review CSAT301", "run_2_external_review"),
            ("Run 3 golden-rubric CSAT051", "run_3_human_feedback"),
            ("Run 4 csat-review external", "run_4_kpi_audit"),
            ("Run 5", "run_5_list"),
            ("Run 5 profiles", "run_5_profiles"),
            ("Run 6", "run_6_refresh"),
            ("Run 7 preview golden-rubric CSAT051", "run_7_flush_outputs"),
            ("Run 7 csat-authoring task CSAT099", "run_7_flush_task"),
            ("Run 7 state", "run_7_flush_state"),
            ("Run 7 reset", "run_7_reset_all"),
            ("Run 8 orchestrator WS1_S06", "run_8_new_task"),
        ]
        for query, expected in cases:
            res = route_natural_language(query, repo_root=REPO_ROOT)
            self.assertEqual(res["intent_id"], expected, f"Failed on {query!r}")
            self.assertEqual(res["confidence"], "high")

    def test_entity_extraction_repos_acronyms_and_safety_guards(self) -> None:
        r = route_natural_language(
            "Scout vllm-project/tpu-inference and https://github.com/jax-ml/jax/issues/43277 "
            "for a TPU7x kernel optimization bug on CSAT162 with 5 trials in gemini_api mode",
            repo_root=REPO_ROOT,
        )
        self.assertEqual(r["intent_id"], "run_0_csat_scout")
        self.assertEqual(r["extracted"]["task_ids"], ["CSAT162"])
        self.assertEqual(r["extracted"]["probe_runs"], 5)
        self.assertEqual(r["extracted"]["probe_mode"], "gemini_api")
        self.assertEqual(r["extracted"]["category"], "Kernel optimization")
        self.assertEqual(
            r["extracted"]["repos"],
            ["https://github.com/jax-ml/jax/issues/43277", "vllm-project/tpu-inference"],
        )
        # TPU7X must NOT be misclassified as a task ID
        self.assertNotIn("TPU7X", r["extracted"]["task_ids"])
        self.assertIn("runs=5", r["antigravity_command"])
        self.assertIn("probe_mode=gemini_api", r["antigravity_command"])

        # CLI --run safety: destructive flush-outputs blocked without --yes
        proc_blocked = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "route_command.py"), "--run", "flush outputs for CSAT051 in golden-rubric"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc_blocked.returncode, 2)
        self.assertIn("Blocked destructive command", proc_blocked.stdout)

        # CLI --run safety: safe_read executes cleanly
        proc_ok = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "route_command.py"), "--run", "list all configured profiles"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc_ok.returncode, 0)
        self.assertIn("csat-authoring", proc_ok.stdout)

    def test_command_guide_registry_and_multiplatform_docs_in_sync(self) -> None:
        sync_res = generate_and_write(repo_root=REPO_ROOT, check_only=True)
        self.assertTrue(
            sync_res["in_sync"],
            "COMMAND_GUIDE.md / COMMAND_REGISTRY.json drifted from repo — run `python3 scripts/generate_command_guide.py`.",
        )

        guide = (REPO_ROOT / "COMMAND_GUIDE.md").read_text(encoding="utf-8")
        reg = json.loads((REPO_ROOT / "COMMAND_REGISTRY.json").read_text(encoding="utf-8"))
        self.assertEqual(len(reg["profiles"]), 4)
        self.assertEqual(len(reg["workflows"]), 6)
        self.assertEqual(len(reg["agents"]), 15)
        self.assertIn("scripts/route_command.py", guide)
        self.assertIn("GEMINI.md", guide)
        self.assertIn("Jetski", guide)

        # Multi-platform instructions and GitHub Action exist and wire to router + generator
        for rel in (
            "GEMINI.md",
            "AGENTS.md",
            ".agents/rules/natural-language-router.md",
            ".github/workflows/update-command-guide.yml",
            "scripts/install_git_hooks.sh",
        ):
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file(), f"Missing required cross-platform file: {rel}")
            text = p.read_text(encoding="utf-8")
            self.assertIn("generate_command_guide.py", text, f"{rel} missing generator reference")


if __name__ == "__main__":
    unittest.main()
