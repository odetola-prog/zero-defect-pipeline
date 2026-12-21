"""End-to-end test of the full 9-stage zero-defect pipeline in real-execution dry-run mode."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from orchestrator.isolation import sha256_tree, unfreeze_directory
from orchestrator.runner import run_pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestPipelineE2E(unittest.TestCase):
    def test_full_9_stage_dry_run_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            try:
                test_repo = tmp_path / "repo"
                test_repo.mkdir()
                for folder in (".agents", "prompts", "inputs", "schemas"):
                    (test_repo / folder).symlink_to(REPO_ROOT / folder)

                ledger = asyncio.run(
                    run_pipeline(
                        repo_root=test_repo,
                        guidelines_path=REPO_ROOT / "examples" / "semver_smoke_test" / "GUIDELINES.md",
                        task_path=REPO_ROOT / "examples" / "semver_smoke_test" / "TASK.md",
                        mode="dry-run",
                        max_revisions=6,
                        run_id="test-e2e-run-001",
                    )
                )

                self.assertEqual(ledger.status, "APPROVED_AND_DELIVERED")
                self.assertEqual(ledger.current_revision, 2)
                self.assertEqual(len(ledger.revisions), 2)

                # Revision 1: Author -> Peer (APPROVE) -> Lead (REJECT on G-2.4)
                rev1_gates = [(g.gate, g.verdict) for g in ledger.revisions[0].gate_outcomes]
                self.assertEqual(
                    rev1_gates,
                    [
                        ("author", "SUBMITTED"),
                        ("peer_reviewer", "APPROVE"),
                        ("lead_reviewer", "REJECT"),
                    ],
                )
                self.assertEqual(
                    ledger.revisions[0].escaped_defect_attributions[0].caught_by, "lead_reviewer"
                )
                self.assertEqual(
                    ledger.revisions[0].escaped_defect_attributions[0].missed_by,
                    ["author", "peer_reviewer"],
                )

                # Revision 2: Full gauntlet through Tiers 2-7 + Blind Litmus + Output Agent
                rev2_gates = [(g.gate, g.verdict) for g in ledger.revisions[1].gate_outcomes]
                self.assertEqual(
                    rev2_gates,
                    [
                        ("author", "SUBMITTED"),
                        ("peer_reviewer", "APPROVE"),
                        ("lead_reviewer", "APPROVE"),
                        ("head_reviewer", "APPROVE"),
                        ("supervisor_reviewer", "APPROVE"),
                        ("superintendent", "APPROVE"),
                        ("chief_judge", "APPROVE"),
                        ("litmus_test", "APPROVE"),
                        ("output_agent", "PACKAGED"),
                    ],
                )
                for outcome in ledger.revisions[1].gate_outcomes:
                    self.assertGreaterEqual(outcome.hook_verified_commands, 1)

                # Accountability scorecards & blind-spot post-mortems (never for litmus_test)
                scorecards = json.loads(
                    (test_repo / "state" / "scorecards.json").read_text(encoding="utf-8")
                )
                self.assertEqual(scorecards["peer_reviewer"]["escaped_defects_major"], 1)
                self.assertEqual(scorecards["peer_reviewer"]["clean_end_to_end_approvals"], 1)
                self.assertEqual(scorecards["lead_reviewer"]["valid_rejections"], 1)
                self.assertTrue((test_repo / "state" / "postmortems" / "peer_reviewer.json").exists())
                self.assertFalse((test_repo / "state" / "postmortems" / "litmus_test.json").exists())

                # Output Agent byte-identity + live execution of final delivered CLI
                self.assertIsNotNone(ledger.final_delivery_dir)
                final_dir = Path(ledger.final_delivery_dir)
                self.assertTrue((final_dir / "AUDIT_SUMMARY.md").exists())
                self.assertEqual(
                    sha256_tree(final_dir / "deliverable"),
                    ledger.revisions[1].candidate_sha256,
                )

                proc = subprocess.run(
                    [
                        sys.executable,
                        str(final_dir / "deliverable" / "semver_tool.py"),
                        "1.0.0-alpha.2",
                        "1.0.0-alpha.10",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                out = json.loads(proc.stdout)
                self.assertEqual(out["comparison"], -1)
                self.assertEqual(out["relation"], "<")
            finally:
                unfreeze_directory(tmp_path)


if __name__ == "__main__":
    unittest.main()
