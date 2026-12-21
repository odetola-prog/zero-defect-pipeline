"""Tests for multi-task management, flushing, context auto-refresh, and clean-slate KPI reporting."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.manage_tasks import (
    create_task,
    discover_tasks,
    flush_outputs,
    flush_state,
    flush_tasks,
    refresh_context,
    reset_all,
    validate_task_id,
)
from scripts.run_clean_slate_audit_cli import (
    discover_audit_targets,
    render_kpi_markdown,
    stage_clean_os_sandbox,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestMultiTaskManagerAndKPIAudit(unittest.TestCase):
    def test_create_list_flush_outputs_and_flush_task_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "inputs").mkdir()
            (root / "inputs" / "GUIDELINES.md").write_text("- G-0.1 Test rule\n", encoding="utf-8")

            # Create two tasks
            create_task("CSAT101", repo_root=root)
            create_task("CSAT102", repo_root=root)

            # Add active extra instruction + external submission + human feedback + run output
            (root / "tasks" / "CSAT101" / "EXTRA_INSTRUCTIONS.md").write_text(
                "# Extra\nCheck G-4.9 carefully.\n", encoding="utf-8"
            )
            (root / "tasks" / "CSAT101" / "EXTERNAL_SUBMISSION" / "deliverable.md").write_text(
                "External draft\n", encoding="utf-8"
            )
            (root / "tasks" / "CSAT101" / "HUMAN_FEEDBACK.md").write_text(
                "# Feedback\n- FB-01: Check mask rule.\n", encoding="utf-8"
            )
            deliv = root / "runs" / "CSAT101" / "final_delivery" / "deliverable"
            deliv.mkdir(parents=True)
            (deliv / "deliverable.md").write_text("Done\n", encoding="utf-8")

            listed = discover_tasks(root)
            self.assertEqual([t["task_id"] for t in listed], ["CSAT101", "CSAT102"])
            t1 = listed[0]
            self.assertTrue(t1["has_extra_instructions"])
            self.assertEqual(t1["external_submission_files"], ["deliverable.md"])
            self.assertTrue(t1["has_human_feedback"])
            self.assertTrue(t1["has_final_delivery"])

            # Flush outputs only for CSAT101 -> keeps tasks/CSAT101/TASK.md!
            fo = flush_outputs(["CSAT101"], repo_root=root)
            self.assertIn("runs/CSAT101", fo["removed"])
            self.assertFalse((root / "runs" / "CSAT101").exists())
            self.assertTrue((root / "tasks" / "CSAT101" / "TASK.md").is_file())

            # Flush entire task CSAT102 -> deletes tasks/CSAT102
            ft = flush_tasks(["CSAT102"], repo_root=root)
            self.assertIn("tasks/CSAT102", ft["removed"])
            self.assertFalse((root / "tasks" / "CSAT102").exists())

            # Path traversal rejected
            with self.assertRaises(ValueError):
                validate_task_id("../inputs")

            # Guidelines still untouched
            self.assertTrue((root / "inputs" / "GUIDELINES.md").is_file())

    def test_refresh_context_detects_guideline_drift_and_clears_stale_postmortems(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "inputs").mkdir()
            gpath = root / "inputs" / "GUIDELINES.md"
            gpath.write_text("# Guidelines v2.0\n- G-1.1 Rule A\n", encoding="utf-8")
            create_task("CSAT200", repo_root=root)

            # Initial refresh creates manifest
            r1 = refresh_context(repo_root=root)
            self.assertFalse(r1["guidelines_changed"])
            self.assertTrue((root / "state" / "context_manifest.json").is_file())

            # Simulate stale postmortems, cleanroom dir, and hook log
            (root / "state" / "workflow_postmortems.json").write_text('{"author":[{"clause":"G-1.1","check":"old"}]}', encoding="utf-8")
            (root / "cleanroom_audit" / "old").mkdir(parents=True)
            (root / ".zdp_hook_audit.jsonl").write_text("{}\n", encoding="utf-8")

            # Modify GUIDELINES.md -> auto-detects drift & clears stale postmortems automatically!
            gpath.write_text("# Guidelines v2.1\n- G-1.1 Rule B\n", encoding="utf-8")
            r2 = refresh_context(repo_root=root)
            self.assertTrue(r2["guidelines_changed"])
            self.assertTrue(r2["postmortems_cleared"])
            self.assertFalse((root / "state" / "workflow_postmortems.json").exists())
            self.assertFalse((root / "cleanroom_audit").exists())
            self.assertFalse((root / ".zdp_hook_audit.jsonl").exists())

            # Reset-all preserves tasks and guidelines by default
            reset = reset_all(include_tasks=False, repo_root=root)
            self.assertEqual(reset["action"], "reset-all")
            self.assertTrue((root / "tasks" / "CSAT200" / "TASK.md").is_file())
            self.assertTrue(gpath.is_file())

            # flush_state works cleanly on empty state
            fs = flush_state(repo_root=root)
            self.assertEqual(fs["action"], "flush-state")

    def test_clean_slate_cli_staging_and_kpi_markdown_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "inputs").mkdir()
            (root / "inputs" / "GUIDELINES.md").write_text("- G-2.10 No KB paths\n", encoding="utf-8")
            create_task("CSAT301", repo_root=root)
            deliv = root / "runs" / "CSAT301" / "final_delivery" / "deliverable"
            deliv.mkdir(parents=True)
            (deliv / "deliverable.md").write_text("# Solution\n", encoding="utf-8")
            (root / "runs" / "CSAT301" / "final_delivery" / "AUDIT_SUMMARY.md").write_text(
                "Approved by 6 reviewers\n", encoding="utf-8"
            )

            targets = discover_audit_targets(root, source_mode="final_delivery")
            self.assertEqual(len(targets), 1)
            self.assertEqual(targets[0]["task_id"], "CSAT301")

            # Stage isolated OS sandbox and confirm prior AUDIT_SUMMARY.md is NOT copied
            sb = root / "tmp_sb"
            stage_clean_os_sandbox(
                sandbox_dir=sb,
                guidelines_path=root / "inputs" / "GUIDELINES.md",
                task_md=targets[0]["task_md"],
                candidate_src=targets[0]["candidate_dir"],
                repo_root=REPO_ROOT,
            )
            self.assertTrue((sb / "GUIDELINES.md").is_file())
            self.assertTrue((sb / "TASK.md").is_file())
            self.assertTrue((sb / "candidate" / "deliverable.md").is_file())
            self.assertFalse((sb / "candidate" / "AUDIT_SUMMARY.md").exists())
            self.assertTrue((sb / "scripts" / "lint_csat_deliverable.py").is_file())
            self.assertTrue((sb / ".agents" / "hooks.json").is_file())

            # Verify KPI markdown report renders all 4 tables accurately
            md = render_kpi_markdown(
                audit_rows=[
                    {
                        "task_id": "CSAT301",
                        "source_kind": "final_delivery",
                        "decision_tier": "UNCONDITIONAL_APPROVAL",
                        "compliance_score": 100,
                        "linter_passed": True,
                        "linter_error_count": 0,
                        "execution_verified": True,
                        "blocker_count": 0,
                        "minor_count": 0,
                        "hallucination_count": 0,
                        "nexus_kb_leak_count": 0,
                        "golden_word_count": 320,
                        "top_gap_summary": "None",
                    },
                    {
                        "task_id": "CSAT302",
                        "source_kind": "external_submission",
                        "decision_tier": "SEND_BACK_BLOCKERS",
                        "compliance_score": 62,
                        "linter_passed": False,
                        "linter_error_count": 2,
                        "execution_verified": True,
                        "blocker_count": 1,
                        "minor_count": 1,
                        "hallucination_count": 0,
                        "nexus_kb_leak_count": 1,
                        "golden_word_count": 410,
                        "top_gap_summary": "G-2.10 Nexus KB path",
                    },
                ],
                all_findings=[
                    {
                        "task_id": "CSAT302",
                        "defect_id": "KPI-001",
                        "severity": "blocker",
                        "guideline_clause": "G-2.10",
                        "pillar": "G-2",
                        "file_path": "deliverable.md",
                        "quoted_excerpt": "data/knowledgebase/wiki/concepts/mxu.md",
                        "repro_command_or_error": "lint_csat_deliverable.py exit 1",
                        "required_fix": "Replace KB path with primary doc URL",
                    }
                ],
                guidelines_sha="abcdef1234567890",
                source_mode="all",
            )
            self.assertIn("Table 1 — Executive Portfolio KPIs", md)
            self.assertIn("Table 2 — Per-Task Audit Scorecard", md)
            self.assertIn("Table 3 — Gap Analysis by Guideline Pillar", md)
            self.assertIn("Table 4 — Complete Verified Defect Register", md)
            self.assertIn("**50.0%** (`1/2`)", md)
            self.assertIn("**81.0 / 100**", md)
            self.assertIn("`CSAT302`", md)

    def test_shortcut_docs_and_rule_cover_all_nine_codes(self) -> None:
        shortcuts_md = (REPO_ROOT / "SHORTCUTS.md").read_text(encoding="utf-8")
        rule_md = (REPO_ROOT / ".agents" / "rules" / "shortcut-commands.md").read_text(encoding="utf-8")
        self.assertIn("trigger: always_on", rule_md)
        for idx in range(0, 9):
            code = f"Run {idx}"
            self.assertIn(code, shortcuts_md, f"SHORTCUTS.md missing {code}")
            self.assertIn(code, rule_md, f"shortcut-commands.md missing {code}")
        for wf in (
            "workflows/csat_scout_workflow.py",
            "workflows/zero_defect_workflow.py",
            "workflows/external_review_workflow.py",
            "workflows/human_feedback_workflow.py",
            "workflows/clean_slate_kpi_audit.py",
            "workflows/manage_workspace_workflow.py",
        ):
            self.assertIn(wf, shortcuts_md)
            self.assertIn(wf, rule_md)


if __name__ == "__main__":
    unittest.main()
