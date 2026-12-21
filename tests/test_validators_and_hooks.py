"""Tests for CLI hooks, execution evidence cross-checking, Anti-FP filter, conflicts, and scorecards."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from orchestrator.hooks import StageAuditLedger
from orchestrator.isolation import prepare_stage_sandbox, unfreeze_directory
from orchestrator.scorecard import AccountabilityEngine
from orchestrator.validators import (
    detect_reviewer_conflict,
    parse_guideline_clauses,
    validate_rejection_defects,
    verify_execution_evidence,
)
from schemas.contracts import CodeBlockExecution, DefectReport, ExecutionEvidenceLog, SandboxState

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_hook(
    script_name: str,
    stdin_payload: str,
    cwd: Path,
    extra_env: dict[str, str] | None = None,
) -> dict:
    env = {**os.environ, **(extra_env or {})}
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / script_name)],
        input=stdin_payload,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Hook must exit 0 (fail-closed contract), rc={proc.returncode}, stderr={proc.stderr}"
        )
    return json.loads(proc.stdout)


class TestValidatorsAndHooks(unittest.TestCase):
    def test_pre_tool_hook_blocks_bypass_and_ro_writes_and_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "candidate").mkdir()
            (tmp_path / "scratch").mkdir()

            # 1. Denies BypassSandbox=True
            res = _run_hook(
                "hook_pre_tool_guard.py",
                json.dumps(
                    {
                        "cwd": str(tmp_path),
                        "toolCall": {
                            "id": "t1",
                            "name": "run_command",
                            "args": {"CommandLine": "python3 test.py", "BypassSandbox": True},
                        },
                    }
                ),
                cwd=tmp_path,
            )
            self.assertEqual(res["decision"], "deny")

            # 2. Denies write to candidate/
            res = _run_hook(
                "hook_pre_tool_guard.py",
                json.dumps(
                    {
                        "cwd": str(tmp_path),
                        "toolCall": {
                            "id": "t2",
                            "name": "write_file",
                            "args": {"Path": str(tmp_path / "candidate" / "evil.py")},
                        },
                    }
                ),
                cwd=tmp_path,
            )
            self.assertEqual(res["decision"], "deny")

            # 3. Allows write inside scratch/
            res = _run_hook(
                "hook_pre_tool_guard.py",
                json.dumps(
                    {
                        "cwd": str(tmp_path),
                        "toolCall": {
                            "id": "t3",
                            "name": "write_file",
                            "args": {"Path": str(tmp_path / "scratch" / "probe.py")},
                        },
                    }
                ),
                cwd=tmp_path,
            )
            self.assertEqual(res["decision"], "allow")

            # 4. Fails closed (exit 0 + decision=deny) on malformed JSON
            res = _run_hook("hook_pre_tool_guard.py", "{not-valid-json", cwd=tmp_path)
            self.assertEqual(res["decision"], "deny")

    def test_post_tool_and_stop_hooks_enforce_execution_without_infinite_loop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            audit_log = tmp_path / "audit.jsonl"
            env = {"ZDP_HOOK_AUDIT_LOG": str(audit_log)}

            # Stop before any run_command -> forces continue
            stop_1 = _run_hook(
                "hook_stop_require_exec.py",
                json.dumps(
                    {
                        "cwd": str(tmp_path),
                        "executionNum": 0,
                        "continuationActive": False,
                        "fullyIdle": True,
                        "terminationReason": "NO_TOOL_CALL",
                    }
                ),
                cwd=tmp_path,
                extra_env=env,
            )
            self.assertEqual(stop_1["decision"], "continue")

            # When continuationActive=True, allows stop to prevent infinite loop
            stop_loop_guard = _run_hook(
                "hook_stop_require_exec.py",
                json.dumps(
                    {
                        "cwd": str(tmp_path),
                        "executionNum": 1,
                        "continuationActive": True,
                        "fullyIdle": True,
                        "terminationReason": "NO_TOOL_CALL",
                    }
                ),
                cwd=tmp_path,
                extra_env=env,
            )
            self.assertEqual(stop_loop_guard["decision"], "stop")

            # Record a real run_command via PostToolUse
            post = _run_hook(
                "hook_post_tool_log.py",
                json.dumps(
                    {
                        "cwd": str(tmp_path),
                        "conversationId": "conv-1",
                        "stepIdx": 3,
                        "toolCall": {
                            "id": "call-42",
                            "name": "run_command",
                            "args": {"CommandLine": "python3 -m unittest"},
                        },
                        "result": "Command exited with code 0.\nOK\n",
                        "error": "",
                    }
                ),
                cwd=tmp_path,
                extra_env=env,
            )
            self.assertEqual(post, {})

            # Now Stop hook allows termination cleanly
            stop_2 = _run_hook(
                "hook_stop_require_exec.py",
                json.dumps(
                    {
                        "cwd": str(tmp_path),
                        "executionNum": 0,
                        "continuationActive": False,
                        "fullyIdle": True,
                        "terminationReason": "NO_TOOL_CALL",
                    }
                ),
                cwd=tmp_path,
                extra_env=env,
            )
            self.assertEqual(stop_2["decision"], "stop")

            # A different subagent conversationId with zero run_command calls is still blocked
            stop_other_conv = _run_hook(
                "hook_stop_require_exec.py",
                json.dumps(
                    {
                        "cwd": str(tmp_path),
                        "conversationId": "conv-peer-reviewer-2",
                        "executionNum": 0,
                        "continuationActive": False,
                        "fullyIdle": True,
                        "terminationReason": "NO_TOOL_CALL",
                    }
                ),
                cwd=tmp_path,
                extra_env=env,
            )
            self.assertEqual(stop_other_conv["decision"], "continue")

    def test_pre_tool_hook_repo_root_app_workflow_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "inputs").mkdir()
            (tmp_path / "runs").mkdir()

            # Allows writing workflow deliverable under runs/
            allow_runs = _run_hook(
                "hook_pre_tool_guard.py",
                json.dumps(
                    {
                        "cwd": str(tmp_path),
                        "toolCall": {
                            "id": "t-app-1",
                            "name": "write_file",
                            "args": {"Path": str(tmp_path / "runs" / "workflow-run" / "deliverable.md")},
                        },
                    }
                ),
                cwd=tmp_path,
            )
            self.assertEqual(allow_runs["decision"], "allow")

            # Still denies modifying canonical inputs/GUIDELINES.md
            deny_inputs = _run_hook(
                "hook_pre_tool_guard.py",
                json.dumps(
                    {
                        "cwd": str(tmp_path),
                        "toolCall": {
                            "id": "t-app-2",
                            "name": "write_file",
                            "args": {"Path": str(tmp_path / "inputs" / "GUIDELINES.md")},
                        },
                    }
                ),
                cwd=tmp_path,
            )
            self.assertEqual(deny_inputs["decision"], "deny")

    def test_execution_verifier_and_anti_fp_filter(self) -> None:
        guidelines = REPO_ROOT / "examples" / "semver_smoke_test" / "GUIDELINES.md"
        task = REPO_ROOT / "examples" / "semver_smoke_test" / "TASK.md"
        self.assertIn("G-2.4", parse_guideline_clauses(guidelines))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            try:
                cand_src = tmp_path / "src_cand"
                cand_src.mkdir()
                (cand_src / "app.py").write_text("print('hello')\n", encoding="utf-8")

                sandbox = prepare_stage_sandbox(
                    tmp_path / "sb", guidelines, task, cand_src, freeze_candidate=True
                )
                ledger = StageAuditLedger(
                    role="peer_reviewer",
                    require_code_execution=True,
                    writable_roots=[sandbox.scratch_dir],
                )
                real_rec = ledger.record_local_command(
                    f"{sys.executable} candidate/app.py", cwd=sandbox.workspace
                )

                # Fabricated tool_call_id must fail verification
                fake_ev = ExecutionEvidenceLog(
                    actor_role="peer_reviewer",
                    revision=1,
                    sandbox_state=SandboxState(
                        os_sandbox_available=True,
                        sandbox_backend="test",
                        workspace_path=str(sandbox.workspace),
                        candidate_sha256_before=sandbox.candidate_sha256,
                        candidate_sha256_after=sandbox.candidate_sha256,
                        clean_room_verified=True,
                        environment_snapshot="test",
                    ),
                    code_blocks_run=[
                        CodeBlockExecution(
                            artifact_path="app.py",
                            block_id="file:app.py",
                            content_sha256="deadbeef",
                            command="python3 candidate/app.py",
                            tool_call_id="forged-call-id",
                            exit_code=0,
                            observed_output_excerpt="hello",
                            expected_output_summary="hello",
                            matches_expected=True,
                        )
                    ],
                    commands_executed=["python3 candidate/app.py"],
                    exit_codes={"forged-call-id": 0},
                    observed_vs_expected_results=["hello"],
                    all_code_verified_clean=True,
                )
                errs = verify_execution_evidence(
                    fake_ev, ledger, sandbox.candidate_sha256, sandbox.candidate_dir
                )
                self.assertTrue(any("UNVERIFIED EXECUTION" in e for e in errs))

                # Anti-FP Filter: rejects ungrounded nitpick, accepts grounded defect
                nitpick = DefectReport(
                    defect_id="DEF-R01-T02-001",
                    category="guideline_violation",
                    severity="minor",
                    guideline_clause="G-99.9",
                    file_path="app.py",
                    line_range="L1",
                    quoted_excerpt="nonexistent line in file",
                    repro_command_or_error="STATIC_CLAUSE_VIOLATION",
                    evidence_tool_call_ids=["fabricated-id"],
                    expected_behavior="prefer double quotes",
                    required_fix="use double quotes",
                )
                grounded = DefectReport(
                    defect_id="DEF-R01-T02-002",
                    category="execution_failure",
                    severity="major",
                    guideline_clause="G-3.1",
                    file_path="app.py",
                    line_range="L1",
                    quoted_excerpt="print('hello')",
                    repro_command_or_error="python3 candidate/app.py -> printed non-JSON",
                    evidence_tool_call_ids=[real_rec.call_id],
                    expected_behavior="Valid JSON output",
                    required_fix="Emit JSON with json.dumps",
                )
                filtered = validate_rejection_defects(
                    [nitpick, grounded], guidelines, sandbox.candidate_dir, ledger
                )
                self.assertEqual([d.defect_id for d in filtered.valid_defects], ["DEF-R01-T02-002"])
                self.assertEqual(len(filtered.rejected_as_false_positive), 1)
                self.assertEqual(
                    filtered.rejected_as_false_positive[0][0].defect_id, "DEF-R01-T02-001"
                )
            finally:
                unfreeze_directory(tmp_path)

    def test_accountability_engine_and_conflict_detector(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = AccountabilityEngine(Path(tmp) / "state")
            defect = DefectReport(
                defect_id="DEF-R01-T08-001",
                category="logic_or_edge_case",
                severity="major",
                guideline_clause="G-2.4",
                file_path="semver_tool.py",
                line_range="L44-L47",
                quoted_excerpt="return (a > b) - (a < b)",
                repro_command_or_error="failed",
                evidence_tool_call_ids=["cmd-1"],
                expected_behavior="numeric comparison",
                required_fix="compare digits as int",
            )
            engine.record_escaped_defects(
                caught_by="litmus_test",
                missed_by=["peer_reviewer", "chief_judge"],
                defects=[defect],
            )
            self.assertEqual(engine.get_card("chief_judge").net_points, -4.0)
            self.assertEqual(engine.get_card("peer_reviewer").escaped_defects_major, 1)
            self.assertIn("G-2.4", engine.format_calibration_block("peer_reviewer"))
            self.assertEqual(engine.format_calibration_block("litmus_test"), "")

            opposing = defect.model_copy(
                update={"defect_id": "DEF-R02-T04-001", "line_range": "L45-L49"}
            )
            conflicts = detect_reviewer_conflict([defect], [opposing])
            self.assertEqual(len(conflicts), 1)


if __name__ == "__main__":
    unittest.main()
