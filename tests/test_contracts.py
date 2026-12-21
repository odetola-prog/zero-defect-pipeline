"""Tests for Pydantic v2 handoff contracts and JSON Schema export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from schemas.contracts import (
    ArbiterRuling,
    CleanRoomAuditVerdict,
    CleanRoomExecutionEvidence,
    DefectReport,
    ExecutionEvidenceLog,
    PassRecord,
    ReadAloudRecord,
    ReviewerVerdict,
    SandboxState,
)
from schemas.export_json_schemas import export_all


def _passes() -> list[PassRecord]:
    return [
        PassRecord(pass_name="pass_1_guideline_compliance", checks_performed=["ok"], passed=True),
        PassRecord(pass_name="pass_2_execution_and_fact_audit", checks_performed=["ok"], passed=True),
        PassRecord(pass_name="pass_3_completeness_and_self_containment", checks_performed=["ok"], passed=True),
        PassRecord(pass_name="pass_4_precision_logic_and_edge_cases", checks_performed=["ok"], passed=True),
        PassRecord(pass_name="pass_5_final_adversarial_sweep", checks_performed=["ok"], passed=True),
    ]


def _read_alouds() -> list[ReadAloudRecord]:
    return [
        ReadAloudRecord(round_name="read_aloud_1_literal_mechanics", sections_audited=["a"], passed=True),
        ReadAloudRecord(round_name="read_aloud_2_standalone_clarity", sections_audited=["a"], passed=True),
        ReadAloudRecord(round_name="read_aloud_3_skeptical_auditor", sections_audited=["a"], passed=True),
    ]


def _sandbox() -> SandboxState:
    return SandboxState(
        os_sandbox_available=True,
        sandbox_backend="linux-namespaces",
        workspace_path="/tmp/ws",
        candidate_sha256_before="abc123",
        candidate_sha256_after="abc123",
        clean_room_verified=True,
        environment_snapshot="Linux Python 3.12",
    )


def _evidence(clean: bool = True) -> ExecutionEvidenceLog:
    return ExecutionEvidenceLog(
        actor_role="peer_reviewer",
        revision=1,
        sandbox_state=_sandbox(),
        code_blocks_run=[],
        commands_executed=["python3 -m unittest"],
        exit_codes={"cmd-1": 0},
        observed_vs_expected_results=["matched"],
        all_code_verified_clean=clean,
    )


class TestContracts(unittest.TestCase):
    def test_approve_with_defects_rejected(self) -> None:
        defect = DefectReport(
            defect_id="DEF-R01-T02-001",
            category="guideline_violation",
            severity="minor",
            guideline_clause="G-1.1",
            file_path="semver_tool.py",
            line_range="L1-L2",
            quoted_excerpt="import foo",
            repro_command_or_error="STATIC_CLAUSE_VIOLATION",
            evidence_tool_call_ids=["read-1"],
            expected_behavior="stdlib only",
            required_fix="remove foo",
        )
        with self.assertRaisesRegex(ValidationError, "empty defects"):
            ReviewerVerdict(
                reviewer_tier="peer_reviewer",
                revision=1,
                candidate_sha256="abc123",
                verdict="APPROVE",
                audit_passes=_passes(),
                read_aloud_rounds=_read_alouds(),
                execution_evidence=_evidence(clean=True),
                defects=[defect],
                concise_rationale="inconsistent",
            )

    def test_reject_without_defects_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, "at least one DefectReport"):
            ReviewerVerdict(
                reviewer_tier="peer_reviewer",
                revision=1,
                candidate_sha256="abc123",
                verdict="REJECT",
                audit_passes=_passes(),
                read_aloud_rounds=_read_alouds(),
                execution_evidence=_evidence(clean=False),
                defects=[],
                concise_rationale="missing defects",
            )

    def test_duplicate_audit_passes_rejected(self) -> None:
        bad_passes = _passes()
        bad_passes[-1] = PassRecord(
            pass_name="pass_1_guideline_compliance", checks_performed=["dup"], passed=True
        )
        with self.assertRaisesRegex(ValidationError, "5 distinct"):
            ReviewerVerdict(
                reviewer_tier="peer_reviewer",
                revision=1,
                candidate_sha256="abc123",
                verdict="APPROVE",
                audit_passes=bad_passes,
                read_aloud_rounds=_read_alouds(),
                execution_evidence=_evidence(clean=True),
                defects=[],
                concise_rationale="dup",
            )

    def test_clean_room_schema_is_strictly_blind(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            paths = export_all(tmp_path)
            self.assertEqual(len(paths), 6)
            litmus_schema_path = tmp_path / "litmus_verdict.schema.json"
            schema = json.loads(litmus_schema_path.read_text(encoding="utf-8"))
            self.assertEqual(schema["type"], "object")
            props = set(schema["properties"].keys())
            self.assertNotIn("reviewer_tier", props)
            self.assertNotIn("revision", props)

        verdict = CleanRoomAuditVerdict(
            candidate_sha256="abc123",
            verdict="APPROVE",
            audit_passes=_passes(),
            read_aloud_rounds=_read_alouds(),
            execution_evidence=CleanRoomExecutionEvidence(
                sandbox_state=_sandbox(),
                code_blocks_run=[],
                commands_executed=["python3 -m unittest"],
                exit_codes={"cmd-1": 0},
                observed_vs_expected_results=["matched"],
                all_code_verified_clean=True,
            ),
            defects=[],
            concise_rationale="Clean.",
        )
        self.assertEqual(verdict.verdict, "APPROVE")

    def test_arbiter_ambiguity_requires_human_question(self) -> None:
        with self.assertRaisesRegex(ValidationError, "human_escalation_question"):
            ArbiterRuling(
                ruling="GENUINE_SPEC_AMBIGUITY",
                authoritative_clause="G-2.4",
                binding_interpretation="ambiguous",
            )


if __name__ == "__main__":
    unittest.main()
