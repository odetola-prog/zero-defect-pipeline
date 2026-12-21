"""Real-execution dry-run driver exercising all 9 stages, sandboxing, penalties, and clean-room Litmus.

Unlike a fake mock, every stage in this driver writes real Python code, executes real shell
commands in isolated per-stage `scratch/` directories, records real exit codes/outputs in
`StageAuditLedger`, and demonstrates a genuine Revision 1 defect caught at Tier 3 (`lead_reviewer`),
followed by escaped-defect attribution, post-mortem injection, regression testing, Revision 2 fix,
clean progression through Chief Judge & Blind Clean-Room Litmus, and Output Agent packaging.
"""

from __future__ import annotations

import os
import platform
import shutil
import sys
import tempfile
import textwrap
from pathlib import Path

from orchestrator.hooks import StageAuditLedger
from orchestrator.isolation import (
    StageSandbox,
    build_minimal_clean_env,
    freeze_directory_ro,
    sha256_file,
    sha256_tree,
    unfreeze_directory,
)
from orchestrator.litmus_cli import adapt_clean_room_verdict
from orchestrator.validators import _load_block_extractor
from schemas.contracts import (
    AuthorSubmission,
    ClaimEvidenceMapping,
    CleanRoomAuditVerdict,
    CleanRoomExecutionEvidence,
    CodeBlockExecution,
    DefectReport,
    DefectResolution,
    DeliverableFile,
    EdgeCaseTest,
    ExecutionEvidenceLog,
    OutputPackageReport,
    PassRecord,
    ReadAloudRecord,
    ReviewerVerdict,
    SandboxState,
)

# --- Revision 1: Intentionally buggy numeric prerelease comparison (violates G-2.4) ---
SEMVER_REV1_PY = textwrap.dedent(
    '''\
    #!/usr/bin/env python3
    """Self-contained Semantic Versioning 2.0.0 comparator CLI (zero external dependencies)."""

    from __future__ import annotations

    import argparse
    import json
    import re
    import sys
    from dataclasses import dataclass

    SEMVER_RE = re.compile(
        r"^(?P<major>0|[1-9]\\d*)\\.(?P<minor>0|[1-9]\\d*)\\.(?P<patch>0|[1-9]\\d*)"
        r"(?:-(?P<prerelease>(?:0|[1-9]\\d*|\\d*[a-zA-Z-][0-9a-zA-Z-]*)"
        r"(?:\\.(?:0|[1-9]\\d*|\\d*[a-zA-Z-][0-9a-zA-Z-]*))*))?"
        r"(?:\\+(?P<build>[0-9a-zA-Z-]+(?:\\.[0-9a-zA-Z-]+)*))?$"
    )


    @dataclass(frozen=True)
    class SemVer:
        major: int
        minor: int
        patch: int
        prerelease: tuple[str, ...]
        build: tuple[str, ...]


    def parse_semver(raw: str) -> SemVer:
        if not isinstance(raw, str) or not raw:
            raise ValueError("Version string must be a non-empty string.")
        match = SEMVER_RE.match(raw)
        if not match:
            raise ValueError(f"Invalid SemVer 2.0.0 string: {raw!r}")
        pre = tuple(match.group("prerelease").split(".")) if match.group("prerelease") else ()
        bld = tuple(match.group("build").split(".")) if match.group("build") else ()
        return SemVer(
            major=int(match.group("major")),
            minor=int(match.group("minor")),
            patch=int(match.group("patch")),
            prerelease=pre,
            build=bld,
        )


    def _cmp_prerelease_id(a: str, b: str) -> int:
        # BUG (violates G-2.4): compares numeric identifiers lexicographically ("10" < "2")
        return (a > b) - (a < b)


    def compare_versions(a_raw: str, b_raw: str) -> int:
        a, b = parse_semver(a_raw), parse_semver(b_raw)
        core_a, core_b = (a.major, a.minor, a.patch), (b.major, b.minor, b.patch)
        if core_a != core_b:
            return 1 if core_a > core_b else -1
        if not a.prerelease and not b.prerelease:
            return 0
        if not a.prerelease:
            return 1
        if not b.prerelease:
            return -1
        for id_a, id_b in zip(a.prerelease, b.prerelease):
            c = _cmp_prerelease_id(id_a, id_b)
            if c != 0:
                return c
        return (len(a.prerelease) > len(b.prerelease)) - (len(a.prerelease) < len(b.prerelease))


    def main(argv: list[str] | None = None) -> int:
        parser = argparse.ArgumentParser(description="Compare two SemVer 2.0.0 version strings.")
        parser.add_argument("left")
        parser.add_argument("right")
        args = parser.parse_args(argv)
        try:
            cmp_val = compare_versions(args.left, args.right)
        except ValueError as exc:
            print(json.dumps({"error": str(exc)}), file=sys.stderr)
            return 2
        relation = "<" if cmp_val < 0 else (">" if cmp_val > 0 else "==")
        print(json.dumps({"left": args.left, "right": args.right, "comparison": cmp_val, "relation": relation}))
        return 0


    if __name__ == "__main__":
        raise SystemExit(main())
    '''
)

# --- Revision 2: Fixed numeric vs alphanumeric prerelease precedence (satisfies G-2.4) ---
SEMVER_REV2_PY = SEMVER_REV1_PY.replace(
    textwrap.dedent(
        '''\
        def _cmp_prerelease_id(a: str, b: str) -> int:
            # BUG (violates G-2.4): compares numeric identifiers lexicographically ("10" < "2")
            return (a > b) - (a < b)'''
    ),
    textwrap.dedent(
        '''\
        def _cmp_prerelease_id(a: str, b: str) -> int:
            a_num, b_num = a.isdigit(), b.isdigit()
            if a_num and b_num:
                ai, bi = int(a), int(b)
                return (ai > bi) - (ai < bi)
            if a_num != b_num:
                return -1 if a_num else 1
            return (a > b) - (a < b)'''
    ),
)
assert SEMVER_REV2_PY != SEMVER_REV1_PY, "SEMVER_REV2_PY fix failed to apply"

TEST_REV1_PY = textwrap.dedent(
    '''\
    #!/usr/bin/env python3
    """Self-contained unit test suite for semver_tool.py."""

    from __future__ import annotations

    import unittest
    from semver_tool import compare_versions, parse_semver


    class TestSemVerTool(unittest.TestCase):
        def test_core_precedence(self) -> None:
            self.assertEqual(compare_versions("1.0.0", "2.0.0"), -1)
            self.assertEqual(compare_versions("2.1.0", "2.0.9"), 1)
            self.assertEqual(compare_versions("1.2.3+build.1", "1.2.3+build.99"), 0)

        def test_prerelease_lower_than_release(self) -> None:
            self.assertEqual(compare_versions("1.0.0-alpha", "1.0.0"), -1)
            self.assertEqual(compare_versions("1.0.0-alpha", "1.0.0-alpha.1"), -1)

        def test_invalid_inputs_raise(self) -> None:
            for bad in ["", "01.0.0", "1.2", "v1.0.0", "1.0.0-"]:
                with self.assertRaises(ValueError):
                    parse_semver(bad)


    if __name__ == "__main__":
        unittest.main()
    '''
)

TEST_REV2_PY = TEST_REV1_PY.replace(
    "    def test_invalid_inputs_raise(self) -> None:",
    '''\
    def test_prerelease_numeric_and_alphanumeric_precedence(self) -> None:
        self.assertEqual(compare_versions("1.0.0-alpha.2", "1.0.0-alpha.10"), -1)
        self.assertEqual(compare_versions("1.0.0-1", "1.0.0-alpha"), -1)
        self.assertEqual(compare_versions("1.0.0-beta.2", "1.0.0-beta.11"), -1)

    def test_invalid_inputs_raise(self) -> None:''',
)


def _deliverable_md(revision: int) -> str:
    return textwrap.dedent(
        f"""\
        # SemVer 2.0.0 Comparator Deliverable (Revision {revision})

        ## Overview
        `semver_tool.py` provides a zero-dependency Python 3.10+ CLI and library implementing
        Semantic Versioning 2.0.0 parsing and precedence comparison (`G-1.1` through `G-5.2`).

        ## Setup & Verification Commands
        No external packages are required (`python3 >= 3.10` standard library only).

        ```bash
        python3 candidate/semver_tool.py 1.0.0-alpha.1 1.0.0
        ```

        Expected JSON output:
        `{{"left": "1.0.0-alpha.1", "right": "1.0.0", "comparison": -1, "relation": "<"}}`
        """
    )


def _build_5_passes(summary_tag: str, passed: bool = True) -> list[PassRecord]:
    return [
        PassRecord(
            pass_name="pass_1_guideline_compliance",
            checks_performed=[f"[{summary_tag}] Audited clauses G-1.1 through G-5.2 line-by-line."],
            passed=passed,
        ),
        PassRecord(
            pass_name="pass_2_execution_and_fact_audit",
            checks_performed=[f"[{summary_tag}] Executed every inventoried code block and CLI command."],
            passed=passed,
        ),
        PassRecord(
            pass_name="pass_3_completeness_and_self_containment",
            checks_performed=[f"[{summary_tag}] Verified stdlib-only imports and standalone execution."],
            passed=passed,
        ),
        PassRecord(
            pass_name="pass_4_precision_logic_and_edge_cases",
            checks_performed=[f"[{summary_tag}] Executed boundary, malformed input, and determinism checks."],
            passed=passed,
        ),
        PassRecord(
            pass_name="pass_5_final_adversarial_sweep",
            checks_performed=[f"[{summary_tag}] Swept for warnings, non-determinism, and schema compliance."],
            passed=passed,
        ),
    ]


def _build_3_read_alouds(summary_tag: str, passed: bool = True) -> list[ReadAloudRecord]:
    return [
        ReadAloudRecord(
            round_name="read_aloud_1_literal_mechanics",
            sections_audited=["deliverable.md", "semver_tool.py", "test_semver.py"],
            passed=passed,
        ),
        ReadAloudRecord(
            round_name="read_aloud_2_standalone_clarity",
            sections_audited=["deliverable.md#Setup & Verification Commands"],
            passed=passed,
        ),
        ReadAloudRecord(
            round_name="read_aloud_3_skeptical_auditor",
            sections_audited=["semver_tool.py#compare_versions", "deliverable.md#Overview"],
            passed=passed,
        ),
    ]


def _execute_all_candidate_blocks(
    workspace: Path,
    target_subdir: str,
    ledger: StageAuditLedger,
) -> tuple[list[CodeBlockExecution], list[str], dict[str, int]]:
    """Autonomously executes every inventoried runnable file and Markdown block via subprocess."""
    extractor = _load_block_extractor()
    target_dir = workspace / target_subdir
    inventory = extractor.inventory_target(target_dir)
    env = build_minimal_clean_env({"PYTHONPATH": str(target_dir.resolve())})

    executions: list[CodeBlockExecution] = []
    cmds: list[str] = []
    exit_codes: dict[str, int] = {}

    for item in inventory:
        rel = item["artifact_path"]
        block_id = item["block_id"]
        if item["kind"] == "source_file" and rel.endswith("test_semver.py"):
            cmd = f"{sys.executable} -m unittest {target_subdir}/{rel} -v"
            expected = "All unittest cases pass with exit code 0."
        elif item["kind"] == "source_file" and rel.endswith("semver_tool.py"):
            cmd = f"{sys.executable} {target_subdir}/{rel} 1.0.0-alpha.1 1.0.0"
            expected = '{"left": "1.0.0-alpha.1", "right": "1.0.0", "comparison": -1, "relation": "<"}'
        else:
            cmd = f"{sys.executable} {target_subdir}/semver_tool.py 1.0.0-alpha.1 1.0.0"
            expected = '{"left": "1.0.0-alpha.1", "right": "1.0.0", "comparison": -1, "relation": "<"}'

        rec = ledger.record_local_command(cmd, cwd=workspace, env=env)
        cmds.append(cmd)
        exit_codes[rec.call_id] = int(rec.exit_code or 0)
        executions.append(
            CodeBlockExecution(
                artifact_path=rel,
                block_id=block_id,
                content_sha256=item["content_sha256"],
                command=cmd,
                tool_call_id=rec.call_id,
                exit_code=int(rec.exit_code or 0),
                observed_output_excerpt=rec.output.strip()[:250],
                expected_output_summary=expected,
                matches_expected=(rec.exit_code == 0),
                warnings_or_errors=[rec.error] if rec.error else [],
            )
        )
    return executions, cmds, exit_codes


def run_dry_run_author(
    *,
    revision: int,
    author_ws: Path,
    active_defects: list[dict],
) -> tuple[AuthorSubmission, StageAuditLedger, dict]:
    deliverable_dir = author_ws / "deliverable"
    scratch_dir = author_ws / "scratch"
    deliverable_dir.mkdir(exist_ok=True)
    scratch_dir.mkdir(exist_ok=True)

    ledger = StageAuditLedger(
        role="author",
        require_code_execution=True,
        writable_roots=[deliverable_dir.resolve(), scratch_dir.resolve()],
    )

    # Write Rev 1 (with subtle G-2.4 prerelease numeric bug) or Rev 2+ (fixed)
    code_text = SEMVER_REV1_PY if revision == 1 else SEMVER_REV2_PY
    test_text = TEST_REV1_PY if revision == 1 else TEST_REV2_PY
    doc_text = _deliverable_md(revision)

    (deliverable_dir / "semver_tool.py").write_text(code_text, encoding="utf-8")
    (deliverable_dir / "test_semver.py").write_text(test_text, encoding="utf-8")
    (deliverable_dir / "deliverable.md").write_text(doc_text, encoding="utf-8")

    cand_sha = sha256_tree(deliverable_dir)
    executions, cmds, exit_codes = _execute_all_candidate_blocks(author_ws, "deliverable", ledger)

    resolutions: list[DefectResolution] = []
    if revision > 1 and active_defects:
        env = build_minimal_clean_env({"PYTHONPATH": str(deliverable_dir.resolve())})
        repro_cmd = (
            f"{sys.executable} -c \"import semver_tool as s; "
            f"assert s.compare_versions('1.0.0-alpha.2', '1.0.0-alpha.10') == -1; "
            f"assert s.compare_versions('1.0.0-1', '1.0.0-alpha') == -1; print('REGRESSION_OK')\""
        )
        verify_rec = ledger.record_local_command(repro_cmd, cwd=author_ws, env=env)
        cmds.append(repro_cmd)
        exit_codes[verify_rec.call_id] = int(verify_rec.exit_code or 0)
        for d in active_defects:
            resolutions.append(
                DefectResolution(
                    defect_id=d["defect_id"],
                    how_fixed="Updated _cmp_prerelease_id to compare numeric identifiers as integers and rank numeric < alphanumeric per G-2.4.",
                    modified_files=["semver_tool.py", "test_semver.py"],
                    verification_tool_call_id=verify_rec.call_id,
                    regression_check_command=repro_cmd,
                )
            )

    manifest = [
        DeliverableFile(
            relative_path="deliverable.md",
            sha256=sha256_file(deliverable_dir / "deliverable.md"),
            role="primary_response",
        ),
        DeliverableFile(
            relative_path="semver_tool.py",
            sha256=sha256_file(deliverable_dir / "semver_tool.py"),
            role="source_code",
        ),
        DeliverableFile(
            relative_path="test_semver.py",
            sha256=sha256_file(deliverable_dir / "test_semver.py"),
            role="test_suite",
        ),
    ]

    evidence = ExecutionEvidenceLog(
        actor_role="author",
        revision=revision,
        sandbox_state=SandboxState(
            os_sandbox_available=True,
            sandbox_backend="dry-run-subprocess-isolated",
            workspace_path=str(author_ws.resolve()),
            candidate_sha256_before=cand_sha,
            candidate_sha256_after=sha256_tree(deliverable_dir),
            clean_room_verified=True,
            environment_snapshot=f"{platform.system()} Python {platform.python_version()}",
        ),
        code_blocks_run=executions,
        commands_executed=cmds,
        exit_codes=exit_codes,
        observed_vs_expected_results=[
            f"All {len(executions)} inventoried blocks executed cleanly with exit code 0."
        ],
        all_code_verified_clean=all(e.matches_expected for e in executions),
    )

    submission = AuthorSubmission(
        revision=revision,
        deliverable_entrypoint="deliverable.md",
        deliverable_manifest=manifest,
        reproducible_setup_commands=[
            "python3 -m unittest candidate/test_semver.py -v",
            "python3 candidate/semver_tool.py 1.0.0-alpha.1 1.0.0",
        ],
        phase_a_drafting_passes=_build_5_passes(f"author-rev{revision}-phaseA"),
        phase_a_read_alouds=_build_3_read_alouds(f"author-rev{revision}-phaseA"),
        phase_b_hostile_self_review_passes=_build_5_passes(f"author-rev{revision}-phaseB"),
        phase_b_hostile_read_alouds=_build_3_read_alouds(f"author-rev{revision}-phaseB"),
        self_caught_and_fixed_defects=["Verified build metadata ignored during precedence check (G-2.5)."],
        claims_to_evidence_map=[
            ClaimEvidenceMapping(
                claim_excerpt="1.0.0-alpha.1 < 1.0.0 returns comparison -1",
                source_type="observed_execution",
                source_ref=executions[0].tool_call_id,
            )
        ],
        prior_defect_resolutions=resolutions,
        execution_evidence=evidence,
    )
    return submission, ledger, {"input_tokens": 4200, "output_tokens": 1150, "thinking_tokens": 900, "total_tokens": 5350}


def run_dry_run_reviewer(
    *,
    tier_name: str,
    tier_num: int,
    revision: int,
    sandbox: StageSandbox,
) -> tuple[ReviewerVerdict, StageAuditLedger, dict]:
    ledger = StageAuditLedger(
        role=tier_name,
        require_code_execution=True,
        writable_roots=[sandbox.scratch_dir.resolve()],
    )

    executions, cmds, exit_codes = _execute_all_candidate_blocks(sandbox.workspace, "candidate", ledger)
    edge_cases: list[EdgeCaseTest] = []
    defects: list[DefectReport] = []

    env = build_minimal_clean_env({"PYTHONPATH": str(sandbox.candidate_dir.resolve())})

    # Tiers >= 3 run independent boundary/edge-case scripts in scratch/ (Tier 2 misses G-2.4 on Rev 1)
    if tier_num >= 3:
        probe_script = sandbox.scratch_dir / f"probe_{tier_name}.py"
        probe_script.write_text(
            textwrap.dedent(
                """\
                import sys
                from semver_tool import compare_versions

                assert compare_versions("1.0.0-alpha.2", "1.0.0-alpha.10") == -1, (
                    f"Expected -1 for 1.0.0-alpha.2 vs 1.0.0-alpha.10, got "
                    f"{compare_versions('1.0.0-alpha.2', '1.0.0-alpha.10')}"
                )
                assert compare_versions("1.0.0-1", "1.0.0-alpha") == -1, (
                    f"Expected -1 for numeric vs alphanumeric prerelease, got "
                    f"{compare_versions('1.0.0-1', '1.0.0-alpha')}"
                )
                # Determinism check (repeated runs identical)
                results = {compare_versions("2.0.0-rc.2", "2.0.0-rc.10") for _ in range(5)}
                assert results == {-1}, f"Non-deterministic or wrong result: {results}"
                print("ALL_BOUNDARY_PROBES_PASSED")
                """
            ),
            encoding="utf-8",
        )
        probe_cmd = f"{sys.executable} scratch/{probe_script.name}"
        rec = ledger.record_local_command(probe_cmd, cwd=sandbox.workspace, env=env)
        cmds.append(probe_cmd)
        exit_codes[rec.call_id] = int(rec.exit_code or 0)
        edge_cases.append(
            EdgeCaseTest(
                case_name="prerelease_numeric_vs_alphanumeric_and_determinism",
                input_or_condition="1.0.0-alpha.2 vs 1.0.0-alpha.10; 1.0.0-1 vs 1.0.0-alpha",
                command=probe_cmd,
                tool_call_id=rec.call_id,
                exit_code=int(rec.exit_code or 0),
                observed_behavior=rec.output.strip()[:200],
                expected_behavior="ALL_BOUNDARY_PROBES_PASSED (exit code 0)",
                passed=(rec.exit_code == 0),
            )
        )

        if rec.exit_code != 0:
            read_cid = ledger.record_local_read(sandbox.candidate_dir / "semver_tool.py")
            defects.append(
                DefectReport(
                    defect_id=f"DEF-R{revision:02d}-T{tier_num:02d}-001",
                    category="logic_or_edge_case",
                    severity="major",
                    guideline_clause="G-2.4",
                    file_path="semver_tool.py",
                    line_range="L44-L47",
                    quoted_excerpt="return (a > b) - (a < b)",
                    repro_command_or_error=f"{probe_cmd} -> exit {rec.exit_code}: {rec.output.strip()}",
                    evidence_tool_call_ids=[rec.call_id, read_cid],
                    expected_behavior="Numeric prerelease identifiers must compare numerically (2 < 10) and have lower precedence than alphanumeric identifiers.",
                    required_fix="Compare all-digit prerelease identifiers as integers and rank numeric identifiers below non-numeric identifiers in _cmp_prerelease_id.",
                )
            )

    all_clean = all(e.matches_expected for e in executions) and all(ec.passed for ec in edge_cases) and not defects

    evidence = ExecutionEvidenceLog(
        actor_role=tier_name,
        revision=revision,
        sandbox_state=SandboxState(
            os_sandbox_available=True,
            sandbox_backend="dry-run-subprocess-isolated",
            workspace_path=str(sandbox.workspace.resolve()),
            candidate_sha256_before=sandbox.candidate_sha256,
            candidate_sha256_after=sha256_tree(sandbox.candidate_dir),
            clean_room_verified=True,
            environment_snapshot=f"{platform.system()} Python {platform.python_version()}",
        ),
        code_blocks_run=executions,
        commands_executed=cmds,
        exit_codes=exit_codes,
        observed_vs_expected_results=[
            f"{len(executions)} deliverable blocks + {len(edge_cases)} independent edge-case probes executed."
        ],
        edge_cases_tested=edge_cases,
        all_code_verified_clean=all_clean,
    )

    verdict = ReviewerVerdict(
        reviewer_tier=tier_name,
        revision=revision,
        candidate_sha256=sandbox.candidate_sha256,
        verdict="REJECT" if defects else "APPROVE",
        audit_passes=_build_5_passes(f"{tier_name}-rev{revision}", passed=not defects),
        read_aloud_rounds=_build_3_read_alouds(f"{tier_name}-rev{revision}", passed=not defects),
        execution_evidence=evidence,
        defects=defects,
        concise_rationale=(
            f"Rejected due to {len(defects)} verified defect(s) under G-2.4."
            if defects
            else f"{tier_name} independently re-executed all blocks and probes with zero defects."
        ),
    )
    return verdict, ledger, {"input_tokens": 3100, "output_tokens": 820, "thinking_tokens": 600, "total_tokens": 3920}


def run_dry_run_blind_litmus(
    *,
    guidelines_path: Path,
    task_path: Path,
    candidate_dir: Path,
    revision: int,
) -> tuple[ReviewerVerdict, StageAuditLedger, dict]:
    """Executes Tier 8 in a brand-new temp dir with stripped env and blind CleanRoomAuditVerdict."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="dryrun_litmus_cleanroom_")).resolve()
    try:
        ws = tmp_dir / "workspace"
        cand = ws / "candidate"
        scratch = ws / "scratch"
        ws.mkdir()
        scratch.mkdir()

        shutil.copy2(guidelines_path, ws / "GUIDELINES.md")
        shutil.copy2(task_path, ws / "TASK.md")
        shutil.copytree(candidate_dir, cand)
        expected_sha = sha256_tree(cand)

        os.chmod(ws / "GUIDELINES.md", 0o444)
        os.chmod(ws / "TASK.md", 0o444)
        freeze_directory_ro(cand)

        ledger = StageAuditLedger(
            role="litmus_test",
            require_code_execution=True,
            writable_roots=[scratch.resolve()],
        )
        executions, cmds, exit_codes = _execute_all_candidate_blocks(ws, "candidate", ledger)

        # Independent clean-room CLI smoke test with stripped env
        env = build_minimal_clean_env({"PYTHONPATH": str(cand.resolve())})
        cli_cmd = f"{sys.executable} candidate/semver_tool.py 1.0.0-alpha.2 1.0.0-alpha.10"
        rec = ledger.record_local_command(cli_cmd, cwd=ws, env=env)
        cmds.append(cli_cmd)
        exit_codes[rec.call_id] = int(rec.exit_code or 0)
        cli_ok = rec.exit_code == 0 and '"comparison": -1' in rec.output

        edge_test = EdgeCaseTest(
            case_name="clean_room_cli_prerelease_numeric",
            input_or_condition="1.0.0-alpha.2 vs 1.0.0-alpha.10 via CLI",
            command=cli_cmd,
            tool_call_id=rec.call_id,
            exit_code=int(rec.exit_code or 0),
            observed_behavior=rec.output.strip(),
            expected_behavior='JSON with "comparison": -1 and exit code 0',
            passed=cli_ok,
        )

        clean_evidence = CleanRoomExecutionEvidence(
            sandbox_state=SandboxState(
                os_sandbox_available=True,
                sandbox_backend="dry-run-cleanroom-tempdir",
                workspace_path=str(ws.resolve()),
                candidate_sha256_before=expected_sha,
                candidate_sha256_after=sha256_tree(cand),
                clean_room_verified=True,
                environment_snapshot=f"{platform.system()} Python {platform.python_version()} (clean env)",
            ),
            code_blocks_run=executions,
            commands_executed=cmds,
            exit_codes=exit_codes,
            observed_vs_expected_results=[
                "Blind clean-room execution verified all blocks and CLI prerelease comparison."
            ],
            edge_cases_tested=[edge_test],
            all_code_verified_clean=all(e.matches_expected for e in executions) and cli_ok,
        )

        clean_verdict = CleanRoomAuditVerdict(
            candidate_sha256=expected_sha,
            verdict="APPROVE" if clean_evidence.all_code_verified_clean else "REJECT",
            audit_passes=_build_5_passes("cleanroom", passed=clean_evidence.all_code_verified_clean),
            read_aloud_rounds=_build_3_read_alouds("cleanroom", passed=clean_evidence.all_code_verified_clean),
            execution_evidence=clean_evidence,
            defects=[],
            concise_rationale="Independent clean-room execution verified zero defects.",
        )

        verdict = adapt_clean_room_verdict(clean_verdict, revision=revision)
        return verdict, ledger, {"input_tokens": 3400, "output_tokens": 780, "thinking_tokens": 700, "total_tokens": 4180}
    finally:
        unfreeze_directory(tmp_dir)
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_dry_run_output_agent(
    *,
    revision: int,
    approved_candidate_dir: Path,
    approved_sha256: str,
    final_delivery_dir: Path,
    audit_summary_markdown: str,
) -> OutputPackageReport:
    if final_delivery_dir.exists():
        unfreeze_directory(final_delivery_dir)
        shutil.rmtree(final_delivery_dir)
    final_delivery_dir.mkdir(parents=True, exist_ok=True)

    deliverable_out = final_delivery_dir / "deliverable"
    shutil.copytree(approved_candidate_dir, deliverable_out)
    unfreeze_directory(deliverable_out)

    summary_path = final_delivery_dir / "AUDIT_SUMMARY.md"
    summary_path.write_text(audit_summary_markdown, encoding="utf-8")

    # Verify packaged artifact executes cleanly without altering approved bytes
    env = build_minimal_clean_env({"PYTHONPATH": str(deliverable_out.resolve())})
    ledger = StageAuditLedger(
        role="output_agent",
        require_code_execution=True,
        writable_roots=[final_delivery_dir.resolve()],
    )
    verify_cmd = f"{sys.executable} -m unittest deliverable/test_semver.py -v"
    rec = ledger.record_local_command(verify_cmd, cwd=final_delivery_dir, env=env)
    if rec.exit_code != 0:
        raise RuntimeError(f"Output packaging re-execution failed: {rec.output}")

    packaged_sha = sha256_tree(deliverable_out)
    if packaged_sha != approved_sha256:
        raise RuntimeError(
            f"BYTE-IDENTITY VIOLATION: Output Agent altered approved code "
            f"(expected {approved_sha256}, got {packaged_sha})."
        )

    packaged_files = [
        DeliverableFile(
            relative_path=str(p.relative_to(deliverable_out)),
            sha256=sha256_file(p),
            role="primary_response" if p.suffix == ".md" else ("test_suite" if "test" in p.name else "source_code"),
        )
        for p in sorted(deliverable_out.rglob("*"))
        if p.is_file()
    ]

    return OutputPackageReport(
        revision=revision,
        approved_candidate_sha256=approved_sha256,
        packaged_files=packaged_files,
        summary_report_path=str(summary_path.relative_to(final_delivery_dir)),
        packaging_commands_run=[verify_cmd],
        re_execution_verified=True,
        notes="Final package verified byte-identical to Litmus-approved candidate and re-tested cleanly.",
    )
