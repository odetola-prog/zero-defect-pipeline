"""Blind Clean-Room Tier 8 Litmus Test launcher using headless `agy -p` (optional Docker isolation)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from orchestrator.hooks import RecordedCommand, StageAuditLedger
from orchestrator.isolation import (
    build_docker_cleanroom_command,
    build_minimal_clean_env,
    freeze_directory_ro,
    sha256_tree,
    unfreeze_directory,
)
from schemas.contracts import (
    CleanRoomAuditVerdict,
    DefectReport,
    ExecutionEvidenceLog,
    ReviewerVerdict,
)


def adapt_clean_room_verdict(
    clean_verdict: CleanRoomAuditVerdict,
    revision: int,
) -> ReviewerVerdict:
    """Converts a blind CleanRoomAuditVerdict into a ledger-compatible ReviewerVerdict externally.

    This ensures the Tier 8 Litmus prompt and JSON Schema never reveal pipeline metadata.
    """
    converted_defects = [
        DefectReport(
            defect_id=f"DEF-R{revision:02d}-T08-{idx:03d}",
            category=d.category,
            severity=d.severity,
            guideline_clause=d.guideline_clause,
            file_path=d.file_path,
            line_range=d.line_range,
            quoted_excerpt=d.quoted_excerpt,
            repro_command_or_error=d.repro_command_or_error,
            evidence_tool_call_ids=d.evidence_tool_call_ids,
            expected_behavior=d.expected_behavior,
            required_fix=d.required_fix,
        )
        for idx, d in enumerate(clean_verdict.defects, start=1)
    ]

    exec_log = ExecutionEvidenceLog(
        actor_role="litmus_test",
        revision=revision,
        sandbox_state=clean_verdict.execution_evidence.sandbox_state,
        code_blocks_run=clean_verdict.execution_evidence.code_blocks_run,
        commands_executed=clean_verdict.execution_evidence.commands_executed,
        exit_codes=clean_verdict.execution_evidence.exit_codes,
        observed_vs_expected_results=clean_verdict.execution_evidence.observed_vs_expected_results,
        edge_cases_tested=clean_verdict.execution_evidence.edge_cases_tested,
        all_code_verified_clean=clean_verdict.execution_evidence.all_code_verified_clean,
        undeclared_dependencies_detected=clean_verdict.execution_evidence.undeclared_dependencies_detected,
        non_determinism_detected=clean_verdict.execution_evidence.non_determinism_detected,
    )

    return ReviewerVerdict(
        reviewer_tier="litmus_test",
        revision=revision,
        candidate_sha256=clean_verdict.candidate_sha256,
        verdict=clean_verdict.verdict,
        audit_passes=clean_verdict.audit_passes,
        read_aloud_rounds=clean_verdict.read_aloud_rounds,
        execution_evidence=exec_log,
        defects=converted_defects,
        concise_rationale=clean_verdict.concise_rationale,
    )


def _load_hook_audit_ledger(audit_jsonl: Path, writable_roots: list[Path]) -> StageAuditLedger:
    ledger = StageAuditLedger(
        role="litmus_test",
        require_code_execution=True,
        writable_roots=writable_roots,
    )
    if not audit_jsonl.exists():
        return ledger
    for line in audit_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        cid = rec.get("tool_call_id") or ""
        if cid:
            ledger.seen_tool_calls.add(cid)
        if rec.get("tool_name") == "run_command" and cid:
            ledger.commands[cid] = RecordedCommand(
                call_id=cid,
                command_line=str(rec.get("command_line") or ""),
                started_at=float(rec.get("timestamp") or 0.0),
                finished_at=float(rec.get("timestamp") or 0.0),
                exit_code=rec.get("exit_code"),
                output=str(rec.get("result_excerpt") or ""),
                error=str(rec.get("error") or ""),
                output_sha256=str(rec.get("result_sha256") or ""),
            )
    return ledger


def run_blind_litmus_cli(
    *,
    repo_root: Path,
    guidelines_path: Path,
    task_path: Path,
    candidate_dir: Path,
    verdict_schema_path: Path,
    litmus_prompt_text: str,
    revision: int,
    model: str | None = None,
    effort: str | None = "high",
    timeout_seconds: int = 900,
    use_docker: bool = False,
    docker_image: str = "python:3.12-slim",
) -> tuple[ReviewerVerdict, StageAuditLedger, dict]:
    """Runs a completely isolated, blind Antigravity CLI (`agy -p`) clean-room session."""
    if shutil.which("agy") is None:
        raise RuntimeError(
            "Antigravity CLI (`agy`) not found on PATH. Authenticate once via `agy login`."
        )
    tmp_dir = Path(tempfile.mkdtemp(prefix="litmus_cleanroom_")).resolve()
    try:
        ws = tmp_dir / "workspace"
        cand = ws / "candidate"
        scratch = ws / "scratch"
        audit_log = tmp_dir / "litmus_hook_audit.jsonl"
        ws.mkdir()
        scratch.mkdir()

        shutil.copy2(guidelines_path, ws / "GUIDELINES.md")
        shutil.copy2(task_path, ws / "TASK.md")
        shutil.copytree(candidate_dir, cand)

        # Install ONLY the fail-closed execution-audit hooks inside cleanroom .agents/
        # (never copy scorecards, postmortems, or pipeline rules that reveal prior tiers)
        (ws / ".agents").mkdir(exist_ok=True)
        shutil.copy2(repo_root / ".agents" / "hooks.json", ws / ".agents" / "hooks.json")
        shutil.copytree(repo_root / "scripts", ws / "scripts")

        expected_sha = sha256_tree(cand)
        os.chmod(ws / "GUIDELINES.md", 0o444)
        os.chmod(ws / "TASK.md", 0o444)
        freeze_directory_ro(cand)

        session_settings = json.dumps(
            {
                "enableTerminalSandbox": True,
                "toolPermission": "proceed-in-sandbox",
                "permissions": {"deny": ["command(sudo)", "command(rm -rf /)"]},
            }
        )

        agy_cmd = [
            "agy",
            "-p",
            litmus_prompt_text.replace("{{CANDIDATE_SHA256}}", expected_sha),
            "--output-format",
            "json",
            "--json-schema",
            str(verdict_schema_path.resolve()),
            "--sandbox",
            "--disable-slash-commands",
            "--print-timeout",
            f"{timeout_seconds}s",
            "--settings",
            session_settings,
        ]
        if model:
            agy_cmd.extend(["--model", model])
        if effort:
            agy_cmd.extend(["--effort", effort])

        if use_docker:
            cmd = build_docker_cleanroom_command(
                ws, inner_command=agy_cmd, image=docker_image, allow_network=True
            )
        else:
            cmd = agy_cmd

        clean_env = build_minimal_clean_env(
            {
                "ZDP_WRITABLE_ROOTS": str(scratch.resolve()),
                "ZDP_HOOK_AUDIT_LOG": str(audit_log.resolve()),
                **{
                    k: v
                    for k, v in os.environ.items()
                    if k in {"GEMINI_API_KEY", "XDG_CONFIG_HOME"}
                },
            }
        )

        proc = subprocess.run(
            cmd,
            cwd=str(ws),
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds + 30,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Litmus CLI process failed (rc={proc.returncode}): {proc.stderr[:1000]}"
            )

        envelope = json.loads(proc.stdout)
        if envelope.get("status") != "SUCCESS" or "structured_output" not in envelope:
            raise RuntimeError(f"Litmus CLI returned non-success envelope: {envelope}")

        clean_verdict = CleanRoomAuditVerdict.model_validate(envelope["structured_output"])
        verdict = adapt_clean_room_verdict(clean_verdict, revision=revision)
        ledger = _load_hook_audit_ledger(audit_log, writable_roots=[scratch.resolve()])
        usage = envelope.get("usage") or {}
        return verdict, ledger, usage
    finally:
        unfreeze_directory(tmp_dir)
        shutil.rmtree(tmp_dir, ignore_errors=True)
