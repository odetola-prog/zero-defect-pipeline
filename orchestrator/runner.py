#!/usr/bin/env python3
"""Deterministic 9-stage Python Host Orchestrator for Google Antigravity."""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel

from orchestrator.agy_cli_driver import run_agy_cli_stage
from orchestrator.dry_run_driver import (
    run_dry_run_author,
    run_dry_run_blind_litmus,
    run_dry_run_output_agent,
    run_dry_run_reviewer,
)
from orchestrator.hooks import StageAuditLedger
from orchestrator.isolation import (
    freeze_directory_ro,
    prepare_stage_sandbox,
    run_regression_suite,
    sha256_file,
    sha256_tree,
    unfreeze_directory,
)
from orchestrator.litmus_cli import run_blind_litmus_cli
from orchestrator.scorecard import AccountabilityEngine
from orchestrator.validators import (
    detect_reviewer_conflict,
    validate_rejection_defects,
    verify_execution_evidence,
)
from schemas.contracts import (
    AuthorSubmission,
    DefectReport,
    EscapedDefectAttribution,
    GateOutcomeRecord,
    OrchestratorLedger,
    OutputPackageReport,
    RegressionCheck,
    ReviewerVerdict,
    RevisionRecord,
    TokenUsageSummary,
)
from schemas.export_json_schemas import export_all

T = TypeVar("T", bound=BaseModel)

REVIEW_TIERS: list[tuple[str, int, str, str]] = [
    ("peer_reviewer", 2, "gemini-4-carbon", "high"),
    ("lead_reviewer", 3, "gemini-4-carbon", "high"),
    ("head_reviewer", 4, "gemini-4-carbon", "high"),
    ("supervisor_reviewer", 5, "gemini-4-neon", "high"),
    ("superintendent", 6, "gemini-4-neon", "xhigh"),
    ("chief_judge", 7, "gemini-4-neon", "xhigh"),
]


def _resolve_thinking_level(level_name: str):
    from google.antigravity import ThinkingLevel

    mapping = {
        "minimal": ThinkingLevel.MINIMAL,
        "low": ThinkingLevel.LOW,
        "medium": ThinkingLevel.MEDIUM,
        "high": ThinkingLevel.HIGH,
        "xhigh": ThinkingLevel.EXTRA_HIGH,
    }
    return mapping.get(level_name.lower(), ThinkingLevel.HIGH)


def _add_usage(total: TokenUsageSummary, raw: dict[str, Any]) -> TokenUsageSummary:
    delta = TokenUsageSummary(
        input_tokens=int(raw.get("input_tokens") or raw.get("prompt_token_count") or 0),
        output_tokens=int(raw.get("output_tokens") or raw.get("candidates_token_count") or 0),
        thinking_tokens=int(raw.get("thinking_tokens") or raw.get("thoughts_token_count") or 0),
        total_tokens=int(raw.get("total_tokens") or raw.get("total_token_count") or 0),
    )
    total.input_tokens += delta.input_tokens
    total.output_tokens += delta.output_tokens
    total.thinking_tokens += delta.thinking_tokens
    total.total_tokens += delta.total_tokens
    return delta


def load_tier_prompt(
    repo_root: Path,
    tier_name: str,
    tier_num: int,
    accountability: AccountabilityEngine,
) -> str:
    if tier_name == "chief_judge":
        template = (repo_root / "prompts" / "chief_judge.md").read_text(encoding="utf-8")
    else:
        template = (repo_root / "prompts" / "reviewer_base.md").read_text(encoding="utf-8")
    lenses = json.loads((repo_root / "prompts" / "tier_lenses.json").read_text(encoding="utf-8"))
    calibration = accountability.format_calibration_block(tier_name)
    return (
        template.replace("{{TIER_TITLE}}", tier_name.replace("_", " ").title())
        .replace("{{TIER_NUMBER}}", str(tier_num))
        .replace("{{TIER_LENS_DESCRIPTION}}", lenses.get(tier_name, ""))
        .replace("{{INJECTED_POSTMORTEM_LESSONS}}", calibration)
    )


async def run_live_sdk_stage(
    *,
    role: str,
    model_name: str,
    thinking_level_name: str,
    system_instructions: str,
    prompt: str,
    stage_workspace: Path,
    writable_roots: list[Path],
    app_data_dir: Path,
    skills_dir: Path | None,
    response_model: type[T],
    require_code_execution: bool = True,
    max_tokens_budget: int = 250_000,
    timeout_seconds: float = 900.0,
) -> tuple[T, StageAuditLedger, dict[str, Any], str]:
    """Runs a single isolated stage via the official `google-antigravity` Python SDK."""
    from google.antigravity import (
        Agent,
        BuiltinTools,
        CapabilitiesConfig,
        CompactionConfig,
        GeminiAPIEndpoint,
        GeminiModelOptions,
        LocalAgentConfig,
        ModelOutputRetryConfig,
        ModelTarget,
        RetryConfig,
        ToolOutputTruncationConfig,
        policy,
        types,
    )

    ws_str = str(stage_workspace.resolve())
    app_data_str = str(app_data_dir.resolve())
    app_data_dir.mkdir(parents=True, exist_ok=True)

    ledger = StageAuditLedger(
        role=role,
        require_code_execution=require_code_execution,
        writable_roots=[p.resolve() for p in writable_roots],
    )
    # SDK constraint: conversation_id must be >= 32 chars matching ^[a-zA-Z0-9-]+$
    conv_id = f"zdp-{role.replace('_', '-')}-{uuid.uuid4()}"

    config = LocalAgentConfig(
        model=ModelTarget(
            name=model_name,
            endpoint=GeminiAPIEndpoint(
                options=GeminiModelOptions(
                    thinking_level=_resolve_thinking_level(thinking_level_name)
                )
            ),
        ),
        system_instructions=system_instructions,
        workspaces=[ws_str],
        app_data_dir=app_data_str,
        conversation_id=conv_id,
        session_continuation_mode=types.SessionContinuationMode.CREATE_ONLY,
        skills_paths=[str(skills_dir.resolve())] if skills_dir else None,
        response_schema=response_model,
        compaction_config=CompactionConfig(token_threshold=80_000),
        budget_config=types.BudgetConfig(
            max_model_calls=45,
            max_tool_calls=90,
            max_total_tokens=max_tokens_budget,
            scope=types.BudgetScope.LIFETIME,
        ),
        retry_config=RetryConfig(
            model_output_retry=ModelOutputRetryConfig(max_retries=4)
        ),
        capabilities=CapabilitiesConfig(
            enable_subagents=False,
            enabled_tools=[
                BuiltinTools.VIEW_FILE,
                BuiltinTools.CREATE_FILE,
                BuiltinTools.EDIT_FILE,
                BuiltinTools.RUN_COMMAND,
                BuiltinTools.FINISH,
            ],
            run_command_config=types.RunCommandConfig(
                enable_sandbox=True,
                timeout_seconds=120.0,
                enable_daemons=False,
            ),
            tool_output_truncation_config=ToolOutputTruncationConfig(max_tokens=8_000),
        ),
        policies=[
            policy.workspace_only([ws_str]),
            policy.deny(
                BuiltinTools.RUN_COMMAND.value,
                when=lambda args: bool(args.get("BypassSandbox")),
                name="block-sandbox-bypass",
                reason="Unsandboxed command execution is strictly prohibited.",
            ),
            policy.allow_all(),
        ],
        hooks=ledger.build_sdk_hooks(),
    )

    async with Agent(config) as agent:
        if agent.sandbox_status is not None and not agent.sandbox_status.available:
            raise RuntimeError(
                f"OS terminal sandbox unavailable for '{role}': "
                f"{agent.sandbox_status.unavailable_reason}"
            )
        response = await agent.chat(prompt)
        payload = await asyncio.wait_for(response.structured_output(), timeout=timeout_seconds)
        if response.stop_reason != types.StopReason.UNSPECIFIED:
            raise RuntimeError(
                f"Stage '{role}' halted early: stop_reason={response.stop_reason.value}"
            )
        if payload is None:
            raise RuntimeError(f"Stage '{role}' failed to return a schema-valid finish payload.")
        validated = response_model.model_validate(payload)
        usage = (
            agent.conversation.total_usage.model_dump()
            if agent.conversation.total_usage
            else {}
        )
        return validated, ledger, usage, conv_id


def _build_audit_summary_md(ledger: OrchestratorLedger, scorecards_path: Path) -> str:
    lines = [
        f"# Audit & Execution Verification Summary (`{ledger.run_id}`)",
        "",
        f"- **Status:** `{ledger.status}`",
        f"- **Mode:** `{ledger.mode}`",
        f"- **Final Approved Revision:** `rev_{ledger.current_revision:03d}`",
        f"- **Canonical Guidelines SHA-256:** `{ledger.guidelines_sha256}`",
        f"- **Canonical Task SHA-256:** `{ledger.task_sha256}`",
        f"- **Cumulative Tokens:** `{ledger.cumulative_usage.total_tokens}`",
        "",
        "## Revision & Gate Verification Trail",
        "",
    ]
    for rev in ledger.revisions:
        lines.append(f"### Revision {rev.revision} (`candidate_sha256={rev.candidate_sha256[:16]}...`)")
        lines.append("")
        lines.append("| Gate | Verdict | Hook-Verified Commands | Duration (s) | Accepted Defects | Discarded FPs |")
        lines.append("| :--- | :--- | ---: | ---: | :--- | :--- |")
        for g in rev.gate_outcomes:
            lines.append(
                f"| `{g.gate}` | `{g.verdict}` | {g.hook_verified_commands} | "
                f"{g.duration_seconds:.2f} | {', '.join(g.defects_accepted) or '-'} | "
                f"{', '.join(g.defects_discarded_as_false_positive) or '-'} |"
            )
        if rev.escaped_defect_attributions:
            lines.append("")
            lines.append("**Escaped Defect Attributions:**")
            for esc in rev.escaped_defect_attributions:
                lines.append(
                    f"- `{esc.defect_id}` ({esc.severity} `{esc.category}`, clause `{esc.guideline_clause}`): "
                    f"caught by `{esc.caught_by}`; penalized `{', '.join(esc.missed_by)}`."
                )
        lines.append("")
    lines.append(f"Accountability scorecards persisted at `{scorecards_path}`.")
    return "\n".join(lines) + "\n"


def _to_cli_effort(level_name: str) -> str:
    return "max" if level_name.lower() in ("xhigh", "extra_high", "max") else level_name.lower()


async def run_pipeline(
    *,
    repo_root: Path,
    guidelines_path: Path,
    task_path: Path,
    mode: Literal["agy-cli", "dry-run", "live"] = "agy-cli",
    model_override: str | None = None,
    max_revisions: int = 6,
    use_docker_litmus: bool = False,
    run_id: str | None = None,
) -> OrchestratorLedger:
    run_id = run_id or f"run-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    run_root = (repo_root / "runs" / run_id).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    ledger_path = run_root / "ledger.json"
    skills_dir = repo_root / ".agents" / "skills"
    generated_schemas_dir = repo_root / "schemas" / "generated"
    export_all(generated_schemas_dir)

    accountability = AccountabilityEngine(repo_root / "state")

    ledger = OrchestratorLedger(
        run_id=run_id,
        mode=mode,
        guidelines_path=str(guidelines_path.resolve()),
        guidelines_sha256=sha256_file(guidelines_path),
        task_path=str(task_path.resolve()),
        task_sha256=sha256_file(task_path),
        max_revisions=max_revisions,
    )

    def persist_ledger() -> None:
        ledger_path.write_text(ledger.model_dump_json(indent=2) + "\n", encoding="utf-8")

    seen_candidate_hashes: set[str] = set()
    active_defects: list[DefectReport] = []
    historical_defects: list[DefectReport] = []
    clause_rejection_counts: dict[str, int] = {}

    for rev in range(1, max_revisions + 1):
        ledger.current_revision = rev
        ledger.current_gate = "author"
        persist_ledger()

        rev_dir = run_root / "revisions" / f"rev_{rev:03d}"
        author_ws = rev_dir / "author_ws"
        author_ws.mkdir(parents=True, exist_ok=True)
        shutil.copy2(guidelines_path, author_ws / "GUIDELINES.md")
        shutil.copy2(task_path, author_ws / "TASK.md")
        (author_ws / "deliverable").mkdir(exist_ok=True)
        (author_ws / "scratch").mkdir(exist_ok=True)

        # --- STAGE 1: AUTHOR (Phase A Drafting + Phase B Hostile Self-Review) ---
        t0 = time.monotonic()
        if mode == "dry-run":
            author_sub, author_audit, raw_usage = run_dry_run_author(
                revision=rev,
                author_ws=author_ws,
                active_defects=[d.model_dump() for d in active_defects],
            )
            author_conv_id = f"dryrun-author-rev{rev:02d}-{uuid.uuid4().hex[:16]}"
        else:
            author_card = accountability.get_card("author", "high")
            author_thinking = "xhigh" if rev >= 2 else author_card.active_thinking_level
            author_sys = (repo_root / "prompts" / "author.md").read_text(encoding="utf-8").replace(
                "{{INJECTED_POSTMORTEM_LESSONS}}",
                accountability.format_calibration_block("author"),
            )
            author_turn_prompt = (
                f"Revision {rev}. Read GUIDELINES.md and TASK.md and create the complete "
                f"deliverable inside deliverable/. Active defects to resolve: "
                f"{json.dumps([d.model_dump() for d in active_defects], indent=2)}"
            )
            if mode == "agy-cli":
                author_sub, author_audit, raw_usage, author_conv_id = run_agy_cli_stage(
                    repo_root=repo_root,
                    role="author",
                    full_prompt=f"{author_sys}\n\n---\n\n{author_turn_prompt}",
                    stage_workspace=author_ws,
                    writable_roots=[author_ws / "deliverable", author_ws / "scratch"],
                    schema_path=generated_schemas_dir / "author_submission.schema.json",
                    response_model=AuthorSubmission,
                    audit_log_path=rev_dir / "hook_audit_author.jsonl",
                    model=model_override,
                    effort=_to_cli_effort(author_thinking),
                )
            else:
                author_sub, author_audit, raw_usage, author_conv_id = await run_live_sdk_stage(
                    role="author",
                    model_name=model_override or "gemini-4-neon",
                    thinking_level_name=author_thinking,
                    system_instructions=author_sys,
                    prompt=author_turn_prompt,
                    stage_workspace=author_ws,
                    writable_roots=[author_ws / "deliverable", author_ws / "scratch"],
                    app_data_dir=rev_dir / "appdata_author",
                    skills_dir=skills_dir,
                    response_model=AuthorSubmission,
                )
        author_dur = round(time.monotonic() - t0, 3)

        # Freeze immutable candidate snapshot
        candidate_dir = rev_dir / "candidate"
        if candidate_dir.exists():
            unfreeze_directory(candidate_dir)
            shutil.rmtree(candidate_dir)
        shutil.copytree(author_ws / "deliverable", candidate_dir)
        cand_sha = sha256_tree(candidate_dir)
        freeze_directory_ro(candidate_dir)

        rev_rec = RevisionRecord(
            revision=rev,
            candidate_dir=str(candidate_dir),
            candidate_sha256=cand_sha,
        )
        ledger.revisions.append(rev_rec)

        # Register any regression checks contributed by Author's defect resolutions
        for res in author_sub.prior_defect_resolutions:
            if not any(c.defect_id == res.defect_id for c in ledger.regression_suite):
                ledger.regression_suite.append(
                    RegressionCheck(
                        defect_id=res.defect_id,
                        repro_command=res.regression_check_command,
                        expected_exit_code=0,
                        added_in_revision=rev,
                    )
                )

        # Verify Author execution evidence against host hook ledger
        author_gate_errs = verify_execution_evidence(
            author_sub.execution_evidence,
            author_audit,
            expected_candidate_sha=cand_sha,
            candidate_dir=candidate_dir,
        )
        author_usage = _add_usage(ledger.cumulative_usage, raw_usage)
        rev_rec.gate_outcomes.append(
            GateOutcomeRecord(
                gate="author",
                conversation_id=author_conv_id,
                verdict="GATE_ERROR" if author_gate_errs else "SUBMITTED",
                hook_verified_commands=len(author_audit.commands),
                duration_seconds=author_dur,
                usage=author_usage,
            )
        )
        persist_ledger()

        if author_gate_errs:
            accountability.record_execution_gate_violation("author")
            ledger.status = "FAILED_EXECUTION_GATE"
            ledger.escalation_reason = "; ".join(author_gate_errs)
            persist_ledger()
            return ledger

        # Oscillation guard: halt if Author produced a byte-identical previously rejected candidate
        if cand_sha in seen_candidate_hashes:
            ledger.status = "ESCALATED_OSCILLATION"
            ledger.escalation_reason = (
                f"Revision {rev} reproduced a previously rejected candidate SHA-256 ({cand_sha})."
            )
            persist_ledger()
            return ledger
        seen_candidate_hashes.add(cand_sha)

        # Run accumulated regression suite automatically BEFORE spending Reviewer tokens
        if ledger.regression_suite:
            reg_sandbox = prepare_stage_sandbox(
                rev_dir / "sandboxes" / "regression_runner",
                guidelines_path,
                task_path,
                candidate_dir,
                freeze_candidate=True,
            )
            reg_failures = run_regression_suite(ledger.regression_suite, reg_sandbox)
            if reg_failures:
                active_defects = [
                    DefectReport(
                        defect_id=f"DEF-R{rev:02d}-T01-{idx:03d}",
                        category="regression",
                        severity="major",
                        guideline_clause="EXECUTION_INVARIANT",
                        file_path="deliverable.md",
                        line_range="N/A",
                        quoted_excerpt=f"Regression failure for {f['defect_id']}",
                        repro_command_or_error=f"{f['command']} -> exit {f['actual_exit_code']}: {f['stderr']}",
                        evidence_tool_call_ids=["orchestrator-regression-runner"],
                        expected_behavior=f"Exit code {f['expected_exit_code']}",
                        required_fix=f"Fix regression introduced for {f['defect_id']}.",
                    )
                    for idx, f in enumerate(reg_failures, start=1)
                ]
                continue

        # --- STAGES 2–7: SEQUENTIAL REVIEW CHAIN (Peer -> Chief Judge) ---
        approved_by: list[str] = []
        rejected_in_rev = False

        for tier_name, tier_num, default_model, default_thinking in REVIEW_TIERS:
            ledger.current_gate = tier_name
            persist_ledger()

            tier_sandbox = prepare_stage_sandbox(
                rev_dir / "sandboxes" / tier_name,
                guidelines_path,
                task_path,
                candidate_dir,
                freeze_candidate=True,
            )

            t0 = time.monotonic()
            if mode == "dry-run":
                verdict, tier_audit, raw_usage = run_dry_run_reviewer(
                    tier_name=tier_name,
                    tier_num=tier_num,
                    revision=rev,
                    sandbox=tier_sandbox,
                )
                tier_conv_id = f"dryrun-{tier_name.replace('_', '-')}-rev{rev:02d}-{uuid.uuid4().hex[:12]}"
            else:
                card = accountability.get_card(tier_name, default_thinking)
                sys_prompt = load_tier_prompt(repo_root, tier_name, tier_num, accountability)
                tier_turn_prompt = (
                    f"Audit candidate/ (SHA-256: {cand_sha}) strictly against GUIDELINES.md "
                    f"and TASK.md. Execute every code block and write edge-case probes in scratch/."
                )
                if mode == "agy-cli":
                    verdict, tier_audit, raw_usage, tier_conv_id = run_agy_cli_stage(
                        repo_root=repo_root,
                        role=tier_name,
                        full_prompt=f"{sys_prompt}\n\n---\n\n{tier_turn_prompt}",
                        stage_workspace=tier_sandbox.workspace,
                        writable_roots=[tier_sandbox.scratch_dir],
                        schema_path=generated_schemas_dir / "reviewer_verdict.schema.json",
                        response_model=ReviewerVerdict,
                        audit_log_path=rev_dir / f"hook_audit_{tier_name}.jsonl",
                        model=model_override,
                        effort=_to_cli_effort(card.active_thinking_level),
                    )
                else:
                    verdict, tier_audit, raw_usage, tier_conv_id = await run_live_sdk_stage(
                        role=tier_name,
                        model_name=model_override or default_model,
                        thinking_level_name=card.active_thinking_level,
                        system_instructions=sys_prompt,
                        prompt=tier_turn_prompt,
                        stage_workspace=tier_sandbox.workspace,
                        writable_roots=[tier_sandbox.scratch_dir],
                        app_data_dir=rev_dir / f"appdata_{tier_name}",
                        skills_dir=skills_dir,
                        response_model=ReviewerVerdict,
                    )
            tier_dur = round(time.monotonic() - t0, 3)

            # Out-of-band execution verification
            gate_errs = verify_execution_evidence(
                verdict.execution_evidence,
                tier_audit,
                expected_candidate_sha=cand_sha,
                candidate_dir=tier_sandbox.candidate_dir,
            )
            tier_usage = _add_usage(ledger.cumulative_usage, raw_usage)

            if gate_errs:
                accountability.record_execution_gate_violation(tier_name)
                rev_rec.gate_outcomes.append(
                    GateOutcomeRecord(
                        gate=tier_name,
                        conversation_id=tier_conv_id,
                        verdict="GATE_ERROR",
                        hook_verified_commands=len(tier_audit.commands),
                        duration_seconds=tier_dur,
                        usage=tier_usage,
                    )
                )
                ledger.status = "FAILED_EXECUTION_GATE"
                ledger.escalation_reason = f"{tier_name}: {'; '.join(gate_errs)}"
                persist_ledger()
                return ledger

            # Save per-tier verdict artifact
            verdicts_dir = rev_dir / "verdicts"
            verdicts_dir.mkdir(exist_ok=True)
            (verdicts_dir / f"{tier_num:02d}_{tier_name}.json").write_text(
                verdict.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )

            if verdict.verdict == "REJECT":
                fp_filter = validate_rejection_defects(
                    verdict.defects, guidelines_path, tier_sandbox.candidate_dir, tier_audit
                )
                if fp_filter.rejected_as_false_positive:
                    accountability.record_false_positive_penalty(
                        tier_name, count=len(fp_filter.rejected_as_false_positive)
                    )

                if not fp_filter.valid_defects:
                    # Every reported defect was an ungrounded false positive -> do NOT bounce Author
                    rev_rec.gate_outcomes.append(
                        GateOutcomeRecord(
                            gate=tier_name,
                            conversation_id=tier_conv_id,
                            verdict="APPROVE",
                            hook_verified_commands=len(tier_audit.commands),
                            duration_seconds=tier_dur,
                            usage=tier_usage,
                            defects_discarded_as_false_positive=[
                                d.defect_id for d, _ in fp_filter.rejected_as_false_positive
                            ],
                        )
                    )
                    approved_by.append(tier_name)
                    persist_ledger()
                    continue

                # Check for reviewer conflict / same-clause ping-pong deadlock
                conflicts = detect_reviewer_conflict(historical_defects, fp_filter.valid_defects)
                for d in fp_filter.valid_defects:
                    clause_rejection_counts[d.guideline_clause] = (
                        clause_rejection_counts.get(d.guideline_clause, 0) + 1
                    )
                if conflicts and any(
                    c > ledger.max_same_clause_rejections for c in clause_rejection_counts.values()
                ):
                    ledger.status = "ESCALATED_AMBIGUOUS_GUIDELINE"
                    ledger.escalation_reason = (
                        f"Conflicting reviewer directives detected on overlapping spans: "
                        f"{[(a.defect_id, b.defect_id) for a, b in conflicts]}"
                    )
                    persist_ledger()
                    return ledger

                # Valid defect -> penalize missed tiers & Author, route back to Author
                missed_roles = ["author", *approved_by]
                accountability.record_valid_rejection(tier_name, fp_filter.valid_defects)
                accountability.record_escaped_defects(
                    caught_by=tier_name,
                    missed_by=missed_roles,
                    defects=fp_filter.valid_defects,
                )
                for d in fp_filter.valid_defects:
                    rev_rec.escaped_defect_attributions.append(
                        EscapedDefectAttribution(
                            defect_id=d.defect_id,
                            caught_by=tier_name,
                            missed_by=missed_roles,
                            severity=d.severity,
                            category=d.category,
                            guideline_clause=d.guideline_clause,
                        )
                    )

                rev_rec.gate_outcomes.append(
                    GateOutcomeRecord(
                        gate=tier_name,
                        conversation_id=tier_conv_id,
                        verdict="REJECT",
                        hook_verified_commands=len(tier_audit.commands),
                        duration_seconds=tier_dur,
                        usage=tier_usage,
                        defects_accepted=[d.defect_id for d in fp_filter.valid_defects],
                        defects_discarded_as_false_positive=[
                            d.defect_id for d, _ in fp_filter.rejected_as_false_positive
                        ],
                    )
                )
                active_defects = fp_filter.valid_defects
                historical_defects.extend(fp_filter.valid_defects)
                rejected_in_rev = True
                persist_ledger()
                break

            rev_rec.gate_outcomes.append(
                GateOutcomeRecord(
                    gate=tier_name,
                    conversation_id=tier_conv_id,
                    verdict="APPROVE",
                    hook_verified_commands=len(tier_audit.commands),
                    duration_seconds=tier_dur,
                    usage=tier_usage,
                )
            )
            approved_by.append(tier_name)
            persist_ledger()

        if rejected_in_rev:
            continue

        # --- STAGE 8: BLIND CLEAN-ROOM LITMUS TEST ---
        ledger.current_gate = "litmus_test"
        persist_ledger()
        t0 = time.monotonic()
        if mode == "dry-run":
            litmus_verdict, litmus_audit, raw_usage = run_dry_run_blind_litmus(
                guidelines_path=guidelines_path,
                task_path=task_path,
                candidate_dir=candidate_dir,
                revision=rev,
            )
            litmus_conv_id = f"dryrun-litmus-cleanroom-rev{rev:02d}-{uuid.uuid4().hex[:10]}"
        else:
            litmus_verdict, litmus_audit, raw_usage = run_blind_litmus_cli(
                repo_root=repo_root,
                guidelines_path=guidelines_path,
                task_path=task_path,
                candidate_dir=candidate_dir,
                verdict_schema_path=generated_schemas_dir / "litmus_verdict.schema.json",
                litmus_prompt_text=(repo_root / "prompts" / "litmus_blind.md").read_text(encoding="utf-8"),
                revision=rev,
                model=model_override,
                effort="max",
                use_docker=use_docker_litmus,
            )
            litmus_conv_id = f"cli-litmus-cleanroom-rev{rev:02d}-{uuid.uuid4().hex[:10]}"
        litmus_dur = round(time.monotonic() - t0, 3)

        litmus_gate_errs = verify_execution_evidence(
            litmus_verdict.execution_evidence,
            litmus_audit,
            expected_candidate_sha=cand_sha,
            candidate_dir=candidate_dir,
        )
        litmus_usage = _add_usage(ledger.cumulative_usage, raw_usage)
        (rev_dir / "verdicts" / "08_litmus_test.json").write_text(
            litmus_verdict.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )

        if litmus_gate_errs:
            ledger.status = "FAILED_EXECUTION_GATE"
            ledger.escalation_reason = f"litmus_test: {'; '.join(litmus_gate_errs)}"
            persist_ledger()
            return ledger

        if litmus_verdict.verdict == "REJECT":
            missed_roles = ["author", *approved_by]
            accountability.record_valid_rejection("litmus_test", litmus_verdict.defects)
            accountability.record_escaped_defects(
                caught_by="litmus_test",
                missed_by=missed_roles,
                defects=litmus_verdict.defects,
            )
            for d in litmus_verdict.defects:
                rev_rec.escaped_defect_attributions.append(
                    EscapedDefectAttribution(
                        defect_id=d.defect_id,
                        caught_by="litmus_test",
                        missed_by=missed_roles,
                        severity=d.severity,
                        category=d.category,
                        guideline_clause=d.guideline_clause,
                    )
                )
            rev_rec.gate_outcomes.append(
                GateOutcomeRecord(
                    gate="litmus_test",
                    conversation_id=litmus_conv_id,
                    verdict="REJECT",
                    hook_verified_commands=len(litmus_audit.commands),
                    duration_seconds=litmus_dur,
                    usage=litmus_usage,
                    defects_accepted=[d.defect_id for d in litmus_verdict.defects],
                )
            )
            active_defects = litmus_verdict.defects
            historical_defects.extend(litmus_verdict.defects)
            persist_ledger()
            continue

        rev_rec.gate_outcomes.append(
            GateOutcomeRecord(
                gate="litmus_test",
                conversation_id=litmus_conv_id,
                verdict="APPROVE",
                hook_verified_commands=len(litmus_audit.commands),
                duration_seconds=litmus_dur,
                usage=litmus_usage,
            )
        )

        # --- STAGE 9: OUTPUT AGENT (Packaging + Byte-Identity Verification) ---
        ledger.current_gate = "output_agent"
        accountability.record_clean_end_to_end_rewards(
            ["author", *approved_by, "litmus_test"], first_pass_author=(rev == 1)
        )
        ledger.status = "APPROVED_AND_DELIVERED"
        final_dir = run_root / "final_delivery"
        summary_md = _build_audit_summary_md(ledger, accountability.scorecards_path)

        t0 = time.monotonic()
        if mode == "dry-run":
            pkg_report = run_dry_run_output_agent(
                revision=rev,
                approved_candidate_dir=candidate_dir,
                approved_sha256=cand_sha,
                final_delivery_dir=final_dir,
                audit_summary_markdown=summary_md,
            )
            out_conv_id = f"dryrun-output-agent-rev{rev:02d}-{uuid.uuid4().hex[:12]}"
            out_usage = TokenUsageSummary()
        else:
            out_ws = rev_dir / "sandboxes" / "output_agent"
            out_ws.mkdir(parents=True, exist_ok=True)
            shutil.copytree(candidate_dir, out_ws / "candidate")
            freeze_directory_ro(out_ws / "candidate")
            (out_ws / "final_delivery").mkdir(exist_ok=True)
            (out_ws / "ledger_summary.md").write_text(summary_md, encoding="utf-8")
            out_sys = (repo_root / "prompts" / "output_agent.md").read_text(encoding="utf-8")
            out_turn_prompt = f"Package approved candidate/ (SHA-256: {cand_sha}) into final_delivery/."
            if mode == "agy-cli":
                pkg_report, _, raw_out_usage, out_conv_id = run_agy_cli_stage(
                    repo_root=repo_root,
                    role="output_agent",
                    full_prompt=f"{out_sys}\n\n---\n\n{out_turn_prompt}",
                    stage_workspace=out_ws,
                    writable_roots=[out_ws / "final_delivery"],
                    schema_path=generated_schemas_dir / "output_package.schema.json",
                    response_model=OutputPackageReport,
                    audit_log_path=rev_dir / "hook_audit_output_agent.jsonl",
                    model=model_override,
                    effort="medium",
                    require_code_execution=False,
                    include_protocol_skill=False,
                )
            else:
                pkg_report, _, raw_out_usage, out_conv_id = await run_live_sdk_stage(
                    role="output_agent",
                    model_name=model_override or "gemini-4-hydrogen",
                    thinking_level_name="medium",
                    system_instructions=out_sys,
                    prompt=out_turn_prompt,
                    stage_workspace=out_ws,
                    writable_roots=[out_ws / "final_delivery"],
                    app_data_dir=rev_dir / "appdata_output",
                    skills_dir=None,
                    response_model=OutputPackageReport,
                    require_code_execution=False,
                )
            shutil.copytree(out_ws / "final_delivery", final_dir, dirs_exist_ok=True)
            packaged_deliverable = final_dir / "deliverable"
            if packaged_deliverable.exists():
                packaged_sha = sha256_tree(packaged_deliverable)
                if packaged_sha != cand_sha:
                    raise RuntimeError(
                        f"BYTE-IDENTITY VIOLATION in Output Agent: expected {cand_sha}, got {packaged_sha}"
                    )
            out_usage = _add_usage(ledger.cumulative_usage, raw_out_usage)

        rev_rec.gate_outcomes.append(
            GateOutcomeRecord(
                gate="output_agent",
                conversation_id=out_conv_id,
                verdict="PACKAGED",
                hook_verified_commands=len(pkg_report.packaging_commands_run),
                duration_seconds=round(time.monotonic() - t0, 3),
                usage=out_usage,
            )
        )
        (final_dir / "package_report.json").write_text(
            pkg_report.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        ledger.final_delivery_dir = str(final_dir)
        persist_ledger()
        return ledger

    ledger.status = "ESCALATED_MAX_REVISIONS"
    ledger.escalation_reason = (
        f"Candidate failed to clear all 8 gates within max_revisions={max_revisions}."
    )
    persist_ledger()
    return ledger


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the 9-stage Zero-Defect Antigravity Pipeline.")
    parser.add_argument(
        "--mode",
        choices=["agy-cli", "dry-run", "live"],
        default="agy-cli",
        help="agy-cli (Antigravity CLI only, zero API key), dry-run (local smoke test), or live (Python SDK).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model override (omit in agy-cli mode to use your Antigravity account default).",
    )
    parser.add_argument("--guidelines", type=Path, default=None)
    parser.add_argument("--task", type=Path, default=None)
    parser.add_argument("--max-revisions", type=int, default=6)
    parser.add_argument("--docker-litmus", action="store_true")
    parser.add_argument("--run-id", type=str, default=None)
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parent.parent
    default_dir = Path("examples/semver_smoke_test") if args.mode == "dry-run" else Path("inputs")
    g_arg = args.guidelines or (default_dir / "GUIDELINES.md")
    t_arg = args.task or (default_dir / "TASK.md")
    guidelines = g_arg if g_arg.is_absolute() else (repo_root / g_arg)
    task = t_arg if t_arg.is_absolute() else (repo_root / t_arg)

    result = asyncio.run(
        run_pipeline(
            repo_root=repo_root,
            guidelines_path=guidelines,
            task_path=task,
            mode=args.mode,
            model_override=args.model,
            max_revisions=args.max_revisions,
            use_docker_litmus=args.docker_litmus,
            run_id=args.run_id,
        )
    )
    print(
        json.dumps(
            {
                "run_id": result.run_id,
                "status": result.status,
                "final_revision": result.current_revision,
                "final_delivery_dir": result.final_delivery_dir,
                "cumulative_tokens": result.cumulative_usage.total_tokens,
            },
            indent=2,
        )
    )
    return 0 if result.status == "APPROVED_AND_DELIVERED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
