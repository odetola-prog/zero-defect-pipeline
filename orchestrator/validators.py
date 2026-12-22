"""Deterministic Orchestrator gates: execution verification, anti-FP filtering, and conflict detection."""

from __future__ import annotations

import importlib.util
import re
from dataclasses import dataclass, field
from pathlib import Path

from orchestrator.hooks import StageAuditLedger
from orchestrator.isolation import verify_tree_immutable
from schemas.contracts import (
    CleanRoomExecutionEvidence,
    DefectReport,
    ExecutionEvidenceLog,
)

CLAUSE_ID_RE = re.compile(r"\b(G-\d+\.\d+)\b")
LINE_RANGE_RE = re.compile(r"L(\d+)(?:-L?(\d+))?")

EXECUTION_CATEGORIES = frozenset(
    {
        "execution_failure",
        "output_mismatch",
        "undeclared_dependency_or_state_leak",
        "non_determinism",
        "regression",
    }
)


def parse_guideline_clauses(guidelines_path: Path) -> set[str]:
    """Extracts all canonical clause IDs (e.g., G-1.1, G-2.4) from GUIDELINES.md."""
    text = guidelines_path.read_text(encoding="utf-8")
    clauses = set(CLAUSE_ID_RE.findall(text))
    clauses.add("EXECUTION_INVARIANT")
    clauses.add("NO_AI_SLOP")
    return clauses


def _load_block_extractor():
    script_path = (
        Path(__file__).resolve().parent.parent
        / ".agents"
        / "skills"
        / "verification-protocol"
        / "scripts"
        / "extract_code_blocks.py"
    )
    spec = importlib.util.spec_from_file_location("extract_code_blocks", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load extract_code_blocks.py from {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_execution_evidence(
    evidence: ExecutionEvidenceLog | CleanRoomExecutionEvidence,
    ledger: StageAuditLedger,
    expected_candidate_sha: str,
    candidate_dir: Path,
    require_all_blocks_covered: bool = True,
) -> list[str]:
    """Cross-verifies agent-reported execution logs against host hook-captured ground truth."""
    errors: list[str] = []

    immutable_ok, actual_sha = verify_tree_immutable(candidate_dir, expected_candidate_sha)
    if not immutable_ok:
        errors.append(
            f"INTEGRITY VIOLATION: candidate/ mutated during stage "
            f"(expected {expected_candidate_sha}, got {actual_sha})."
        )

    if evidence.sandbox_state.candidate_sha256_before != expected_candidate_sha:
        errors.append(
            f"SHA MISMATCH: reported candidate_sha256_before="
            f"{evidence.sandbox_state.candidate_sha256_before} != {expected_candidate_sha}."
        )

    # Verify every claimed block execution matches host hook ledger
    covered_block_ids: set[str] = set()
    for blk in evidence.code_blocks_run:
        covered_block_ids.add(blk.block_id)
        rec = ledger.commands.get(blk.tool_call_id)
        if rec is None:
            errors.append(
                f"UNVERIFIED EXECUTION: block '{blk.block_id}' cites tool_call_id "
                f"'{blk.tool_call_id}', which does not exist in the host run_command ledger."
            )
            continue
        if rec.exit_code != blk.exit_code:
            errors.append(
                f"EXIT CODE MISMATCH for '{blk.tool_call_id}': agent claimed "
                f"{blk.exit_code}, host hook recorded {rec.exit_code}."
            )

    # Verify edge-case test tool_call_ids too
    for ec in evidence.edge_cases_tested:
        rec = ledger.commands.get(ec.tool_call_id)
        if rec is None:
            errors.append(
                f"UNVERIFIED EDGE CASE: '{ec.case_name}' cites tool_call_id "
                f"'{ec.tool_call_id}' not present in host run_command ledger."
            )
        elif rec.exit_code != ec.exit_code:
            errors.append(
                f"EDGE CASE EXIT CODE MISMATCH for '{ec.case_name}': agent claimed "
                f"{ec.exit_code}, host hook recorded {rec.exit_code}."
            )

    # Verify inventory coverage for all runnable files/blocks discovered deterministically
    if require_all_blocks_covered:
        extractor = _load_block_extractor()
        inventory = extractor.inventory_target(candidate_dir)
        expected_ids = {item["block_id"] for item in inventory}
        missing = sorted(expected_ids - covered_block_ids)
        if missing:
            errors.append(
                f"INCOMPLETE EXECUTION COVERAGE: runnable blocks not executed/logged: {missing}"
            )
        if expected_ids and len(ledger.commands) == 0:
            errors.append("EXECUTION GATE VIOLATION: zero run_command executions observed by host.")

    return errors


@dataclass
class RejectionFilterResult:
    valid_defects: list[DefectReport] = field(default_factory=list)
    rejected_as_false_positive: list[tuple[DefectReport, list[str]]] = field(default_factory=list)


def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def validate_rejection_defects(
    defects: list[DefectReport],
    guidelines_path: Path,
    candidate_dir: Path,
    ledger: StageAuditLedger,
) -> RejectionFilterResult:
    """Deterministic Anti-False-Positive Rejection Filter.

    Rejects ungrounded stylistic nitpicks before they can bounce the Author.
    """
    valid_clauses = parse_guideline_clauses(guidelines_path)
    result = RejectionFilterResult()

    for defect in defects:
        reasons: list[str] = []

        # 1. Guideline clause anchor check
        if defect.guideline_clause not in valid_clauses:
            reasons.append(
                f"Cited clause '{defect.guideline_clause}' does not exist in GUIDELINES.md."
            )

        # 2. Verbatim quote check (unless explicitly reporting a missing artifact)
        target_rel = defect.file_path.removeprefix("candidate/").lstrip("/")
        target_file = (candidate_dir / target_rel).resolve()
        if defect.line_range.upper() != "N/A":
            if not target_file.exists() or not target_file.is_file():
                reasons.append(f"Cited file_path '{defect.file_path}' does not exist in candidate/.")
            else:
                content = target_file.read_text(encoding="utf-8", errors="replace")
                if (
                    defect.quoted_excerpt not in content
                    and _normalize_ws(defect.quoted_excerpt) not in _normalize_ws(content)
                ):
                    reasons.append(
                        f"quoted_excerpt was not found verbatim in '{defect.file_path}'."
                    )

        # 3. Tool call evidence grounding check against host hook ledger
        missing_calls = [
            cid for cid in defect.evidence_tool_call_ids if cid not in ledger.seen_tool_calls
        ]
        if missing_calls:
            reasons.append(
                f"evidence_tool_call_ids not observed in host hook ledger: {missing_calls}"
            )

        # 4. Execution defects must reference at least one actual run_command call
        if defect.category in EXECUTION_CATEGORIES:
            exec_calls = [
                ledger.commands[cid]
                for cid in defect.evidence_tool_call_ids
                if cid in ledger.commands
            ]
            if not exec_calls:
                reasons.append(
                    f"Defect category '{defect.category}' requires at least one real "
                    f"run_command tool_call_id in evidence_tool_call_ids."
                )

        if reasons:
            result.rejected_as_false_positive.append((defect, reasons))
        else:
            result.valid_defects.append(defect)

    return result


def _parse_line_span(line_range: str) -> tuple[int, int] | None:
    m = LINE_RANGE_RE.search(line_range or "")
    if not m:
        return None
    start = int(m.group(1))
    end = int(m.group(2) or start)
    return (min(start, end), max(start, end))


def detect_reviewer_conflict(
    prior_defects: list[DefectReport],
    new_defects: list[DefectReport],
) -> list[tuple[DefectReport, DefectReport]]:
    """Detects potential reviewer contradictions on overlapping file/line spans across revisions."""
    conflicts: list[tuple[DefectReport, DefectReport]] = []
    for old in prior_defects:
        old_span = _parse_line_span(old.line_range)
        for new in new_defects:
            if old.file_path != new.file_path:
                continue
            new_span = _parse_line_span(new.line_range)
            lines_overlap = (
                old_span is not None
                and new_span is not None
                and not (old_span[1] < new_span[0] or new_span[1] < old_span[0])
            )
            same_clause = old.guideline_clause == new.guideline_clause
            if lines_overlap and (same_clause or old.category == new.category):
                conflicts.append((old, new))
    return conflicts
