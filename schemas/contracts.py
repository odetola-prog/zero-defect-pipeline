"""Strict Pydantic v2 handoff contracts for all 9 pipeline stages and the Orchestrator ledger."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

PassName = Literal[
    "pass_1_guideline_compliance",
    "pass_2_execution_and_fact_audit",
    "pass_3_completeness_and_self_containment",
    "pass_4_precision_logic_and_edge_cases",
    "pass_5_final_adversarial_sweep",
]

ReadAloudName = Literal[
    "read_aloud_1_literal_mechanics",
    "read_aloud_2_standalone_clarity",
    "read_aloud_3_skeptical_auditor",
]

DefectCategory = Literal[
    "guideline_violation",
    "execution_failure",
    "output_mismatch",
    "factual_hallucination",
    "completeness_or_self_containment",
    "logic_or_edge_case",
    "undeclared_dependency_or_state_leak",
    "non_determinism",
    "regression",
]

REQUIRED_PASSES: frozenset[str] = frozenset(
    {
        "pass_1_guideline_compliance",
        "pass_2_execution_and_fact_audit",
        "pass_3_completeness_and_self_containment",
        "pass_4_precision_logic_and_edge_cases",
        "pass_5_final_adversarial_sweep",
    }
)

REQUIRED_READ_ALOUDS: frozenset[str] = frozenset(
    {
        "read_aloud_1_literal_mechanics",
        "read_aloud_2_standalone_clarity",
        "read_aloud_3_skeptical_auditor",
    }
)


class PassRecord(BaseModel):
    pass_name: PassName
    checks_performed: list[str] = Field(min_length=1)
    issues_found_and_resolved: list[str] = Field(default_factory=list)
    residual_risks: list[str] = Field(default_factory=list)
    passed: bool


class ReadAloudRecord(BaseModel):
    round_name: ReadAloudName
    sections_audited: list[str] = Field(min_length=1)
    literal_or_clarity_fixes: list[str] = Field(default_factory=list)
    passed: bool


class SandboxState(BaseModel):
    os_sandbox_available: bool
    sandbox_backend: str = Field(
        description="e.g., linux-namespaces, macos-seatbelt, docker-cleanroom, subprocess-isolated"
    )
    workspace_path: str
    candidate_sha256_before: str
    candidate_sha256_after: str
    clean_room_verified: bool
    environment_snapshot: str = Field(
        description="OS, runtime versions, and key tool versions observed inside the sandbox."
    )


class CodeBlockExecution(BaseModel):
    artifact_path: str
    block_id: str = Field(description="File path, fenced block ID, or test target.")
    content_sha256: str
    command: str
    tool_call_id: str = Field(
        description="Exact ToolCall.id from run_command; cross-verified against host hook ledger."
    )
    exit_code: int
    observed_output_excerpt: str
    expected_output_summary: str
    matches_expected: bool
    warnings_or_errors: list[str] = Field(default_factory=list)


class EdgeCaseTest(BaseModel):
    case_name: str
    input_or_condition: str
    command: str
    tool_call_id: str
    exit_code: int
    observed_behavior: str
    expected_behavior: str
    passed: bool


class ExecutionEvidenceLog(BaseModel):
    """Machine-verifiable autonomous execution log required from Author and Tiers 2-7."""

    actor_role: str
    revision: int = Field(ge=1)
    sandbox_state: SandboxState
    code_blocks_run: list[CodeBlockExecution]
    commands_executed: list[str] = Field(
        description="Chronological list of shell commands executed autonomously."
    )
    exit_codes: dict[str, int] = Field(
        description="Mapping of tool_call_id -> observed exit code."
    )
    observed_vs_expected_results: list[str] = Field(min_length=1)
    edge_cases_tested: list[EdgeCaseTest] = Field(default_factory=list)
    all_code_verified_clean: bool
    undeclared_dependencies_detected: bool = False
    non_determinism_detected: bool = False


class DeliverableFile(BaseModel):
    relative_path: str
    sha256: str
    role: Literal["primary_response", "source_code", "test_suite", "setup_script", "data_or_config"]


class DefectResolution(BaseModel):
    defect_id: str
    how_fixed: str
    modified_files: list[str] = Field(min_length=1)
    verification_tool_call_id: str
    regression_check_command: str


class ClaimEvidenceMapping(BaseModel):
    claim_excerpt: str
    source_type: Literal["guideline_clause", "task_context", "observed_execution"]
    source_ref: str = Field(description="Guideline clause ID, task section, or tool_call_id.")


class AuthorSubmission(BaseModel):
    revision: int = Field(ge=1)
    deliverable_entrypoint: str = Field(description="Main deliverable path, e.g., deliverable.md")
    deliverable_manifest: list[DeliverableFile] = Field(min_length=1)
    reproducible_setup_commands: list[str] = Field(
        description="Exact commands to bootstrap dependencies and run all code from scratch."
    )
    phase_a_drafting_passes: list[PassRecord] = Field(min_length=5, max_length=5)
    phase_a_read_alouds: list[ReadAloudRecord] = Field(min_length=3, max_length=3)
    phase_b_hostile_self_review_passes: list[PassRecord] = Field(min_length=5, max_length=5)
    phase_b_hostile_read_alouds: list[ReadAloudRecord] = Field(min_length=3, max_length=3)
    self_caught_and_fixed_defects: list[str] = Field(default_factory=list)
    claims_to_evidence_map: list[ClaimEvidenceMapping] = Field(min_length=1)
    prior_defect_resolutions: list[DefectResolution] = Field(default_factory=list)
    execution_evidence: ExecutionEvidenceLog

    @model_validator(mode="after")
    def validate_author_invariants(self) -> AuthorSubmission:
        for label, passes in [
            ("phase_a_drafting_passes", self.phase_a_drafting_passes),
            ("phase_b_hostile_self_review_passes", self.phase_b_hostile_self_review_passes),
        ]:
            names = {p.pass_name for p in passes}
            if names != REQUIRED_PASSES:
                raise ValueError(f"{label} must cover all 5 distinct audit passes.")
            if not all(p.passed for p in passes):
                raise ValueError(f"{label} cannot submit while any pass has passed=False.")

        for label, rounds in [
            ("phase_a_read_alouds", self.phase_a_read_alouds),
            ("phase_b_hostile_read_alouds", self.phase_b_hostile_read_alouds),
        ]:
            names = {r.round_name for r in rounds}
            if names != REQUIRED_READ_ALOUDS:
                raise ValueError(f"{label} must cover all 3 distinct read-aloud rounds.")
            if not all(r.passed for r in rounds):
                raise ValueError(f"{label} cannot submit while any read-aloud has passed=False.")

        if not self.execution_evidence.all_code_verified_clean:
            raise ValueError("AuthorSubmission requires execution_evidence.all_code_verified_clean=True.")
        if self.execution_evidence.undeclared_dependencies_detected:
            raise ValueError("AuthorSubmission cannot have undeclared_dependencies_detected=True.")
        if self.execution_evidence.non_determinism_detected:
            raise ValueError("AuthorSubmission cannot have non_determinism_detected=True.")
        return self


class DefectReport(BaseModel):
    defect_id: str = Field(
        pattern=r"^DEF-R\d{2}-T\d{2}-\d{3}$",
        description="Structured ID, e.g., DEF-R01-T03-001",
    )
    category: DefectCategory
    severity: Literal["major", "minor"]
    guideline_clause: str = Field(
        description="Exact clause ID in GUIDELINES.md (e.g., G-2.3) or EXECUTION_INVARIANT."
    )
    file_path: str
    line_range: str = Field(description="e.g., L42-L58 or N/A for missing artifact")
    quoted_excerpt: str = Field(min_length=5, description="Exact verbatim excerpt from candidate file.")
    repro_command_or_error: str = Field(
        description="Exact shell command + observed exit code/stderr, or STATIC_CLAUSE_VIOLATION."
    )
    evidence_tool_call_ids: list[str] = Field(
        min_length=1,
        description="ToolCall.ids from run_command/view_file proving the defect was directly observed.",
    )
    expected_behavior: str
    required_fix: str


class ReviewerVerdict(BaseModel):
    reviewer_tier: str
    revision: int = Field(ge=1)
    candidate_sha256: str
    verdict: Literal["APPROVE", "REJECT"]
    audit_passes: list[PassRecord] = Field(min_length=5, max_length=5)
    read_aloud_rounds: list[ReadAloudRecord] = Field(min_length=3, max_length=3)
    execution_evidence: ExecutionEvidenceLog
    defects: list[DefectReport] = Field(default_factory=list)
    concise_rationale: str

    @model_validator(mode="after")
    def validate_verdict_invariants(self) -> ReviewerVerdict:
        if {p.pass_name for p in self.audit_passes} != REQUIRED_PASSES:
            raise ValueError("ReviewerVerdict must include all 5 distinct audit passes.")
        if {r.round_name for r in self.read_aloud_rounds} != REQUIRED_READ_ALOUDS:
            raise ValueError("ReviewerVerdict must include all 3 distinct read-aloud rounds.")
        if self.verdict == "APPROVE":
            if self.defects:
                raise ValueError("APPROVE verdict must have an empty defects list.")
            if not self.execution_evidence.all_code_verified_clean:
                raise ValueError("Cannot APPROVE when all_code_verified_clean is False.")
            if self.execution_evidence.undeclared_dependencies_detected:
                raise ValueError("Cannot APPROVE when undeclared dependencies were detected.")
            if self.execution_evidence.non_determinism_detected:
                raise ValueError("Cannot APPROVE when non-determinism was detected.")
        elif not self.defects:
            raise ValueError("REJECT verdict must cite at least one DefectReport.")
        return self


# --- Tier 8 Blind Clean-Room Schema (deliberately omits tier/revision/pipeline metadata) ---


class CleanRoomExecutionEvidence(BaseModel):
    """Execution evidence schema for the blind clean-room auditor (no pipeline metadata)."""

    sandbox_state: SandboxState
    code_blocks_run: list[CodeBlockExecution]
    commands_executed: list[str]
    exit_codes: dict[str, int]
    observed_vs_expected_results: list[str] = Field(min_length=1)
    edge_cases_tested: list[EdgeCaseTest] = Field(default_factory=list)
    all_code_verified_clean: bool
    undeclared_dependencies_detected: bool = False
    non_determinism_detected: bool = False


class CleanRoomDefect(BaseModel):
    defect_id: str = Field(pattern=r"^CR-\d{3}$", description="Clean-room defect ID, e.g., CR-001")
    category: DefectCategory
    severity: Literal["major", "minor"]
    guideline_clause: str
    file_path: str
    line_range: str
    quoted_excerpt: str = Field(min_length=5)
    repro_command_or_error: str
    evidence_tool_call_ids: list[str] = Field(min_length=1)
    expected_behavior: str
    required_fix: str


class CleanRoomAuditVerdict(BaseModel):
    """Schema passed to the blind Tier 8 Litmus instance (zero hints about prior tiers)."""

    candidate_sha256: str
    verdict: Literal["APPROVE", "REJECT"]
    audit_passes: list[PassRecord] = Field(min_length=5, max_length=5)
    read_aloud_rounds: list[ReadAloudRecord] = Field(min_length=3, max_length=3)
    execution_evidence: CleanRoomExecutionEvidence
    defects: list[CleanRoomDefect] = Field(default_factory=list)
    concise_rationale: str

    @model_validator(mode="after")
    def validate_clean_room_invariants(self) -> CleanRoomAuditVerdict:
        if {p.pass_name for p in self.audit_passes} != REQUIRED_PASSES:
            raise ValueError("CleanRoomAuditVerdict must include all 5 distinct audit passes.")
        if {r.round_name for r in self.read_aloud_rounds} != REQUIRED_READ_ALOUDS:
            raise ValueError("CleanRoomAuditVerdict must include all 3 distinct read-aloud rounds.")
        if self.verdict == "APPROVE":
            if self.defects:
                raise ValueError("APPROVE verdict must have an empty defects list.")
            if not self.execution_evidence.all_code_verified_clean:
                raise ValueError("Cannot APPROVE when all_code_verified_clean is False.")
        elif not self.defects:
            raise ValueError("REJECT verdict must cite at least one defect.")
        return self


class ArbiterRuling(BaseModel):
    """Binding ruling issued when two reviewers produce conflicting defect directives."""

    ruling: Literal["RESOLVABLE_PRECEDENCE", "GENUINE_SPEC_AMBIGUITY"]
    overturned_defect_id: str | None = None
    upheld_defect_id: str | None = None
    authoritative_clause: str
    binding_interpretation: str
    human_escalation_question: str | None = None

    @model_validator(mode="after")
    def validate_ruling(self) -> ArbiterRuling:
        if self.ruling == "GENUINE_SPEC_AMBIGUITY" and not self.human_escalation_question:
            raise ValueError("GENUINE_SPEC_AMBIGUITY requires a human_escalation_question.")
        return self


class OutputPackageReport(BaseModel):
    """Stage 9 Output Agent packaging and byte-identity verification summary."""

    revision: int = Field(ge=1)
    approved_candidate_sha256: str
    packaged_files: list[DeliverableFile] = Field(min_length=1)
    summary_report_path: str
    packaging_commands_run: list[str] = Field(default_factory=list)
    re_execution_verified: bool = True
    notes: str


# --- Orchestrator State & Revision Ledger ---


class TokenUsageSummary(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    total_tokens: int = 0


class GateOutcomeRecord(BaseModel):
    gate: str
    conversation_id: str
    verdict: Literal["SUBMITTED", "APPROVE", "REJECT", "GATE_ERROR", "PACKAGED"]
    hook_verified_commands: int
    duration_seconds: float
    usage: TokenUsageSummary = Field(default_factory=TokenUsageSummary)
    defects_accepted: list[str] = Field(default_factory=list)
    defects_discarded_as_false_positive: list[str] = Field(default_factory=list)


class EscapedDefectAttribution(BaseModel):
    defect_id: str
    caught_by: str
    missed_by: list[str]
    severity: Literal["major", "minor"]
    category: DefectCategory
    guideline_clause: str


class RegressionCheck(BaseModel):
    defect_id: str
    repro_command: str
    expected_exit_code: int = 0
    added_in_revision: int = Field(ge=1)


class RevisionRecord(BaseModel):
    revision: int = Field(ge=1)
    candidate_dir: str
    candidate_sha256: str
    gate_outcomes: list[GateOutcomeRecord] = Field(default_factory=list)
    escaped_defect_attributions: list[EscapedDefectAttribution] = Field(default_factory=list)


class OrchestratorLedger(BaseModel):
    run_id: str
    mode: Literal["agy-cli", "live", "dry-run"]
    status: Literal[
        "IN_PROGRESS",
        "APPROVED_AND_DELIVERED",
        "ESCALATED_MAX_REVISIONS",
        "ESCALATED_OSCILLATION",
        "ESCALATED_AMBIGUOUS_GUIDELINE",
        "FAILED_EXECUTION_GATE",
    ] = "IN_PROGRESS"
    current_revision: int = 0
    current_gate: str = "init"
    guidelines_path: str
    guidelines_sha256: str
    task_path: str
    task_sha256: str
    max_revisions: int = 6
    max_same_clause_rejections: int = 2
    revisions: list[RevisionRecord] = Field(default_factory=list)
    regression_suite: list[RegressionCheck] = Field(default_factory=list)
    clarifications: list[str] = Field(default_factory=list)
    escalation_reason: str | None = None
    final_delivery_dir: str | None = None
    cumulative_usage: TokenUsageSummary = Field(default_factory=TokenUsageSummary)
