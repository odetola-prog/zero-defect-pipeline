---
name: verification-protocol
description: >-
  Structured 5-pass audit and 3 read-aloud verification protocol with mandatory
  autonomous code execution. Load and execute before submitting any Author draft,
  Reviewer verdict, Chief Judge audit, or Clean-Room Litmus audit.
---
# Mandatory Verification Protocol (5 Structured Passes + 3 Read-Aloud Rounds)

Execute every pass and read-aloud round in order and record concrete, verifiable evidence for each in your structured `finish` payload. Never skim or rubber-stamp.

## Part 1: Five Distinct Audit Passes

1. **Pass 1 — Guideline & Requirement Compliance (`pass_1_guideline_compliance`)**
   - Parse every numbered clause in `GUIDELINES.md` and every requirement in `TASK.md`.
   - Verify compliance line-by-line against the deliverable. Record checked clause IDs.

2. **Pass 2 — Autonomous Code Execution, Factual Accuracy & Hallucination Audit (`pass_2_execution_and_fact_audit`)**
   - Run the bundled block extractor to inventory every runnable code block and file:
     `python3 .agents/skills/verification-protocol/scripts/extract_code_blocks.py candidate/`
     (or `deliverable/` for Author).
   - When `rubric.json` or `grounding.json` is present, also run the automated QC linter:
     `python3 scripts/lint_csat_deliverable.py candidate/` (or `deliverable/` for Author) and verify exit code `0`.
   - Execute EVERY script, code block, setup step, and test from scratch inside `scratch/` via `run_command`.
   - Compare actual exit codes, stdout, and stderr verbatim against every stated result and claim.
   - Record exact `tool_call_id`s in `ExecutionEvidenceLog`.

3. **Pass 3 — Completeness, Reproducibility & Self-Containment (`pass_3_completeness_and_self_containment`)**
   - Run the deliverable's setup and execution commands in a clean sub-directory inside `scratch/` with cleared environment variables where applicable.
   - Verify zero missing files, omitted imports, undeclared packages, broken relative paths, or context-dependent fragments.

4. **Pass 4 — Precision, Logic & Edge-Case Execution (`pass_4_precision_logic_and_edge_cases`)**
   - Author and run targeted verification scripts in `scratch/` testing boundary inputs, empty/malformed values, invalid arguments, error-handling paths, and repeated runs for determinism.
   - Verify internal logical consistency between prose, docstrings, comments, and runtime behavior.

5. **Pass 5 — Final Adversarial Sweep & Schema Check (`pass_5_final_adversarial_sweep`)**
   - Hunt specifically for residual micro/macro flaws, warnings, formatting violations, non-determinism, or defects a stricter downstream reviewer would flag.
   - Confirm your structured output satisfies every field constraint before calling `finish`.

## Part 2: Three Read-Aloud Verification Rounds

1. **Read-Aloud Round 1 — Literal Mechanics (`read_aloud_1_literal_mechanics`)**
   - Slow, word-by-word read for omissions, typos, broken syntax, mismatched code-to-prose claims, contradictions, or incomplete fragments.
2. **Read-Aloud Round 2 — Standalone Clarity (`read_aloud_2_standalone_clarity`)**
   - Read as a first-time user with zero external context to confirm crystal-clear flow, runnable instructions, and total self-containment.
3. **Read-Aloud Round 3 — Skeptical Auditor (`read_aloud_3_skeptical_auditor`)**
   - Read critically to detect weak justifications, unverified claims, hand-waving, ambiguity, or anything exploitable by a hostile red-team reviewer.
