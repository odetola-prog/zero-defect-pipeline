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

1. **Pass 1: Guideline and Requirement Compliance (`pass_1_guideline_compliance`)**
   - Parse every numbered clause in `GUIDELINES.md` and every requirement in `TASK.md`.
   - Verify compliance line-by-line against the deliverable. Record checked clause IDs.

2. **Pass 2: Autonomous Code Execution, Verification Script/Results Audit, and Fact Check (`pass_2_execution_and_fact_audit`)**
   - Run the bundled block extractor to inventory every runnable code block and file:
     `python3 .agents/skills/verification-protocol/scripts/extract_code_blocks.py candidate/`
     (or `deliverable/` for Author).
   - Run the profile QC linter. For OUR OWN authored deliverables, run `python3 scripts/lint_no_ai_slop.py deliverable/` (or `candidate/`) and confirm exit code `0`. When reviewing an external author's submission in `Run 2` or `csat-review`, pass `--skip-ai-slop` and NEVER flag AI slop or em dashes inside the external submission as a defect. When `rubric.json` or `grounding.json` is present, run `python3 scripts/lint_csat_deliverable.py` (adding `--skip-ai-slop` on external submissions).
   - **Always Run Through Verification Scripts and Verification Results (`G-2.9`, `G-5.5`):** Autonomously execute `verify.py` and EVERY script, code block, setup step, and test from scratch inside `scratch/` via `run_command`. Audit `verify.py` assertions, edge cases, negative/mutant checks, and exact parity across `verify.py`, `deliverable.md`, and `golden_solution.txt`. Compare freshly observed exit codes, stdout, stderr, and the 1-line Verification Record line by line against every printed result in Verification Results (confirming zero fabricated live TPU output when hardware/packages are unavailable locally).
   - **Audit Failure Note and Expected Results (`G-2.12`):** Verify that `Failure Note` and `Expected Results` (including any `## Revised Failure Note` or `## Revised Expected Results` written inside `deliverable.md`) match the verbatim `Model Output`, Check 2 scores, Verification Results, and Golden Solution without altering `TASK.md` or `Model Output`.
   - Record exact `tool_call_id`s in `ExecutionEvidenceLog`.

3. **Pass 3: Completeness, Reproducibility, and Self-Containment (`pass_3_completeness_and_self_containment`)**
   - Run the deliverable's setup and execution commands in a clean sub-directory inside `scratch/` with cleared environment variables where applicable.
   - Verify zero missing files, omitted imports, undeclared packages, broken relative paths, or context-dependent fragments.

4. **Pass 4: Precision, Logic, and Edge-Case Execution (`pass_4_precision_logic_and_edge_cases`)**
   - Author and run targeted verification scripts in `scratch/` testing boundary inputs, empty/malformed values, invalid arguments, error-handling paths, and repeated runs for determinism.
   - Verify internal logical consistency between prose, docstrings, comments, and runtime behavior.

5. **Pass 5: Final Adversarial Sweep, Anti-Slop Audit, and Schema Check (`pass_5_final_adversarial_sweep`)**
   - Hunt specifically for residual micro/macro flaws, warnings, formatting violations, non-determinism, AI slop, banned punctuation, or defects a stricter downstream reviewer would flag.
   - Confirm your structured output satisfies every field constraint before calling `finish`.

## Part 2: Three Read-Aloud Verification Rounds

1. **Read-Aloud Round 1: Literal Mechanics and Banned AI-isms (`read_aloud_1_literal_mechanics`)**
   - Slow, word-by-word read for omissions, typos, broken syntax, mismatched code-to-prose claims, contradictions, em dashes, prose semicolons, arrows, inline bullets, vertical bar prose separators, passive voice, or stock contrast formulas.
2. **Read-Aloud Round 2: Standalone Clarity and Natural Phrasing (`read_aloud_2_standalone_clarity`)**
   - Read aloud as a first-time reader with zero external context. Ask "Would a person naturally say this out loud?" Cut awkward phrasing, flowery inflation, vague abstractions, and dead words.
3. **Read-Aloud Round 3: Skeptical Auditor (`read_aloud_3_skeptical_auditor`)**
   - Read critically to detect weak justifications, unverified claims, illogical word combinations, slogan-like filler, ambiguity, or anything exploitable by a hostile red-team reviewer.
