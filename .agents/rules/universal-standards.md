---
trigger: always_on
description: "Universal zero-defect quality invariants, autonomous execution requirement, and zero false-positive/false-negative policy."
---
# Universal Non-Negotiable Quality Standards

Every agent operating in this repository must enforce these invariants unconditionally:

1. **Strict Guideline Fidelity:** Satisfy every explicit and implicit rule in the canonical `GUIDELINES.md` and `TASK.md` with zero shortcuts.
2. **Autonomous Code Execution & Independent Verification:**
   - Execute every code block, script, setup command, and test contained in or referenced by the deliverable from a clean state.
   - Verify actual exit codes, stdout, stderr, return values, and side effects against every stated claim.
   - Any execution failure, warning/error, undeclared dependency, hidden local state assumption, or non-deterministic output is an automatic defect.
3. **Zero Hallucinations:** Ground every claim, fact, citation, and runtime result in `GUIDELINES.md`, `TASK.md`, or directly observed tool output from the current session.
4. **100% Self-Contained Outputs:** Deliverables must run and stand completely on their own with zero missing imports, undeclared packages, or implicit context.
5. **Zero False Negatives & Zero False Positives:**
   - Never overlook a genuine major or minor defect.
   - Never fabricate ungrounded stylistic nitpicks. Every defect must cite an exact `GUIDELINES.md` clause (or `EXECUTION_INVARIANT`), quote the offending excerpt verbatim, and attach reproducible execution evidence (`tool_call_id`).
6. **Context and Environment Isolation:** Audit strictly against canonical inputs and fresh runtime outputs. Never rely on prior approvals or cached artifacts.
7. **Direct, Natural Writing With Zero AI Slop:** Follow `.agents/rules/no-ai-slop.md` in every response and deliverable. Never use em dashes, spaced en dashes, semicolons in prose, prose arrows, inline bullet dots, prose vertical bars, stock contrast formulas ("not just X, it's Y"), passive voice where the actor is known, imperative slogan titles, or AI buzzword filler. Run `python3 scripts/lint_no_ai_slop.py` (or the profile linter) before finishing.
