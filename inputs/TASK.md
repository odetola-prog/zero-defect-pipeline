# Task Specification — Golden Solution, Grounding & Rubric Authoring

> Replace the placeholder sections below with your actual prompt, baseline model failure output, and target metadata before launching `/run-workflow Run workflows/zero_defect_workflow.py` or `python3 -m orchestrator.runner --mode agy-cli`.

## Task Metadata
- **Task UID:** `CSAT-XXX`
- **Category:** `<TPU Knowledge Q&A | Kernel optimization | GPU Kernel to PyTorch API conversion | Hardware profiling and debugging>`
- **Technical Pillar (1–10):** `<e.g., Pillar 1 (torch_tpu Core Runtime and APIs)>`
- **Difficulty:** `<Easy | Moderate | Hard>`
- **Answer Shape:** `<A (Straight answer) | B (Challenge and correct) | C1 (Stop and ask) | C2 (Answer first)>`
- **Target Hardware:** `<TPU v6e | TPU7x (v7x)>`
- **Target Software / Repo Commit:** `<e.g., torch_tpu latest, jax 0.12.x, libtpu 0.0.54, repo@<sha>>`

## Prompt to Solve
```text
<Paste the exact plain-text engineer prompt here.>
```

## Baseline Model Failure Output (for Check 2)
- **Baseline Model & Settings:** `<e.g., Gemini 3.7 Flash, fresh session, tools OFF, grounding OFF>`
- **Observed Failure Output:**
```text
<Paste the failed baseline model response here so Check 2 scores it against your rubric.>
```

## Required Deliverable Files inside `deliverable/`
1. `deliverable.md` — Complete self-contained Golden Solution (150–700 words prose excluding code), recorded Answer Shape, Verification Block (1-line Verification Record + verification code + verbatim observed output), Grounding JSON block (if relying on external primary sources), Rubric JSON + scoring statement, Check 1 table (100%), Check 2 table (with non-blank `Why` + pre-gate and post-gate scores), and Check 3 inter-rater audit.
2. `grounding.json` — Standalone copy of the exact Grounding JSON block (omit if the answer relies on no external source).
3. `rubric.json` — Standalone copy of the exact Rubric JSON array.
4. `verify.py` — Standalone verification script / unit tests matching the Verification Block (must pass `python3 verify.py` and `python3 scripts/lint_csat_deliverable.py deliverable/`).
