# Task Specification — {task_id} (Golden Solution, Grounding & Rubric)

## 1. Task Metadata
- **Task UID:** `{task_id}`
- **Category:** `<TPU Knowledge Q&A | Kernel optimization | GPU Kernel to PyTorch API conversion | Hardware profiling and debugging>`
- **Technical Pillar (1–10):** `<e.g., Pillar 1 (torch_tpu Core Runtime and APIs)>`
- **Difficulty:** `<Easy | Moderate | Hard>`
- **Answer Shape:** `<A (Straight answer) | B (Challenge and correct) | C1 (Stop and ask) | C2 (Answer first)>`
- **Target Hardware:** `<TPU v6e | TPU7x (v7x)>`
- **Target Software / Repo Commit:** `<e.g., jax 0.12.x, torch_tpu latest, repo@<sha>>`

## 2. Verbatim Prompt to Solve
```text
<Paste the exact plain-text engineer prompt here.>
```

## 3. Verbatim Expected Results (Optional)
> <Paste expected results or acceptance notes if provided.>

## 4. Verbatim Baseline Model Failure Output (for Check 2)
- **Baseline Model & Settings:** `<e.g., Gemini 3.1 Pro, fresh session, tools OFF, grounding OFF>`
```text
<Paste the failed baseline model response here so Check 2 scores it against your rubric.>
```

## 5. Required Deliverable Files inside `deliverable/`
1. `deliverable.md` — Complete Version 2.0 Golden Solution (150–700 words prose excluding code), recorded Answer Shape, Verification Block (1-line Verification Record + tests + verbatim output), Grounding JSON, Rubric JSON + scoring statement, Check 1 (100%), Check 2 (non-blank `Why`), Check 3 audit.
2. `grounding.json` — Standalone copy of the Grounding JSON block (omit if no external source is used).
3. `rubric.json` — Standalone copy of the Rubric JSON array.
4. `verify.py` — Standalone verification script matching the Verification Block.
