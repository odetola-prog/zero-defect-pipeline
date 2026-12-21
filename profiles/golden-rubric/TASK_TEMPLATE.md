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
1. `deliverable.md` — Complete Version 2.0 Golden Solution (150–700 words prose excluding code), recorded Answer Shape, Verification Block (1-line Verification Record + tests + verbatim output), Grounding JSON, Rubric JSON + scoring statement, Check 1 (100%), Check 2 (non-blank `Why`), Check 3 audit, and Tracker Ready Notes.
2. `golden_solution.txt` — Standalone **100% pure ASCII** plain text (zero LaTeX/Unicode) containing Golden Solution + Verification Record + Verification Script + Verification Results.
3. `score_summary.txt` — Exact 5-line summary (`Shape`, `Raw Baseline Score`, `Total Possible Score`, `Check 1: Golden scores 100%?`, `Check 2: Baseline score (0 to 100)`).
4. `tracker_aggregate.md` & `tracker_row.tsv` — Full 20-column aggregated tracker output (with 100% pure ASCII `Golden Solution` and `Notes`). Generate deterministically via `python3 scripts/build_golden_outputs.py <TASK.md> <deliverable_dir>`.
5. `grounding.json` — Standalone copy of the Grounding JSON block (omit if no external source is used).
6. `rubric.json` — Standalone copy of the Rubric JSON array.
7. `verify.py` — Standalone verification script matching the Verification Block.
