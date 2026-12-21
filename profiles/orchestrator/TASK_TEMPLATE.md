# Task Specification — {task_id} (Orchestrator / Harbor Eval Suite)

## 1. Task Metadata
- **Task ID:** `{task_id}`
- **Eval Track:** `<WS1 Troubleshooting Handoff | Roofline Pyrite v2.0 | WS6 Quantization | Flag Optimization>`
- **Scenario ID & Challenges Covered:** `<e.g., S6; C1, C3>`
- **Priority:** `<P0 | P1 | P2>`
- **Execution Environment:** `<CPU-only Harbor stubbed container (zero TPUs) | TPU v7x 2x2x1 | TPU v7x 4x4x4>`
- **Wall-Clock Budget:** `<e.g., 2–5 min | 10 min | 30 min | 3–6 h>`

## 2. Scenario & Task Objective
```text
<Describe the target Harbor task, failure/workload scenario, or eval requirement to author or review.>
```

## 3. Required Deliverable Files inside `deliverable/`
1. `deliverable.md` — Complete 4-part Harbor Eval / Task Specification (`Part 1: Evaluation Goal`, `Part 2: Challenges`, `Part 3: Scenarios`, `Part 4: Sample Task` with `Instruction`, `Environment`, `Reference Solution`, `Known Shortcuts & Cheating Risks`, `Deterministic Checks T1..Tn` with Gates vs. Scores, `Optional Rubric R1..Rn`, `Forbidden Actions`, `Primary Metric`, and `Budget`).
2. Harbor package artifacts (when producing runnable tasks): `task.toml`, `instruction.md`, `tests/test.sh` (or `verify.py`), `solution/solve.sh`, and any required JSON/YAML configs (`roofline_data.json`, `recipe.json`, `qwix_rules.py`, `best_config.json`, or stubbed specialist fixtures).
