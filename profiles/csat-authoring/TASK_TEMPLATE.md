# Task Specification — {task_id} (CSAT Prompt Authoring)

## 1. Task Metadata
- **UID:** `{task_id}`
- **Owner LDAP:** `<your-ldap>`
- **Category:** `<TPU Knowledge Q&A | Kernel optimization | GPU Kernel to PyTorch API conversion | Hardware profiling and debugging>`
- **Subcategory:** `<Exact official subcategory from GUIDELINES.md>`
- **Difficulty:** `<Easy | Moderate | Hard>`
- **Has code:** `<Yes | No>`
- **Answer Shape:** `<A (Straight answer) | B (Challenge and correct) | C1 (Stop and ask) | C2 (Answer first)>`
- **Target Hardware:** `<TPU v6e | TPU7x (v7x)>`
- **Target Software / Repo:** `<e.g., JAX 0.12.x, torch_tpu latest, repo@<commit>>`

## 2. Source Material / Bug / Repo Context to Turn Into a CSAT Prompt
- **Upstream Source URL (pinned commit/tag + `#L...`):** `<https://github.com/...>`
- **Observed Vulnerability / Bug / Performance Issue:**
```text
<Paste the repo code excerpt, issue link, compiler error, profile output, or bug context here.>
```

## 3. Baseline Model Testing Context (if already run in AI Studio)
- **Baseline Model & Settings:** `<Gemini 3.7 Flash (or 3.1 Pro), fresh session, tools OFF, grounding OFF>`
- **AI Studio Link:** `<URL>`
- **Observed Model Result:** `<Stumped | Partially Solved>`
- **Observed Model Output:**
```text
<Paste model output here if already tested; otherwise leave placeholder for author verification.>
```

## 4. Required Deliverable Files inside `deliverable/`
1. `deliverable.md` — Complete CSAT Tracker Record containing ALL required columns: `UID`, `Category`, `Subcategory`, `Difficulty`, `Has code`, `Shape`, raw plain-text `Prompt` (with 3-section code for Kernel Optimization), pinned `Source` URL(s), `AI Studio Link`, `Model Result` (`Stumped` or `Partially Solved`), `Model Output`, `Failure Note`, `Expected Results` (with Solved / Partially Solved / Stumped boundaries), and `Notes` (provenance / adaptation / false-premise disclosures).
2. `repro.py` *(when `Has code: Yes` or reproducing a bug)* — Standalone executable script verifying the bug, error, or baseline code runs cleanly as claimed.
