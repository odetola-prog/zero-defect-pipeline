# Quick Shortcuts Cheat Sheet (`Run 1` – `Run 8`)

Keep this page pinned in the Antigravity App. Because `.agents/rules/shortcut-commands.md` is always active in this repo, Antigravity understands every shorthand code below automatically.

---

## Master Shorthand Table

| Code | Mode / What It Does | Type This in Antigravity App Chat | Output Location |
| :---: | :--- | :--- | :--- |
| **`Run 1`** | **Author & Verify** (9-stage pipeline for 1 or all tasks) | `/run-workflow Run 1` | `runs/<ID>/final_delivery/deliverable/` + `runs/_batch_summary.md` |
| **`Run 2`** | **Be the Reviewer** (audit external authors — 4 decision tiers, no rewriting) | `/run-workflow Run 2` | `runs/<ID>/external_review/REVIEW_PACKET_FOR_AUTHOR.md` |
| **`Run 3`** | **Human Feedback Triage** (agree / partially agree / disagree + fix) | `/run-workflow Run 3` | `runs/<ID>/feedback_resolution/REVIEWER_RESPONSE.md` |
| **`Run 4`** | **Clean-Slate KPI Audit** (blind strict audit across outputs + 4 KPI tables) | `/run-workflow Run 4` | `runs/_kpi_audit/KPI_REPORT.md` |
| **`Run 5`** | **List Tasks & Status** | `Run 5` *(or `/run-workflow Run 5`)* | Prints every task + status |
| **`Run 6`** | **Refresh Context** (clear stale logs/caches/post-mortems & re-hash) | `Run 6` *(or `/run-workflow Run 6`)* | Rebuilds `state/context_manifest.json` |
| **`Run 7`** | **Flush / Clear** (wipe outputs, a specific task, state, or reset all) | `Run 7 CSAT051` *(see recipes below)* | Deletes only requested runtime/task files (`GUIDELINES.md` is always safe) |
| **`Run 8`** | **Create New Task Folder(s)** | `Run 8 CSAT052,CSAT053` | Creates `tasks/CSAT052/`, `tasks/CSAT053/` |

---

## Where to Drop Your Files (4-Line Map)

| What You Have | Put It Here |
| :--- | :--- |
| **Guidelines** (canonical Version 2.0 rules) | `inputs/GUIDELINES.md` *(already loaded)* |
| **Extra instructions** (global or 1 task) | `inputs/EXTRA_INSTRUCTIONS.md` or `tasks/<ID>/EXTRA_INSTRUCTIONS.md` |
| **Task prompt** (for authoring OR reviewing) | `tasks/<ID>/TASK.md` |
| **External author's work** (when YOU review) | `tasks/<ID>/EXTERNAL_SUBMISSION/` |
| **Human reviewer's comments** (to agree/disagree) | `tasks/<ID>/HUMAN_FEEDBACK.md` |

---

## Copy-Paste Recipes

### Authoring (`Run 1`)
- Run **all** tasks in `tasks/`:
  ```text
  /run-workflow Run 1
  ```
- Run **specific** task(s) only:
  ```text
  /run-workflow Run 1 CSAT051
  /run-workflow Run 1 CSAT051,CSAT052
  ```
- Run with **fresh context refresh** + **inline extra instructions**:
  ```text
  /run-workflow Run 1 CSAT051 fresh — keep Check 2 rationale under 2 lines
  ```

### Reviewing External Authors (`Run 2`)
- Review **all** external submissions in `tasks/*/EXTERNAL_SUBMISSION/`:
  ```text
  /run-workflow Run 2
  ```
- Review **one** specific external submission:
  ```text
  /run-workflow Run 2 CSAT051
  ```
  *(Outputs: `UNCONDITIONAL_APPROVAL`, `CONDITIONAL_APPROVAL`, `MINOR_REVISION_REQUESTED`, or `SEND_BACK_BLOCKERS` in `REVIEW_PACKET_FOR_AUTHOR.md`.)*

### Handling Human Reviewer Feedback (`Run 3`)
- Paste the human reviewer's notes into `tasks/<ID>/HUMAN_FEEDBACK.md`, then run:
  ```text
  /run-workflow Run 3
  /run-workflow Run 3 CSAT051
  ```
  *(Auto-triages every comment into `AGREE`, `PARTIALLY_AGREE`, `DISAGREE`, or `NEEDS_CLARIFICATION`, fixes only valid issues through full verification, and drafts `REVIEWER_RESPONSE.md`.)*

### Clean-Slate Multi-Output KPI Audit (`Run 4`)
- Audit all **generated** final deliveries (`runs/*/final_delivery/`):
  ```text
  /run-workflow Run 4
  ```
- Audit **external** submissions (`tasks/*/EXTERNAL_SUBMISSION/`):
  ```text
  /run-workflow Run 4 external
  ```
- Audit **everything** (both generated + external):
  ```text
  /run-workflow Run 4 all
  ```

### Manage, Flush & Refresh (`Run 5` – `Run 8`)
*(You can type these directly in chat — no `/run-workflow` needed, or prefix with `/run-workflow`!)*
- **List all tasks & status:** `Run 5`
- **Refresh context (clears stale caches, logs & old post-mortems):** `Run 6`
- **Flush generated solution for 1 task (keeps `TASK.md`):** `Run 7 CSAT051`
- **Flush ALL generated solutions (keeps all `TASK.md`):** `Run 7 all`
- **Delete an entire task + its solution:** `Run 7 task CSAT052`
- **Preview flush without deleting anything:** `Run 7 preview CSAT051`
- **Wipe scorecards & clean-room state only:** `Run 7 state`
- **Reset all outputs & state (keeps `GUIDELINES.md` and `tasks/`):** `Run 7 reset`
- **Create new task folders:** `Run 8 CSAT052,CSAT053`

---

## Full Explicit Commands (Fallback if Ever Needed)
If you ever want to call a workflow file explicitly by name:
- **Run 1:** `/run-workflow Run workflows/zero_defect_workflow.py`
- **Run 2:** `/run-workflow Run workflows/external_review_workflow.py`
- **Run 3:** `/run-workflow Run workflows/human_feedback_workflow.py`
- **Run 4:** `/run-workflow Run workflows/clean_slate_kpi_audit.py`
- **Run 5–8:** `/run-workflow Run workflows/manage_workspace_workflow.py with action="list|refresh|flush_outputs|flush_task|flush_state|reset_all|new"`
