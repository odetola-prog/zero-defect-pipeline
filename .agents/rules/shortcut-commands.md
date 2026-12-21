---
trigger: always_on
description: "Maps user shorthand commands (Run 1 through Run 8) to the exact Antigravity workflows and workspace management scripts."
---
# Shorthand Command Dispatch (`Run 1` – `Run 8`)

When the user enters any shorthand code below (either inside `/run-workflow ...` or in chat), map it deterministically to the exact workflow script and arguments without asking unnecessary clarifying questions:

| Shorthand | Exact Workflow Script | Default `args` & Parameter Parsing |
| :--- | :--- | :--- |
| **`Run 1`** `[task_ids]` `[extra notes]` | `workflows/zero_defect_workflow.py` | Author & Verify (9 stages). Pass `task_ids` if given (e.g., `Run 1 CSAT051,CSAT052` → `task_ids="CSAT051,CSAT052"`); otherwise omit so all `tasks/*/TASK.md` run. Pass any extra text as `extra_instructions="..."`. If user says `fresh` or `refresh`, set `refresh_context=true`. |
| **`Run 2`** `[task_ids]` `[extra notes]` | `workflows/external_review_workflow.py` | Be the Reviewer (external authors in `tasks/<ID>/EXTERNAL_SUBMISSION/`). Pass `task_ids` if given (else `"all"`), plus optional `extra_instructions`. |
| **`Run 3`** `[task_ids]` | `workflows/human_feedback_workflow.py` | Triage Human Feedback (`tasks/<ID>/HUMAN_FEEDBACK.md`): Agree / Partially Agree / Disagree + re-verify fixes. Pass `task_ids` if given (else `"all"`). |
| **`Run 4`** `[final\|external\|all]` `[task_ids]` | `workflows/clean_slate_kpi_audit.py` | Clean-Slate Blind Multi-Output KPI Audit & Gap Analysis. Default `source="final_delivery"`; map `external` → `source="external"`, `all` → `source="all"`. Pass `task_ids` if given. |
| **`Run 5`** | `workflows/manage_workspace_workflow.py` | List all tasks & status (`action="list"`). In normal chat (outside `/run-workflow`), execute `python3 scripts/manage_tasks.py list` directly via `run_command`. |
| **`Run 6`** | `workflows/manage_workspace_workflow.py` | Refresh Context (`action="refresh", clear_postmortems=true`). In normal chat, execute `python3 scripts/manage_tasks.py refresh-context --clear-postmortems` directly via `run_command`. |
| **`Run 7`** `[outputs\|task\|state\|reset]` `[task_ids]` | `workflows/manage_workspace_workflow.py` | Flush / Clear. Examples: `Run 7 CSAT051` or `Run 7 outputs CSAT051` → `action="flush_outputs", task_ids="CSAT051"`; `Run 7 all` → `action="flush_outputs", task_ids="all"`; `Run 7 task CSAT052` → `action="flush_task", task_ids="CSAT052"`; `Run 7 state` → `action="flush_state"`; `Run 7 reset` → `action="reset_all"`. Add `dry_run=true` if user says `preview` or `dry`. In normal chat, run the matching `python3 scripts/manage_tasks.py ...` command directly. |
| **`Run 8`** `<task_ids>` | `workflows/manage_workspace_workflow.py` | Create new task folder(s) (`action="new", task_ids="..."`). Example: `Run 8 CSAT052,CSAT053`. In normal chat, run `python3 scripts/manage_tasks.py new CSAT052 CSAT053` directly. |

## Important Execution Rules
- When invoked via `/run-workflow` (e.g., `/run-workflow Run 1` or `/run-workflow Run 2 CSAT051`), immediately execute the mapped `workflows/*.py` script with the parsed `args` dictionary—do NOT rewrite the workflow file from scratch.
- When the user types `Run 1`–`Run 4` in plain chat without `/run-workflow`, remind them to prefix with `/run-workflow` (giving the exact copy-paste line) so Antigravity executes the dynamic workflow engine cleanly.
- When the user types `Run 5`, `Run 6`, `Run 7`, or `Run 8` in plain chat, run `python3 scripts/manage_tasks.py ...` immediately via `run_command` and show the result.
