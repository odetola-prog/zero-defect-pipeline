---
trigger: always_on
description: "Maps user shorthand commands (Run 0 through Run 8) across all 4 profiles (csat-authoring, csat-review, golden-rubric, orchestrator) to exact Antigravity workflows and workspace tools."
---
# Shorthand Command Dispatch (`Run 0` – `Run 8`, Multi-Profile)

This workspace has **4 built-in profiles** under `profiles/`:
- **`csat-authoring`** — Discover/author & verify hard CSAT prompts (`Run 0` autonomous repo scout + nominated repos + 2–10 trial stumping/hardening + 9-stage review; `Run 1` 9-stage authoring from prepared `TASK.md`)
- **`csat-review`** — Peer & Final Lead Review of external authors' CSAT prompts (runs code, verifies stumping, sends revision packets)
- **`golden-rubric`** *(default for `Run 1`)* — Author/remediate or review Version 2.0 Golden Solutions, Verification Blocks, Grounding JSON, and Rubrics
- **`orchestrator`** — TPU Agent Suite Harbor Eval Requirements (WS1 Troubleshooting Handoff, Pyrite Roofline v2.0, WS6 Quantization, Training Flag Optimization)

When the user enters any shorthand code below (inside `/run-workflow ...` or in chat), parse optional `[profile]` (matching any folder in `profiles/`), optional `[task_ids]`, and optional parameters/notes, and map deterministically:

| Shorthand | Exact Workflow Script | Parameter Mapping |
| :--- | :--- | :--- |
| **`Run 0`** `[task_id]` `[options]` | `workflows/csat_scout_workflow.py` | **Autonomous CSAT Repo Scout + Multi-Trial Stumping + Auto-Hardening + 9-Stage Review.** Auto-creates `profiles/csat-authoring/tasks/<task_id>/` (with `AI_STUDIO_TRIALS.md`), combines user-nominated repos (`NOMINATED_REPOS.md` + optional inline `repos="..."`) with built-in TPU repo scouter, runs `probe_runs` (default 3, `runs=2..10`) fresh zero-tool baseline trials (or grades pasted `AI_STUDIO_TRIALS.md` runs), auto-hardens if all trials solve, and automatically passes stumped prompts through all 9 review stages into tracked `deliverables/csat-authoring/<task_id>/`. Map `manual` → `auto_probe=false`; `runs=N` → `probe_runs=N`; `repos="..."` → `repos="..."`; `category="..."` → `category="..."`; `subcategory="..."` → `subcategory="..."`; `has_code=yes\|no` → `has_code="..."`; `probe_mode=gemini_api` → `probe_mode="gemini_api"`; `rounds=N` → `max_harden_rounds=N`; `no_review` → `run_full_pipeline=false`. |
| **`Run 1`** `[profile]` `[task_ids]` `[extra notes]` | `workflows/zero_defect_workflow.py` | Author & Verify (9 stages). Default `profile="golden-rubric"`. Examples: `Run 1 csat-authoring`, `Run 1 orchestrator`, `Run 1 golden-rubric CSAT051`. Pass any extra note as `extra_instructions="..."`. If user says `fresh` or `refresh`, set `refresh_context=true`. |
| **`Run 2`** `[profile]` `[task_ids]` `[extra notes]` | `workflows/external_review_workflow.py` | Be the Reviewer (external authors in `EXTERNAL_SUBMISSION/`). Default `profile="all"` (scans all profiles). Examples: `Run 2 csat-review`, `Run 2 golden-rubric CSAT051`, `Run 2 orchestrator`. |
| **`Run 3`** `[profile]` `[task_ids]` | `workflows/human_feedback_workflow.py` | Triage Human Feedback (`HUMAN_FEEDBACK.md`: Agree / Partially Agree / Disagree + re-verify fixes). Default `profile="all"`. |
| **`Run 4`** `[profile]` `[final\|external\|all]` `[task_ids]` | `workflows/clean_slate_kpi_audit.py` | Clean-Slate Blind Multi-Output KPI Audit & Gap Analysis (auto-reads profile `GUIDELINES.md` headings). Default `profile="all"`, `source="final_delivery"`. |
| **`Run 5`** `[profile\|profiles]` | `workflows/manage_workspace_workflow.py` | List profiles & tasks (`action="list"` or `action="profiles"`). In normal chat, run `python3 scripts/manage_tasks.py [--profile <p>] list` (or `profiles`) directly via `run_command`. |
| **`Run 6`** `[profile]` | `workflows/manage_workspace_workflow.py` | Refresh Context (`action="refresh", clear_postmortems=true`). In normal chat, run `python3 scripts/manage_tasks.py [--profile <p>] refresh-context --clear-postmortems` directly. |
| **`Run 7`** `[profile]` `[outputs\|task\|state\|reset]` `[task_ids]` | `workflows/manage_workspace_workflow.py` | Flush / Clear. Examples: `Run 7 golden-rubric CSAT051` → `action="flush_outputs", profile="golden-rubric", task_ids="CSAT051"`; `Run 7 csat-authoring task CSAT099` → `action="flush_task"`; `Run 7 state` → `action="flush_state"`; `Run 7 reset` → `action="reset_all"`. Add `dry_run=true` if user says `preview`/`dry`. In normal chat, run the matching `python3 scripts/manage_tasks.py ...` command directly. |
| **`Run 8`** `[profile]` `<task_ids>` | `workflows/manage_workspace_workflow.py` | Create new task folder(s) using that profile's `TASK_TEMPLATE.md` (`action="new"`). Examples: `Run 8 csat-authoring CSAT099`, `Run 8 csat-review CSAT100`, `Run 8 orchestrator WS1_S06`. In normal chat, run `python3 scripts/manage_tasks.py --profile <p> new <ids>` directly. |

## Important Execution Rules
- When invoked via `/run-workflow` (e.g., `/run-workflow Run 0 CSAT161`, `/run-workflow Run 1 csat-authoring`, or `/run-workflow Run 2 csat-review`), immediately execute the mapped `workflows/*.py` script with the parsed `args` dictionary—do NOT rewrite the workflow file.
- When the user types `Run 0`–`Run 4` in plain chat without `/run-workflow`, give them the exact 1-line `/run-workflow ...` command to run so Antigravity launches the dynamic workflow tree cleanly.
- When the user types `Run 5`, `Run 6`, `Run 7`, or `Run 8` in plain chat, run `python3 scripts/manage_tasks.py ...` immediately via `run_command` and show the result.
