# Antigravity Dynamic Workflow: Workspace Manager (List, Add Tasks, Flush & Refresh Context)
#
# Run directly inside Antigravity App chat without touching a terminal:
#   /run-workflow Run workflows/manage_workspace_workflow.py with action="list"
#   /run-workflow Run workflows/manage_workspace_workflow.py with action="new", task_ids="CSAT052,CSAT053"
#   /run-workflow Run workflows/manage_workspace_workflow.py with action="flush_outputs", task_ids="CSAT051"
#   /run-workflow Run workflows/manage_workspace_workflow.py with action="flush_outputs", task_ids="all"
#   /run-workflow Run workflows/manage_workspace_workflow.py with action="flush_task", task_ids="CSAT052"
#   /run-workflow Run workflows/manage_workspace_workflow.py with action="flush_state"
#   /run-workflow Run workflows/manage_workspace_workflow.py with action="refresh", clear_postmortems=true
#   /run-workflow Run workflows/manage_workspace_workflow.py with action="reset_all"
#
# Optional args:
#   action            ("list" | "new" | "flush_outputs" | "flush_task" | "flush_state" | "refresh" | "reset_all")
#   task_ids          (comma-separated task IDs or "all")
#   clear_postmortems (default: false — for action="refresh")
#   include_tasks     (default: false — for action="reset_all")
#   dry_run           (default: false — preview without deleting anything)

import os
import shlex

phase("Execute Workspace Management Action")

ws_root = os.path.abspath(args.get("workspace_root", os.getcwd()))
action = str(args.get("action", "list") or "list").strip().lower().replace("-", "_")
task_ids_raw = str(args.get("task_ids", "") or "").strip()
clear_pm = str(args.get("clear_postmortems", False)).lower() in ("true", "1", "yes")
include_tasks = str(args.get("include_tasks", False)).lower() in ("true", "1", "yes")
dry_run = str(args.get("dry_run", False)).lower() in ("true", "1", "yes")

task_list = [t.strip() for t in task_ids_raw.split(",") if t.strip()]
cmd_parts = ["python3", "scripts/manage_tasks.py"]
if dry_run:
    cmd_parts.append("--dry-run")

valid_action = True
if action == "list":
    cmd_parts.append("list")
elif action == "new":
    if not task_list:
        valid_action = False
        log("ERROR: action='new' requires task_ids (e.g., task_ids='CSAT052,CSAT053').")
    else:
        cmd_parts.extend(["new", *task_list])
elif action == "flush_outputs":
    cmd_parts.append("flush-outputs")
    if not task_list or task_ids_raw.lower() == "all":
        cmd_parts.append("--all")
    else:
        cmd_parts.extend(task_list)
elif action == "flush_task":
    if not task_list:
        valid_action = False
        log("ERROR: action='flush_task' requires specific task_ids (e.g., task_ids='CSAT052').")
    else:
        cmd_parts.extend(["flush-task", *task_list])
elif action == "flush_state":
    cmd_parts.append("flush-state")
elif action in ("refresh", "refresh_context"):
    cmd_parts.append("refresh-context")
    if clear_pm:
        cmd_parts.append("--clear-postmortems")
elif action == "reset_all":
    cmd_parts.append("reset-all")
    if include_tasks:
        cmd_parts.append("--include-tasks")
else:
    valid_action = False
    log(
        f"ERROR: Unknown action '{action}'. Use one of: "
        "list, new, flush_outputs, flush_task, flush_state, refresh, reset_all."
    )

if valid_action:
    cmd_str = " ".join(shlex.quote(p) for p in cmd_parts)
    log(f"Running: {cmd_str}")
    out = await call_tool("run_command", CommandLine=cmd_str, Cwd=ws_root)
    log(str(out))
    if action in ("refresh", "refresh_context"):
        log(
            "Context refreshed on disk (cleanroom staging + hook logs cleared, guidelines/task SHA-256 "
            "manifest rebuilt). Tip: start a New Chat in Antigravity App if you also want to clear "
            "the top-level conversation window."
        )
