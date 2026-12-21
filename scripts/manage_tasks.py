#!/usr/bin/env python3
"""Safe multi-task manager: list, scaffold, flush outputs/tasks, and refresh context.

Protects canonical repo files (`inputs/GUIDELINES.md`, scripts, workflows, agents)
and prevents path traversal while making it trivial to add tasks, flush stale runs
or individual tasks, and force a clean context manifest refresh.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SAFE_TASK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

NEW_TASK_TEMPLATE = """# Task Specification — {task_id}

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
1. `deliverable.md` — Complete Version 2.0 Golden Solution, recorded Answer Shape, Verification Block (1-line Verification Record + tests + verbatim output), Grounding JSON, Rubric JSON + scoring statement, Check 1 (100%), Check 2 (non-blank `Why`), Check 3 audit.
2. `grounding.json` — Standalone copy of the Grounding JSON block (omit if no external source is used).
3. `rubric.json` — Standalone copy of the Rubric JSON array.
4. `verify.py` — Standalone verification script matching the Verification Block.
"""

EXTRA_INSTRUCTIONS_TEMPLATE = """# Extra Instructions for {task_id} (Optional)

<!--
Add any task-specific instructions, revisions, or changes for {task_id} below.
Leave commented/empty when none are needed.
-->
"""

HUMAN_FEEDBACK_TEMPLATE = """# Human Reviewer Feedback for {task_id} (Optional)

<!--
Paste human reviewer comments for {task_id} below, then run:
  /run-workflow Run workflows/human_feedback_workflow.py
-->
"""


def validate_task_id(task_id: str) -> str:
    if not SAFE_TASK_ID_RE.match(task_id):
        raise ValueError(
            f"Invalid task_id {task_id!r}. Use letters, digits, '.', '_', or '-' only (max 64 chars)."
        )
    return task_id


def sha256_file(path: Path) -> str:
    if not path.is_file():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def strip_html_comments(text: str) -> str:
    return re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL).strip()


def has_meaningful_markdown(path: Path) -> bool:
    if not path.is_file():
        return False
    cleaned = strip_html_comments(path.read_text(encoding="utf-8", errors="replace"))
    # Ignore heading-only template lines
    non_heading = [ln for ln in cleaned.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    return len(non_heading) > 0


def discover_tasks(repo_root: Path = REPO_ROOT) -> list[dict[str, Any]]:
    tasks_dir = repo_root / "tasks"
    runs_dir = repo_root / "runs"
    found: list[dict[str, Any]] = []
    if not tasks_dir.is_dir():
        return found

    for child in sorted(tasks_dir.iterdir()):
        if not child.is_dir() or child.name.startswith((".", "_")):
            continue
        task_md = child / "TASK.md"
        if not task_md.is_file():
            continue
        ext_dir = child / "EXTERNAL_SUBMISSION"
        ext_files = (
            sorted(p.name for p in ext_dir.iterdir() if p.is_file() and not p.name.startswith("."))
            if ext_dir.is_dir()
            else []
        )
        run_root = runs_dir / child.name
        final_dir = run_root / "final_delivery" / "deliverable"
        review_pkt = run_root / "external_review" / "REVIEW_PACKET_FOR_AUTHOR.md"
        fb_reply = run_root / "feedback_resolution" / "REVIEWER_RESPONSE.md"
        found.append(
            {
                "task_id": child.name,
                "task_md": str(task_md.relative_to(repo_root)),
                "task_sha256": sha256_file(task_md)[:12],
                "has_extra_instructions": has_meaningful_markdown(child / "EXTRA_INSTRUCTIONS.md"),
                "external_submission_files": ext_files,
                "has_human_feedback": has_meaningful_markdown(child / "HUMAN_FEEDBACK.md"),
                "has_final_delivery": final_dir.is_dir() and any(final_dir.iterdir()),
                "has_external_review_packet": review_pkt.is_file(),
                "has_feedback_response": fb_reply.is_file(),
                "has_any_run_outputs": run_root.exists(),
            }
        )
    return found


def create_task(task_id: str, repo_root: Path = REPO_ROOT, overwrite: bool = False) -> dict[str, Any]:
    validate_task_id(task_id)
    task_dir = repo_root / "tasks" / task_id
    if task_dir.exists() and not overwrite:
        raise FileExistsError(f"Task '{task_id}' already exists at {task_dir}")
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "EXTERNAL_SUBMISSION").mkdir(exist_ok=True)
    (task_dir / "EXTERNAL_SUBMISSION" / ".gitkeep").write_text("", encoding="utf-8")
    (task_dir / "TASK.md").write_text(NEW_TASK_TEMPLATE.format(task_id=task_id), encoding="utf-8")
    (task_dir / "EXTRA_INSTRUCTIONS.md").write_text(
        EXTRA_INSTRUCTIONS_TEMPLATE.format(task_id=task_id), encoding="utf-8"
    )
    (task_dir / "HUMAN_FEEDBACK.md").write_text(
        HUMAN_FEEDBACK_TEMPLATE.format(task_id=task_id), encoding="utf-8"
    )
    return {"action": "new", "task_id": task_id, "path": str(task_dir.relative_to(repo_root))}


def _safe_remove(path: Path, repo_root: Path, dry_run: bool) -> str | None:
    resolved = path.resolve()
    root_resolved = repo_root.resolve()
    if root_resolved not in resolved.parents:
        raise ValueError(f"Refusing to delete path outside repository root: {resolved}")
    if (root_resolved / "inputs") == resolved or (root_resolved / "inputs") in resolved.parents:
        raise ValueError(f"Refusing to delete protected inputs/ path: {resolved}")
    if not resolved.exists():
        return None
    rel = str(resolved.relative_to(root_resolved))
    if not dry_run:
        if resolved.is_dir():
            shutil.rmtree(resolved)
        else:
            resolved.unlink()
    return rel


def flush_outputs(
    task_ids: list[str] | None = None,
    all_outputs: bool = False,
    repo_root: Path = REPO_ROOT,
    dry_run: bool = False,
) -> dict[str, Any]:
    removed: list[str] = []
    runs_dir = repo_root / "runs"
    if all_outputs:
        if runs_dir.is_dir():
            for child in sorted(runs_dir.iterdir()):
                r = _safe_remove(child, repo_root, dry_run)
                if r:
                    removed.append(r)
        r = _safe_remove(repo_root / "cleanroom_audit", repo_root, dry_run)
        if r:
            removed.append(r)
    else:
        for tid in task_ids or []:
            validate_task_id(tid)
            for candidate in (
                runs_dir / tid,
                repo_root / "cleanroom_audit" / tid,
                repo_root / "cleanroom_audit" / "kpi_batch" / tid,
            ):
                r = _safe_remove(candidate, repo_root, dry_run)
                if r:
                    removed.append(r)
    return {"action": "flush-outputs", "dry_run": dry_run, "removed": removed}


def flush_tasks(
    task_ids: list[str],
    repo_root: Path = REPO_ROOT,
    dry_run: bool = False,
) -> dict[str, Any]:
    if not task_ids:
        raise ValueError("Specify at least one task_id to flush.")
    removed: list[str] = []
    for tid in task_ids:
        validate_task_id(tid)
        for candidate in (
            repo_root / "tasks" / tid,
            repo_root / "runs" / tid,
            repo_root / "cleanroom_audit" / tid,
            repo_root / "cleanroom_audit" / "kpi_batch" / tid,
        ):
            r = _safe_remove(candidate, repo_root, dry_run)
            if r:
                removed.append(r)
    return {"action": "flush-task", "dry_run": dry_run, "removed": removed}


def flush_state(repo_root: Path = REPO_ROOT, dry_run: bool = False) -> dict[str, Any]:
    removed: list[str] = []
    for candidate in (
        repo_root / "state",
        repo_root / "cleanroom_audit",
        repo_root / ".zdp_hook_audit.jsonl",
    ):
        r = _safe_remove(candidate, repo_root, dry_run)
        if r:
            removed.append(r)
    return {"action": "flush-state", "dry_run": dry_run, "removed": removed}


def refresh_context(
    repo_root: Path = REPO_ROOT,
    clear_postmortems: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Re-hash canonical guidelines/tasks, clear ephemeral cleanroom & hook logs,
    and detect guidelines drift to clear stale post-mortem lessons automatically."""
    cleared: list[str] = []
    for ephemeral in (repo_root / "cleanroom_audit", repo_root / ".zdp_hook_audit.jsonl"):
        r = _safe_remove(ephemeral, repo_root, dry_run)
        if r:
            cleared.append(r)

    state_dir = repo_root / "state"
    manifest_path = state_dir / "context_manifest.json"
    prev_manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            prev_manifest = {}

    guidelines_sha = sha256_file(repo_root / "inputs" / "GUIDELINES.md")
    global_extra_sha = sha256_file(repo_root / "inputs" / "EXTRA_INSTRUCTIONS.md")
    guidelines_changed = bool(
        prev_manifest.get("guidelines_sha256")
        and prev_manifest.get("guidelines_sha256") != guidelines_sha
    )

    postmortems_cleared = False
    if clear_postmortems or guidelines_changed:
        for pm in (state_dir / "workflow_postmortems.json", state_dir / "postmortems.json"):
            r = _safe_remove(pm, repo_root, dry_run)
            if r:
                cleared.append(r)
                postmortems_cleared = True

    tasks_snapshot: dict[str, dict[str, str]] = {}
    for entry in discover_tasks(repo_root):
        tid = entry["task_id"]
        tdir = repo_root / "tasks" / tid
        tasks_snapshot[tid] = {
            "task_md_sha256": sha256_file(tdir / "TASK.md"),
            "extra_instructions_sha256": sha256_file(tdir / "EXTRA_INSTRUCTIONS.md"),
            "human_feedback_sha256": sha256_file(tdir / "HUMAN_FEEDBACK.md"),
        }

    manifest = {
        "refreshed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "guidelines_sha256": guidelines_sha,
        "global_extra_instructions_sha256": global_extra_sha,
        "guidelines_changed_since_last_refresh": guidelines_changed,
        "postmortems_cleared": postmortems_cleared,
        "tasks": tasks_snapshot,
    }
    if not dry_run:
        state_dir.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return {
        "action": "refresh-context",
        "dry_run": dry_run,
        "cleared": cleared,
        "guidelines_changed": guidelines_changed,
        "postmortems_cleared": postmortems_cleared,
        "manifest_path": "state/context_manifest.json",
        "task_count": len(tasks_snapshot),
    }


def reset_all(
    include_tasks: bool = False,
    repo_root: Path = REPO_ROOT,
    dry_run: bool = False,
) -> dict[str, Any]:
    removed: list[str] = []
    removed.extend(flush_outputs(all_outputs=True, repo_root=repo_root, dry_run=dry_run)["removed"])
    removed.extend(flush_state(repo_root=repo_root, dry_run=dry_run)["removed"])
    if include_tasks:
        tasks_dir = repo_root / "tasks"
        if tasks_dir.is_dir():
            for child in sorted(tasks_dir.iterdir()):
                if child.is_dir() and not child.name.startswith("."):
                    r = _safe_remove(child, repo_root, dry_run)
                    if r:
                        removed.append(r)
    return {
        "action": "reset-all",
        "include_tasks": include_tasks,
        "dry_run": dry_run,
        "removed": sorted(set(removed)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Manage multi-task folders, flush solutions/tasks, and refresh context."
    )
    parser.add_argument("--repo-root", default=str(REPO_ROOT), help=argparse.SUPPRESS)
    parser.add_argument("--dry-run", action="store_true", help="Preview deletions without deleting files.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List all tasks in tasks/ and their current status.")

    p_new = sub.add_parser("new", help="Create one or more new task folders under tasks/<TASK_ID>/.")
    p_new.add_argument("task_ids", nargs="+")
    p_new.add_argument("--overwrite", action="store_true")

    p_fo = sub.add_parser("flush-outputs", help="Clear generated runs/ outputs while keeping task prompts.")
    p_fo.add_argument("task_ids", nargs="*")
    p_fo.add_argument("--all", dest="all_outputs", action="store_true")

    p_ft = sub.add_parser("flush-task", help="Delete specific task folder(s) AND their generated runs/ outputs.")
    p_ft.add_argument("task_ids", nargs="+")

    sub.add_parser("flush-state", help="Clear scorecards, post-mortems, hook logs, and cleanroom_audit/.")

    p_rc = sub.add_parser("refresh-context", help="Clear stale caches/logs and rebuild state/context_manifest.json.")
    p_rc.add_argument("--clear-postmortems", action="store_true")

    p_ra = sub.add_parser("reset-all", help="Wipe all outputs and state (keeps inputs/GUIDELINES.md).")
    p_ra.add_argument("--include-tasks", action="store_true", help="Also delete all task folders under tasks/.")

    args = parser.parse_args(argv)
    root = Path(args.repo_root).resolve()

    if args.cmd == "list":
        res: Any = {"tasks": discover_tasks(root)}
    elif args.cmd == "new":
        res = {"created": [create_task(tid, root, overwrite=args.overwrite) for tid in args.task_ids]}
    elif args.cmd == "flush-outputs":
        if not args.all_outputs and not args.task_ids:
            parser.error("Provide task_ids or --all for flush-outputs.")
        res = flush_outputs(args.task_ids, all_outputs=args.all_outputs, repo_root=root, dry_run=args.dry_run)
    elif args.cmd == "flush-task":
        res = flush_tasks(args.task_ids, repo_root=root, dry_run=args.dry_run)
    elif args.cmd == "flush-state":
        res = flush_state(repo_root=root, dry_run=args.dry_run)
    elif args.cmd == "refresh-context":
        res = refresh_context(repo_root=root, clear_postmortems=args.clear_postmortems, dry_run=args.dry_run)
    elif args.cmd == "reset-all":
        res = reset_all(include_tasks=args.include_tasks, repo_root=root, dry_run=args.dry_run)
    else:
        parser.error(f"Unknown command: {args.cmd}")

    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
