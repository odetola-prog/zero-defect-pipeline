# Antigravity Dynamic Workflow: External-Author Review Mode ("Be the Reviewer")
#
# Use this when YOU are reviewing deliverables written by an external author (not authoring them).
# Drop the external author's files inside `tasks/<TASK_ID>/EXTERNAL_SUBMISSION/` alongside `TASK.md`.
#
# Launch inside Antigravity App:
#   /run-workflow Run workflows/external_review_workflow.py
#
# Optional runtime arguments via args:
#   task_ids           (default: "all" — reviews every task in tasks/ that has files in EXTERNAL_SUBMISSION/, or pass "CSAT051,CSAT052")
#   guidelines_path    (default: "inputs/GUIDELINES.md")
#   extra_instructions (default: "" — optional inline reviewer focus points)
#   refresh_context    (default: false)
#   review_model       (default: "inherit")
#
# Outputs per task:
#   runs/<TASK_ID>/external_review/REVIEW_PACKET_FOR_AUTHOR.md   (ready to send to external author)
#   runs/<TASK_ID>/external_review/review_decision.json
# Combined batch table:
#   runs/_external_review_summary.md

import datetime
import hashlib
import json
import os
import re
import shutil

phase("Initialize External Review Mode & Refresh Canonical Context")

ws_root = os.path.abspath(args.get("workspace_root", os.getcwd()))
guidelines_rel = args.get("guidelines_path", "inputs/GUIDELINES.md")
task_ids_arg = str(args.get("task_ids", "all") or "all").strip()
inline_extra = str(args.get("extra_instructions", "") or "").strip()
force_refresh = str(args.get("refresh_context", False)).lower() in ("true", "1", "yes")
review_model = args.get("review_model", "inherit")

guidelines_abs = os.path.abspath(os.path.join(ws_root, guidelines_rel))
global_extra_abs = os.path.abspath(os.path.join(ws_root, "inputs", "EXTRA_INSTRUCTIONS.md"))


def extract_active_markdown(text):
    cleaned = re.sub(r"<!--.*?-->", "", text or "", flags=re.DOTALL).strip()
    lines = [ln for ln in cleaned.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    return cleaned if lines else ""


def safe_clear_dir(abs_dir):
    if os.path.isdir(abs_dir):
        shutil.rmtree(abs_dir, ignore_errors=True)


def safe_remove_file(abs_file):
    if os.path.isfile(abs_file):
        try:
            os.remove(abs_file)
        except OSError:
            pass


def normalize_ws(text):
    return " ".join(text.split())


guidelines_text = await call_tool("read_file", Path=guidelines_abs)
guidelines_sha = hashlib.sha256(guidelines_text.encode("utf-8")).hexdigest()
valid_clauses = set(re.findall(r"\b(G-\d+\.\d+)\b", guidelines_text))
valid_clauses.add("EXECUTION_INVARIANT")

global_extra_text = ""
if os.path.isfile(global_extra_abs):
    global_extra_text = extract_active_markdown(await call_tool("read_file", Path=global_extra_abs))

safe_clear_dir(os.path.join(ws_root, "cleanroom_audit", "ext_review"))
safe_remove_file(os.path.join(ws_root, ".zdp_hook_audit.jsonl"))
if force_refresh:
    log("Manual context refresh triggered: cleared ephemeral cleanroom staging and hook logs.")


def list_submission_files(ext_dir_abs):
    if not os.path.isdir(ext_dir_abs):
        return []
    files = []
    for root, _, names in os.walk(ext_dir_abs):
        for nm in sorted(names):
            if nm.startswith("."):
                continue
            full = os.path.join(root, nm)
            files.append(os.path.relpath(full, ext_dir_abs))
    return sorted(files)


tasks_root = os.path.join(ws_root, "tasks")
review_queue = []
requested = None if task_ids_arg.lower() == "all" else [t.strip() for t in task_ids_arg.split(",") if t.strip()]

if os.path.isdir(tasks_root):
    candidates = requested if requested is not None else sorted(os.listdir(tasks_root))
    for tid in candidates:
        if tid.startswith((".", "_")):
            continue
        t_rel = f"tasks/{tid}/TASK.md"
        ext_rel = f"tasks/{tid}/EXTERNAL_SUBMISSION"
        ext_abs = os.path.join(ws_root, ext_rel)
        sub_files = list_submission_files(ext_abs)
        if os.path.isfile(os.path.join(ws_root, t_rel)) and sub_files:
            e_rel = f"tasks/{tid}/EXTRA_INSTRUCTIONS.md"
            review_queue.append(
                {
                    "task_id": tid,
                    "task_rel": t_rel,
                    "ext_rel": ext_rel,
                    "ext_abs": ext_abs,
                    "sub_files": sub_files,
                    "extra_rel": e_rel if os.path.isfile(os.path.join(ws_root, e_rel)) else "",
                }
            )
        elif requested is not None:
            log(f"SKIP '{tid}': requires both `{t_rel}` and at least one file inside `{ext_rel}/`.")

log(f"Queued {len(review_queue)} external submission(s) for review: {[x['task_id'] for x in review_queue]}")

DEFECT_ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "defect_id": {"type": "string"},
        "category": {"type": "string"},
        "severity": {"type": "string", "enum": ["major", "minor"]},
        "guideline_clause": {"type": "string"},
        "file_path": {"type": "string"},
        "line_range": {"type": "string"},
        "quoted_excerpt": {"type": "string"},
        "repro_command_or_error": {"type": "string"},
        "expected_behavior": {"type": "string"},
        "required_fix": {"type": "string"},
    },
    "required": [
        "defect_id",
        "category",
        "severity",
        "guideline_clause",
        "file_path",
        "line_range",
        "quoted_excerpt",
        "repro_command_or_error",
        "expected_behavior",
        "required_fix",
    ],
}

STAGE_AUDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["APPROVE", "REJECT"]},
        "passes_completed": {"type": "integer", "minimum": 5},
        "read_alouds_completed": {"type": "integer", "minimum": 3},
        "commands_executed": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "all_code_verified_clean": {"type": "boolean"},
        "defects": {"type": "array", "items": DEFECT_ITEM_SCHEMA},
        "rationale": {"type": "string"},
    },
    "required": [
        "verdict",
        "passes_completed",
        "read_alouds_completed",
        "commands_executed",
        "all_code_verified_clean",
        "defects",
        "rationale",
    ],
}

EXTERNAL_DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "task_id": {"type": "string"},
        "decision": {
            "type": "string",
            "enum": [
                "UNCONDITIONAL_APPROVAL",
                "CONDITIONAL_APPROVAL",
                "MINOR_REVISION_REQUESTED",
                "SEND_BACK_BLOCKERS",
            ],
        },
        "blocker_count": {"type": "integer", "minimum": 0},
        "minor_count": {"type": "integer", "minimum": 0},
        "linter_passed": {"type": "boolean"},
        "execution_verified": {"type": "boolean"},
        "approval_conditions": {"type": "array", "items": {"type": "string"}},
        "blockers": {"type": "array", "items": DEFECT_ITEM_SCHEMA},
        "minor_revisions": {"type": "array", "items": DEFECT_ITEM_SCHEMA},
        "rejected_false_positives_summary": {"type": "array", "items": {"type": "string"}},
        "review_packet_path": {"type": "string"},
        "executive_summary": {"type": "string"},
    },
    "required": [
        "task_id",
        "decision",
        "blocker_count",
        "minor_count",
        "linter_passed",
        "execution_verified",
        "approval_conditions",
        "blockers",
        "minor_revisions",
        "review_packet_path",
        "executive_summary",
    ],
}


def filter_verified_defects(raw_defects, submission_root):
    valid = []
    discarded = []
    for d in raw_defects:
        reasons = []
        clause = d.get("guideline_clause", "")
        if clause not in valid_clauses:
            reasons.append(f"unknown clause {clause}")
        rel = (
            d.get("file_path", "")
            .removeprefix("EXTERNAL_SUBMISSION/")
            .removeprefix("candidate/")
            .removeprefix("deliverable/")
            .lstrip("/")
        )
        fpath = os.path.join(submission_root, rel)
        if str(d.get("line_range", "")).upper() != "N/A":
            if not os.path.isfile(fpath):
                reasons.append(f"file not found: {rel}")
            else:
                with open(fpath, "r", encoding="utf-8", errors="replace") as fh:
                    body = fh.read()
                quote = d.get("quoted_excerpt", "")
                if quote not in body and normalize_ws(quote) not in normalize_ws(body):
                    reasons.append("quoted_excerpt not found verbatim")
        if reasons:
            discarded.append({"defect": d, "reasons": reasons})
        else:
            valid.append(d)
    return valid, discarded


review_summaries = []

for item in review_queue:
    tid = item["task_id"]
    t_rel = item["task_rel"]
    ext_rel = item["ext_rel"]
    ext_abs = item["ext_abs"]
    sub_files = item["sub_files"]
    task_extra = ""
    if item["extra_rel"]:
        task_extra = extract_active_markdown(
            await call_tool("read_file", Path=os.path.abspath(os.path.join(ws_root, item["extra_rel"])))
        )

    extra_notes = "\n\n".join(x for x in (global_extra_text, task_extra, inline_extra) if x) or "None."

    # Stage 1: Line-level Peer Audit
    phase(f"[{tid}] External Review 1/4: Peer Line-Level & Execution Audit")
    peer_res = await agent(
        (
            f"External Review Mode — Task `{tid}`.\n"
            f"Audit the external author's submission inside `{ext_rel}/` (files: {json.dumps(sub_files)}) "
            f"against `{guidelines_rel}` and `{t_rel}`.\n"
            f"Additional review focus:\n{extra_notes}\n\n"
            f"NEVER edit `{ext_rel}/`, `{guidelines_rel}`, or `{t_rel}`.\n"
            f"Use scratch directory `runs/{tid}/external_review/scratch_peer/` for all test harnesses.\n"
            f"Run `python3 scripts/lint_csat_deliverable.py {ext_rel}` (if `rubric.json` or `grounding.json` exists) "
            f"and execute all code/scripts via `run_command`. Complete 5 passes + 3 read-alouds.\n"
            f"Report ONLY objective defects grounded in exact `G-X.Y` clauses (or `EXECUTION_INVARIANT`) with verbatim quotes."
        ),
        schema=STAGE_AUDIT_SCHEMA,
        role=f"{tid} Ext Peer Audit",
        type_name="zdp-peer-reviewer",
        workspace="inherit",
        model=review_model,
    )

    # Stage 2: Adversarial Chief Judge Red-Team Audit
    phase(f"[{tid}] External Review 2/4: Chief Judge Adversarial Red-Team")
    judge_res = await agent(
        (
            f"External Review Mode — Task `{tid}`.\n"
            f"Red-team the external author's submission inside `{ext_rel}/` (files: {json.dumps(sub_files)}) "
            f"against `{guidelines_rel}` and `{t_rel}`.\n"
            f"Additional review focus:\n{extra_notes}\n\n"
            f"NEVER edit `{ext_rel}/`, `{guidelines_rel}`, or `{t_rel}`.\n"
            f"Use scratch directory `runs/{tid}/external_review/scratch_judge/` to run stress tests, edge cases, "
            f"and `python3 scripts/lint_csat_deliverable.py {ext_rel}` (when applicable).\n"
            f"Complete 5 passes + 3 read-alouds. Zero false negatives, zero fabricated nitpicks."
        ),
        schema=STAGE_AUDIT_SCHEMA,
        role=f"{tid} Ext Chief Judge",
        type_name="zdp-chief-judge",
        workspace="inherit",
        model=review_model,
    )

    # Stage 3: Blind Clean-Room Audit
    phase(f"[{tid}] External Review 3/4: Blind Clean-Room Audit")
    blind_cand_rel = f"cleanroom_audit/ext_review/{tid}/candidate"
    blind_scratch_rel = f"cleanroom_audit/ext_review/{tid}/scratch"
    blind_cand_abs = os.path.abspath(os.path.join(ws_root, blind_cand_rel))
    safe_clear_dir(os.path.join(ws_root, "cleanroom_audit", "ext_review", tid))
    for fname in sub_files:
        src_abs = os.path.join(ext_abs, fname)
        body = await call_tool("read_file", Path=src_abs)
        await call_tool(
            "write_file",
            Path=os.path.abspath(os.path.join(blind_cand_abs, fname)),
            Content=body,
            Overwrite=True,
        )

    litmus_res = await agent(
        (
            f"Independently audit `{blind_cand_rel}/` against `{guidelines_rel}` and `{t_rel}`.\n"
            f"Additional review focus:\n{extra_notes}\n\n"
            f"Do not modify `{blind_cand_rel}/`, `{guidelines_rel}`, or `{t_rel}`.\n"
            f"Execute all code/scripts and `python3 scripts/lint_csat_deliverable.py {blind_cand_rel}` (if applicable) "
            f"inside `{blind_scratch_rel}/` via `run_command`, completing 5 passes + 3 read-alouds."
        ),
        schema=STAGE_AUDIT_SCHEMA,
        role=f"{tid} Ext Clean-Room Audit",
        type_name="zdp-litmus-auditor",
        workspace="inherit",
        model=review_model,
    )

    # Apply Anti-False-Positive Filter across all 3 independent audits
    raw_combined = []
    for src_name, stage_res in (("peer", peer_res), ("chief_judge", judge_res), ("clean_room", litmus_res)):
        for d in stage_res.get("defects", []):
            d_copy = dict(d)
            d_copy["_source_stage"] = src_name
            raw_combined.append(d_copy)

    verified_defs, discarded_fps = filter_verified_defects(raw_combined, ext_abs)

    # Stage 4: Synthesize Foolproof Review Packet for the External Author
    phase(f"[{tid}] External Review 4/4: Synthesize Author Revision Packet")
    packet_rel = f"runs/{tid}/external_review/REVIEW_PACKET_FOR_AUTHOR.md"
    synth_res = await agent(
        (
            f"Synthesize the final External Author Review Packet for Task `{tid}`.\n"
            f"Read `{guidelines_rel}`, `{t_rel}`, and `{ext_rel}/` (DO NOT edit them).\n"
            f"Verified findings from 3 independent audits (after Anti-FP filtering):\n"
            f"{json.dumps(verified_defs, indent=2)}\n\n"
            f"Discarded ungrounded/false-positive items (do NOT include as defects to author):\n"
            f"{json.dumps(discarded_fps, indent=2)}\n\n"
            f"1. Independently run `python3 scripts/lint_csat_deliverable.py {ext_rel}` (if `rubric.json` or "
            f"`grounding.json` exists) and `python3 -m py_compile` on any `.py` files via `run_command` to confirm exact current status.\n"
            f"2. Deduplicate overlapping findings into clean **Blockers** (`major` / fatal) vs. **Minor Revisions** (`minor`).\n"
            f"3. Issue the exact decision tier:\n"
            f"   - `UNCONDITIONAL_APPROVAL`: 0 blockers, 0 minor defects, linter & execution clean.\n"
            f"   - `CONDITIONAL_APPROVAL`: 0 blockers, 1–2 tiny polish items fixable without full re-review.\n"
            f"   - `MINOR_REVISION_REQUESTED`: 0 fatal blockers, minor defects needing targeted revision + spot check.\n"
            f"   - `SEND_BACK_BLOCKERS`: >=1 major/fatal blocker requiring full rework + re-review.\n"
            f"4. Write a crystal-clear, copy-pasteable review message for the external author at `{packet_rel}` containing:\n"
            f"   - Decision Banner & Executive Summary\n"
            f"   - Blockers (Must Fix Before Re-Submission) with exact `G-X.Y` clause, verbatim quote, repro/lint error, and required fix\n"
            f"   - Minor Revisions / Conditional Approval Requirements\n"
            f"   - What Passed Well (strengths verified)\n"
            f"   - Author Resubmission Checklist"
        ),
        schema=EXTERNAL_DECISION_SCHEMA,
        role=f"{tid} External Review Packet",
        type_name="zdp-external-reviewer",
        workspace="inherit",
        model=review_model,
    )

    decision_json_abs = os.path.abspath(
        os.path.join(ws_root, f"runs/{tid}/external_review/review_decision.json")
    )
    await call_tool(
        "write_file",
        Path=decision_json_abs,
        Content=json.dumps(synth_res, indent=2) + "\n",
        Overwrite=True,
    )
    review_summaries.append(synth_res)
    log(
        f"[{tid}] EXTERNAL REVIEW DECISION: {synth_res['decision']} "
        f"(blockers={synth_res['blocker_count']}, minors={synth_res['minor_count']}) -> {packet_rel}"
    )

# Combined multi-task summary table
sum_lines = [
    "# External-Author Review Batch Summary",
    "",
    f"- **Generated (UTC):** `{datetime.datetime.now(datetime.timezone.utc).isoformat()}`",
    f"- **Guidelines SHA-256:** `{guidelines_sha[:12]}`",
    f"- **Submissions Reviewed:** `{len(review_summaries)}`",
    "",
    "| Task ID | Decision | Blockers | Minor Items | Lint Pass | Exec Verified | Author Review Packet |",
    "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
]
for s in review_summaries:
    sum_lines.append(
        f"| `{s['task_id']}` | **{s['decision']}** | {s['blocker_count']} | {s['minor_count']} | "
        f"{'PASS' if s['linter_passed'] else 'FAIL'} | {'YES' if s['execution_verified'] else 'NO'} | "
        f"`{s['review_packet_path']}` |"
    )

if not review_summaries:
    sum_lines.append("")
    sum_lines.append(
        "> No external submissions were found. Drop external author files inside "
        "`tasks/<TASK_ID>/EXTERNAL_SUBMISSION/` alongside `tasks/<TASK_ID>/TASK.md`, then re-run."
    )

await call_tool(
    "write_file",
    Path=os.path.abspath(os.path.join(ws_root, "runs", "_external_review_summary.md")),
    Content="\n".join(sum_lines) + "\n",
    Overwrite=True,
)
await call_tool(
    "write_file",
    Path=os.path.abspath(os.path.join(ws_root, "runs", "_external_review_summary.json")),
    Content=json.dumps(review_summaries, indent=2) + "\n",
    Overwrite=True,
)
log("External review batch complete -> runs/_external_review_summary.md")
