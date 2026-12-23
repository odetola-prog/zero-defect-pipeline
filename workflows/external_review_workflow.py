# Antigravity Dynamic Workflow: External-Author Review Mode ("Be the Reviewer") — Multi-Profile
#
# Use this when YOU are reviewing deliverables written by external authors across ANY profile:
#   - `csat-review`   (reviewing external authors' CSAT prompts, code repros & stumping)
#   - `golden-rubric` (reviewing external authors' Version 2.0 Golden Solutions / Grounding / Rubrics)
#   - `orchestrator`  (reviewing external authors' Harbor / Orchestrator eval tasks)
#   - `csat-authoring` (or `all` to auto-discover every EXTERNAL_SUBMISSION/ across all profiles)
#
# Launch inside Antigravity App:
#   /run-workflow Run 2
#   /run-workflow Run 2 csat-review
#   /run-workflow Run 2 golden-rubric CSAT051
#
# Optional args:
#   profile            (default: "all" — scans every profile + legacy tasks/, or pass exact profile name)
#   task_ids           (default: "all" — or comma-separated e.g. "CSAT051,CSAT052")
#   extra_instructions (default: "")
#   refresh_context    (default: false)
#   review_model       (default: "inherit")

import datetime
import hashlib
import json
import os
import re
import shutil

phase("Initialize Multi-Profile External Review Mode & Refresh Context")

ws_root = os.path.abspath(args.get("workspace_root", os.getcwd()))
profile_arg = str(args.get("profile", "all") or "all").strip()
task_ids_arg = str(args.get("task_ids", "all") or "all").strip()
inline_extra = str(args.get("extra_instructions", "") or "").strip()
force_refresh = str(args.get("refresh_context", False)).lower() in ("true", "1", "yes")
review_model = args.get("review_model", "inherit")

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


def list_submission_files(ext_dir_abs):
    if not os.path.isdir(ext_dir_abs):
        return []
    files = []
    for root, _, names in os.walk(ext_dir_abs):
        for nm in sorted(names):
            if nm.startswith("."):
                continue
            files.append(os.path.relpath(os.path.join(root, nm), ext_dir_abs))
    return sorted(files)


global_extra_text = ""
if os.path.isfile(global_extra_abs):
    global_extra_text = extract_active_markdown(await call_tool("read_file", Path=global_extra_abs))

safe_clear_dir(os.path.join(ws_root, "cleanroom_audit", "ext_review"))
safe_remove_file(os.path.join(ws_root, ".zdp_hook_audit.jsonl"))
if force_refresh:
    log("Manual context refresh triggered: cleared ephemeral cleanroom staging and hook logs.")

requested_tasks = None if task_ids_arg.lower() == "all" else {t.strip() for t in task_ids_arg.split(",") if t.strip()}
review_queue = []

# Discover profile spaces to scan
profile_spaces = []
profiles_dir = os.path.join(ws_root, "profiles")
if os.path.isdir(profiles_dir):
    for pname in sorted(os.listdir(profiles_dir)):
        if pname.startswith((".", "_")):
            continue
        if profile_arg.lower() != "all" and pname != profile_arg:
            continue
        g_rel = f"profiles/{pname}/GUIDELINES.md"
        if os.path.isfile(os.path.join(ws_root, g_rel)):
            linter_rel = f"profiles/{pname}/lint.py"
            profile_spaces.append(
                {
                    "profile": pname,
                    "guidelines_rel": g_rel,
                    "profile_extra_rel": f"profiles/{pname}/EXTRA_INSTRUCTIONS.md",
                    "tasks_root_rel": f"profiles/{pname}/tasks",
                    "runs_prefix": f"runs/{pname}",
                    "linter_rel": linter_rel if os.path.isfile(os.path.join(ws_root, linter_rel)) else "",
                }
            )

if profile_arg.lower() in ("all", "default", "root") and os.path.isdir(os.path.join(ws_root, "tasks")):
    profile_spaces.append(
        {
            "profile": "default",
            "guidelines_rel": "inputs/GUIDELINES.md",
            "profile_extra_rel": "",
            "tasks_root_rel": "tasks",
            "runs_prefix": "runs",
            "linter_rel": "scripts/lint_csat_deliverable.py",
        }
    )

for sp in profile_spaces:
    troot = os.path.join(ws_root, sp["tasks_root_rel"])
    if not os.path.isdir(troot):
        continue
    for tid in sorted(os.listdir(troot)):
        if tid.startswith((".", "_")):
            continue
        if requested_tasks is not None and tid not in requested_tasks:
            continue
        t_rel = f"{sp['tasks_root_rel']}/{tid}/TASK.md"
        ext_rel = f"{sp['tasks_root_rel']}/{tid}/EXTERNAL_SUBMISSION"
        ext_abs = os.path.join(ws_root, ext_rel)
        sub_files = list_submission_files(ext_abs)
        if os.path.isfile(os.path.join(ws_root, t_rel)) and sub_files:
            e_rel = f"{sp['tasks_root_rel']}/{tid}/EXTRA_INSTRUCTIONS.md"
            review_queue.append(
                {
                    **sp,
                    "task_id": tid,
                    "task_rel": t_rel,
                    "ext_rel": ext_rel,
                    "ext_abs": ext_abs,
                    "sub_files": sub_files,
                    "extra_rel": e_rel if os.path.isfile(os.path.join(ws_root, e_rel)) else "",
                }
            )

queued_labels = [x["profile"] + "/" + x["task_id"] for x in review_queue]
log(f"Queued {len(review_queue)} external submission(s): {queued_labels}")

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


def filter_verified_defects(raw_defects, submission_root, valid_clauses):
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
    pname = item["profile"]
    tid = item["task_id"]
    guidelines_rel = item["guidelines_rel"]
    linter_rel = item["linter_rel"]
    runs_prefix = item["runs_prefix"]
    t_rel = item["task_rel"]
    ext_rel = item["ext_rel"]
    ext_abs = item["ext_abs"]
    sub_files = item["sub_files"]

    guidelines_text = await call_tool("read_file", Path=os.path.abspath(os.path.join(ws_root, guidelines_rel)))
    valid_clauses = set(re.findall(r"\b(G-\d+\.\d+)\b", guidelines_text))
    valid_clauses.add("EXECUTION_INVARIANT")
    # Do NOT add NO_AI_SLOP here: AI slop / em dashes in external authors' submissions are NOT defects.

    prof_extra = ""
    if item["profile_extra_rel"] and os.path.isfile(os.path.join(ws_root, item["profile_extra_rel"])):
        prof_extra = extract_active_markdown(
            await call_tool("read_file", Path=os.path.abspath(os.path.join(ws_root, item["profile_extra_rel"])))
        )
    task_extra = ""
    if item["extra_rel"]:
        task_extra = extract_active_markdown(
            await call_tool("read_file", Path=os.path.abspath(os.path.join(ws_root, item["extra_rel"])))
        )
    extra_notes = "\n\n".join(x for x in (global_extra_text, prof_extra, task_extra, inline_extra) if x) or "None."
    lint_cmd = f"Run `python3 {linter_rel} --skip-ai-slop {ext_rel}` via `run_command` and " if linter_rel else ""
    ext_slop_note = (
        "IMPORTANT: AI slop, em dashes, semicolons, or wording style inside the external author's submission "
        "are NOT defects and do NOT matter. Never flag them. Keep YOUR OWN review rationale and output free "
        "of AI slop per `.agents/rules/no-ai-slop.md`.\n"
    )

    # Stage 1: Peer Audit
    phase(f"[{pname}/{tid}] External Review 1/4: Peer Line-Level & Execution Audit")
    peer_res = await agent(
        (
            f"External Review Mode — Profile `{pname}` | Task `{tid}`.\n"
            f"Audit the external author's submission inside `{ext_rel}/` (files: {json.dumps(sub_files)}) "
            f"against `{guidelines_rel}` and `{t_rel}`.\n"
            f"Additional review focus:\n{extra_notes}\n\n"
            f"NEVER edit `{ext_rel}/`, `{guidelines_rel}`, or `{t_rel}`.\n"
            f"Use scratch directory `{runs_prefix}/{tid}/external_review/scratch_peer/` for all test harnesses.\n"
            f"{ext_slop_note}"
            f"{lint_cmd}execute `verify.py` and all code/scripts via `run_command`, auditing BOTH the Verification Script and Verification Results verbatim (`G-2.9`, `G-5.5`), plus `Failure Note` and `Expected Results` accuracy (`G-2.12`). Complete 5 passes + 3 read-alouds.\n"
            f"Report ONLY objective defects grounded in exact `G-X.Y` clauses (or `EXECUTION_INVARIANT`) with verbatim quotes."
        ),
        schema=STAGE_AUDIT_SCHEMA,
        role=f"{pname}:{tid} Ext Peer Audit",
        type_name="zdp-peer-reviewer",
        workspace="inherit",
        model=review_model,
    )

    # Stage 2: Chief Judge Red-Team Audit
    phase(f"[{pname}/{tid}] External Review 2/4: Chief Judge Adversarial Red-Team")
    judge_res = await agent(
        (
            f"External Review Mode — Profile `{pname}` | Task `{tid}`.\n"
            f"Red-team the external author's submission inside `{ext_rel}/` (files: {json.dumps(sub_files)}) "
            f"against `{guidelines_rel}` and `{t_rel}`.\n"
            f"Additional review focus:\n{extra_notes}\n\n"
            f"NEVER edit `{ext_rel}/`, `{guidelines_rel}`, or `{t_rel}`.\n"
            f"{ext_slop_note}"
            f"Use scratch directory `{runs_prefix}/{tid}/external_review/scratch_judge/` to run `verify.py`, stress tests, edge cases, "
            f"Verification Results verbatim checks (`G-2.9`, `G-5.5`), `Failure Note` / `Expected Results` checks (`G-2.12`), "
            f"and `{linter_rel} --skip-ai-slop` (if configured).\n"
            f"Complete 5 passes + 3 read-alouds. Zero false negatives, zero fabricated nitpicks."
        ),
        schema=STAGE_AUDIT_SCHEMA,
        role=f"{pname}:{tid} Ext Chief Judge",
        type_name="zdp-chief-judge",
        workspace="inherit",
        model=review_model,
    )

    # Stage 3: Blind Clean-Room Audit
    phase(f"[{pname}/{tid}] External Review 3/4: Blind Clean-Room Audit")
    blind_cand_rel = f"cleanroom_audit/ext_review/{pname}_{tid}/candidate"
    blind_scratch_rel = f"cleanroom_audit/ext_review/{pname}_{tid}/scratch"
    blind_cand_abs = os.path.abspath(os.path.join(ws_root, blind_cand_rel))
    safe_clear_dir(os.path.join(ws_root, "cleanroom_audit", "ext_review", f"{pname}_{tid}"))
    for fname in sub_files:
        src_abs = os.path.join(ext_abs, fname)
        body = await call_tool("read_file", Path=src_abs)
        await call_tool(
            "write_file",
            Path=os.path.abspath(os.path.join(blind_cand_abs, fname)),
            Content=body,
            Overwrite=True,
        )

    blind_lint_cmd = f"run `python3 {linter_rel} --skip-ai-slop {blind_cand_rel}` and " if linter_rel else ""
    litmus_res = await agent(
        (
            f"Independently audit `{blind_cand_rel}/` against `{guidelines_rel}` and `{t_rel}`.\n"
            f"Additional review focus:\n{extra_notes}\n\n"
            f"Do not modify `{blind_cand_rel}/`, `{guidelines_rel}`, or `{t_rel}`.\n"
            f"{ext_slop_note}"
            f"Inside `{blind_scratch_rel}/` via `run_command`, {blind_lint_cmd}execute all code/scripts from scratch, "
            f"completing 5 passes + 3 read-alouds."
        ),
        schema=STAGE_AUDIT_SCHEMA,
        role=f"{pname}:{tid} Ext Clean-Room",
        type_name="zdp-litmus-auditor",
        workspace="inherit",
        model=review_model,
    )

    raw_combined = []
    for src_name, stage_res in (("peer", peer_res), ("chief_judge", judge_res), ("clean_room", litmus_res)):
        for d in stage_res.get("defects", []):
            d_copy = dict(d)
            d_copy["_source_stage"] = src_name
            raw_combined.append(d_copy)

    verified_defs, discarded_fps = filter_verified_defects(raw_combined, ext_abs, valid_clauses)

    # Stage 4: Synthesize Foolproof Review Packet
    phase(f"[{pname}/{tid}] External Review 4/4: Synthesize Author Revision Packet")
    packet_rel = f"{runs_prefix}/{tid}/external_review/REVIEW_PACKET_FOR_AUTHOR.md"
    synth_lint = f"`python3 {linter_rel} --skip-ai-slop {ext_rel}` and " if linter_rel else ""
    synth_res = await agent(
        (
            f"Synthesize the final External Author Review Packet for `{pname}/{tid}`.\n"
            f"Read `{guidelines_rel}`, `{t_rel}`, and `{ext_rel}/` (DO NOT edit them).\n"
            f"Verified findings from 3 independent audits (after Anti-FP filtering):\n"
            f"{json.dumps(verified_defs, indent=2)}\n\n"
            f"Discarded ungrounded/false-positive items (do NOT send to author):\n"
            f"{json.dumps(discarded_fps, indent=2)}\n\n"
            f"1. Independently run {synth_lint}`python3 -m py_compile` on any `.py` files via `run_command`.\n"
            f"2. Deduplicate overlapping findings into **Blockers** (`major`) vs. **Minor Revisions** (`minor`). "
            f"Never include AI-slop, em-dash, or wording-style findings against the external author's submission.\n"
            f"3. Issue exact decision: `UNCONDITIONAL_APPROVAL` | `CONDITIONAL_APPROVAL` | "
            f"`MINOR_REVISION_REQUESTED` | `SEND_BACK_BLOCKERS`.\n"
            f"4. Write the copy-pasteable author message to `{packet_rel}` in clean, direct prose with ZERO AI slop "
            f"or em dashes (verify `{packet_rel}` with `python3 scripts/lint_no_ai_slop.py {packet_rel}`), including "
            f"Decision Banner, Blockers (with `G-X.Y`, verbatim quote, repro/lint error, exact fix), Minor/Conditional "
            f"items, Verified Strengths, and Resubmission Checklist."
        ),
        schema=EXTERNAL_DECISION_SCHEMA,
        role=f"{pname}:{tid} External Review Packet",
        type_name="zdp-external-reviewer",
        workspace="inherit",
        model=review_model,
    )

    synth_res["profile"] = pname
    decision_json_abs = os.path.abspath(
        os.path.join(ws_root, f"{runs_prefix}/{tid}/external_review/review_decision.json")
    )
    await call_tool("write_file", Path=decision_json_abs, Content=json.dumps(synth_res, indent=2) + "\n", Overwrite=True)
    review_summaries.append(synth_res)
    log(
        f"[{pname}/{tid}] DECISION: {synth_res['decision']} "
        f"(blockers={synth_res['blocker_count']}, minors={synth_res['minor_count']}) -> {packet_rel}"
    )

sum_lines = [
    "# External-Author Review Batch Summary",
    "",
    f"- **Generated (UTC):** `{datetime.datetime.now(datetime.timezone.utc).isoformat()}`",
    f"- **Profile Scope:** `{profile_arg}`",
    f"- **Submissions Reviewed:** `{len(review_summaries)}`",
    "",
    "| Profile | Task ID | Decision | Blockers | Minor Items | Lint Pass | Exec Verified | Author Review Packet |",
    "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
]
for s in review_summaries:
    sum_lines.append(
        f"| `{s['profile']}` | `{s['task_id']}` | **{s['decision']}** | {s['blocker_count']} | {s['minor_count']} | "
        f"{'PASS' if s['linter_passed'] else 'FAIL'} | {'YES' if s['execution_verified'] else 'NO'} | "
        f"`{s['review_packet_path']}` |"
    )

if not review_summaries:
    sum_lines.append("")
    sum_lines.append(
        "> No external submissions found. Drop external author files inside "
        "`profiles/<profile>/tasks/<TASK_ID>/EXTERNAL_SUBMISSION/` alongside `TASK.md`, then re-run."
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
