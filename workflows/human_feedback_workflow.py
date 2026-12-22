# Antigravity Dynamic Workflow: Human Reviewer Feedback Triage & Resolution — Multi-Profile
#
# Paste human reviewer feedback into `profiles/<profile>/tasks/<TASK_ID>/HUMAN_FEEDBACK.md`
# (or legacy `tasks/<TASK_ID>/HUMAN_FEEDBACK.md`), then run:
#   /run-workflow Run 3
#   /run-workflow Run 3 golden-rubric CSAT051
#   /run-workflow Run 3 csat-authoring CSAT099
#   /run-workflow Run 3 orchestrator ORCH001
#
# Classifies every reviewer point as AGREE, PARTIALLY_AGREE, DISAGREE (with polite
# evidence-backed rebuttal), or NEEDS_CLARIFICATION; applies ONLY accepted changes
# through full zero-defect verification; writes `REVIEWER_RESPONSE.md`.

import datetime
import hashlib
import json
import os
import re
import shutil

phase("Initialize Multi-Profile Human Feedback Triage & Refresh Context")

ws_root = os.path.abspath(args.get("workspace_root", os.getcwd()))
profile_arg = str(args.get("profile", "all") or "all").strip()
task_ids_arg = str(args.get("task_ids", "all") or "all").strip()
inline_extra = str(args.get("extra_instructions", "") or "").strip()
max_revisions = int(args.get("max_revisions", 4))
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


global_extra_text = ""
if os.path.isfile(global_extra_abs):
    global_extra_text = extract_active_markdown(await call_tool("read_file", Path=global_extra_abs))

safe_clear_dir(os.path.join(ws_root, "cleanroom_audit", "feedback_triage"))
safe_remove_file(os.path.join(ws_root, ".zdp_hook_audit.jsonl"))

requested_tasks = None if task_ids_arg.lower() == "all" else {t.strip() for t in task_ids_arg.split(",") if t.strip()}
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

feedback_queue = []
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
        fb_rel = f"{sp['tasks_root_rel']}/{tid}/HUMAN_FEEDBACK.md"
        fb_abs = os.path.join(ws_root, fb_rel)
        if not (os.path.isfile(os.path.join(ws_root, t_rel)) and os.path.isfile(fb_abs)):
            continue
        fb_active = extract_active_markdown(await call_tool("read_file", Path=fb_abs))
        if not fb_active:
            continue

        cand_dirs = [
            f"{sp['runs_prefix']}/{tid}/final_delivery/deliverable",
            f"runs/{tid}/final_delivery/deliverable",
            f"runs/workflow-run/final_delivery/deliverable",
            f"{sp['tasks_root_rel']}/{tid}/CURRENT_SUBMISSION",
            f"{sp['tasks_root_rel']}/{tid}/EXTERNAL_SUBMISSION",
        ]
        found_deliv_rel = ""
        for rel_d in cand_dirs:
            abs_d = os.path.join(ws_root, rel_d)
            if os.path.isdir(abs_d) and any(not f.startswith(".") for f in os.listdir(abs_d)):
                found_deliv_rel = rel_d
                break

        if not found_deliv_rel:
            log(f"SKIP '{sp['profile']}/{tid}': no current deliverable found to revise.")
            continue

        e_rel = f"{sp['tasks_root_rel']}/{tid}/EXTRA_INSTRUCTIONS.md"
        feedback_queue.append(
            {
                **sp,
                "task_id": tid,
                "task_rel": t_rel,
                "fb_rel": fb_rel,
                "fb_text": fb_active,
                "deliv_rel": found_deliv_rel,
                "extra_rel": e_rel if os.path.isfile(os.path.join(ws_root, e_rel)) else "",
            }
        )

queued_labels = [x["profile"] + "/" + x["task_id"] for x in feedback_queue]
log(f"Queued {len(feedback_queue)} task(s) with human feedback: {queued_labels}")

FEEDBACK_POINT_SCHEMA = {
    "type": "object",
    "properties": {
        "feedback_id": {"type": "string"},
        "reviewer_comment_summary": {"type": "string"},
        "disposition": {
            "type": "string",
            "enum": ["AGREE", "PARTIALLY_AGREE", "DISAGREE", "NEEDS_CLARIFICATION"],
        },
        "guideline_clause": {"type": "string"},
        "evidence_and_execution_proof": {"type": "string"},
        "required_change": {"type": "string"},
        "polite_reply_to_reviewer": {"type": "string"},
    },
    "required": [
        "feedback_id",
        "reviewer_comment_summary",
        "disposition",
        "guideline_clause",
        "evidence_and_execution_proof",
        "required_change",
        "polite_reply_to_reviewer",
    ],
}

TRIAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "task_id": {"type": "string"},
        "commands_executed": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "items": {"type": "array", "items": FEEDBACK_POINT_SCHEMA, "minItems": 1},
        "requires_deliverable_revision": {"type": "boolean"},
        "overall_summary": {"type": "string"},
    },
    "required": [
        "task_id",
        "commands_executed",
        "items",
        "requires_deliverable_revision",
        "overall_summary",
    ],
}

AUTHOR_SCHEMA = {
    "type": "object",
    "properties": {
        "revision": {"type": "integer"},
        "deliverable_dir": {"type": "string"},
        "deliverable_files": {"type": "array", "items": {"type": "string"}},
        "commands_executed": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "observed_outputs_summary": {"type": "string"},
        "all_code_verified_clean": {"type": "boolean"},
    },
    "required": [
        "revision",
        "deliverable_dir",
        "deliverable_files",
        "commands_executed",
        "observed_outputs_summary",
        "all_code_verified_clean",
    ],
}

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

REVIEWER_SCHEMA = {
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

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "final_delivery_dir": {"type": "string"},
        "audit_summary_path": {"type": "string"},
        "re_execution_verified": {"type": "boolean"},
        "summary": {"type": "string"},
    },
    "required": ["final_delivery_dir", "audit_summary_path", "re_execution_verified", "summary"],
}


def filter_defects(raw_defects, deliverable_root, valid_clauses):
    valid = []
    for d in raw_defects:
        clause = d.get("guideline_clause", "")
        if clause not in valid_clauses:
            continue
        rel = d.get("file_path", "").removeprefix("candidate/").removeprefix("deliverable/").lstrip("/")
        fpath = os.path.join(deliverable_root, rel)
        if str(d.get("line_range", "")).upper() != "N/A":
            if not os.path.isfile(fpath):
                continue
            with open(fpath, "r", encoding="utf-8", errors="replace") as fh:
                body = fh.read()
            quote = d.get("quoted_excerpt", "")
            if quote not in body and normalize_ws(quote) not in normalize_ws(body):
                continue
        valid.append(d)
    return valid


batch_feedback_results = []

for item in feedback_queue:
    pname = item["profile"]
    tid = item["task_id"]
    guidelines_rel = item["guidelines_rel"]
    linter_rel = item["linter_rel"]
    runs_prefix = item["runs_prefix"]
    t_rel = item["task_rel"]
    fb_rel = item["fb_rel"]
    deliv_rel = item["deliv_rel"]

    guidelines_text = await call_tool("read_file", Path=os.path.abspath(os.path.join(ws_root, guidelines_rel)))
    guidelines_sha = hashlib.sha256(guidelines_text.encode("utf-8")).hexdigest()
    valid_clauses = set(re.findall(r"\b(G-\d+\.\d+)\b", guidelines_text))
    valid_clauses.add("EXECUTION_INVARIANT")
    valid_clauses.add("NO_AI_SLOP")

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
    lint_hint = f"`python3 {linter_rel} {deliv_rel}`, " if linter_rel else ""

    phase(f"[{pname}/{tid}] Feedback Stage 1: Evidence-Based Triage (Agree / Disagree)")
    triage_res = await agent(
        (
            f"Human Reviewer Feedback Triage — Profile `{pname}` | Task `{tid}`.\n"
            f"Read `{guidelines_rel}`, `{t_rel}`, `{fb_rel}`, and ALL files in `{deliv_rel}/` fresh from disk.\n"
            f"Additional context/instructions:\n{extra_notes}\n\n"
            f"NEVER modify `{deliv_rel}/`, `{guidelines_rel}`, `{t_rel}`, or `{fb_rel}`.\n"
            f"Use `{runs_prefix}/{tid}/feedback_resolution/scratch_triage/` to run {lint_hint}"
            f"`verify.py`, Verification Results checks (`G-2.9`, `G-5.5`), `py_compile`, and targeted verification scripts via `run_command` to empirically test EVERY reviewer claim (including requests to revise `Failure Note` or `Expected Results` per `G-2.12`).\n"
            f"Break the feedback into distinct points (`FB-01`, `FB-02`, ...) and decide objectively for each:\n"
            f"- `AGREE`: Valid defect backed by `G-X.Y`, factual proof, or execution error.\n"
            f"- `PARTIALLY_AGREE`: Real concern, but reviewer's suggested edit would violate another guideline -> propose a guideline-safe fix.\n"
            f"- `DISAGREE`: Contradicts `{guidelines_rel}`, disproven by execution/primary sources, or ungrounded nitpick -> write a respectful, ironclad evidence-backed rebuttal.\n"
            f"- `NEEDS_CLARIFICATION`: Genuine ambiguity needing 1 crisp question.\n"
            f"Set `requires_deliverable_revision=true` ONLY if at least one item is `AGREE` or `PARTIALLY_AGREE`."
        ),
        schema=TRIAGE_SCHEMA,
        role=f"{pname}:{tid} Feedback Arbiter",
        type_name="zdp-feedback-arbiter",
        workspace="inherit",
        model=review_model,
    )

    accepted_changes = [x for x in triage_res["items"] if x["disposition"] in ("AGREE", "PARTIALLY_AGREE")]
    disagreed_items = [x for x in triage_res["items"] if x["disposition"] == "DISAGREE"]
    clarify_items = [x for x in triage_res["items"] if x["disposition"] == "NEEDS_CLARIFICATION"]

    log(
        f"[{pname}/{tid}] Triage: {len(accepted_changes)} agree/partial, "
        f"{len(disagreed_items)} disagree, {len(clarify_items)} clarify."
    )

    updated_delivery_path = deliv_rel
    revision_status = "NO_CHANGES_NEEDED"
    rev_audit_trail = []

    if accepted_changes:
        active_defects = []
        approved_rev_dir = ""
        approved_rev_num = 0

        for rev in range(1, max_revisions + 1):
            rev_deliv_rel = f"{runs_prefix}/{tid}/feedback_resolution/rev_{rev:03d}/deliverable"
            rev_deliv_abs = os.path.abspath(os.path.join(ws_root, rev_deliv_rel))
            rev_lint = f"`python3 {linter_rel} {rev_deliv_rel}` and " if linter_rel else ""

            phase(f"[{pname}/{tid}] Feedback Revision {rev}: Apply Accepted Fixes Only")
            author_res = await agent(
                (
                    f"Profile `{pname}` | Task `{tid}` — Human Feedback Revision {rev}.\n"
                    f"Read `{guidelines_rel}`, `{t_rel}`, and the baseline deliverable in `{deliv_rel}/`.\n"
                    f"Apply ONLY the accepted/adapted changes below (DO NOT cave on items marked DISAGREE!):\n"
                    f"{json.dumps(accepted_changes, indent=2)}\n\n"
                    f"Items explicitly DISAGREED (preserve existing compliant behavior):\n"
                    f"{json.dumps(disagreed_items, indent=2)}\n\n"
                    f"Additional instructions:\n{extra_notes}\n"
                    f"Prior internal review defects to resolve (empty on rev 1): {json.dumps(active_defects, indent=2)}\n\n"
                    f"Write the complete updated deliverable inside `{rev_deliv_rel}/`, run {rev_lint}"
                    f"all verification commands via `run_command`, ensuring zero regressions."
                ),
                schema=AUTHOR_SCHEMA,
                role=f"{pname}:{tid} FB Author Rev {rev}",
                type_name="zdp-author",
                workspace="inherit",
                model=review_model,
            )

            if not author_res["all_code_verified_clean"]:
                active_defects = [
                    {
                        "defect_id": f"FB-REV{rev}-EXEC",
                        "category": "execution_failure",
                        "severity": "major",
                        "guideline_clause": "EXECUTION_INVARIANT",
                        "file_path": rev_deliv_rel,
                        "line_range": "N/A",
                        "quoted_excerpt": "Execution not clean",
                        "repro_command_or_error": "all_code_verified_clean=False",
                        "expected_behavior": "All lint and verification commands exit 0",
                        "required_fix": "Fix execution/lint errors and re-run.",
                    }
                ]
                continue

            rejected = False
            for gate_name, agent_type in (
                ("peer_reviewer", "zdp-peer-reviewer"),
                ("chief_judge", "zdp-chief-judge"),
            ):
                phase(f"[{pname}/{tid}] Feedback Revision {rev}: Verify via {gate_name}")
                v_res = await agent(
                    (
                        f"Verify feedback-revised deliverable `{rev_deliv_rel}/` for `{pname}/{tid}` against "
                        f"`{guidelines_rel}` and `{t_rel}`.\n"
                        f"Confirm every accepted fix below is resolved with zero regressions:\n"
                        f"{json.dumps(accepted_changes, indent=2)}\n\n"
                        f"DO NOT edit `{rev_deliv_rel}/`. Use `{runs_prefix}/{tid}/feedback_resolution/rev_{rev:03d}/scratch_{gate_name}/`.\n"
                        f"Run {rev_lint}all code via `run_command`."
                    ),
                    schema=REVIEWER_SCHEMA,
                    role=f"{pname}:{tid} FB Rev {rev} {gate_name}",
                    type_name=agent_type,
                    workspace="inherit",
                    model=review_model,
                )
                if v_res["verdict"] == "REJECT":
                    valid_defs = filter_defects(v_res["defects"], rev_deliv_abs, valid_clauses)
                    if valid_defs:
                        active_defects = valid_defs
                        rev_audit_trail.append(f"rev_{rev:03d}:{gate_name}:REJECT")
                        rejected = True
                        break
                rev_audit_trail.append(f"rev_{rev:03d}:{gate_name}:APPROVE")

            if rejected:
                continue

            phase(f"[{pname}/{tid}] Feedback Revision {rev}: Blind Clean-Room Verification")
            neutral_rel = f"cleanroom_audit/feedback_triage/{pname}_{tid}/candidate"
            neutral_scratch = f"cleanroom_audit/feedback_triage/{pname}_{tid}/scratch"
            safe_clear_dir(os.path.join(ws_root, "cleanroom_audit", "feedback_triage", f"{pname}_{tid}"))
            for fname in sorted(author_res["deliverable_files"]):
                src_abs = os.path.join(rev_deliv_abs, fname)
                if os.path.isfile(src_abs):
                    await call_tool(
                        "write_file",
                        Path=os.path.abspath(os.path.join(ws_root, neutral_rel, fname)),
                        Content=await call_tool("read_file", Path=src_abs),
                        Overwrite=True,
                    )

            neutral_lint = f"`python3 {linter_rel} {neutral_rel}` and " if linter_rel else ""
            litmus = await agent(
                (
                    f"Independently audit `{neutral_rel}/` against `{guidelines_rel}` and `{t_rel}`.\n"
                    f"Run {neutral_lint}all code inside `{neutral_scratch}/` via `run_command`. "
                    f"Complete 5 passes + 3 read-alouds."
                ),
                schema=REVIEWER_SCHEMA,
                role=f"{pname}:{tid} FB Clean-Room",
                type_name="zdp-litmus-auditor",
                workspace="inherit",
                model=review_model,
            )
            if litmus["verdict"] == "REJECT":
                valid_defs = filter_defects(litmus["defects"], rev_deliv_abs, valid_clauses)
                if valid_defs:
                    active_defects = valid_defs
                    rev_audit_trail.append(f"rev_{rev:03d}:clean_room:REJECT")
                    continue

            rev_audit_trail.append(f"rev_{rev:03d}:clean_room:APPROVE")
            approved_rev_dir = rev_deliv_rel
            approved_rev_num = rev
            break

        if approved_rev_dir:
            phase(f"[{pname}/{tid}] Feedback Packaging: Update Final Delivery")
            final_dir_rel = f"{runs_prefix}/{tid}/final_delivery"
            pkg_lint = f" and `python3 {linter_rel} {final_dir_rel}/deliverable`" if linter_rel else ""
            out_res = await agent(
                (
                    f"Package feedback-updated deliverable for `{pname}/{tid}` from `{approved_rev_dir}/` into "
                    f"`{final_dir_rel}/deliverable/` WITHOUT altering a single byte of approved code.\n"
                    f"Write `{final_dir_rel}/AUDIT_SUMMARY.md` recording feedback revision {approved_rev_num}, "
                    f"audit trail {json.dumps(rev_audit_trail)}, and re-run tests{pkg_lint} on the packaged copy."
                ),
                schema=OUTPUT_SCHEMA,
                role=f"{pname}:{tid} FB Output Agent",
                type_name="zdp-output-agent",
                workspace="inherit",
                model=review_model,
            )
            updated_delivery_path = out_res["final_delivery_dir"]
            revision_status = f"UPDATED_AND_VERIFIED (rev {approved_rev_num})"
        else:
            revision_status = "ESCALATED_NEEDS_HUMAN_REVIEW"

    resp_lines = [
        f"# Response to Human Reviewer — `{pname}/{tid}`",
        "",
        f"- **Generated (UTC):** `{datetime.datetime.now(datetime.timezone.utc).isoformat()}`",
        f"- **Profile & Guidelines:** `{pname}` (`{guidelines_rel}`, `sha256:{guidelines_sha[:12]}`)",
        f"- **Deliverable Status:** **{revision_status}** (`{updated_delivery_path}`)",
        f"- **Triage Breakdown:** `{len(accepted_changes)}` Agreed/Partially Agreed | `{len(disagreed_items)}` Respectfully Disagreed | `{len(clarify_items)}` Needs Clarification",
        "",
        "## 1. Point-by-Point Summary",
        "",
        "| ID | Reviewer Point | Disposition | Guideline Clause | Action Taken |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for pt in triage_res["items"]:
        resp_lines.append(
            f"| `{pt['feedback_id']}` | {pt['reviewer_comment_summary'].replace('|', '/')} | "
            f"**{pt['disposition']}** | `{pt['guideline_clause']}` | {pt['required_change'].replace('|', '/')} |"
        )

    def append_section(title, subset):
        if not subset:
            return
        resp_lines.extend(["", f"## {title}", ""])
        for pt in subset:
            resp_lines.append(f"### `{pt['feedback_id']}` — {pt['reviewer_comment_summary']}")
            resp_lines.append(f"- **Disposition:** `{pt['disposition']}` (`{pt['guideline_clause']}`)")
            resp_lines.append(f"- **Evidence / Execution Check:** {pt['evidence_and_execution_proof']}")
            resp_lines.append(f"- **Action:** {pt['required_change']}")
            resp_lines.append(f"- **Copy-Paste Reply to Reviewer:** {pt['polite_reply_to_reviewer']}")
            resp_lines.append("")

    append_section("2. Agreed & Fixed", [x for x in triage_res["items"] if x["disposition"] == "AGREE"])
    append_section(
        "3. Partially Agreed (Adapted to Stay Guideline-Compliant)",
        [x for x in triage_res["items"] if x["disposition"] == "PARTIALLY_AGREE"],
    )
    append_section("4. Respectfully Disagreed (With Guideline & Execution Evidence)", disagreed_items)
    append_section("5. Needs Clarification", clarify_items)

    resp_rel = f"{runs_prefix}/{tid}/feedback_resolution/REVIEWER_RESPONSE.md"
    triage_json_rel = f"{runs_prefix}/{tid}/feedback_resolution/triage_report.json"
    await call_tool("write_file", Path=os.path.abspath(os.path.join(ws_root, resp_rel)), Content="\n".join(resp_lines) + "\n", Overwrite=True)
    await call_tool(
        "write_file",
        Path=os.path.abspath(os.path.join(ws_root, triage_json_rel)),
        Content=json.dumps(
            {
                "profile": pname,
                "triage": triage_res,
                "revision_status": revision_status,
                "updated_delivery_path": updated_delivery_path,
                "audit_trail": rev_audit_trail,
            },
            indent=2,
        )
        + "\n",
        Overwrite=True,
    )

    batch_feedback_results.append(
        {
            "profile": pname,
            "task_id": tid,
            "agreed_or_partial": len(accepted_changes),
            "disagreed": len(disagreed_items),
            "clarify": len(clarify_items),
            "revision_status": revision_status,
            "response_path": resp_rel,
            "delivery_path": updated_delivery_path,
        }
    )
    log(f"[{pname}/{tid}] Feedback resolution written to {resp_rel} ({revision_status})")

sum_lines = [
    "# Human Reviewer Feedback Resolution Summary",
    "",
    "| Profile | Task ID | Agree / Partial | Disagree | Clarify | Revision Status | Reviewer Response |",
    "| :--- | :--- | :---: | :---: | :---: | :--- | :--- |",
]
for row in batch_feedback_results:
    sum_lines.append(
        f"| `{row['profile']}` | `{row['task_id']}` | {row['agreed_or_partial']} | {row['disagreed']} | "
        f"{row['clarify']} | **{row['revision_status']}** | `{row['response_path']}` |"
    )
if not batch_feedback_results:
    sum_lines.append("")
    sum_lines.append(
        "> No active human feedback found. Paste reviewer feedback into "
        "`profiles/<profile>/tasks/<TASK_ID>/HUMAN_FEEDBACK.md` and re-run."
    )

await call_tool(
    "write_file",
    Path=os.path.abspath(os.path.join(ws_root, "runs", "_feedback_summary.md")),
    Content="\n".join(sum_lines) + "\n",
    Overwrite=True,
)
log("Human feedback triage complete -> runs/_feedback_summary.md")
