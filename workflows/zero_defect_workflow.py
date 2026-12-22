# Antigravity Dynamic Workflow: 9-Stage Zero-Defect Adversarial Pipeline (Multi-Profile & Multi-Task)
#
# Launch inside Antigravity App:
#   /run-workflow Run 1                          (default profile: golden-rubric)
#   /run-workflow Run 1 csat-authoring           (CSAT Prompt Authoring profile)
#   /run-workflow Run 1 orchestrator             (Orchestrator / Harbor Eval profile)
#   /run-workflow Run 1 golden-rubric CSAT051    (specific profile + specific task)
#
# Optional runtime arguments via args:
#   profile            (default: "golden-rubric" if profiles/ exists, else legacy root;
#                       supports "csat-authoring", "csat-review", "golden-rubric", "orchestrator", or custom)
#   task_ids           (default: "" — auto-runs all tasks in profile's tasks/, or comma-separated e.g. "CSAT051,CSAT052")
#   guidelines_path    (optional explicit override; defaults to profiles/<profile>/GUIDELINES.md)
#   task_path          (optional explicit single-task override)
#   extra_instructions (optional inline extra instructions/revisions for this run)
#   refresh_context    (default: false — force clearing stale cleanroom/logs/postmortems)
#   clear_postmortems  (default: false)
#   max_revisions      (default: 6)
#   workspace_mode     (default: "inherit")
#   review_model       (default: "inherit")

import datetime
import hashlib
import json
import os
import re
import shutil

phase("Initialize Profile, Auto Context Refresh & Task Queue")

ws_root = os.path.abspath(args.get("workspace_root", os.getcwd()))
explicit_profile = str(args.get("profile", "") or "").strip()
explicit_guidelines = str(args.get("guidelines_path", "") or "").strip()
explicit_task_rel = str(args.get("task_path", "") or "").strip()
task_ids_arg = str(args.get("task_ids", "") or "").strip()
inline_extra = str(args.get("extra_instructions", "") or "").strip()
force_refresh = str(args.get("refresh_context", False)).lower() in ("true", "1", "yes")
clear_postmortems_arg = str(args.get("clear_postmortems", False)).lower() in ("true", "1", "yes")
max_revisions = int(args.get("max_revisions", 6))
review_workspace_mode = args.get("workspace_mode", "inherit")
review_model = args.get("review_model", "inherit")
default_run_label = args.get("run_id", "workflow-run")

# Resolve profile workspace (supports profiles/<name>/ or legacy root)
active_profile = explicit_profile
if not active_profile and not explicit_guidelines and not explicit_task_rel:
    if os.path.isfile(os.path.join(ws_root, "profiles", "golden-rubric", "GUIDELINES.md")):
        active_profile = "golden-rubric"

if active_profile and os.path.isdir(os.path.join(ws_root, "profiles", active_profile)):
    guidelines_rel = explicit_guidelines or f"profiles/{active_profile}/GUIDELINES.md"
    profile_extra_rel = f"profiles/{active_profile}/EXTRA_INSTRUCTIONS.md"
    tasks_root_rel = f"profiles/{active_profile}/tasks"
    runs_prefix = f"runs/{active_profile}"
    linter_rel = f"profiles/{active_profile}/lint.py"
    if not os.path.isfile(os.path.join(ws_root, linter_rel)):
        linter_rel = ""
    scorecards_path = os.path.abspath(os.path.join(ws_root, "state", f"workflow_scorecards_{active_profile}.json"))
    postmortems_path = os.path.abspath(os.path.join(ws_root, "state", f"workflow_postmortems_{active_profile}.json"))
else:
    active_profile = "default"
    guidelines_rel = explicit_guidelines or "inputs/GUIDELINES.md"
    profile_extra_rel = ""
    tasks_root_rel = "tasks"
    runs_prefix = "runs"
    linter_rel = "scripts/lint_csat_deliverable.py"
    scorecards_path = os.path.abspath(os.path.join(ws_root, "state", "workflow_scorecards.json"))
    postmortems_path = os.path.abspath(os.path.join(ws_root, "state", "workflow_postmortems.json"))

guidelines_abs = os.path.abspath(os.path.join(ws_root, guidelines_rel))
global_extra_abs = os.path.abspath(os.path.join(ws_root, "inputs", "EXTRA_INSTRUCTIONS.md"))
profile_extra_abs = os.path.abspath(os.path.join(ws_root, profile_extra_rel)) if profile_extra_rel else ""
manifest_path = os.path.abspath(os.path.join(ws_root, "state", "context_manifest.json"))


def load_json_or_default(abs_path, default_val):
    try:
        if os.path.exists(abs_path):
            with open(abs_path, "r", encoding="utf-8") as fh:
                raw = fh.read()
            return json.loads(raw) if raw.strip() else default_val
    except Exception:
        return default_val
    return default_val


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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


# Always read canonical guidelines & extra instructions fresh from disk
guidelines_text = await call_tool("read_file", Path=guidelines_abs)
guidelines_sha = sha256_text(guidelines_text)
valid_clauses = set(re.findall(r"\b(G-\d+\.\d+)\b", guidelines_text))
valid_clauses.add("EXECUTION_INVARIANT")
valid_clauses.add("NO_AI_SLOP")

global_extra_text = ""
if os.path.isfile(global_extra_abs):
    global_extra_text = extract_active_markdown(await call_tool("read_file", Path=global_extra_abs))
profile_extra_text = ""
if profile_extra_abs and os.path.isfile(profile_extra_abs):
    profile_extra_text = extract_active_markdown(await call_tool("read_file", Path=profile_extra_abs))

# Automatic per-profile context-refresh detection
prev_manifest = load_json_or_default(manifest_path, {})
prev_prof_sha = ((prev_manifest.get("profiles") or {}).get(active_profile) or {}).get("guidelines_sha256", "")
if not prev_prof_sha and active_profile == "default":
    prev_prof_sha = prev_manifest.get("guidelines_sha256", "")
guidelines_changed = bool(prev_prof_sha and prev_prof_sha != guidelines_sha)

scorecards = load_json_or_default(scorecards_path, {})
postmortems = load_json_or_default(postmortems_path, {})

if force_refresh or guidelines_changed or clear_postmortems_arg:
    reason_bits = []
    if force_refresh:
        reason_bits.append("manual refresh_context=true")
    if guidelines_changed:
        reason_bits.append(f"{guidelines_rel} SHA-256 changed on disk")
    if clear_postmortems_arg:
        reason_bits.append("clear_postmortems=true")
    log(f"[{active_profile}] CONTEXT REFRESH TRIGGERED ({', '.join(reason_bits)}): clearing cleanroom staging, hook logs, and stale post-mortems.")
    safe_clear_dir(os.path.join(ws_root, "cleanroom_audit"))
    safe_remove_file(os.path.join(ws_root, ".zdp_hook_audit.jsonl"))
    postmortems = {}
else:
    safe_clear_dir(os.path.join(ws_root, "cleanroom_audit"))
    safe_remove_file(os.path.join(ws_root, ".zdp_hook_audit.jsonl"))

# Discover task queue
task_queue = []
tasks_root_abs = os.path.join(ws_root, tasks_root_rel)

if explicit_task_rel:
    task_queue.append({"task_id": default_run_label, "task_rel": explicit_task_rel, "extra_rel": ""})
elif task_ids_arg and task_ids_arg.lower() != "all":
    for raw_id in task_ids_arg.split(","):
        tid = raw_id.strip()
        if not tid:
            continue
        t_rel = f"{tasks_root_rel}/{tid}/TASK.md"
        if not os.path.isfile(os.path.join(ws_root, t_rel)):
            log(f"[{active_profile}] WARNING: Requested task '{tid}' not found at {t_rel}; skipping.")
            continue
        e_rel = f"{tasks_root_rel}/{tid}/EXTRA_INSTRUCTIONS.md"
        task_queue.append(
            {
                "task_id": tid,
                "task_rel": t_rel,
                "extra_rel": e_rel if os.path.isfile(os.path.join(ws_root, e_rel)) else "",
            }
        )
elif os.path.isdir(tasks_root_abs):
    for entry in sorted(os.listdir(tasks_root_abs)):
        if entry.startswith((".", "_")):
            continue
        t_rel = f"{tasks_root_rel}/{entry}/TASK.md"
        if os.path.isfile(os.path.join(ws_root, t_rel)):
            e_rel = f"{tasks_root_rel}/{entry}/EXTRA_INSTRUCTIONS.md"
            task_queue.append(
                {
                    "task_id": entry,
                    "task_rel": t_rel,
                    "extra_rel": e_rel if os.path.isfile(os.path.join(ws_root, e_rel)) else "",
                }
            )

if not task_queue and active_profile in ("default", "golden-rubric"):
    fallback_rel = "inputs/TASK.md"
    if os.path.isfile(os.path.join(ws_root, fallback_rel)):
        task_queue.append({"task_id": default_run_label, "task_rel": fallback_rel, "extra_rel": ""})

log(
    f"Profile='{active_profile}' | Guidelines='{guidelines_rel}' ({len(valid_clauses)} clauses, "
    f"sha={guidelines_sha[:12]}) | Linter='{linter_rel or 'none'}' | Queued {len(task_queue)} task(s): "
    f"{[t['task_id'] for t in task_queue]}"
)

REVIEW_TIERS = [
    ("peer_reviewer", 2, "zdp-peer-reviewer"),
    ("lead_reviewer", 3, "zdp-lead-reviewer"),
    ("head_reviewer", 4, "zdp-head-reviewer"),
    ("supervisor_reviewer", 5, "zdp-supervisor-reviewer"),
    ("superintendent", 6, "zdp-superintendent"),
    ("chief_judge", 7, "zdp-chief-judge"),
]

AUTHOR_SCHEMA = {
    "type": "object",
    "properties": {
        "revision": {"type": "integer"},
        "deliverable_dir": {"type": "string"},
        "deliverable_files": {"type": "array", "items": {"type": "string"}},
        "reproducible_setup_commands": {"type": "array", "items": {"type": "string"}},
        "phase_a_passes_completed": {"type": "integer", "minimum": 5},
        "phase_a_read_alouds_completed": {"type": "integer", "minimum": 3},
        "phase_b_passes_completed": {"type": "integer", "minimum": 5},
        "phase_b_read_alouds_completed": {"type": "integer", "minimum": 3},
        "commands_executed": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "observed_outputs_summary": {"type": "string"},
        "all_code_verified_clean": {"type": "boolean"},
        "regression_commands": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "revision",
        "deliverable_dir",
        "deliverable_files",
        "reproducible_setup_commands",
        "phase_a_passes_completed",
        "phase_a_read_alouds_completed",
        "phase_b_passes_completed",
        "phase_b_read_alouds_completed",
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
        "edge_cases_tested": {"type": "array", "items": {"type": "string"}},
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


def normalize_ws(text):
    return " ".join(text.split())


def filter_defects(raw_defects, deliverable_root):
    valid = []
    false_positives = []
    for d in raw_defects:
        reasons = []
        clause = d.get("guideline_clause", "")
        if clause not in valid_clauses:
            reasons.append(f"unknown clause {clause}")
        rel = d.get("file_path", "").removeprefix("candidate/").removeprefix("deliverable/").lstrip("/")
        fpath = os.path.join(deliverable_root, rel)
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
            false_positives.append({"defect": d, "reasons": reasons})
        else:
            valid.append(d)
    return valid, false_positives


def ensure_card(role_name):
    if role_name not in scorecards:
        scorecards[role_name] = {
            "clean_end_to_end_approvals": 0,
            "escaped_defects": 0,
            "valid_rejections": 0,
            "false_positives": 0,
            "net_points": 0.0,
        }
    return scorecards[role_name]


def format_lessons(role_name):
    lessons = postmortems.get(role_name, [])[-5:]
    if not lessons:
        return "None active."
    return "\n".join(f"- [{x['clause']}] {x['check']}" for x in lessons)


def build_extra_instructions_block(global_extra, prof_extra, task_extra, inline_text):
    sections = []
    if global_extra:
        sections.append(f"### Global Extra Instructions (`inputs/EXTRA_INSTRUCTIONS.md`)\n{global_extra}")
    if prof_extra:
        sections.append(f"### Profile Extra Instructions (`{profile_extra_rel}`)\n{prof_extra}")
    if task_extra:
        sections.append(f"### Task-Specific Extra Instructions\n{task_extra}")
    if inline_text:
        sections.append(f"### Run-Time Inline Instructions\n{inline_text}")
    if not sections:
        return "None."
    return (
        "\n\n".join(sections)
        + f"\n\n(Hierarchy rule: Honor extra instructions where compatible; if any extra instruction "
        f"directly conflicts with a mandatory `G-X.Y` rule in `{guidelines_rel}`, flag the conflict "
        f"explicitly rather than violating `{guidelines_rel}`.)"
    )


def linter_instruction_for(target_dir_rel, task_rel_for_export="", is_author=False):
    parts = []
    if active_profile in ("golden-rubric", "default"):
        if is_author:
            parts.append(
                "If `TASK.md` contains an inaccurate, incomplete, or outdated `Failure Note` or "
                "`Expected Results`, keep `TASK.md` and verbatim `Model Output` untouched and write "
                "corrected `## Revised Failure Note` and/or `## Revised Expected Results` sections "
                "inside `deliverable.md` (with rationale in `Notes`, per `G-2.12`).\n"
            )
            if task_rel_for_export:
                parts.append(
                    f"After writing `deliverable.md`, `rubric.json`, `verify.py` (and `grounding.json` if needed), "
                    f"you MUST run `python3 scripts/build_golden_outputs.py {task_rel_for_export} {target_dir_rel}` "
                    f"via `run_command` to generate pure-ASCII `golden_solution.txt`, `score_summary.txt`, "
                    f"`tracker_aggregate.md`, and `tracker_row.tsv`.\n"
                )
        parts.append(
            f"Mandatory Verification Script & Verification Results Audit (`G-2.9`, `G-5.5`): you MUST "
            f"independently execute and audit `{target_dir_rel}/verify.py`, every runnable code block, "
            f"the 1-line Verification Record, and every line of printed Verification Results in "
            f"`deliverable.md` and `golden_solution.txt` (checking syntax, assertions, edge cases, "
            f"code parity, and exact output match with zero fabricated live TPU results), and verify "
            f"that `Failure Note` and `Expected Results` match observed evidence (`G-2.12`).\n"
        )
    if linter_rel:
        extra_flag = " --require-export-files" if active_profile in ("golden-rubric", "default") else ""
        parts.append(
            f"You MUST run the profile automated QC linter `python3 {linter_rel}{extra_flag} {target_dir_rel}` "
            f"via `run_command` and achieve exit code 0 (`\"passed\": true`).\n"
        )
    return "".join(parts)


batch_results = []
task_manifest_snapshot = {}

for task_item in task_queue:
    task_id = task_item["task_id"]
    task_rel = task_item["task_rel"]
    extra_rel = task_item["extra_rel"]

    # Auto context refresh per task
    guidelines_text = await call_tool("read_file", Path=guidelines_abs)
    valid_clauses = set(re.findall(r"\b(G-\d+\.\d+)\b", guidelines_text))
    valid_clauses.add("EXECUTION_INVARIANT")
    valid_clauses.add("NO_AI_SLOP")
    task_abs = os.path.abspath(os.path.join(ws_root, task_rel))
    task_text = await call_tool("read_file", Path=task_abs)
    task_extra_text = ""
    if extra_rel and os.path.isfile(os.path.join(ws_root, extra_rel)):
        task_extra_text = extract_active_markdown(
            await call_tool("read_file", Path=os.path.abspath(os.path.join(ws_root, extra_rel)))
        )
    if os.path.isfile(global_extra_abs):
        global_extra_text = extract_active_markdown(await call_tool("read_file", Path=global_extra_abs))
    if profile_extra_abs and os.path.isfile(profile_extra_abs):
        profile_extra_text = extract_active_markdown(await call_tool("read_file", Path=profile_extra_abs))

    extra_block = build_extra_instructions_block(
        global_extra_text, profile_extra_text, task_extra_text, inline_extra
    )
    task_manifest_snapshot[task_id] = {
        "task_rel": task_rel,
        "task_sha256": sha256_text(task_text),
        "extra_sha256": sha256_text(task_extra_text),
    }

    safe_clear_dir(os.path.join(ws_root, "cleanroom_audit", active_profile, task_id))

    active_defects = []
    regression_commands = []
    seen_fingerprints = set()
    final_approved = False
    approved_deliverable_rel = ""
    approved_rev = 0
    audit_trail = []
    escalation_reason = ""

    for rev in range(1, max_revisions + 1):
        if extra_rel and os.path.isfile(os.path.join(ws_root, extra_rel)):
            task_extra_text = extract_active_markdown(
                await call_tool("read_file", Path=os.path.abspath(os.path.join(ws_root, extra_rel)))
            )
            extra_block = build_extra_instructions_block(
                global_extra_text, profile_extra_text, task_extra_text, inline_extra
            )

        deliverable_rel = f"{runs_prefix}/{task_id}/revisions/rev_{rev:03d}/deliverable"
        deliverable_abs = os.path.abspath(os.path.join(ws_root, deliverable_rel))

        # --- STAGE 1: AUTHOR ---
        phase(f"[{active_profile}/{task_id}] Revision {rev} — Stage 1: Author (Phase A + Phase B)")
        author_prompt = (
            f"Profile: `{active_profile}` | Task ID: `{task_id}` | Revision {rev}.\n"
            f"Read `{guidelines_rel}` and `{task_rel}` completely fresh from disk.\n"
            f"Additional instructions / revisions to apply:\n{extra_block}\n\n"
            f"Write the 100% self-contained deliverable inside `{deliverable_rel}/`.\n"
            f"Execute Phase A (5 drafting passes + 3 read-alouds) AND Phase B (5 hostile self-review "
            f"passes + 3 read-alouds), autonomously running EVERY code block, script, and test via "
            f"`run_command`.\n"
            f"{linter_instruction_for(deliverable_rel, task_rel_for_export=task_rel, is_author=True)}"
            f"Active calibration checklist from prior misses:\n{format_lessons('author')}\n"
            f"Accumulated regression commands that MUST still pass: {json.dumps(regression_commands)}\n"
            f"Defects to resolve (empty on rev 1): {json.dumps(active_defects, indent=2)}\n"
            f"Report exact commands executed and observed results in your finish JSON."
        )
        author_res = await agent(
            author_prompt,
            schema=AUTHOR_SCHEMA,
            role=f"{active_profile}:{task_id} Rev {rev} Author",
            type_name="zdp-author",
            workspace="inherit",
            model=review_model,
        )
        log(
            f"[{active_profile}/{task_id}] Author rev {rev} submitted {len(author_res['deliverable_files'])} file(s), "
            f"executed {len(author_res['commands_executed'])} command(s), "
            f"clean={author_res['all_code_verified_clean']}"
        )

        if not author_res["all_code_verified_clean"] or not author_res["commands_executed"]:
            log(f"[{active_profile}/{task_id}] EXECUTION GATE FAILED on Author rev {rev}.")
            active_defects = [
                {
                    "defect_id": f"DEF-R{rev:02d}-T01-001",
                    "category": "execution_failure",
                    "severity": "major",
                    "guideline_clause": "EXECUTION_INVARIANT",
                    "file_path": deliverable_rel,
                    "line_range": "N/A",
                    "quoted_excerpt": "Author submitted without clean verified execution",
                    "repro_command_or_error": "all_code_verified_clean=False or empty commands_executed",
                    "expected_behavior": "All code and profile linter executed cleanly with exit code 0",
                    "required_fix": "Execute all deliverable code, tests, and profile linter via run_command and resolve failures.",
                }
            ]
            continue

        for cmd in author_res.get("regression_commands", []):
            if cmd not in regression_commands:
                regression_commands.append(cmd)

        fp_hash = hashlib.sha256()
        for fname in sorted(author_res["deliverable_files"]):
            fpath = os.path.join(deliverable_abs, fname)
            if os.path.isfile(fpath):
                with open(fpath, "rb") as fh:
                    fp_hash.update(fname.encode("utf-8") + fh.read())
        candidate_fp = fp_hash.hexdigest()
        if candidate_fp in seen_fingerprints:
            escalation_reason = f"Oscillation detected at rev {rev}: deliverable repeated a previously rejected state."
            log(f"[{active_profile}/{task_id}] {escalation_reason}")
            break
        seen_fingerprints.add(candidate_fp)

        # --- STAGES 2–7: SEQUENTIAL REVIEW CHAIN ---
        approved_by = []
        rejected_in_rev = False

        for tier_name, tier_num, agent_type in REVIEW_TIERS:
            phase(f"[{active_profile}/{task_id}] Revision {rev} — Tier {tier_num}: {tier_name}")
            tier_scratch_rel = f"{runs_prefix}/{task_id}/revisions/rev_{rev:03d}/sandboxes/{tier_name}/scratch"
            reviewer_prompt = (
                f"Profile: `{active_profile}` | Task ID: `{task_id}`.\n"
                f"You are reviewing `{deliverable_rel}/` (absolute path: `{deliverable_abs}`) "
                f"strictly against `{guidelines_rel}` and `{task_rel}`.\n"
                f"Additional instructions / revisions in scope:\n{extra_block}\n\n"
                f"DO NOT modify `{deliverable_rel}/`, `{guidelines_rel}`, or `{task_rel}`.\n"
                f"Create and use ONLY your dedicated isolated scratch directory `{tier_scratch_rel}/`.\n"
                f"You MUST independently execute EVERY code block, script, and test via `run_command` "
                f"and complete all 5 audit passes + 3 read-aloud rounds.\n"
                f"{linter_instruction_for(deliverable_rel)}"
                f"Active calibration checklist from prior misses:\n{format_lessons(tier_name)}\n"
                f"Approve ONLY if zero major or minor defects exist. Every defect MUST cite an exact "
                f"clause ID from `{guidelines_rel}` (or `EXECUTION_INVARIANT`), verbatim excerpt, and "
                f"exact repro command/error."
            )
            verdict = await agent(
                reviewer_prompt,
                schema=REVIEWER_SCHEMA,
                role=f"{active_profile}:{task_id} Rev {rev} T{tier_num} {tier_name}",
                type_name=agent_type,
                workspace=review_workspace_mode,
                model=review_model,
            )
            log(
                f"[{active_profile}/{task_id}] T{tier_num} {tier_name}: {verdict['verdict']} "
                f"({len(verdict['commands_executed'])} cmds, {len(verdict['defects'])} defects)"
            )

            if not verdict["commands_executed"]:
                log(f"[{active_profile}/{task_id}] EXECUTION GATE VIOLATION by {tier_name}: zero commands executed.")
                rejected_in_rev = True
                break

            if verdict["verdict"] == "REJECT":
                valid_defs, fps = filter_defects(verdict["defects"], deliverable_abs)
                if fps:
                    c = ensure_card(tier_name)
                    c["false_positives"] += len(fps)
                    c["net_points"] = round(c["net_points"] - 1.5 * len(fps), 2)
                    log(f"[{active_profile}/{task_id}] Anti-FP filter discarded {len(fps)} ungrounded defect(s) from {tier_name}.")

                if not valid_defs:
                    approved_by.append(tier_name)
                    audit_trail.append(f"rev_{rev:03d}:{tier_name}:APPROVE(FP-filtered)")
                    continue

                catcher_card = ensure_card(tier_name)
                catcher_card["valid_rejections"] += len(valid_defs)
                catcher_card["net_points"] = round(catcher_card["net_points"] + 0.5 * len(valid_defs), 2)

                weight = 1.5 if tier_name == "chief_judge" else 1.0
                for missed in ["author", *approved_by]:
                    mc = ensure_card(missed)
                    mc["escaped_defects"] += len(valid_defs)
                    for vd in valid_defs:
                        pen = (2.0 if vd["severity"] == "major" else 1.0) * weight
                        mc["net_points"] = round(mc["net_points"] - pen, 2)
                        postmortems.setdefault(missed, []).append(
                            {
                                "clause": vd["guideline_clause"],
                                "check": f"Verify {vd['guideline_clause']} ({vd['required_fix']})",
                            }
                        )

                audit_trail.append(
                    f"rev_{rev:03d}:{tier_name}:REJECT({[d['defect_id'] for d in valid_defs]})"
                )
                active_defects = valid_defs
                rejected_in_rev = True
                break

            approved_by.append(tier_name)
            audit_trail.append(f"rev_{rev:03d}:{tier_name}:APPROVE")

        if rejected_in_rev:
            continue

        # --- STAGE 8: BLIND CLEAN-ROOM LITMUS AUDIT ---
        phase(f"[{active_profile}/{task_id}] Revision {rev} — Stage 8: Clean-Room Audit")
        neutral_cand_rel = f"cleanroom_audit/{active_profile}/{task_id}/candidate"
        neutral_scratch_rel = f"cleanroom_audit/{active_profile}/{task_id}/scratch"
        neutral_cand_abs = os.path.abspath(os.path.join(ws_root, neutral_cand_rel))
        safe_clear_dir(os.path.join(ws_root, "cleanroom_audit", active_profile, task_id))
        for fname in sorted(author_res["deliverable_files"]):
            src_abs = os.path.abspath(os.path.join(deliverable_abs, fname))
            if os.path.isfile(src_abs):
                file_body = await call_tool("read_file", Path=src_abs)
                await call_tool(
                    "write_file",
                    Path=os.path.abspath(os.path.join(neutral_cand_abs, fname)),
                    Content=file_body,
                    Overwrite=True,
                )

        blind_prompt = (
            f"Independently audit `{neutral_cand_rel}/` (absolute path: `{neutral_cand_abs}`) "
            f"against `{guidelines_rel}` and `{task_rel}`.\n"
            f"Additional instructions in scope:\n{extra_block}\n\n"
            f"Do not modify `{neutral_cand_rel}/`, `{guidelines_rel}`, or `{task_rel}`.\n"
            f"Do not trust any claimed execution outputs inside the deliverable.\n"
            f"Autonomously execute EVERY setup step, code block, script, and test from scratch via "
            f"`run_command` inside a clean `{neutral_scratch_rel}/` directory, and execute 5 structured "
            f"audit passes + 3 read-aloud rounds.\n"
            f"{linter_instruction_for(neutral_cand_rel)}"
            f"Approve ONLY if zero verifiable major or minor defects exist. Reject if ANY verifiable "
            f"defect exists with exact clause citation, verbatim quote, and repro command/error."
        )
        litmus_verdict = await agent(
            blind_prompt,
            schema=REVIEWER_SCHEMA,
            role=f"Clean-Room Auditor ({active_profile}:{task_id})",
            type_name="zdp-litmus-auditor",
            workspace=review_workspace_mode,
            model=review_model,
        )
        log(
            f"[{active_profile}/{task_id}] Clean-Room Audit: {litmus_verdict['verdict']} "
            f"({len(litmus_verdict['commands_executed'])} cmds, {len(litmus_verdict['defects'])} defects)"
        )

        if litmus_verdict["verdict"] == "REJECT":
            valid_defs, _ = filter_defects(litmus_verdict["defects"], deliverable_abs)
            if valid_defs:
                for missed in ["author", *approved_by]:
                    mc = ensure_card(missed)
                    mc["escaped_defects"] += len(valid_defs)
                    for vd in valid_defs:
                        pen = (2.0 if vd["severity"] == "major" else 1.0) * 2.0
                        mc["net_points"] = round(mc["net_points"] - pen, 2)
                        postmortems.setdefault(missed, []).append(
                            {
                                "clause": vd["guideline_clause"],
                                "check": f"Clean-room catch under {vd['guideline_clause']}: {vd['required_fix']}",
                            }
                        )
                audit_trail.append(f"rev_{rev:03d}:litmus_test:REJECT")
                active_defects = valid_defs
                continue

        audit_trail.append(f"rev_{rev:03d}:litmus_test:APPROVE")
        for role_name in ["author", *approved_by, "litmus_test"]:
            rc = ensure_card(role_name)
            rc["clean_end_to_end_approvals"] += 1
            bonus = 2.0 if (role_name == "author" and rev == 1) else 1.0
            rc["net_points"] = round(rc["net_points"] + bonus, 2)

        final_approved = True
        approved_deliverable_rel = deliverable_rel
        approved_rev = rev
        break

    final_delivery_rel = ""
    if final_approved:
        phase(f"[{active_profile}/{task_id}] Stage 9: Output Agent Packaging")
        final_dir_rel = f"{runs_prefix}/{task_id}/final_delivery"
        tracked_dir_rel = f"deliverables/{active_profile}/{task_id}"
        extra_flag = " --require-export-files" if active_profile in ("golden-rubric", "default") else ""
        lint_recheck = f" and `python3 {linter_rel}{extra_flag} {final_dir_rel}/deliverable`" if linter_rel else ""
        out_res = await agent(
            (
                f"Package verified deliverable for `{active_profile}/{task_id}` from `{approved_deliverable_rel}/` into "
                f"`{final_dir_rel}/deliverable/` AND mirror an exact byte-identical copy into the Git-tracked folder "
                f"`{tracked_dir_rel}/deliverable/` WITHOUT altering a single byte of approved code.\n"
                f"Write `{final_dir_rel}/AUDIT_SUMMARY.md` (and copy it to `{tracked_dir_rel}/AUDIT_SUMMARY.md`) "
                f"summarizing revision {approved_rev}, audit trail: {json.dumps(audit_trail)}, and re-run "
                f"tests{lint_recheck} on the packaged copy."
            ),
            schema=OUTPUT_SCHEMA,
            role=f"{active_profile}:{task_id} Output Agent",
            type_name="zdp-output-agent",
            workspace="inherit",
            model=review_model,
        )
        final_delivery_rel = tracked_dir_rel
        log(f"[{active_profile}/{task_id}] APPROVED AND DELIVERED (rev {approved_rev}): {final_dir_rel} (tracked copy: {tracked_dir_rel})")
    else:
        if not escalation_reason:
            escalation_reason = f"Did not reach approval within {max_revisions} revision(s)."
        log(f"[{active_profile}/{task_id}] ESCALATED: {escalation_reason}")

    batch_results.append(
        {
            "profile": active_profile,
            "task_id": task_id,
            "status": "APPROVED_AND_DELIVERED" if final_approved else "ESCALATED",
            "approved_revision": approved_rev if final_approved else None,
            "final_delivery_dir": final_delivery_rel,
            "escalation_reason": escalation_reason,
            "audit_trail": audit_trail,
        }
    )

# Persist updated scorecards, post-mortems, context manifest, and batch summary
await call_tool("write_file", Path=scorecards_path, Content=json.dumps(scorecards, indent=2) + "\n", Overwrite=True)
await call_tool("write_file", Path=postmortems_path, Content=json.dumps(postmortems, indent=2) + "\n", Overwrite=True)

updated_manifest = dict(prev_manifest)
updated_manifest["refreshed_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
if active_profile == "default":
    updated_manifest["guidelines_sha256"] = guidelines_sha
    updated_manifest["tasks"] = task_manifest_snapshot
else:
    prof_map = dict(updated_manifest.get("profiles") or {})
    prof_map[active_profile] = {
        "guidelines_sha256": guidelines_sha,
        "tasks": task_manifest_snapshot,
    }
    updated_manifest["profiles"] = prof_map
await call_tool("write_file", Path=manifest_path, Content=json.dumps(updated_manifest, indent=2) + "\n", Overwrite=True)

summary_lines = [
    f"# Zero-Defect Multi-Task Batch Summary — `{active_profile}`",
    "",
    f"- **Profile:** `{active_profile}`",
    f"- **Guidelines:** `{guidelines_rel}` (`sha256:{guidelines_sha[:12]}`)",
    f"- **Context Auto-Refreshed:** `{force_refresh or guidelines_changed}`",
    f"- **Tasks Processed:** `{len(batch_results)}`",
    "",
    "| Profile | Task ID | Status | Approved Rev | Final Delivery Path | Notes |",
    "| :--- | :--- | :--- | :---: | :--- | :--- |",
]
for row in batch_results:
    rev_str = str(row["approved_revision"]) if row["approved_revision"] else "-"
    note = row["escalation_reason"] or "Passed all 9 stages"
    summary_lines.append(
        f"| `{row['profile']}` | `{row['task_id']}` | **{row['status']}** | {rev_str} | `{row['final_delivery_dir'] or '-'}` | {note} |"
    )

batch_md_path = os.path.abspath(os.path.join(ws_root, runs_prefix, "_batch_summary.md"))
batch_json_path = os.path.abspath(os.path.join(ws_root, runs_prefix, "_batch_summary.json"))
await call_tool("write_file", Path=batch_md_path, Content="\n".join(summary_lines) + "\n", Overwrite=True)
await call_tool("write_file", Path=batch_json_path, Content=json.dumps(batch_results, indent=2) + "\n", Overwrite=True)
log(f"Batch complete -> {runs_prefix}/_batch_summary.md ({len(batch_results)} task(s)).")
