# Antigravity Dynamic Workflow: 9-Stage Zero-Defect Adversarial Pipeline
#
# Launch directly inside Google Antigravity App or CLI (zero API key, zero SDK):
#   /run-workflow Run workflows/zero_defect_workflow.py
#
# Optional runtime arguments via args:
#   guidelines_path (default: "inputs/GUIDELINES.md")
#   task_path       (default: "inputs/TASK.md")
#   max_revisions   (default: 6)
#   workspace_mode  (default: "inherit" — shares gitignored runs/ deliverables while isolating each tier in a fresh subagent + dedicated scratch dir; pass "branch" for isolated git clones)
#   review_model    (default: "inherit" — uses your active Antigravity conversation model)

import hashlib
import json
import os
import re

phase("Initialize Pipeline & Canonical Inputs")

ws_root = os.path.abspath(args.get("workspace_root", os.getcwd()))
guidelines_rel = args.get("guidelines_path", "inputs/GUIDELINES.md")
task_rel = args.get("task_path", "inputs/TASK.md")
max_revisions = int(args.get("max_revisions", 6))
review_workspace_mode = args.get("workspace_mode", "inherit")
review_model = args.get("review_model", "inherit")
run_label = args.get("run_id", "workflow-run")

guidelines_abs = os.path.abspath(os.path.join(ws_root, guidelines_rel))
task_abs = os.path.abspath(os.path.join(ws_root, task_rel))

guidelines_text = await call_tool("read_file", Path=guidelines_abs)
task_text = await call_tool("read_file", Path=task_abs)

valid_clauses = set(re.findall(r"\b(G-\d+\.\d+)\b", guidelines_text))
valid_clauses.add("EXECUTION_INVARIANT")

log(f"Loaded canonical guidelines ({len(valid_clauses)} clauses) and task from {ws_root}")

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


def load_json_or_default(abs_path, default_val):
    try:
        raw = None
        if os.path.exists(abs_path):
            with open(abs_path, "r", encoding="utf-8") as fh:
                raw = fh.read()
        return json.loads(raw) if raw else default_val
    except Exception:
        return default_val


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


scorecards_path = os.path.abspath(os.path.join(ws_root, "state", "workflow_scorecards.json"))
postmortems_path = os.path.abspath(os.path.join(ws_root, "state", "workflow_postmortems.json"))
scorecards = load_json_or_default(scorecards_path, {})
postmortems = load_json_or_default(postmortems_path, {})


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


active_defects = []
regression_commands = []
seen_fingerprints = set()
final_approved = False
approved_deliverable_rel = ""
approved_rev = 0
audit_trail = []

for rev in range(1, max_revisions + 1):
    deliverable_rel = f"runs/{run_label}/revisions/rev_{rev:03d}/deliverable"
    deliverable_abs = os.path.abspath(os.path.join(ws_root, deliverable_rel))

    # --- STAGE 1: AUTHOR ---
    phase(f"Revision {rev} — Stage 1: Author (Phase A + Phase B)")
    author_prompt = (
        f"Revision {rev}.\n"
        f"Read `{guidelines_rel}` and `{task_rel}` completely.\n"
        f"Write the 100% self-contained deliverable inside `{deliverable_rel}/`.\n"
        f"Execute Phase A (5 drafting passes + 3 read-alouds) AND Phase B (5 hostile self-review "
        f"passes + 3 read-alouds), autonomously running EVERY code block, script, and test via "
        f"`run_command`.\n"
        f"Whenever `rubric.json` or `grounding.json` is part of the deliverable, you MUST also run "
        f"`python3 scripts/lint_csat_deliverable.py {deliverable_rel}` via `run_command` and achieve "
        f"exit code 0 (`\"passed\": true`).\n"
        f"Active calibration checklist from prior misses:\n{format_lessons('author')}\n"
        f"Accumulated regression commands that MUST still pass: {json.dumps(regression_commands)}\n"
        f"Defects to resolve (empty on rev 1): {json.dumps(active_defects, indent=2)}\n"
        f"Report exact commands executed and observed results in your finish JSON."
    )
    author_res = await agent(
        author_prompt,
        schema=AUTHOR_SCHEMA,
        role=f"Rev {rev} Author",
        type_name="zdp-author",
        workspace="inherit",
        model=review_model,
    )
    log(
        f"Author rev {rev} submitted {len(author_res['deliverable_files'])} file(s), "
        f"executed {len(author_res['commands_executed'])} command(s), "
        f"clean={author_res['all_code_verified_clean']}"
    )

    if not author_res["all_code_verified_clean"] or not author_res["commands_executed"]:
        log(f"EXECUTION GATE FAILED on Author rev {rev}: unverified or zero commands run.")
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
                "expected_behavior": "All code executed cleanly with exit code 0",
                "required_fix": "Execute all deliverable code and tests via run_command and resolve failures.",
            }
        ]
        continue

    for cmd in author_res.get("regression_commands", []):
        if cmd not in regression_commands:
            regression_commands.append(cmd)

    # Anti-oscillation fingerprint over deliverable files
    fp_hash = hashlib.sha256()
    for fname in sorted(author_res["deliverable_files"]):
        fpath = os.path.join(deliverable_abs, fname)
        if os.path.isfile(fpath):
            with open(fpath, "rb") as fh:
                fp_hash.update(fname.encode("utf-8") + fh.read())
    candidate_fp = fp_hash.hexdigest()
    if candidate_fp in seen_fingerprints:
        log(f"OSCILLATION DETECTED at rev {rev}: candidate matches previously rejected revision. Halting for human escalation.")
        break
    seen_fingerprints.add(candidate_fp)

    # --- STAGES 2–7: SEQUENTIAL REVIEW CHAIN ---
    approved_by = []
    rejected_in_rev = False

    for tier_name, tier_num, agent_type in REVIEW_TIERS:
        phase(f"Revision {rev} — Tier {tier_num}: {tier_name}")
        tier_scratch_rel = f"runs/{run_label}/revisions/rev_{rev:03d}/sandboxes/{tier_name}/scratch"
        reviewer_prompt = (
            f"You are reviewing `{deliverable_rel}/` (absolute path: `{deliverable_abs}`) "
            f"strictly against `{guidelines_rel}` and `{task_rel}`.\n"
            f"DO NOT modify `{deliverable_rel}/`, `{guidelines_rel}`, or `{task_rel}`.\n"
            f"Create and use ONLY your dedicated isolated scratch directory `{tier_scratch_rel}/` "
            f"for copying/running code and temporary verification harnesses.\n"
            f"You MUST independently execute EVERY code block, script, and test via `run_command` "
            f"and complete all 5 audit passes + 3 read-aloud rounds.\n"
            f"Whenever `rubric.json` or `grounding.json` is present, you MUST also run "
            f"`python3 scripts/lint_csat_deliverable.py {deliverable_rel}` via `run_command` "
            f"and reject if exit code != 0.\n"
            f"Active calibration checklist from prior misses:\n{format_lessons(tier_name)}\n"
            f"Approve ONLY if zero major or minor defects exist. Every defect MUST cite an exact "
            f"clause ID from `{guidelines_rel}` (or `EXECUTION_INVARIANT`), verbatim excerpt, and "
            f"exact repro command/error."
        )
        verdict = await agent(
            reviewer_prompt,
            schema=REVIEWER_SCHEMA,
            role=f"Rev {rev} T{tier_num} {tier_name}",
            type_name=agent_type,
            workspace=review_workspace_mode,
            model=review_model,
        )
        log(
            f"T{tier_num} {tier_name}: {verdict['verdict']} "
            f"({len(verdict['commands_executed'])} cmds, {len(verdict['defects'])} defects)"
        )

        if not verdict["commands_executed"]:
            log(f"EXECUTION GATE VIOLATION by {tier_name}: zero commands executed.")
            rejected_in_rev = True
            break

        if verdict["verdict"] == "REJECT":
            valid_defs, fps = filter_defects(verdict["defects"], deliverable_abs)
            if fps:
                c = ensure_card(tier_name)
                c["false_positives"] += len(fps)
                c["net_points"] = round(c["net_points"] - 1.5 * len(fps), 2)
                log(f"Anti-FP filter discarded {len(fps)} ungrounded defect(s) from {tier_name}.")

            if not valid_defs:
                approved_by.append(tier_name)
                audit_trail.append(f"rev_{rev:03d}:{tier_name}:APPROVE(FP-filtered)")
                continue

            # Valid rejection -> penalize missed tiers & Author, inject blind-spot lessons, bounce to Author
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
    # Stage into a neutral, unnumbered directory so even the file path reveals zero revision history.
    phase(f"Revision {rev} — Stage 8: Clean-Room Audit")
    neutral_cand_rel = "cleanroom_audit/candidate"
    neutral_scratch_rel = "cleanroom_audit/scratch"
    neutral_cand_abs = os.path.abspath(os.path.join(ws_root, neutral_cand_rel))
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
        f"Do not modify `{neutral_cand_rel}/`, `{guidelines_rel}`, or `{task_rel}`.\n"
        f"Do not trust any claimed execution outputs inside the deliverable.\n"
        f"Autonomously execute EVERY setup step, code block, script, and test from scratch via "
        f"`run_command` inside a clean `{neutral_scratch_rel}/` directory, and execute 5 structured "
        f"audit passes + 3 read-aloud rounds.\n"
        f"Whenever `rubric.json` or `grounding.json` is present, also run "
        f"`python3 scripts/lint_csat_deliverable.py {neutral_cand_rel}` via `run_command`.\n"
        f"Approve ONLY if zero verifiable major or minor defects exist. Reject if ANY verifiable "
        f"defect exists with exact clause citation, verbatim quote, and repro command/error."
    )
    litmus_verdict = await agent(
        blind_prompt,
        schema=REVIEWER_SCHEMA,
        role=f"Clean-Room Auditor ({run_label})",
        type_name="zdp-litmus-auditor",
        workspace=review_workspace_mode,
        model=review_model,
    )
    log(
        f"Clean-Room Audit: {litmus_verdict['verdict']} "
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

# Persist updated scorecards and post-mortems
await call_tool(
    "write_file",
    Path=scorecards_path,
    Content=json.dumps(scorecards, indent=2) + "\n",
    Overwrite=True,
)
await call_tool(
    "write_file",
    Path=postmortems_path,
    Content=json.dumps(postmortems, indent=2) + "\n",
    Overwrite=True,
)

if final_approved:
    phase("Stage 9: Output Agent Packaging")
    final_dir_rel = f"runs/{run_label}/final_delivery"
    out_res = await agent(
        (
            f"Package verified deliverable from `{approved_deliverable_rel}/` into "
            f"`{final_dir_rel}/deliverable/` WITHOUT altering a single byte of approved code.\n"
            f"Write `{final_dir_rel}/AUDIT_SUMMARY.md` summarizing revision {approved_rev}, "
            f"audit trail: {json.dumps(audit_trail)}, and re-run tests (plus "
            f"`python3 scripts/lint_csat_deliverable.py {final_dir_rel}/deliverable` if "
            f"`rubric.json` or `grounding.json` is present) on the packaged copy."
        ),
        schema=OUTPUT_SCHEMA,
        role="Output Agent",
        type_name="zdp-output-agent",
        workspace="inherit",
        model=review_model,
    )
    log(f"APPROVED AND DELIVERED (rev {approved_rev}): {out_res['final_delivery_dir']}")
    log(f"Audit summary: {out_res['audit_summary_path']}")
    log(
        "Tip for ultra-strict OS/env clean-room verification (App-only): open a brand-new "
        "empty Antigravity conversation outside this repo and audit the final deliverable with "
        "`prompts/litmus_blind.md`."
    )
else:
    log(f"ESCALATED: Pipeline did not achieve Litmus approval within {max_revisions} revision(s).")
    log(f"Audit trail: {json.dumps(audit_trail)}")
