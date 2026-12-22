# Antigravity Dynamic Workflow: Autonomous CSAT Repo Scout, Multi-Trial Stumping,
# Auto-Hardening & 9-Stage Zero-Defect Pipeline (`Run 0`)
#
# Launch inside Antigravity App:
#   /run-workflow Run 0 CSAT161
#   /run-workflow Run 0 CSAT161 repos="vllm-project/tpu-inference,jax-ml/jax" runs=5
#   /run-workflow Run 0 CSAT161 category="Kernel optimization" subcategory="Attention"
#   /run-workflow Run 0 CSAT161 manual   (draft + scout only, or grade pasted AI_STUDIO_TRIALS.md)
#
# Optional runtime arguments via args:
#   task_id            (default: auto-generated e.g. "CSAT_AUTO_YYYYMMDD_HHMMSS"; also accepts task_ids)
#   profile            (default: "csat-authoring")
#   category           (default: "" — scout selects best high-stumping TPU v6+/v7x category)
#   subcategory        (default: "")
#   has_code           (default: "auto" — "yes", "no", or "auto")
#   repos              (default: "" — comma-separated extra nominated repos/issues combined with NOMINATED_REPOS.md)
#   auto_probe         (default: true — false pauses for manual AI Studio runs unless AI_STUDIO_TRIALS.md has pasted trials)
#   probe_mode         (default: "antigravity" — uses tool-less zdp-baseline-probe; or "gemini_api" with GEMINI_API_KEY)
#   probe_runs         (default: 3 — clamped to 1..10 independent trials per prompt version)
#   probe_model        (default: "inherit" for antigravity probe, or "gemini-2.5-flash" for gemini_api)
#   max_harden_rounds  (default: 3 — max scout/hardening iterations if all trials solve the prompt)
#   run_full_pipeline  (default: true — once stumped, automatically runs all 9 zero-defect review stages)
#   max_revisions      (default: 6 — max Author->Review cycles inside the 9-stage pipeline)
#   review_model       (default: "inherit")
#   workspace_mode     (default: "inherit")
#   extra_instructions (default: "")
#   refresh_context    (default: false)

import datetime
import hashlib
import json
import os
import re
import shlex
import shutil

phase("Initialize Run 0 — CSAT Repo Scout, Multi-Trial Stumping & Auto-Hardening")

ws_root = os.path.abspath(args.get("workspace_root", os.getcwd()))
active_profile = str(args.get("profile", "csat-authoring") or "csat-authoring").strip()
raw_task_id = str(args.get("task_id", "") or args.get("task_ids", "") or "").strip()
if "," in raw_task_id:
    raw_task_id = raw_task_id.split(",")[0].strip()
if not raw_task_id:
    ts_stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
    raw_task_id = f"CSAT_AUTO_{ts_stamp}"
task_id = raw_task_id

category_pref = str(args.get("category", "") or "").strip()
subcategory_pref = str(args.get("subcategory", "") or "").strip()
has_code_pref = str(args.get("has_code", "auto") or "auto").strip().lower()
inline_repos = str(args.get("repos", "") or "").strip()
auto_probe = str(args.get("auto_probe", True)).lower() in ("true", "1", "yes")
probe_mode = str(args.get("probe_mode", "antigravity") or "antigravity").strip().lower()
probe_runs = max(1, min(10, int(args.get("probe_runs", 3))))
probe_model_arg = str(args.get("probe_model", "") or "").strip()
probe_model = probe_model_arg or ("gemini-2.5-flash" if probe_mode == "gemini_api" else "inherit")
max_harden_rounds = max(1, min(6, int(args.get("max_harden_rounds", 3))))
run_full_pipeline = str(args.get("run_full_pipeline", True)).lower() in ("true", "1", "yes")
max_revisions = int(args.get("max_revisions", 6))
review_model = str(args.get("review_model", "inherit") or "inherit").strip()
review_workspace_mode = str(args.get("workspace_mode", "inherit") or "inherit").strip()
inline_extra = str(args.get("extra_instructions", "") or "").strip()
force_refresh = str(args.get("refresh_context", False)).lower() in ("true", "1", "yes")

guidelines_rel = f"profiles/{active_profile}/GUIDELINES.md"
nominated_rel = f"profiles/{active_profile}/NOMINATED_REPOS.md"
profile_extra_rel = f"profiles/{active_profile}/EXTRA_INSTRUCTIONS.md"
linter_rel = f"profiles/{active_profile}/lint.py"
task_dir_rel = f"profiles/{active_profile}/tasks/{task_id}"
task_rel = f"{task_dir_rel}/TASK.md"
trials_rel = f"{task_dir_rel}/AI_STUDIO_TRIALS.md"
task_extra_rel = f"{task_dir_rel}/EXTRA_INSTRUCTIONS.md"
runs_prefix = f"runs/{active_profile}"
scout_root_rel = f"{runs_prefix}/{task_id}/scout"
tracked_dir_rel = f"deliverables/{active_profile}/{task_id}"

guidelines_abs = os.path.abspath(os.path.join(ws_root, guidelines_rel))
task_abs = os.path.abspath(os.path.join(ws_root, task_rel))
trials_abs = os.path.abspath(os.path.join(ws_root, trials_rel))
scout_root_abs = os.path.abspath(os.path.join(ws_root, scout_root_rel))
scorecards_path = os.path.abspath(os.path.join(ws_root, "state", f"workflow_scorecards_{active_profile}.json"))
postmortems_path = os.path.abspath(os.path.join(ws_root, "state", f"workflow_postmortems_{active_profile}.json"))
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


def normalize_ws(text):
    return " ".join(text.split())


# Ensure task folder exists safely via manage_tasks.py
if not os.path.isfile(task_abs):
    create_cmd = " ".join(
        shlex.quote(p) for p in ["python3", "scripts/manage_tasks.py", "--profile", active_profile, "new", task_id]
    )
    await call_tool("run_command", CommandLine=create_cmd, Cwd=ws_root)
    log(f"[{active_profile}/{task_id}] Scaffolded new task folder at {task_dir_rel}/")

# Read canonical guidelines & extra instructions fresh
guidelines_text = await call_tool("read_file", Path=guidelines_abs)
guidelines_sha = sha256_text(guidelines_text)
valid_clauses = set(re.findall(r"\b(G-\d+\.\d+)\b", guidelines_text))
valid_clauses.add("EXECUTION_INVARIANT")
valid_clauses.add("NO_AI_SLOP")

global_extra_abs = os.path.abspath(os.path.join(ws_root, "inputs", "EXTRA_INSTRUCTIONS.md"))
profile_extra_abs = os.path.abspath(os.path.join(ws_root, profile_extra_rel))
task_extra_abs = os.path.abspath(os.path.join(ws_root, task_extra_rel))

global_extra_text = extract_active_markdown(await call_tool("read_file", Path=global_extra_abs)) if os.path.isfile(global_extra_abs) else ""
profile_extra_text = extract_active_markdown(await call_tool("read_file", Path=profile_extra_abs)) if os.path.isfile(profile_extra_abs) else ""
task_extra_text = extract_active_markdown(await call_tool("read_file", Path=task_extra_abs)) if os.path.isfile(task_extra_abs) else ""

extra_sections = []
if global_extra_text:
    extra_sections.append(f"### Global Extra Instructions\n{global_extra_text}")
if profile_extra_text:
    extra_sections.append(f"### Profile Extra Instructions\n{profile_extra_text}")
if task_extra_text:
    extra_sections.append(f"### Task-Specific Extra Instructions\n{task_extra_text}")
if inline_extra:
    extra_sections.append(f"### Run-Time Inline Instructions\n{inline_extra}")
extra_block = "\n\n".join(extra_sections) if extra_sections else "None."

# Clear ephemeral cleanroom + hook audit ledger
safe_clear_dir(os.path.join(ws_root, "cleanroom_audit", active_profile, task_id))
safe_remove_file(os.path.join(ws_root, ".zdp_hook_audit.jsonl"))

# Resolve combined nominated repos + built-in catalog via probe_baseline.py
nominated_json_rel = f"{scout_root_rel}/nominated_targets.json"
nominated_json_abs = os.path.abspath(os.path.join(ws_root, nominated_json_rel))
nom_cmd_parts = [
    "python3",
    "scripts/probe_baseline.py",
    "nominated-repos",
    "--file",
    nominated_rel,
    "--out",
    nominated_json_rel,
]
if inline_repos:
    nom_cmd_parts.extend(["--inline", inline_repos])
await call_tool("run_command", CommandLine=" ".join(shlex.quote(p) for p in nom_cmd_parts), Cwd=ws_root)
nominated_data = load_json_or_default(nominated_json_abs, {"count": 0, "targets": []})
nominated_targets = nominated_data.get("targets", [])

# Check whether user already authored TASK.md and pasted trials into AI_STUDIO_TRIALS.md
initial_trials_json_rel = f"{scout_root_rel}/initial_pasted_trials.json"
initial_trials_json_abs = os.path.abspath(os.path.join(ws_root, initial_trials_json_rel))
initial_ready_json_rel = f"{scout_root_rel}/initial_task_ready.json"
initial_ready_json_abs = os.path.abspath(os.path.join(ws_root, initial_ready_json_rel))

if os.path.isfile(trials_abs):
    pt_cmd = " ".join(
        shlex.quote(p)
        for p in ["python3", "scripts/probe_baseline.py", "parse-trials", trials_rel, "--out", initial_trials_json_rel]
    )
    await call_tool("run_command", CommandLine=pt_cmd, Cwd=ws_root)
ck_cmd = " ".join(
    shlex.quote(p)
    for p in ["python3", "scripts/probe_baseline.py", "check-task-ready", task_rel, "--out", initial_ready_json_rel]
)
await call_tool("run_command", CommandLine=ck_cmd, Cwd=ws_root)

pasted_trials = load_json_or_default(initial_trials_json_abs, {"trials": []}).get("trials", [])
task_already_ready = bool(load_json_or_default(initial_ready_json_abs, {}).get("has_real_content", False))

log(
    f"[{active_profile}/{task_id}] Run 0 initialized | auto_probe={auto_probe} | probe_mode={probe_mode} | "
    f"probe_runs={probe_runs} | max_harden_rounds={max_harden_rounds} | "
    f"nominated_targets={len(nominated_targets)} | pasted_trials={len(pasted_trials)} | "
    f"task_already_ready={task_already_ready}"
)

# --- JSON SCHEMAS ---
SCOUT_SCHEMA = {
    "type": "object",
    "properties": {
        "round": {"type": "integer"},
        "task_id": {"type": "string"},
        "category": {"type": "string"},
        "subcategory": {"type": "string"},
        "difficulty": {"type": "string", "enum": ["Easy", "Moderate", "Hard"]},
        "has_code": {"type": "string", "enum": ["Yes", "No"]},
        "shape": {"type": "string", "enum": ["A", "B", "C1", "C2"]},
        "source_urls": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "prompt_text": {"type": "string"},
        "expected_results": {"type": "string"},
        "notes": {"type": "string"},
        "draft_task_md_path": {"type": "string"},
        "scout_report_path": {"type": "string"},
        "repro_py_path": {"type": "string"},
        "commands_executed": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "verification_summary": {"type": "string"},
    },
    "required": [
        "round",
        "task_id",
        "category",
        "subcategory",
        "difficulty",
        "has_code",
        "shape",
        "source_urls",
        "prompt_text",
        "expected_results",
        "notes",
        "draft_task_md_path",
        "scout_report_path",
        "repro_py_path",
        "commands_executed",
        "verification_summary",
    ],
}

PROBE_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
    },
    "required": ["answer"],
}

TRIAL_GRADE_SCHEMA = {
    "type": "object",
    "properties": {
        "trial_num": {"type": "integer"},
        "verdict": {"type": "string", "enum": ["STUMPED", "PARTIALLY_SOLVED", "SOLVED"]},
        "key_errors": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"},
    },
    "required": ["trial_num", "verdict", "key_errors", "summary"],
}

GRADER_SCHEMA = {
    "type": "object",
    "properties": {
        "round": {"type": "integer"},
        "any_stumped": {"type": "boolean"},
        "trials_graded": {"type": "array", "items": TRIAL_GRADE_SCHEMA, "minItems": 1},
        "winning_trial_num": {"type": "integer"},
        "winning_model_result": {"type": "string", "enum": ["Stumped", "Partially Solved", "Solved"]},
        "verified_failure_note": {"type": "string"},
        "hardening_diagnosis": {"type": "string"},
        "updated_task_md_path": {"type": "string"},
        "commands_executed": {"type": "array", "items": {"type": "string"}, "minItems": 1},
    },
    "required": [
        "round",
        "any_stumped",
        "trials_graded",
        "winning_trial_num",
        "winning_model_result",
        "verified_failure_note",
        "hardening_diagnosis",
        "updated_task_md_path",
        "commands_executed",
    ],
}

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

REVIEW_TIERS = [
    ("peer_reviewer", 2, "zdp-peer-reviewer"),
    ("lead_reviewer", 3, "zdp-lead-reviewer"),
    ("head_reviewer", 4, "zdp-head-reviewer"),
    ("supervisor_reviewer", 5, "zdp-supervisor-reviewer"),
    ("superintendent", 6, "zdp-superintendent"),
    ("chief_judge", 7, "zdp-chief-judge"),
]

# --- STAGE 0: REPO SCOUT -> MULTI-TRIAL PROBE -> STUMP GRADER -> AUTO-HARDENING LOOP ---
stumped_locked = False
paused_for_manual_ai_studio = False
last_hardening_diagnosis = ""
last_scout_report_rel = ""
last_repro_py_rel = ""
last_prompt_text = ""
round_history = []
winning_grade_summary = None

for round_idx in range(1, max_harden_rounds + 1):
    round_dir_rel = f"{scout_root_rel}/round_{round_idx:02d}"
    round_dir_abs = os.path.abspath(os.path.join(ws_root, round_dir_rel))
    draft_task_rel = f"{round_dir_rel}/TASK_DRAFT.md"
    scout_report_rel = f"{round_dir_rel}/SCOUT_REPORT.md"
    repro_rel = f"{round_dir_rel}/repro.py"
    prompt_txt_rel = f"{round_dir_rel}/prompt.txt"
    trials_json_rel = f"{round_dir_rel}/trials.json"
    trials_md_draft_rel = f"{round_dir_rel}/AI_STUDIO_TRIALS_DRAFT.md"
    grader_scratch_rel = f"{round_dir_rel}/scratch_grader"
    stumped_task_rel = f"{grader_scratch_rel}/TASK_STUMPED.md"

    use_existing_pasted_trials = bool(round_idx == 1 and pasted_trials and task_already_ready)

    if use_existing_pasted_trials:
        phase(f"[{active_profile}/{task_id}] Round {round_idx} — Found {len(pasted_trials)} Pasted AI Studio Trial(s); Grading Directly")
        active_trials = pasted_trials
        await call_tool(
            "write_file",
            Path=os.path.abspath(os.path.join(ws_root, trials_json_rel)),
            Content=json.dumps({"trials_count": len(active_trials), "trials": active_trials}, indent=2) + "\n",
            Overwrite=True,
        )
        log(f"[{active_profile}/{task_id}] Using {len(active_trials)} pre-pasted trial(s) from {trials_rel}.")
    else:
        mode_label = "Initial Repo Scouting & Prompt Drafting" if round_idx == 1 else f"Auto-Hardening Round {round_idx}"
        phase(f"[{active_profile}/{task_id}] Round {round_idx} — {mode_label}")
        cat_hint = category_pref or "Select the highest-leverage TPU v6e/TPU7x CSAT category"
        subcat_hint = subcategory_pref or "Select an exact official subcategory from GUIDELINES.md"
        code_hint = (
            "YES (must include clean standalone repro.py)"
            if has_code_pref in ("yes", "true", "1")
            else ("NO (pure reasoning Q&A without code)" if has_code_pref in ("no", "false", "0") else "Choose Yes or No based on the vulnerability")
        )
        harden_context = (
            f"PREVIOUS DRAFT WAS SOLVED BY ALL BASELINE TRIALS.\n"
            f"Hardening diagnosis from zdp-stump-grader:\n{last_hardening_diagnosis}\n\n"
            f"Previous prompt that was solved:\n{last_prompt_text}\n\n"
            f"You MUST harden the prompt (remove accidental hints, add realistic Shape B false-premise traps or "
            f"multi-constraint TPU v6e/TPU7x interactions, or pivot to a deeper unfixed bug in the nominated/curated repos) "
            f"while staying 100% factually and mathematically grounded!"
            if round_idx > 1
            else "Initial scouting round: inspect user-nominated repos FIRST, supplemented by curated TPU repos."
        )
        scout_prompt = (
            f"Task ID: `{task_id}` | Round: {round_idx} of {max_harden_rounds}.\n"
            f"Read `{guidelines_rel}` and `profiles/{active_profile}/TASK_TEMPLATE.md` fresh from disk.\n"
            f"Additional instructions in scope:\n{extra_block}\n\n"
            f"Prioritized Nominated Repos & Targets (inspect `inline` and `custom_nominated` FIRST, then `priority_catalog`):\n"
            f"{json.dumps(nominated_targets, indent=2)}\n\n"
            f"Target preferences:\n"
            f"- Category: {cat_hint}\n"
            f"- Subcategory: {subcat_hint}\n"
            f"- Has code: {code_hint}\n\n"
            f"Scouting / Hardening Context:\n{harden_context}\n\n"
            f"REQUIRED OUTPUTS (write ONLY inside `{round_dir_rel}/`, NEVER touch `profiles/` directly):\n"
            f"1. `{scout_report_rel}` — Repos/issues inspected, why this vulnerability stumps frontier models, pinned commit/tag URLs with `#L...` line anchors, and verification notes.\n"
            f"2. `{draft_task_rel}` — Complete populated CSAT `TASK.md` following `TASK_TEMPLATE.md` (UID, Category, Subcategory, Difficulty, Has code, Shape, Target Hardware v6e/TPU7x, pinned Source URL(s), verbatim plain-text Prompt, Expected Results with Solved/Partially Solved/Stumped boundaries, and Notes).\n"
            f"3. `{prompt_txt_rel}` — ONLY the raw plain-text engineer prompt verbatim (zero wrappers, zero metadata headers — ready to paste into AI Studio).\n"
            f"4. `{repro_rel}` (whenever `Has code: Yes` or reproducing code/math) — Clean standalone script (3-section `# Imports` / `# Initialization` / `# Computation` for Kernel optimization), verified with `python3 -m py_compile` (and execution if deps exist) via `run_command`.\n"
            f"NEVER cite unpinned `/blob/main/` URLs, NEVER use `v7e` or deprecated `torch_xla`/`xm.*`, and NEVER fabricate URLs or line numbers."
        )
        scout_res = await agent(
            scout_prompt,
            schema=SCOUT_SCHEMA,
            role=f"{task_id} R{round_idx} CSAT Repo Scout",
            type_name="zdp-repo-scout",
            workspace="inherit",
            model=review_model,
        )
        last_scout_report_rel = scout_res["scout_report_path"] or scout_report_rel
        last_repro_py_rel = scout_res["repro_py_path"] or ""
        last_prompt_text = scout_res["prompt_text"]

        # Ensure prompt.txt exists on disk for deterministic probing
        await call_tool(
            "write_file",
            Path=os.path.abspath(os.path.join(ws_root, prompt_txt_rel)),
            Content=last_prompt_text.strip() + "\n",
            Overwrite=True,
        )

        # Safely sync draft TASK.md into profiles/csat-authoring/tasks/<task_id>/TASK.md
        sync_draft_cmd = " ".join(
            shlex.quote(p)
            for p in [
                "python3",
                "scripts/probe_baseline.py",
                "sync-task",
                "--task-id",
                task_id,
                "--profile",
                active_profile,
                "--task-file",
                scout_res["draft_task_md_path"] or draft_task_rel,
            ]
        )
        await call_tool("run_command", CommandLine=sync_draft_cmd, Cwd=ws_root)
        log(
            f"[{active_profile}/{task_id}] Scout R{round_idx}: {scout_res['category']} / {scout_res['subcategory']} "
            f"({scout_res['difficulty']}, Shape {scout_res['shape']}, Has code={scout_res['has_code']})"
        )

        # If manual mode (auto_probe=False), prepare empty AI_STUDIO_TRIALS.md and pause cleanly
        if not auto_probe:
            empty_trials_json_rel = f"{round_dir_rel}/empty_trials.json"
            await call_tool(
                "write_file",
                Path=os.path.abspath(os.path.join(ws_root, empty_trials_json_rel)),
                Content=json.dumps({"trials": []}, indent=2) + "\n",
                Overwrite=True,
            )
            wt_cmd = " ".join(
                shlex.quote(p)
                for p in [
                    "python3",
                    "scripts/probe_baseline.py",
                    "write-trials",
                    "--trials-file",
                    trials_md_draft_rel,
                    "--task-id",
                    task_id,
                    "--input-json",
                    empty_trials_json_rel,
                    "--prompt-version",
                    str(round_idx),
                ]
            )
            await call_tool("run_command", CommandLine=wt_cmd, Cwd=ws_root)
            sync_tr_cmd = " ".join(
                shlex.quote(p)
                for p in [
                    "python3",
                    "scripts/probe_baseline.py",
                    "sync-task",
                    "--task-id",
                    task_id,
                    "--profile",
                    active_profile,
                    "--trials-file",
                    trials_md_draft_rel,
                ]
            )
            await call_tool("run_command", CommandLine=sync_tr_cmd, Cwd=ws_root)

            # Copy scout draft into tracked deliverables/<profile>/<task_id>/scout_draft/ for easy access
            if os.path.isfile(os.path.join(ws_root, last_scout_report_rel)):
                sr_body = await call_tool("read_file", Path=os.path.abspath(os.path.join(ws_root, last_scout_report_rel)))
                await call_tool(
                    "write_file",
                    Path=os.path.abspath(os.path.join(ws_root, tracked_dir_rel, "scout_draft", "SCOUT_REPORT.md")),
                    Content=sr_body,
                    Overwrite=True,
                )
            await call_tool(
                "write_file",
                Path=os.path.abspath(os.path.join(ws_root, tracked_dir_rel, "scout_draft", "PROMPT_FOR_AI_STUDIO.txt")),
                Content=last_prompt_text.strip() + "\n",
                Overwrite=True,
            )
            if last_repro_py_rel and os.path.isfile(os.path.join(ws_root, last_repro_py_rel)):
                rep_body = await call_tool("read_file", Path=os.path.abspath(os.path.join(ws_root, last_repro_py_rel)))
                await call_tool(
                    "write_file",
                    Path=os.path.abspath(os.path.join(ws_root, tracked_dir_rel, "scout_draft", "repro.py")),
                    Content=rep_body,
                    Overwrite=True,
                )
            paused_for_manual_ai_studio = True
            log(
                f"[{active_profile}/{task_id}] MANUAL MODE PAUSED (v{round_idx}): Copy prompt from "
                f"`{tracked_dir_rel}/scout_draft/PROMPT_FOR_AI_STUDIO.txt`, run 2-10 fresh trials in AI Studio "
                f"(tools OFF, grounding OFF), paste them into `{trials_rel}`, and re-run `Run 0 {task_id}`!"
            )
            break

        # Run automated multi-trial baseline probes (1..10 independent fresh runs)
        phase(f"[{active_profile}/{task_id}] Round {round_idx} — Running {probe_runs} Isolated Baseline Probe(s) ({probe_mode})")
        active_trials = []
        if probe_mode == "gemini_api":
            ap_cmd = " ".join(
                shlex.quote(p)
                for p in [
                    "python3",
                    "scripts/probe_baseline.py",
                    "api-probe",
                    "--prompt-file",
                    prompt_txt_rel,
                    "--runs",
                    str(probe_runs),
                    "--model",
                    probe_model,
                    "--out",
                    trials_json_rel,
                ]
            )
            await call_tool("run_command", CommandLine=ap_cmd, Cwd=ws_root)
            active_trials = load_json_or_default(
                os.path.abspath(os.path.join(ws_root, trials_json_rel)), {"trials": []}
            ).get("trials", [])
        else:
            for t_idx in range(1, probe_runs + 1):
                probe_res = await agent(
                    last_prompt_text,
                    schema=PROBE_SCHEMA,
                    role=f"{task_id} R{round_idx} Baseline Probe Trial {t_idx}",
                    type_name="zdp-baseline-probe",
                    workspace="inherit",
                    model=probe_model,
                )
                active_trials.append(
                    {
                        "trial_num": t_idx,
                        "model": f"antigravity-baseline-probe ({probe_model})",
                        "source": "antigravity_toolless_probe",
                        "ai_studio_link": "",
                        "model_output": probe_res["answer"],
                    }
                )
            await call_tool(
                "write_file",
                Path=os.path.abspath(os.path.join(ws_root, trials_json_rel)),
                Content=json.dumps({"trials_count": len(active_trials), "trials": active_trials}, indent=2) + "\n",
                Overwrite=True,
            )

        # Render & sync trials to AI_STUDIO_TRIALS.md so the user can inspect every trial
        wt_cmd = " ".join(
            shlex.quote(p)
            for p in [
                "python3",
                "scripts/probe_baseline.py",
                "write-trials",
                "--trials-file",
                trials_md_draft_rel,
                "--task-id",
                task_id,
                "--input-json",
                trials_json_rel,
                "--prompt-version",
                str(round_idx),
            ]
        )
        await call_tool("run_command", CommandLine=wt_cmd, Cwd=ws_root)
        sync_tr_cmd = " ".join(
            shlex.quote(p)
            for p in [
                "python3",
                "scripts/probe_baseline.py",
                "sync-task",
                "--task-id",
                task_id,
                "--profile",
                active_profile,
                "--trials-file",
                trials_md_draft_rel,
            ]
        )
        await call_tool("run_command", CommandLine=sync_tr_cmd, Cwd=ws_root)

    # --- GRADE EVERY TRIAL EMPIRICALLY ---
    phase(f"[{active_profile}/{task_id}] Round {round_idx} — Independent Multi-Trial Stump Grader ({len(active_trials)} trial(s))")
    grader_prompt = (
        f"Task ID: `{task_id}` | Round: {round_idx}.\n"
        f"Read `{guidelines_rel}`, `{task_rel}`, and ALL baseline trials in `{trials_json_rel}` "
        f"(also mirrored in `{trials_rel}`).\n"
        f"Repro script (if present): `{last_repro_py_rel or 'none'}`.\n"
        f"Use ONLY `{grader_scratch_rel}/` for scratch files and scripts. NEVER modify `profiles/` directly.\n\n"
        f"For EVERY trial (Trial 1 .. Trial {len(active_trials)}):\n"
        f"1. Independently verify math, API signatures, TPU v6e/TPU7x specs, and code correctness via `run_command`.\n"
        f"2. Classify strictly as `STUMPED`, `PARTIALLY_SOLVED`, or `SOLVED`.\n"
        f"3. If AT LEAST ONE trial is `STUMPED` or `PARTIALLY_SOLVED`:\n"
        f"   - Set `any_stumped = true`.\n"
        f"   - Select the strongest stumping trial (`winning_trial_num`; prefer `STUMPED` over `PARTIALLY_SOLVED`, "
        f"and prefer real AI Studio trials with a share link if tied).\n"
        f"   - Write an empirically verified `verified_failure_note` quoting the model's exact errors.\n"
        f"   - Write a complete updated `TASK.md` to `{stumped_task_rel}` containing all task metadata, pinned Source URLs, "
        f"verbatim Prompt, Expected Results, Notes, AND Section 3 populated with the winning trial's `Observed Model Result` "
        f"(`Stumped` or `Partially Solved`), `AI Studio Link` (preserve real link if present, otherwise write "
        f"`Automated zero-tool baseline probe — optional: paste prompt into AI Studio to record share URL`), verbatim "
        f"`Observed Model Output`, and verified `Failure Note`.\n"
        f"4. If ALL trials are `SOLVED`:\n"
        f"   - Set `any_stumped = false`, `winning_trial_num = 0`, `winning_model_result = 'Solved'`, `updated_task_md_path = ''`.\n"
        f"   - Write a concrete, surgical `hardening_diagnosis` explaining WHY the baseline solved it and HOW to harden "
        f"the prompt or deepen the vulnerability in the next round."
    )
    grader_res = await agent(
        grader_prompt,
        schema=GRADER_SCHEMA,
        role=f"{task_id} R{round_idx} Stump Grader",
        type_name="zdp-stump-grader",
        workspace="inherit",
        model=review_model,
    )

    verdict_counts = {"STUMPED": 0, "PARTIALLY_SOLVED": 0, "SOLVED": 0}
    for tg in grader_res["trials_graded"]:
        v_key = tg["verdict"]
        verdict_counts[v_key] = verdict_counts.get(v_key, 0) + 1

    round_history.append(
        {
            "round": round_idx,
            "trials_count": len(grader_res["trials_graded"]),
            "counts": verdict_counts,
            "any_stumped": grader_res["any_stumped"],
            "winning_trial_num": grader_res["winning_trial_num"],
            "winning_model_result": grader_res["winning_model_result"],
            "hardening_diagnosis": grader_res["hardening_diagnosis"],
            "trials_graded": grader_res["trials_graded"],
        }
    )
    log(
        f"[{active_profile}/{task_id}] Grader R{round_idx}: STUMPED={verdict_counts['STUMPED']}, "
        f"PARTIALLY_SOLVED={verdict_counts['PARTIALLY_SOLVED']}, SOLVED={verdict_counts['SOLVED']} | "
        f"any_stumped={grader_res['any_stumped']}"
    )

    # Annotate trials with verdicts and re-sync AI_STUDIO_TRIALS.md
    verdict_by_num = {tg["trial_num"]: tg["verdict"] for tg in grader_res["trials_graded"]}
    annotated_trials = []
    for tr in active_trials:
        tr_copy = dict(tr)
        t_num = int(tr_copy.get("trial_num", 0))
        if t_num in verdict_by_num:
            tr_copy["verdict"] = verdict_by_num[t_num]
        annotated_trials.append(tr_copy)
    await call_tool(
        "write_file",
        Path=os.path.abspath(os.path.join(ws_root, trials_json_rel)),
        Content=json.dumps({"trials_count": len(annotated_trials), "trials": annotated_trials}, indent=2) + "\n",
        Overwrite=True,
    )
    wt_ann_cmd = " ".join(
        shlex.quote(p)
        for p in [
            "python3",
            "scripts/probe_baseline.py",
            "write-trials",
            "--trials-file",
            trials_md_draft_rel,
            "--task-id",
            task_id,
            "--input-json",
            trials_json_rel,
            "--prompt-version",
            str(round_idx),
        ]
    )
    await call_tool("run_command", CommandLine=wt_ann_cmd, Cwd=ws_root)
    sync_ann_cmd = " ".join(
        shlex.quote(p)
        for p in [
            "python3",
            "scripts/probe_baseline.py",
            "sync-task",
            "--task-id",
            task_id,
            "--profile",
            active_profile,
            "--trials-file",
            trials_md_draft_rel,
        ]
    )
    await call_tool("run_command", CommandLine=sync_ann_cmd, Cwd=ws_root)

    if grader_res["any_stumped"]:
        stumped_locked = True
        winning_grade_summary = grader_res
        chosen_task_src = grader_res["updated_task_md_path"] or stumped_task_rel
        if os.path.isfile(os.path.join(ws_root, chosen_task_src)):
            sync_win_cmd = " ".join(
                shlex.quote(p)
                for p in [
                    "python3",
                    "scripts/probe_baseline.py",
                    "sync-task",
                    "--task-id",
                    task_id,
                    "--profile",
                    active_profile,
                    "--task-file",
                    chosen_task_src,
                ]
            )
            await call_tool("run_command", CommandLine=sync_win_cmd, Cwd=ws_root)
        log(
            f"[{active_profile}/{task_id}] STUMP CONFIRMED on Round {round_idx} "
            f"(Winning Trial #{grader_res['winning_trial_num']}: {grader_res['winning_model_result']})!"
        )
        break

    last_hardening_diagnosis = grader_res["hardening_diagnosis"]
    if not last_prompt_text and os.path.isfile(task_abs):
        last_prompt_text = await call_tool("read_file", Path=task_abs)
    log(
        f"[{active_profile}/{task_id}] All trials SOLVED on Round {round_idx}. "
        f"Triggering hardening round {round_idx + 1}..."
    )

# Write STUMP_SUMMARY.md
stump_lines = [
    f"# CSAT Multi-Trial Stumping & Hardening Summary — `{task_id}`",
    "",
    f"- **Profile:** `{active_profile}`",
    f"- **Probe Mode:** `{probe_mode}` (`auto_probe={auto_probe}`, `probe_runs={probe_runs}`)",
    f"- **Stump Locked:** `{stumped_locked}`",
    f"- **Total Rounds Executed:** `{len(round_history)}` / `{max_harden_rounds}`",
    f"- **Nominated Targets Considered:** `{len(nominated_targets)}`",
    "",
]
if winning_grade_summary:
    stump_lines.extend(
        [
            "## Winning Stumped Trial",
            f"- **Winning Trial #:** `{winning_grade_summary['winning_trial_num']}`",
            f"- **Model Result:** `{winning_grade_summary['winning_model_result']}`",
            f"- **Verified Failure Note:** {winning_grade_summary['verified_failure_note']}",
            "",
        ]
    )

for rh in round_history:
    stump_lines.extend(
        [
            f"## Round {rh['round']} Trial Grading Matrix",
            "",
            "| Trial # | Verdict | Key Errors / Observations |",
            "| :---: | :--- | :--- |",
        ]
    )
    for tg in rh["trials_graded"]:
        err_text = "; ".join(tg.get("key_errors") or []) or tg.get("summary", "")
        err_clean = err_text.replace("|", "/").replace("\n", " ")
        stump_lines.append(f"| {tg['trial_num']} | **{tg['verdict']}** | {err_clean} |")
    if not rh["any_stumped"] and rh["hardening_diagnosis"]:
        stump_lines.extend(["", f"**Hardening Diagnosis:** {rh['hardening_diagnosis']}", ""])
    else:
        stump_lines.append("")

stump_summary_rel = f"{scout_root_rel}/STUMP_SUMMARY.md"
stump_summary_abs = os.path.abspath(os.path.join(ws_root, stump_summary_rel))
stump_summary_md = "\n".join(stump_lines) + "\n"
await call_tool("write_file", Path=stump_summary_abs, Content=stump_summary_md, Overwrite=True)

# --- STAGES 1-9: FULL ZERO-DEFECT ADVERSARIAL REVIEW CHAIN (AUTOMATIC ONCE STUMPED) ---
final_approved = False
approved_deliverable_rel = ""
approved_rev = 0
audit_trail = []
escalation_reason = ""

if paused_for_manual_ai_studio:
    log(f"[{active_profile}/{task_id}] Stopped cleanly for manual AI Studio trial pasting. Re-run `Run 0 {task_id}` once pasted.")
elif not stumped_locked:
    escalation_reason = (
        f"All baseline trials solved the prompt across {max_harden_rounds} hardening round(s). "
        f"Review `{stump_summary_rel}` and try nominating a deeper repo/issue or raising `max_harden_rounds`."
    )
    log(f"[{active_profile}/{task_id}] NOT STUMPED: {escalation_reason}")
elif not run_full_pipeline:
    log(
        f"[{active_profile}/{task_id}] Stump locked and synced to `{task_rel}` (run_full_pipeline=false). "
        f"Run `Run 1 {active_profile} {task_id}` when ready for the 9-stage review pipeline."
    )
else:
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

    active_defects = []
    regression_commands = []
    seen_fingerprints = set()
    has_linter = os.path.isfile(os.path.join(ws_root, linter_rel))

    for rev in range(1, max_revisions + 1):
        deliverable_rel = f"{runs_prefix}/{task_id}/revisions/rev_{rev:03d}/deliverable"
        deliverable_abs = os.path.abspath(os.path.join(ws_root, deliverable_rel))
        lint_hint = (
            f"You MUST run `python3 {linter_rel} {deliverable_rel}` via `run_command` and achieve exit code 0 (`\"passed\": true`).\n"
            if has_linter
            else ""
        )

        # STAGE 1: AUTHOR
        phase(f"[{active_profile}/{task_id}] 9-Stage Pipeline Rev {rev} — Stage 1: Author (Phase A + Phase B)")
        author_prompt = (
            f"Profile: `{active_profile}` | Task ID: `{task_id}` | Revision {rev}.\n"
            f"Read `{guidelines_rel}`, `{task_rel}`, `{stump_summary_rel}`, and (if present) "
            f"`{last_scout_report_rel or 'none'}` & `{last_repro_py_rel or 'none'}` completely fresh from disk.\n"
            f"Additional instructions / revisions to apply:\n{extra_block}\n\n"
            f"Write the 100% self-contained final CSAT deliverable inside `{deliverable_rel}/` (`deliverable.md` and "
            f"`repro.py` whenever code is involved).\n"
            f"Execute Phase A (5 drafting passes + 3 read-alouds) AND Phase B (5 hostile self-review passes + "
            f"3 read-alouds), autonomously verifying every code block, pinned source URL, stumping claim, and Failure Note "
            f"via `run_command`.\n"
            f"{lint_hint}"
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
            f"executed {len(author_res['commands_executed'])} command(s), clean={author_res['all_code_verified_clean']}"
        )

        if not author_res["all_code_verified_clean"] or not author_res["commands_executed"]:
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

        # STAGES 2-7: SEQUENTIAL REVIEW CHAIN
        approved_by = []
        rejected_in_rev = False

        for tier_name, tier_num, agent_type in REVIEW_TIERS:
            phase(f"[{active_profile}/{task_id}] 9-Stage Pipeline Rev {rev} — Tier {tier_num}: {tier_name}")
            tier_scratch_rel = f"{runs_prefix}/{task_id}/revisions/rev_{rev:03d}/sandboxes/{tier_name}/scratch"
            rev_lint_hint = (
                f"You MUST run `python3 {linter_rel} {deliverable_rel}` via `run_command` and confirm exit code 0.\n"
                if has_linter
                else ""
            )
            reviewer_prompt = (
                f"Profile: `{active_profile}` | Task ID: `{task_id}`.\n"
                f"You are reviewing `{deliverable_rel}/` (absolute path: `{deliverable_abs}`) "
                f"strictly against `{guidelines_rel}` and `{task_rel}`.\n"
                f"Additional instructions in scope:\n{extra_block}\n\n"
                f"DO NOT modify `{deliverable_rel}/`, `{guidelines_rel}`, or `{task_rel}`.\n"
                f"Use ONLY your isolated scratch directory `{tier_scratch_rel}/`.\n"
                f"Independently execute EVERY code block, script, and test via `run_command` and complete all "
                f"5 audit passes + 3 read-aloud rounds.\n"
                f"{rev_lint_hint}"
                f"Active calibration checklist from prior misses:\n{format_lessons(tier_name)}\n"
                f"Approve ONLY if zero major or minor defects exist. Every defect MUST cite an exact clause ID "
                f"from `{guidelines_rel}` (or `EXECUTION_INVARIANT`), verbatim excerpt, and repro command/error."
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
                rejected_in_rev = True
                break

            if verdict["verdict"] == "REJECT":
                valid_defs, fps = filter_defects(verdict["defects"], deliverable_abs)
                if fps:
                    c = ensure_card(tier_name)
                    c["false_positives"] += len(fps)
                    c["net_points"] = round(c["net_points"] - 1.5 * len(fps), 2)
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
                audit_trail.append(f"rev_{rev:03d}:{tier_name}:REJECT({[d['defect_id'] for d in valid_defs]})")
                active_defects = valid_defs
                rejected_in_rev = True
                break

            approved_by.append(tier_name)
            audit_trail.append(f"rev_{rev:03d}:{tier_name}:APPROVE")

        if rejected_in_rev:
            continue

        # STAGE 8: BLIND CLEAN-ROOM LITMUS AUDIT
        phase(f"[{active_profile}/{task_id}] 9-Stage Pipeline Rev {rev} — Stage 8: Blind Clean-Room Audit")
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

        blind_lint_hint = (
            f"You MUST run `python3 {linter_rel} {neutral_cand_rel}` via `run_command` and confirm exit code 0.\n"
            if has_linter
            else ""
        )
        blind_prompt = (
            f"Independently audit `{neutral_cand_rel}/` (absolute path: `{neutral_cand_abs}`) "
            f"against `{guidelines_rel}` and `{task_rel}`.\n"
            f"Additional instructions in scope:\n{extra_block}\n\n"
            f"Do not modify `{neutral_cand_rel}/`, `{guidelines_rel}`, or `{task_rel}`.\n"
            f"Do not trust any claimed execution outputs inside the deliverable.\n"
            f"Autonomously execute EVERY code block, script, and test from scratch via `run_command` inside "
            f"`{neutral_scratch_rel}/` and complete 5 audit passes + 3 read-aloud rounds.\n"
            f"{blind_lint_hint}"
            f"Approve ONLY if zero verifiable major or minor defects exist."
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

    # STAGE 9: OUTPUT AGENT PACKAGING
    if final_approved:
        phase(f"[{active_profile}/{task_id}] Stage 9: Output Agent Packaging & Tracked Export")
        final_dir_rel = f"{runs_prefix}/{task_id}/final_delivery"
        lint_recheck = f" and `python3 {linter_rel} {final_dir_rel}/deliverable`" if has_linter else ""
        await agent(
            (
                f"Package verified CSAT deliverable for `{active_profile}/{task_id}` from `{approved_deliverable_rel}/` "
                f"into `{final_dir_rel}/deliverable/` AND mirror an exact byte-identical copy into the Git-tracked "
                f"folder `{tracked_dir_rel}/deliverable/` WITHOUT altering a single byte of approved files.\n"
                f"Write `{final_dir_rel}/AUDIT_SUMMARY.md` (and copy it to `{tracked_dir_rel}/AUDIT_SUMMARY.md`) "
                f"summarizing revision {approved_rev}, multi-trial stumping rounds, and audit trail: "
                f"{json.dumps(audit_trail)}, and re-run tests{lint_recheck} on the packaged copy."
            ),
            schema=OUTPUT_SCHEMA,
            role=f"{active_profile}:{task_id} Output Agent",
            type_name="zdp-output-agent",
            workspace="inherit",
            model=review_model,
        )

        # Mirror STUMP_SUMMARY.md and SCOUT_REPORT.md alongside AUDIT_SUMMARY.md
        await call_tool(
            "write_file",
            Path=os.path.abspath(os.path.join(ws_root, tracked_dir_rel, "STUMP_SUMMARY.md")),
            Content=stump_summary_md,
            Overwrite=True,
        )
        if last_scout_report_rel and os.path.isfile(os.path.join(ws_root, last_scout_report_rel)):
            sr_text = await call_tool("read_file", Path=os.path.abspath(os.path.join(ws_root, last_scout_report_rel)))
            await call_tool(
                "write_file",
                Path=os.path.abspath(os.path.join(ws_root, tracked_dir_rel, "SCOUT_REPORT.md")),
                Content=sr_text,
                Overwrite=True,
            )

        log(
            f"[{active_profile}/{task_id}] RUN 0 COMPLETE — STUMPED & PASSED ALL 9 STAGES (rev {approved_rev})! "
            f"Tracked delivery: `{tracked_dir_rel}/`"
        )
    else:
        if not escalation_reason:
            escalation_reason = f"Did not reach 9-stage approval within {max_revisions} revision(s)."
        log(f"[{active_profile}/{task_id}] ESCALATED in 9-stage review: {escalation_reason}")

    await call_tool("write_file", Path=scorecards_path, Content=json.dumps(scorecards, indent=2) + "\n", Overwrite=True)
    await call_tool("write_file", Path=postmortems_path, Content=json.dumps(postmortems, indent=2) + "\n", Overwrite=True)

# Persist run summary artifact
run0_summary = {
    "profile": active_profile,
    "task_id": task_id,
    "auto_probe": auto_probe,
    "probe_mode": probe_mode,
    "probe_runs": probe_runs,
    "nominated_targets_count": len(nominated_targets),
    "rounds_executed": len(round_history),
    "stumped_locked": stumped_locked,
    "paused_for_manual_ai_studio": paused_for_manual_ai_studio,
    "nine_stage_approved": final_approved,
    "approved_revision": approved_rev if final_approved else None,
    "tracked_delivery_dir": tracked_dir_rel if final_approved else "",
    "stump_summary_path": stump_summary_rel,
    "escalation_reason": escalation_reason,
}
await call_tool(
    "write_file",
    Path=os.path.abspath(os.path.join(ws_root, scout_root_rel, "run0_summary.json")),
    Content=json.dumps(run0_summary, indent=2) + "\n",
    Overwrite=True,
)
log(f"[{active_profile}/{task_id}] Run 0 finished -> `{scout_root_rel}/run0_summary.json`.")
