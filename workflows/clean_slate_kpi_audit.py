# Antigravity Dynamic Workflow: Clean-Slate Multi-Output KPI Audit & Gap Analysis (Multi-Profile)
#
# Instantiates a fresh, blind, zero-history Clean-Slate Auditor (`zdp-kpi-auditor`)
# for EVERY generated (or external) output across one profile or ALL profiles, runs
# each profile's automated QC linter & code verification, and dynamically builds
# 4 KPI & Gap Analysis tables using the exact section headings from each profile's GUIDELINES.md.
#
# Launch inside Antigravity App:
#   /run-workflow Run 4                       (audits final_delivery across all profiles)
#   /run-workflow Run 4 csat-authoring        (audits csat-authoring outputs only)
#   /run-workflow Run 4 orchestrator all      (audits generated + external orchestrator outputs)
#   /run-workflow Run 4 external              (audits external submissions across all profiles)
#
# Optional args:
#   profile         (default: "all" — or "csat-authoring", "csat-review", "golden-rubric", "orchestrator")
#   source          (default: "final_delivery" — or "external", or "all")
#   task_ids        (default: "all" — or comma-separated e.g. "CSAT051,CSAT052")
#   review_model    (default: "inherit")
#
# Outputs:
#   runs/_kpi_audit/KPI_REPORT.md
#   runs/_kpi_audit/KPI_REPORT.json

import datetime
import hashlib
import json
import os
import re
import shutil

phase("Initialize Clean-Slate Multi-Profile KPI Audit")

ws_root = os.path.abspath(args.get("workspace_root", os.getcwd()))
profile_arg = str(args.get("profile", "all") or "all").strip()
source_mode = str(args.get("source", "final_delivery") or "final_delivery").strip().lower()
task_ids_arg = str(args.get("task_ids", "all") or "all").strip()
review_model = args.get("review_model", "inherit")


def safe_clear_dir(abs_dir):
    if os.path.isdir(abs_dir):
        shutil.rmtree(abs_dir, ignore_errors=True)


def safe_remove_file(abs_file):
    if os.path.isfile(abs_file):
        try:
            os.remove(abs_file)
        except OSError:
            pass


def list_files(dir_abs):
    if not os.path.isdir(dir_abs):
        return []
    out = []
    for root, _, names in os.walk(dir_abs):
        for nm in sorted(names):
            if nm.startswith("."):
                continue
            out.append(os.path.relpath(os.path.join(root, nm), dir_abs))
    return sorted(out)


def parse_guideline_pillars(md_text):
    """Auto-extract `## <N>. <Heading>` section labels from any GUIDELINES.md file."""
    pillars = {}
    for m in re.finditer(r"^##\s+(\d+)\.\s+(.+?)\s*$", md_text, flags=re.MULTILINE):
        sec_num = m.group(1)
        sec_title = m.group(2).strip()
        pillars[f"G-{sec_num}"] = f"G-{sec_num} {sec_title}"
    pillars["EXEC"] = "EXEC Autonomous Execution Invariant"
    return pillars


# Always start from a completely clean staging slate
kpi_stage_root = os.path.join(ws_root, "cleanroom_audit", "kpi_batch")
safe_clear_dir(kpi_stage_root)
safe_remove_file(os.path.join(ws_root, ".zdp_hook_audit.jsonl"))

requested = None if task_ids_arg.lower() == "all" else {t.strip() for t in task_ids_arg.split(",") if t.strip()}

# Build list of profile spaces to audit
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
                    "tasks_root_rel": f"profiles/{pname}/tasks",
                    "runs_root_rel": f"runs/{pname}",
                    "linter_rel": linter_rel if os.path.isfile(os.path.join(ws_root, linter_rel)) else "",
                }
            )

if profile_arg.lower() in ("all", "default", "root"):
    if os.path.isfile(os.path.join(ws_root, "inputs", "GUIDELINES.md")):
        profile_spaces.append(
            {
                "profile": "default",
                "guidelines_rel": "inputs/GUIDELINES.md",
                "tasks_root_rel": "tasks",
                "runs_root_rel": "runs",
                "linter_rel": "scripts/lint_csat_deliverable.py",
            }
        )

audit_targets = []
profile_names_set = {sp["profile"] for sp in profile_spaces}

for sp in profile_spaces:
    pname = sp["profile"]
    runs_dir = os.path.join(ws_root, sp["runs_root_rel"])
    tasks_dir = os.path.join(ws_root, sp["tasks_root_rel"])

    if source_mode in ("final_delivery", "all") and os.path.isdir(runs_dir):
        for entry in sorted(os.listdir(runs_dir)):
            if entry.startswith((".", "_")):
                continue
            if pname == "default" and entry in profile_names_set:
                continue
            if requested is not None and entry not in requested:
                continue
            deliv_abs = os.path.join(runs_dir, entry, "final_delivery", "deliverable")
            files = list_files(deliv_abs)
            if not files:
                continue
            t_rel = f"{sp['tasks_root_rel']}/{entry}/TASK.md"
            if not os.path.isfile(os.path.join(ws_root, t_rel)):
                t_rel = "inputs/TASK.md"
            audit_targets.append(
                {
                    **sp,
                    "audit_key": f"{pname}__{entry}__final",
                    "task_id": entry,
                    "source_kind": "final_delivery",
                    "src_dir_abs": deliv_abs,
                    "task_rel": t_rel,
                    "files": files,
                }
            )

    if source_mode in ("external", "all") and os.path.isdir(tasks_dir):
        for entry in sorted(os.listdir(tasks_dir)):
            if entry.startswith((".", "_")):
                continue
            if requested is not None and entry not in requested:
                continue
            ext_abs = os.path.join(tasks_dir, entry, "EXTERNAL_SUBMISSION")
            files = list_files(ext_abs)
            t_rel = f"{sp['tasks_root_rel']}/{entry}/TASK.md"
            if files and os.path.isfile(os.path.join(ws_root, t_rel)):
                audit_targets.append(
                    {
                        **sp,
                        "audit_key": f"{pname}__{entry}__external",
                        "task_id": entry,
                        "source_kind": "external_submission",
                        "src_dir_abs": ext_abs,
                        "task_rel": t_rel,
                        "files": files,
                    }
                )

log(f"Discovered {len(audit_targets)} output(s) for clean-slate KPI audit (profile='{profile_arg}', source='{source_mode}').")

KPI_FINDING_SCHEMA = {
    "type": "object",
    "properties": {
        "defect_id": {"type": "string"},
        "severity": {"type": "string", "enum": ["blocker", "minor"]},
        "guideline_clause": {"type": "string"},
        "pillar": {"type": "string"},
        "file_path": {"type": "string"},
        "quoted_excerpt": {"type": "string"},
        "repro_command_or_error": {"type": "string"},
        "required_fix": {"type": "string"},
    },
    "required": [
        "defect_id",
        "severity",
        "guideline_clause",
        "pillar",
        "file_path",
        "quoted_excerpt",
        "repro_command_or_error",
        "required_fix",
    ],
}

KPI_AUDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "decision_tier": {
            "type": "string",
            "enum": [
                "UNCONDITIONAL_APPROVAL",
                "CONDITIONAL_APPROVAL",
                "MINOR_REVISION_REQUESTED",
                "SEND_BACK_BLOCKERS",
            ],
        },
        "compliance_score": {"type": "integer", "minimum": 0, "maximum": 100},
        "linter_passed": {"type": "boolean"},
        "linter_error_count": {"type": "integer", "minimum": 0},
        "execution_verified": {"type": "boolean"},
        "hallucination_count": {"type": "integer", "minimum": 0},
        "nexus_kb_leak_count": {"type": "integer", "minimum": 0},
        "prose_word_count": {"type": "integer", "minimum": 0},
        "passes_completed": {"type": "integer", "minimum": 5},
        "read_alouds_completed": {"type": "integer", "minimum": 3},
        "commands_executed": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "findings": {"type": "array", "items": KPI_FINDING_SCHEMA},
        "top_gap_summary": {"type": "string"},
    },
    "required": [
        "decision_tier",
        "compliance_score",
        "linter_passed",
        "linter_error_count",
        "execution_verified",
        "hallucination_count",
        "nexus_kb_leak_count",
        "prose_word_count",
        "passes_completed",
        "read_alouds_completed",
        "commands_executed",
        "findings",
        "top_gap_summary",
    ],
}

audit_rows = []
all_findings = []
pillar_labels = {}
pillar_stats = {}
guidelines_cache = {}

for idx, target in enumerate(audit_targets, 1):
    pname = target["profile"]
    tid = target["task_id"]
    akey = target["audit_key"]
    guidelines_rel = target["guidelines_rel"]
    linter_rel = target["linter_rel"]

    if guidelines_rel not in guidelines_cache:
        g_text = await call_tool("read_file", Path=os.path.abspath(os.path.join(ws_root, guidelines_rel)))
        guidelines_cache[guidelines_rel] = {
            "sha": hashlib.sha256(g_text.encode("utf-8")).hexdigest()[:12],
            "pillars": parse_guideline_pillars(g_text),
        }

    target_pillars = guidelines_cache[guidelines_rel]["pillars"]
    for pk, plabel in target_pillars.items():
        composite_key = f"{pname}:{pk}"
        if composite_key not in pillar_labels:
            pillar_labels[composite_key] = f"[{pname}] {plabel}"
            pillar_stats[composite_key] = {
                "count": 0,
                "blockers": 0,
                "minors": 0,
                "tasks": set(),
                "clauses": set(),
                "fixes": [],
            }

    phase(f"Clean-Slate KPI Audit ({idx}/{len(audit_targets)}): {pname}/{tid} [{target['source_kind']}]")

    neutral_cand_rel = f"cleanroom_audit/kpi_batch/{akey}/candidate"
    neutral_scratch_rel = f"cleanroom_audit/kpi_batch/{akey}/scratch"
    neutral_cand_abs = os.path.abspath(os.path.join(ws_root, neutral_cand_rel))

    for fname in target["files"]:
        src_abs = os.path.join(target["src_dir_abs"], fname)
        body = await call_tool("read_file", Path=src_abs)
        await call_tool(
            "write_file",
            Path=os.path.abspath(os.path.join(neutral_cand_abs, fname)),
            Content=body,
            Overwrite=True,
        )

    is_external = target["source_kind"] == "external_submission" or pname == "csat-review"
    skip_flag = " --skip-ai-slop" if is_external else ""
    lint_step = (
        f"1. Run `python3 {linter_rel}{skip_flag} {neutral_cand_rel}` via `run_command` and record exact pass/error count.\n"
        if linter_rel
        else "1. Run automated JSON/syntax checks on all deliverable files.\n"
    )
    slop_policy = (
        "External Submission Policy: AI slop, em dashes, or prose style inside this external submission are NOT defects and must NOT be penalized. Keep YOUR OWN KPI report text clean of AI slop.\n"
        if is_external
        else "Authored Output Policy: Check our own deliverable with `python3 scripts/lint_no_ai_slop.py` and keep YOUR OWN KPI report text clean of AI slop.\n"
    )
    valid_pillar_ids = sorted(target_pillars.keys())

    res = await agent(
        (
            f"Clean-Slate Blind Technical & KPI Audit.\n"
            f"Audit candidate folder `{neutral_cand_rel}/` (files: {json.dumps(target['files'])}) "
            f"strictly against `{guidelines_rel}` and `{target['task_rel']}`.\n"
            f"Do NOT modify `{neutral_cand_rel}/`, `{guidelines_rel}`, or `{target['task_rel']}`.\n"
            f"Use ONLY `{neutral_scratch_rel}/` for temporary scripts.\n"
            f"{slop_policy}"
            f"MANDATORY CHECKS via `run_command`:\n"
            f"{lint_step}"
            f"2. Compile and run all `.py` files and executable code blocks from scratch inside `{neutral_scratch_rel}/`.\n"
            f"3. Count primary prose words in `deliverable.md` (excluding code blocks, JSON blocks, and tables) via Python.\n"
            f"4. Complete all 5 structured audit passes + 3 read-aloud rounds.\n"
            f"5. Score compliance (0–100), classify every verified defect as `blocker` or `minor` mapped to its exact "
            f"`G-X.Y` clause and pillar ID from {json.dumps(valid_pillar_ids)}, and return exact KPI metrics."
        ),
        schema=KPI_AUDIT_SCHEMA,
        role=f"Clean-Slate KPI Auditor ({pname}:{tid})",
        type_name="zdp-kpi-auditor",
        workspace="inherit",
        model=review_model,
    )

    blockers = [f for f in res["findings"] if f["severity"] == "blocker"]
    minors = [f for f in res["findings"] if f["severity"] == "minor"]

    for f in res["findings"]:
        raw_pil = f["pillar"]
        if raw_pil not in target_pillars:
            m_cl = re.match(r"^(G-\d+)\.", f.get("guideline_clause", ""))
            raw_pil = m_cl.group(1) if (m_cl and m_cl.group(1) in target_pillars) else "EXEC"
        comp_key = f"{pname}:{raw_pil}"
        if comp_key not in pillar_stats:
            pillar_labels[comp_key] = f"[{pname}] {raw_pil}"
            pillar_stats[comp_key] = {
                "count": 0,
                "blockers": 0,
                "minors": 0,
                "tasks": set(),
                "clauses": set(),
                "fixes": [],
            }
        pillar_stats[comp_key]["count"] += 1
        if f["severity"] == "blocker":
            pillar_stats[comp_key]["blockers"] += 1
        else:
            pillar_stats[comp_key]["minors"] += 1
        pillar_stats[comp_key]["tasks"].add(tid)
        pillar_stats[comp_key]["clauses"].add(f["guideline_clause"])
        if len(pillar_stats[comp_key]["fixes"]) < 3:
            pillar_stats[comp_key]["fixes"].append(f["required_fix"])
        all_findings.append({"profile": pname, "task_id": tid, "source_kind": target["source_kind"], **f})

    audit_rows.append(
        {
            "profile": pname,
            "task_id": tid,
            "source_kind": target["source_kind"],
            "decision_tier": res["decision_tier"],
            "compliance_score": res["compliance_score"],
            "linter_passed": res["linter_passed"],
            "linter_error_count": res["linter_error_count"],
            "execution_verified": res["execution_verified"],
            "blocker_count": len(blockers),
            "minor_count": len(minors),
            "hallucination_count": res["hallucination_count"],
            "nexus_kb_leak_count": res["nexus_kb_leak_count"],
            "prose_word_count": res["prose_word_count"],
            "top_gap_summary": res["top_gap_summary"],
        }
    )
    log(
        f"[{pname}/{tid}] KPI Audit: score={res['compliance_score']}/100, tier={res['decision_tier']}, "
        f"blockers={len(blockers)}, minors={len(minors)}, lint={res['linter_passed']}"
    )

total = len(audit_rows)
zero_defect_cnt = sum(1 for r in audit_rows if r["blocker_count"] == 0 and r["minor_count"] == 0)
uncond_cnt = sum(1 for r in audit_rows if r["decision_tier"] == "UNCONDITIONAL_APPROVAL")
lint_pass_cnt = sum(1 for r in audit_rows if r["linter_passed"])
exec_pass_cnt = sum(1 for r in audit_rows if r["execution_verified"])
avg_score = round(sum(r["compliance_score"] for r in audit_rows) / total, 1) if total else 0.0
tot_blockers = sum(r["blocker_count"] for r in audit_rows)
tot_minors = sum(r["minor_count"] for r in audit_rows)
tot_halluc = sum(r["hallucination_count"] for r in audit_rows)
tot_kb_leaks = sum(r["nexus_kb_leak_count"] for r in audit_rows)


def pct(num, den):
    return f"{(100.0 * num / den):.1f}%" if den else "N/A"


md = [
    "# Clean-Slate Multi-Output KPI Audit & Gap Analysis Report",
    "",
    f"- **Generated (UTC):** `{datetime.datetime.now(datetime.timezone.utc).isoformat()}`",
    f"- **Profile Scope:** `{profile_arg}` | **Source Scope:** `{source_mode}`",
    f"- **Outputs Audited:** `{total}` (each in a fresh, blind clean-slate Antigravity subagent)",
    "",
    "## Table 1 — Executive Portfolio KPIs",
    "",
    "| KPI Metric | Observed Value | Target |",
    "| :--- | :---: | :---: |",
    f"| Outputs Audited | `{total}` | — |",
    f"| Zero-Defect Rate (0 blockers, 0 minors) | **{pct(zero_defect_cnt, total)}** (`{zero_defect_cnt}/{total}`) | 100.0% |",
    f"| Unconditional Approval Rate | **{pct(uncond_cnt, total)}** (`{uncond_cnt}/{total}`) | 100.0% |",
    f"| Automated QC Linter Pass Rate | **{pct(lint_pass_cnt, total)}** (`{lint_pass_cnt}/{total}`) | 100.0% |",
    f"| Autonomous Execution Verification Rate | **{pct(exec_pass_cnt, total)}** (`{exec_pass_cnt}/{total}`) | 100.0% |",
    f"| Mean Guideline Compliance Score | **{avg_score} / 100** | 100.0 |",
    f"| Total Blocker Defects | `{tot_blockers}` | 0 |",
    f"| Total Minor Defects | `{tot_minors}` | 0 |",
    f"| Hallucination Incidents | `{tot_halluc}` | 0 |",
    f"| Nexus KB Path Leaks | `{tot_kb_leaks}` | 0 |",
    "",
    "## Table 2 — Per-Task Audit Scorecard",
    "",
    "| Profile | Task ID | Source | Decision Tier | Score | Lint | Exec | Blockers | Minors | Halluc. | KB Leaks | Prose Words | Top Gap |",
    "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
]

for r in audit_rows:
    lint_cell = "PASS" if r["linter_passed"] else f"FAIL({r['linter_error_count']})"
    md.append(
        f"| `{r['profile']}` | `{r['task_id']}` | `{r['source_kind']}` | **{r['decision_tier']}** | "
        f"{r['compliance_score']}/100 | {lint_cell} | {'YES' if r['execution_verified'] else 'NO'} | "
        f"{r['blocker_count']} | {r['minor_count']} | {r['hallucination_count']} | "
        f"{r['nexus_kb_leak_count']} | {r['prose_word_count']} | {r['top_gap_summary'].replace('|', '/')} |"
    )

md.extend(
    [
        "",
        "## Table 3 — Dynamic Gap Analysis by Guideline Section (Auto-Parsed per Profile)",
        "",
        "| Profile & Guideline Section | Total Findings | Blockers | Minors | Affected Tasks | Violated Clauses | Priority Systemic Fix |",
        "| :--- | :---: | :---: | :---: | :--- | :--- | :--- |",
    ]
)

for comp_key in sorted(pillar_stats.keys()):
    st = pillar_stats[comp_key]
    tasks_str = ", ".join(sorted(st["tasks"])) or "—"
    clauses_str = ", ".join(sorted(st["clauses"])) or "—"
    fix_str = "; ".join(st["fixes"]).replace("|", "/") if st["fixes"] else "None — 100% compliant"
    md.append(
        f"| {pillar_labels[comp_key]} | {st['count']} | {st['blockers']} | {st['minors']} | "
        f"{tasks_str} | {clauses_str} | {fix_str} |"
    )

md.extend(
    [
        "",
        "## Table 4 — Complete Verified Defect Register",
        "",
        "| Profile | Task ID | Defect ID | Severity | Clause | File | Verbatim Excerpt | Required Fix |",
        "| :--- | :--- | :--- | :---: | :--- | :--- | :--- | :--- |",
    ]
)

for f in all_findings:
    md.append(
        f"| `{f['profile']}` | `{f['task_id']}` | `{f['defect_id']}` | **{f['severity'].upper()}** | "
        f"`{f['guideline_clause']}` | `{f['file_path']}` | `{f['quoted_excerpt'].replace('|', '/')[:100]}` | "
        f"{f['required_fix'].replace('|', '/')} |"
    )

if not all_findings:
    md.append("| — | — | — | — | — | — | Zero defects found across all audited outputs | — |")

report_payload = {
    "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "profile_scope": profile_arg,
    "source_mode": source_mode,
    "portfolio_kpis": {
        "outputs_audited": total,
        "zero_defect_count": zero_defect_cnt,
        "unconditional_approval_count": uncond_cnt,
        "lint_pass_count": lint_pass_cnt,
        "execution_verified_count": exec_pass_cnt,
        "mean_compliance_score": avg_score,
        "total_blockers": tot_blockers,
        "total_minors": tot_minors,
        "total_hallucinations": tot_halluc,
        "total_nexus_kb_leaks": tot_kb_leaks,
    },
    "per_task_scores": audit_rows,
    "findings": all_findings,
}

kpi_md_abs = os.path.abspath(os.path.join(ws_root, "runs", "_kpi_audit", "KPI_REPORT.md"))
kpi_json_abs = os.path.abspath(os.path.join(ws_root, "runs", "_kpi_audit", "KPI_REPORT.json"))
await call_tool("write_file", Path=kpi_md_abs, Content="\n".join(md) + "\n", Overwrite=True)
await call_tool("write_file", Path=kpi_json_abs, Content=json.dumps(report_payload, indent=2) + "\n", Overwrite=True)
log(f"Clean-Slate KPI Audit complete ({total} output(s), mean score {avg_score}/100) -> runs/_kpi_audit/KPI_REPORT.md")
