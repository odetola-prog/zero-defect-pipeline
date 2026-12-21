# Antigravity Dynamic Workflow: Clean-Slate Multi-Output KPI Audit & Gap Analysis
#
# Instantiates a fresh, blind, zero-history Clean-Slate Auditor (`zdp-kpi-auditor`)
# for EVERY generated (or external) output, audits with maximum strictness against
# `inputs/GUIDELINES.md`, runs automated QC linters & code verification, and produces
# executive KPI tables + pillar-by-pillar gap analysis + defect register.
#
# Launch inside Antigravity App:
#   /run-workflow Run workflows/clean_slate_kpi_audit.py
#
# Optional args:
#   source          (default: "final_delivery" — audits runs/<ID>/final_delivery/deliverable/;
#                    also supports "external" for tasks/<ID>/EXTERNAL_SUBMISSION/, or "all" for both)
#   task_ids        (default: "all" — or comma-separated e.g. "CSAT051,CSAT052")
#   guidelines_path (default: "inputs/GUIDELINES.md")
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

phase("Initialize Clean-Slate Multi-Output KPI Audit")

ws_root = os.path.abspath(args.get("workspace_root", os.getcwd()))
guidelines_rel = args.get("guidelines_path", "inputs/GUIDELINES.md")
source_mode = str(args.get("source", "final_delivery") or "final_delivery").strip().lower()
task_ids_arg = str(args.get("task_ids", "all") or "all").strip()
review_model = args.get("review_model", "inherit")

guidelines_abs = os.path.abspath(os.path.join(ws_root, guidelines_rel))
guidelines_text = await call_tool("read_file", Path=guidelines_abs)
guidelines_sha = hashlib.sha256(guidelines_text.encode("utf-8")).hexdigest()
valid_clauses = set(re.findall(r"\b(G-\d+\.\d+)\b", guidelines_text))
valid_clauses.add("EXECUTION_INVARIANT")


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


# Always start from a completely clean staging slate
kpi_stage_root = os.path.join(ws_root, "cleanroom_audit", "kpi_batch")
safe_clear_dir(kpi_stage_root)
safe_remove_file(os.path.join(ws_root, ".zdp_hook_audit.jsonl"))

requested = None if task_ids_arg.lower() == "all" else {t.strip() for t in task_ids_arg.split(",") if t.strip()}
audit_targets = []

# 1. Discover generated workflow outputs under runs/<ID>/final_delivery/deliverable/
if source_mode in ("final_delivery", "all"):
    runs_dir = os.path.join(ws_root, "runs")
    if os.path.isdir(runs_dir):
        for entry in sorted(os.listdir(runs_dir)):
            if entry.startswith((".", "_")):
                continue
            if requested is not None and entry not in requested:
                continue
            deliv_abs = os.path.join(runs_dir, entry, "final_delivery", "deliverable")
            files = list_files(deliv_abs)
            if not files:
                continue
            t_rel = f"tasks/{entry}/TASK.md"
            if not os.path.isfile(os.path.join(ws_root, t_rel)):
                t_rel = "inputs/TASK.md"
            audit_targets.append(
                {
                    "audit_key": f"{entry}__final",
                    "task_id": entry,
                    "source_kind": "final_delivery",
                    "src_dir_abs": deliv_abs,
                    "task_rel": t_rel,
                    "files": files,
                }
            )

# 2. Discover external submissions under tasks/<ID>/EXTERNAL_SUBMISSION/
if source_mode in ("external", "all"):
    tasks_dir = os.path.join(ws_root, "tasks")
    if os.path.isdir(tasks_dir):
        for entry in sorted(os.listdir(tasks_dir)):
            if entry.startswith((".", "_")):
                continue
            if requested is not None and entry not in requested:
                continue
            ext_abs = os.path.join(tasks_dir, entry, "EXTERNAL_SUBMISSION")
            files = list_files(ext_abs)
            t_rel = f"tasks/{entry}/TASK.md"
            if files and os.path.isfile(os.path.join(ws_root, t_rel)):
                audit_targets.append(
                    {
                        "audit_key": f"{entry}__external",
                        "task_id": entry,
                        "source_kind": "external_submission",
                        "src_dir_abs": ext_abs,
                        "task_rel": t_rel,
                        "files": files,
                    }
                )

log(f"Discovered {len(audit_targets)} output(s) for clean-slate KPI audit.")

KPI_FINDING_SCHEMA = {
    "type": "object",
    "properties": {
        "defect_id": {"type": "string"},
        "severity": {"type": "string", "enum": ["blocker", "minor"]},
        "guideline_clause": {"type": "string"},
        "pillar": {"type": "string", "enum": ["G-0", "G-1", "G-2", "G-3", "G-4", "G-5", "G-6", "EXEC"]},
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
        "golden_word_count": {"type": "integer", "minimum": 0},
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
        "golden_word_count",
        "passes_completed",
        "read_alouds_completed",
        "commands_executed",
        "findings",
        "top_gap_summary",
    ],
}

audit_rows = []
all_findings = []
pillar_stats = {
    p: {"count": 0, "blockers": 0, "minors": 0, "tasks": set(), "clauses": set(), "fixes": []}
    for p in ("G-0", "G-1", "G-2", "G-3", "G-4", "G-5", "G-6", "EXEC")
}

for idx, target in enumerate(audit_targets, 1):
    tid = target["task_id"]
    akey = target["audit_key"]
    phase(f"Clean-Slate KPI Audit ({idx}/{len(audit_targets)}): {tid} [{target['source_kind']}]")

    # Stage a strictly neutral, stripped copy with zero prior workflow metadata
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

    # Spawn a brand-new, zero-history blind clean-slate auditor instance for this output
    res = await agent(
        (
            f"Clean-Slate Blind Technical & KPI Audit.\n"
            f"Audit candidate folder `{neutral_cand_rel}/` (files: {json.dumps(target['files'])}) "
            f"strictly against `{guidelines_rel}` and `{target['task_rel']}`.\n"
            f"Do NOT modify `{neutral_cand_rel}/`, `{guidelines_rel}`, or `{target['task_rel']}`.\n"
            f"Use ONLY `{neutral_scratch_rel}/` for temporary scripts.\n"
            f"MANDATORY CHECKS via `run_command`:\n"
            f"1. Run `python3 scripts/lint_csat_deliverable.py {neutral_cand_rel}` (if `rubric.json` or `grounding.json` exists) and record exact pass/error count.\n"
            f"2. Compile and run all `.py` files and executable code blocks from scratch inside `{neutral_scratch_rel}/`.\n"
            f"3. Count Golden Solution prose words (excluding code blocks, Verification Block, JSON, and Check tables) via a small Python command.\n"
            f"4. Complete all 5 structured audit passes + 3 read-aloud rounds.\n"
            f"5. Score compliance (0–100), classify every verified defect as `blocker` or `minor` mapped to its exact `G-X.Y` clause and pillar (`G-0`..`G-6` or `EXEC`), and return exact KPI metrics."
        ),
        schema=KPI_AUDIT_SCHEMA,
        role=f"Clean-Slate KPI Auditor ({tid})",
        type_name="zdp-kpi-auditor",
        workspace="inherit",
        model=review_model,
    )

    blockers = [f for f in res["findings"] if f["severity"] == "blocker"]
    minors = [f for f in res["findings"] if f["severity"] == "minor"]

    for f in res["findings"]:
        pil = f["pillar"]
        if pil in pillar_stats:
            pillar_stats[pil]["count"] += 1
            if f["severity"] == "blocker":
                pillar_stats[pil]["blockers"] += 1
            else:
                pillar_stats[pil]["minors"] += 1
            pillar_stats[pil]["tasks"].add(tid)
            pillar_stats[pil]["clauses"].add(f["guideline_clause"])
            if len(pillar_stats[pil]["fixes"]) < 3:
                pillar_stats[pil]["fixes"].append(f["required_fix"])
        all_findings.append({"task_id": tid, "source_kind": target["source_kind"], **f})

    audit_rows.append(
        {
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
            "golden_word_count": res["golden_word_count"],
            "top_gap_summary": res["top_gap_summary"],
        }
    )
    log(
        f"[{tid}] KPI Audit: score={res['compliance_score']}/100, tier={res['decision_tier']}, "
        f"blockers={len(blockers)}, minors={len(minors)}, lint={res['linter_passed']}"
    )

# Compute aggregate portfolio KPIs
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


PILLAR_NAMES = {
    "G-0": "G-0 Precedence & Deliverable Structure",
    "G-1": "G-1 Hardware, Backend & Scope (v6+, torch_tpu)",
    "G-2": "G-2 Golden Solution & Verification Record",
    "G-3": "G-3 Grounding JSON & Primary URIs",
    "G-4": "G-4 Rubric Schema, Atomicity & Non-Redundancy",
    "G-5": "G-5 Verification Checks (1–3) & Auto QC Lint",
    "G-6": "G-6 Technical & Prompt Rigor",
    "EXEC": "EXEC Autonomous Execution Invariant",
}

md = [
    "# Clean-Slate Multi-Output KPI Audit & Gap Analysis Report",
    "",
    f"- **Generated (UTC):** `{datetime.datetime.now(datetime.timezone.utc).isoformat()}`",
    f"- **Guidelines Audited Against:** `{guidelines_rel}` (`sha256:{guidelines_sha[:12]}`)",
    f"- **Source Scope:** `{source_mode}`",
    f"- **Outputs Audited:** `{total}` (each in a fresh, blind clean-slate Antigravity subagent)",
    "",
    "## Table 1 — Executive Portfolio KPIs",
    "",
    "| KPI Metric | Observed Value | Target |",
    "| :--- | :---: | :---: |",
    f"| Outputs Audited | `{total}` | — |",
    f"| Zero-Defect Rate (0 blockers, 0 minors) | **{pct(zero_defect_cnt, total)}** (`{zero_defect_cnt}/{total}`) | 100.0% |",
    f"| Unconditional Approval Rate | **{pct(uncond_cnt, total)}** (`{uncond_cnt}/{total}`) | 100.0% |",
    f"| Automated QC Linter Pass Rate (`G-5.4`) | **{pct(lint_pass_cnt, total)}** (`{lint_pass_cnt}/{total}`) | 100.0% |",
    f"| Autonomous Execution Verification Rate | **{pct(exec_pass_cnt, total)}** (`{exec_pass_cnt}/{total}`) | 100.0% |",
    f"| Mean Guideline Compliance Score | **{avg_score} / 100** | 100.0 |",
    f"| Total Blocker Defects | `{tot_blockers}` | 0 |",
    f"| Total Minor Defects | `{tot_minors}` | 0 |",
    f"| Hallucination Incidents | `{tot_halluc}` | 0 |",
    f"| Nexus KB Path Leaks (`G-2.10`) | `{tot_kb_leaks}` | 0 |",
    "",
    "## Table 2 — Per-Task Audit Scorecard",
    "",
    "| Task ID | Source | Decision Tier | Score | Lint | Exec | Blockers | Minors | Halluc. | KB Leaks | Prose Words | Top Gap |",
    "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
]

for r in audit_rows:
    lint_cell = "PASS" if r["linter_passed"] else f"FAIL({r['linter_error_count']})"
    md.append(
        f"| `{r['task_id']}` | `{r['source_kind']}` | **{r['decision_tier']}** | {r['compliance_score']}/100 | "
        f"{lint_cell} | "
        f"{'YES' if r['execution_verified'] else 'NO'} | {r['blocker_count']} | {r['minor_count']} | "
        f"{r['hallucination_count']} | {r['nexus_kb_leak_count']} | {r['golden_word_count']} | "
        f"{r['top_gap_summary'].replace('|', '/')} |"
    )

md.extend(
    [
        "",
        "## Table 3 — Gap Analysis by Guideline Pillar (`G-0` through `G-6`)",
        "",
        "| Guideline Pillar | Total Findings | Blockers | Minors | Affected Tasks | Violated Clauses | Priority Systemic Fix |",
        "| :--- | :---: | :---: | :---: | :--- | :--- | :--- |",
    ]
)

for pil in ("G-0", "G-1", "G-2", "G-3", "G-4", "G-5", "G-6", "EXEC"):
    st = pillar_stats[pil]
    tasks_str = ", ".join(sorted(st["tasks"])) or "—"
    clauses_str = ", ".join(sorted(st["clauses"])) or "—"
    fix_str = "; ".join(st["fixes"]).replace("|", "/") if st["fixes"] else "None — 100% compliant"
    md.append(
        f"| {PILLAR_NAMES[pil]} | {st['count']} | {st['blockers']} | {st['minors']} | "
        f"{tasks_str} | {clauses_str} | {fix_str} |"
    )

md.extend(
    [
        "",
        "## Table 4 — Complete Verified Defect Register",
        "",
        "| Task ID | Defect ID | Severity | Clause | File | Verbatim Excerpt | Required Fix |",
        "| :--- | :--- | :---: | :--- | :--- | :--- | :--- |",
    ]
)

for f in all_findings:
    md.append(
        f"| `{f['task_id']}` | `{f['defect_id']}` | **{f['severity'].upper()}** | `{f['guideline_clause']}` | "
        f"`{f['file_path']}` | `{f['quoted_excerpt'].replace('|', '/')[:100]}` | "
        f"{f['required_fix'].replace('|', '/')} |"
    )

if not all_findings:
    md.append("| — | — | — | — | — | Zero defects found across all audited outputs | — |")

report_payload = {
    "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "guidelines_sha256": guidelines_sha,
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
