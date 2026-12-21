#!/usr/bin/env python3
"""OS-Process Clean-Slate Multi-Output KPI Auditor using fresh `agy` CLI instances.

For every discovered deliverable (in `runs/<ID>/final_delivery/deliverable/` and/or
`tasks/<ID>/EXTERNAL_SUBMISSION/`), this script:
1. Creates a brand-new temporary OS directory containing ONLY `GUIDELINES.md`,
   `TASK.md`, `candidate/`, `scripts/lint_csat_deliverable.py`, and fail-closed hooks.
2. Launches a completely isolated `agy --sandbox --disable-slash-commands` OS process
   with zero shared conversation history or agent memory (uses your Antigravity login,
   no API key required).
3. Compiles the 4-table `runs/_kpi_audit/KPI_REPORT.md` & `KPI_REPORT.json`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

KPI_AUDIT_JSON_SCHEMA: dict[str, Any] = {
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
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "defect_id": {"type": "string"},
                    "severity": {"type": "string", "enum": ["blocker", "minor"]},
                    "guideline_clause": {"type": "string"},
                    "pillar": {
                        "type": "string",
                        "enum": ["G-0", "G-1", "G-2", "G-3", "G-4", "G-5", "G-6", "EXEC"],
                    },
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
            },
        },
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


def parse_guideline_pillars(guidelines_text: str) -> dict[str, str]:
    import re

    pillars: dict[str, str] = {}
    for m in re.finditer(r"^##\s+(\d+)\.\s+(.+?)\s*$", guidelines_text, flags=re.MULTILINE):
        pillars[f"G-{m.group(1)}"] = f"G-{m.group(1)} {m.group(2).strip()}"
    pillars["EXEC"] = "EXEC Autonomous Execution Invariant"
    return pillars


def discover_audit_targets(
    repo_root: Path,
    source_mode: str = "final_delivery",
    task_ids: set[str] | None = None,
    profile: str = "all",
) -> list[dict[str, Any]]:
    targets: list[dict[str, Any]] = []
    spaces: list[dict[str, Any]] = []
    profiles_dir = repo_root / "profiles"
    if profiles_dir.is_dir():
        for pdir in sorted(profiles_dir.iterdir()):
            if not pdir.is_dir() or pdir.name.startswith((".", "_")):
                continue
            if profile.lower() != "all" and pdir.name != profile:
                continue
            gpath = pdir / "GUIDELINES.md"
            if gpath.is_file():
                spaces.append(
                    {
                        "profile": pdir.name,
                        "guidelines_path": gpath,
                        "tasks_dir": pdir / "tasks",
                        "runs_dir": repo_root / "runs" / pdir.name,
                        "linter_path": pdir / "lint.py" if (pdir / "lint.py").is_file() else None,
                    }
                )
    if profile.lower() in ("all", "default", "root") and (repo_root / "inputs" / "GUIDELINES.md").is_file():
        spaces.append(
            {
                "profile": "default",
                "guidelines_path": repo_root / "inputs" / "GUIDELINES.md",
                "tasks_dir": repo_root / "tasks",
                "runs_dir": repo_root / "runs",
                "linter_path": repo_root / "scripts" / "lint_csat_deliverable.py",
            }
        )

    prof_names = {s["profile"] for s in spaces}
    for sp in spaces:
        pname = sp["profile"]
        if source_mode in ("final_delivery", "all") and sp["runs_dir"].is_dir():
            for child in sorted(sp["runs_dir"].iterdir()):
                if not child.is_dir() or child.name.startswith((".", "_")):
                    continue
                if pname == "default" and child.name in prof_names:
                    continue
                if task_ids is not None and child.name not in task_ids:
                    continue
                deliv = child / "final_delivery" / "deliverable"
                if deliv.is_dir() and any(not p.name.startswith(".") for p in deliv.iterdir()):
                    task_md = sp["tasks_dir"] / child.name / "TASK.md"
                    if not task_md.is_file():
                        task_md = repo_root / "inputs" / "TASK.md"
                    targets.append(
                        {
                            "profile": pname,
                            "task_id": child.name,
                            "source_kind": "final_delivery",
                            "candidate_dir": deliv,
                            "task_md": task_md,
                            "guidelines_path": sp["guidelines_path"],
                            "linter_path": sp["linter_path"],
                        }
                    )
        if source_mode in ("external", "all") and sp["tasks_dir"].is_dir():
            for child in sorted(sp["tasks_dir"].iterdir()):
                if not child.is_dir() or child.name.startswith((".", "_")):
                    continue
                if task_ids is not None and child.name not in task_ids:
                    continue
                ext_dir = child / "EXTERNAL_SUBMISSION"
                task_md = child / "TASK.md"
                if (
                    ext_dir.is_dir()
                    and task_md.is_file()
                    and any(not p.name.startswith(".") for p in ext_dir.iterdir())
                ):
                    targets.append(
                        {
                            "profile": pname,
                            "task_id": child.name,
                            "source_kind": "external_submission",
                            "candidate_dir": ext_dir,
                            "task_md": task_md,
                            "guidelines_path": sp["guidelines_path"],
                            "linter_path": sp["linter_path"],
                        }
                    )
    return targets


def stage_clean_os_sandbox(
    sandbox_dir: Path,
    guidelines_path: Path,
    task_md: Path,
    candidate_src: Path,
    repo_root: Path,
) -> None:
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(guidelines_path, sandbox_dir / "GUIDELINES.md")
    shutil.copy2(task_md, sandbox_dir / "TASK.md")
    cand_dst = sandbox_dir / "candidate"
    shutil.copytree(candidate_src, cand_dst)
    (sandbox_dir / "scratch").mkdir(exist_ok=True)
    scripts_dst = sandbox_dir / "scripts"
    scripts_dst.mkdir(exist_ok=True)
    for script_name in (
        "lint_csat_deliverable.py",
        "hook_pre_tool_guard.py",
        "hook_post_tool_log.py",
        "hook_stop_require_exec.py",
    ):
        src_script = repo_root / "scripts" / script_name
        if src_script.is_file():
            shutil.copy2(src_script, scripts_dst / script_name)
    hooks_src = repo_root / ".agents" / "hooks.json"
    if hooks_src.is_file():
        (sandbox_dir / ".agents").mkdir(exist_ok=True)
        shutil.copy2(hooks_src, sandbox_dir / ".agents" / "hooks.json")


def render_kpi_markdown(
    audit_rows: list[dict[str, Any]],
    all_findings: list[dict[str, Any]],
    guidelines_sha: str,
    source_mode: str,
) -> str:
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

    def pct(n: int, d: int) -> str:
        return f"{(100.0 * n / d):.1f}%" if d else "N/A"

    pillar_stats: dict[str, dict[str, Any]] = {
        p: {"count": 0, "blockers": 0, "minors": 0, "tasks": set(), "clauses": set(), "fixes": []}
        for p in PILLAR_NAMES
    }
    for f in all_findings:
        pil = f.get("pillar", "EXEC")
        if pil in pillar_stats:
            pillar_stats[pil]["count"] += 1
            if f.get("severity") == "blocker":
                pillar_stats[pil]["blockers"] += 1
            else:
                pillar_stats[pil]["minors"] += 1
            pillar_stats[pil]["tasks"].add(f["task_id"])
            pillar_stats[pil]["clauses"].add(f["guideline_clause"])
            if len(pillar_stats[pil]["fixes"]) < 3:
                pillar_stats[pil]["fixes"].append(f["required_fix"])

    lines = [
        "# Clean-Slate OS-Process KPI Audit & Gap Analysis Report",
        "",
        f"- **Generated (UTC):** `{dt.datetime.now(dt.timezone.utc).isoformat()}`",
        f"- **Guidelines SHA-256:** `{guidelines_sha[:12]}`",
        f"- **Source Scope:** `{source_mode}`",
        f"- **Outputs Audited:** `{total}` (fresh OS-isolated `agy` process per output)",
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
        lines.append(
            f"| `{r['task_id']}` | `{r['source_kind']}` | **{r['decision_tier']}** | {r['compliance_score']}/100 | "
            f"{lint_cell} | {'YES' if r['execution_verified'] else 'NO'} | {r['blocker_count']} | {r['minor_count']} | "
            f"{r['hallucination_count']} | {r['nexus_kb_leak_count']} | {r['golden_word_count']} | "
            f"{r['top_gap_summary'].replace('|', '/')} |"
        )

    lines.extend(
        [
            "",
            "## Table 3 — Gap Analysis by Guideline Pillar (`G-0` through `G-6`)",
            "",
            "| Guideline Pillar | Total Findings | Blockers | Minors | Affected Tasks | Violated Clauses | Priority Systemic Fix |",
            "| :--- | :---: | :---: | :---: | :--- | :--- | :--- |",
        ]
    )
    for pil, label in PILLAR_NAMES.items():
        st = pillar_stats[pil]
        lines.append(
            f"| {label} | {st['count']} | {st['blockers']} | {st['minors']} | "
            f"{', '.join(sorted(st['tasks'])) or '—'} | {', '.join(sorted(st['clauses'])) or '—'} | "
            f"{'; '.join(st['fixes']).replace('|', '/') if st['fixes'] else 'None — 100% compliant'} |"
        )

    lines.extend(
        [
            "",
            "## Table 4 — Complete Verified Defect Register",
            "",
            "| Task ID | Defect ID | Severity | Clause | File | Verbatim Excerpt | Required Fix |",
            "| :--- | :--- | :---: | :--- | :--- | :--- | :--- |",
        ]
    )
    for f in all_findings:
        lines.append(
            f"| `{f['task_id']}` | `{f['defect_id']}` | **{f['severity'].upper()}** | `{f['guideline_clause']}` | "
            f"`{f['file_path']}` | `{f['quoted_excerpt'].replace('|', '/')[:100]}` | "
            f"{f['required_fix'].replace('|', '/')} |"
        )
    if not all_findings:
        lines.append("| — | — | — | — | — | Zero defects found across all audited outputs | — |")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run separate OS-isolated clean-slate `agy` instances across multiple outputs and build KPI tables."
    )
    parser.add_argument("--source", choices=("final_delivery", "external", "all"), default="final_delivery")
    parser.add_argument("--task-ids", default="all", help="Comma-separated task IDs or 'all'.")
    parser.add_argument("--guidelines", default="inputs/GUIDELINES.md")
    parser.add_argument("--model", default="", help="Optional agy --model override; blank uses account default.")
    parser.add_argument("--effort", default="high", choices=("low", "medium", "high", "max"))
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args(argv)

    if shutil.which("agy") is None:
        print("ERROR: `agy` CLI not found on PATH. Inside Antigravity App, run `/run-workflow Run workflows/clean_slate_kpi_audit.py` instead.", file=sys.stderr)
        return 2

    guidelines_path = (REPO_ROOT / args.guidelines).resolve()
    guidelines_sha = hashlib.sha256(guidelines_path.read_bytes()).hexdigest()
    requested = None if args.task_ids.lower() == "all" else {t.strip() for t in args.task_ids.split(",") if t.strip()}
    targets = discover_audit_targets(REPO_ROOT, source_mode=args.source, task_ids=requested)

    if not targets:
        print("No deliverables found to audit.")
        return 0

    audit_rows: list[dict[str, Any]] = []
    all_findings: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="zdp_clean_slate_kpi_") as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        schema_file = tmp_root / "kpi_audit.schema.json"
        schema_file.write_text(json.dumps(KPI_AUDIT_JSON_SCHEMA, indent=2), encoding="utf-8")

        for target in targets:
            tid = target["task_id"]
            sb_dir = tmp_root / f"{tid}_{target['source_kind']}"
            stage_clean_os_sandbox(
                sandbox_dir=sb_dir,
                guidelines_path=guidelines_path,
                task_md=target["task_md"],
                candidate_src=target["candidate_dir"],
                repo_root=REPO_ROOT,
            )
            prompt = (
                "You are a strictly blind clean-slate technical auditor. Audit `candidate/` strictly against "
                "`GUIDELINES.md` and `TASK.md`. Never modify `candidate/`, `GUIDELINES.md`, or `TASK.md`. "
                "Use ONLY `scratch/` for temporary scripts. Run `python3 scripts/lint_csat_deliverable.py candidate` "
                "(if `rubric.json` or `grounding.json` exists), compile/run all `.py` files, verify word count, "
                "execute 5 audit passes + 3 read-aloud rounds, and output strict KPI JSON matching the schema."
            )
            cmd = [
                "agy",
                "--sandbox",
                "--disable-slash-commands",
                "--effort",
                args.effort,
                "--json-schema",
                str(schema_file),
                "-p",
                prompt,
            ]
            if args.model:
                cmd.extend(["--model", args.model])

            env = {
                **os.environ,
                "ZDP_WRITABLE_ROOTS": str((sb_dir / "scratch").resolve()),
                "ZDP_HOOK_AUDIT_LOG": str((sb_dir / ".audit.jsonl").resolve()),
            }
            proc = subprocess.run(
                cmd,
                cwd=str(sb_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=args.timeout,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Clean-slate agy CLI failed for {tid} (rc={proc.returncode}): {proc.stderr[:400]}")
            res = json.loads(proc.stdout)
            blockers = [f for f in res["findings"] if f["severity"] == "blocker"]
            minors = [f for f in res["findings"] if f["severity"] == "minor"]
            for f in res["findings"]:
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

    out_dir = REPO_ROOT / "runs" / "_kpi_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    md_text = render_kpi_markdown(audit_rows, all_findings, guidelines_sha, args.source)
    (out_dir / "KPI_REPORT.md").write_text(md_text, encoding="utf-8")
    (out_dir / "KPI_REPORT.json").write_text(
        json.dumps({"rows": audit_rows, "findings": all_findings}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {out_dir / 'KPI_REPORT.md'} ({len(audit_rows)} output(s) audited).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
