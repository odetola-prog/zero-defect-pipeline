#!/usr/bin/env python3
"""Auto-generator for `COMMAND_GUIDE.md` and `COMMAND_REGISTRY.json`.

Dynamically introspects the live repository (`workflows/*.py`, `profiles/*`, `.agents/agents/*.md`,
`scripts/*.py`, `orchestrator/runner.py`, and `scripts/route_command.py`) to build:
  1. `COMMAND_GUIDE.md`      — Comprehensive GitHub-rendered command guide for Antigravity, Jetski, Gemini, and CLI.
  2. `COMMAND_REGISTRY.json` — Machine-readable catalog of every command, workflow, profile, agent, and NL intent.

Deterministic output (no volatile timestamps) so CI (`--check`) and GitHub Actions auto-commits stay clean.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.manage_tasks import discover_profiles
from scripts.route_command import INTENT_CATALOG, route_natural_language

WORKFLOW_SHORTCUT_MAP = {
    "csat_scout_workflow.py": "Run 0",
    "zero_defect_workflow.py": "Run 1",
    "external_review_workflow.py": "Run 2",
    "human_feedback_workflow.py": "Run 3",
    "clean_slate_kpi_audit.py": "Run 4",
    "manage_workspace_workflow.py": "Run 5–8",
}

CURATED_NL_EXAMPLES = [
    "Scout vllm-project/tpu-inference for a kernel optimization bug on CSAT162 and run 5 trials",
    "Draft a CSAT prompt for CSAT170 in manual mode so I can test it in AI Studio",
    "Build the golden solution and rubric for CSAT051",
    "Author and verify all tasks in orchestrator with fresh context",
    "Review the external author submission for CSAT301 in csat-review",
    "Triage the human feedback I pasted on CSAT051",
    "Run a clean-slate blind KPI audit on external csat-review submissions",
    "List all configured profiles",
    "Show all tasks in csat-authoring",
    "Refresh context everywhere and clear stale post-mortems",
    "Preview flushing old outputs for CSAT051 in golden-rubric",
    "Create new tasks CSAT201 and CSAT202 in csat-authoring",
    "Export pure-ASCII golden solution and tracker row for CSAT051",
    "Lint deliverables/golden-rubric/CSAT051/deliverable",
    "Check CSAT051 for AI slop and em dashes",
    "Run headless agy-cli pipeline on CSAT051 with docker litmus",
    "Run all unit tests in the repo",
    "Update the command guide",
]


def _scan_workflows(repo_root: Path) -> list[dict[str, Any]]:
    wf_dir = repo_root / "workflows"
    out: list[dict[str, Any]] = []
    if not wf_dir.is_dir():
        return out
    for wf in sorted(wf_dir.glob("*.py")):
        text = wf.read_text(encoding="utf-8", errors="replace")
        # Join contiguous leading comment lines (until a blank '#' line) as workflow title
        title_parts: list[str] = []
        for ln in text.splitlines():
            s = ln.strip()
            if s.startswith("#"):
                cand = s.lstrip("#").strip()
                if not cand:
                    if title_parts:
                        break
                    continue
                if not title_parts:
                    cand = cand.removeprefix("Antigravity Dynamic Workflow:").strip()
                title_parts.append(cand)
            else:
                break
        title = " ".join(title_parts) if title_parts else wf.stem
        # Extract all args.get("key", ...) keys in order of appearance
        arg_keys: list[str] = []
        seen: set[str] = set()
        for m in re.finditer(r'args\.get\(\s*["\']([A-Za-z0-9_]+)["\']', text):
            k = m.group(1)
            if k not in seen:
                seen.add(k)
                arg_keys.append(k)
        agents_used = sorted(set(re.findall(r'"(zdp-[a-z-]+)"', text)))
        out.append(
            {
                "file": f"workflows/{wf.name}",
                "name": wf.name,
                "shortcut": WORKFLOW_SHORTCUT_MAP.get(wf.name, "Workflow"),
                "title": title,
                "args": arg_keys,
                "agents_used": agents_used,
            }
        )
    return out


def _scan_profiles(repo_root: Path) -> list[dict[str, Any]]:
    raw = discover_profiles(repo_root)
    enriched: list[dict[str, Any]] = []
    for p in raw:
        p_dir = repo_root / "profiles" / p["profile"]
        g_text = (p_dir / "GUIDELINES.md").read_text(encoding="utf-8", errors="replace")
        clauses = sorted(set(re.findall(r"\b(G-\d+\.\d+)\b", g_text)))
        g_title = p["profile"]
        for ln in g_text.splitlines():
            if ln.strip().startswith("# "):
                g_title = ln.strip().lstrip("# ").strip()
                break
        enriched.append(
            {
                "profile": p["profile"],
                "title": g_title,
                "guidelines_path": p["guidelines_path"],
                "guidelines_clause_count": len(clauses),
                "has_linter": p["has_linter"],
                "linter_path": f"profiles/{p['profile']}/lint.py" if p["has_linter"] else "",
                "has_nominated_repos": (p_dir / "NOMINATED_REPOS.md").is_file(),
                "task_count": p["task_count"],
                "task_ids": p["task_ids"],
            }
        )
    return enriched


def _scan_agents(repo_root: Path) -> list[dict[str, Any]]:
    agents_dir = repo_root / ".agents" / "agents"
    out: list[dict[str, Any]] = []
    if not agents_dir.is_dir():
        return out
    for md in sorted(agents_dir.glob("*.md")):
        text = md.read_text(encoding="utf-8", errors="replace")
        parts = text.split("---\n", 2)
        fm = parts[1] if len(parts) == 3 else ""
        m_name = re.search(r"^name:\s*(.+)$", fm, flags=re.MULTILINE)
        m_desc = re.search(r"^description:\s*(.+)$", fm, flags=re.MULTILINE)
        tools = re.findall(r"^\s*-\s+([a-z_]+)\s*$", fm, flags=re.MULTILINE)
        out.append(
            {
                "name": m_name.group(1).strip() if m_name else md.stem,
                "file": f".agents/agents/{md.name}",
                "description": m_desc.group(1).strip().strip('"') if m_desc else "",
                "tools": tools,
            }
        )
    return out


def _first_docstring_line(py_path: Path) -> str:
    try:
        tree = ast.parse(py_path.read_text(encoding="utf-8", errors="replace"))
        doc = ast.get_docstring(tree) or ""
        return doc.splitlines()[0].strip() if doc else ""
    except Exception:
        return ""


def _scan_cli_scripts(repo_root: Path) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    scripts_dir = repo_root / "scripts"
    if scripts_dir.is_dir():
        for py in sorted(scripts_dir.glob("*.py")):
            if py.name.startswith("_") or py.name.startswith("hook_"):
                continue
            out.append(
                {
                    "path": f"scripts/{py.name}",
                    "summary": _first_docstring_line(py),
                }
            )
    runner_py = repo_root / "orchestrator" / "runner.py"
    if runner_py.is_file():
        out.append(
            {
                "path": "orchestrator/runner.py",
                "summary": _first_docstring_line(runner_py) or "9-stage Zero-Defect Pipeline CLI runner",
            }
        )
    return out


def build_registry(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    workflows = _scan_workflows(repo_root)
    profiles = _scan_profiles(repo_root)
    agents = _scan_agents(repo_root)
    cli_scripts = _scan_cli_scripts(repo_root)

    nl_demo_routes: list[dict[str, Any]] = []
    for ex in CURATED_NL_EXAMPLES:
        routed = route_natural_language(ex, repo_root=repo_root)
        nl_demo_routes.append(
            {
                "say": ex,
                "intent_id": routed["intent_id"],
                "shortcut": routed["shortcut"],
                "confidence": routed["confidence"],
                "antigravity_command": routed["antigravity_command"],
                "cli_command": routed["cli_command"],
            }
        )

    core_payload = {
        "schema_version": "1.0",
        "repository": "odetola-prog/zero-defect-pipeline",
        "generator": "scripts/generate_command_guide.py",
        "natural_language_router": "scripts/route_command.py",
        "profiles": profiles,
        "workflows": workflows,
        "agents": agents,
        "cli_scripts": cli_scripts,
        "intents": INTENT_CATALOG,
        "natural_language_examples": nl_demo_routes,
    }
    digest = hashlib.sha256(json.dumps(core_payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return {"inventory_fingerprint": digest, **core_payload}


def render_command_guide_markdown(registry: dict[str, Any]) -> str:
    profiles = registry["profiles"]
    workflows = registry["workflows"]
    agents = registry["agents"]
    intents = registry["intents"]
    nl_examples = registry["natural_language_examples"]

    lines: list[str] = [
        "# Comprehensive Command Guide and Natural-Language Reference",
        "",
        "<!-- AUTO-GENERATED by scripts/generate_command_guide.py. Run `python3 scripts/generate_command_guide.py` to refresh. -->",
        "",
        f"> **Auto-Synced Single Source of Truth on GitHub** (`inventory_fingerprint: {registry['inventory_fingerprint']}`)",
        "> Works across **Google Antigravity App**, **Jetski**, **Gemini CLI**, **Gemini Code Assist**, **Gemini Web**, and **any local terminal**.",
        "> Companion files: [`COMMAND_REGISTRY.json`](COMMAND_REGISTRY.json), [`SHORTCUTS.md`](SHORTCUTS.md), [`GEMINI.md`](GEMINI.md), and [`.agents/rules/no-ai-slop.md`](.agents/rules/no-ai-slop.md).",
        "",
        "---",
        "",
        "## 1. Plain-English Command Routing (Natural-Language Mode)",
        "",
        "You do not need to memorize flags or workflow paths. This repository includes:",
        "- **Antigravity and Jetski always-on rules:** `.agents/rules/natural-language-router.md`, `.agents/rules/shortcut-commands.md`, and `.agents/rules/no-ai-slop.md`",
        "- **Gemini CLI and Gemini context:** [`GEMINI.md`](GEMINI.md)",
        "- **Universal agent instructions:** [`AGENTS.md`](AGENTS.md)",
        "- **Deterministic zero-dependency router:** [`scripts/route_command.py`](scripts/route_command.py)",
        "",
        "Write your goal in **plain English** in Jetski, Antigravity, Gemini, or your terminal to select the exact workflow or CLI command.",
        "",
        "### Router Usage From Any Terminal or Agent",
        "```bash",
        '# Ask in plain English to print exact Antigravity/Jetski and Terminal/Gemini commands',
        'python3 scripts/route_command.py "scout vllm-project/tpu-inference for a kernel optimization bug on CSAT162 with 5 trials"',
        "",
        "# Machine-readable JSON output (used by Jetski, Gemini, and scripts)",
        'python3 scripts/route_command.py --json "review external submission CSAT301 in csat-review"',
        "",
        "# Execute safe CLI commands directly (destructive commands require --yes or 'preview')",
        'python3 scripts/route_command.py --run "list all tasks in golden-rubric"',
        'python3 scripts/route_command.py --run "preview flushing old outputs for CSAT051"',
        "```",
        "",
        "### Natural-Language Translation Table (Verified Examples)",
        "",
        "| Say This in Plain English | Mode | Exact Antigravity / Jetski Command | Terminal / Gemini CLI Equivalent |",
        "| :--- | :---: | :--- | :--- |",
    ]

    for row in nl_examples:
        say = row["say"].replace("|", "/")
        agy = f"`{row['antigravity_command']}`" if row["antigravity_command"] else "-"
        cli = f"`{row['cli_command']}`" if row["cli_command"] else "-"
        lines.append(f"| {say} | **{row['shortcut']}** | {agy} | {cli} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Master Shorthand Commands (`Run 0` to `Run 8`)",
            "",
            "| Shortcut | Purpose | Antigravity / Jetski Command | Safety |",
            "| :---: | :--- | :--- | :---: |",
        ]
    )

    for intent in intents:
        if not intent["shortcut"].startswith("Run "):
            continue
        first_ex = intent["nl_examples"][0] if intent.get("nl_examples") else intent["title"]
        sample_routed = route_natural_language(first_ex)
        cmd_disp = sample_routed["antigravity_command"]
        lines.append(
            f"| **`{intent['shortcut']}`** | **{intent['title']}:** {intent['description']} | `{cmd_disp}` | `{intent['safety']}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Dynamic Workflows (`workflows/*.py`, Auto-Discovered)",
            "",
            "| Shortcut | Workflow Script | Description | Runtime `args` Parameters | Subagents Invoked |",
            "| :---: | :--- | :--- | :--- | :--- |",
        ]
    )

    for wf in workflows:
        args_str = ", ".join(f"`{a}`" for a in wf["args"]) if wf["args"] else "-"
        ag_str = ", ".join(f"`{a}`" for a in wf["agents_used"]) if wf["agents_used"] else "*(CLI wrapper)*"
        title_clean = wf["title"].replace("|", "/").replace("\u2014", ":").replace(" \u2013 ", " to ")
        lines.append(f"| **{wf['shortcut']}** | `{wf['file']}` | {title_clean} | {args_str} | {ag_str} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Terminal, Linter, Export, and Headless CLI Reference",
            "",
            "### 4.1 Task and Workspace Management (`scripts/manage_tasks.py`)",
            "```bash",
            "# List all profiles and guidelines status",
            "python3 scripts/manage_tasks.py profiles",
            "",
            "# List all tasks across all profiles (or filter to one profile)",
            "python3 scripts/manage_tasks.py list",
            "python3 scripts/manage_tasks.py --profile csat-authoring list",
            "",
            "# Create new task folder(s) using that profile's TASK_TEMPLATE.md",
            "python3 scripts/manage_tasks.py --profile csat-authoring new CSAT201 CSAT202",
            "python3 scripts/manage_tasks.py --profile csat-review new CSAT301",
            "python3 scripts/manage_tasks.py --profile golden-rubric new CSAT052",
            "python3 scripts/manage_tasks.py --profile orchestrator new WS1_S06 PYRITE_S01",
            "",
            "# Refresh context and clear stale caches/post-mortems after editing GUIDELINES.md",
            "python3 scripts/manage_tasks.py refresh-context --clear-postmortems",
            "",
            "# Safe flushing (always add --dry-run first to preview)",
            "python3 scripts/manage_tasks.py --profile golden-rubric --dry-run flush-outputs CSAT051",
            "python3 scripts/manage_tasks.py --profile golden-rubric flush-outputs CSAT051",
            "python3 scripts/manage_tasks.py --profile csat-authoring flush-outputs --all",
            "python3 scripts/manage_tasks.py --profile csat-authoring flush-task CSAT099",
            "python3 scripts/manage_tasks.py flush-state",
            "python3 scripts/manage_tasks.py --dry-run reset-all",
            "```",
            "",
            "### 4.2 CSAT Repo Scouting, Nominated Repos, and Multi-Trial Stumping (`scripts/probe_baseline.py`)",
            "```bash",
            "# Inspect merged repo priority list (inline, then custom NOMINATED_REPOS.md, then built-in TPU catalog)",
            'python3 scripts/probe_baseline.py nominated-repos --file profiles/csat-authoring/NOMINATED_REPOS.md --inline "vllm-project/tpu-inference,jax-ml/jax/issues/43277"',
            "",
            "# Parse 1..10 pasted AI Studio trials from AI_STUDIO_TRIALS.md",
            "python3 scripts/probe_baseline.py parse-trials profiles/csat-authoring/tasks/CSAT161/AI_STUDIO_TRIALS.md",
            "",
            "# Optional stateless zero-tool Gemini REST API probes (requires GEMINI_API_KEY)",
            "python3 scripts/probe_baseline.py api-probe --prompt-file runs/csat-authoring/CSAT161/scout/round_01/prompt.txt --runs 5 --model gemini-2.5-flash",
            "```",
            "",
            "### 4.3 Golden Solution Pure-ASCII Exports, Anti-AI-Slop Linter, and Profile Linters",
            "```bash",
            "# Build pure-ASCII golden_solution.txt, score_summary.txt, tracker_aggregate.md, and tracker_row.tsv",
            "python3 scripts/build_golden_outputs.py profiles/golden-rubric/tasks/CSAT051/TASK.md deliverables/golden-rubric/CSAT051/deliverable",
            "",
            "# Check authored prose for em dashes, prose semicolons, arrows, stock contrasts, and AI slop",
            "python3 scripts/lint_no_ai_slop.py deliverables/golden-rubric/CSAT051/deliverable",
            "",
            "# Run deterministic QC linters (includes anti-AI-slop checks; exit code 0 means passed: true)",
            "python3 profiles/golden-rubric/lint.py --require-export-files deliverables/golden-rubric/CSAT051/deliverable",
            "python3 profiles/csat-authoring/lint.py deliverables/csat-authoring/<TASK_ID>/deliverable",
            "python3 profiles/csat-review/lint.py runs/csat-review/<TASK_ID>/external_review",
            "python3 profiles/orchestrator/lint.py deliverables/orchestrator/<TASK_ID>/deliverable",
            "```",
            "",
            "### 4.4 Headless Antigravity CLI Runner, OS Clean-Room Audit, and Tests",
            "```bash",
            "# Headless 9-stage pipeline using your regular Antigravity account (`agy login`, zero API key)",
            "python3 -m orchestrator.runner --mode agy-cli --guidelines profiles/golden-rubric/GUIDELINES.md --task profiles/golden-rubric/tasks/CSAT051/TASK.md",
            "",
            "# Same with Docker-isolated Stage 8 Blind Clean-Room Litmus",
            "python3 -m orchestrator.runner --mode agy-cli --docker-litmus --guidelines profiles/golden-rubric/GUIDELINES.md --task profiles/golden-rubric/tasks/CSAT051/TASK.md",
            "",
            "# Local 9-stage deterministic smoke-test dry run",
            "python3 -m orchestrator.runner --mode dry-run",
            "",
            "# OS-isolated Clean-Slate Blind KPI Audit across multiple outputs",
            "python3 scripts/run_clean_slate_audit_cli.py --source all",
            "",
            "# Export JSON schemas for `agy -p --json-schema`",
            "python3 -m schemas.export_json_schemas",
            "",
            "# Run complete unit, AST, hook, linter, anti-slop, and router test suite",
            "python3 -m unittest discover -s tests -v",
            "```",
            "",
            "---",
            "",
            "## 5. Configured Profiles (`profiles/`, Auto-Discovered)",
            "",
            "| Profile | Guidelines | Clauses | Linter | Special Files | Current Tasks |",
            "| :--- | :--- | :---: | :--- | :--- | :--- |",
        ]
    )

    for p in profiles:
        linter_cell = f"`{p['linter_path']}`" if p["has_linter"] else "-"
        special = "`NOMINATED_REPOS.md`, `AI_STUDIO_TRIALS.md`" if p["has_nominated_repos"] else "`TASK_TEMPLATE.md`"
        tasks_cell = ", ".join(f"`{t}`" for t in p["task_ids"]) if p["task_ids"] else "*(none yet)*"
        lines.append(
            f"| **`{p['profile']}`** | `{p['guidelines_path']}` | {p['guidelines_clause_count']} | {linter_cell} | {special} | {tasks_cell} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            f"## 6. Custom Subagents Roster (`.agents/agents/`, {len(agents)} Active Agents)",
            "",
            "| Subagent | Tools | Role and Purpose |",
            "| :--- | :--- | :--- |",
        ]
    )

    for ag in agents:
        tools_cell = ", ".join(f"`{t}`" for t in ag["tools"]) if ag["tools"] else "`[]` *(strictly tool-less)*"
        desc_clean = ag["description"].replace("|", "/")
        lines.append(f"| **`{ag['name']}`** | {tools_cell} | {desc_clean} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 7. Platform Quick-Start (Jetski, Antigravity App, Gemini CLI, Gemini Web)",
            "",
            "| Platform | How It Reads This Repo Automatically | How You Trigger Any Command |",
            "| :--- | :--- | :--- |",
            "| **Google Antigravity App / Jetski** | Auto-loads `.agents/rules/natural-language-router.md`, `.agents/rules/shortcut-commands.md`, `.agents/rules/no-ai-slop.md`, `.agents/agents/zdp-*.md`, and `AGENTS.md`. | Type **plain English** (for example, *\"Scout vllm-project/tpu-inference for CSAT162 with 5 runs\"*) or `/run-workflow Run 0` to `Run 8`. |",
            "| **Gemini CLI / Gemini Code Assist** | Auto-loads [`GEMINI.md`](GEMINI.md) at repo root, which instructs Gemini to run `python3 scripts/route_command.py \"<request>\" --json` and use [`COMMAND_GUIDE.md`](COMMAND_GUIDE.md). | Write plain English in Gemini CLI. Gemini resolves the exact command deterministically via `scripts/route_command.py`. |",
            "| **Gemini Web / AI Studio** | Attach or point to raw GitHub `COMMAND_GUIDE.md`, `GEMINI.md`, or `COMMAND_REGISTRY.json`. | Describe what you want in natural language. Gemini outputs the exact Antigravity/Jetski or terminal command to paste. |",
            "| **Local Terminal (macOS / Linux)** | Run `python3 scripts/route_command.py \"<anything in plain English>\"` (add `--run` to execute safe CLI commands directly). | Zero external dependencies (Python 3.10+ stdlib only). |",
            "",
            "---",
            "",
            "## 8. Automatic GitHub Synchronization (Zero-Drift Updates)",
            "",
            "Four safeguards keep this guide synchronized with the live repository on GitHub:",
            "",
            "1. **GitHub Actions Auto-Updater ([`.github/workflows/update-command-guide.yml`](.github/workflows/update-command-guide.yml)):** On every push to `main` touching `workflows/`, `scripts/`, `profiles/`, `.agents/`, or `orchestrator/` (and on manual *Actions / Update Command Guide* trigger), GitHub automatically runs `python3 scripts/generate_command_guide.py`, runs the full unit test suite, and commits updated `COMMAND_GUIDE.md` and `COMMAND_REGISTRY.json` back to `main`.",
            "2. **Automated Drift Test (`tests/test_command_guide_and_router.py`):** `python3 -m unittest discover -s tests -v` fails immediately if `COMMAND_GUIDE.md` or `COMMAND_REGISTRY.json` drifts from the live repo.",
            "3. **Antigravity, Jetski, and Gemini Rule Enforcement:** `.agents/rules/natural-language-router.md` and `GEMINI.md` instruct agents to run `python3 scripts/generate_command_guide.py` whenever they add or modify any workflow, profile, script, or subagent.",
            "4. **Optional Local Pre-Commit Hook:** Run `bash scripts/install_git_hooks.sh` once on your machine so every local `git commit` regenerates and stages `COMMAND_GUIDE.md` and `COMMAND_REGISTRY.json` before pushing.",
            "",
            "### Manual Refresh and Drift Check Commands",
            "```bash",
            "# Regenerate COMMAND_GUIDE.md and COMMAND_REGISTRY.json immediately",
            "python3 scripts/generate_command_guide.py",
            "",
            "# Check for drift without modifying files (exit 0 means fresh, exit 1 means stale)",
            "python3 scripts/generate_command_guide.py --check",
            "```",
            "",
        ]
    )

    return "\n".join(lines)


def generate_and_write(repo_root: Path = REPO_ROOT, check_only: bool = False) -> dict[str, Any]:
    registry = build_registry(repo_root)
    md_content = render_command_guide_markdown(registry)
    json_content = json.dumps(registry, indent=2) + "\n"

    guide_path = repo_root / "COMMAND_GUIDE.md"
    reg_path = repo_root / "COMMAND_REGISTRY.json"

    guide_cur = guide_path.read_text(encoding="utf-8") if guide_path.is_file() else ""
    reg_cur = reg_path.read_text(encoding="utf-8") if reg_path.is_file() else ""

    guide_changed = guide_cur != md_content
    reg_changed = reg_cur != json_content

    if not check_only:
        if guide_changed:
            guide_path.write_text(md_content, encoding="utf-8")
        if reg_changed:
            reg_path.write_text(json_content, encoding="utf-8")

    return {
        "check_only": check_only,
        "in_sync": not (guide_changed or reg_changed),
        "guide_changed": guide_changed,
        "registry_changed": reg_changed,
        "inventory_fingerprint": registry["inventory_fingerprint"],
        "counts": {
            "profiles": len(registry["profiles"]),
            "workflows": len(registry["workflows"]),
            "agents": len(registry["agents"]),
            "intents": len(registry["intents"]),
            "cli_scripts": len(registry["cli_scripts"]),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Auto-generate or verify COMMAND_GUIDE.md and COMMAND_REGISTRY.json from the live repo."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify files are up to date without writing (exits 1 if stale).",
    )
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    args = parser.parse_args(argv)

    res = generate_and_write(repo_root=Path(args.repo_root), check_only=args.check)
    print(json.dumps(res, indent=2))
    if args.check and not res["in_sync"]:
        print(
            "ERROR: COMMAND_GUIDE.md / COMMAND_REGISTRY.json are out of date. "
            "Run `python3 scripts/generate_command_guide.py` to sync.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
