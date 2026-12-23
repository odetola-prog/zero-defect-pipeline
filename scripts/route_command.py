#!/usr/bin/env python3
"""Deterministic Natural-Language Command Router for Zero-Defect Pipeline.

Works everywhere: Antigravity App, Jetski, Gemini CLI, Gemini Code Assist, or any terminal.
Translates plain-English requests (or `Run 0`..`Run 8` shorthand) into exact:
  1. Antigravity / Jetski `/run-workflow ...` shorthand & explicit workflow commands
  2. Direct terminal CLI commands (`python3 scripts/...`, `python3 -m orchestrator.runner ...`)
  3. Structured JSON (`--json`) for AI agents to dispatch reliably with zero guesswork

Pure Python stdlib (zero external dependencies). Safe by default: never executes destructive
commands (`flush-task`, `reset-all`) without explicit `--yes`, offering `--dry-run` previews first.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.manage_tasks import discover_profiles, discover_tasks

# Single source of truth for all intents (also consumed by scripts/generate_command_guide.py)
INTENT_CATALOG: list[dict[str, Any]] = [
    {
        "id": "run_0_csat_scout",
        "shortcut": "Run 0",
        "title": "Autonomous CSAT Repo Scout, Multi-Trial Stumping & Auto-Hardening",
        "workflow": "workflows/csat_scout_workflow.py",
        "category": "Workflows (Antigravity / Jetski)",
        "safety": "workflow_launch",
        "description": (
            "Auto-creates a csat-authoring task, scouts nominated + curated TPU repos, drafts prompt & repro.py, "
            "runs 2-10 isolated baseline probes (or grades pasted AI_STUDIO_TRIALS.md runs), auto-hardens if solved, "
            "and runs all 9 adversarial review layers into tracked deliverables/csat-authoring/<ID>/."
        ),
        "nl_examples": [
            "Scout vllm-project/tpu-inference for a kernel optimization bug on CSAT162 and run 5 trials",
            "Find a TPU7x vulnerability in jax-ml/jax and harden it until it stumps the model for CSAT165",
            "Grade the 5 AI Studio runs I pasted for CSAT161 and send to all 9 reviewers if stumped",
            "Draft a CSAT prompt for CSAT170 in manual mode so I can test it in AI Studio myself",
        ],
    },
    {
        "id": "run_1_author_verify",
        "shortcut": "Run 1",
        "title": "Author & Verify Deliverable (9-Stage Zero-Defect Pipeline)",
        "workflow": "workflows/zero_defect_workflow.py",
        "category": "Workflows (Antigravity / Jetski)",
        "safety": "workflow_launch",
        "description": (
            "Runs the full 9-stage zero-defect pipeline (Author Phase A+B -> 6 Reviewer Tiers -> Blind Clean-Room "
            "Litmus -> Output Agent) across one or all tasks in a profile and mirrors verified output to deliverables/."
        ),
        "nl_examples": [
            "Build the golden solution, grounding, and rubric for CSAT051",
            "Run the 9-stage zero-defect authoring pipeline on all golden-rubric tasks",
            "Author and verify task WS1_S06 in the orchestrator profile with fresh context",
            "Run full authoring on CSAT201 in csat-authoring",
        ],
    },
    {
        "id": "run_2_external_review",
        "shortcut": "Run 2",
        "title": "Be the Reviewer (Audit External Author Submissions)",
        "workflow": "workflows/external_review_workflow.py",
        "category": "Workflows (Antigravity / Jetski)",
        "safety": "workflow_launch",
        "description": (
            "Audits external authors' work dropped in EXTERNAL_SUBMISSION/ without rewriting it, executes all code "
            "independently, and produces a 4-tier REVIEW_PACKET_FOR_AUTHOR.md (Unconditional Approval -> Blockers)."
        ),
        "nl_examples": [
            "Review the external author submission for CSAT301 in csat-review",
            "I want to be the reviewer for external golden-rubric submissions",
            "Audit external Harbor task submissions in orchestrator and write feedback for the author",
        ],
    },
    {
        "id": "run_3_human_feedback",
        "shortcut": "Run 3",
        "title": "Human Reviewer Feedback Triage (Agree / Partially Agree / Disagree)",
        "workflow": "workflows/human_feedback_workflow.py",
        "category": "Workflows (Antigravity / Jetski)",
        "safety": "workflow_launch",
        "description": (
            "Reads HUMAN_FEEDBACK.md, empirically verifies each human comment, decides AGREE / PARTIALLY_AGREE / "
            "DISAGREE with guideline proof, applies valid fixes, re-runs checks, and writes REVIEWER_RESPONSE.md."
        ),
        "nl_examples": [
            "Incorporate human reviewer feedback for CSAT051 in golden-rubric",
            "Check if we agree or disagree with the reviewer comments pasted in HUMAN_FEEDBACK.md for CSAT201",
            "Triage all human feedback across all profiles",
        ],
    },
    {
        "id": "run_4_kpi_audit",
        "shortcut": "Run 4",
        "title": "Clean-Slate Blind Multi-Output KPI Audit & Gap Analysis",
        "workflow": "workflows/clean_slate_kpi_audit.py",
        "category": "Workflows (Antigravity / Jetski)",
        "safety": "workflow_launch",
        "description": (
            "Spawns fresh blind clean-slate auditor instances per output across one or all profiles and produces "
            "4 KPI & pillar gap-analysis tables in runs/_kpi_audit/KPI_REPORT.md."
        ),
        "nl_examples": [
            "Run a clean-slate blind KPI audit on all golden-rubric outputs",
            "Generate gap analysis and KPI tables for external csat-review submissions",
            "Audit all generated outputs across every profile with full strictness",
        ],
    },
    {
        "id": "run_5_list",
        "shortcut": "Run 5",
        "title": "List Tasks & Workspace Status",
        "workflow": "workflows/manage_workspace_workflow.py",
        "cli": "python3 scripts/manage_tasks.py list",
        "category": "Workspace Management (Instant CLI + Workflow)",
        "safety": "safe_read",
        "description": "Lists tasks, SHA-256 hashes, extra instructions, feedback flags, and delivery status.",
        "nl_examples": [
            "List all tasks in the workspace",
            "Show me what tasks are in csat-authoring",
            "Check task status for golden-rubric",
        ],
    },
    {
        "id": "run_5_profiles",
        "shortcut": "Run 5 profiles",
        "title": "List All Configured Profiles",
        "workflow": "workflows/manage_workspace_workflow.py",
        "cli": "python3 scripts/manage_tasks.py profiles",
        "category": "Workspace Management (Instant CLI + Workflow)",
        "safety": "safe_read",
        "description": "Lists every configured profile under profiles/, its guidelines hash, linter, and task count.",
        "nl_examples": [
            "Show all configured profiles",
            "Which guideline profiles exist in this repo?",
        ],
    },
    {
        "id": "run_6_refresh",
        "shortcut": "Run 6",
        "title": "Refresh Context & Rebuild Guideline Manifest",
        "workflow": "workflows/manage_workspace_workflow.py",
        "cli": "python3 scripts/manage_tasks.py refresh-context --clear-postmortems",
        "category": "Workspace Management (Instant CLI + Workflow)",
        "safety": "safe_write_output",
        "description": "Clears stale cleanroom staging, hook logs, and old post-mortems, and re-hashes all GUIDELINES.md files.",
        "nl_examples": [
            "Refresh context everywhere and clear stale post-mortems",
            "Reload guidelines for csat-authoring after I updated GUIDELINES.md",
        ],
    },
    {
        "id": "run_7_flush_outputs",
        "shortcut": "Run 7",
        "title": "Flush Generated Outputs (Keeps TASK.md & GUIDELINES.md)",
        "workflow": "workflows/manage_workspace_workflow.py",
        "cli": "python3 scripts/manage_tasks.py flush-outputs",
        "category": "Workspace Management (Instant CLI + Workflow)",
        "safety": "destructive_confirm",
        "description": "Deletes generated outputs under runs/ for specific task(s) or all tasks while preserving TASK.md and GUIDELINES.md.",
        "nl_examples": [
            "Flush generated outputs for CSAT051 in golden-rubric",
            "Preview flushing all outputs in csat-authoring without deleting anything",
            "Clear old run outputs for WS1_S06 in orchestrator",
        ],
    },
    {
        "id": "run_7_flush_task",
        "shortcut": "Run 7 task",
        "title": "Delete Specific Task Folder(s) & Outputs",
        "workflow": "workflows/manage_workspace_workflow.py",
        "cli": "python3 scripts/manage_tasks.py flush-task",
        "category": "Workspace Management (Instant CLI + Workflow)",
        "safety": "destructive_confirm",
        "description": "Removes specified task folder(s) under profiles/<profile>/tasks/ AND their runs/ outputs.",
        "nl_examples": [
            "Delete task CSAT099 from csat-authoring",
            "Remove task folder WS1_S06 from orchestrator",
        ],
    },
    {
        "id": "run_7_flush_state",
        "shortcut": "Run 7 state",
        "title": "Flush Scorecards, Post-Mortems & Clean-Room State",
        "workflow": "workflows/manage_workspace_workflow.py",
        "cli": "python3 scripts/manage_tasks.py flush-state",
        "category": "Workspace Management (Instant CLI + Workflow)",
        "safety": "destructive_confirm",
        "description": "Clears scorecards, post-mortems, hook logs, and cleanroom_audit/ staging.",
        "nl_examples": [
            "Clear all scorecards and post-mortems",
            "Flush pipeline state",
        ],
    },
    {
        "id": "run_7_reset_all",
        "shortcut": "Run 7 reset",
        "title": "Reset All Runs & State (Keeps Guidelines & Tasks)",
        "workflow": "workflows/manage_workspace_workflow.py",
        "cli": "python3 scripts/manage_tasks.py reset-all",
        "category": "Workspace Management (Instant CLI + Workflow)",
        "safety": "destructive_confirm",
        "description": "Wipes all runs/, state/, cleanroom_audit/, and hook logs across profiles while protecting GUIDELINES.md and tasks/.",
        "nl_examples": [
            "Reset all outputs and state across the whole repo",
            "Preview reset all without deleting",
        ],
    },
    {
        "id": "run_8_new_task",
        "shortcut": "Run 8",
        "title": "Create New Task Folder(s) From Profile Template",
        "workflow": "workflows/manage_workspace_workflow.py",
        "cli": "python3 scripts/manage_tasks.py new",
        "category": "Workspace Management (Instant CLI + Workflow)",
        "safety": "safe_write_output",
        "description": "Scaffolds new task folder(s) with TASK.md, EXTRA_INSTRUCTIONS.md, HUMAN_FEEDBACK.md, EXTERNAL_SUBMISSION/ (and AI_STUDIO_TRIALS.md for csat-authoring).",
        "nl_examples": [
            "Create new task CSAT205 in csat-authoring",
            "Scaffold tasks CSAT301 and CSAT302 in csat-review",
            "Add new Harbor task WS1_S06 to orchestrator",
        ],
    },
    {
        "id": "cli_build_golden_exports",
        "shortcut": "CLI",
        "title": "Build Pure-ASCII Golden Exports (golden_solution.txt, score_summary.txt, tracker_aggregate.md, tracker_row.tsv)",
        "cli": "python3 scripts/build_golden_outputs.py",
        "category": "Standalone CLI Tools & Linters",
        "safety": "safe_write_output",
        "description": "Generates the 4 pure-ASCII, zero-LaTeX copy-paste files for a golden-rubric deliverable.",
        "nl_examples": [
            "Build the pure-ASCII golden solution, score summary, and tracker aggregate files for CSAT051",
            "Export tracker row TSV for CSAT051",
        ],
    },
    {
        "id": "cli_lint_deliverable",
        "shortcut": "CLI",
        "title": "Run Deterministic Profile QC Linter",
        "cli": "python3 profiles/<profile>/lint.py",
        "category": "Standalone CLI Tools & Linters",
        "safety": "safe_read",
        "description": "Runs machine-verifiable guideline and anti-AI-slop lint checks on a deliverable folder and returns pass/fail JSON.",
        "nl_examples": [
            "Lint deliverables/golden-rubric/CSAT051/deliverable",
            "Validate CSAT051 deliverable against golden-rubric guidelines",
            "Run the csat-authoring linter on deliverables/csat-authoring/CSAT161/deliverable",
        ],
    },
    {
        "id": "cli_lint_no_ai_slop",
        "shortcut": "CLI",
        "title": "Check Deliverables for AI Slop, Em Dashes, and Banned Prose Patterns",
        "cli": "python3 scripts/lint_no_ai_slop.py",
        "category": "Standalone CLI Tools & Linters",
        "safety": "safe_read",
        "description": "Scans authored Markdown and text prose for em dashes, prose semicolons, arrows, stock contrast formulas, and AI buzzword filler.",
        "nl_examples": [
            "Check CSAT051 for AI slop and em dashes",
            "Lint deliverables/golden-rubric/CSAT051/deliverable for AI slop",
            "Scan COMMAND_GUIDE.md for em dashes or banned prose patterns",
        ],
    },
    {
        "id": "cli_parse_trials",
        "shortcut": "CLI",
        "title": "Parse Pasted AI Studio Multi-Trial Log",
        "cli": "python3 scripts/probe_baseline.py parse-trials",
        "category": "Standalone CLI Tools & Linters",
        "safety": "safe_read",
        "description": "Parses Trial 1..10 from AI_STUDIO_TRIALS.md into clean structured JSON.",
        "nl_examples": [
            "Parse the AI Studio trials pasted for CSAT161",
            "Inspect trials in profiles/csat-authoring/tasks/CSAT161/AI_STUDIO_TRIALS.md",
        ],
    },
    {
        "id": "cli_nominated_repos",
        "shortcut": "CLI",
        "title": "Show Merged Nominated Repos + TPU Catalog Priority List",
        "cli": "python3 scripts/probe_baseline.py nominated-repos",
        "category": "Standalone CLI Tools & Linters",
        "safety": "safe_read",
        "description": "Shows the exact prioritized repo list (inline -> custom nominated -> built-in TPU catalog).",
        "nl_examples": [
            "Show my nominated repos list",
            "List nominated repos including huggingface/transformers",
        ],
    },
    {
        "id": "cli_agy_runner",
        "shortcut": "CLI",
        "title": "Run Headless Antigravity CLI 9-Stage Pipeline (--mode agy-cli)",
        "cli": "python3 -m orchestrator.runner --mode agy-cli",
        "category": "Headless Orchestrator & Testing",
        "safety": "workflow_launch",
        "description": "Spawns OS-isolated `agy -p` subprocesses per stage with fail-closed hooks and optional `--docker-litmus`.",
        "nl_examples": [
            "Run the headless agy CLI pipeline on CSAT051 with docker litmus",
            "Launch orchestrator runner in agy-cli mode",
        ],
    },
    {
        "id": "cli_dry_run",
        "shortcut": "CLI",
        "title": "Run Local 9-Stage Smoke-Test Dry Run",
        "cli": "python3 -m orchestrator.runner --mode dry-run",
        "category": "Headless Orchestrator & Testing",
        "safety": "safe_write_output",
        "description": "Executes the full 9-stage deterministic smoke test locally (including defect catch, penalty, and fix).",
        "nl_examples": [
            "Run a local smoke test dry run of the 9-stage pipeline",
            "Test the orchestrator runner in dry-run mode",
        ],
    },
    {
        "id": "cli_clean_slate_audit_os",
        "shortcut": "CLI",
        "title": "Run OS-Isolated Clean-Slate `agy` KPI Audit CLI",
        "cli": "python3 scripts/run_clean_slate_audit_cli.py",
        "category": "Headless Orchestrator & Testing",
        "safety": "workflow_launch",
        "description": "Spawns separate OS-sandboxed `agy` clean-room processes outside the repo and builds KPI tables.",
        "nl_examples": [
            "Run the OS-isolated clean-slate agy CLI audit across all outputs",
            "Run run_clean_slate_audit_cli on external submissions",
        ],
    },
    {
        "id": "cli_run_tests",
        "shortcut": "CLI",
        "title": "Run Complete Repository Unit Test Suite",
        "cli": "python3 -m unittest discover -s tests -v",
        "category": "Headless Orchestrator & Testing",
        "safety": "safe_read",
        "description": "Runs all unit, AST, linter, hook, profile, and E2E tests.",
        "nl_examples": [
            "Run all unit tests in the repo",
            "Verify the repository test suite passes",
        ],
    },
    {
        "id": "cli_update_command_guide",
        "shortcut": "CLI",
        "title": "Regenerate & Sync COMMAND_GUIDE.md + COMMAND_REGISTRY.json",
        "cli": "python3 scripts/generate_command_guide.py",
        "category": "Command Guide & GitHub Auto-Sync",
        "safety": "safe_write_output",
        "description": "Re-scans all workflows, profiles, scripts, and subagents and updates COMMAND_GUIDE.md + COMMAND_REGISTRY.json.",
        "nl_examples": [
            "Update the command guide and command registry",
            "Regenerate COMMAND_GUIDE.md so it reflects the latest repo changes",
            "Check if COMMAND_GUIDE.md is up to date",
        ],
    },
]

# Tokens that look like uppercase IDs or acronyms and must NEVER be mistaken for a task_id
NON_TASK_TOKENS = frozenset(
    {
        "API", "ASCII", "AST", "BF16", "CLI", "CPU", "CUDA", "CSV", "DMA", "DRY",
        "E2E", "FP8", "FSDP", "GKE", "GPU", "HBM", "HLO", "HTML", "ICI", "ID",
        "IDE", "INT4", "INT8", "JAX", "JSON", "KB", "KPI", "KPIS", "LDAP", "LLM",
        "LLO", "MD", "ML", "MLIR", "MXU", "NAN", "NL", "O0", "O1", "O2", "O3",
        "OOM", "OS", "P0", "PR", "PRS", "PY", "QA", "QC", "REPO", "REPOS", "RUN",
        "RUNS", "SC", "SDK", "SHA", "SHA256", "SIGABRT", "SMEM", "SPMD", "TC",
        "TEC", "TPU", "TPU7X", "TSV", "UID", "URL", "URLS", "V6E", "V7X", "VLLM",
        "VM", "VMEM", "XLA", "YAML", "ZDP", "ALL", "NEW", "OFF", "ON", "YES", "NO",
        "FOR", "AND", "THE", "WITH", "FROM", "INTO", "USE", "GET", "SET", "ADD",
        "AI", "STUDIO", "GUIDE", "COMMAND", "GITHUB", "JETSKI", "GEMINI",
    }
)

LOCAL_PATH_PREFIXES = (
    "profiles/", "runs/", "deliverables/", "scripts/", "workflows/",
    "orchestrator/", "inputs/", "tasks/", "tests/", "state/", "prompts/",
    "schemas/", "examples/", ".agents/", ".github/",
)

TASK_ID_PATTERN = re.compile(
    r"\b((?:[A-Z][A-Za-z]+-)?[A-Z]{2,}[A-Z0-9]*[_-]?\d+[A-Za-z0-9._-]*|[A-Z]+_\d+[A-Za-z0-9._-]*)\b"
)
GITHUB_URL_RE = re.compile(r"https?://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/[^\s,\"')>]+)?")
GITHUB_SHORT_RE = re.compile(r"(?<![A-Za-z0-9_./:-])([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/(?:issues|pull)/\d+)?)")
LOCAL_PATH_RE = re.compile(
    r"\b((?:profiles|deliverables|runs|inputs|tasks|scripts|workflows)/[A-Za-z0-9_./-]+)"
)


def _available_profiles(repo_root: Path) -> list[str]:
    return [p["profile"] for p in discover_profiles(repo_root)]


def _known_task_ids(repo_root: Path) -> dict[str, list[str]]:
    """Map task_id -> list of profiles containing that task_id."""
    mapping: dict[str, list[str]] = {}
    for prof in _available_profiles(repo_root):
        for t in discover_tasks(repo_root=repo_root, profile=prof):
            mapping.setdefault(t["task_id"], []).append(prof)
    return mapping


def _extract_entities(text: str, repo_root: Path) -> dict[str, Any]:
    lower = text.lower()
    profiles = _available_profiles(repo_root)
    known_tasks = _known_task_ids(repo_root)

    # 1. Explicit local file paths
    local_paths = LOCAL_PATH_RE.findall(text)

    # 2. Repos (URLs first, then owner/repo shorthand excluding local paths)
    repos: list[str] = []
    seen_repos: set[str] = set()
    for url in GITHUB_URL_RE.findall(text):
        clean_url = url.rstrip(".,;:)")
        if clean_url.lower() not in seen_repos:
            seen_repos.add(clean_url.lower())
            repos.append(clean_url)
    # Remove matched URLs and local paths before scanning owner/repo shorthand
    stripped_for_short = GITHUB_URL_RE.sub(" ", text)
    for lp in local_paths:
        stripped_for_short = stripped_for_short.replace(lp, " ")
    for short in GITHUB_SHORT_RE.findall(stripped_for_short):
        if any(short.startswith(pref) for pref in LOCAL_PATH_PREFIXES):
            continue
        if short.lower() in ("a/b", "yes/no", "agree/disagree", "v6e/v7x", "tpu7x/v7x", "o2/o3", "final/external"):
            continue
        if short.endswith((".py", ".md", ".json", ".tsv", ".txt", ".yml", ".yaml")):
            continue
        norm = f"https://github.com/{short}"
        if norm.lower() not in seen_repos:
            seen_repos.add(norm.lower())
            repos.append(short)

    # 3. Profile detection (explicit folder name first, then natural-language aliases)
    profile = ""
    for p in profiles:
        if re.search(rf"\b{re.escape(p)}\b", lower):
            profile = p
            break
    if not profile:
        if any(k in lower for k in ("csat review", "review csat", "peer review csat", "external csat")):
            profile = "csat-review"
        elif any(k in lower for k in ("golden solution", "golden-rubric", "rubric", "grounding", "tracker aggregate", "tracker row", "pure ascii", "pure-ascii", "score summary")):
            profile = "golden-rubric"
        elif any(k in lower for k in ("harbor", "orchestrator", "pyrite", "ws1", "ws6", "roofline eval", "quantization eval", "flag optimization")):
            profile = "orchestrator"
        elif any(k in lower for k in ("csat authoring", "author csat", "csat prompt", "stump", "scout", "ai studio", "nominated repo", "vulnerability")):
            profile = "csat-authoring"
        elif re.search(r"\b(all profiles|every profile|across profiles|whole repo)\b", lower):
            profile = "all"

    # 4. Task ID extraction (known tasks first, then uppercase alphanumeric task-ID tokens)
    # Remove URLs and local paths first so issue numbers / paths aren't confused
    scrubbed = GITHUB_URL_RE.sub(" ", text)
    for lp in local_paths:
        # Still extract task_id embedded inside profiles/<p>/tasks/<ID>/ or deliverables/<p>/<ID>/
        m_emb = re.search(r"(?:tasks|deliverables/[^/]+|runs/[^/]+)/([A-Za-z0-9][A-Za-z0-9._-]*)", lp)
        if m_emb and m_emb.group(1) not in ("deliverable", "final_delivery", "scout"):
            scrubbed += f" {m_emb.group(1)}"
        scrubbed = scrubbed.replace(lp, " ")

    task_ids: list[str] = []
    seen_tids: set[str] = set()
    # First check exact known tasks in repo (longest first to avoid prefix/substring collisions)
    remaining_for_regex = scrubbed
    for known_tid in sorted(known_tasks.keys(), key=len, reverse=True):
        pat = re.compile(rf"(?<![A-Za-z0-9._-]){re.escape(known_tid)}(?![A-Za-z0-9._-])", flags=re.IGNORECASE)
        if pat.search(remaining_for_regex):
            if known_tid.upper() not in seen_tids:
                seen_tids.add(known_tid.upper())
                task_ids.append(known_tid)
            remaining_for_regex = pat.sub(" ", remaining_for_regex)
    # Then extract newly named task IDs (e.g., CSAT162, Pre-CSAT068_Train2, WS1_S06, ORCH001)
    for m in TASK_ID_PATTERN.finditer(remaining_for_regex):
        tok = m.group(1)
        if tok.upper() in NON_TASK_TOKENS or tok.upper() in seen_tids:
            continue
        # Skip version strings like V2, V6E, V7X, V0.1
        if re.match(r"^V\d", tok, flags=re.IGNORECASE):
            continue
        seen_tids.add(tok.upper())
        task_ids.append(tok)

    # Infer profile from known task if profile wasn't stated explicitly
    if not profile and len(task_ids) == 1 and task_ids[0] in known_tasks:
        profs_for_task = known_tasks[task_ids[0]]
        if len(profs_for_task) == 1:
            profile = profs_for_task[0]

    # 5. Category & subcategory (for Run 0)
    category = ""
    if any(k in lower for k in ("kernel optimization", "kernel optimisation", "kernel opt")):
        category = "Kernel optimization"
    elif any(k in lower for k in ("tpu knowledge", "knowledge q&a", "knowledge qa")):
        category = "TPU Knowledge Q&A"
    elif any(k in lower for k in ("gpu kernel", "cuda to pytorch", "triton to pytorch", "pytorch api conversion", "pytorch conversion")):
        category = "GPU Kernel to PyTorch API conversion"
    elif any(k in lower for k in ("hardware profiling", "profiling and debugging", "debugging bug", "compiler bug")):
        category = "Hardware profiling and debugging"

    m_subcat = re.search(r'subcategory\s*=\s*["\']([^"\']+)["\']', text, flags=re.IGNORECASE)
    subcategory = m_subcat.group(1).strip() if m_subcat else ""

    # 6. Numeric parameters & flags
    probe_runs: int | None = None
    m_runs = re.search(
        r"\b(?:runs|probe_runs)\s*=\s*(\d+)|\b(\d+)\s*(?:trials?|runs?|probes?|attempts?|times)\b",
        lower,
    )
    if m_runs:
        raw_n = int(m_runs.group(1) or m_runs.group(2))
        probe_runs = max(1, min(10, raw_n))

    max_harden_rounds: int | None = None
    m_rounds = re.search(r"\b(?:rounds|max_harden_rounds)\s*=\s*(\d+)|\b(\d+)\s*(?:harden(?:ing)?\s+rounds?|rounds?)\b", lower)
    if m_rounds:
        max_harden_rounds = max(1, min(6, int(m_rounds.group(1) or m_rounds.group(2))))

    manual_mode = bool(
        re.search(r"\b(manual|manual mode|pause for ai studio|auto_probe\s*=\s*false|i will paste|don'?t auto[- ]?probe)\b", lower)
    )
    probe_mode = "gemini_api" if re.search(r"\b(gemini[_ ]api|use api key|stateless api)\b", lower) else "antigravity"
    has_code = ""
    m_hc = re.search(r"\bhas_code\s*=\s*(yes|no|auto)\b", lower)
    if m_hc:
        has_code = m_hc.group(1)
    elif "without code" in lower or "no code" in lower:
        has_code = "no"
    elif "with code" in lower:
        has_code = "yes"

    dry_run = bool(re.search(r"\b(dry[- ]?run|preview|without deleting|simulate)\b", lower))
    refresh_context = bool(re.search(r"\b(fresh|refresh(?: context)?|clear cache)\b", lower))
    docker_litmus = bool(re.search(r"\b(docker|docker[- ]?litmus)\b", lower))
    check_only = bool(re.search(r"\b(check|verify|up to date|stale|drift)\b", lower))
    no_review = bool(re.search(r"\b(no_review|skip review|scout only|without 9[- ]stage)\b", lower))

    kpi_source = "final_delivery"
    if re.search(r"\bexternal\b", lower):
        kpi_source = "external"
    elif re.search(r"\b(both|all outputs|final and external)\b", lower):
        kpi_source = "all"

    root_files = re.findall(r"(?<![A-Za-z0-9_/-])([A-Za-z0-9_.-]+\.(?:md|txt))\b", text)

    return {
        "profile": profile,
        "task_ids": task_ids,
        "repos": repos,
        "local_paths": local_paths,
        "root_files": root_files,
        "category": category,
        "subcategory": subcategory,
        "probe_runs": probe_runs,
        "max_harden_rounds": max_harden_rounds,
        "manual_mode": manual_mode,
        "probe_mode": probe_mode,
        "has_code": has_code,
        "dry_run": dry_run,
        "refresh_context": refresh_context,
        "docker_litmus": docker_litmus,
        "check_only": check_only,
        "no_review": no_review,
        "kpi_source": kpi_source,
    }


def _match_explicit_shortcut(text: str) -> str | None:
    """Detect explicit `Run 0`..`Run 8` shorthand commands."""
    m = re.match(r"^\s*(?:/run-workflow\s+)?run\s+([0-8])\b(.*)$", text.strip(), flags=re.IGNORECASE)
    if not m:
        return None
    num = int(m.group(1))
    rest = m.group(2).lower()
    if num == 0:
        return "run_0_csat_scout"
    if num == 1:
        return "run_1_author_verify"
    if num == 2:
        return "run_2_external_review"
    if num == 3:
        return "run_3_human_feedback"
    if num == 4:
        return "run_4_kpi_audit"
    if num == 5:
        return "run_5_profiles" if re.search(r"\bprofiles\b", rest) else "run_5_list"
    if num == 6:
        return "run_6_refresh"
    if num == 7:
        if re.search(r"\breset\b", rest):
            return "run_7_reset_all"
        if re.search(r"\bstate\b", rest):
            return "run_7_flush_state"
        if re.search(r"\btask\b", rest):
            return "run_7_flush_task"
        return "run_7_flush_outputs"
    if num == 8:
        return "run_8_new_task"
    return None


def _score_intents(text: str, ent: dict[str, Any]) -> list[tuple[float, str]]:
    lower = text.lower()
    scores: dict[str, float] = {item["id"]: 0.0 for item in INTENT_CATALOG}

    def bump(intent_id: str, pts: float) -> None:
        scores[intent_id] = scores.get(intent_id, 0.0) + pts

    # --- Command Guide / Registry ---
    if any(k in lower for k in ("command guide", "command_guide", "command registry", "regenerate guide", "update guide", "sync guide", "update commands")):
        bump("cli_update_command_guide", 10.0)

    # --- Tests ---
    if any(k in lower for k in ("unit test", "unittest", "test suite", "run tests", "run all tests")):
        bump("cli_run_tests", 9.0)

    # --- Pure-ASCII Golden Export Builder ---
    if any(k in lower for k in ("pure ascii", "pure-ascii", "golden_solution.txt", "score_summary.txt", "tracker_aggregate", "tracker aggregate", "tracker_row", "tracker row", "tracker tsv", "export golden", "build golden output", "build_golden_outputs")):
        bump("cli_build_golden_exports", 10.0)

    # --- Anti-AI-Slop Prose Linter ---
    if any(k in lower for k in ("ai slop", "ai-slop", "no-slop", "em dash", "em-dash", "em dashes", "lint_no_ai_slop", "banned prose", "slop check")):
        bump("cli_lint_no_ai_slop", 13.0)

    # --- Linter ---
    if (
        re.search(r"\b(lint|linter|lint\.py|validate deliverable|qc check|check deliverable)\b", lower)
        or re.search(r"\bvalidate\b.{0,35}\bdeliverables?\b", lower)
    ) and not any(k in lower for k in ("ai slop", "ai-slop", "no-slop", "em dash", "em-dash", "em dashes", "lint_no_ai_slop")):
        bump("cli_lint_deliverable", 9.5)

    # --- Probe baseline helpers ---
    if (
        any(k in lower for k in ("parse trials", "parse-trials", "inspect trials", "parse ai studio"))
        or re.search(r"\b(parse|inspect)\b.{0,30}\btrials?\b", lower)
    ):
        bump("cli_parse_trials", 12.0)
    if any(k in lower for k in ("nominated repo", "nominated_repos", "show nominated", "list nominated")):
        if not any(k in lower for k in ("scout", "stump", "harden", "draft", "find bug", "vulnerability")):
            bump("cli_nominated_repos", 9.0)

    # --- Headless CLI Runner / Dry Run / OS Clean-Slate CLI ---
    if any(k in lower for k in ("dry run", "dry-run", "smoke test")) and any(k in lower for k in ("pipeline", "orchestrator", "9-stage", "runner")):
        bump("cli_dry_run", 10.0)
    if any(k in lower for k in ("run_clean_slate_audit_cli", "os-isolated", "os isolated", "separate agy")):
        bump("cli_clean_slate_audit_os", 12.0)
    if any(k in lower for k in ("agy-cli", "agy cli", "headless cli", "orchestrator.runner", "docker litmus", "docker-litmus")) and not any(
        k in lower for k in ("os-isolated", "os isolated", "clean-slate", "clean slate", "kpi", "run_clean_slate_audit_cli")
    ):
        bump("cli_agy_runner", 10.0)

    # --- Run 0: CSAT Repo Scout + Multi-Trial Stumping + Auto-Hardening ---
    if any(k in lower for k in ("scout", "mine repo", "inspect repo", "stump", "harden", "auto-harden", "ai_studio_trials", "ai studio", "vulnerability", "vulnerabilities", "multi-trial", "baseline probe")) and not re.search(r"\b(parse|inspect)\b.{0,30}\btrials?\b", lower):
        bump("run_0_csat_scout", 7.0)
    if ent["repos"] and not any(k in lower for k in ("show nominated", "list nominated")):
        bump("run_0_csat_scout", 5.0)
    if ent["probe_runs"] is not None or ent["manual_mode"] or ent["max_harden_rounds"] is not None:
        bump("run_0_csat_scout", 4.0)
    if ent["category"]:
        bump("run_0_csat_scout", 3.0)

    # --- Run 2: External Author Review ("Be the Reviewer") ---
    if (
        any(k in lower for k in ("be the reviewer", "external author", "external submission", "external_submission", "review someone else", "authored by other", "peer review", "review packet", "send back", "changes requested", "conditional approval", "feedback for the author"))
        or re.search(r"\bexternal\b.{0,40}\b(?:submissions?|deliverables?|prompts?|work|authors?)\b", lower)
    ):
        bump("run_2_external_review", 9.0)
    if re.search(r"\breview\b", lower) and not any(k in lower for k in ("human feedback", "feedback", "kpi", "clean slate", "clean-slate", "incorporate")):
        bump("run_2_external_review", 4.0)
    if ent["profile"] == "csat-review" and not any(k in lower for k in ("create", "new task", "scaffold", "flush", "delete", "list", "kpi", "audit")):
        bump("run_2_external_review", 4.0)

    # --- Run 3: Human Feedback Triage ---
    if any(k in lower for k in ("human feedback", "human_feedback", "reviewer feedback", "reviewer comments", "agree or disagree", "agree/disagree", "incorporate feedback", "triage feedback", "disagree with reviewer", "address feedback")):
        bump("run_3_human_feedback", 10.0)

    # --- Run 4: Clean-Slate Blind Multi-Output KPI Audit ---
    if (
        any(k in lower for k in ("clean slate", "clean-slate", "kpi", "gap analysis", "table of kpi", "kpi report", "blind audit", "multi-output audit", "portfolio audit"))
        or re.search(r"\baudit\b.{0,50}\b(?:outputs?|deliverables?|strictness|every profile|all profiles)\b", lower)
    ):
        bump("run_4_kpi_audit", 10.0)

    # --- Run 1: Author & Verify (9-Stage Pipeline) ---
    if any(k in lower for k in ("9-stage", "nine-stage", "zero-defect", "author and verify", "full authoring", "authoring pipeline", "golden solution", "write rubric", "generate golden", "build golden", "solve task", "run pipeline")):
        bump("run_1_author_verify", 7.0)
    if (
        re.search(r"(?<!\bthe\s)(?<!\bfor\s)(?<!\bexternal\s)\b(author(?:ing)?|generate|solve|build|produce)\b", lower)
        and not any(
            k in lower for k in ("new task", "task folder", "command guide", "pure ascii", "pure-ascii", "tracker", "kpi", "scout", "stump", "manual mode", "ai studio", "for the author", "external")
        )
    ):
        bump("run_1_author_verify", 4.5)
    if ent["profile"] in ("golden-rubric", "orchestrator") and not any(
        k in lower for k in ("review", "external", "feedback", "kpi", "audit", "flush", "delete", "clear", "reset", "list", "new", "create", "scaffold", "lint", "ascii", "tracker", "refresh")
    ):
        bump("run_1_author_verify", 2.5)

    # --- Run 5: List / Profiles ---
    if re.search(r"\b(list|show|what|which|status|inventory)\b", lower):
        if re.search(r"\bprofiles?\b", lower) and not re.search(r"\btasks?\b", lower):
            bump("run_5_profiles", 9.0)
        elif re.search(r"\b(tasks?|workspace|status)\b", lower) and not any(k in lower for k in ("new task", "create task", "delete task", "flush")):
            bump("run_5_list", 8.5)

    # --- Run 6: Refresh Context ---
    if any(k in lower for k in ("refresh context", "reload guidelines", "rebuild manifest", "clear stale", "context refresh", "refresh everything")):
        bump("run_6_refresh", 10.0)

    # --- Run 7: Flush / Clear / Delete / Reset ---
    if any(k in lower for k in ("reset all", "reset everything", "wipe everything", "clear all outputs and state")):
        bump("run_7_reset_all", 10.5)
    if (
        any(k in lower for k in ("flush state", "clear state", "flush-state", "reset state"))
        or (
            re.search(r"\b(clear|flush|reset|wipe|delete)\b", lower)
            and re.search(r"\b(scorecards?|post[- ]?mortems?|pipeline state)\b", lower)
            and not re.search(r"\b(refresh|reload)\b", lower)
        )
    ):
        bump("run_7_flush_state", 10.0)
    if (
        any(k in lower for k in ("delete task", "remove task", "flush task", "flush-task", "delete the task", "remove task folder"))
        or re.search(r"\b(delete|remove)\s+(?:the\s+)?task(?:\s+folder)?\b", lower)
    ):
        bump("run_7_flush_task", 10.0)
    if any(k in lower for k in ("flush", "clear outputs", "clear solution", "wipe runs", "delete outputs", "clean outputs", "flush-outputs", "clear old run")):
        bump("run_7_flush_outputs", 8.0)

    # --- Run 8: Create / Scaffold New Task ---
    if any(k in lower for k in ("new task", "create task", "create a task", "scaffold", "add task", "make task", "new slot", "create folder", "new tasks", "create tasks", "add new")):
        bump("run_8_new_task", 9.5)

    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [(score, iid) for iid, score in ranked]


def _quote_arg(val: str) -> str:
    escaped = val.replace('"', '\\"')
    return f'"{escaped}"' if (" " in val or "," in val or "/" in val or ":" in val) else val


def _build_commands(intent_id: str, ent: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    prof = ent["profile"]
    tids = ent["task_ids"]
    tid_csv = ",".join(tids)
    first_tid = tids[0] if tids else ""
    repos_csv = ",".join(ent["repos"])

    antigravity_cmd = ""
    explicit_wf_cmd = ""
    cli_cmd = ""
    notes: list[str] = []

    if intent_id == "run_0_csat_scout":
        tid = first_tid or "CSAT161"
        parts = ["/run-workflow", "Run 0", tid]
        wf_args = [f'task_id="{tid}"']
        if repos_csv:
            parts.append(f'repos="{repos_csv}"')
            wf_args.append(f'repos="{repos_csv}"')
        if ent["category"]:
            parts.append(f'category="{ent["category"]}"')
            wf_args.append(f'category="{ent["category"]}"')
        if ent["subcategory"]:
            parts.append(f'subcategory="{ent["subcategory"]}"')
            wf_args.append(f'subcategory="{ent["subcategory"]}"')
        if ent["has_code"]:
            parts.append(f'has_code={ent["has_code"]}')
            wf_args.append(f'has_code="{ent["has_code"]}"')
        if ent["probe_runs"] is not None:
            parts.append(f'runs={ent["probe_runs"]}')
            wf_args.append(f'probe_runs={ent["probe_runs"]}')
        if ent["max_harden_rounds"] is not None:
            parts.append(f'rounds={ent["max_harden_rounds"]}')
            wf_args.append(f'max_harden_rounds={ent["max_harden_rounds"]}')
        if ent["manual_mode"]:
            parts.append("manual")
            wf_args.append("auto_probe=false")
        if ent["probe_mode"] == "gemini_api":
            parts.append("probe_mode=gemini_api")
            wf_args.append('probe_mode="gemini_api"')
        if ent["no_review"]:
            parts.append("no_review")
            wf_args.append("run_full_pipeline=false")
        antigravity_cmd = " ".join(parts)
        explicit_wf_cmd = f"/run-workflow Run workflows/csat_scout_workflow.py with {', '.join(wf_args)}"
        cli_cmd = (
            f"python3 scripts/probe_baseline.py nominated-repos --file profiles/csat-authoring/NOMINATED_REPOS.md"
            + (f" --inline {shlex.quote(repos_csv)}" if repos_csv else "")
        )
        if not first_tid:
            notes.append("No task ID detected — defaulted placeholder to CSAT161 (replace with your UID).")

    elif intent_id == "run_1_author_verify":
        target_prof = prof if prof and prof != "all" else "golden-rubric"
        parts = ["/run-workflow", "Run 1", target_prof]
        wf_args = [f'profile="{target_prof}"']
        if tid_csv:
            parts.append(tid_csv)
            wf_args.append(f'task_ids="{tid_csv}"')
        if ent["refresh_context"]:
            parts.append("fresh")
            wf_args.append("refresh_context=true")
        antigravity_cmd = " ".join(parts)
        explicit_wf_cmd = f"/run-workflow Run workflows/zero_defect_workflow.py with {', '.join(wf_args)}"
        fallback_tid = "CSAT051" if target_prof == "golden-rubric" else "<TASK_ID>"
        task_path = f"profiles/{target_prof}/tasks/{first_tid or fallback_tid}/TASK.md"
        cli_cmd = (
            f"python3 -m orchestrator.runner --mode agy-cli "
            f"--guidelines profiles/{target_prof}/GUIDELINES.md --task {task_path}"
        )

    elif intent_id == "run_2_external_review":
        target_prof = prof or "all"
        parts = ["/run-workflow", "Run 2"]
        wf_args = [f'profile="{target_prof}"']
        if target_prof != "all":
            parts.append(target_prof)
        if tid_csv:
            parts.append(tid_csv)
            wf_args.append(f'task_ids="{tid_csv}"')
        antigravity_cmd = " ".join(parts)
        explicit_wf_cmd = f"/run-workflow Run workflows/external_review_workflow.py with {', '.join(wf_args)}"
        cli_cmd = (
            "python3 scripts/manage_tasks.py"
            + (f" --profile {shlex.quote(target_prof)}" if target_prof != "all" else "")
            + " list"
        )

    elif intent_id == "run_3_human_feedback":
        target_prof = prof or "all"
        parts = ["/run-workflow", "Run 3"]
        wf_args = [f'profile="{target_prof}"']
        if target_prof != "all":
            parts.append(target_prof)
        if tid_csv:
            parts.append(tid_csv)
            wf_args.append(f'task_ids="{tid_csv}"')
        antigravity_cmd = " ".join(parts)
        explicit_wf_cmd = f"/run-workflow Run workflows/human_feedback_workflow.py with {', '.join(wf_args)}"
        cli_cmd = (
            "python3 scripts/manage_tasks.py"
            + (f" --profile {shlex.quote(target_prof)}" if target_prof != "all" else "")
            + " list"
        )

    elif intent_id == "run_4_kpi_audit":
        target_prof = prof or "all"
        src = ent["kpi_source"]
        parts = ["/run-workflow", "Run 4"]
        wf_args = [f'profile="{target_prof}"', f'source="{src}"']
        if target_prof != "all":
            parts.append(target_prof)
        if src != "final_delivery":
            parts.append(src)
        if tid_csv:
            parts.append(tid_csv)
            wf_args.append(f'task_ids="{tid_csv}"')
        antigravity_cmd = " ".join(parts)
        explicit_wf_cmd = f"/run-workflow Run workflows/clean_slate_kpi_audit.py with {', '.join(wf_args)}"
        cli_cmd = (
            f"python3 scripts/run_clean_slate_audit_cli.py --source {shlex.quote(src)}"
            + (f" --task-ids {shlex.quote(tid_csv)}" if tid_csv else "")
        )

    elif intent_id == "run_5_profiles":
        antigravity_cmd = "Run 5 profiles"
        explicit_wf_cmd = '/run-workflow Run workflows/manage_workspace_workflow.py with action="profiles"'
        cli_cmd = "python3 scripts/manage_tasks.py profiles"

    elif intent_id == "run_5_list":
        target_prof = prof if prof and prof != "all" else ""
        antigravity_cmd = f"Run 5 {target_prof}".strip()
        wf_args = ['action="list"'] + ([f'profile="{target_prof}"'] if target_prof else [])
        explicit_wf_cmd = f"/run-workflow Run workflows/manage_workspace_workflow.py with {', '.join(wf_args)}"
        cli_cmd = "python3 scripts/manage_tasks.py" + (f" --profile {shlex.quote(target_prof)}" if target_prof else "") + " list"

    elif intent_id == "run_6_refresh":
        target_prof = prof if prof and prof != "all" else ""
        antigravity_cmd = f"Run 6 {target_prof}".strip()
        wf_args = ['action="refresh"', "clear_postmortems=true"] + ([f'profile="{target_prof}"'] if target_prof else [])
        explicit_wf_cmd = f"/run-workflow Run workflows/manage_workspace_workflow.py with {', '.join(wf_args)}"
        cli_cmd = (
            "python3 scripts/manage_tasks.py"
            + (f" --profile {shlex.quote(target_prof)}" if target_prof else "")
            + " refresh-context --clear-postmortems"
        )

    elif intent_id == "run_7_flush_outputs":
        target_prof = prof if prof and prof != "all" else "golden-rubric"
        preview_tok = "preview " if ent["dry_run"] else ""
        target_tok = tid_csv or "all"
        antigravity_cmd = f"Run 7 {preview_tok}{target_prof} {target_tok}".strip()
        wf_args = ['action="flush_outputs"', f'profile="{target_prof}"', f'task_ids="{target_tok}"']
        if ent["dry_run"]:
            wf_args.append("dry_run=true")
        explicit_wf_cmd = f"/run-workflow Run workflows/manage_workspace_workflow.py with {', '.join(wf_args)}"
        dry_flag = " --dry-run" if ent["dry_run"] else ""
        task_args = " ".join(shlex.quote(t) for t in tids) if tids else "--all"
        cli_cmd = f"python3 scripts/manage_tasks.py --profile {shlex.quote(target_prof)}{dry_flag} flush-outputs {task_args}"

    elif intent_id == "run_7_flush_task":
        target_prof = prof if prof and prof != "all" else "csat-authoring"
        preview_tok = "preview " if ent["dry_run"] else ""
        target_tok = tid_csv or "<TASK_ID>"
        antigravity_cmd = f"Run 7 {preview_tok}{target_prof} task {target_tok}".strip()
        wf_args = ['action="flush_task"', f'profile="{target_prof}"', f'task_ids="{target_tok}"']
        if ent["dry_run"]:
            wf_args.append("dry_run=true")
        explicit_wf_cmd = f"/run-workflow Run workflows/manage_workspace_workflow.py with {', '.join(wf_args)}"
        dry_flag = " --dry-run" if ent["dry_run"] else ""
        task_args = " ".join(shlex.quote(t) for t in tids) if tids else "<TASK_ID>"
        cli_cmd = f"python3 scripts/manage_tasks.py --profile {shlex.quote(target_prof)}{dry_flag} flush-task {task_args}"
        if not tids:
            notes.append("Specify the exact task ID(s) to delete (replace <TASK_ID>).")

    elif intent_id == "run_7_flush_state":
        preview_tok = "preview " if ent["dry_run"] else ""
        antigravity_cmd = f"Run 7 {preview_tok}state".strip()
        wf_args = ['action="flush_state"'] + (["dry_run=true"] if ent["dry_run"] else [])
        explicit_wf_cmd = f"/run-workflow Run workflows/manage_workspace_workflow.py with {', '.join(wf_args)}"
        dry_flag = " --dry-run" if ent["dry_run"] else ""
        cli_cmd = f"python3 scripts/manage_tasks.py{dry_flag} flush-state"

    elif intent_id == "run_7_reset_all":
        preview_tok = "preview " if ent["dry_run"] else ""
        antigravity_cmd = f"Run 7 {preview_tok}reset".strip()
        wf_args = ['action="reset_all"'] + (["dry_run=true"] if ent["dry_run"] else [])
        explicit_wf_cmd = f"/run-workflow Run workflows/manage_workspace_workflow.py with {', '.join(wf_args)}"
        dry_flag = " --dry-run" if ent["dry_run"] else ""
        cli_cmd = f"python3 scripts/manage_tasks.py{dry_flag} reset-all"

    elif intent_id == "run_8_new_task":
        target_prof = prof if prof and prof != "all" else "csat-authoring"
        target_tok = tid_csv or "<TASK_ID>"
        antigravity_cmd = f"Run 8 {target_prof} {target_tok}"
        explicit_wf_cmd = (
            f'/run-workflow Run workflows/manage_workspace_workflow.py with '
            f'action="new", profile="{target_prof}", task_ids="{target_tok}"'
        )
        task_args = " ".join(shlex.quote(t) for t in tids) if tids else "<TASK_ID>"
        cli_cmd = f"python3 scripts/manage_tasks.py --profile {shlex.quote(target_prof)} new {task_args}"
        if not tids:
            notes.append("Specify the new task ID(s) to create (e.g., CSAT205).")

    elif intent_id == "cli_build_golden_exports":
        tid = first_tid or "CSAT051"
        task_md = f"profiles/golden-rubric/tasks/{tid}/TASK.md"
        deliv_dir = f"deliverables/golden-rubric/{tid}/deliverable"
        for lp in ent["local_paths"]:
            if lp.endswith("TASK.md"):
                task_md = lp
            elif "deliverable" in lp:
                deliv_dir = lp
        cli_cmd = f"python3 scripts/build_golden_outputs.py {shlex.quote(task_md)} {shlex.quote(deliv_dir)}"
        antigravity_cmd = cli_cmd

    elif intent_id == "cli_lint_deliverable":
        target_prof = prof if prof and prof != "all" else "golden-rubric"
        tid = first_tid or "CSAT051"
        target_dir = f"deliverables/{target_prof}/{tid}/deliverable"
        for lp in ent["local_paths"]:
            target_dir = lp
            break
        extra_flag = " --require-export-files" if target_prof == "golden-rubric" else ""
        cli_cmd = f"python3 profiles/{target_prof}/lint.py{extra_flag} {shlex.quote(target_dir)}"
        antigravity_cmd = cli_cmd

    elif intent_id == "cli_lint_no_ai_slop":
        target_prof = prof if prof and prof != "all" else "golden-rubric"
        tid = first_tid or "CSAT051"
        target_path = f"deliverables/{target_prof}/{tid}/deliverable"
        if ent["local_paths"]:
            target_path = ent["local_paths"][0]
        elif ent.get("root_files"):
            target_path = ent["root_files"][0]
        cli_cmd = f"python3 scripts/lint_no_ai_slop.py {shlex.quote(target_path)}"
        antigravity_cmd = cli_cmd

    elif intent_id == "cli_parse_trials":
        tid = first_tid or "CSAT161"
        tpath = f"profiles/csat-authoring/tasks/{tid}/AI_STUDIO_TRIALS.md"
        for lp in ent["local_paths"]:
            if lp.endswith(".md"):
                tpath = lp
                break
        cli_cmd = f"python3 scripts/probe_baseline.py parse-trials {shlex.quote(tpath)}"
        antigravity_cmd = cli_cmd

    elif intent_id == "cli_nominated_repos":
        cli_cmd = (
            "python3 scripts/probe_baseline.py nominated-repos --file profiles/csat-authoring/NOMINATED_REPOS.md"
            + (f" --inline {shlex.quote(repos_csv)}" if repos_csv else "")
        )
        antigravity_cmd = cli_cmd

    elif intent_id == "cli_agy_runner":
        target_prof = prof if prof and prof != "all" else "golden-rubric"
        tid = first_tid or "CSAT051"
        docker_flag = " --docker-litmus" if ent["docker_litmus"] else ""
        cli_cmd = (
            f"python3 -m orchestrator.runner --mode agy-cli{docker_flag} "
            f"--guidelines profiles/{target_prof}/GUIDELINES.md "
            f"--task profiles/{target_prof}/tasks/{tid}/TASK.md"
        )
        antigravity_cmd = cli_cmd

    elif intent_id == "cli_dry_run":
        cli_cmd = "python3 -m orchestrator.runner --mode dry-run"
        antigravity_cmd = cli_cmd

    elif intent_id == "cli_clean_slate_audit_os":
        src = ent["kpi_source"]
        cli_cmd = (
            f"python3 scripts/run_clean_slate_audit_cli.py --source {shlex.quote(src)}"
            + (f" --task-ids {shlex.quote(tid_csv)}" if tid_csv else "")
        )
        antigravity_cmd = cli_cmd

    elif intent_id == "cli_run_tests":
        cli_cmd = "python3 -m unittest discover -s tests -v"
        antigravity_cmd = cli_cmd

    elif intent_id == "cli_update_command_guide":
        chk = " --check" if ent["check_only"] else ""
        cli_cmd = f"python3 scripts/generate_command_guide.py{chk}"
        antigravity_cmd = cli_cmd

    return {
        "antigravity_command": antigravity_cmd,
        "explicit_workflow_command": explicit_wf_cmd,
        "cli_command": cli_cmd,
        "notes": notes,
    }


def route_natural_language(query: str, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Route a plain-English request (or Run 0..Run 8 shorthand) into exact commands."""
    ent = _extract_entities(query, repo_root)
    spec_by_id = {item["id"]: item for item in INTENT_CATALOG}

    explicit_id = _match_explicit_shortcut(query)
    if explicit_id:
        winner_id = explicit_id
        winner_score = 100.0
        confidence = "high"
        alternatives: list[dict[str, Any]] = []
    else:
        ranked = _score_intents(query, ent)
        winner_score, winner_id = ranked[0]
        if winner_score <= 0.0:
            winner_id = "run_5_list"
        second_score = ranked[1][0] if len(ranked) > 1 else 0.0
        if winner_score >= 8.0 and (winner_score - second_score) >= 2.0:
            confidence = "high"
        elif winner_score >= 4.0:
            confidence = "medium"
        else:
            confidence = "low"
        alternatives = [
            {
                "intent_id": alt_id,
                "shortcut": spec_by_id[alt_id]["shortcut"],
                "title": spec_by_id[alt_id]["title"],
                "score": round(alt_score, 2),
            }
            for alt_score, alt_id in ranked[1:4]
            if alt_score > 0
        ]

    spec = spec_by_id[winner_id]
    cmds = _build_commands(winner_id, ent, repo_root)

    return {
        "query": query,
        "intent_id": winner_id,
        "shortcut": spec["shortcut"],
        "title": spec["title"],
        "confidence": confidence,
        "score": round(winner_score, 2),
        "safety": spec["safety"],
        "extracted": ent,
        "antigravity_command": cmds["antigravity_command"],
        "explicit_workflow_command": cmds["explicit_workflow_command"],
        "cli_command": cmds["cli_command"],
        "notes": cmds["notes"],
        "alternatives": alternatives,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Route plain-English requests into exact Antigravity/Jetski/Gemini/CLI repo commands."
    )
    parser.add_argument("query", nargs="+", help="Natural-language request or shorthand command.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    parser.add_argument(
        "--run",
        action="store_true",
        help="Execute the matched CLI command directly (blocks destructive ops unless --yes is passed).",
    )
    parser.add_argument("--yes", action="store_true", help="Confirm execution of destructive CLI commands with --run.")
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    args = parser.parse_args(argv)

    query_text = " ".join(args.query).strip()
    result = route_natural_language(query_text, repo_root=Path(args.repo_root))

    if args.json and not args.run:
        print(json.dumps(result, indent=2))
        return 0

    print(f"Matched Intent : {result['title']} [{result['shortcut']}] (confidence: {result['confidence']})")
    if result["antigravity_command"]:
        print(f"Antigravity/Jetski : {result['antigravity_command']}")
    if result["explicit_workflow_command"]:
        print(f"Explicit Workflow  : {result['explicit_workflow_command']}")
    if result["cli_command"]:
        print(f"Terminal / Gemini  : {result['cli_command']}")
    for note in result["notes"]:
        print(f"Note               : {note}")
    if result["confidence"] != "high" and result["alternatives"]:
        print("Other possible matches:")
        for alt in result["alternatives"]:
            print(f"  - [{alt['shortcut']}] {alt['title']} (score={alt['score']})")

    if args.run:
        if result["safety"] == "workflow_launch":
            print(
                "\nThis intent launches a multi-agent Antigravity workflow. Paste the "
                "'Antigravity/Jetski' line above into chat (or run the Terminal CLI command directly)."
            )
            return 0
        if result["safety"] == "destructive_confirm" and not args.yes and not result["extracted"]["dry_run"]:
            print(
                "\nBlocked destructive command without --yes. Re-run with '--yes' to confirm, "
                "or add 'preview' to your request for a safe --dry-run."
            )
            return 2
        if "<TASK_ID>" in result["cli_command"]:
            print("\nCannot execute: missing required <TASK_ID>.")
            return 2
        print(f"\nExecuting: {result['cli_command']}")
        proc = subprocess.run(result["cli_command"], shell=True, cwd=args.repo_root)
        return proc.returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
