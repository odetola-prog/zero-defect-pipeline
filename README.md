# Zero-Defect Multi-Agent Orchestration Pipeline (Google Antigravity)

> **Comprehensive Auto-Updated Command Guide (Antigravity, Jetski, Gemini, and CLI):** Open [`COMMAND_GUIDE.md`](COMMAND_GUIDE.md) (machine-readable: [`COMMAND_REGISTRY.json`](COMMAND_REGISTRY.json), 1-page cheat sheet: [`SHORTCUTS.md`](SHORTCUTS.md), Gemini instructions: [`GEMINI.md`](GEMINI.md)).
> **Natural-Language Mode:** Describe what you want in plain English in Antigravity, Jetski, Gemini, or via `python3 scripts/route_command.py "<your request>"` to select the exact command automatically.

A deterministic, 9-stage hierarchical multi-agent verification harness built directly for **Google Antigravity** (App, IDE, Jetski, and CLI), requiring **no `GEMINI_API_KEY`, Vertex AI billing, or external SDK.**

## Choose Your Antigravity-Only Execution Mode

| Mode | What You Need | How to Run | Isolation & Guarantees |
| :--- | :--- | :--- | :--- |
| **1. Antigravity CLI Headless (`--mode agy-cli`)** *(Recommended)* | Only Google Antigravity CLI (`agy login` with your regular Antigravity account) + Python 3.10+ (`pydantic`) | `python3 -m orchestrator.runner --mode agy-cli` | Strongest isolation: spawns a fresh OS-sandboxed `agy -p` process per stage, enforces fail-closed `.agents/hooks.json` execution auditing, runs deterministic Anti-FP & regression checks, and launches Tier 8 Litmus outside the repo (or in Docker with `--docker-litmus`). |
| **2. Antigravity App / CLI Native (`/run-workflow`)** *(Zero terminal orchestrator)* | Only the **Antigravity App** or **Antigravity CLI** chat box | `/run-workflow Run workflows/zero_defect_workflow.py` | Runs all 9 custom subagents (`.agents/agents/zdp-*.md`) live inside Antigravity's built-in workflow tree with JSON Schema contracts, Anti-FP filtering, and scorecards. *(For ultra-strict OS/env clean-room Tier 8 on App-only, audit the final deliverable in a separate empty Antigravity window using `prompts/litmus_blind.md`.)* |
| **3. Local Smoke-Test Dry Run (`--mode dry-run`)** | Python 3.10+ (`pydantic`) | `python3 -m orchestrator.runner --mode dry-run` | Runs real Python code across all 9 stages locally (including Rev 1 `G-2.4` catch at Tier 3, penalty and post-mortem injection, Rev 2 fix, regression suite, blind Litmus, and Output Agent SHA-256 verification). |
| **4. Optional Python SDK (`--mode live`)** | `pip install -e ".[live]"` + `GEMINI_API_KEY` or Vertex ADC | `python3 -m orchestrator.runner --mode live` | Optional programmatic embedding via `google-antigravity` Python SDK. |

---

## Four Built-In Profiles (`profiles/`) and `Run 0` to `Run 8` Shortcuts

| Profile | Workstream | Guidelines & Automated QC Linter |
| :--- | :--- | :--- |
| **`csat-authoring`** | Autonomous CSAT repo scouting (`Run 0`), user-nominated repos (`NOMINATED_REPOS.md`), 2-10 trial stumping & auto-hardening, and 9-stage verification | `profiles/csat-authoring/GUIDELINES.md` + `NOMINATED_REPOS.md` + `lint.py` |
| **`csat-review`** | Peer & Lead Review of external authors' CSAT prompts (runs code, verifies stumping, sends revision packets) | `profiles/csat-review/GUIDELINES.md` + `lint.py` |
| **`golden-rubric`** | Version 2.0 Golden Solutions, Verification Blocks, `grounding.json`, `rubric.json`, pure-ASCII tracker exports (`CSAT051` pre-loaded) | `profiles/golden-rubric/GUIDELINES.md` + `lint.py` |
| **`orchestrator`** | Harbor Eval Suites: WS1 Troubleshooting Handoff, Pyrite Roofline v2.0, WS6 Quantization, Flag Optimization | `profiles/orchestrator/GUIDELINES.md` + `lint.py` |

| Code | Job | Command in Antigravity App Chat | Key Output |
| :---: | :--- | :--- | :--- |
| **`Run 0`** | **Autonomous CSAT Scout + Multi-Trial Stumping + Auto-Hardening + 9-Stage Review** | `/run-workflow Run 0 CSAT161` | `deliverables/csat-authoring/<ID>/` (`deliverable/`, `SCOUT_REPORT.md`, `STUMP_SUMMARY.md`, `AUDIT_SUMMARY.md`) |
| **`Run 1`** | **Author & Verify (1 or many tasks)** | `/run-workflow Run 1 <profile>` | `deliverables/<profile>/<ID>/deliverable/` + `runs/<profile>/_batch_summary.md` |
| **`Run 2`** | **Be the Reviewer (external authors)** | `/run-workflow Run 2 <profile>` | `runs/<profile>/<ID>/external_review/REVIEW_PACKET_FOR_AUTHOR.md` (4 tiers) |
| **`Run 3`** | **Triage Human Feedback (agree/disagree)** | `/run-workflow Run 3 <profile>` | `runs/<profile>/<ID>/feedback_resolution/REVIEWER_RESPONSE.md` + updated deliverable |
| **`Run 4`** | **Clean-Slate Multi-Output KPI Audit** | `/run-workflow Run 4 <profile>` | `runs/_kpi_audit/KPI_REPORT.md` (4 dynamic KPI & gap tables) |
| **`Run 5` to `8`** | **List, Refresh Context, Flush, New Task** | `Run 5` / `Run 6` / `Run 7 <profile> <ID>` / `Run 8 <profile> <ID>` | Managed workspace + `state/context_manifest.json` |

---

## Architecture Overview (All 9 Stages)

1. **Deterministic Orchestrator** (`orchestrator/runner.py` or `workflows/zero_defect_workflow.py`): Owns the state machine, immutable candidate staging, execution-gate verification, Anti-FP filtering, regression checks, oscillation detection, and persistent scorecards.
2. **Stage 1: Author (`zdp-author`)**: Executes Phase A (5 drafting passes + 3 read-alouds) and Phase B (5 hostile self-review passes + 3 read-alouds), running every code snippet autonomously.
3. **Stages 2 to 6: Sequential Review Chain (`zdp-peer-reviewer` through `zdp-superintendent`)**: Escalating verification lenses. Each tier gets a brand-new session with zero prior reviewer approval notes and independently re-executes all code. Any verified defect returns to Author and restarts at Peer Reviewer.
4. **Stage 7: Chief Judge (`zdp-chief-judge`)**: Adversarial red-team gate (`--effort max`).
5. **Stage 8: Blind Clean-Room Litmus (`zdp-litmus-auditor` / `litmus_cli.py`)**: Blind to all prior reviews. Executes all code from scratch in a clean environment.
6. **Stage 9: Output Agent (`zdp-output-agent`)**: Packages the approved deliverable and `AUDIT_SUMMARY.md` while enforcing byte-level SHA-256 identity.

---

## Quickstart (Antigravity-Only)

### Option A: Antigravity CLI (`agy`), Zero API Key
```bash
# Authenticate once with your regular Antigravity account
agy login

# Run the full 9-stage pipeline using your Antigravity account default model
python3 -m orchestrator.runner --mode agy-cli \
  --guidelines inputs/GUIDELINES.md \
  --task inputs/TASK.md

# Optional: pin a model available on your plan, or wrap Tier 8 in Docker
python3 -m orchestrator.runner --mode agy-cli --model gemini-4-neon --docker-litmus
```

### Option B: Antigravity App (No Terminal Orchestrator Needed)
Open `/home/antigravity/zero-defect-pipeline` in the **Antigravity App** (or `agy` TUI) and run:
```text
/run-workflow Run workflows/zero_defect_workflow.py
```

### Verify Locally Right Now
```bash
# Export JSON Schemas for `agy -p --json-schema`
python3 -m schemas.export_json_schemas

# Run full verification test suite
python3 -m unittest discover -s tests -v

# Run 9-stage real-execution smoke-test dry run
python3 -m orchestrator.runner --mode dry-run
```
