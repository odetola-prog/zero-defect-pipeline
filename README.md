# Zero-Defect Multi-Agent Orchestration Pipeline (Google Antigravity)

A deterministic, 9-stage hierarchical multi-agent verification harness built directly for **Google Antigravity** (App, IDE, and CLI) — **no `GEMINI_API_KEY`, Vertex AI billing, or external SDK required.**

## Choose Your Antigravity-Only Execution Mode

| Mode | What You Need | How to Run | Isolation & Guarantees |
| :--- | :--- | :--- | :--- |
| **1. Antigravity CLI Headless (`--mode agy-cli`)** *(Recommended)* | Only Google Antigravity CLI (`agy login` with your regular Antigravity account) + Python 3.10+ (`pydantic`) | `python3 -m orchestrator.runner --mode agy-cli` | Strongest isolation: spawns a fresh OS-sandboxed `agy -p` process per stage, enforces fail-closed `.agents/hooks.json` execution auditing, runs deterministic Anti-FP & regression checks, and launches Tier 8 Litmus outside the repo (or in Docker with `--docker-litmus`). |
| **2. Antigravity App / CLI Native (`/run-workflow`)** *(Zero terminal orchestrator)* | Only the **Antigravity App** or **Antigravity CLI** chat box | `/run-workflow Run workflows/zero_defect_workflow.py` | Runs all 9 custom subagents (`.agents/agents/zdp-*.md`) live inside Antigravity's built-in workflow tree with JSON Schema contracts, Anti-FP filtering, and scorecards. *(For ultra-strict OS/env clean-room Tier 8 on App-only, audit the final deliverable in a separate empty Antigravity window using `prompts/litmus_blind.md`.)* |
| **3. Local Smoke-Test Dry Run (`--mode dry-run`)** | Python 3.10+ (`pydantic`) | `python3 -m orchestrator.runner --mode dry-run` | Runs real Python code across all 9 stages locally (including Rev 1 `G-2.4` catch at Tier 3 → penalty & post-mortem injection → Rev 2 fix → regression suite → blind Litmus → Output Agent SHA-256 verification). |
| **4. Optional Python SDK (`--mode live`)** | `pip install -e ".[live]"` + `GEMINI_API_KEY` or Vertex ADC | `python3 -m orchestrator.runner --mode live` | Optional programmatic embedding via `google-antigravity` Python SDK. |

---

## Architecture Overview (All 9 Stages)

1. **Deterministic Orchestrator** (`orchestrator/runner.py` or `workflows/zero_defect_workflow.py`): Owns the state machine, immutable candidate staging, execution-gate verification, Anti-FP filtering, regression checks, oscillation detection, and persistent scorecards.
2. **Stage 1 — Author (`zdp-author`)**: Executes Phase A (5 drafting passes + 3 read-alouds) and Phase B (5 hostile self-review passes + 3 read-alouds), running every code snippet autonomously.
3. **Stages 2–6 — Sequential Review Chain (`zdp-peer-reviewer` → `zdp-superintendent`)**: Escalating verification lenses. Each tier gets a brand-new session with zero prior reviewer approval notes and independently re-executes all code. Any verified defect resets to Author → Peer Reviewer.
4. **Stage 7 — Chief Judge (`zdp-chief-judge`)**: Adversarial red-team gate (`--effort max`).
5. **Stage 8 — Blind Clean-Room Litmus (`zdp-litmus-auditor` / `litmus_cli.py`)**: Blind to all prior reviews; executes all code from scratch in a clean environment.
6. **Stage 9 — Output Agent (`zdp-output-agent`)**: Packages the approved deliverable + `AUDIT_SUMMARY.md` while enforcing byte-level SHA-256 identity.

---

## Quickstart (Antigravity-Only)

### Option A: Antigravity CLI (`agy`) — Zero API Key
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
