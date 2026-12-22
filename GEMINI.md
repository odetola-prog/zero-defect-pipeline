# Zero-Defect Multi-Agent Pipeline — Gemini & Cross-Agent Instructions

This repository (`odetola-prog/zero-defect-pipeline`) is a multi-profile, 9-stage zero-defect orchestration pipeline with built-in **Natural-Language Command Routing** and an **auto-updated Command Guide** on GitHub.

## Always-Current References
- **Comprehensive Human Guide:** [`COMMAND_GUIDE.md`](COMMAND_GUIDE.md)
- **Machine-Readable Catalog:** [`COMMAND_REGISTRY.json`](COMMAND_REGISTRY.json)
- **1-Page Shortcut Sheet:** [`SHORTCUTS.md`](SHORTCUTS.md)

## Natural-Language Command Dispatch (Use This First!)
Whenever the user describes what they want in plain English (instead of typing an exact command), **always resolve their intent deterministically** by running:
```bash
python3 scripts/route_command.py --json "<exact user request>"
```
This pure-stdlib script inspects live profiles (`profiles/*`), existing tasks (`profiles/*/tasks/*`), and all workflows/CLIs to return:
- `antigravity_command`: exact `/run-workflow Run 0..8 ...` command for Antigravity App / Jetski
- `explicit_workflow_command`: explicit `/run-workflow Run workflows/<name>.py with ...` fallback
- `cli_command`: direct terminal command runnable in Gemini CLI / bash
- `confidence` (`high` | `medium` | `low`) and `safety` (`safe_read` | `safe_write_output` | `workflow_launch` | `destructive_confirm`)

### Execution & Safety Policy
1. **`safe_read` / `safe_write_output` CLI actions** (`list`, `profiles`, `new`, `refresh-context`, `lint.py`, `build_golden_outputs.py`, `probe_baseline.py`, `generate_command_guide.py`, `unittest`): execute `cli_command` directly when unambiguous.
2. **`destructive_confirm` actions** (`flush-outputs`, `flush-task`, `flush-state`, `reset-all`): run with `--dry-run` preview first unless the user explicitly confirmed deletion. Never modify or delete `GUIDELINES.md`, `NOMINATED_REPOS.md`, or `lint.py`.
3. **`workflow_launch` actions** (`Run 0`–`Run 4`):
   - In **Antigravity App / Jetski**, use the returned `antigravity_command` (`/run-workflow ...`).
   - In **Gemini CLI / headless terminal**, use `cli_command` (e.g., `python3 -m orchestrator.runner --mode agy-cli ...` or `python3 scripts/run_clean_slate_audit_cli.py ...`) or print the exact `/run-workflow` line for the user to paste into Antigravity/Jetski.

## Four Built-In Profiles (`profiles/`)
- `csat-authoring`: Autonomous repo scouting (`Run 0`), user-nominated repos (`NOMINATED_REPOS.md`), 2–10 AI Studio / baseline trials (`AI_STUDIO_TRIALS.md`), auto-hardening, and 9-stage verification.
- `csat-review`: Peer & Lead Review of external authors' CSAT prompts dropped in `EXTERNAL_SUBMISSION/` (`Run 2`).
- `golden-rubric`: Version 2.0 Golden Solutions, Verification Blocks, `grounding.json`, `rubric.json`, and pure-ASCII exports (`golden_solution.txt`, `score_summary.txt`, `tracker_aggregate.md`, `tracker_row.tsv`).
- `orchestrator`: TPU Agent Suite Harbor Eval tasks (`WS1`, `Pyrite Roofline v2.0`, `WS6 Quantization`, `Flag Optimization`).

## Keep Command Guide Auto-Updated on GitHub
Whenever you add or modify any workflow, script, profile, or subagent:
1. Run `python3 scripts/generate_command_guide.py` to regenerate `COMMAND_GUIDE.md` and `COMMAND_REGISTRY.json`.
2. Run `python3 -m unittest discover -s tests -v` to confirm zero drift and 100% passing tests.
3. GitHub Actions (`.github/workflows/update-command-guide.yml`) also automatically regenerates and pushes `COMMAND_GUIDE.md` + `COMMAND_REGISTRY.json` on every push to `main`.
