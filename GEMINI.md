# Zero-Defect Multi-Agent Pipeline: Gemini and Cross-Agent Instructions

This repository (`odetola-prog/zero-defect-pipeline`) provides a multi-profile, 9-stage zero-defect orchestration pipeline with built-in **Natural-Language Command Routing** and an **auto-updated Command Guide** on GitHub.

## Always-Current References
- **Comprehensive Human Guide:** [`COMMAND_GUIDE.md`](COMMAND_GUIDE.md)
- **Machine-Readable Catalog:** [`COMMAND_REGISTRY.json`](COMMAND_REGISTRY.json)
- **1-Page Shortcut Sheet:** [`SHORTCUTS.md`](SHORTCUTS.md)
- **Writing Quality and Anti-AI-Slop Rule:** [`.agents/rules/no-ai-slop.md`](.agents/rules/no-ai-slop.md)

## Writing Quality and Anti-AI-Slop Standard (All Responses and Deliverables)
Apply [`.agents/rules/no-ai-slop.md`](.agents/rules/no-ai-slop.md) in every chat reply and every deliverable:
- Never use em dashes, spaced en dashes, prose semicolons, prose arrows, inline bullet dots, or prose vertical bar separators outside code blocks, Markdown tables, verbatim source quotes, and required 1-line `Hardware: ... | Software: ...` records.
- Never use stock contrast templates (`` `It's not X, it's Y` ``, `` `This isn't just X, it's Y` ``, `` `Not only X, but also Y` ``), unnecessary passive voice, command-style slogan titles, generic meta-framing (`In today's fast-paced landscape`, `In conclusion,`), or AI buzzword clusters (`delve`, `pivotal`, `robust`, `tapestry`, `holistically`, `synergistic`, `vibrant`, `seamless`, `unlocking potential`, `profound shift`).
- Write clear, natural, active-voice prose that states specific actors, metrics, and outcomes plainly.
- Preserve verbatim external quotes (`## Model Output`, `grounding.json` quotes, code blocks) untouched.
- Never flag AI slop or em dashes inside another author's submission (`Run 2`, `csat-review`, `EXTERNAL_SUBMISSION/`) as a defect. Apply the standard only to outputs we write (our authored deliverables, review packets, feedback replies, KPI reports, and chat responses).
- Verify our authored deliverables with `python3 scripts/lint_no_ai_slop.py <target>` (run automatically inside authoring linters and skipped on external reviews via `csat-review` or `--skip-ai-slop`).

## Natural-Language Command Dispatch
Whenever the user describes what they want in plain English (instead of typing an exact command), resolve their intent deterministically by running:
```bash
python3 scripts/route_command.py --json "<exact user request>"
```
This pure-stdlib script inspects live profiles (`profiles/*`), existing tasks (`profiles/*/tasks/*`), and all workflows/CLIs to return:
- `antigravity_command`: exact `/run-workflow Run 0..8 ...` command for Antigravity App and Jetski
- `explicit_workflow_command`: explicit `/run-workflow Run workflows/<name>.py with ...` fallback
- `cli_command`: direct terminal command runnable in Gemini CLI or bash
- `confidence` (`high`, `medium`, or `low`) and `safety` (`safe_read`, `safe_write_output`, `workflow_launch`, or `destructive_confirm`)

### Execution and Safety Policy
1. **`safe_read` and `safe_write_output` CLI actions** (`list`, `profiles`, `new`, `refresh-context`, `lint.py`, `lint_no_ai_slop.py`, `build_golden_outputs.py`, `probe_baseline.py`, `generate_command_guide.py`, `unittest`): execute `cli_command` directly when unambiguous.
2. **`destructive_confirm` actions** (`flush-outputs`, `flush-task`, `flush-state`, `reset-all`): run with `--dry-run` preview first unless the user explicitly confirmed deletion. Never modify or delete `GUIDELINES.md`, `NOMINATED_REPOS.md`, or `lint.py`.
3. **`workflow_launch` actions** (`Run 0` to `Run 4`):
   - In **Antigravity App / Jetski**, use the returned `antigravity_command` (`/run-workflow ...`).
   - In **Gemini CLI / headless terminal**, use `cli_command` (for example, `python3 -m orchestrator.runner --mode agy-cli ...` or `python3 scripts/run_clean_slate_audit_cli.py ...`) or print the exact `/run-workflow` line for the user to paste into Antigravity or Jetski.

## Four Built-In Profiles (`profiles/`)
- `csat-authoring`: Autonomous repo scouting (`Run 0`), user-nominated repos (`NOMINATED_REPOS.md`), 2 to 10 AI Studio or baseline trials (`AI_STUDIO_TRIALS.md`), auto-hardening, and 9-stage verification.
- `csat-review`: Peer and Lead Review of external authors' CSAT prompts dropped in `EXTERNAL_SUBMISSION/` (`Run 2`).
- `golden-rubric`: Version 2.0 Golden Solutions, Verification Blocks, `grounding.json`, `rubric.json`, and pure-ASCII exports (`golden_solution.txt`, `score_summary.txt`, `tracker_aggregate.md`, `tracker_row.tsv`).
- `orchestrator`: TPU Agent Suite Harbor Eval tasks (`WS1`, `Pyrite Roofline v2.0`, `WS6 Quantization`, `Flag Optimization`).

## Keep Command Guide Auto-Updated on GitHub
Whenever you add or modify any workflow, script, profile, or subagent:
1. Run `python3 scripts/generate_command_guide.py` to regenerate `COMMAND_GUIDE.md` and `COMMAND_REGISTRY.json`.
2. Run `python3 -m unittest discover -s tests -v` to confirm zero drift and 100% passing tests.
3. GitHub Actions (`.github/workflows/update-command-guide.yml`) also automatically regenerates and pushes `COMMAND_GUIDE.md` and `COMMAND_REGISTRY.json` on every push to `main`.
