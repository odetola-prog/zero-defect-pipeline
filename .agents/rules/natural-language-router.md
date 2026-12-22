---
trigger: always_on
description: "Translates plain-English user requests into exact Zero-Defect Pipeline commands via scripts/route_command.py across Antigravity and Jetski, and keeps COMMAND_GUIDE.md always up to date."
---
# Natural-Language Command Router & Auto-Sync Policy (Antigravity / Jetski)

Users do NOT have to memorize `Run 0`–`Run 8`, workflow paths, or CLI flags. They can describe what they want in plain English.

## 1. How to Route Natural-Language Requests
When the user asks to perform any repository action in natural language (e.g., *"scout vllm-project/tpu-inference for CSAT162 with 5 trials"*, *"review the external submission for CSAT301"*, *"build golden solution for CSAT051"*, *"flush outputs for CSAT051"*, *"run clean slate KPI audit"*, *"lint CSAT051"*, *"export pure-ASCII tracker row"*, *"update command guide"*):

1. Run the deterministic router via `run_command`:
   ```bash
   python3 scripts/route_command.py --json "<user's exact request>"
   ```
2. Check the returned JSON (`intent_id`, `confidence`, `safety`, `antigravity_command`, `explicit_workflow_command`, `cli_command`, `alternatives`):
   - If `confidence == "low"` or a required `<TASK_ID>` is missing, briefly confirm intent with the user (showing the top 2 alternatives) before executing.
   - If `safety == "safe_read"` (list, profiles, lint, parse-trials, nominated-repos, tests, `--check`): run `cli_command` immediately via `run_command` and report the output.
   - If `safety == "safe_write_output"` (`new`, `refresh-context`, `build_golden_outputs.py`, `generate_command_guide.py`): run `cli_command` immediately when all required arguments are present.
   - If `safety == "destructive_confirm"` (`flush-outputs`, `flush-task`, `flush-state`, `reset-all`): ALWAYS preview with `--dry-run` first unless the user explicitly confirmed deletion in their message. Never delete `GUIDELINES.md`, `NOMINATED_REPOS.md`, or `lint.py`.
   - If `safety == "workflow_launch"` (`Run 0`–`Run 4`, `agy-cli`):
     - If already invoked inside `/run-workflow`, execute the mapped `workflows/*.py` script directly with the extracted `args`.
     - If in regular chat, present the exact 1-line `antigravity_command` (`/run-workflow ...`) clearly (plus `cli_command` if they want terminal execution).

## 2. Keep `COMMAND_GUIDE.md` & `COMMAND_REGISTRY.json` Always Up to Date
Whenever you add, rename, or edit any file under `workflows/`, `scripts/`, `profiles/`, `.agents/agents/`, `.agents/rules/`, or `orchestrator/`:
1. Run `python3 scripts/generate_command_guide.py` before finishing or committing.
2. Verify `python3 scripts/generate_command_guide.py --check` exits `0`.
3. Include updated `COMMAND_GUIDE.md` and `COMMAND_REGISTRY.json` in your commit so GitHub always stays synchronized.
