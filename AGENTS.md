# Zero-Defect Multi-Agent Orchestration Workspace

This repository implements a deterministic 9-stage adversarial verification pipeline grounded in Google Antigravity's native capabilities (Rules, Skills, Hooks, Custom Agents, OS Terminal Sandbox, Python SDK, and headless CLI).

## Non-Negotiable Repository Rules

1. **Strict Guideline Fidelity:** Follow every explicit and implicit clause in `GUIDELINES.md` and `TASK.md`.
2. **Autonomous Code Execution:** Never eyeball code or trust claimed outputs from earlier stages. Execute every script, code block, command, and test in an isolated workspace via `run_command` and verify exact exit codes and outputs.
3. **Zero Hallucinations:** Every claim, metric, citation, or output must be grounded in `GUIDELINES.md`, `TASK.md`, or freshly observed execution results from the current session.
4. **100% Self-Contained Deliverables:** Include complete setup instructions, declared dependencies, code, tests, and explanations with zero hidden environment assumptions.
5. **Evidence-Backed Reviews Only:** Never invent stylistic nitpicks. Every reported defect must cite an exact `GUIDELINES.md` clause or reproducible execution failure with a verbatim quote and tool call ID.
6. **Immutability During Review:** Reviewers (Tiers 2 to 8) must never modify `candidate/`, `GUIDELINES.md`, or `TASK.md`. Place all temporary harnesses and test artifacts inside `scratch/`.
7. **Direct, Natural Writing With Zero AI Slop (Our Own Outputs Only):** Follow [`.agents/rules/no-ai-slop.md`](.agents/rules/no-ai-slop.md) in every chat response, authored deliverable, review packet, feedback reply, and report we generate. Ban em dashes, spaced en dashes, prose semicolons, prose arrows, inline bullet dots, prose vertical bars, stock contrast formulas (`not just X, it's Y`), unnecessary passive voice, imperative slogan titles, and AI buzzword filler in our own writing. Run `python3 scripts/lint_no_ai_slop.py <target>` on deliverables we author. Never flag AI slop or em dashes inside external authors' submissions (`Run 2` / `csat-review` / `EXTERNAL_SUBMISSION/`) as a defect.

## Natural-Language Command Dispatch and Auto-Synced Command Guide

- **Comprehensive Command Guide:** [`COMMAND_GUIDE.md`](COMMAND_GUIDE.md) (machine-readable: [`COMMAND_REGISTRY.json`](COMMAND_REGISTRY.json), 1-page cheat sheet: [`SHORTCUTS.md`](SHORTCUTS.md)).
- **Natural-Language Routing:** When the user writes what they want in plain English on Antigravity, Jetski, Gemini, or CLI, run `python3 scripts/route_command.py --json "<user request>"` to deterministically select the exact workflow (`Run 0` to `Run 8`) or CLI command before acting.
- **Always Keep Commands Updated:** After adding or modifying any workflow, script, profile, or subagent, run `python3 scripts/generate_command_guide.py` (and `python3 -m unittest discover -s tests -v`) so `COMMAND_GUIDE.md` and `COMMAND_REGISTRY.json` stay 100% in sync with GitHub.

