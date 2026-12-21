---
name: run-zero-defect-pipeline
description: >-
  Use this skill when the user wants to run the 9-stage zero-defect adversarial
  verification pipeline using only Google Antigravity (either Antigravity App
  /run-workflow or Antigravity CLI headless mode via `agy -p`).
---
# Running the Zero-Defect Pipeline (Antigravity-Only)

Choose the execution path matching the user's Antigravity surface (zero `GEMINI_API_KEY` or external SDK required):

## Path 1 (Strongest Isolation — Antigravity CLI `agy` Installed)
Runs every stage in a fresh, OS-sandboxed `agy -p` headless process using cached `agy login` credentials, with out-of-band hook verification, Anti-FP filtering, persistent accountability scorecards, and an outside-of-repo blind Tier 8 Litmus process:

```bash
python3 -m orchestrator.runner --mode agy-cli \
  --guidelines inputs/GUIDELINES.md \
  --task inputs/TASK.md
```

(Add `--docker-litmus` to wrap Tier 8 inside a hardened ephemeral container, or `--model <name>` to pin a specific model.)

## Path 2 (Antigravity App-Only — No External Terminal Needed)
Run the built-in Dynamic Workflow directly from the Antigravity App or CLI chat prompt:

```text
/run-workflow Run workflows/zero_defect_workflow.py
```

For maximum clean-room blindness on Tier 8 when using the App alone, optionally open a **brand-new empty Antigravity conversation outside this repository** and paste only `GUIDELINES.md`, `TASK.md`, the frozen `candidate/` files, and `prompts/litmus_blind.md`.
