# Quick Shortcuts Cheat Sheet (`Run 0` to `Run 8`, 4 Profiles)

Keep this page pinned in the Antigravity App or Jetski. Because `.agents/rules/shortcut-commands.md` and `.agents/rules/natural-language-router.md` are always active (and [`GEMINI.md`](GEMINI.md) covers Gemini CLI and Gemini), you can either use **`Run 0` to `Run 8`** or **write what you want in plain English**.
For the complete auto-updated command catalog, CLI flags, subagents, and natural-language examples, open [`COMMAND_GUIDE.md`](COMMAND_GUIDE.md) or run `python3 scripts/route_command.py "<what you want>"`.

---

## Your 4 Built-In Profiles (`profiles/`)

| Profile Name | What It Covers | Guidelines & Automated Linter |
| :--- | :--- | :--- |
| **`csat-authoring`** | Full CSAT discovery (`Run 0`: nominated repos + scout + 2-10 trial stumping + auto-hardening + 9-stage review) and `Run 1` authoring | `profiles/csat-authoring/GUIDELINES.md` + `NOMINATED_REPOS.md` + `lint.py` |
| **`csat-review`** | Peer & Lead Review of external authors' CSAT prompts (run their code, verify stumping, send Approve or Changes Requested) | `profiles/csat-review/GUIDELINES.md` + `lint.py` |
| **`golden-rubric`** *(default for `Run 1`)* | Version 2.0 Golden Solutions, Verification Blocks, `grounding.json`, `rubric.json`, pure-ASCII tracker exports (`CSAT051` ready) | `profiles/golden-rubric/GUIDELINES.md` + `lint.py` |
| **`orchestrator`** | Harbor Eval Suites: WS1 Troubleshooting Handoff, Pyrite Roofline v2.0, WS6 Quantization, Flag Optimization | `profiles/orchestrator/GUIDELINES.md` + `lint.py` |

---

## Master Shorthand Table (`Run 0` to `Run 8`)

| Code | What It Does | Copy-Paste in Antigravity App Chat | Key Output |
| :---: | :--- | :--- | :--- |
| **`Run 0`** | **Autonomous CSAT Scout + Multi-Trial Stump + Auto-Harden + 9-Stage Review** | `/run-workflow Run 0 CSAT161` | `deliverables/csat-authoring/<ID>/` (`deliverable/`, `SCOUT_REPORT.md`, `STUMP_SUMMARY.md`, `AUDIT_SUMMARY.md`) |
| **`Run 1`** | **Author & Verify** (9-stage zero-defect pipeline, 1 or many tasks) | `/run-workflow Run 1 <profile>` | `deliverables/<profile>/<ID>/deliverable/` + `runs/<profile>/_batch_summary.md` |
| **`Run 2`** | **Be the Reviewer** (audit external authors across 4 decision tiers, no rewriting) | `/run-workflow Run 2 <profile>` | `runs/<profile>/<ID>/external_review/REVIEW_PACKET_FOR_AUTHOR.md` |
| **`Run 3`** | **Human Feedback Triage** (agree / partially agree / disagree + fix) | `/run-workflow Run 3 <profile>` | `runs/<profile>/<ID>/feedback_resolution/REVIEWER_RESPONSE.md` |
| **`Run 4`** | **Clean-Slate KPI Audit** (blind strict audit + 4 dynamic KPI tables) | `/run-workflow Run 4 <profile>` | `runs/_kpi_audit/KPI_REPORT.md` |
| **`Run 5`** | **List Profiles & Tasks** | `Run 5` *(or `Run 5 csat-authoring`)* | Shows every task & status |
| **`Run 6`** | **Refresh Context** (clears stale caches/logs/post-mortems & re-hashes) | `Run 6` *(or `Run 6 orchestrator`)* | Rebuilds `state/context_manifest.json` |
| **`Run 7`** | **Flush / Clear** (outputs, specific task, state, or reset all) | `Run 7 <profile> <ID>` | Safely clears only requested files (`GUIDELINES.md` always protected) |
| **`Run 8`** | **Create New Task Folder(s)** (uses that profile's template) | `Run 8 <profile> <ID1>,<ID2>` | Creates `profiles/<profile>/tasks/<ID>/` |

---

## Where to Drop Your Files (Per Profile)

```text
profiles/<profile>/
  GUIDELINES.md                 # Canonical G-X.Y rules for this profile (already loaded!)
  NOMINATED_REPOS.md            # (csat-authoring) Your nominated repos/issues inspected FIRST by Run 0
  EXTRA_INSTRUCTIONS.md         # Optional: notes/revisions for ALL tasks in this profile
  tasks/<TASK_ID>/
    TASK.md                     # Prompt / scenario / metadata
    AI_STUDIO_TRIALS.md         # (csat-authoring) Paste 2–10 AI Studio runs here, or let Run 0 fill automatically
    EXTRA_INSTRUCTIONS.md       # Optional: extra notes/revisions for THIS task only
    EXTERNAL_SUBMISSION/        # Drop external author's files here for Run 2 (Be the Reviewer)
    HUMAN_FEEDBACK.md           # Paste human reviewer comments here for Run 3 (Agree/Disagree)
```
*(Cross-profile global notes go in `inputs/EXTRA_INSTRUCTIONS.md`.)*

---

## Ready-to-Use Recipes by Workstream

### 1. CSAT Prompt Authoring (`csat-authoring`): `Run 0` (Zero-Touch) and Multi-Trial AI Studio
- **Option A: Fully Autonomous Zero-Intervention (`Run 0`):**
  - *(Optional)* Add your favorite repos or issues to `profiles/csat-authoring/NOMINATED_REPOS.md`, or pass them inline.
  - Launch completely hands-free (scouts nominated and curated repos, drafts the prompt and `repro.py`, runs 3 to 10 isolated zero-tool probes, auto-hardens if solved, runs all 9 reviewer layers once stumped, and writes the final tracked output to `deliverables/csat-authoring/CSAT161/`):
    ```text
    /run-workflow Run 0 CSAT161
    ```
  - Nominate extra repos, pick a category, and run 5 independent baseline trials per round:
    ```text
    /run-workflow Run 0 CSAT161 repos="vllm-project/tpu-inference,jax-ml/jax/issues/43085" category="Kernel optimization" runs=5
    ```
  - Use the optional stateless Gemini REST API (`GEMINI_API_KEY` set in env) instead of the built-in tool-less Antigravity probe:
    ```text
    /run-workflow Run 0 CSAT161 probe_mode=gemini_api runs=5
    ```
- **Option B: Paste 2 to 10 Real AI Studio Runs (`AI_STUDIO_TRIALS.md`):**
  1. Draft the prompt and `repro.py` first without auto-probing:
     ```text
     /run-workflow Run 0 CSAT161 manual
     ```
  2. Copy the raw prompt from `deliverables/csat-authoring/CSAT161/scout_draft/PROMPT_FOR_AI_STUDIO.txt`, run 2 to 10 fresh sessions in AI Studio (tools OFF, grounding OFF), and paste all runs under `## Trial 1` .. `## Trial 10` inside `profiles/csat-authoring/tasks/CSAT161/AI_STUDIO_TRIALS.md`.
  3. Re-run `/run-workflow Run 0 CSAT161` (or `manual`):
     - If **at least 1 trial stumps or partially stumps**, `Run 0` locks in the cleanest stumped trial (with your real AI Studio share URL) and runs all 9 review stages automatically.
     - If **ALL pasted trials solved it**, `Run 0` diagnoses why and automatically hardens the prompt or deepens the vulnerability for the next round.
- **Option C: Run 9-stage authoring directly on an already-filled `TASK.md`:**
  - `/run-workflow Run 1 csat-authoring CSAT161`
- Triage peer or lead feedback (agree/disagree): `/run-workflow Run 3 csat-authoring CSAT161`
- Clean-slate KPI audit: `/run-workflow Run 4 csat-authoring`

### 2. CSAT Prompt Reviewing (`csat-review`)
- Create review slot(s): `Run 8 csat-review CSAT301,CSAT302`
- Drop the external author's row/code into `profiles/csat-review/tasks/CSAT301/EXTERNAL_SUBMISSION/`
- Run full foolproof review and generate `REVIEW_PACKET_FOR_AUTHOR.md`:
  ```text
  /run-workflow Run 2 csat-review
  ```
- Review one specific task: `/run-workflow Run 2 csat-review CSAT301`
- Clean-slate KPI audit on external CSAT prompts: `/run-workflow Run 4 csat-review external`

### 3. Golden Solution / Grounding / Rubric (`golden-rubric`)
- Run `CSAT051` right now (already loaded):
  ```text
  /run-workflow Run 1 golden-rubric CSAT051
  ```
- Review someone else's Golden Solution / Grounding / Rubric:
  ```text
  /run-workflow Run 2 golden-rubric
  ```
- Triage human feedback (agree/disagree): `/run-workflow Run 3 golden-rubric CSAT051`
- Clean-slate KPI audit: `/run-workflow Run 4 golden-rubric`

### 4. Orchestrator & Harbor Evals (`orchestrator`)
- Create new Harbor eval task(s): `Run 8 orchestrator WS1_S06,PYRITE_S01,QUANT_S01`
- Author & verify: `/run-workflow Run 1 orchestrator`
- Review external Harbor task submission: `/run-workflow Run 2 orchestrator`
- Triage human feedback: `/run-workflow Run 3 orchestrator`
- Clean-slate KPI audit: `/run-workflow Run 4 orchestrator`

### 5. Flush, Clear, and Refresh (`Run 5` to `Run 7`)
- See all 4 profiles & tasks: `Run 5`
- Refresh context everywhere (clears stale caches, logs & old post-mortems): `Run 6`
- Flush generated solution for 1 task (keeps `TASK.md`): `Run 7 golden-rubric CSAT051`
- Flush ALL generated solutions for 1 profile: `Run 7 csat-authoring all`
- Delete 1 task + its outputs: `Run 7 orchestrator task WS1_S06`
- Preview flush safely before deleting: `Run 7 preview golden-rubric CSAT051`
- Reset ALL outputs & state across repo (keeps all `GUIDELINES.md` and `tasks/`): `Run 7 reset`

---

## Explicit Workflow Files (Fallback Reference)
- **Run 0:** `/run-workflow Run workflows/csat_scout_workflow.py with task_id="CSAT161", probe_runs=3`
- **Run 1:** `/run-workflow Run workflows/zero_defect_workflow.py with profile="<profile>"`
- **Run 2:** `/run-workflow Run workflows/external_review_workflow.py with profile="<profile>"`
- **Run 3:** `/run-workflow Run workflows/human_feedback_workflow.py with profile="<profile>"`
- **Run 4:** `/run-workflow Run workflows/clean_slate_kpi_audit.py with profile="<profile>"`
- **Run 5–8:** `/run-workflow Run workflows/manage_workspace_workflow.py with profile="<profile>", action="list|profiles|refresh|flush_outputs|flush_task|flush_state|reset_all|new"`
