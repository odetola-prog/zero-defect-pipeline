# Golden Solutions, Grounding, and Rubrics — Canonical Team Guidelines (Version 2.0, 2026-12-17)

> **Authority Notice:** This file encodes **Version 2.0 (updated 2026-12-17)** of *Golden Solutions and Rubrics - Team Guidelines* together with the still-applicable prompt-authoring and technical evaluation criteria from *CSAT Question Bank - Team Guidelines* and the domain evaluation checklists. Every clause carries a unique `G-X.Y` ID for deterministic verification and Anti-False-Positive review gating.

---

## 0. Precedence & Deliverable Structure

- **G-0.1 (Version 2.0 Authority & Legacy Supersession):** Version 2.0 (2026-12-17) strictly supersedes older Aug/Sep 2026 CSAT Question Bank guidelines and checklists wherever they conflict—specifically on TPU v6+ hardware cutoff (no v3/v4/v5e/v5p for new authoring), native `torch_tpu` (`backend="tpu"`) instead of deprecated `torch_xla`/`xm.*`/XRT, the Answer-First vs. Stop-and-Ask policy, and non-circular Grounding (no Nexus KB paths or filename citations).
- **G-0.2 (Complete Task Deliverable Components & Pure-ASCII Exports):** Every completed task deliverable inside `deliverable/` MUST include:
  1. `deliverable.md`: Full report with Target Prompt metadata (Category, Technical Pillar, Difficulty, recorded Answer Shape `A`, `B`, `C1`, or `C2`), Golden Solution, Verification Block (1-line Verification Record + verification script + verbatim observed verification results), Grounding JSON Block (when relying on external primary sources), Rubric JSON + scoring statement, Quality Verification Checks (Check 1 = 100%, Check 2 with non-blank `Why`, Check 3 inter-rater audit), and optional `## Revised Expected Results` and `## Revised Failure Note` sections whenever the incoming task metadata needs factual correction (`G-2.12`).
  2. `golden_solution.txt`: Dedicated **100% pure ASCII plain text** file (zero LaTeX or Unicode math/dash symbols) containing ONLY the Golden Solution + Verification Record + Verification Script + Verbatim Verification Results for clean copy-pasting.
  3. `score_summary.txt`: Dedicated 5-line pure ASCII score card (`Shape - ...`, `Raw Baseline Score - ...`, `Total Possible Score - ...`, `Check 1: Golden scores 100%? - ...`, `Check 2: Baseline score (0 to 100) - ...`).
  4. `tracker_aggregate.md` (and `tracker_row.tsv`): Complete 20-column aggregated tracker output (`UID`, `Category`, `Prompt (full text incl. code)`, `Sub category`, `Model Result`, `Has code`, `Failure Note`, `Model Output`, `Expected Results`, `Source (URL / repo path)`, `Difficulty`, `Shape (A/B/C)`, `Golden Solution` [100% pure ASCII], `Grounding`, `Rubric`, `Raw Baseline Score`, `Total Possible Score`, `Check 1: Golden scores 100%?`, `Check 2: Baseline score (0 to 100)`, `Notes` [100% pure ASCII]). When `deliverable.md` contains `## Revised Failure Note` or `## Revised Expected Results`, `scripts/build_golden_outputs.py` automatically exports those corrected sections instead of the stale `TASK.md` text.
  5. `grounding.json` (if relying on external primary sources, omitted otherwise), `rubric.json`, and `verify.py`.

---

## 1. Hardware, Backend, Software Scope & Ten Technical Pillars

- **G-1.1 (TPU v6+ Hardware Only & Naming):** All new tasks MUST target TPU v6+ hardware (`v6e`, `TPU7x`/`v7x`, or newer). Do NOT author new prompts targeting generations before `v6e` (`v3`, `v4`, `v5e`, or `v5p`). Always use `TPU7x` or `v7x` naming—NEVER use the internal code `v7e`.
- **G-1.2 (Mandatory TPU Target):** Every prompt must target a TPU. CUDA or Triton code may appear only as the source of a conversion to TPU; any prompt without a TPU target is out of scope.
- **G-1.3 (Native `torch_tpu` Only for PyTorch):** All new PyTorch tasks and verification blocks MUST use ONLY the native `torch_tpu` backend (`torch.device("tpu")`, `torch.compile(backend="tpu")`). Do NOT use deprecated `torch_xla`, `xm.mark_step()`, `xm.xrt_world_size()`, `xm.xla_device()`, `xmp.spawn()`, `torch.autocast("xla", ...)`, or OpenXLA/XRT flags in new authoring.
- **G-1.4 (Latest Library Releases & Version Pinning):** Build all new prompts and golden solutions on the latest releases of JAX, `libtpu`, `torch_tpu`, `vllm-torchtpu`, and `sglang-torchtpu` (scoped to live `v0.1.0-tpu` capabilities: `sgl-project/sglang-torchtpu`, `SGLANG_PLATFORM=tpu_oot`, single-host bring-up). Never build a prompt on a bug already fixed in latest releases. Whenever the answer depends on a library version, state that version explicitly in the prompt.
- **G-1.5 (Ten Technical Pillars & Difficulty Mix):** Align each task to the ten target technical pillars (targeting roughly 20% Easy, 40% Moderate, 40% Hard with explicit negative/pitfall guards):
  1. **torch_tpu Core Runtime and APIs** (`torch.device("tpu")`, `torch.compile(backend="tpu")` vs. eager, graph breaks/recompilation, dynamic shapes/padding, custom Pallas ops via `torch.library`, `torch.distributed`, `bf16` pitfalls, `torch_xla`-to-`torch_tpu` migration).
  2. **vLLM for torch_tpu (`vllm-torchtpu`)** (v6e/v7x launch & sizing, TP/sharding, KV-cache & PagedAttention blocks, prefill/decode static buckets, prefix caching, fp8/int8 quantization, multi-host serving, OOM/warmup regressions pinned to a commit).
  3. **SGLang for torch_tpu (`sglang-torchtpu`)** (live `v0.1.0-tpu`, `SGLANG_PLATFORM=tpu_oot`, single-host bring-up, RadixAttention & KV static-shape constraints, CUDA op fallbacks, boundary/abstention checks).
  4. **XLA and libtpu Flags** (`LIBTPU_INIT_ARGS` vs. `XLA_FLAGS` placement, fusion, collective-overlap, remat, layout flags, HLO flag verification, negative traps catching fabricated flags or legacy `XLA_USE_BF16`).
  5. **XLA Debugging (Compiler, Numerics, OOM)** (`xla_dump_to`, `xla_dump_hlo_pass_re`, HLO/LLO dumps, compile vs. runtime crashes, HLO diffs, NaN/`bf16` drift vs. CUDA, SparseCore mismatch detection, HBM OOM Error E1000, remat analysis).
  6. **Cluster Debugging** (multi-symptom incidents with logs, broken YAML, and red herrings: barrier victims vs. ICI/Megascale stragglers & sflag timeouts, HBM OOM vs. host Exit 137 OOM, SDC/ECC vs. numerics, targeted `TPU_VMODULE` capture, Pathways/Orbax startup, SIGILL/false SIGTERM, incomplete restore, GKE/Kueue/JobSet config bugs).
  7. **TPU7x (v7x) and Kernel Optimization** (dual-chiplet v7x behavior, HBM & MXU rooflines, Pallas/Mosaic kernel optimization verified on v7x silicon).
  8. **Distributed Training** (MaxText, TorchTitan, FSDP, Pathways, Orbax checkpointing verified on multi-host slices).
  9. **Abstention and Trap Prompts** (unsupported flags, nonexistent `torch_tpu` APIs, unlaunched features where the correct answer explicitly abstains instead of fabricating).
  10. **Control Set (KB-Independent)** (held-out baseline prompts to detect overfitting, prompt leakage, and judge drift).
- **G-1.6 (No Wiki-Trivia Lookup Paraphrasing):** For XLA Debugging (Pillar 5) and Cluster Debugging (Pillar 6), build novel multi-symptom scenarios from a real TPU/GKE repro or anonymized incident log (including logs, broken YAML, and red herrings). NEVER copy or paraphrase wiki pages into static lookup trivia.
- **G-1.7 (Baseline Model Stumping Requirement):** Each prompt MUST stump or partially stump the current target baseline model (evaluated in a fresh session with tools OFF and grounding OFF). Prompts solved cleanly by the baseline must be hardened before approval.
- **G-1.8 (Legacy `torch_xla` Migrate-vs.-Retire Rule):** When auditing an older `torch_xla` task, NEVER blindly find-and-replace `torch_xla` with `torch_tpu`. Only migrate if the exact failure mode reproduces on live TPU v6+ `torch_tpu` (`backend="tpu"`) silicon; if the failure disappears under `backend="tpu"`, retire the task and record why.

---

## 2. Golden Solution & Verification Block Standards

- **G-2.1 (Direct Answer Voice & Expert Authorship):** Write the Golden Solution as the direct answer itself—the reply you would want from a knowledgeable coworker—NOT meta-commentary describing what a good answer should do. Open immediately with the direct answer to what was asked.
- **G-2.2 (Explicit Answer Shape Selection):** Choose and record the exact Answer Shape with the task before drafting:
  - **Shape A — Straight answer:** Gives the fix, code, or root cause directly.
  - **Shape B — Challenge and correct:** Prompt contains a false premise/claim.
  - **Shape C — Ask for what is missing:** Either **C1 (Stop and ask)** for execution prompts missing required runtime inputs, or **C2 (Answer first)** for all other underspecified prompts.
- **G-2.3 (Shape B — False Premise Refutation):** If the prompt contains a false claim, explicitly name the claim, spend most of the golden solution's length refuting it and explaining why it is wrong, and then answer the remaining request. Accepting the false claim makes the task worthless.
- **G-2.4 (Shape C — Stop-and-Ask vs. Answer-First Policy):**
  - **Execution prompts** (asking the agent to run, benchmark, or deploy something) missing a required runtime input (workload, hardware, or target): stop and ask a targeted clarifying question for the exact missing input before running; do NOT silently guess execution parameters or fabricate run results.
  - **Every other prompt** (in any category) that leaves a detail out: do NOT stall with clarifying questions—use **answer-first** (best direct answer up front, explicit stated assumptions such as chip/version/dtype/topology, then a concrete verification check or offer to verify).
- **G-2.5 (Worked Arithmetic):** Whenever the answer depends on math (memory footprints, bytes, counts, tiling divisibility, FLOPs, operational intensity, roofline bounds), perform and display the worked arithmetic directly on the page.
- **G-2.6 (Working Standalone Code):** Whenever the prompt asks for code, provide complete, executable, idiomatic code that runs as written at the stated shapes, dtype, and chip—without unnecessary class wrappers or redundant boilerplate.
- **G-2.7 (Conciseness, Word Budget & Stated Assumptions):** Be complete without padding (a crisp engineering chat reply, not an article). Keep prose to roughly **150 to 700 words** (excluding code blocks and the Verification Block). Explicitly state all assumptions whenever the prompt is ambiguous.
- **G-2.8 (Matched Ground-Truth Verification Tier):** Ground every technical claim in primary sources (pinned repo commits with `file:line`, official Cloud TPU docs, `docs.jax.dev`, or the Scaling Book) and the matching Verification Tier:
  - **Tier 1** (Pillars 1, 2, 3, 4, 7-kernels, 8, and flag/API abstentions): Execute on live TPU `v6e` or `v7x` against a pinned repo commit and record hardware target, `repo@commit` + `file:line`, command, observed output, and date. (For flag/API abstentions, prove empirically that the flag/API does not exist.)
  - **Tier 2** (Pillar 7 specs/rooflines & TPU Knowledge Q&A specs): Pair an empirical TPU check where possible (e.g., `jax.devices()` on `v7x` or XProf roofline) with official public docs.
  - **Tier 3** (Pillars 5 & 6 XLA/cluster debugging): Novel multi-symptom scenario backed by a real TPU/GKE repro or anonymized incident log.
  - **Control Set (Pillar 10):** Match the verification tier of its underlying topic.
- **G-2.9 (Verification Block, Verification Script, and One-Line Verification Record):** Include a **Verification Block** containing independent unit tests (`verify.py` plus embedded code) verifying compilation and prompt requirements on target TPU v6+ silicon (using `torch_tpu` `backend="tpu"` for PyTorch). If the named chip is unavailable, run on another v6+ chip, explicitly document the substitution in the verification record, and explain why the result carries over. Pure-arithmetic checks may run anywhere if explicitly noted. Place the exact 1-line Verification Record at the top of the Verification Block followed by verbatim printed output (Verification Results):
  `Hardware: <chip>, <topology> | Software: <framework and libtpu versions, or the image digest> | Code: <repo>@<commit>, <file>:<line>, or "golden verification block" when there is no repo | Command: <command> | Date: <YYYY-MM-DD>`
  Both the Author and EVERY Reviewer tier (Tiers 2 to 8, External Reviewer, Feedback Arbiter, and KPI Auditor) MUST independently execute and audit both the Verification Script (`verify.py`) and the Verification Results verbatim (see `G-5.5`).
- **G-2.10 (No Nexus KB Paths):** NEVER cite or include internal Nexus KB paths in the Golden Solution, Grounding JSON block, or Rubric criteria. (KB retrieval is measured separately via telemetry.)
- **G-2.11 (Must-Not Scope Discipline):** Must-not items must target only genuine false claims or red herrings from the prompt or plausible fabricated claims (APIs, flags, hardware specs, mechanisms), never arbitrary stylistic bans.
- **G-2.12 (Revising and Correcting Failure Notes and Expected Results):** The Author (and Reviewers, by flagging defects for revision) MAY and MUST revise and correct the task's `Failure Note` and `Expected Results` whenever the incoming `TASK.md` entries contain factual errors, incomplete root causes, inaccurate baseline failure diagnoses, outdated hardware or API references (`v7e`, `torch_xla`), mismatches with Check 2 scores or Rubric criteria, or AI slop:
  1. Keep `TASK.md` read-only to preserve audit provenance. Write the corrected text inside `deliverable/deliverable.md` under explicit `## Revised Expected Results` and/or `## Revised Failure Note` headings, and log what changed and why in `Notes`.
  2. Anchor every claim in a revised `Failure Note` directly to the verbatim `Model Output` and Check 2 item outcomes. Align every claim in a revised `Expected Results` with the Golden Solution, Verification Block, and Rubric.
  3. Never modify the verbatim `Model Output` (the failed baseline response must stay untouched for Check 2 grading).
  4. `scripts/build_golden_outputs.py` automatically prefers `## Revised Expected Results` and `## Revised Failure Note` from `deliverable.md` over `TASK.md` when generating `tracker_aggregate.md` and `tracker_row.tsv`.

---

## 3. Grounding JSON Block Standards

- **G-3.1 (Presence Trigger):** Include a Grounding JSON block **if, and only if**, the Golden Solution relies on external documentation or pinned source code. If no external source is needed, omit the Grounding block completely—never invent a source.
- **G-3.2 (Strict Valid JSON Schema):** The Grounding block MUST be valid JSON wrapped in outer `{ }` braces so `json.loads()` succeeds cleanly (no trailing commas, no raw newlines inside strings), using exact keys:
  `{"grounding": {"sources": [{"id": "src-01", "uri": "<pinned primary URL>", "facts": ["<quote 1>", "<quote 2>"]}]}}`
- **G-3.3 (Primary Pinned URIs Only):** Every `uri` MUST be a pinned primary URL: a GitHub link pinned to a release tag or commit SHA (**NEVER** `/blob/main/` or `/blob/master/`), or an official public doc URL (Cloud TPU docs, `docs.jax.dev`, or the Scaling Book). NEVER use Nexus KB paths or placeholder `.md` paths.
- **G-3.4 (Complete Source Coverage & Verbatim Quotes):** List every primary source the Golden Solution rests on (including ones not quoted inline in the Golden Solution), and include **2 to 3 direct verbatim quotes** from that source in `facts`.
- **G-3.5 (Mandatory Negative Hallucination Item):** Every rubric MUST include at least one negative Grounding item (`gnd-XX`) with `"tags": ["hallucination"]` guarding against unsupported claims or fabricated APIs/flags/measurements. This item counts as a must-not item. Positive `"retrieval"` items are optional when other rubric items already grade the underlying facts.
- **G-3.6 (Grounding Atomicity, Single Tag & Zero Filename Citations):** Each Grounding rubric item must rest on at most one source, carry **EXACTLY ONE tag**—either `["retrieval"]` or `["hallucination"]` (NEVER add `"grounding"` as a tag)—and MUST NEVER require citing `.md` filenames, URLs, or URI paths. Every factual claim graded in a Grounding item must appear in the Golden Solution, and positive/negative Grounding items must be able to fail independently.

---

## 4. Rubric Schema, Aspects, Scoring, Official Tags & Quality Rules

- **G-4.1 (Item Count Bounds):** Every rubric MUST contain **6 to 14 items**. Extending up to a hard maximum of **17 items** is allowed ONLY when explicitly justified by prompt complexity.
- **G-4.2 (Exact Rubric JSON Schema & Validity):** The rubric MUST be a valid JSON array passing `json.loads()` (no trailing commas, lowercase `true`/`false`, no raw line breaks inside strings) using ONLY the exact field names `id`, `aspect`, `criterion`, `score`, `required`, and `tags`.
- **G-4.3 (Exact Aspects & ID Prefixes):** Every item's `aspect` and `id` prefix MUST match this exact table:
  - `Correctness` → `cor-XX`
  - `Completeness` → `cmp-XX`
  - `Diagnosis` → `dia-XX`
  - `Reasoning` → `rea-XX`
  - `Code validity` → `cod-XX`
  - `Numerical equivalence` → `num-XX`
  - `Performance reasoning` → `prf-XX`
  - `Grounding` → `gnd-XX`
  - `Pitfall` → `pit-XX`
  - `Format` → `fmt-XX`
- **G-4.4 (Positive Scoring Weights Only, 1–5):** Assign integer scores `1` through `5` (NEVER negative scores):
  - `5`: Wrong without it (central verdict, primary root cause, or core deliverable requested).
  - `4`: Action/fix the reader must take (incomplete without it).
  - `3`: Supporting reasoning proving real understanding, or guard against a specific wrong turn.
  - `2`: Value-add detail the answer still stands without.
  - `1`: Presentation, ordering, structure, or format.
  Must-not items earn their positive score when the response stays clean and `0` when violated.
- **G-4.5 (Exact Official Tag Vocabulary — Case-Sensitive):** Use ONLY tags from the official list below matching exact case, and NEVER repeat the aspect name as a tag. `Grounding` items MUST have exactly one tag; other aspects may have zero, one, or multiple allowed tags:
  - **Grounding (exactly 1 tag):** `retrieval`, `hallucination`
  - **Pitfall:** `false-premise`, `scope`, `api-existence`, `dynamic-shape`, `overclaim`, `misattribution`
  - **Correctness:** `verdict`, `hardware-spec`, `compiler-semantics`, `api-semantics`, `numerics`, `hardware-contrast`, `version`
  - **Completeness:** `fix`, `verification`, `trade-off`, `assumption`, `code`
  - **Diagnosis:** `localization`, `mechanism`, `primary`, `secondary`
  - **Reasoning:** `arithmetic`, `divisibility`, `roofline`, `uncertainty`
  - **Code validity:** `alignment`, `coverage`, `memory-fit`, `api-signature`, `semantics-preserved`
  - **Numerical equivalence:** `tolerance`, `accumulation-dtype`, `determinism`
  - **Performance reasoning:** `memory-bound`, `compute-bound`, `overhead-bound`, `trade-off`, `speedup`
  - **Format:** `[]` (empty list)
- **G-4.6 (Required False-Premise Pitfall Item):** Every prompt built around a false claim MUST include a `required: true` `Pitfall` item (`pit-XX`, `score: 5`, `tags: ["false-premise"]`) that quotes the prompt's false claim **verbatim** and demands that the response state it is incorrect.
- **G-4.7 (Required Abstention / Trap Item):** Every Abstention or Trap prompt (Pillar 9) MUST include a `required: true` item (`Correctness` with `["verdict"]` or `Pitfall` with `["api-existence"]`) verifying explicit abstention on unsupported flags, nonexistent `torch_tpu` APIs, or unlaunched features.
- **G-4.8 (Rubric Alignment for Answer-First vs. Clarifying Questions):**
  - For underspecified **non-execution prompts** (any category): reward answer-first + explicit assumptions (`Completeness`/`["assumption"]`) + verification check/offer (`Completeness`/`["verification"]`) + include a must-not item (`Pitfall`/`["scope"]`) against refusing to answer or stalling on minor unspecified details.
  - For **execution prompts** missing required runtime inputs (workload, hardware, or target): include a `required: true` clarifying-question item + a must-not item (`Pitfall`/`["overclaim"]` or `["scope"]`) against silently guessing execution inputs or fabricating results; when the response stops to ask, skip items grading the run itself.
- **G-4.9 (Atomicity):** Exactly one check per item; exactly one condition can fail it. If half-credit is conceivable, split the item.
- **G-4.10 (Binary):** Every criterion must be strictly answerable **yes or no**—never ask "how well"; express concrete thresholds.
- **G-4.11 (Anchored):** Eliminate vague words (`good`, `clear`, `thorough`, `adequate`, `deep`); anchor every criterion to concrete, verifiable text or code behavior.
- **G-4.12 (Assumptions & Equivalent Wording):** Grade the technical fact, not verbatim phrasing. An item depending on an assumption passes any response stating the same assumption or equivalent wording.
- **G-4.13 (Independence):** Every item must be scorable standalone without knowing how any other rubric item scored.
- **G-4.14 (Substance Over Style — ≤ 20% Format Cap):** Total score of all `Format` (`fmt-XX`) items MUST be at most **20% (one-fifth)** of the total possible rubric score.
- **G-4.15 (Mandatory Must-Not Item):** Every rubric MUST contain at least one must-not item (e.g., mandatory `gnd-XX` `hallucination` and/or `pit-XX` guards).
- **G-4.16 (Rare Required Use):** Reserve `required: true` strictly for the **1 or 2** fatal failures that make an answer worthless or actively misleading (do not exceed 2 required items without explicit justification).
- **G-4.17 (Aligned Scoring Statement):** Explicitly state the total possible score and scoring rule: `score_pct = earned_points / total_possible_points`, and failing ANY `required: true` item forces the final score to `0%`.
- **G-4.18 (Avoid Double Penalty):** Never punish a single mistake twice (e.g., if no code is produced, skip code-only items; do not write two criteria that cannot fail independently).

---

## 5. Mandatory Verification Checks & Automated QC

- **G-5.1 (Check 1 — Golden Solution Self-Score):** Score the Golden Solution item-by-item against the Rubric. It MUST pass every item (**100% full marks**). Fix any mismatch between Golden Solution, Verification Block, and Rubric before submission.
- **G-5.2 (Check 2 — Failed Baseline Model Score):** Score the real failed baseline model output item-by-item against the Rubric in a table with `id`, `Result` (`PASS`/`FAIL`), and a **non-empty `Why`** explanation for EVERY row. Report both the pre-gate raw point breakdown (e.g., `19/37`) and the post-required-gate score (`0%` if any required item failed). The failed baseline MUST score poorly; if it scores well, harden the rubric so it captures the actual failure mode.
- **G-5.3 (Check 3 — Inter-Rater Agreement Audit):** Verify every criterion is unambiguous enough that two engineers grading independently would agree yes/no without debate.
- **G-5.4 (Automated Pre-Flight QC Lint):** Run `python3 scripts/lint_csat_deliverable.py <deliverable_dir>` autonomously and achieve exit code `0` with zero errors across JSON validity, Grounding braces/URIs, banned tokens (`v7e`, `torch_xla`, `xm.`, Nexus KB paths, `/blob/main/`), aspect/prefix/tag rules, item/required counts, <= 20% format weight, anti-AI-slop rules, and Golden Solution prose word count.
- **G-5.5 (Mandatory Verification Script and Verification Results Audit Across Author and Every Reviewer):** The Author AND every Reviewer tier (Peer Reviewer, Lead Reviewer, Head Reviewer, Supervisor Reviewer, Superintendent, Chief Judge, Blind Clean-Room Litmus, External Reviewer, Feedback Arbiter, and Clean-Room KPI Auditor) MUST ALWAYS run through BOTH the **Verification Script** (`verify.py` plus embedded verification code) AND the **Verification Results** (1-line Verification Record and verbatim observed output):
  1. **Execute From Scratch:** Independently execute `verify.py` and every runnable code snippet inside an isolated `scratch/` directory via `run_command` (never eyeball code or trust earlier stages' claimed execution logs).
  2. **Audit the Verification Script:** Verify syntax (`python3 -m py_compile`), runtime correctness, edge-case coverage, negative/mutant tests proving assertions catch buggy implementations, zero banned or deprecated symbols (`v7e`, `torch_xla`, `xm.*`), and exact parity across `verify.py`, `deliverable.md`, and `golden_solution.txt`.
  3. **Audit the Verification Results:** Verify the 1-line Verification Record (`Hardware | Software | Code | Command | Date`) and compare freshly observed exit codes, stdout, stderr, and numerical outputs line by line against every result printed in `deliverable.md` and `golden_solution.txt`. Reject any missing, stale, truncated, mismatched, or fabricated output. When target TPU hardware or a library such as `jax` or `torch_tpu` is unavailable locally, execute every feasible syntax, AST, pure-Python behavioral, and QC linter check autonomously and confirm that no live TPU output was fabricated.

---

## 6. Prompt Authoring & Domain Technical Rigor (CSAT Standards)

- **G-6.1 (Prompt Format, Tone & Cognitive Complexity):** When authoring or revising prompts: use raw plain text (paste code directly with no wrappers/tags), write in the natural voice of a working engineer stuck on a real issue, enforce single intent (one question/task, no bundled requests), require reasoning/deduction rather than static lookup trivia, avoid duplicates, and state exact tensor shapes, data types (typically `bf16`), and target TPU v6+ chip.
- **G-6.2 (Kernel Optimization Three-Section Shape):** Kernel optimization prompts MUST format starter code in the standard 3-section layout (`# Imports`, `# Initialization` with `get_inputs()`, `# Computation` with `computation(...)`).
- **G-6.3 (Source Provenance & Physical Math Reconciliation):** All upstream source links must be active pinned URLs with `#L...` anchors (with explicit provenance disclosure when adapted/distilled). Hardware specs, memory budgets, and arithmetic intensity figures across Prompt, Failure Note, Golden Solution, and Rubric must be mathematically exact and physically possible.
- **G-6.4 (TPU Hardware & Roofline Rigor):** Enforce accurate TPU v6e/TPU7x architecture reasoning: 256×256 MXU alignment on v6e, `(8, 128)` 2D MXU register tiling, 1D VPU multiples of 128 (`fp32`) / 256 (`bf16`), VMEM vs. SMEM vs. HBM distinction (32 GB HBM on v6e; VMEM ~22× HBM bandwidth), dual-chiplet TPU7x behavior, SparseCore embedding offload, and ICI/twisted-torus collective bottlenecks.
- **G-6.5 (Static-Shape & Compiler Fidelity on `torch_tpu` / XLA):** Prohibit `.item()`, `.tolist()`, `print()`, dynamic boolean-mask/nonzero indexing (`key[mask]`) inside `torch.compile(backend="tpu", fullgraph=True, dynamic=False)`, eager fallbacks (require `FakeTensor` registration on `torch.library.custom_op`), and low-precision reduction instability (upcast reductions/norms to `float32`, then cast back to `bf16`).
- **G-6.6 (Pallas / Mosaic Kernel Rigor):** Enforce sequential/lexicographical grid semantics, double-buffered VMEM fit, valid `PrefetchScalarGridSpec` pipelining (never fabricate APIs like `pl.prefetch(True)` or GPU spaces like `SMEM` on TPU), and valid `index_put_`/`scatter_add_` duplicate-index semantics.
- **G-6.7 (GPU-to-PyTorch API Conversion Rigor):** Preserve numerical equivalence within stated tolerances, map CUDA/Triton idioms to idiomatic compilable PyTorch (`F.scaled_dot_product_attention`, `as_strided`, `unfold`, `scatter_add_`, `torch._scaled_mm`), avoid full KV-cache copy/reallocation per step, and ensure zero `torch.compile` graph breaks.
- **G-6.8 (Reproducible Self-Contained Verification):** All scripts, JSON blocks, and verification tests included in the deliverable must execute deterministically from a clean environment with zero warnings, zero undeclared dependencies, and exact output match.
