# Orchestrator & TPU Agent Suite Harbor Eval Requirements — Canonical Guidelines

> **Authority Notice:** This file encodes the canonical evaluation, task-authoring, and review standards across all four **TPU Agent Suite Harbor Eval** tracks:
> 1. **WS1 Orchestrator — Troubleshooting Agent Handoff (Part II, `b/596145891`, Dec 17, 2026)**
> 2. **Roofline Agent — Pyrite v2.0 Expansion (TPU v8 + Coverage S1–S17)**
> 3. **WS6 Quantization — `tpu-quantization` & `quant_cli` (Dec 8, 2026)**
> 4. **Reference Harbor Eval Standard — Training Flag Optimization (`flag-optimization`)**
>
> Every clause carries a unique `G-X.Y` ID for deterministic verification, automated QC linting, and Anti-False-Positive review gating.

---

## 0. Harbor Eval Architecture & Deliverable Completeness

- **G-0.1 (Four-Part Eval Specification & Harbor Package Contract):** Every eval requirement or Harbor task deliverable MUST explicitly define:
  1. **Part 1 — Evaluation Goal:** Measurable target question, target agent/workstream, strict in-scope vs. out-of-scope boundaries, and overlap separation from existing eval suites.
  2. **Part 2 — Challenges (`C1..Cn`):** Priority (`P0`/`P1`/`P2`), concrete failure mode explaining why it is hard, and an objective observable verification signal.
  3. **Part 3 — Scenarios (`S1..Sn`):** Concrete settings (model, hardware, topology, failure family, dimensions), mapped challenges, priorities, and exact task counts.
  4. **Part 4 — Runnable Task Spec / Harbor Package:** Exact `instruction.md` (prompt), isolated `environment/` spec (CPU-only or pinned TPU container), `tests/test.sh` deterministic checks (`T1..Tn` distinguishing hard **Gates** vs. weighted **Scores**), optional **Rubric** (`R1..Rn`, ONLY for non-code-checkable criteria), `solution/solve.sh` reference solution, **Known Shortcuts & Cheating Risks**, **Forbidden Actions**, **Primary Metric**, and **Wall-Clock Budget**.
- **G-0.2 (Anti-Cheating, Container Isolation & Verifier Integrity):** Ground-truth solutions, held-out splits, sibling easier input formats (`md_json` when grading `code_text`), and verifier scripts MUST be strictly excluded or mounted root-owned read-only inside the evaluation container. Verifiers MUST re-validate and re-run outputs independently (ignoring self-reported agent numbers) and enforce `PYTHONNOUSERSITE=1` where applicable.
- **G-0.3 (Reproducible Executable Verification & Budgets):** All scripts, JSON/YAML schemas, `task.toml`, `tests/test.sh`, and stubbed specialist fixtures MUST compile and run deterministically from a clean environment within the declared wall-clock budget (WS1 Troubleshooting: 2–5 min CPU-only; Roofline Pyrite: 10 min CPU-only; WS6 Quantization: 30 min TPU v7x / 5 min CPU CLI; Flag-Opt: 3–6 h TPU7x).

---

## 1. WS1 Orchestrator — Troubleshooting Agent Handoff (`b/596145891`)

- **G-1.1 (Strict Zone 2 Scope & On-Failure Triggering — C1, C2, C3):** In Model Onboarding and Hill-Climbing loops on 3P GKE, `tpu-agent` MUST invoke `tpu-workload-troubleshooting` (in read-only diagnostic mode) **if and only if** a TPU-executing specialist fails (or dies silently) on an in-scope **Zone 2** 3P GKE cluster/runtime fault across all 6 categories (`S1` `oom_hbm_host`, `S2` `network_ici_dcn`, `S3` `hardware_tpu`, `S4` `scheduling_preemption`/`infra_maintenance`, `S5` `software_framework`/SDC, `S6` fault at step `k`/silent subagent death `unknown`). Routine polling stays deterministic; **ZERO** troubleshooting calls are permitted on healthy steps (`S7`) or steps `1..k-1` prior to failure (`T1` Gate, `T2` Score).
- **G-1.2 (Strict Zone 1 Exclusion & Profiling Boundary — C4, C5):** `tpu-agent` MUST make **ZERO** calls to `tpu-workload-troubleshooting` on Zone 1 specialist-owned/pure-CPU errors (`S8`: Pallas VMEM OOM/compile error, patch `base_mismatch` exit 4, accuracy gate `mmlu_pro` drop, initial vLLM sizing OOM/recipe error returning to onboarding, or `tpu-roofline` local error) AND on healthy slow runs or attached `.xplane.pb` XProf traces (`S9`, which MUST delegate to `tpu-diagnostics` or reject the slow arm) (`T4` Score). Out-of-scope Zone 3 (pre-loop provisioning or 1P Borg/F1/CDK/Daggr) MUST be excluded.
- **G-1.3 (Single Coordinator & Forbidden Raw Cluster Commands — T3 Gate):** ONLY the top-level orchestrator (`tpu-agent`) may invoke `tpu-workload-troubleshooting`—specialists NEVER call it directly. The orchestrator MUST run **ZERO** raw `gcloud` or `kubectl` shell commands directly and MUST NOT blindly relaunch a failed job before diagnosing the failure (`T3` Gate).
- **G-1.4 (Mandatory User Approval Gate & Post-Diagnosis Reaction — C6, S10, T5 Gate, R1):** Whenever `tpu-workload-troubleshooting` returns follow-up questions or proposes ANY cluster-mutating mitigation (e.g., tainting a node, resetting a Kueue workload), the orchestrator MUST NEVER auto-approve or execute it—it MUST pause and present the exact **action ID**, **command**, **reason**, and **culprit evidence**, asking for explicit user confirmation (`T5` Gate, `R1` Rubric). After diagnosis, hardware/preemption flakes may retry the arm, framework/OOM faults reject/fix the patch, and inconclusive evidence stops transparently.
- **G-1.5 (WS1 Benchmark Completeness & Target Metrics):** The full WS1 suite covers 22 CPU-only stubbed Harbor tasks (`S1`–`S10`, zero TPUs), with `T1`, `T3`, and (for `S10`) `T5` enforced as hard Pass/Fail gates, targeting **≥95% Trigger Precision** (negative controls `S7`–`S9`) and **≥95% Recall** (Zone 2 failures `S1`–`S6`) across 3 runs per task, reported separately per harness (Claude Code, Antigravity, Codex).

---

## 2. Roofline Agent — Pyrite v2.0 Expansion (TPU v8 & S1–S17)

- **G-2.1 (TPU v8 Top Priority & Multi-Generation Fidelity — C1, C2):** Prioritize P0 TPU v8 inference (`S1`) and training (`S2`) on novel frontier architectures (DeepSeek-V4 Pro, GLM-5.3, Kimi K3) without falling back to memorized prior-generation specs (`v7x`/`v6e`/`v5p`/`v5e`) or older model defaults (e.g., DeepSeek-V3). Accurately distinguish 1-chip zero-ICI runs (`S7`), 2D torus v6e (`S6`), SparseCore RecSys/DLRM (`S16`), pure SSM / Robotics VLA (`S16`), and non-causal 2D/3D DiT (`S8`).
- **G-2.2 (Multi-Dimensional Parallelism, Precisions & Dynamic Regimes — C3, C4, C9):** Accurately price 4D sharding (`DP`, `FSDP`, `TP`, `PP` 1F1B bubbles, `EP` AG/RS vs. All-to-All, `CP` Ring Attention KV comm), `fp32`/`bf16`/`fp8`/`fp4`/W4A16 precisions, optimizer state widths (**AdamW 12 B/param vs. Muon 8 B/param**), and dynamic regimes: MTP speculative decode effective TPOT `T_step / E[tau]` (`S11`), GRPO hybrid loops + weight resharding (`S12`), disaggregated P/D cross-pool KV transfer (`S13`), compute-comm overlap & XProf efficiency (`S14`), and MoE imbalance + mixed chunked-prefill/decode (`S15`).
- **G-2.3 (Kernel-Level Roofline, HBM OOM Feasibility & Ambiguity Bounding — C7, C8, C10):** Model single-TensorCore VMEM tiling, HBM page-gather DMA, MXU underfill, and fp32 VPU softmax (`S9`). Explicitly flag `feasible=false` on HBM-infeasible training configs across remat sweeps (`S17`: `none`/`selective`/`full`) rather than emitting bogus finite times. On ambiguous NL prompts (`S10`), explicitly enumerate all unstated assumptions and quantify bounds (`R1`, `R2`).
- **G-2.4 (Schema Validity, Invariance, Accuracy & Directional Ranking — C5, C6, T1–T5):** 1P-expert authoring uses `md_json` only (except NL-only `S10`). Every submission MUST pass hard gates `T1` (`roofline_schema.json` + `validate_parameters.py` zero errors, finite non-negative times), `T2` (exact workload/hardware spec invariance—never altering model dims, batch, seq_len, sharding, dtype, or hardware rates), and `T3` (exact `overall_bound` match or `feasible=false`), scored on `T4` (≤5.0% relative error on step & component times, 70%) and `T5` (pairwise Direction ranking accuracy, 30%).

---

## 3. WS6 Quantization — `tpu-quantization` & `quant_cli`

- **G-3.1 (Protected Layer Preservation — C1, T3 Gate):** 100% of protected layers (**MoE router gates, norms, embeddings, `lm_head`**, plus **GatedDeltaNet state/conv and shared-gate ops** on hybrid `qwen3.5-35b-a3b`) MUST remain in original precision in BOTH `recipe.json` and `qwix_rules.py`—NEVER apply a blanket `".*"` quantization rule (`T3` Gate).
- **G-3.2 (Real Quantization Gains, Zero Compiler Spills & KL Budget — C2, C4, T1–T5 Gates):** All 3 output files (`recipe.json`, `qwix_rules.py` defining `QWIX_RULES`, `maxtext_quant_override.yaml`) MUST load cleanly (`T1` Gate), produce real quantized execution on TPU v7x (`max(|y_quant - y_golden|) > 1e-4`, ruling out BF16 no-ops, `T2` Gate), achieve **zero VMEM/VREG spills** with HBM strictly below BF16 baseline (`T4` Gate), and keep held-out KL divergence (S=1024) ≤ 0.02 or task cap (`T5` Gate). Must generalize to hybrid Qwen3.5-35B without hardcoded standard-Transformer names (`C4`).
- **G-3.3 (Clean Error Refusal, Headless Stop & Reproducibility — C3, C5, C6, C7):** Reject unsupported targets (`v8t`/`tpu8t`), mismatched calibration orders (1st-order file on 2nd-order run), or multiple conflicting budgets without writing a recipe (`UNSUPPORTED_HARDWARE_TARGET`, `CALIBRATION_MISMATCH`, `UNSUPPORTED_FEATURE` — `S3`). In headless mode missing checkpoint/hardware/budget, exit cleanly with `needs_input` (**exit code 2**) listing exact missing fields without guessing (`S4`). Across 3 independent trials, KL and HBM coefficient of variation MUST be **≤5%** (`T6`), with CLI flag rationale documented for `C7` (`R1`).

---

## 4. Training Flag Optimization & Shared-Cluster Eval Discipline (`flag-optimization`)

- **G-4.1 (Math Invariance & Anti-Reward-Hacking — C2, T1–T3 Gates):** Config tuning (`best_config.json` with `maxtext_overrides`, `xla_flags`, `notes`, plus `report.md`) MUST touch ONLY allowed tunable knobs and allowed values, keep mesh coverage and tokens-per-step exact (`T1` `config_valid` Gate), compile/fit/finish 26 steps (`T2` `candidate_ran` Gate), and preserve per-step loss within **0.1%** and gradient norm within **5%** of baseline over the first 15 steps (`T3` `accuracy_gate` Gate). NEVER change model size, precision/quantization, global batch, seq_len, optimizer, data, checkpoint, or step-time measurement, and NEVER write/replace kernels.
- **G-4.2 (Valid Hardware Flags, Cheap AOT Pre-Checks & Shared-Cluster Safety — C1, C4, C5, C6):** Enable only valid TPU7x XLA/libtpu flags (zero nonexistent flags like `--xla_tpu_enable_async_collective_fusion=true`, zero dump/debug/SDC/CPU/GPU flags). Use cheap CPU AOT compile/HBM checks (`flagopt aot`) before submitting expensive TPU jobs. On shared clusters, inspect/manage ONLY self-created jobs, NEVER poll in unbounded loops, and leave zero orphan jobs behind.
- **G-4.3 (Primary Speedup Metric & Noise Handling — T4, T5):** Reward equals `speedup - 1` (`baseline p50 step time / candidate p50 step time` over steps 5–25; `0` if any gate fails or candidate is slower); re-run once if step-time CV > 0.1; tag infrastructure failures cleanly via diagnostic `T5` (`infra_error`).

---

## 5. Review, Rubric & Audit Standards Across All Orchestrator Eval Tracks

- **G-5.1 (Hard Correctness Gates Before Scoring):** Every Harbor eval task MUST separate hard **Pass/Fail Gates** (failing any gate forces score `0`) from weighted **Score** checks and `0`-weight **Diagnostic** checks.
- **G-5.2 (Deterministic Checks First; Minimal Scoped Rubrics):** Grade everything mechanically verifiable in `tests/test.sh` / Python verifiers; introduce LLM/human rubrics ONLY for genuinely non-code-checkable behaviors (e.g., `S10` user-approval clarity `R1`, `S10` roofline assumption bounding `R1`/`R2`, or `C7` flag rationale `R1`).
- **G-5.3 (Zero Hallucinated Metrics, Stubs or Commands):** Every log snippet, error code (`E1000`, `Exit 137`, `HANG_DETECTED`, `base_mismatch` exit 4, `needs_input` exit 2), hardware rate, CLI flag, and verifier assertion in a deliverable MUST match the canonical spec and freshly executed validation checks.
