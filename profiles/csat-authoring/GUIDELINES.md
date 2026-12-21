# CSAT Prompt Authoring — Canonical Team Guidelines & Domain Evaluation Checklists

> **Authority Notice:** This file encodes the **CSAT Question Bank - Team Guidelines** together with all four domain evaluation checklists (**TPU Knowledge Q&A**, **Hardware Profiling & Debugging**, **GPU Kernel to PyTorch API Conversion**, and **Kernel Optimization**), reconciled with the **Version 2.0 (2026-12-17)** hardware and PyTorch backend updates for new authoring (`TPU v6+` and native `torch_tpu`). Every rule carries a unique `G-X.Y` ID for deterministic review and Anti-False-Positive gating.

---

## 0. Objective, Hardware Scope & Version 2.0 Precedence

- **G-0.1 (Mission & Authentic Customer Proxy):** Every task must be a realistic, test-case prompt simulating how a real ML Ops or Performance Engineer interacts with Google TPU AI agents when stuck on a genuine technical problem—generating reliable CSAT signals rather than textbook trivia.
- **G-0.2 (TPU v6+ Hardware Target & Naming — Version 2.0 Precedence):** All new prompts MUST target TPU v6+ hardware (`v6e`, `TPU7x`/`v7x`, or newer). Do NOT author new prompts targeting legacy generations before `v6e` (`v3`, `v4`, `v5e`, `v5p`). Always write `TPU7x` or `v7x`—NEVER use the internal code `v7e`. CUDA/Triton code may appear ONLY as the source of a conversion targeting TPU.
- **G-0.3 (Native `torch_tpu` for New PyTorch Prompts — Version 2.0 Precedence):** All new PyTorch prompts targeting TPU MUST use the native `torch_tpu` backend (`torch.device("tpu")`, `torch.compile(backend="tpu")`) on latest releases—do NOT author new prompts around deprecated `torch_xla`, `xm.mark_step()`, `xm.xrt_world_size()`, `xm.xla_device()`, `xmp.spawn()`, or bugs already fixed in latest releases. State the library version in the prompt whenever the answer depends on it.
- **G-0.4 (Complete Tracker Deliverable Fields):** Every authored CSAT task MUST include all required tracker fields completely populated: `UID`, `Category`, `Subcategory`, `Difficulty` (`Easy` | `Moderate`/`Medium` | `Hard`), `Has code` (`Yes` | `No`), `Shape` (`A` | `B` | `C1` | `C2`), `Prompt`, `Source`, `AI Studio Link`, `Model Result` (`Stumped` | `Partially Solved`), `Model Output`, `Failure Note`, `Expected Results`, and `Notes` (populated when disclosing custom authorship, adaptation provenance, test settings, or false-premise traps; blank when defaults apply).

---

## 1. Prompt Quality, Format & Category Alignment (Phase 1)

- **G-1.1 (Raw Plain-Text Format):** The prompt MUST be strictly raw plain text. If code is required, paste it directly inside the prompt with NO wrappers, XML/JSON tags, or artificial scaffolding.
- **G-1.2 (Organic Frustrated-Engineer Persona):** Write in the natural, organic voice of a working engineer stuck on a real issue (*"I am stuck on X, what do I do"*), NEVER a synthetic or textbook retrieval query (*"What is the VMEM capacity of v6e?"*).
- **G-1.3 (Single Intent):** Each prompt MUST ask ONE focused question or task. Do NOT bundle multiple unrelated requests into a single prompt.
- **G-1.4 (Cognitive Complexity — Reasoning Over Retrieval):** Every prompt (especially TPU Knowledge Q&A) MUST require multi-step reasoning, mathematical deduction, or root-cause diagnosis—NEVER static documentation lookup or wiki paraphrasing.
- **G-1.5 (Explicit Category & Subcategory Alignment):** The prompt MUST explicitly align with its assigned P0 Category (`TPU Knowledge Q&A`, `Kernel optimization`, `GPU Kernel to PyTorch API conversion`, or `Hardware profiling and debugging`) and one of its official subcategories (or expanded 10 technical pillars).
- **G-1.6 (Non-Duplication / Uniqueness):** The prompt MUST be meaningfully distinct from existing questions in the same category/subcategory in the tracker.
- **G-1.7 (Explicit Hardware, Shapes & Dtype Specifications):** Unless the prompt is explicitly a *Deliberately underspecified* question, state exact tensor shapes, data types (typically `bf16`), and the target TPU chip (`v6e` or `TPU7x`/`v7x`).
- **G-1.8 (Kernel Optimization Three-Section Code Format):** Every **Kernel optimization** prompt MUST format starter code cleanly as a standalone snippet in the exact 3-section structure (`# Imports`, `# Initialization` with `def get_inputs(): ... return dynamic_args, static_args`, `# Computation` with `def computation(...): ... return out`), with class wrappers and unused imports stripped and the target op placed inside `computation()`.
- **G-1.9 (Hardware Profiling Context Completeness):** Every **Hardware profiling and debugging** prompt MUST include standalone runnable JAX/Pallas (or PyTorch/XLA) code paired with EITHER a real compiler/runtime error message (Error-Driven) OR a real performance profile excerpt (Performance-Driven).
- **G-1.10 (Deliberate Ambiguity & False-Premise Traps):** Deliberately underspecified questions or false-premise traps are allowed and encouraged to stump models, PROVIDED every deliberate trap or composed symptom is explicitly declared in `Notes` and accurately graded in `Expected Results`.

---

## 2. Code Execution, Baseline Stumping & Source Provenance

- **G-2.1 (Autonomous Code Execution & Repro Verification):** Every code snippet, bug reproduction, error message, or conversion target in the prompt MUST be autonomously executed and verified to work/reproduce as claimed—stripped to standalone form with zero undeclared dependencies or hidden local state.
- **G-2.2 (Mandatory Baseline Evaluation Protocol):** Every prompt MUST be evaluated in AI Studio against the designated baseline model (start with **Gemini 3.7 Flash** with Antigravity agent; escalate to **Gemini 3.1 Pro** where required by the conversion/difficulty gauntlet) in a **fresh session** with **tools OFF** and **grounding OFF**.
- **G-2.3 (Verified Stumping Requirement):** The recorded `Model Result` MUST be **`Stumped`** or **`Partially Solved`**. Any prompt that results in `Solved` MUST be hardened/refined for higher difficulty before submission.
- **G-2.4 (Active Pinned Source URLs & Line Anchors):** The `Source` field MUST contain valid, active, non-broken URLs pinned to a commit/tag (never `/blob/main/`) with exact line-number anchors (`#L...`) matching upstream code (Hugging Face `modeling_*.py`, vLLM, FlashAttention, `openxla/tokamax`, `jax-ml/jax` issues, Cloud TPU docs, Scaling Book).
- **G-2.5 (Adaptation & Provenance Disclosure):** Whenever upstream code is adapted, simplified, or distilled into a standalone benchmark—or authored from scratch—explicitly disclose provenance and adaptation details in BOTH the `Source` and `Notes` fields.
- **G-2.6 (Accurate Failure Note & Physical Math Reconciliation):** The `Failure Note` MUST accurately describe the model's observed failure mode from `Model Output` without fabricating hardware specs or unphysical mechanisms (e.g., never confuse sequential Pallas grid traversal with concurrent thread races). All HBM capacities (`v6e`: 32 GB HBM, `v5p`: 95 GiB HBM3, `v5e`: 16 GB), MXU dimensions (`256×256` on `v6e`/`v7x`), VMEM bandwidth (~22× HBM), memory footprints, and arithmetic intensities MUST be mathematically exact and reconciled across `Prompt`, `Failure Note`, and `Expected Results`.
- **G-2.7 (Objective Expected Results & Grading Boundaries):** `Expected Results` MUST state all necessary technical components of a correct answer and define objective boundaries distinguishing `Solved`, `Partially Solved`, and `Stumped` (including mandatory false-premise refutation or stop-and-ask criteria where applicable).

---

## 3. Domain Checklist — TPU Knowledge Q&A (Phase 2)

- **G-3.1 (Hardware Fundamentals & MXU/Register Alignment):** Enforce accurate reasoning on TPU v6e `256×256` MXU utilization curves (e.g., 128 vs. 256 vs. 384 padding cliffs), 2D vs. 3D torus routing latency, and `(8, 128)` vector register tiling alignment.
- **G-3.2 (Roofline, Sharding, Parallelism & Cost Modeling):** Enforce HBM vs. VMEM (~22× bandwidth) roofline reasoning, JAX SPMD non-contracting axis AllGather penalties over ICI, twisted torus relief for heavy Tensor Parallelism, O(n^3) compute vs. long-sequence activation HBM explosion, and SparseCore offloading for memory-bound embedding lookups.
- **G-3.3 (Training, Inference & TPU-vs-GPU Architecture Rigor):** Enforce pod/slice topology limits, silent float64 hardware downcasting on TPU, KV-cache HBM-bound decode vs. compute-bound prefill (and PagedAttention), speculative decoding draft overhead vs. memory-latency savings, SIMT/warp (`__shfl_down_sync`) vs. systolic/VPU reduction translation, and GPU SMEM vs. compiler-managed TPU VMEM.
- **G-3.4 (Compiler Sync Breaks & Ambiguity Handling):** Enforce identification of host-sync graph breaks (`.item()`, `print()`), worker-scope device rules, physical HBM feasibility checks, and safe handling of deliberately underspecified prompts (stop-and-ask when required execution inputs are missing; answer-first with stated assumptions otherwise).

---

## 4. Domain Checklist — Hardware Profiling & Debugging (Phase 2)

- **G-4.1 (Error-Driven Tiling, Memory, Grid & MLIR Rigor):** Enforce `(8, 128)` 2D MXU / 128 (`fp32`) / 256 (`bf16`) 1D VPU divisibility, VMEM (large tensors) vs. SMEM (too many scalars) exhaustion distinction (including double-buffering impact), sequential/lexicographical Pallas grid traversal (no dynamic out-of-bounds sparse reads), and strict MLIR typing (no Triton `tl.constexpr` or GPU `SMEM` spaces on TPU).
- **G-4.2 (Performance-Driven Fusion, Pipelining, Block Sizing & Padding):** Enforce fusing `pl.dot` + elementwise ops in VMEM to avoid HBM roundtrips (never bypassing the prompt by replacing a custom kernel with `jnp.matmul`), valid async DMA `PrefetchScalarGridSpec` pipelining (never fabricating `pl.prefetch(True)`), `256×256` MXU-saturating block sizing on v6e, and balanced static bucketing/sequence packing over naive max-length padding or unconstrained dynamic shapes.
- **G-4.3 (Red-Herring Rejection & Standalone Function Code):** Enforce seeing through false user diagnoses/red herrings and delivering clean, concise, standalone executable functions without bloated class wrappers or redundant imports.

---

## 5. Domain Checklist — GPU Kernel to PyTorch API Conversion (Phase 2 & 3)

- **G-5.1 (Compilable PyTorch Mapping Matrix):** Enforce idiomatic, compilable PyTorch mappings: `torch.library.custom_op` + `FakeTensor` registration (preventing eager fallback), `torch._dynamo.mark_dynamic` for dynamic dimensions, `F.scaled_dot_product_attention(..., is_causal=True)`, zero-copy `torch.as_strided` views, `torch.unfold` for CUDA `__shared__` sliding windows, vectorized inner-dim reductions for warp shuffles (`__shfl_down_sync`), deterministic `scatter_add_` for cross-block atomics (no `.item()` host sync), `torch._scaled_mm` for FP8 scaled matmuls (no HBM-blowing BF16 unpack), and `getCurrentCUDAStream` + `recordStream` for external C++ library wrappers.
- **G-5.2 (Zero-Tolerance Conversion Red Flags):** Fail any solution that triggers eager fallback inside `torch.compile`, ignores stream/memory lifecycle safety when wrapping external C++ pointers, or violates HBM budgets via naive low-precision upcasting.

---

## 6. Domain Checklist — Kernel Optimization (Phase 2)

- **G-6.1 (Universal Fusion, Memory, Tiling & Prepacking):** Enforce single-HLO operation fusion (`F.silu(x) * up`), eliminating large HBM intermediate activations, MXU-aligned `256`-divisible tiling on TPU v6e, weight concatenation/pre-transposition inside `# Initialization` (`get_inputs()`), and exact shape/dtype preservation (`bf16`).
- **G-6.2 (Subcategory Optimization Patterns):** Enforce branchless masking (`x * mask` / `F.relu(x)` over `torch.where`), in-place reuse (`add_`, `mul_`), `float32` accumulation for low-precision reductions (`x.float().sum(-1).bfloat16()`), single-pass mean/variance algorithms, avoiding runtime `.transpose()` (`F.linear`), algebraic/fused attention masking (`F.scaled_dot_product_attention`), native broadcasting (no `.repeat()`), XLA-friendly control flow (no unrolled Python loops), activation checkpointing (`torch.utils.checkpoint.checkpoint`), mixed-precision accumulation, and static padding for awkward shapes.
