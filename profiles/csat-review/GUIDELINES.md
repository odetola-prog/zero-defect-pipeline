# CSAT Prompt Peer & Lead Reviewing — Canonical Team Guidelines

> **Authority Notice:** Use this profile when acting as **Peer Reviewer (Section 4.1 / 4.1.1)** or **Final Lead Reviewer (Section 4.2 / 4.2.1)** auditing CSAT prompts authored by **external authors**. Combines all objective Peer Review & Final Lead Review compliance gates with the four domain evaluation checklists and Version 2.0 (`TPU v6+` / native `torch_tpu`) rules. Every clause carries a unique `G-X.Y` ID.

---

## 0. Reviewer Mandate & Verdict Tiers

- **G-0.1 (Strict Gatekeeping — Never Rewrite External Author's Work):** As a reviewer, NEVER silently rewrite or fix the external author's tracker row or code. Audit strictly against canonical criteria, run all code from scratch, verify stumping independently, and produce an indisputable, evidence-backed revision packet (`UNCONDITIONAL_APPROVAL` | `CONDITIONAL_APPROVAL` | `MINOR_REVISION_REQUESTED` | `SEND_BACK_BLOCKERS` / `Changes Required`).
- **G-0.2 (Zero False Negatives & Zero False Positives):** Never approve a task with a real guideline, mathematical, execution, or stumping defect; never reject based on ungrounded stylistic nitpicks. Every finding MUST cite an exact `G-X.Y` clause, quote the offending field/line verbatim, show the exact repro command or error, and specify the exact fix required for re-submission.
- **G-0.3 (Version 2.0 Hardware & Backend Gate):** Reject any NEW prompt targeting legacy TPU generations (`v3`, `v4`, `v5e`, `v5p`), using the banned internal chip code `v7e` (must be `TPU7x`/`v7x`), or authoring new PyTorch tasks around deprecated `torch_xla`/`xm.*` instead of native `torch_tpu` (`backend="tpu"`).

---

## 1. Peer Review Gate — Prompt Quality, Clarity & Category Alignment (4.1 / 4.1.1)

- **G-1.1 (Raw Plain-Text Format & Zero Wrappers):** Verify the `Prompt` is strictly plain text with any code pasted directly inside—no XML/JSON tags or artificial wrappers.
- **G-1.2 (Single Intent & Natural Engineer Voice):** Verify the prompt asks ONE clear question/task (no bundled requests) and sounds natural and organic—like a working engineer stuck on a real issue, not a synthetic textbook lookup.
- **G-1.3 (Category & Subcategory Alignment):** Verify the prompt matches its assigned P0 Category (`TPU Knowledge Q&A`, `Kernel optimization`, `GPU Kernel to PyTorch API conversion`, `Hardware profiling and debugging`) and official Subcategory.
- **G-1.4 (Kernel Optimization 3-Section Contract):** For `Kernel optimization` prompts, verify starter code uses the exact 3-section structure (`# Imports`, `# Initialization` with `def get_inputs()`, `# Computation` with `def computation(...)`), strips class wrappers/unused imports, and explicitly states operands, shapes, dtype (`bf16`), and target chip (`v6e` or `TPU7x`).
- **G-1.5 (Knowledge Q&A Reasoning Depth & Hardware Profiling Completeness):** For `TPU Knowledge Q&A`, verify the question requires genuine reasoning/deduction rather than static doc/wiki lookup. For `Hardware profiling and debugging`, verify the prompt supplies standalone code PLUS a real compiler error message or performance profile excerpt.
- **G-1.6 (Context Completeness & Non-Duplication):** Verify all necessary technical parameters/context are present (unless explicitly flagged as a *Deliberately underspecified* prompt) and confirm no overlap/duplicate exists within the category/subcategory.

---

## 2. Autonomous Code Verification & Stumping Audit (4.1.1)

- **G-2.1 (Independent Code Execution from Scratch):** Autonomously execute every code snippet, bug repro, or conversion kernel in the external author's submission inside a clean scratch directory. Reject immediately if code has syntax errors, undeclared imports, hidden local state, or fails to reproduce the claimed error/behavior.
- **G-2.2 (AI Studio Baseline Protocol Verification):** Verify the prompt was tested against the designated baseline model (Gemini 3.7 Flash / escalated to Gemini 3.1 Pro where required) with standard settings (**fresh session**, **tools OFF**, **grounding OFF**) and a valid `AI Studio Link`.
- **G-2.3 (Verified Stumping Outcome):** Verify `Model Result` is genuinely **`Stumped`** or **`Partially Solved`** by cross-checking `Model Output` against `Expected Results` and `Failure Note`. Any prompt actually solved by the baseline MUST be sent back (`Changes Required`) to harden difficulty.
- **G-2.4 (Source URL Validity & Adaptation Provenance):** Verify the `Source` field contains valid, active, pinned URLs (no `/blob/main/`) with exact `#L...` line anchors matching upstream code. If adapted/distilled or custom-authored, verify explicit provenance disclosure appears in BOTH `Source` and `Notes`.
- **G-2.5 (Tracker Field Completeness & Accurate Failure Note):** Verify `Model Output`, `Failure Note`, `Expected Results`, `AI Studio Link`, `Source`, `Has code`, and `Difficulty` are all populated. Verify `Failure Note` accurately reflects the actual model error without asserting false hardware specs or unphysical execution mechanisms (e.g., concurrent races on sequential Pallas grids).
- **G-2.6 (Expected Results & Notes Rigor):** Verify `Expected Results` clearly specifies every required component of a correct answer and objective boundaries for `Solved`, `Partially Solved`, and `Stumped`. Verify `Notes` discloses custom authorship, test settings, and any deliberate false-premise traps (and is empty when defaults apply).

---

## 3. Final Lead Review Gate — Mathematical & Hardware Rigor (4.2 / 4.2.1)

- **G-3.1 (Peer Approval Audit Trail):** For Final Lead Review (`Complete`), verify the prompt has passed Peer Review with `Peer Approved`, reviewer LDAP, and completion date recorded, and verify the peer review did not miss any guideline violation.
- **G-3.2 (Physical Math & Hardware Spec Reconciliation):** Re-calculate and verify every technical number across `Prompt`, `Failure Note`, and `Expected Results`: HBM limits (`v6e`: 32 GB, `v5p`: 95 GiB, `v5e`: 16 GB), `256×256` MXU alignment, `(8, 128)` register tiling, VMEM (~22× HBM bandwidth), memory footprints, and arithmetic intensity—all MUST be mathematically exact and physically possible.
- **G-3.3 (False-Premise & Trap Declaration Rigor):** Verify every deliberate false-premise trap or red herring is explicitly declared and accurately graded in `Expected Results` / rubric, and confirm no proposed remedy violates physical hardware capacity limits.
- **G-3.4 (Final External Delivery Readiness):** Verify the entire record is non-redundant, self-consistent, free of typos/broken formatting, and ready to produce reliable external CSAT metrics.

---

## 4. Domain Technical Audit Checklists (All 4 Categories)

- **G-4.1 (TPU Knowledge Q&A Technical Bar):** Verify accurate MXU utilization math, HBM vs. VMEM roofline analysis, SPMD ICI AllGather vs. twisted-torus TP reasoning, SparseCore embedding offload, pod topology limits, float64 downcasting, KV-cache decode vs. prefill, speculative decoding overhead math, host-sync graph breaks, SIMT vs. systolic/VMEM translation, and safe ambiguity handling.
- **G-4.2 (Hardware Profiling & Debugging Technical Bar):** Verify `(8, 128)` / 128 / 256 tiling rules, VMEM vs. SMEM exhaustion distinction, sequential Pallas grid legality, strict MLIR typing (no Triton/GPU memory spaces on TPU), VMEM op fusion, valid `PrefetchScalarGridSpec` (no fabricated `pl.prefetch(True)`), `256×256` block sizing, static bucketing/packing trade-offs, red-herring rejection, and standalone function cleanliness.
- **G-4.3 (GPU-to-PyTorch Conversion Technical Bar & Red Flags):** Verify `torch.library.custom_op` + `FakeTensor` (zero eager fallbacks!), `mark_dynamic`, native `F.scaled_dot_product_attention`, `as_strided`, `unfold`, vectorized reductions, deterministic `scatter_add_` (no `.item()`), `torch._scaled_mm` for FP8 (no HBM-blowing upcast), and `getCurrentCUDAStream` + `recordStream` for C++ library wrappers.
- **G-4.4 (Kernel Optimization Technical Bar):** Verify operation fusion, HBM intermediate reduction, `256`-divisible v6e MXU tiling, weight prepacking/pre-transposing in `# Initialization`, branchless masking, in-place ops, `float32` reduction upcasting, single-pass variance, algebraic causal masking, native broadcasting, XLA-friendly control flow, activation checkpointing, and static padding.
