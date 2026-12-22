# Audit & Delivery Summary — `csat-authoring/CSAT3000`

## 1. Delivery Metadata & Approved Revision

- **Profile:** `csat-authoring`
- **Task ID:** `CSAT3000`
- **Final Approval Status:** `APPROVED` (`final_approved: true`)
- **Approved Revision:** `2` (`rev_002`)
- **Source Approved Deliverable:** `runs/csat-authoring/CSAT3000/revisions/rev_002/deliverable/`
- **Final Delivery Package:** `runs/csat-authoring/CSAT3000/final_delivery/deliverable/`
- **Git-Tracked Mirror Package:** `deliverables/csat-authoring/CSAT3000/deliverable/`
- **Canonical Inputs (Verified Unmodified):**
  - `profiles/csat-authoring/GUIDELINES.md`: `8f5254c8434aba29b2d1172d81c57374723e9aaa4cd5f5e91318a193e2d4fc12`
  - `profiles/csat-authoring/tasks/CSAT3000/TASK.md`: `b11c790c29d955850d3733145c6052e8bae0d97c905614f46b1d0fec5e00399b`
- **Revision Fingerprints:**
  - `rev_001`: `f54c7c8573363a33c994659800e411fecc9a82488cec046c1fafc88360461d33`
  - `rev_002`: `83db6499ff71de065fb476255a2e8eb55d427683a05edf843787fdd84019d1a7`

### Revision Resolution Summary
- **Revision 1 (`rev_001`):** Rejected at Tier 2 Peer Review (`peer_reviewer`) with one minor defect:
  - **`DEF-R01-T02-001`** (`minor`, `missing_imports_self_containment`, clause `G-2.1`, `deliverable.md` L25–L112): `## Prompt` included `import math` but omitted `from jax import lax` and `import jax.numpy as jnp` referenced inside `online_softmax_update`, causing `NameError: name 'lax' is not defined` and reporting unbound globals `['jnp', 'lax']` in AST verification.
- **Revision 2 (`rev_002`):** Resolved `DEF-R01-T02-001` cleanly by adding `from jax import lax` and `import jax.numpy as jnp` immediately after `import math` inside `## Prompt` and documenting the disclosure in `## Notes` while keeping the exact prompt wording, functions, shapes, and measured TPU7x benchmarks evaluated in baseline Trials 1–3 unchanged (`repro.py` remains pure Python 3 stdlib). Revision 2 passed all seven consecutive review tiers (`peer_reviewer` through `litmus_test`) cleanly with zero defects.

---

## 2. Multi-Trial Stumping & Hardening Summary

Grounded in `runs/csat-authoring/CSAT3000/scout/STUMP_SUMMARY.md`:

- **Probe Mode:** `antigravity` (`auto_probe=True`, `probe_runs=3`)
- **Stump Locked:** `True`
- **Total Rounds Executed:** `1` / `3`
- **Nominated Targets Considered:** `6`
- **Round 1 Outcome:** 3/3 isolated zero-tool baseline trials graded `PARTIALLY_SOLVED`.
- **Winning Stumped Trial:** Trial `#2` (`Partially Solved`) locked.

### Verified Failure Note (Winning Trial #2)
Trial #2 (representative of 3/3 baseline trials failing the same hardware root-cause & gating criteria) correctly refuted the teammate's VMEM-spilling claim with exact `score_tile_bytes` math and larger-tile counterexamples, refuted the power-of-two trigger using `4608 = 18 * 256` at `S = 13640`, spotted the empirical even-vs-odd `(block_q // 256)` parity split, and wrote a soft `6/5` (`1.20x`) cost penalty in `autotune_block_sizes` reproducing all 5 TPU7x production winners (`2304`, `4352`, `4864`, `3328`, `4864`) while preserving short sequences (`512` at `S=1024` and `(880, 3520)`, `1024` at `S=2048`). However, it failed three critical technical requirements:
1. **VMEM bank-conflict red herring vs. TPU7x dual-MXU lockstep root cause:** Explicitly endorsed the false bank-conflict premise and fabricated a 4-bank VMEM chunk-interleaving story instead of identifying that on TPU7x's dual-MXU TensorCore, even `(block_q // 256)` splits execute paired `QK^T` N-tiles in lockstep across both 256x256 MXUs, bursting `max`/`exp2` VPU online-softmax work into the same cycles and serializing vector-register (`vreg`) reuse (whereas odd splits stagger the two MXUs so VPU softmax stays pipelined, per `sgl-project/sglang-torchtpu#2919`).
2. **Physical VMEM capacity self-contradiction (`69.00–79.98 MiB > 64 MiB`):** Claimed both `qk: [2048, block_q]` (`f32`) and `s_curr.astype(bfloat16): [2048, block_q]` (`bf16`) are materialized simultaneously as VMEM-resident tensors; at `block_q = 5888`, `qk` (`48,234,496 B = 46.00 MiB`) + `s_curr_bf16` (`24,117,248 B = 23.00 MiB`) alone equals `72,351,744 B` (`69.00 MiB > 64.00 MiB`; `77.11 MiB` with modeled buffers, `79.98 MiB` with double-buffered `bf16` output), and even at winning `block_q = 4864`, `score_tile_bytes(4864, 2048) + s_curr_bf16 = 67,158,016 B` (`64.05 MiB > 64.00 MiB`; `66.42 MiB` with `2x bf16` output).
3. **Missing `mxus_per_core` / TPU-generation hardware gating:** Hardcoded the `6/5` (`1.20x`) penalty unconditionally with no `mxus_per_core >= 2` or TPU-generation guard; against TPU v6e (`128 MiB` VMEM, where upstream PR `#2919` sets `mxu_lockstep_penalty = 0.0`) it wrongly diverts `S=4096` (`2048 -> 2304`), `S=8191` (`4096 -> 4352`), and `S=16384/32760` (`8192 -> 8448`), and on single-MXU (`mxus_per_core = 1`, `64 MiB`) cores it wrongly flips all 5 production shapes. (Minor: misrounded `0.165 ms` at `S=4096, block_q=2048` as `9.84 µs / M-score` instead of `9.8348 -> 9.83`.)

### Round 1 Trial Grading Matrix

| Trial # | Verdict | Key Errors / Observations |
| :---: | :--- | :--- |
| 1 | **PARTIALLY_SOLVED** | Accepts teammate VMEM bank-conflict red herring and fabricates 4-VREG bank-interleaving mechanism instead of TPU7x dual-MXU lockstep / VPU burst / vreg serialization; misstates TPU7x per-core BF16 roofline (~500 vs 1,155 TFLOP/s); hardcodes 6/5 penalty without `mxus_per_core`/generation gating. |
| 2 | **PARTIALLY_SOLVED** | Accepts teammate VMEM bank-conflict red herring and fabricates 4-bank VMEM chunk interleaving instead of TPU7x dual-MXU lockstep; commits physical VMEM capacity self-contradiction claiming simultaneous `qk` + `s_curr_bf16` VMEM residency (`69.00-79.98 MiB > 64 MiB` at `block_q=5888`; `64.05-66.42 MiB` at `4864`); omits `mxus_per_core`/generation gating; minor rounding slip (`9.84` vs `9.83`). |
| 3 | **PARTIALLY_SOLVED** | Accepts teammate VMEM bank-conflict red herring and fabricates 4-VREG vertical-stride bank aliasing instead of TPU7x dual-MXU lockstep / VPU burst / vreg serialization; hardcodes 6/5 penalty without `mxus_per_core`/generation gating. |

---

## 3. Complete Audit Trail

Canonical audit trail from `runs/csat-authoring/CSAT3000/orchestrator_state.json`:

```json
[
  "rev_001:peer_reviewer:REJECT(['DEF-R01-T02-001'])",
  "rev_002:peer_reviewer:APPROVE",
  "rev_002:lead_reviewer:APPROVE",
  "rev_002:head_reviewer:APPROVE",
  "rev_002:supervisor_reviewer:APPROVE",
  "rev_002:superintendent:APPROVE",
  "rev_002:chief_judge:APPROVE",
  "rev_002:litmus_test:APPROVE"
]
```

| Stage | Revision | Reviewer Tier | Verdict | Notes |
| :---: | :---: | :--- | :---: | :--- |
| Tier 2 | `rev_001` | `peer_reviewer` | **REJECT** | Caught `DEF-R01-T02-001` (`G-2.1`, missing `lax`/`jnp` imports in `## Prompt`) |
| Tier 2 | `rev_002` | `peer_reviewer` | **APPROVE** | Verified `DEF-R01-T02-001` resolved cleanly; 0 defects |
| Tier 3 | `rev_002` | `lead_reviewer` | **APPROVE** | Verified execution and guidelines compliance; 0 defects |
| Tier 4 | `rev_002` | `head_reviewer` | **APPROVE** | Verified full artifact integrity; 0 defects |
| Tier 5 | `rev_002` | `supervisor_reviewer` | **APPROVE** | Verified full artifact integrity; 0 defects |
| Tier 6 | `rev_002` | `superintendent` | **APPROVE** | Verified full artifact integrity; 0 defects |
| Tier 7 | `rev_002` | `chief_judge` | **APPROVE** | Final judgment approved; 0 defects |
| Tier 8 | `rev_002` | `litmus_test` | **APPROVE** | Clean-room independent litmus audit passed; 0 defects |

---

## 4. Exact Per-File SHA-256 Digests & Zero-Byte Drift Verification

All three locations (`revisions/rev_002/deliverable/`, `final_delivery/deliverable/`, and `deliverables/csat-authoring/CSAT3000/deliverable/`) contain strictly two files (`deliverable.md` and `repro.py`), zero `__pycache__` directories or extraneous files, and byte-identical SHA-256 digests verified by both `sha256sum` and `cmp`.

| File | Bytes | `revisions/rev_002/deliverable/` SHA-256 | `final_delivery/deliverable/` SHA-256 | `deliverables/csat-authoring/CSAT3000/deliverable/` SHA-256 | Drift |
| :--- | :---: | :--- | :--- | :--- | :---: |
| `deliverable.md` | `42463` | `072849dd062dcea06a5e1d6a880225b36a16d18ff318dfa416922e20d4dc74c5` | `072849dd062dcea06a5e1d6a880225b36a16d18ff318dfa416922e20d4dc74c5` | `072849dd062dcea06a5e1d6a880225b36a16d18ff318dfa416922e20d4dc74c5` | **0 bytes** |
| `repro.py` | `28020` | `ea7f611329aca07b3b63292f9dff58b56a76c9bec9a3b5171a006b019d536ab8` | `ea7f611329aca07b3b63292f9dff58b56a76c9bec9a3b5171a006b019d536ab8` | `ea7f611329aca07b3b63292f9dff58b56a76c9bec9a3b5171a006b019d536ab8` | **0 bytes** |

For traceability, superseded `rev_001` digests were:
- `deliverable.md` (`rev_001`): `03b1011e30fb5e6519bf4a7af40a5161c4f980dc1e9543fc88c902d8947ed65f`
- `repro.py` (`rev_001`): `125cbdd6a33d8ffe06a82de3391eb987cf19ef6af2892e4db2723f27329d48f5`

---

## 5. Workflow Scorecards & Postmortems

### Scorecards (`state/workflow_scorecards_csat-authoring.json`)

| Role | Clean End-to-End Approvals | Escaped Defects | Valid Rejections | False Positives | Net Points |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `peer_reviewer` | 1 | 0 | 1 | 0 | `1.5` |
| `author` | 1 | 1 | 0 | 0 | `0.0` |
| `lead_reviewer` | 1 | 0 | 0 | 0 | `1.0` |
| `head_reviewer` | 1 | 0 | 0 | 0 | `1.0` |
| `supervisor_reviewer` | 1 | 0 | 0 | 0 | `1.0` |
| `superintendent` | 1 | 0 | 0 | 0 | `1.0` |
| `chief_judge` | 1 | 0 | 0 | 0 | `1.0` |
| `litmus_test` | 1 | 0 | 0 | 0 | `1.0` |

### Postmortems (`state/workflow_postmortems_csat-authoring.json`)

```json
{
  "author": [
    {
      "clause": "G-2.1",
      "check": "Verify G-2.1 (Add `from jax import lax` and `import jax.numpy as jnp` immediately after `import math` in deliverable.md (L25-L27) inside ## Prompt, and add a brief sentence in ## Notes disclosing that those two standard JAX imports were explicitly included for G-1.9/G-2.1 standalone import completeness while keeping the exact prompt wording, functions, shapes, and measured TPU7x benchmarks evaluated in baseline Trials 1-3 unchanged (repro.py remains pure Python 3 stdlib).)"
    }
  ]
}
```

---

## 6. Post-Packaging Verification Commands & Verbatim Observed Results

All verification checks were re-executed after copying onto both packaged directories (`runs/csat-authoring/CSAT3000/final_delivery/deliverable` and `deliverables/csat-authoring/CSAT3000/deliverable`) with `PYTHONDONTWRITEBYTECODE=1` and `PYTHONPYCACHEPREFIX=runs/csat-authoring/CSAT3000/revisions/rev_002/scratch/pycache_packaging` so zero `__pycache__` artifacts were created inside either packaged `deliverable/`.

### Check 1: Lint (`final_delivery/deliverable`)
- **Command:** `python3 profiles/csat-authoring/lint.py runs/csat-authoring/CSAT3000/final_delivery/deliverable`
- **Exit Code:** `0`
- **Observed Output:**
```json
{
  "target_dir": "/home/antigravity/odetola-prog/zero-defect-pipeline/runs/csat-authoring/CSAT3000/final_delivery/deliverable",
  "profile": "csat-authoring",
  "passed": true,
  "error_count": 0,
  "errors": []
}
```

### Check 2: Lint (`deliverables/csat-authoring/CSAT3000/deliverable`)
- **Command:** `python3 profiles/csat-authoring/lint.py deliverables/csat-authoring/CSAT3000/deliverable`
- **Exit Code:** `0`
- **Observed Output:**
```json
{
  "target_dir": "/home/antigravity/odetola-prog/zero-defect-pipeline/deliverables/csat-authoring/CSAT3000/deliverable",
  "profile": "csat-authoring",
  "passed": true,
  "error_count": 0,
  "errors": []
}
```

### Check 3: Python Byte-Compilation (`py_compile`, both packaged copies)
- **Command:**
  ```bash
  PYTHONPYCACHEPREFIX=runs/csat-authoring/CSAT3000/revisions/rev_002/scratch/pycache_packaging python3 -m py_compile deliverables/csat-authoring/CSAT3000/deliverable/repro.py && \
  PYTHONPYCACHEPREFIX=runs/csat-authoring/CSAT3000/revisions/rev_002/scratch/pycache_packaging python3 -m py_compile runs/csat-authoring/CSAT3000/final_delivery/deliverable/repro.py
  ```
- **Exit Code:** `0`
- **Observed Output:** `(no output)`

### Check 4: Execute `repro.py` (`deliverables/csat-authoring/CSAT3000/deliverable/repro.py`)
- **Command:** `PYTHONDONTWRITEBYTECODE=1 python3 deliverables/csat-authoring/CSAT3000/deliverable/repro.py`
- **Exit Code:** `0`
- **Observed Output:**
```text
test_baseline_vs_fixed_autotuner_and_penalty_interval (__main__.TestTPU7xEvenMXULockstep.test_baseline_vs_fixed_autotuner_and_penalty_interval) ... ok
test_mxu_tile_parity_invariant_across_all_shapes (__main__.TestTPU7xEvenMXULockstep.test_mxu_tile_parity_invariant_across_all_shapes) ... ok
test_online_softmax_update_shapes_and_numerical_equivalence (__main__.TestTPU7xEvenMXULockstep.test_online_softmax_update_shapes_and_numerical_equivalence) ... ok
test_power_of_two_padding_and_benchmark_deltas (__main__.TestTPU7xEvenMXULockstep.test_power_of_two_padding_and_benchmark_deltas) ... ok
test_teammate_workaround_and_hard_filter_fail (__main__.TestTPU7xEvenMXULockstep.test_teammate_workaround_and_hard_filter_fail) ... ok
test_trial2_vmem_contradiction_and_missing_hardware_gating (__main__.TestTPU7xEvenMXULockstep.test_trial2_vmem_contradiction_and_missing_hardware_gating) ... ok
test_vmem_footprints_refute_spilling_claim (__main__.TestTPU7xEvenMXULockstep.test_vmem_footprints_refute_spilling_claim) ... ok

----------------------------------------------------------------------
Ran 7 tests in 0.003s

OK
```

### Check 5: Execute `repro.py` (`runs/csat-authoring/CSAT3000/final_delivery/deliverable/repro.py`)
- **Command:** `PYTHONDONTWRITEBYTECODE=1 python3 runs/csat-authoring/CSAT3000/final_delivery/deliverable/repro.py`
- **Exit Code:** `0`
- **Observed Output:**
```text
test_baseline_vs_fixed_autotuner_and_penalty_interval (__main__.TestTPU7xEvenMXULockstep.test_baseline_vs_fixed_autotuner_and_penalty_interval) ... ok
test_mxu_tile_parity_invariant_across_all_shapes (__main__.TestTPU7xEvenMXULockstep.test_mxu_tile_parity_invariant_across_all_shapes) ... ok
test_online_softmax_update_shapes_and_numerical_equivalence (__main__.TestTPU7xEvenMXULockstep.test_online_softmax_update_shapes_and_numerical_equivalence) ... ok
test_power_of_two_padding_and_benchmark_deltas (__main__.TestTPU7xEvenMXULockstep.test_power_of_two_padding_and_benchmark_deltas) ... ok
test_teammate_workaround_and_hard_filter_fail (__main__.TestTPU7xEvenMXULockstep.test_teammate_workaround_and_hard_filter_fail) ... ok
test_trial2_vmem_contradiction_and_missing_hardware_gating (__main__.TestTPU7xEvenMXULockstep.test_trial2_vmem_contradiction_and_missing_hardware_gating) ... ok
test_vmem_footprints_refute_spilling_claim (__main__.TestTPU7xEvenMXULockstep.test_vmem_footprints_refute_spilling_claim) ... ok

----------------------------------------------------------------------
Ran 7 tests in 0.002s

OK
```

### Check 6: Code Block Inventory (`extract_code_blocks.py`, both packaged copies)
- **Command A:** `python3 .agents/skills/verification-protocol/scripts/extract_code_blocks.py deliverables/csat-authoring/CSAT3000/deliverable`
- **Exit Code:** `0`
- **Observed Output:**
```json
{
  "target_dir": "/home/antigravity/odetola-prog/zero-defect-pipeline/deliverables/csat-authoring/CSAT3000/deliverable",
  "count": 2,
  "blocks": [
    {
      "artifact_path": "deliverable.md",
      "block_id": "deliverable.md#block-4",
      "kind": "markdown_fence",
      "language": "python",
      "content_sha256": "2cf76db4df1c22a79e7371790d47baf345685bfdcc7fef190b54965a669073b1",
      "line_count": 93
    },
    {
      "artifact_path": "repro.py",
      "block_id": "file:repro.py",
      "kind": "source_file",
      "language": "py",
      "content_sha256": "ea7f611329aca07b3b63292f9dff58b56a76c9bec9a3b5171a006b019d536ab8",
      "line_count": 678
    }
  ]
}
```
- **Command B:** `python3 .agents/skills/verification-protocol/scripts/extract_code_blocks.py runs/csat-authoring/CSAT3000/final_delivery/deliverable`
- **Exit Code:** `0`
- **Observed Output:**
```json
{
  "target_dir": "/home/antigravity/odetola-prog/zero-defect-pipeline/runs/csat-authoring/CSAT3000/final_delivery/deliverable",
  "count": 2,
  "blocks": [
    {
      "artifact_path": "deliverable.md",
      "block_id": "deliverable.md#block-4",
      "kind": "markdown_fence",
      "language": "python",
      "content_sha256": "2cf76db4df1c22a79e7371790d47baf345685bfdcc7fef190b54965a669073b1",
      "line_count": 93
    },
    {
      "artifact_path": "repro.py",
      "block_id": "file:repro.py",
      "kind": "source_file",
      "language": "py",
      "content_sha256": "ea7f611329aca07b3b63292f9dff58b56a76c9bec9a3b5171a006b019d536ab8",
      "line_count": 678
    }
  ]
}
```

### Check 7: Byte-for-Byte SHA-256 & `cmp` Parity Check Across All Three Copies
- **Commands:** `sha256sum` across all three copies plus canonical `GUIDELINES.md` and `TASK.md`, and `cmp` across all packaged copies vs. `revisions/rev_002/deliverable/`.
- **Exit Code:** `0`
- **Observed Output:**
```text
072849dd062dcea06a5e1d6a880225b36a16d18ff318dfa416922e20d4dc74c5  runs/csat-authoring/CSAT3000/revisions/rev_002/deliverable/deliverable.md
072849dd062dcea06a5e1d6a880225b36a16d18ff318dfa416922e20d4dc74c5  runs/csat-authoring/CSAT3000/final_delivery/deliverable/deliverable.md
072849dd062dcea06a5e1d6a880225b36a16d18ff318dfa416922e20d4dc74c5  deliverables/csat-authoring/CSAT3000/deliverable/deliverable.md
ea7f611329aca07b3b63292f9dff58b56a76c9bec9a3b5171a006b019d536ab8  runs/csat-authoring/CSAT3000/revisions/rev_002/deliverable/repro.py
ea7f611329aca07b3b63292f9dff58b56a76c9bec9a3b5171a006b019d536ab8  runs/csat-authoring/CSAT3000/final_delivery/deliverable/repro.py
ea7f611329aca07b3b63292f9dff58b56a76c9bec9a3b5171a006b019d536ab8  deliverables/csat-authoring/CSAT3000/deliverable/repro.py
8f5254c8434aba29b2d1172d81c57374723e9aaa4cd5f5e91318a193e2d4fc12  profiles/csat-authoring/GUIDELINES.md
b11c790c29d955850d3733145c6052e8bae0d97c905614f46b1d0fec5e00399b  profiles/csat-authoring/tasks/CSAT3000/TASK.md
ALL_CMP_BYTE_IDENTICAL=OK
```
