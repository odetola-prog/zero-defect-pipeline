# CSAT3000 Repo Scout Report — Round 1

## 1. Repositories & Live Targets Inspected via `gh api`

All six prioritized repositories from `profiles/csat-authoring/NOMINATED_REPOS.md` were queried live via authenticated `gh api` / `gh pr` / `gh issue` on `2026-12-21`:

| Repo | Live Artifacts Inspected | Candidate Summary & Verdict |
| :--- | :--- | :--- |
| **`sgl-project/sglang-torchtpu`** | PR `#2919` (`05e5d14141f28d1dba55f36b7cff3e1fb7cdd999`, merged `2026-12-21T22:04:39Z`), PR `#2885`, parent commit `5953ed03125ea5b568ac024a5a277464363f218b`, `sglang_tpu/multimodal_gen/tpu_splash_attn.py#L165-L281`, `#L449-L476`, `test/registered/tpu/unit/test_diffusion_tpu_splash_attn.py#L936-L999` | **SELECTED (Round 1 Winner):** TPU7x dual-MXU even vs. odd `(block_q // 256)` lockstep slowdown (`3.8%–15.5%` bit-exact) in Pallas online-softmax attention. Extreme stumping power, 100% deducible from first principles + benchmark data, permanent hardware microarchitecture behavior (not a fixed bug), and 100% pure-Python executable `repro.py` verification! |
| **`jax-ml/jax`** | Open issues `#43625` (mixed TC+SC `pl.kernel` forcing `Tiling.COMPACT` `T(8,128)(4,1)` on TC-only FP8 HBM inputs), `#43431` (`jit(grad)` of `jnp.max` silently zero on `bf16` TPU v6e), `#43433` (`has_side_effects=True` dropped in nested `jit`), `#43072` (TPU v7x `int16` comparison AND), plus HEAD `f8a234aec66f5a0e65ebab822a4753cce6afd217` (`jax/_src/tpu_info.py#L476-L502`, `jax/_src/pallas/mosaic/pallas_call_registration.py#L218-L234`, `#L788-L795`, `jax/_src/tpu_custom_call.py#L175-L192`) | **Strong Backup (#1) + Hardware Grounding Source:** `jax/_src/tpu_info.py#L476-L502` provides canonical TPU7x hardware ground truth (`64 MiB` VMEM, `num_mxus=2`, `mxu_column_size=256`, `generation=7`). Issue `#43625` is retained as a top Round 2 backup if hardening is ever needed. |
| **`openxla/tokamax`** | HEAD `8e5d3c249982795f5aecb1f4bbfa086d4fd1cdb5`, open issues `#2373` (Ring Attention merging base-2 splash statistics with natural `exp`/`log` when `use_base2_exp=True`), `#2050` (backward `emit_pipeline` marking stateful batch axis `PARALLEL`), `#839` (TPU7x FP8 blockwise quantization `block_size=128` MXU pipeline starvation + VMEM OOM), PR `#2391`, commit `b9953c1a5bc75151173269456ff56e950d8350b0` | **Strong Backup (#2):** Issue `#2373` (`ring_attention_kernel.py#L150-L179`) has an exact `2^(1 - ln 2) - 1 = 23.7%` analytical gradient bug with `use_base2_exp=True`, retained as Round 2 backup. |
| **`AI-Hypercomputer/maxtext`** | Open issue `#7071` (`Sparse MoE gives wrong output and gradients with ici_tensor_sequence_parallelism > 1`, pinned to `7e270b21d51e2980aad8a62992e260b1f96269a2`) | **Strong Backup (#3):** Genuine unfixed sharding bug where token chunk `c` only sees expert hidden quarter `c` under `tensor_sequence` + `sparse_matmul=True`. |
| **`vllm-project/tpu-inference`** | Open issue `#3857` (native JAX linear RoPE scaling), PR `#4135` (SparseCore-orchestrated fused EP MoE linked from `jax#43625`), recent commits (`04de83f430`) | Cross-referenced with `jax#43625` for TPU7x FP8 MoE retiling copy overhead (`+589.5 us` on EP8 / `+1,171.8 us` on EP4). |
| **`AI-Hypercomputer/accelerator-agents`** | Merged PR `#154` (`a41b24d7fb605c4f6e05a618c722f4b1315fadf0`: fixes for JaxBench `11p_Megablox_GMM`, `6p_Paged_Attention`, `7p_Ragged_Paged_Attention`) | Already fixed in latest commit (`G-0.3` avoids already-fixed bugs unless framed as general kernel debugging). |

---

## 2. Why This Vulnerability Stumps Zero-Tool Frontier Models

1. **Violates entrenched textbook TPU intuition:** Frontier models strongly prioritize two textbook heuristics: (a) on a 2-MXU core (`256×256` MXUs), an **even** multiple of `256` (i.e., a multiple of `512`) balances both MXUs evenly; and (b) exact sequence divisibility (`4096 | 16384`, 0 wasted rows) beats non-divisible tiles (`3328` or `5888`). On **TPU7x** running fused online-softmax attention (`QK^T` `[block_kv, block_q]` on MXUs → `max`/`exp2`/`sum` on VPU → `PV` on MXUs), the exact opposite is true: **even** `(block_q // 256)` splits execute paired `QK^T` N-tiles in lockstep across both MXUs, bursting `max`/`exp2` VPU work into the same cycles and serializing vector-register (`vreg`) reuse, causing a `3.8%–15.5%` stall compared to **odd** `(block_q // 256)` splits that stagger the two MXUs and keep VPU softmax pipelined.
2. **Double Shape B false-premise traps with airtight mathematical refutations:**
   - **Trap 1 (VMEM Spilling):** The teammate points to `S = 16384` (where smaller `3328` beats `4096`) and claims `block_q = 4096` spills out of TPU7x's `64 MiB` VMEM, proposing `VMEM_BUDGET_FRACTION = 0.58` (capping `vmem_max = 3840`). Exact math proves `score_tile_bytes(4096, 2048) = 40,108,032 B` (`38.25 MiB`; `40.25 MiB` even adding the unmodeled `2x` `bf16` output buffer) out of `64 MiB`, and strictly *larger* odd tiles (`4352`, `4864`, `5888` up to `56.98 MiB` total) beat `4096` and `4608` by `12.8%–15.5%`.
   - **Trap 2 (Power-of-Two VMEM Bank Conflicts):** The teammate notes `2048` and `4096` are powers of two and wants to filter powers of two out. At `S = 13640`, `4608` (`18×256`, **not** a power of two) still loses by `13.63%` to `4864` (`19×256`, same 3 grid cells, `+5.56%` more padded rows), and applying the teammate's `0.58` + skip-power-of-two patch at `S = 13640` still picks `3584` (`14×256`, still even, 4 cells instead of 3!).
3. **Subtle fix requirement (soft cost penalty vs. hard filter):** At `S = 4096`, odd `1792` (`7×256`, 3 cells = `5376` padded rows, `0.188 ms`) is *slower* than even `2048` (`0.165 ms`), whereas odd `2304` (`9×256`, 2 cells = `4608` rows, `0.158 ms`) wins; and on short sequences like `(880, 3520)`, even `512` still wins. Models that simply hard-filter even candidates instead of adding a soft multiplicative penalty (`work *= 1.0 + mxu_lockstep_penalty`) fail the short-sequence / extra-cell requirement.
4. **Zero accidental leakage:** The prompt never mentions "even", "odd", "512", "lockstep", "stagger", `sglang`, or PR `#2919`, while supplying 100% of the hardware specs, kernel dataflow, VMEM model, autotuner code, and 5-shape TPU7x sweep required to deduce the exact mechanism cleanly.

---

## 3. Verified Pinned Source URLs & Exact Line Anchors

- `https://github.com/sgl-project/sglang-torchtpu/pull/2919` — PR `#2919`, merged `2026-12-21T22:04:39Z`, merge commit `05e5d14141f28d1dba55f36b7cff3e1fb7cdd999`.
- `https://github.com/sgl-project/sglang-torchtpu/blob/5953ed03125ea5b568ac024a5a277464363f218b/sglang_tpu/multimodal_gen/tpu_splash_attn.py#L169-L250` — Pre-fix `_VMEM_BUDGET_FRACTION`, `_score_tile_bytes`, and `_autotune_block_sizes`.
- `https://github.com/sgl-project/sglang-torchtpu/blob/05e5d14141f28d1dba55f36b7cff3e1fb7cdd999/sglang_tpu/multimodal_gen/tpu_splash_attn.py#L165-L281` — Post-fix `_MXU_LOCKSTEP_PENALTY = {7: 0.185}`, `_score_tile_bytes`, and `_autotune_block_sizes`.
- `https://github.com/sgl-project/sglang-torchtpu/blob/05e5d14141f28d1dba55f36b7cff3e1fb7cdd999/sglang_tpu/multimodal_gen/tpu_splash_attn.py#L449-L476` — Online-softmax Pallas compute body `update()`.
- `https://github.com/sgl-project/sglang-torchtpu/blob/05e5d14141f28d1dba55f36b7cff3e1fb7cdd999/test/registered/tpu/unit/test_diffusion_tpu_splash_attn.py#L936-L999` — Unit tests `test_autotune_mxu_lockstep_prefers_odd_block_q` and `test_flash_call_resolves_mxu_penalty_from_generation`.
- `https://github.com/jax-ml/jax/blob/f8a234aec66f5a0e65ebab822a4753cce6afd217/jax/_src/tpu_info.py#L476-L502` — Canonical JAX `TpuInfo` specs for `ChipVersion.TPU_7X` (`generation=7`, `num_mxus=2`, `mxu_column_size=256`, `vmem_capacity_bytes=64 * 1024 * 1024`).

---

## 4. Verification Summary

- Verified `repro.py` compiles cleanly via `PYTHONPYCACHEPREFIX=runs/csat-authoring/CSAT3000/scout/round_01/pycache python3 -m py_compile runs/csat-authoring/CSAT3000/scout/round_01/repro.py` (exit code `0`).
- Executed `python3 runs/csat-authoring/CSAT3000/scout/round_01/repro.py`: **5/5 unit tests passed in 0.001s** (`exit code 0`), confirming:
  1. Exact VMEM byte budgets (`64 MiB = 67,108,864 B`, 93% budget `= 62,411,243 B`, `block_q=4096` modeled `= 40,108,032 B` / `38.25 MiB`, total with `2x bf16` output `= 42,205,184 B` / `40.25 MiB`, and all tiles up to `5888` fitting inside `64 MiB`),
  2. Exact refutation of power-of-two (`4608 = 18×256` at `S=13640`) and grid-padding (`4864` has `+5.56%` more padded rows in the same 3 cells; `3328` and `5888` pad `256` and `1280` extra rows vs `0` for `4096` at `S=16384`),
  3. Exact `(block_q // 256) % 2` parity invariant across all 5 measured TPU7x benchmark shapes,
  4. Exact failure of the teammate's `VMEM_BUDGET_FRACTION=0.58` + skip-power-of-two workaround (`vmem_max=3840`, picks even `3584` at `S=13640`, blocks `4352` at `S=8191` and `4864` at `S=32760`),
  5. Exact match between baseline (`penalty=0.0`) and fixed (`penalty=0.185`, `mxus_per_core=2`) autotuner picks across all 5 benchmark shapes plus short-sequence `(880, 3520) -> (512, 2048, 2048)` protection.
