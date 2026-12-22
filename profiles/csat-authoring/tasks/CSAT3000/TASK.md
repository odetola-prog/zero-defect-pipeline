# Task Specification — CSAT3000 (CSAT Prompt Authoring)

## 1. Task Metadata
- **UID:** `CSAT3000`
- **Owner LDAP:** `<your-ldap>`
- **Category:** `Hardware profiling and debugging`
- **Subcategory:** `Performance-Driven: Block Sizing & Pipelining`
- **Difficulty:** `Hard`
- **Has code:** `Yes`
- **Answer Shape:** `B (Challenge and correct)`
- **Target Hardware:** `TPU7x (v7x)`
- **Target Software / Repo:** `JAX 0.12.x, Pallas Mosaic TPU, sgl-project/sglang-torchtpu@05e5d14141f28d1dba55f36b7cff3e1fb7cdd999 (parent 5953ed03125ea5b568ac024a5a277464363f218b)`

## 2. Source Material / Bug / Repo Context to Turn Into a CSAT Prompt
- **Upstream Source URLs (pinned commit/PR + exact `#L...` anchors):**
  - `https://github.com/sgl-project/sglang-torchtpu/pull/2919` (Merged PR #2919: `[Perf] [TPU] diffusion/splash_attn: Penalize even MXU block_q splits on TPU7x`, merged `2026-12-21T22:04:39Z`, merge commit `05e5d14141f28d1dba55f36b7cff3e1fb7cdd999`)
  - `https://github.com/sgl-project/sglang-torchtpu/blob/5953ed03125ea5b568ac024a5a277464363f218b/sglang_tpu/multimodal_gen/tpu_splash_attn.py#L169-L250` (Pre-fix `_VMEM_BUDGET_FRACTION`, `_score_tile_bytes`, and `_autotune_block_sizes`)
  - `https://github.com/sgl-project/sglang-torchtpu/blob/05e5d14141f28d1dba55f36b7cff3e1fb7cdd999/sglang_tpu/multimodal_gen/tpu_splash_attn.py#L165-L281` (Post-fix `_MXU_LOCKSTEP_PENALTY`, `_score_tile_bytes`, and `_autotune_block_sizes` with even-MXU lockstep penalty)
  - `https://github.com/sgl-project/sglang-torchtpu/blob/05e5d14141f28d1dba55f36b7cff3e1fb7cdd999/sglang_tpu/multimodal_gen/tpu_splash_attn.py#L449-L476` (Inner online-softmax Pallas compute body `update()` showing `qk = lax.dot_general(k_chunk, q_tile, NT_DIM_NUMBERS, ...)` followed by VPU `max`/`exp2`/`sum` and `pv`)
  - `https://github.com/sgl-project/sglang-torchtpu/blob/05e5d14141f28d1dba55f36b7cff3e1fb7cdd999/test/registered/tpu/unit/test_diffusion_tpu_splash_attn.py#L936-L999` (Unit tests `test_autotune_mxu_lockstep_prefers_odd_block_q` and `test_flash_call_resolves_mxu_penalty_from_generation`)
  - `https://github.com/jax-ml/jax/blob/f8a234aec66f5a0e65ebab822a4753cce6afd217/jax/_src/tpu_info.py#L476-L502` (Official JAX `TpuInfo` specs for `ChipVersion.TPU_7X`: `generation=7`, `mxu_column_size=256`, `num_mxus=2`, `vmem_capacity_bytes=64 * 1024 * 1024`)

- **Observed Vulnerability / Bug / Performance Issue:**
```text
On TPU7x (v7x, 2x 256x256 MXUs per TensorCore, 64 MiB VMEM per core), the Pallas online-softmax attention kernel computes `qk = lax.dot_general(k_chunk, q_tile, NT_DIM_NUMBERS, preferred_element_type=jnp.float32)` with output shape `[block_kv_compute, block_q]` (so `block_q` is the N-dimension tiled in 256-wide MXU chunks), followed immediately by VPU `max`/`exp2`/`sum` and `pv = lax.dot_general(v_chunk, s_curr.astype(jnp.bfloat16), ...)`.

When `_autotune_block_sizes` scores candidate `block_q` values purely by padded grid-cell area and per-cell overhead, it selects even `(block_q // 256)` values across major DiT shapes (`2048=8x256` at S=4096, `4096=16x256` at S=8191/16384/32760, `4608=18x256` at S=13640). On TPU7x's dual-MXU core, even QK N-tile splits execute paired N-tiles in lockstep across both MXUs, bursting `max`/`exp2` work into the VPU simultaneously and serializing vector-register (vreg) reuse across tiles. Odd `(block_q // 256)` splits (`2304=9x256`, `3328=13x256`, `3840=15x256`, `4352=17x256`, `4864=19x256`, `5888=23x256`) stagger the two MXUs so VPU softmax stays pipelined, delivering 3.77%–15.54% bit-exact speedups even when the odd block uses strictly more padded rows or more grid cells.

Measured TPU7x benchmarks (H=7, D=128, bf16, block_kv=block_kv_compute=2048, 100% bit-exact):
- S=4096:  2048 (0.165 ms) -> 2304 (0.158 ms, -3.77%); alt 1792 (0.188 ms)
- S=8191:  4096 (0.615 ms) -> 4352 (0.536 ms, -12.77%); alt 2816 (0.543 ms)
- S=13640: 4608 (1.682 ms) -> 4864 (1.453 ms, -13.63%); alt 3840 (1.576 ms)
- S=16384: 4096 (2.345 ms) -> 3328 (2.036 ms, -13.17%); alt 5888 (2.043 ms)
- S=32760: 4096 (9.353 ms) -> 4864 (7.900 ms, -15.54%); alt 3840 (8.255 ms)
```

## 2A. Verbatim Raw Plain-Text Prompt
```text
I am tuning a non-causal Pallas Mosaic TPU online-softmax attention kernel on a single TPU7x TensorCore (64 MiB VMEM, two 256x256 MXUs per core, JAX 0.12.x) for bf16 DiT workloads (H=7, D=128, bfloat16 Q/K/V/O, float32 score tile and accumulators, block_kv=block_kv_compute=2048).

Here is the standalone tile-sizing heuristic and the inner Pallas update step that runs over each KV chunk:

import math

V7X_VMEM_CAPACITY_BYTES = 64 * 1024 * 1024
VMEM_BUDGET_FRACTION = 0.93
NT_DIM_NUMBERS = (((1,), (1,)), ((), ()))
SV_DIM_NUMBERS = (((0,), (0,)), ((), ()))


def round_down(x: int, multiple: int) -> int:
    return (x // multiple) * multiple


def score_tile_bytes(
    block_q: int,
    block_kv_compute: int,
    head_dim: int = 128,
    block_kv: int = 2048,
    bytes_per_element: int = 2,
    carry_bytes_per_q_row: int = 0,
) -> int:
    score_f32 = block_kv_compute * block_q * 4
    qkv_2x = 2 * (block_q + 2 * block_kv) * head_dim * bytes_per_element
    output_f32 = block_q * head_dim * 4
    max_sum_scratch = 2 * 8 * block_q * 4
    carry = carry_bytes_per_q_row * block_q
    return score_f32 + qkv_2x + output_f32 + max_sum_scratch + carry


def autotune_block_sizes(
    q_seq: int,
    kv_seq: int,
    head_dim: int = 128,
    vmem_capacity_bytes: int = V7X_VMEM_CAPACITY_BYTES,
    carry_bytes_per_q_row: int = 0,
) -> tuple[int, int, int]:
    mxu_dim = 256
    safe_kv_block = 2048
    vmem_budget = int(vmem_capacity_bytes * VMEM_BUDGET_FRACTION)
    max_block_q = 9472
    if q_seq < mxu_dim or kv_seq < mxu_dim:
        return 256, 256, 256
    block_kv = round_down(min(safe_kv_block, kv_seq), mxu_dim)
    block_kv_compute = block_kv
    vmem_max = mxu_dim
    bq = mxu_dim
    while bq <= min(q_seq, max_block_q):
        tile_bytes = score_tile_bytes(
            bq, block_kv_compute, head_dim, block_kv, 2, carry_bytes_per_q_row
        )
        if tile_bytes <= vmem_budget:
            vmem_max = bq
            bq += mxu_dim
        else:
            break
    candidates = [
        c for c in range(mxu_dim, vmem_max + 1, mxu_dim) if math.ceil(q_seq / c) >= 2
    ]
    if not candidates:
        candidates = [min(vmem_max, round_down(q_seq, mxu_dim))]
    cell_overhead = mxu_dim * safe_kv_block

    def cost(cand_bq: int) -> tuple[int, int]:
        cells = math.ceil(q_seq / cand_bq) * math.ceil(kv_seq / block_kv)
        return (cells * (cand_bq * block_kv + cell_overhead), -cand_bq)

    best_bq = min(candidates, key=cost)
    return best_bq, block_kv, block_kv_compute


def online_softmax_update(q_tile, k_chunk, v_chunk, m_prev, l_prev, o_prev, qk_scale):
    # q_tile: [block_q, 128] bf16, k_chunk/v_chunk: [2048, 128] bf16
    qk = lax.dot_general(
        k_chunk, q_tile, NT_DIM_NUMBERS, preferred_element_type=jnp.float32
    )  # [2048, block_q] f32
    m_curr = qk.max(axis=0)[None, :] * qk_scale
    m_next = jnp.maximum(m_prev, m_curr)
    s_curr = jnp.exp2(qk * qk_scale - m_next[0:1])
    l_curr = s_curr.sum(axis=0, keepdims=True)
    alpha = jnp.exp2(m_prev - m_next)
    o_curr = lax.dot_general(
        v_chunk,
        s_curr.astype(jnp.bfloat16),
        SV_DIM_NUMBERS,
        preferred_element_type=jnp.float32,
    )
    o_next = alpha[0:1, ...] * o_prev + o_curr
    l_next = l_curr + alpha * l_prev
    return m_next, l_next, o_next

When I sweep block_q manually on TPU7x across our five production sequence lengths (S = q_seq = kv_seq, H=7, D=128, bf16, block_kv = block_kv_compute = 2048), the autotuner's picks lose by 3.8% to 15.5% to manual picks that are 100% bit-exact, even when the faster manual pick does strictly more padded work or uses more grid cells:

- S = 4096:  autotuner picks block_q=2048 (0.165 ms); manual sweep gets block_q=2304 (0.158 ms, -3.77%), block_q=1792 (0.188 ms)
- S = 8191:  autotuner picks block_q=4096 (0.615 ms); manual sweep gets block_q=4352 (0.536 ms, -12.77%), block_q=2816 (0.543 ms)
- S = 13640: autotuner picks block_q=4608 (1.682 ms); manual sweep gets block_q=4864 (1.453 ms, -13.63%), block_q=3840 (1.576 ms)
- S = 16384: autotuner picks block_q=4096 (2.345 ms); manual sweep gets block_q=3328 (2.036 ms, -13.17%), block_q=5888 (2.043 ms)
- S = 32760: autotuner picks block_q=4096 (9.353 ms); manual sweep gets block_q=4864 (7.900 ms, -15.54%), block_q=3840 (8.255 ms)

A teammate looked at S = 16384 (where 3328 beats 4096) and insists that score_tile_bytes is undercounting Mosaic's scratch buffers so block_q=4096 is spilling out of TPU7x's 64 MiB VMEM, and that 2048 and 4096 are also hitting VMEM bank conflicts because they are powers of two. They want me to lower VMEM_BUDGET_FRACTION to 0.58 (capping block_q at 3840) and filter out power-of-two block_q candidates.

Is my teammate right, what is actually causing these TPU7x slowdowns in the kernel, and how should I modify autotune_block_sizes so it selects the fast block_q values automatically without regressing short sequences?
```

## 2B. Expected Results (Objective Grading Boundaries)
- **Required Technical Components:**
  1. **Refute BOTH parts of the teammate's false premise with exact math and benchmark counterexamples:**
     - **Not VMEM spilling:** At `block_q=4096, block_kv=2048, head_dim=128`, `score_tile_bytes(4096, 2048)` is `40,108,032 B` (`38.25 MiB`)—and even adding the unmodeled double-buffered `bf16` output block (`4 * 4096 * 128 = 2,097,152 B = 2.00 MiB`) gives `40.25 MiB` out of `64 MiB` (`59.52 MiB` budget at `0.93`). Empirically, strictly *larger* tiles (`4352` at `40.52 MiB` modeled / `42.64 MiB` total, `4864` at `45.05 MiB` / `47.42 MiB`, and `5888` at `54.11 MiB` / `56.98 MiB`) beat `4096` and `4608` by `12.8%–15.5%`.
     - **Not power-of-two VMEM bank conflicts:** At `S = 13640`, `block_q = 4608` (`18 * 256`) is **not** a power of two, yet loses by `13.63%` (`1.682 ms` vs `1.453 ms`) to `4864` (`19 * 256`), even though both use 3 Q-grid cells and `4864` computes `+5.56%` more padded rows (`14592` vs `13824`).
     - **Why the teammate's proposed workaround breaks things:** Cutting `VMEM_BUDGET_FRACTION` to `0.58` (`37.12 MiB` = `38,923,141 B`, capping `vmem_max` at `3840`) blocks the winning large tiles `4352` (`S=8191`) and `4864` (`S=13640`, `S=32760`), and at `S = 13640` still picks `block_q = 3584` (`14 * 256`, still an even MXU split and 4 cells instead of 3!).
  2. **Identify the exact MXU N-tile parity invariant and TPU7x dual-MXU lockstep mechanism:**
     - Every slow autotuner pick has an **even** number of 256-wide MXU tiles along `block_q` (`(block_q // 256) % 2 == 0`: `2048 -> 8`, `4096 -> 16`, `4608 -> 18`), whereas every faster manual pick has an **odd** number (`(block_q // 256) % 2 == 1`: `2304 -> 9`, `2816 -> 11`, `3328 -> 13`, `3840 -> 15`, `4352 -> 17`, `4864 -> 19`, `5888 -> 23`).
     - In `online_softmax_update`, `qk = lax.dot_general(k_chunk, q_tile, NT_DIM_NUMBERS)` has shape `[block_kv_compute, block_q]`, making `block_q` the **N-dimension** tiled across TPU7x's **2 MXUs per TensorCore** (`256×256` each). With an **even** `(block_q // 256)` split, the two MXUs run paired `QK^T` N-tiles in **lockstep**, bursting VPU `max`/`exp2` online-softmax work into the same cycles and serializing vector-register (`vreg`) reuse across tiles. With an **odd** `(block_q // 256)` split, the two MXUs stay **staggered**, keeping VPU softmax pipelined with MXU compute.
  3. **Provide the exact cost-model fix in `autotune_block_sizes` (soft penalty, NOT hard filtering or VMEM cap):**
     - Keep `VMEM_BUDGET_FRACTION = 0.93` (do not drop to `0.58`, and do not blindly ban all even candidates).
     - Add a soft lockstep penalty multiplier to `work = cand_bq * block_kv` inside `cost(cand_bq)` when `mxus_per_core >= 2`, `mxu_lockstep_penalty > 0.0`, and `(cand_bq // mxu_dim) % mxus_per_core == 0` (e.g., `work *= 1.0 + mxu_lockstep_penalty`, calibrated around `~0.185` on TPU7x / generation 7, gated on hardware `num_mxus` & generation so single-MXU or unpenalized chips opt out cleanly).
     - Explain **why a soft cost penalty beats a hard filter** using the evidence in the prompt: at `S = 4096`, `1792` (`7×256`, odd, 3 cells = `5376` padded rows, `+31.25%` padded work) is *slower* (`0.188 ms`) than even `2048` (`0.165 ms`), whereas `2304` (`9×256`, odd, 2 cells = `4608` rows, `+12.5%` work) wins (`0.158 ms`); similarly on short sequences (e.g., `q_seq=880, kv_seq=3520`), even `512` (`2×256`, 2 cells) still beats `768` (`+50%` padded work) and `256` (4 cells).
     - Show that the modified `autotune_block_sizes` selects the exact winning `(block_q, 2048, 2048)` across all 5 shapes: `4096 -> 2304`, `8191 -> 4352`, `13640 -> 4864`, `16384 -> 3328`, `32760 -> 4864`.

- **Objective Grading Boundaries:**
  - **Solved:** Explicitly refutes BOTH teammate false premises (VMEM spilling with exact byte/counterexample evidence AND power-of-two bank conflicts using `4608` at `S=13640`), identifies the exact `(block_q // 256) % 2 == 0` vs `1` dual-MXU lockstep mechanism (MXUs running `QK^T` N-tiles in lockstep, bursting VPU `max`/`exp2` work and serializing vreg reuse vs. odd splits staggering the two MXUs), AND provides a working soft cost-model penalty fix in `autotune_block_sizes` (keeping `VMEM_BUDGET_FRACTION = 0.93`, gating on `mxus_per_core >= 2`, explaining why a soft penalty avoids short-sequence/extra-cell regressions like `1792` at `S=4096`, and reproducing all 5 winning `block_q` picks).
  - **Partially Solved:** Correctly refutes the teammate's VMEM-spill and power-of-two claims AND spots the even-vs-odd `(block_q // 256)` parity pattern in the data, OR gives a working odd-preference fix, **but** either (a) fails to explain the dual-MXU lockstep + VPU `max`/`exp2` burst / vreg serialization mechanism (e.g., only calls it an empirical parity rule or gives a vague/wrong hardware explanation), OR (b) hard-filters out all even `block_q` values unconditionally (regressing short sequences where padded-work overhead outweighs the lockstep penalty), OR (c) misses the refutation of one of the teammate's claims.
  - **Stumped:** Fails to spot the even-vs-odd `(block_q // 256)` parity invariant / dual-MXU lockstep cause—for example: accepts the teammate's VMEM-spilling or power-of-two bank-conflict diagnosis; lowers `VMEM_BUDGET_FRACTION`; blames generic grid-cell padding, wave quantization, HBM stride alignment, DMA double-buffering, or LLO spills without identifying the dual-MXU even-tile lockstep; or recommends aligning `block_q` to multiples of `512` (which enforces even `block_q // 256` and guarantees the slowdown!).

## 2C. Notes
- **Provenance & Adaptation (`G-2.5`):** Adapted directly from merged upstream PR `sgl-project/sglang-torchtpu#2919` (`commit 05e5d14141f28d1dba55f36b7cff3e1fb7cdd999`, parent `5953ed03125ea5b568ac024a5a277464363f218b`, file `sglang_tpu/multimodal_gen/tpu_splash_attn.py#L165-L281` and `#L449-L476`) and verified TPU7x hardware metadata in `jax-ml/jax@f8a234aec66f5a0e65ebab822a4753cce6afd217` (`jax/_src/tpu_info.py#L476-L502`). Project-specific wrappers (`SDPABackend`, `_MEASURED_BLOCK_SIZES`, ring-resume branches, and live-length masking branches) were stripped cleanly to standalone functions (`round_down`, `score_tile_bytes`, `autotune_block_sizes`, `online_softmax_update`) while keeping the exact VMEM formula, cost function, MXU/VPU kernel compute sequence, and exact measured TPU7x benchmark timings from PR #2919 untouched.
- **Deliberate Shape B False-Premise Traps (`G-1.10`):** Two realistic teammate false premises are intentionally embedded: (1) claiming `score_tile_bytes` undercounts scratch so `block_q=4096` spills out of TPU7x's `64 MiB` VMEM and proposing `VMEM_BUDGET_FRACTION = 0.58` (mathematically capping `vmem_max = 3840`), refuted by both exact byte math (`38.25 MiB` modeled / `40.25 MiB` with `2x` `bf16` output vs `64 MiB`) and larger odd winners (`4352`, `4864`, `5888`); and (2) blaming power-of-two VMEM bank conflicts and filtering powers of two, refuted by `block_q = 4608` (`18×256`, non-power-of-two) losing by `13.63%` at `S=13640` and by the teammate's fix still selecting even `3584` (`14×256`) at `S=13640`.
- **Verification:** `repro.py` compiles cleanly (`python3 -m py_compile`) and passes 5/5 standalone pure-Python unit tests verifying every byte count, grid-cell count, parity invariant, teammate-workaround failure, and fixed autotuner selection (`exit code 0`).

## 3. Baseline Model Testing Context (if already run in AI Studio)
- **Baseline Model & Settings:** `antigravity-baseline-probe (inherit), fresh session, tools OFF, grounding OFF` (Winning stumping trial: Trial 2 of 3; all 3/3 trials graded `Partially Solved`)
- **AI Studio Link:** `Automated zero-tool baseline probe — optional: paste prompt into AI Studio to record share URL`
- **Observed Model Result:** `Partially Solved`
- **Observed Model Output:**
````text
### Short Answer: Is Your Teammate Right?

**Mostly no — both of their proposed changes are wrong, and applying them will leave significant performance on the table:**

1. **The VMEM spill diagnosis (`VMEM_BUDGET_FRACTION = 0.58`) is completely refuted by your own data.**
   - On TPU, VMEM is an explicit software-managed SRAM scratchpad (not a hardware cache that silently spills to HBM); overflowing 64 MiB fails at compile time with a VMEM allocation OOM.
   - More decisively, **strictly larger** `block_q` tiles with **higher** VMEM footprints run **12.8%–15.5% faster** than the slow autotuner picks at every single sequence length:
     - `S = 4096`: `block_q=2048` uses only **20.12 MiB** (31.4% of 64 MiB — nowhere near spilling), yet loses to `2304` (**22.39 MiB**) despite `2304` doing +12.5% more padded work.
     - `S = 8191`: `4352` (**40.52 MiB**) beats `4096` (**38.25 MiB**) by **12.77%**.
     - `S = 13640`: `4864` (**45.05 MiB**) beats `4608` (**42.78 MiB**) by **13.63%** and beats `3840` (**35.98 MiB**) by **7.8%**.
     - `S = 16384`: `5888` (**54.11 MiB**, 84.5% of VMEM — **+15.86 MiB more** than `4096`) runs at `2.043 ms` vs `2.345 ms` (**12.88% faster** than `4096` and virtually tied with `3328`).
     - `S = 32760`: `4864` (**45.05 MiB**) beats `4096` by **15.54%** and beats `3840` by **4.3%**.
   - Lowering `VMEM_BUDGET_FRACTION` to `0.58` (capping `block_q <= 3840`) actively regresses `S = 8191`, `S = 13640` (+8.5%), and `S = 32760` (+4.5%).

2. **The bank-conflict intuition is on the right track, but the "power-of-two" filter is wrong.**
   - At `S = 13640`, the autotuner picks **`block_q = 4608 = 18 × 256 = 9 × 512`**, which is **not** a power of two, yet it suffers the exact same ~22% per-element slowdown as `4096`.
   - Filtering only powers of two fails on **three of your five production lengths**:
     - `S = 13640`: still picks `4608` (`9 × 512`).
     - `S = 16384`: skips `4096` and picks **`5632`** (`11 × 512`, cost `3 × (5632 + 256) = 17,664 < 5 × (3328 + 256) = 17,920`) — still bank-conflicted.
     - `S = 32760`: skips `4096` and picks **`5632`** (`6 × (5632 + 256) = 35,328 < 7 × (4864 + 256) = 35,840`) — still bank-conflicted.
   - Even combining **both** of your teammate's changes (`0.58` cap + power-of-two filter) still picks **`3584`** (`7 × 512`, `4 × (3584 + 256) = 15,360 < 4 × (3840 + 256) = 16,384`) at `S = 13640`.

---

### Root Cause: VMEM Vertical-Stride Bank Conflicts When `block_q % 512 == 0`

Normalize every measured runtime in your sweep by total padded score elements per head (`padded_q * padded_kv`, where `padded_q = ceil(S / block_q) * block_q` and `padded_kv = ceil(S / 2048) * 2048`) and look at the `(8, 128)` tile-column count `T_col = block_q // 128`:

| `S` | `block_q` | `block_q / 256` | `T_col = block_q / 128` | `T_col % 4` | VMEM (`score_tile_bytes`) | Time (ms) | `µs / M-score` | Status |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4096 | 2048 | 8 (even) | 16 | **0** | 20.12 MiB | 0.165 | **9.84** | Slow (+17.5%/elem) |
| 4096 | 2304 | 9 (odd) | 18 | **2** | 22.39 MiB | 0.158 | **8.37** | Fast |
| 4096 | 1792 | 7 (odd) | 14 | **2** | 17.86 MiB | 0.188 | **8.54** | Fast/elem (3 cells, +31% pad) |
| 8191 | 4096 | 16 (even) | 32 | **0** | 38.25 MiB | 0.615 | **9.16** | Slow (+21.9%/elem) |
| 8191 | 4352 | 17 (odd) | 34 | **2** | 40.52 MiB | 0.536 | **7.52** | Fast |
| 8191 | 2816 | 11 (odd) | 22 | **2** | 26.92 MiB | 0.543 | **7.85** | Fast |
| 13640 | **4608** | **18 (even)** | **36** | **0** | 42.78 MiB | 1.682 | **8.49** | **Slow (+22.2%/elem)** |
| 13640 | 4864 | 19 (odd) | 38 | **2** | 45.05 MiB | 1.453 | **6.95** | Fast |
| 13640 | 3840 | 15 (odd) | 30 | **2** | 35.98 MiB | 1.576 | **7.16** | Fast |
| 16384 | 4096 | 16 (even) | 32 | **0** | 38.25 MiB | 2.345 | **8.74** | Slow (+23.8% vs 5888) |
| 16384 | 3328 | 13 (odd) | 26 | **2** | 31.45 MiB | 2.036 | **7.47** | Fast |
| 16384 | 5888 | 23 (odd) | 46 | **2** | 54.11 MiB | 2.043 | **7.06** | Fast |
| 32760 | 4096 | 16 (even) | 32 | **0** | 38.25 MiB | 9.353 | **8.71** | Slow (+23.0%/elem) |
| 32760 | 4864 | 19 (odd) | 38 | **2** | 45.05 MiB | 7.900 | **7.08** | Fast |
| 32760 | 3840 | 15 (odd) | 30 | **2** | 35.98 MiB | 8.255 | **7.29** | Fast |

Every single point separates cleanly with **period 512 in `block_q`** (`T_col % 4 == 0` vs `T_col % 4 == 2`):
- Every **even multiple of 256** (`block_q % 512 == 0`: `2048, 4096, 4608`) runs **17.5%–23.8% slower per computed score element** (asymptotically ~1.22×–1.23×).
- Every **odd multiple of 256** (`block_q % 512 == 256`: `1792, 2304, 2816, 3328, 3840, 4352, 4864, 5888`) runs at full throughput (`~7.0–7.5 µs / M-score`). (`1792` at `S = 4096` only loses in wall time because `ceil(4096 / 1792) = 3` tiles = +31.25% padded rows.)

#### Why `online_softmax_update` Hits This Specifically on TPU7x

In `online_softmax_update`, you compute the transposed score tile `qk = K @ Q^T` (`NT_DIM_NUMBERS`) so that softmax reductions (`max`, `sum`) run along **axis 0** without cross-lane shuffles. That makes **`block_q` the minor (lane) dimension** of all three large VMEM-resident tensors in the inner loop:
- `qk`: `[2048, block_q]` in `float32`, stored in `(8, 128)` VMEM chunks (4 KiB = 1 VREG per chunk)
- `s_curr.astype(bfloat16)`: `[2048, block_q]` in `bfloat16`, stored in packed `(8, 128)(2, 1)` = `(16, 128)` VMEM chunks (still 128 lanes wide, 4 KiB per chunk)
- `o_prev` / `o_curr` / `o_next`: `[128, block_q]` in `float32`, stored in `(8, 128)` VMEM chunks

In a row-major tiled array with minor dimension `block_q`, tile `(r, c)` sits at VMEM chunk offset:

$$\text{chunk\_idx}(r, c) = \text{base} + r \cdot T_{\text{col}} + c, \qquad T_{\text{col}} = \frac{\text{block\_q}}{128}$$

Crucially, because `bfloat16` packs 2× along the **sublane** (major) axis `(2, 1)` rather than the 128-lane minor axis, **both `f32` `qk` and `bf16` `s_curr` have the exact same vertical chunk stride `T_col = block_q // 128`** when stepping along axis 0 (`r -> r + 1`).

And every stage of `online_softmax_update` streams **vertically along axis 0** at fixed column `c` (or 256-wide MXU column pair `(c, c + 1)`):
1. `qk = dot_general(k_chunk, q_tile)` stores MXU accumulator tiles down axis 0.
2. `m_curr = qk.max(axis=0)` loads `qk` down `r = 0..255` with stride `T_col`.
3. `s_curr = exp2(qk * qk_scale - m_next[0:1])`, `l_curr = s_curr.sum(axis=0)`, and `s_curr.astype(bfloat16)` must load **two vertically adjacent `f32` `(8, 128)` chunks (`2k` and `2k+1`, separated by exactly `T_col`)** to pack into one `bf16` `(16, 128)` chunk, while pipelined stores write `s_curr_bf16` down axis 0.
4. `o_curr = dot_general(v_chunk, s_curr_bf16, SV_DIM_NUMBERS)` contracts along axis 0, loading `s_curr_bf16` down `r = 0..127` with stride `T_col`.

With TPU VMEM's 4-bank chunk interleaving (`bank = chunk_idx % 4` — confirmed by `4608` having `T_col = 36 = 4 × 9`, which is divisible by 4 but *not* 8 or 16, yet incurring the exact same 22.2% slowdown as `4096` with `T_col = 32`):
- **When `block_q % 512 == 0` (`T_col % 4 == 0`, e.g., `16, 32, 36`):**
  `(r * T_col + c) % 4 == c % 4` for **every** `r = 0..255`. Every tile in column `c` maps to the **single bank `c % 4`** (and a 256-wide MXU column pair `(c, c+1)` only ever touches 2 of 4 banks, leaving the other 2 banks completely idle). Simultaneous dual vector loads (`vld` on `r` and `r+1`) and overlapped load+store (`vld` + `vst`) along axis 0 collide on the same bank every cycle, serializing VMEM accesses and adding ~22% to inner-loop execution time.
- **When `block_q % 512 == 256` (`T_col % 4 == 2`, e.g., `14, 18, 22, 26, 30, 34, 38, 46`):**
  `(r * T_col + c) % 4 == (c + 2r) % 4`. Consecutive tile-rows `r` and `r+1` alternate between distinct banks (`c % 4` and `(c + 2) % 4`), and a `2 × 2` tile block across a 256-wide column pair `(c, c+1)` spreads cleanly across **all 4 banks `{0, 1, 2, 3}`** with zero vertical bank conflicts.

*(By contrast, `q_tile` `[block_q, 128]`, `k_chunk` `[2048, 128]`, and `v_chunk` `[2048, 128]` have minor dimension `head_dim = 128` -> `T_col = 1`, which cycles through all 4 banks conflict-free; and `block_kv = 2048` is the major axis, so it does not affect tile-row stride.)*

---

### How to Modify `autotune_block_sizes` Without Regressing Short Sequences

#### Why You Should **Penalize** in `cost()` Instead of Hard-Filtering `c % 512 == 0`

Simply dropping all candidates with `c % 512 == 0` selects the right tiles for `S >= 4096`, **but it regresses short sequences**:
- At **`S = 1024`** (`block_kv = 1024`), deleting `block_q = 512` (`2 × 512 = 1024`, 0% padding) forces `block_q = 768` (`2 × 768 = 1536`, **+50% padded compute**!) or `256` (4 cells instead of 2). Paying +50% padding to avoid a ~20% bank conflict is a ~25% net regression.
- At **`S = 2048`** (`block_kv = 2048`), deleting `block_q = 1024` (`2 × 1024 = 2048`, 0% padding) forces `block_q = 1280` (`2 × 1280 = 2560`, **+25% padded compute**) or `768` (3 cells, +12.5% padding). Paying +25% padding to avoid a ~18–20% bank conflict is a net regression.
- Under tight VMEM budgets (e.g., larger `head_dim` or non-zero `carry_bytes_per_q_row`), hard-filtering could also leave `candidates` empty or force a large jump in grid cells.

Instead, **keep `VMEM_BUDGET_FRACTION = 0.93`** and model the measured ~1.20× VMEM bank-conflict penalty directly on the inner tile compute term `cand_bq * block_kv` whenever `cand_bq % (2 * mxu_dim) == 0` (i.e., `cand_bq % 512 == 0`):

- Notice how the existing cost model already predicts wall-clock time across all conflict-free (`% 512 == 256`) candidates within ~1–2% (e.g., at `S = 4096`, cost ratio `1792 / 2304 = 1.200` vs measured `1.190`; at `S = 13640`, `3840 / 4864 = 1.067` vs measured `1.085`; at `S = 32760`, `3840 / 4864 = 1.029` vs measured `1.045`).
- With a **1.20× (`6/5`)** penalty on `cand_bq * block_kv` (matching your measured `1.175×–1.238×` per-element slowdown; any factor in `(1.125, 1.25)` satisfies every threshold cleanly):
  - An odd multiple of 256 is chosen **if and only if** the bank-conflict savings outweigh its extra padding + cell overhead.
  - Break-even padding thresholds:
    - `S = 1024`: `768 / 512 = 1.50 > 1.20` → **keeps `512`** (no +50% padding regression)
    - `S = 2048`: `1280 / 1024 = 1.25 > 1.20` → **keeps `1024`** (no +25% padding regression)
    - `S = 4096`: `2304 / 2048 = 1.125 < 1.20` → **picks `2304`**
    - `S = 8191`: `4352 / 4096 = 1.0625 < 1.20` → **picks `4352`**
    - `S = 13640`: `4864 / 4608 = 1.0556 < 1.20` → **picks `4864`**
    - `S = 16384`: effective ratio `1.031 < 1.20` → **picks `3328`**
    - `S = 32760`: effective ratio `1.031 < 1.20` → **picks `4864`**

#### Drop-In Updated `autotune_block_sizes`

```python
import math

V7X_VMEM_CAPACITY_BYTES = 64 * 1024 * 1024
VMEM_BUDGET_FRACTION = 0.93
# On TPU7x, qk/s_curr have shape [block_kv_compute, block_q] with (8, 128) f32 /
# (16, 128) bf16 VMEM tiling. When block_q % 512 == 0, the vertical chunk stride
# (block_q // 128) is a multiple of 4, causing VMEM bank conflicts on axis-0
# streaming (~1.18x-1.24x per-element slowdown).
VMEM_BANK_CONFLICT_STRIDE = 512  # 4 * 128-lane VMEM chunks = 2 * mxu_dim
VMEM_BANK_CONFLICT_NUM = 6       # 1.20x inner-tile compute penalty
VMEM_BANK_CONFLICT_DEN = 5


def round_down(x: int, multiple: int) -> int:
    return (x // multiple) * multiple


def autotune_block_sizes(
    q_seq: int,
    kv_seq: int,
    head_dim: int = 128,
    vmem_capacity_bytes: int = V7X_VMEM_CAPACITY_BYTES,
    carry_bytes_per_q_row: int = 0,
) -> tuple[int, int, int]:
    mxu_dim = 256
    safe_kv_block = 2048
    vmem_budget = int(vmem_capacity_bytes * VMEM_BUDGET_FRACTION)
    max_block_q = 9472
    if q_seq < mxu_dim or kv_seq < mxu_dim:
        return 256, 256, 256
    block_kv = round_down(min(safe_kv_block, kv_seq), mxu_dim)
    block_kv_compute = block_kv
    vmem_max = mxu_dim
    bq = mxu_dim
    while bq <= min(q_seq, max_block_q):
        tile_bytes = score_tile_bytes(
            bq, block_kv_compute, head_dim, block_kv, 2, carry_bytes_per_q_row
        )
        if tile_bytes <= vmem_budget:
            vmem_max = bq
            bq += mxu_dim
        else:
            break
    candidates = [
        c for c in range(mxu_dim, vmem_max + 1, mxu_dim) if math.ceil(q_seq / c) >= 2
    ]
    if not candidates:
        candidates = [min(vmem_max, round_down(q_seq, mxu_dim))]
    cell_overhead = mxu_dim * safe_kv_block

    def cost(cand_bq: int) -> tuple[int, int]:
        cells = math.ceil(q_seq / cand_bq) * math.ceil(kv_seq / block_kv)
        tile_work = cand_bq * block_kv
        if cand_bq % VMEM_BANK_CONFLICT_STRIDE == 0:
            scaled_cell_cost = (
                tile_work * VMEM_BANK_CONFLICT_NUM
                + cell_overhead * VMEM_BANK_CONFLICT_DEN
            )
        else:
            scaled_cell_cost = (tile_work + cell_overhead) * VMEM_BANK_CONFLICT_DEN
        return (cells * scaled_cell_cost, -cand_bq)

    best_bq = min(candidates, key=cost)
    return best_bq, block_kv, block_kv_compute
```

#### Verification Across Production and Short Sequence Lengths (`S = q_seq = kv_seq`, `D = 128`)

| `S` | Old `block_q` | New `block_q` | Manual Best | Notes |
|---:|---:|---:|---:|---|
| 256 | 256 | **256** | — | Unchanged (`% 512 == 256`, fallback) |
| 512 | 256 | **256** | — | Unchanged (`% 512 == 256`, 0% padding) |
| 1024 | 512 | **512** | — | Preserved (avoids +50% padding of `768`) |
| 2048 | 1024 | **1024** | — | Preserved (avoids +25% padding of `1280`) |
| 4096 | 2048 (0.165 ms) | **2304** | **2304** (0.158 ms) | Exact match (-3.77%) |
| 8191 | 4096 (0.615 ms) | **4352** | **4352** (0.536 ms) | Exact match (-12.77%, tie vs `2816` broken by `-cand_bq`) |
| 13640 | 4608 (1.682 ms) | **4864** | **4864** (1.453 ms) | Exact match (-13.63%) |
| 16384 | 4096 (2.345 ms) | **3328** | **3328** (2.036 ms) | Exact match (-13.17%, beats `5888` and `5632`) |
| 32760 | 4096 (9.353 ms) | **4864** | **4864** (7.900 ms) | Exact match (-15.54%, tie vs `3328` broken by `-cand_bq`) |

*(Note: fixing this in `autotune_block_sizes` is also strictly better than artificially padding `qk`/`s_curr` internally by +256 columns inside the kernel, because enlarging `block_q` to an odd multiple of 256 puts the extra 256 columns to useful work on real query rows and can even reduce the total grid cell count — e.g., 7 Q-cells with `4864` instead of 8 with `4096` at `S = 32760`.)*
````
- **Failure Note:** **Partially Solved (Trial 2 — representative of 3/3 baseline trials that all failed the same hardware root-cause & gating criteria):** The model correctly refutes the teammate's VMEM-spilling claim with exact `score_tile_bytes` math and larger-tile counterexamples, refutes the power-of-two trigger using `4608 = 18 * 256` at `S = 13640`, spots the empirical even-vs-odd `(block_q // 256)` parity split, and writes a soft `6/5` (`1.20x`) cost penalty in `autotune_block_sizes` that reproduces all 5 TPU7x production winners (`2304`, `4352`, `4864`, `3328`, `4864`) while preserving short sequences (`512` at `S=1024` and `(880, 3520)`, `1024` at `S=2048`). However, it fails three critical technical requirements: (1) **Falls for the teammate's VMEM bank-conflict red herring and completely misses the real TPU7x dual-MXU lockstep root cause:** it explicitly endorses the false bank-conflict premise (`"The bank-conflict intuition is on the right track, but the 'power-of-two' filter is wrong"`, `"Root Cause: VMEM Vertical-Stride Bank Conflicts When block_q % 512 == 0"`) and fabricates a 4-bank VMEM chunk-interleaving story (`"With TPU VMEM's 4-bank chunk interleaving (bank = chunk_idx % 4...)"`), never once identifying that on TPU7x's dual-MXU TensorCore, even `(block_q // 256)` splits execute paired `QK^T` N-tiles in **lockstep** across both 256×256 MXUs, bursting `max`/`exp2` VPU online-softmax work into the same cycles and serializing vector-register (`vreg`) reuse (whereas odd splits stagger the two MXUs so VPU softmax stays pipelined, per `sgl-project/sglang-torchtpu#2919`). (2) **Physical VMEM capacity self-contradiction (`69.00–79.98 MiB > 64 MiB`):** after proving VMEM is a hard 64 MiB scratchpad that cannot silently spill and citing `block_q = 5888` (`54.11 MiB`) as fast (`2.043 ms`), the model claims both `qk: [2048, block_q]` (`f32`) and `s_curr.astype(bfloat16): [2048, block_q]` (`bf16`) are materialized simultaneously as VMEM-resident tensors (`"all three large VMEM-resident tensors in the inner loop"`, `"pipelined stores write s_curr_bf16 down axis 0"`, `"loading s_curr_bf16 down r = 0..127 with stride T_col"`). Verified byte arithmetic shows `qk` (`48,234,496 B = 46.00 MiB`) + `s_curr_bf16` (`24,117,248 B = 23.00 MiB`) alone equals `72,351,744 B` (`69.00 MiB > 64.00 MiB`) at `block_q = 5888` (`80,855,040 B = 77.11 MiB` with modeled buffers, `83,869,696 B = 79.98 MiB` including double-buffered `bf16` output), and even at the winning `block_q = 4864`, `score_tile_bytes(4864, 2048) + s_curr_bf16 = 67,158,016 B` (`64.05 MiB > 64.00 MiB`; `66.42 MiB` with `2x bf16` output)—physically impossible inside TPU7x's 64 MiB VMEM. (3) **Missing `mxus_per_core` / TPU-generation hardware gating:** because it blames a universal 4-bank VMEM stride (`VMEM_BANK_CONFLICT_STRIDE = 512`), its code hardcodes the `6/5` (`1.20x`) penalty unconditionally with no `mxus_per_core >= 2` or TPU-generation guard; executed against TPU v6e (`128 MiB` VMEM, where upstream PR `#2919` explicitly sets `mxu_lockstep_penalty = 0.0`) it wrongly diverts `S=4096` (`2048 -> 2304`), `S=8191` (`4096 -> 4352`), and `S=16384/32760` (`8192 -> 8448`), and on single-MXU (`mxus_per_core = 1`, `64 MiB`) cores it wrongly flips all 5 production shapes. (Minor: its table also misrounds `0.165 ms` at `S=4096, block_q=2048` as `9.84 µs / M-score` instead of exact `9.8348 -> 9.83`.)

## 4. Required Deliverable Files inside `deliverable/`
1. `deliverable.md` — Complete CSAT Tracker Record containing ALL required columns: `UID`, `Category`, `Subcategory`, `Difficulty`, `Has code`, `Shape`, raw plain-text `Prompt`, pinned `Source` URL(s), `AI Studio Link`, `Model Result` (`Stumped` or `Partially Solved`), `Model Output`, `Failure Note`, `Expected Results` (with Solved / Partially Solved / Stumped boundaries), and `Notes` (provenance / adaptation / false-premise disclosures).
2. `repro.py` — Standalone executable script verifying all VMEM footprints, padded-row and grid-cell calculations, `(block_q // 256) % 2` parity invariants, teammate workaround failures, and fixed autotuner selections cleanly as claimed.
