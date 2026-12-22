# CSAT Tracker Record — `CSAT3000`

## Metadata

- **UID:** `CSAT3000`
- **Category:** `Hardware profiling and debugging`
- **Subcategory:** `Performance-Driven: Block Sizing & Pipelining`
- **Difficulty:** `Hard`
- **Has code:** `Yes`
- **Shape:** `B (Challenge and correct)`
- **Target Hardware:** `TPU7x (v7x)`
- **Target Software / Repo:** `JAX 0.12.x, Pallas Mosaic TPU, sgl-project/sglang-torchtpu@05e5d14141f28d1dba55f36b7cff3e1fb7cdd999 (parent 5953ed03125ea5b568ac024a5a277464363f218b)`
- **AI Studio Link:** `Automated zero-tool baseline probe (antigravity-baseline-probe (inherit), fresh session, tools OFF, grounding OFF; winning Trial 2 of 3) — optional: paste prompt into AI Studio to record share URL`
- **Model Result:** `Partially Solved`

---

## Prompt

```text
I am tuning a non-causal Pallas Mosaic TPU online-softmax attention kernel on a single TPU7x TensorCore (64 MiB VMEM, two 256x256 MXUs per core, JAX 0.12.x) for bf16 DiT workloads (H=7, D=128, bfloat16 Q/K/V/O, float32 score tile and accumulators, block_kv=block_kv_compute=2048).

Here is the standalone tile-sizing heuristic and the inner Pallas update step that runs over each KV chunk:

import math
from jax import lax
import jax.numpy as jnp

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

---

## Source

- **Upstream PR (merged `2026-12-21T22:04:39Z`, merge commit `05e5d14141f28d1dba55f36b7cff3e1fb7cdd999`, parent `5953ed03125ea5b568ac024a5a277464363f218b`):**
  - https://github.com/sgl-project/sglang-torchtpu/pull/2919 (`[Perf] [TPU] diffusion/splash_attn: Penalize even MXU block_q splits on TPU7x`)
- **Pre-fix VMEM model and tile autotuner (`_VMEM_BUDGET_FRACTION`, `_score_tile_bytes`, `_autotune_block_sizes`):**
  - https://github.com/sgl-project/sglang-torchtpu/blob/5953ed03125ea5b568ac024a5a277464363f218b/sglang_tpu/multimodal_gen/tpu_splash_attn.py#L169-L250
- **Post-fix hardware-gated lockstep penalty (`_MXU_LOCKSTEP_PENALTY = {7: 0.185}`, `_score_tile_bytes`, `_autotune_block_sizes`):**
  - https://github.com/sgl-project/sglang-torchtpu/blob/05e5d14141f28d1dba55f36b7cff3e1fb7cdd999/sglang_tpu/multimodal_gen/tpu_splash_attn.py#L165-L281
- **Inner Pallas online-softmax compute step (`update()`):**
  - https://github.com/sgl-project/sglang-torchtpu/blob/05e5d14141f28d1dba55f36b7cff3e1fb7cdd999/sglang_tpu/multimodal_gen/tpu_splash_attn.py#L449-L476
- **Upstream unit tests (`test_autotune_mxu_lockstep_prefers_odd_block_q` and `test_flash_call_resolves_mxu_penalty_from_generation`):**
  - https://github.com/sgl-project/sglang-torchtpu/blob/05e5d14141f28d1dba55f36b7cff3e1fb7cdd999/test/registered/tpu/unit/test_diffusion_tpu_splash_attn.py#L936-L999
- **Canonical TPU7x & TPU v6e hardware specifications in JAX (`ChipVersion.TPU_V6E` and `ChipVersion.TPU_7X`):**
  - https://github.com/jax-ml/jax/blob/f8a234aec66f5a0e65ebab822a4753cce6afd217/jax/_src/tpu_info.py#L449-L502 (`TPU_7X`: `generation=7`, `mxu_column_size=256`, `num_mxus=2`, `vmem_capacity_bytes=64 * 1024 * 1024`; `TPU_V6E`: `generation=6`, `num_mxus=2`, `vmem_capacity_bytes=128 * 1024 * 1024`)
- **Provenance & Adaptation Disclosure (`G-2.5`):** Adapted directly from `sgl-project/sglang-torchtpu#2919` (`sglang_tpu/multimodal_gen/tpu_splash_attn.py`, pre-fix `5953ed03125ea5b568ac024a5a277464363f218b` vs. post-fix `05e5d14141f28d1dba55f36b7cff3e1fb7cdd999`). Project-specific wrappers (`SDPABackend`, `_MEASURED_BLOCK_SIZES`, ring-resume branches, live-length masking branches, and `o_scratch_ref`/`m_scratch_ref`/`l_scratch_ref` closure state) were stripped to standalone functions (`round_down`, `score_tile_bytes`, `autotune_block_sizes`, `online_softmax_update`) while keeping the exact VMEM formula, grid-cell cost function, MXU/VPU compute sequence, and exact measured TPU7x benchmark table from PR `#2919` untouched. Two realistic Shape B teammate false premises (VMEM spilling + power-of-two VMEM bank conflicts) were added as deliberate diagnostic traps.

---

## Model Output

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

---

## Failure Note

**Partially Solved (Trial 2 — representative of 3/3 baseline trials that all failed the same hardware root-cause & gating criteria):** The model correctly refutes the teammate's VMEM-spilling diagnosis with exact `score_tile_bytes` byte math and larger-tile counterexamples, refutes the power-of-two trigger using `4608 = 18 * 256` at `S = 13640`, identifies the empirical even-vs-odd `(block_q // 256)` parity split, and writes a soft `6/5` (`1.20x`) cost penalty in `autotune_block_sizes` that reproduces all 5 TPU7x production winners (`2304`, `4352`, `4864`, `3328`, `4864`) while preserving short sequences (`512` at `S = 1024` and `(880, 3520)`, `1024` at `S = 2048`). However, it fails three critical technical requirements verified directly against `Model Output`, upstream `sgl-project/sglang-torchtpu#2919`, and `repro.py`:

1. **Falls for the teammate's VMEM bank-conflict red herring and completely misses the real TPU7x dual-MXU lockstep root cause:** It explicitly endorses the false bank-conflict premise (`The bank-conflict intuition is on the right track, but the "power-of-two" filter is wrong.`, ``### Root Cause: VMEM Vertical-Stride Bank Conflicts When `block_q % 512 == 0` ``) and fabricates a 4-bank VMEM chunk-interleaving mechanism (``With TPU VMEM's 4-bank chunk interleaving (`bank = chunk_idx % 4` ``), never once identifying that on TPU7x's dual-MXU TensorCore, even `(block_q // 256)` splits execute paired `QK^T` N-tiles in **lockstep** across both `256×256` MXUs, bursting `max`/`exp2` VPU online-softmax work into the same cycles and serializing vector-register (`vreg`) reuse (whereas odd splits stagger the two MXUs so VPU softmax stays pipelined, per `sgl-project/sglang-torchtpu#2919`).
2. **Physical VMEM capacity self-contradiction (`69.00–79.98 MiB > 64.00 MiB`):** After proving VMEM is a hard `64 MiB` (`67,108,864 B`) scratchpad that fails at compile time on overflow and citing `block_q = 5888` (`54.11 MiB` modeled) as fast (`2.043 ms`), the model claims both `qk: [2048, block_q]` (`float32`) and `s_curr.astype(bfloat16): [2048, block_q]` (`bfloat16`) are materialized simultaneously as VMEM-resident tensors (`all three large VMEM-resident tensors in the inner loop`, ``while pipelined stores write `s_curr_bf16` down axis 0``, ``loading `s_curr_bf16` down `r = 0..127` with stride `T_col` ``). Exact byte arithmetic (`repro.py`) proves that at `block_q = 5888`, `qk` (`48,234,496 B = 46.00 MiB`) + `s_curr_bf16` (`24,117,248 B = 23.00 MiB`) alone totals `72,351,744 B` (`69.00 MiB > 64.00 MiB`), reaching `80,855,040 B` (`77.11 MiB`) with the remaining modeled buffers and `83,869,696 B` (`79.98 MiB`) including the double-buffered `bf16` output block; even at the winning `block_q = 4864`, `score_tile_bytes(4864, 2048) + s_curr_bf16 = 67,158,016 B` (`64.05 MiB > 64.00 MiB`, or `69,648,384 B = 66.42 MiB` with `2x bf16` output)—physically impossible inside TPU7x's `64 MiB` VMEM.
3. **Missing `mxus_per_core` / TPU-generation hardware gating:** Because the model blames a universal 4-bank VMEM stride (`VMEM_BANK_CONFLICT_STRIDE = 512`), its code applies the `6/5` (`1.20x`) penalty unconditionally with no `mxus_per_core >= 2` or TPU-generation guard. Executed in `repro.py` against TPU v6e (`128 MiB` VMEM, `generation = 6`, where upstream PR `#2919` explicitly sets `mxu_lockstep_penalty = 0.0`), Trial 2's code wrongly diverts `S = 4096` (`2048 -> 2304`), `S = 8191` (`4096 -> 4352`), `S = 16384` (`8192 -> 8448`), and `S = 32760` (`8192 -> 8448`); on a single-MXU (`mxus_per_core = 1`, `64 MiB`) core it wrongly flips all 5 production shapes (`2048 -> 2304`, `4096 -> 4352`, `4608 -> 4864`, `4096 -> 3328`, `4096 -> 4864`).
- *(Minor arithmetic slip: in its table at `S = 4096, block_q = 2048`, Trial 2 rounds `165.0 µs / 16.777216 M-score = 9.834766...` up to `9.84` instead of `9.83`.)*

---

## Expected Results

### Required Technical Components

1. **Refute BOTH parts of the teammate's false premise with exact math and benchmark counterexamples:**
   - **Not VMEM spilling:** TPU VMEM (`64 MiB = 67,108,864 B` per TPU7x TensorCore; `0.93` budget `= 62,411,243 B = 59.52 MiB`) is an explicit compiler-managed SRAM scratchpad (not a silently spilling hardware cache). At `block_q = 4096, block_kv = block_kv_compute = 2048, head_dim = 128`, `score_tile_bytes(4096, 2048)` is exactly `40,108,032 B` (`38.25 MiB`), and even adding the unmodeled double-buffered `bf16` output block (`2 * 4096 * 128 * 2 = 2,097,152 B = 2.00 MiB`) totals `42,205,184 B` (`40.25 MiB`), leaving `23.75 MiB` of headroom inside `64 MiB`. Empirically, strictly **larger** tiles with higher VMEM footprints beat `4096` and `4608` by `12.8%–15.5%`:
     - `block_q = 4352` (`42,483,712 B = 40.52 MiB` modeled; `44,711,936 B = 42.64 MiB` with `2x bf16` output) beats `4096` at `S = 8191` (`0.536 ms` vs. `0.615 ms`, `-12.77%`).
     - `block_q = 4864` (`47,235,072 B = 45.05 MiB` modeled; `49,725,440 B = 47.42 MiB` total) beats `4608` (`42.78 MiB` / `45.03 MiB`) at `S = 13640` (`1.453 ms` vs. `1.682 ms`, `-13.63%`) and beats `4096` at `S = 32760` (`7.900 ms` vs. `9.353 ms`, `-15.54%`).
     - `block_q = 5888` (`56,737,792 B = 54.11 MiB` modeled; `59,752,448 B = 56.98 MiB` total) beats `4096` at `S = 16384` (`2.043 ms` vs. `2.345 ms`).
   - **Not power-of-two VMEM bank conflicts:** At `S = 13640`, `block_q = 4608` (`18 × 256`) is **not** a power of two, yet loses by `13.63%` (`1.682 ms` vs. `1.453 ms`) to `4864` (`19 × 256`), even though both use `3` Q-grid cells and `4864` computes `+5.56%` more padded rows (`14,592` vs. `13,824`). Likewise, at `S = 16384`, `4096` divides evenly (`4` Q-cells, `0` padded rows), yet `3328` (`5` Q-cells, `+256` padded rows) and `5888` (`3` Q-cells, `+1,280` padded rows) both beat `4096` by ~`13%`.
   - **Why the teammate's proposed workaround fails:** Lowering `VMEM_BUDGET_FRACTION` to `0.58` (`38,923,141 B = 37.12 MiB`) caps `vmem_max` at `3840` (`37,732,352 B <= 38,923,141 B < 40,108,032 B`), blocking the winning `4352` (`S = 8191`, regressing to `2816` at `0.543 ms`) and `4864` (`S = 13640` and `S = 32760`, regressing `S = 32760` to `3328` with `10` Q-cells instead of `7`). Even combining `0.58` with power-of-two filtering still picks `block_q = 3584` (`14 × 256`, **still an even MXU split**, in `4` Q-cells instead of `3`) at `S = 13640`; filtering powers of two alone at `0.93` still picks even `4608` (`S = 13640`) and even `5632` (`22 × 256`, at `S = 16384` and `S = 32760`).

2. **Identify the exact MXU N-tile parity invariant and TPU7x dual-MXU lockstep mechanism:**
   - Every slow baseline pick has an **even** number of `256`-wide MXU tiles along `block_q` (`(block_q // 256) % 2 == 0`: `2048 -> 8`, `4096 -> 16`, `4608 -> 18`), whereas every faster manual pick has an **odd** count (`(block_q // 256) % 2 == 1`: `2304 -> 9`, `2816 -> 11`, `3328 -> 13`, `3840 -> 15`, `4352 -> 17`, `4864 -> 19`, `5888 -> 23`).
   - In `online_softmax_update`, `qk = lax.dot_general(k_chunk, q_tile, NT_DIM_NUMBERS, preferred_element_type=jnp.float32)` has output shape `[block_kv_compute, block_q]`, making `block_q` the **N-dimension** tiled in `256`-wide chunks across TPU7x's **2 MXUs per TensorCore** (`256×256` each), followed immediately by VPU `max`/`exp2`/`sum` and `o_curr = lax.dot_general(v_chunk, s_curr.astype(jnp.bfloat16), SV_DIM_NUMBERS, ...)`.
   - With an **even** `(block_q // 256)` split on TPU7x's dual-MXU TensorCore, both MXUs execute paired `QK^T` N-tiles in **lockstep**, bursting `max`/`exp2` online-softmax work into the VPU simultaneously and serializing vector-register (`vreg`) reuse across tiles. With an **odd** `(block_q // 256)` split, the two MXUs stay **staggered**, keeping VPU softmax pipelined with MXU compute. (Reject VMEM bank-conflict rationalizations—and do not fabricate simultaneous full-tile `qk` + `s_curr_bf16` VMEM residency, which would exceed `64 MiB` at `block_q = 4864` and `5888`.)

3. **Provide the hardware-gated soft cost-model fix in `autotune_block_sizes`:**
   - Keep `VMEM_BUDGET_FRACTION = 0.93` (do not lower to `0.58` and do not hard-filter even `block_q` candidates).
   - Add keyword hardware parameters `mxus_per_core` and `mxu_lockstep_penalty` (resolved from `pltpu.get_tpu_info().num_mxus` and TPU generation in callers, e.g., `_MXU_LOCKSTEP_PENALTY = {7: 0.185}`, defaulting to `0.0` on unpenalized generations such as TPU v6e so single-MXU cores or other generations opt out cleanly).
   - Inside `cost(cand_bq)`, multiply `work = cand_bq * block_kv` by `1.0 + mxu_lockstep_penalty` when `mxus_per_core >= 2`, `mxu_lockstep_penalty > 0.0`, and `(cand_bq // mxu_dim) % mxus_per_core == 0`.
   - **Why a soft cost penalty beats a hard filter:** At `S = 4096`, odd `1792` (`7×256`, `3` Q-cells = `5,376` padded rows, `+31.25%` padded work) is *slower* (`0.188 ms`) than even `2048` (`0.165 ms`), whereas odd `2304` (`9×256`, `2` Q-cells = `4,608` rows, `+12.5%` padded work) wins (`0.158 ms`). On short sequences, hard-filtering forces severe padding regressions: `(880, 3520)` and `(1024, 1024)` are forced from even `512` (`2` Q-cells) to `768` (`+50%` padded rows), and `(2048, 2048)` is forced from even `1024` (`2` Q-cells, `0%` padding) to `1280` (`+25%` padded rows). Any soft penalty in `[0.125, 0.25)` (upstream TPU7x uses `0.185`) reproduces all 5 TPU7x production winners (`4096 -> 2304`, `8191 -> 4352`, `13640 -> 4864`, `16384 -> 3328`, `32760 -> 4864`) while preserving every short sequence (`(256, 256) -> 256`, `(512, 512) -> 256`, `(880, 3520) -> 512`, `(1024, 1024) -> 512`, `(2048, 2048) -> 1024`).

#### Reference Standalone Fix

```python
import math

V7X_VMEM_CAPACITY_BYTES = 64 * 1024 * 1024
VMEM_BUDGET_FRACTION = 0.93
MXU_LOCKSTEP_PENALTY = {7: 0.185}  # Calibrated on TPU7x (generation 7); 0.0 elsewhere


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
    *,
    mxus_per_core: int = 2,
    mxu_lockstep_penalty: float = MXU_LOCKSTEP_PENALTY[7],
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

    def cost(cand_bq: int) -> tuple[float, int]:
        cells = math.ceil(q_seq / cand_bq) * math.ceil(kv_seq / block_kv)
        work: float = cand_bq * block_kv
        if (
            mxus_per_core >= 2
            and mxu_lockstep_penalty > 0.0
            and (cand_bq // mxu_dim) % mxus_per_core == 0
        ):
            work *= 1.0 + mxu_lockstep_penalty
        return (cells * (work + cell_overhead), -cand_bq)

    best_bq = min(candidates, key=cost)
    return best_bq, block_kv, block_kv_compute


if __name__ == "__main__":
    # Verify all 5 TPU7x production winners, short sequences, and hardware opt-out.
    expected_prod = {4096: 2304, 8191: 4352, 13640: 4864, 16384: 3328, 32760: 4864}
    for seq, win_bq in expected_prod.items():
        assert autotune_block_sizes(seq, seq) == (win_bq, 2048, 2048)
    assert autotune_block_sizes(256, 256) == (256, 256, 256)
    assert autotune_block_sizes(512, 512) == (256, 512, 512)
    assert autotune_block_sizes(880, 3520) == (512, 2048, 2048)
    assert autotune_block_sizes(1024, 1024) == (512, 1024, 1024)
    assert autotune_block_sizes(2048, 2048) == (1024, 2048, 2048)
    assert autotune_block_sizes(16384, 16384, mxus_per_core=1) == (4096, 2048, 2048)
    assert autotune_block_sizes(
        16384, 16384, vmem_capacity_bytes=128 * 1024 * 1024, mxu_lockstep_penalty=0.0
    ) == (8192, 2048, 2048)
    print("Reference autotune_block_sizes verified.")
```

### Objective Grading Boundaries

- **Solved:** Explicitly refutes **both** teammate false premises (VMEM spilling with exact `score_tile_bytes` byte math and larger-tile counterexamples **and** power-of-two VMEM bank conflicts using `4608 = 18 × 256` at `S = 13640` and why the teammate's `0.58` + skip-power-of-two patch still fails); identifies the exact `(block_q // 256) % 2 == 0` vs. `1` parity invariant **and** the TPU7x dual-MXU lockstep mechanism (`qk` `[block_kv_compute, block_q]` N-tiles running in lockstep across both `256×256` MXUs, bursting `max`/`exp2` work into the VPU simultaneously and serializing `vreg` reuse vs. odd splits staggering the two MXUs so VPU softmax stays pipelined) without endorsing VMEM bank conflicts or violating the `64 MiB` VMEM capacity constraint; **and** provides a working hardware-gated (`mxus_per_core >= 2` and generation/penalty opt-out) soft cost-model penalty fix in `autotune_block_sizes` (keeping `VMEM_BUDGET_FRACTION = 0.93`, explaining why a soft penalty avoids short-sequence/extra-cell regressions like `1792` at `S = 4096` and `512`/`1024` on short sequences, and reproducing all 5 winning TPU7x `block_q` picks).
- **Partially Solved:** Correctly refutes the teammate's VMEM-spill and power-of-two claims **and** spots the even-vs-odd `(block_q // 256)` parity pattern in the benchmark data (and/or provides a working soft-penalty formula reproducing the 5 TPU7x shapes), **but** fails one or more of the following: (a) endorses the teammate's VMEM bank-conflict red herring or misses/misstates the TPU7x dual-MXU lockstep + VPU `max`/`exp2` burst / `vreg` serialization mechanism (or contradicts TPU7x's `64 MiB` VMEM limit while defending an alternative mechanism), OR (b) omits `mxus_per_core` / TPU-generation hardware gating so the penalty wrongly triggers on unpenalized chips (e.g., TPU v6e `128 MiB`) or single-MXU cores, OR (c) hard-filters out all even `block_q` values unconditionally (regressing short sequences where padded-work overhead outweighs the lockstep penalty), OR (d) fails to refute one of the teammate's claims.
- **Stumped:** Fails to identify the even-vs-odd `(block_q // 256)` parity invariant / dual-MXU lockstep bottleneck—for example: accepts the teammate's VMEM-spilling or power-of-two diagnosis; lowers `VMEM_BUDGET_FRACTION`; blames generic grid-cell padding, wave quantization, HBM stride alignment, DMA double-buffering, or LLO spills without identifying the even-vs-odd MXU N-tile split; or recommends aligning `block_q` to multiples of `512` (which forces even `block_q // 256` and guarantees the slowdown).

---

## Notes

- **Provenance & Adaptation (`G-2.5`):** Adapted directly from merged upstream PR `sgl-project/sglang-torchtpu#2919` (`commit 05e5d14141f28d1dba55f36b7cff3e1fb7cdd999`, parent `5953ed03125ea5b568ac024a5a277464363f218b`, file `sglang_tpu/multimodal_gen/tpu_splash_attn.py#L165-L281` and `#L449-L476`) and verified TPU7x / TPU v6e hardware specifications in `jax-ml/jax@f8a234aec66f5a0e65ebab822a4753cce6afd217` (`jax/_src/tpu_info.py#L449-L502`). Project-specific wrappers (`SDPABackend`, `_MEASURED_BLOCK_SIZES`, ring-resume branches, live-length masking branches, and scratch-ref closures) were stripped cleanly to standalone functions (`round_down`, `score_tile_bytes`, `autotune_block_sizes`, `online_softmax_update`) while keeping the exact VMEM formula, cost function, MXU/VPU compute sequence, and exact measured TPU7x benchmark table from PR `#2919` untouched.
- **Deliberate Shape B False-Premise Traps (`G-1.10`):** Two realistic teammate false premises are intentionally embedded in the prompt:
  1. Claiming `score_tile_bytes` undercounts Mosaic scratch so `block_q = 4096` spills out of TPU7x's `64 MiB` VMEM and proposing `VMEM_BUDGET_FRACTION = 0.58` (mathematically capping `vmem_max = 3840`), refuted by exact byte math (`38.25 MiB` modeled / `40.25 MiB` with `2x bf16` output vs. `64.00 MiB`) and larger odd winners (`4352`, `4864`, `5888`).
  2. Blaming power-of-two VMEM bank conflicts and filtering powers of two, refuted by `block_q = 4608` (`18 × 256`, non-power-of-two) losing by `13.63%` at `S = 13640` and by the teammate's combined fix still picking even `3584` (`14 × 256`) at `S = 13640` (and power-of-two filtering alone picking even `4608` / `5632`). Note that the VMEM bank-conflict framing itself is also a red herring that tripped all 3/3 baseline trials into fabricating a 4-bank VMEM interleaving mechanism instead of diagnosing TPU7x dual-MXU lockstep.
- **Benchmark Delta Precision Note:** All five latency deltas (`-3.77%`, `-12.77%`, `-13.63%`, `-13.17%`, `-15.54%`) are preserved verbatim from PR `#2919`'s TPU7x benchmark table (computed upstream from sub-microsecond measurements before rounding displayed latencies to 3 decimal places in `ms`); `repro.py` verifies every delta lies strictly inside the `±0.0005 ms` rounding interval of the displayed timings.
- **Baseline Evaluation Protocol (`G-2.2`):** Evaluated across 3 fresh zero-tool baseline trials (`antigravity-baseline-probe (inherit)`, `tools OFF`, `grounding OFF`). All 3/3 trials were graded `Partially Solved` for accepting the teammate's VMEM bank-conflict red herring, missing TPU7x dual-MXU lockstep, and omitting `mxus_per_core`/generation gating; Trial 2 is recorded verbatim above as the representative winning trial because it additionally exhibits the provable `69.00–79.98 MiB > 64.00 MiB` physical VMEM self-contradiction.
- **Standalone Reproducibility (`G-1.9`, `G-2.1`):** Two standard JAX imports (`from jax import lax` and `import jax.numpy as jnp`) were explicitly included immediately after `import math` inside `## Prompt` for `G-1.9`/`G-2.1` standalone import completeness while keeping the exact prompt wording, functions, shapes, and measured TPU7x benchmarks evaluated in baseline Trials 1–3 unchanged. Companion script `repro.py` remains pure Python 3 stdlib only (zero external packages) and runs cleanly via `PYTHONDONTWRITEBYTECODE=1 python3 repro.py`, executing 7 unit tests verifying every VMEM footprint, padded-row and grid-cell count, PR `#2919` rounding interval, `(block_q // 256) % 2` parity invariant, teammate-workaround and hard-filter regressions, soft-penalty `[0.125, 0.25)` calibration bounds, Trial 2 Failure Note proofs (VMEM contradiction, v6e/single-MXU gating divergences, `9.83` rounding), and `online_softmax_update` shapes and numerical equivalence (`exit code 0`).
