# AI Studio Multi-Trial Stumping Log — CSAT3000

- **Prompt Version:** `v1`
- **Recorded Trials:** `3`

Paste **2 to 10 fresh AI Studio runs** of the same prompt below (fresh session, tools OFF, grounding OFF),
or let `Run 0` (`auto_probe=true`) populate automated baseline probes automatically.

## Trial 1
- **Model:** `antigravity-baseline-probe (inherit)`
- **Source:** `antigravity_toolless_probe`
- **AI Studio Link:** ``
- **Verdict:** `PARTIALLY_SOLVED`
- **Model Output:**
````text
### 1. Is your teammate right?

**No — both parts of their proposed fix miss the real bottleneck, and capping `VMEM_BUDGET_FRACTION = 0.58` will actively regress your longer sequences.**

1. **VMEM spilling is directly disproved by your own measurements.**
   For `head_dim = 128`, `block_kv = block_kv_compute = 2048`, `score_tile_bytes(block_q)` is `9280 * block_q + 2,097,152` bytes:
   - `block_q = 2048`: **20.1 MiB** (31.4% of 64 MiB) — yet loses to `2304` (**22.4 MiB**).
   - `block_q = 4096`: **38.3 MiB** (59.8% of 64 MiB) — yet loses by 12.8% to `4352` (**40.5 MiB**) at `S = 8191`, by 12.9% to `5888` (**54.1 MiB**, 84.5% of VMEM) at `S = 16384`, and by 15.5% to `4864` (**45.0 MiB**) at `S = 32760`.
   - `block_q = 4608`: **42.8 MiB** — yet loses by 13.6% to `4864` (**45.0 MiB**) at `S = 13640`.

   If `4096` were spilling out of 64 MiB VMEM, then `4352`, `4864`, and especially `5888` (which requires 46 MiB for `qk` alone) would spill catastrophically worse rather than running 13–15.5% faster. (This also confirms Mosaic is fusing/streaming `s_curr` rather than keeping a second full `[2048, block_q]` bf16 tile simultaneously live in VMEM alongside `qk`.) Lowering `VMEM_BUDGET_FRACTION` to `0.58` (capping `block_q` at `3840`) would throw away 4.5% at `S = 32760` (`8.255 ms` vs `7.900 ms`) and 8.5% at `S = 13640` (`1.576 ms` vs `1.453 ms`).

2. **"Power-of-two VMEM bank conflicts" is right about VMEM bank conflicts, but wrong about the trigger condition.**
   At `S = 13640`, the slow autotuner pick is **`block_q = 4608` (`18 * 256 = 9 * 512`)**, which is **not** a power of two, yet suffers the exact same slowdown (`1.682 ms` vs `1.453 ms`, `-13.63%`) as `4096`. Filtering only powers of two leaves `1536`, `3072`, `3584`, `4608`, `5120`, `5632`, `6144`, etc. broken.

---

### 2. What is actually causing the slowdowns on TPU7x?

Normalize every benchmark point by total padded work (`padded_q * n_kv`, where `padded_q = ceil(S / block_q) * block_q` and `n_kv = ceil(S / 2048)`), and look at `block_q / 256` and `block_q / 128`:

| `S` | `block_q` | `block_q / 256` | `block_q / 128` (VREG stride) | `block_q % 512` | `n_q × block_q` | Time (ms) | Time / `(Q_row × kv_tile)` | Status |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4096 | **2048** | **8 (even)** | **16 (0 mod 4)** | **0** | 4096 | 0.165 | **20.14 ns** | Slow |
| 4096 | 2304 | 9 (odd) | 18 (2 mod 4) | 256 | 4608 | 0.158 | 17.14 ns | Fast |
| 4096 | 1792 | 7 (odd) | 14 (2 mod 4) | 256 | 5376 | 0.188 | 17.49 ns | Fast per-row (3 Q cells) |
| 8191 | **4096** | **16 (even)** | **32 (0 mod 4)** | **0** | 8192 | 0.615 | **18.77 ns** | Slow |
| 8191 | 4352 | 17 (odd) | 34 (2 mod 4) | 256 | 8704 | 0.536 | 15.40 ns | Fast |
| 8191 | 2816 | 11 (odd) | 22 (2 mod 4) | 256 | 8448 | 0.543 | 16.07 ns | Fast |
| 13640 | **4608** | **18 (even)** | **36 (0 mod 4)** | **0** | 13824 | 1.682 | **17.38 ns** | Slow |
| 13640 | 4864 | 19 (odd) | 38 (2 mod 4) | 256 | 14592 | 1.453 | 14.23 ns | Fast |
| 13640 | 3840 | 15 (odd) | 30 (2 mod 4) | 256 | 15360 | 1.576 | 14.66 ns | Fast |
| 16384 | **4096** | **16 (even)** | **32 (0 mod 4)** | **0** | 16384 | 2.345 | **17.89 ns** | Slow |
| 16384 | 3328 | 13 (odd) | 26 (2 mod 4) | 256 | 16640 | 2.036 | 15.29 ns | Fast |
| 16384 | 5888 | 23 (odd) | 46 (2 mod 4) | 256 | 17664 | 2.043 | 14.46 ns | Fast |
| 32760 | **4096** | **16 (even)** | **32 (0 mod 4)** | **0** | 32768 | 9.353 | **17.84 ns** | Slow |
| 32760 | 4864 | 19 (odd) | 38 (2 mod 4) | 256 | 34048 | 7.900 | 14.50 ns | Fast |
| 32760 | 3840 | 15 (odd) | 30 (2 mod 4) | 256 | 34560 | 8.255 | 14.93 ns | Fast |

The pattern is completely binary and consistent across every single sequence length:
- Every **even multiple of 256** (`block_q % 512 == 0`: `2048`, `4096`, `4608`) pays a **~18–23% per-padded-row penalty** (even `4608` pays `+22.2%`, identical to `4096`'s `+21.9%–23.7%`).
- Every **odd multiple of 256** (`block_q % 512 == 256`: `1792`, `2304`, `2816`, `3328`, `3840`, `4352`, `4864`, `5888`) runs at full throughput (~`14.2–15.4 ns` per `Q_row × kv_tile`, reaching ~500 TFLOP/s on padded FLOPs at `S = 32760`, right near the dual-256×256 MXU roofline). Note that `1792` at `S = 4096` has the same fast per-row rate (`17.49 ns`) as `2304` (`17.14 ns`) and is only slower in wall-clock time because `ceil(4096 / 1792) = 3` vs `ceil(4096 / 2304) = 2`.

#### Exact microarchitectural mechanism in `online_softmax_update`

Your kernel intentionally stores the score tile **transposed** as `[block_kv, block_q] = [2048, block_q]` (and `o_prev`/`o_curr` as `[128, block_q]`) so that `qk.max(axis=0)`, `s_curr.sum(axis=0)`, and `m_next[0:1]` / `alpha[0:1]` broadcasts operate along the sublane axis (`axis=0`) instead of requiring cross-lane XLU reductions. That puts `block_q` in the **minormost (contiguous)** dimension of your largest VMEM resident tensor (`qk`, 16–46 MiB in `float32`, plus `s_curr` in packed `bf16` and `o_prev`/`o_curr` in `float32`).

In Mosaic TPU VMEM layout:
- A 2D `float32` array of shape `[2048, block_q]` is tiled in native `(8, 128)` VREG chunks (`4 KiB` per VREG across 128 lanes, `32 B` per lane). A packed `bfloat16` `[2048, block_q]` array (`(16, 128)` per VREG) has the exact same tile-row width.
- Tile `(r, c)` (`0 <= r < 256`, `0 <= c < block_q // 128`) sits at linear VREG index:
  $$\text{vreg\_idx}(r, c) = r \cdot \frac{\text{block\_q}}{128} + c$$
- Almost all inner-loop VMEM traffic on `qk` (and `s_curr` / `o`) **strides vertically down `axis=0`** at fixed column tile `c`:
  1. Writing `qk` from `dot_general(k_chunk, q_tile, NT_DIM_NUMBERS)` (`r = 0..255`).
  2. Reducing `m_curr = qk.max(axis=0)` across all 256 row-tiles before `exp2` can begin (forcing `qk` to live in VMEM across passes).
  3. Re-reading `qk` down `axis=0` to compute `s_curr = exp2(qk * qk_scale - m_next[0:1])`, accumulate `l_curr = s_curr.sum(axis=0)`, cast to `bf16`, and contract `axis=0` (`K = 2048`) in `dot_general(v_chunk, s_curr, SV_DIM_NUMBERS)`.

Each vertical step `r -> r + 1` advances by `stride = block_q // 128` VREGs (`4 KiB * stride` total, `32 B * stride` per lane). Because TPU VMEM is bank-interleaved on a **4-VREG (`16 KiB` = 512 f32 columns)** modulus (so `bank = vreg_idx % 4`):

- **When `block_q % 512 == 0` (`stride % 4 == 0`, e.g., `2048 -> 16`, `4096 -> 32`, `4608 -> 36`):**
  $$\text{bank}(r, c) = (r \cdot \text{stride} + c) \bmod 4 = c \bmod 4 \quad \forall r \in [0, 255]$$
  Every row-tile `r` in column `c` hits the **exact same VMEM bank**. Even across a full 256-wide MXU column pair `(c, c+1)`, all 256 vertical tiles only touch **2 of the 4 banks** (`{0, 1}` or `{2, 3}`), leaving half the banks idle and causing repeated bank conflicts on consecutive vertical loads/stores (`r` and `r+1`). That explains why `4608` (`stride = 36 = 4 × 9`) suffers the exact same ~22% penalty as `4096` (`stride = 32`) and `2048` (`stride = 16`): the conflict period is **4 VREGs (512 columns)**, not 8 VREGs or powers of two.
- **When `block_q % 512 == 256` (`stride % 4 == 2`, e.g., `2304 -> 18`, `3328 -> 26`, `4352 -> 34`, `4864 -> 38`, `5888 -> 46`):**
  Consecutive row-tiles `r` and `r + 1` alternate banks (`c % 4` and `(c + 2) % 4`), and across a 256-wide MXU column pair `(c, c+1)` × consecutive rows `(r, r+1)`, all **4 banks `{0, 1, 2, 3}`** are accessed evenly with zero back-to-back vertical conflicts.

Because the kernel on TPU7x is tightly balanced near the dual-256×256 MXU compute roofline (`~1024` MXU cycles per `(2048, 256)` strip), conflict-free VMEM streaming keeps the VPU/VMEM passes hidden behind the MXUs, whereas `block_q % 512 == 0` bank-conflict stalls push the VPU/VMEM loop past the MXU budget and expose ~20–23% extra latency.

*(Note: You should still keep `block_q` a multiple of `mxu_dim = 256` rather than switching to odd multiples of `128`; odd multiples of `128` would half-fill the 256-wide MXUs on the trailing 128 columns, whereas odd multiples of `256` give both 100% MXU width utilization and 4-bank VMEM balance across `(2 row-tiles × 256 cols)`.)*

---

### 3. How to modify `autotune_block_sizes` without regressing short sequences

#### Why you should use a cost penalty instead of a hard filter

If you hard-filter out all `cand_bq % 512 == 0` candidates, short sequences regress sharply because jumping up by `+256` adds more padding waste than the ~20% bank-conflict penalty it avoids:
- At `S = 1024` (`q_seq = kv_seq = 1024`): `block_q = 512` has `2` Q cells and `1024` padded Q rows (0% padding). Hard-filtering forces `block_q = 768` (`2 * 768 = 1536` padded Q rows, **+50% wasted compute**) or `block_q = 256` (`4` cells, 2× cell overhead).
- At `S = 2048`: `block_q = 1024` has `2` Q cells and `2048` padded Q rows (0% padding). Hard-filtering forces `block_q = 1280` (`2560` padded Q rows, **+25% wasted compute**) or `block_q = 768` (`3` cells, +12.5% padding + 50% more cell overhead).
- In general, for `S = 2k * 256` with even `k`, moving from `k * 256` to `(k + 1) * 256` adds `1 / k` fractional padding (`50%` at `S = 1024`, `25%` at `S = 2048`, `16.7%` at `S = 3072`, `12.5%` at `S = 4096`, `6.25%` at `S = 8192`).

Instead, keep `VMEM_BUDGET_FRACTION = 0.93` and keep all multiples of `mxu_dim = 256` in `candidates`, but **penalize the inner tile compute term `cand_bq * block_kv` by the measured ~20% VMEM bank-conflict factor (`6 / 5 = 1.20`) whenever `cand_bq % (2 * mxu_dim) == 0`**.

Check the math on the normalized existing cost `cells * (cand_bq * block_kv + cell_overhead)` across your five benchmarks:
- Dividing measured latency by `n_q * (block_q + 256) * n_kv` gives **13.5–15.4 ns** for all odd-256 configs and **16.5–17.9 ns** for all even-256 configs — a remarkably stable **1.16×–1.22×** ratio.
- Applying a rational `6/5` (`1.20×`) penalty specifically to `cand_bq * block_kv` (leaving `cell_overhead` unpenalized, and preserving exact integer arithmetic so the `-cand_bq` tie-breaker stays exact) sits cleanly inside the `(1.125, 1.25)` sweet spot:
  - Above `1.125` (`2304 / 2048`), so `S >= 3072` switches to conflict-free odd multiples of 256.
  - Below `1.25` (`1280 / 1024`), so `S = 1024` and `S = 2048` keep `512` and `1024` instead of taking +50% or +25% padding losses.
  - Never produces an empty candidate list even under reduced `vmem_capacity_bytes` or nonzero `carry_bytes_per_q_row`.

#### Updated `autotune_block_sizes`

```python
import math

V7X_VMEM_CAPACITY_BYTES = 64 * 1024 * 1024
VMEM_BUDGET_FRACTION = 0.93
# Empirically ~20% compute slowdown on TPU7x when block_q % 512 == 0
# (vertical VMEM stride block_q // 128 is a multiple of 4 VREGs = 16 KiB).
BANK_CONFLICT_PENALTY_NUM = 6
BANK_CONFLICT_PENALTY_DEN = 5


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
    bank_conflict_stride = 2 * mxu_dim  # 512 elements = 4 VREGs/row-tile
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
        compute_num = (
            BANK_CONFLICT_PENALTY_NUM
            if cand_bq % bank_conflict_stride == 0
            else BANK_CONFLICT_PENALTY_DEN
        )
        effective_cell_work = (
            cand_bq * block_kv * compute_num
            + cell_overhead * BANK_CONFLICT_PENALTY_DEN
        )
        return (cells * effective_cell_work, -cand_bq)

    best_bq = min(candidates, key=cost)
    return best_bq, block_kv, block_kv_compute
```

#### Resulting selections across short and production sequence lengths (`S = q_seq = kv_seq`)

| `S` | Old `block_q` | New `block_q` | Notes |
|---:|---:|---:|---|
| 256 | 256 | **256** | Unchanged (fallback) |
| 512 | 256 | **256** | Unchanged (already odd multiple of 256) |
| 1024 | 512 | **512** | Preserved — avoids +50% padding of `768` |
| 1536 | 768 | **768** | Unchanged (already odd multiple of 256) |
| 2048 | 1024 | **1024** | Preserved — avoids +25% padding of `1280` |
| 3072 | 1536 | **1792** | +16.7% padding < +20% bank-conflict penalty |
| **4096** | 2048 (`0.165 ms`) | **2304** | Matches manual best (`0.158 ms`, **-3.77%**) |
| **8191** | 4096 (`0.615 ms`) | **4352** | Matches manual best (`0.536 ms`, **-12.77%**; ties `2816` on cost, wins `-cand_bq`) |
| **13640** | 4608 (`1.682 ms`) | **4864** | Matches manual best (`1.453 ms`, **-13.63%**; ties `2816`/`2304` on cost, wins `-cand_bq`) |
| **16384** | 4096 (`2.345 ms`) | **3328** | Matches manual best (`2.036 ms`, **-13.17%**; beats `5888` on cost `89600` vs `92160`) |
| **32760** | 4096 (`9.353 ms`) | **4864** | Matches manual best (`7.900 ms`, **-15.54%**; ties `3328` on cost, wins `-cand_bq`) |

Every one of your five production shapes hits the exact fastest `block_q` from your manual sweep while keeping short sequences regression-free.
````

## Trial 2
- **Model:** `antigravity-baseline-probe (inherit)`
- **Source:** `antigravity_toolless_probe`
- **AI Studio Link:** ``
- **Verdict:** `PARTIALLY_SOLVED`
- **Model Output:**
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

## Trial 3
- **Model:** `antigravity-baseline-probe (inherit)`
- **Source:** `antigravity_toolless_probe`
- **AI Studio Link:** ``
- **Verdict:** `PARTIALLY_SOLVED`
- **Model Output:**
````text
Your teammate is **wrong on both parts of their proposed fix**, though they were half-right in suspecting VMEM bank conflicts:

1. **There is no VMEM spill at `block_q = 4096`** — dropping `VMEM_BUDGET_FRACTION` to `0.58` (capping `block_q` at `3840`) will actively regress your longer workloads.
2. **The VMEM bank conflict is not caused by powers of two** — it is caused by **any multiple of `512`** (`block_q % 512 == 0`, i.e., any *even* multiple of `mxu_dim = 256`). Filtering out powers of two misses `4608` (and `1536, 2560, 3072, 3584, 5120, ...`) and would needlessly exclude `256`.

Below is the quantitative breakdown, the exact hardware/layout mechanism in `online_softmax_update`, and the drop-in change to `autotune_block_sizes`.

---

### 1. Why Your Teammate's Two Hypotheses Are Disproved by Your Own Measurements

#### Claim A: "`block_q = 4096` is spilling out of 64 MiB VMEM" — **False**
Evaluating `score_tile_bytes(block_q, 2048, 128, 2048, 2, 0) = 9280 * block_q + 2,097,152` against TPU7x's 64 MiB VMEM (`0.93` budget = `59.52 MiB`, `vmem_max = 6400` at `58.64 MiB`):

| `block_q` | `score_tile_bytes` | % of 64 MiB | Observed speed |
| :--- | :---: | :---: | :--- |
| `2048` | `20.13 MiB` | `31.4%` | **Slow** (`0.165 ms` at `S=4096`, loses to `2304` despite 0% padding) |
| `2304` | `22.39 MiB` | `35.0%` | **Fast** (`0.158 ms` at `S=4096`, despite +12.5% padded Q rows) |
| `3328` | `31.45 MiB` | `49.1%` | **Fast** (`2.036 ms` at `S=16384`) |
| `3840` | `35.98 MiB` | `56.2%` | **Fast** (teammate's proposed `0.58` cap = `37.12 MiB`) |
| `4096` | `38.25 MiB` | `59.8%` | **Slow** (`0.615 / 2.345 / 9.353 ms`) |
| `4352` | `40.52 MiB` | `63.3%` | **Fast** (`0.536 ms` at `S=8191`, **-12.77%** vs `4096`) |
| `4608` | `42.78 MiB` | `66.8%` | **Slow** (`1.682 ms` at `S=13640`) |
| `4864` | `45.05 MiB` | `70.4%` | **Fast** (`1.453 ms` at `S=13640`, **-13.63%** vs `4608`; `7.900 ms` at `S=32760`, **-15.54%** vs `4096`) |
| `5888` | `54.11 MiB` | `84.5%` | **Fast** (`2.043 ms` at `S=16384`, **-12.88%** vs `4096`, matching `3328`) |

- If `4096` (`38.25 MiB`) were spilling VMEM, larger tiles (`4352`, `4864`, and especially `5888` at `54.11 MiB`) would fail to compile with a Mosaic VMEM OOM or fall off a much steeper HBM-spill cliff — they would **never** run 12.8%–15.5% *faster* than `4096`.
- Conversely, `2048` uses only `20.13 MiB` (`31.4%` of VMEM) yet shows the exact same per-row slowdown relative to `2304`.
- Capping `VMEM_BUDGET_FRACTION` to `0.58` (`block_q <= 3840`) would throw away **+1.3%** at `S=8191` (`2816` vs `4352`), **+8.5%** at `S=13640` (`3840` vs `4864`), and **+4.5%** at `S=32760` (`3840` vs `4864`). Keep `VMEM_BUDGET_FRACTION = 0.93`.

#### Claim B: "Powers of two hit VMEM bank conflicts" — **Wrong predicate**
Look at the factorization of every slow vs. fast `block_q`:

- **Every slow `block_q` has `block_q % 512 == 0` (even multiple of 256):**
  - `2048 = 8 × 256 = 4 × 512`
  - `4096 = 16 × 256 = 8 × 512`
  - `4608 = 18 × 256 = 9 × 512` — **not a power of two**, yet it suffers the exact same slowdown as `4096`!
- **Every fast `block_q` has `block_q % 512 == 256` (odd multiple of 256):**
  - `1792` (`7×256`), `2304` (`9×256`), `2816` (`11×256`), `3328` (`13×256`), `3840` (`15×256`), `4352` (`17×256`), `4864` (`19×256`), `5888` (`23×256`).
  - (`1792` at `S=4096` only loses in wall-clock time because `ceil(4096 / 1792) = 3` pads Q to `5376` rows, +31.25% more work than `4096`; its per-padded-row speed matches `2304`.)

Normalizing your measurements by cell count `cells = ceil(S / block_q) * ceil(S / 2048)` confirms this cleanly:
- **Odd multiples of 256 (`block_q % 512 == 256`)** fit `us/cell ≈ 3.30 * (block_q / 256) + 8.0` across all 5 lengths (including `5888` at `85.1 us/cell` — zero spill).
- **Even multiples of 256 (`block_q % 512 == 0`)** fit `us/cell ≈ 4.04 * (block_q / 256) + 8.0` for *both* `4096` (`73.1 us/cell`) and `4608` (`80.1 us/cell`).

That is a uniform **~20–23% per-Q-row slowdown** whenever `block_q % 512 == 0`, independent of VMEM usage and independent of whether `block_q` is a power of two.

---

### 2. Root Cause in `online_softmax_update` on TPU7x

Look at the tensor layout forced by `NT_DIM_NUMBERS = (((1,), (1,)), ((), ()))` and `SV_DIM_NUMBERS = (((0,), (0,)), ((), ()))`:

1. **`qk` has shape `[2048, block_q]` (float32), with `block_q` in the minor (lane) dimension.**
   - Putting `block_kv` on `axis=0` lets `qk.max(axis=0)` and `s_curr.sum(axis=0)` execute as fast lane-local reductions rather than expensive cross-lane reductions.
   - Because `m_curr = qk.max(axis=0)` must reduce across all `2048` KV rows before `s_curr = exp2(qk * qk_scale - m_next)` can start, `qk` (16–48 MiB) cannot stay in VREGs and **must be materialized in VMEM** between Pass 1 (`K @ Q^T` + `max(axis=0)`) and Pass 2 (`exp2` + `sum(axis=0)` + `V^T @ s_curr`).
   - In both passes, Mosaic sweeps **vertically along `axis=0`** (column-strip outer, KV-row inner) so the per-strip `m_curr` / `l_curr` accumulators and `[128, 256]` MXU output accumulators stay resident in registers/MXUs across all `2048` rows. (`o_prev`/`o_curr` has shape `[128, block_q]` and shares the same minor dimension, though `qk` dominates traffic by 16×.)

2. **Vertical VMEM tile stride hits 4-way VMEM bank aliasing when `block_q % 512 == 0`:**
   - Mosaic tiles `qk: [2048, block_q]` (f32) in row-major `(8, 128)` VREG tiles (`4 KiB` per tile = `8` 32-bit words per lane across 128 lanes; packed `(16, 128)` bf16 tiles for `s_curr` have the exact same `4 KiB` tile width).
   - Each tile-row along `axis=1` contains `T_q = block_q // 128` VREG tiles.
   - Stepping one tile-row down `axis=0` from tile `(r, c)` to `(r + 1, c)` advances the VMEM address by:
     - `T_q = block_q // 128` VREG tiles (`4 KiB * T_q = 32 * block_q` bytes = `8 * T_q` per-lane words).
   - Since `block_q` is always a multiple of `mxu_dim = 256`, `T_q = 2 * (block_q // 256)` is always even, giving two regimes against TPU VMEM's **4-VREG (`16 KiB` = `512` f32-column) bank cycle**:
     - **`block_q % 512 == 0` (`T_q % 4 == 0`, e.g., `2048 -> 16`, `4096 -> 32`, `4608 -> 36`):**
       `(r * T_q + c) mod 4 == c mod 4` for **every** row `r = 0..255`. Every row in column `c` maps to the exact same VMEM bank, and a 256-wide MXU strip `(c, c + 1)` hammers only 2 of the 4 banks (`{0, 1}, {0, 1}, ...`) on every consecutive row. Back-to-back / dual-issue VLOAD and VSTORE instructions during MXU drain (`vstore qk`) and Pass-2 reload (`vload qk`) collide on the same bank, stalling VMEM bandwidth and pulling the kernel ~20–23% below its `D=128` MXU ceiling.
     - **`block_q % 512 == 256` (`T_q % 4 == 2`, e.g., `2304 -> 18`, `3328 -> 26`, `4864 -> 38`, `5888 -> 46`):**
       `(r * T_q + c) mod 4` alternates `c` and `(c + 2) mod 4` on adjacent rows. Consecutive rows `r` and `r + 1` hit disjoint banks, and a 256-wide MXU strip `(c, c + 1)` ping-pongs cleanly across all 4 banks (`{0, 1}` -> `{2, 3}` -> `{0, 1}` -> `{2, 3}`), eliminating consecutive-row bank conflicts.
   - Notice also that `4608` (`T_q = 36`, `36 mod 8 = 4`, `36 mod 4 = 0`) suffers the exact same ~22% penalty as `4096` (`T_q = 32`, `32 mod 8 = 0`), confirming the conflict period is **4 VREG tiles (`512` columns)** rather than 8 or powers of two.

---

### 3. How to Fix `autotune_block_sizes` Without Regressing Short Sequences

#### Why you should NOT use a hard filter (`c % 512 != 0`)
A hard ban on `block_q % 512 == 0` will regress short sequences because avoiding an even multiple of `256` forces adding `+256` to `block_q` (or adding an extra grid cell). When `block_q` is small, the relative padding overhead `256 / block_q` **exceeds** the ~20% bank-conflict penalty:
- **`S = 1024`**: `block_q = 512` has `2` cells and `0%` padding. Banning `512` forces either `768` (**+50% padded Q rows**) or `256` (**2× as many grid cells**, 4 vs. 2).
- **`S = 2048`**: `block_q = 1024` has `2` cells and `0%` padding. Banning `1024` forces either `1280` (**+25% padded Q rows**) or `768` (`3` cells and `+12.5%` padding).
- **`S = 4096`** is right near the crossover (`2048 -> 2304` adds `+12.5%` padding, yielding a net `-3.77%` win).

#### Recommended fix: Model the ~20% bank-conflict penalty directly in `cost(cand_bq)`
Apply a `1.20×` (`6 / 5` exact integer ratio) multiplier to the per-cell tile work term `cand_bq * block_kv` whenever `cand_bq % 512 == 0`, while keeping `VMEM_BUDGET_FRACTION = 0.93` and keeping all `range(mxu_dim, vmem_max + 1, mxu_dim)` candidates intact (so short sequences and fallback paths never lose valid tiles):

```python
VMEM_BANK_CONFLICT_STRIDE = 512  # 4 * 128 f32 lanes = 4 VREG tiles (16 KiB)
# Even multiples of 256 (block_q % 512 == 0) incur a ~20% per-row VMEM
# bank-conflict penalty on TPU7x when sweeping qk[block_kv, block_q] along axis=0.
# Represent 1.20x as an exact integer ratio (6 / 5) to avoid float tie-break drift.
BANK_CONFLICT_PENALTY_NUM = 6
BANK_CONFLICT_PENALTY_DEN = 5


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
        work_scale = (
            BANK_CONFLICT_PENALTY_NUM
            if cand_bq % VMEM_BANK_CONFLICT_STRIDE == 0
            else BANK_CONFLICT_PENALTY_DEN
        )
        return (
            cells
            * (
                cand_bq * block_kv * work_scale
                + BANK_CONFLICT_PENALTY_DEN * cell_overhead
            ),
            -cand_bq,
        )

    best_bq = min(candidates, key=cost)
    return best_bq, block_kv, block_kv_compute
```

#### Verification Across Production and Short Sequence Lengths

With `6 / 5` (`1.20×`) on `cand_bq * block_kv`:

| `S` (`q_seq = kv_seq`) | Old `block_q` | New `block_q` | Why it wins |
| :---: | :---: | :---: | :--- |
| **`512`** | `256` | **`256`** | Only candidate (`ceil >= 2`), already conflict-free (`256 % 512 == 256`). |
| **`768`** | `512` | **`512`** | Keeps `512` (2 cells) over `256` (3 cells, higher cell overhead). |
| **`1024`** | `512` | **`512`** | Keeps `512` (`20%` conflict < `+50%` padding at `768` and `< 4` cells at `256`). |
| **`2048`** | `1024` | **`1024`** | Keeps `1024` (`20%` conflict < `+25%` padding at `1280` and `< 3` cells at `768`). |
| **`4096`** | `2048` | **`2304`** | Exact match to manual winner (`0.158 ms`, `-3.77%`); `+12.5%` padding < `20%` conflict. |
| **`8191`** | `4096` | **`4352`** | Exact match to manual winner (`0.536 ms`, `-12.77%`); ties `2816` in cost, `-cand_bq` picks `4352`. |
| **`13640`** | `4608` | **`4864`** | Exact match to manual winner (`1.453 ms`, `-13.63%`); ties `2816`/`2304`, `-cand_bq` picks `4864`. |
| **`16384`** | `4096` | **`3328`** | Exact match to manual winner (`2.036 ms`, `-13.17%`); strictly beats `5888` (`2.043 ms`) and `4096`. |
| **`32760`** | `4096` | **`4864`** | Exact match to manual winner (`7.900 ms`, `-15.54%`); ties `3328`, `-cand_bq` picks `4864`. |

This automatically selects **all 5 exact manual-sweep winners** on your production DiT lengths while leaving `S <= 2048` untouched without needing brittle sequence-length thresholds or hard candidate filters. (As a sanity check, if you ever want to confirm the penalty directly on hardware, sweeping `block_q = 4352, 4608, 4864, 5120, 5376, 5632, 5888` at fixed `S = 16384` will show a clean alternating sawtooth in time-per-padded-row between `block_q % 512 == 256` and `block_q % 512 == 0`.)
````
