#!/usr/bin/env python3
"""Standalone mathematical, microarchitectural, and autotuner verification for CSAT3000.

Verifies every VMEM byte count, padded-row and grid-cell calculation, benchmark
delta rounding interval, MXU N-tile parity invariant ((block_q // 256) % 2),
teammate workaround and hard-filter failure modes, fixed soft-penalty autotuner
selections and calibration bounds, Trial 2 failure-note quantitative proofs, and
the exact `online_softmax_update` tensor shapes and online-softmax equivalence
against measured TPU7x benchmarks from sgl-project/sglang-torchtpu#2919
(merge commit 05e5d14141f28d1dba55f36b7cff3e1fb7cdd999).

Runs cleanly in pure Python 3 (zero third-party dependencies required).
"""

from __future__ import annotations

import math
import struct
import unittest

MiB = 1024 * 1024
V7X_VMEM_CAPACITY_BYTES = 64 * MiB  # 64 MiB per TPU7x TensorCore
V6E_VMEM_CAPACITY_BYTES = 128 * MiB  # 128 MiB per TPU v6e TensorCore
VMEM_BUDGET_FRACTION = 0.93
MXU_DIM = 256
SAFE_KV_BLOCK = 2048
MAX_BLOCK_Q = 9472
V7X_NUM_MXUS = 2
V7X_MXU_LOCKSTEP_PENALTY = 0.185

NT_DIM_NUMBERS = (((1,), (1,)), ((), ()))
SV_DIM_NUMBERS = (((0,), (0,)), ((), ()))

# Measured TPU7x latencies (ms) and reported deltas (%) from
# sgl-project/sglang-torchtpu#2919 (H=7, D=128, bf16,
# block_kv=block_kv_compute=2048, 100% bit-exact parity).
MEASURED_TPU7X_BENCHMARKS = {
    4096: {
        "prev": (2048, 0.165),
        "winner": (2304, 0.158),
        "alt": (1792, 0.188),
        "delta_pct": -3.77,
    },
    8191: {
        "prev": (4096, 0.615),
        "winner": (4352, 0.536),
        "alt": (2816, 0.543),
        "delta_pct": -12.77,
    },
    13640: {
        "prev": (4608, 1.682),
        "winner": (4864, 1.453),
        "alt": (3840, 1.576),
        "delta_pct": -13.63,
    },
    16384: {
        "prev": (4096, 2.345),
        "winner": (3328, 2.036),
        "alt": (5888, 2.043),
        "delta_pct": -13.17,
    },
    32760: {
        "prev": (4096, 9.353),
        "winner": (4864, 7.900),
        "alt": (3840, 8.255),
        "delta_pct": -15.54,
    },
}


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


def unmodeled_output_bf16_2x_bytes(block_q: int, head_dim: int = 128) -> int:
    """Double-buffered bf16 output block excluded from score_tile_bytes (covered by 7% headroom)."""
    return 2 * block_q * head_dim * 2


def autotune_block_sizes_baseline(
    q_seq: int,
    kv_seq: int,
    head_dim: int = 128,
    vmem_capacity_bytes: int = V7X_VMEM_CAPACITY_BYTES,
    carry_bytes_per_q_row: int = 0,
    vmem_budget_fraction: float = VMEM_BUDGET_FRACTION,
    skip_powers_of_two: bool = False,
    hard_filter_even_mxu: bool = False,
) -> tuple[int, int, int]:
    vmem_budget = int(vmem_capacity_bytes * vmem_budget_fraction)
    if q_seq < MXU_DIM or kv_seq < MXU_DIM:
        return 256, 256, 256
    block_kv = round_down(min(SAFE_KV_BLOCK, kv_seq), MXU_DIM)
    block_kv_compute = block_kv
    vmem_max = MXU_DIM
    bq = MXU_DIM
    while bq <= min(q_seq, MAX_BLOCK_Q):
        tile_bytes = score_tile_bytes(
            bq, block_kv_compute, head_dim, block_kv, 2, carry_bytes_per_q_row
        )
        if tile_bytes <= vmem_budget:
            vmem_max = bq
            bq += MXU_DIM
        else:
            break
    candidates = [
        c for c in range(MXU_DIM, vmem_max + 1, MXU_DIM) if math.ceil(q_seq / c) >= 2
    ]
    if skip_powers_of_two:
        candidates = [c for c in candidates if (c & (c - 1)) != 0] or candidates
    if hard_filter_even_mxu:
        candidates = [c for c in candidates if (c // MXU_DIM) % 2 == 1] or candidates
    if not candidates:
        candidates = [min(vmem_max, round_down(q_seq, MXU_DIM))]
    cell_overhead = MXU_DIM * SAFE_KV_BLOCK

    def cost(cand_bq: int) -> tuple[int, int]:
        cells = math.ceil(q_seq / cand_bq) * math.ceil(kv_seq / block_kv)
        return (cells * (cand_bq * block_kv + cell_overhead), -cand_bq)

    best_bq = min(candidates, key=cost)
    return best_bq, block_kv, block_kv_compute


def autotune_block_sizes_fixed(
    q_seq: int,
    kv_seq: int,
    head_dim: int = 128,
    vmem_capacity_bytes: int = V7X_VMEM_CAPACITY_BYTES,
    carry_bytes_per_q_row: int = 0,
    *,
    mxus_per_core: int = V7X_NUM_MXUS,
    mxu_lockstep_penalty: float = V7X_MXU_LOCKSTEP_PENALTY,
) -> tuple[int, int, int]:
    vmem_budget = int(vmem_capacity_bytes * VMEM_BUDGET_FRACTION)
    if q_seq < MXU_DIM or kv_seq < MXU_DIM:
        return 256, 256, 256
    block_kv = round_down(min(SAFE_KV_BLOCK, kv_seq), MXU_DIM)
    block_kv_compute = block_kv
    vmem_max = MXU_DIM
    bq = MXU_DIM
    while bq <= min(q_seq, MAX_BLOCK_Q):
        tile_bytes = score_tile_bytes(
            bq, block_kv_compute, head_dim, block_kv, 2, carry_bytes_per_q_row
        )
        if tile_bytes <= vmem_budget:
            vmem_max = bq
            bq += MXU_DIM
        else:
            break
    candidates = [
        c for c in range(MXU_DIM, vmem_max + 1, MXU_DIM) if math.ceil(q_seq / c) >= 2
    ]
    if not candidates:
        candidates = [min(vmem_max, round_down(q_seq, MXU_DIM))]
    cell_overhead = MXU_DIM * SAFE_KV_BLOCK

    def cost(cand_bq: int) -> tuple[float, int]:
        cells = math.ceil(q_seq / cand_bq) * math.ceil(kv_seq / block_kv)
        work: float = cand_bq * block_kv
        if (
            mxus_per_core >= 2
            and mxu_lockstep_penalty > 0.0
            and (cand_bq // MXU_DIM) % mxus_per_core == 0
        ):
            work *= 1.0 + mxu_lockstep_penalty
        return (cells * (work + cell_overhead), -cand_bq)

    best_bq = min(candidates, key=cost)
    return best_bq, block_kv, block_kv_compute


def autotune_block_sizes_trial2(
    q_seq: int,
    kv_seq: int,
    head_dim: int = 128,
    vmem_capacity_bytes: int = V7X_VMEM_CAPACITY_BYTES,
    carry_bytes_per_q_row: int = 0,
) -> tuple[int, int, int]:
    """Exact unconditional 6/5-penalty autotuner proposed by baseline Trial 2."""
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
        if cand_bq % 512 == 0:
            scaled_cell_cost = tile_work * 6 + cell_overhead * 5
        else:
            scaled_cell_cost = (tile_work + cell_overhead) * 5
        return (cells * scaled_cell_cost, -cand_bq)

    best_bq = min(candidates, key=cost)
    return best_bq, block_kv, block_kv_compute


def online_softmax_update(
    q_tile, k_chunk, v_chunk, m_prev, l_prev, o_prev, qk_scale, lax, jnp
):
    """Unmasked inner online-softmax compute step adapted from sglang_tpu/multimodal_gen/tpu_splash_attn.py#L449-L476 (matching ## Prompt)."""
    qk = lax.dot_general(
        k_chunk, q_tile, NT_DIM_NUMBERS, preferred_element_type=jnp.float32
    )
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


def _to_bf16(val: float) -> float:
    """Round IEEE-754 float32 to bfloat16 (round-to-nearest-even)."""
    bits = struct.unpack(">I", struct.pack(">f", float(val)))[0]
    lsb = (bits >> 16) & 1
    rounded = (bits + 0x7FFF + lsb) & 0xFFFF0000
    return struct.unpack(">f", struct.pack(">I", rounded))[0]


class _Mini2DArray:
    """Minimal pure-Python 2D array implementing the exact JAX ops used in online_softmax_update."""

    def __init__(self, rows: list[list[float]], dtype: str = "float32"):
        self.rows = [[float(v) for v in r] for r in rows]
        self.dtype = dtype
        self.shape = (len(self.rows), len(self.rows[0]) if self.rows else 0)

    def _broadcast_binop(self, other, fn):
        if isinstance(other, (int, float)):
            return _Mini2DArray([[fn(v, float(other)) for v in r] for r in self.rows])
        r0, c0 = self.shape
        r1, c1 = other.shape
        out_r = max(r0, r1)
        out_c = max(c0, c1)
        if not ((r0 in (1, out_r)) and (r1 in (1, out_r)) and (c0 in (1, out_c)) and (c1 in (1, out_c))):
            raise ValueError(f"Incompatible shapes {self.shape} and {other.shape}")
        return _Mini2DArray(
            [
                [
                    fn(
                        self.rows[i if r0 > 1 else 0][j if c0 > 1 else 0],
                        other.rows[i if r1 > 1 else 0][j if c1 > 1 else 0],
                    )
                    for j in range(out_c)
                ]
                for i in range(out_r)
            ]
        )

    def __mul__(self, other):
        return self._broadcast_binop(other, lambda a, b: a * b)

    def __sub__(self, other):
        return self._broadcast_binop(other, lambda a, b: a - b)

    def __add__(self, other):
        return self._broadcast_binop(other, lambda a, b: a + b)

    def max(self, axis: int = 0):
        assert axis == 0
        cols = [max(self.rows[r][c] for r in range(self.shape[0])) for c in range(self.shape[1])]
        return _Mini1DArray(cols)

    def sum(self, axis: int = 0, keepdims: bool = False):
        assert axis == 0 and keepdims
        cols = [sum(self.rows[r][c] for r in range(self.shape[0])) for c in range(self.shape[1])]
        return _Mini2DArray([cols])

    def astype(self, dtype: str):
        if dtype == "bfloat16":
            return _Mini2DArray([[_to_bf16(v) for v in r] for r in self.rows], dtype="bfloat16")
        return _Mini2DArray([[float(v) for v in r] for r in self.rows], dtype=dtype)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return _Mini2DArray(self.rows[key], dtype=self.dtype)
        if isinstance(key, tuple) and len(key) == 2 and key[1] is Ellipsis:
            return _Mini2DArray(self.rows[key[0]], dtype=self.dtype)
        raise KeyError(f"Unsupported slice key: {key!r}")


class _Mini1DArray:
    def __init__(self, vals: list[float]):
        self.vals = vals

    def __getitem__(self, key):
        if key == (None, slice(None)):
            return _Mini2DArray([list(self.vals)])
        raise KeyError(f"Unsupported 1D slice key: {key!r}")


class _MiniJNP:
    float32 = "float32"
    bfloat16 = "bfloat16"

    @staticmethod
    def maximum(a: _Mini2DArray, b: _Mini2DArray) -> _Mini2DArray:
        return a._broadcast_binop(b, max)

    @staticmethod
    def exp2(a: _Mini2DArray) -> _Mini2DArray:
        return _Mini2DArray([[2.0**v for v in r] for r in a.rows])


class _MiniLax:
    def __init__(self) -> None:
        self.observed_dot_shapes: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = []

    def dot_general(self, lhs: _Mini2DArray, rhs: _Mini2DArray, dimension_numbers, preferred_element_type=None):
        if dimension_numbers == NT_DIM_NUMBERS:
            # lhs: [M, K], rhs: [N, K] -> out: [M, N]
            assert lhs.shape[1] == rhs.shape[1]
            m, k = lhs.shape
            n, _ = rhs.shape
            out = [
                [sum(lhs.rows[i][t] * rhs.rows[j][t] for t in range(k)) for j in range(n)]
                for i in range(m)
            ]
        elif dimension_numbers == SV_DIM_NUMBERS:
            # lhs: [K, M], rhs: [K, N] -> out: [M, N]
            assert lhs.shape[0] == rhs.shape[0]
            k, m = lhs.shape
            _, n = rhs.shape
            out = [
                [sum(lhs.rows[t][i] * rhs.rows[t][j] for t in range(k)) for j in range(n)]
                for i in range(m)
            ]
        else:
            raise ValueError(f"Unexpected dimension_numbers: {dimension_numbers!r}")
        res = _Mini2DArray(out, dtype=preferred_element_type or "float32")
        self.observed_dot_shapes.append((lhs.shape, rhs.shape, res.shape))
        return res


class TestTPU7xEvenMXULockstep(unittest.TestCase):
    def test_vmem_footprints_refute_spilling_claim(self):
        budget = int(V7X_VMEM_CAPACITY_BYTES * VMEM_BUDGET_FRACTION)
        self.assertEqual(V7X_VMEM_CAPACITY_BYTES, 67_108_864)
        self.assertEqual(budget, 62_411_243)

        # Exact byte footprints at block_q=4096, block_kv=2048, head_dim=128.
        self.assertEqual(score_tile_bytes(4096, 2048), 40_108_032)
        self.assertEqual(unmodeled_output_bf16_2x_bytes(4096), 2_097_152)
        self.assertEqual(
            score_tile_bytes(4096, 2048) + unmodeled_output_bf16_2x_bytes(4096),
            42_205_184,
        )
        # Verify exact modeled + total footprints for all benchmarked tiles plus max vmem_max=6400.
        expected_modeled = {
            1792: 18_726_912,
            2048: 21_102_592,
            2304: 23_478_272,
            2816: 28_229_632,
            3328: 32_980_992,
            3584: 35_356_672,
            3840: 37_732_352,
            4096: 40_108_032,
            4352: 42_483_712,
            4608: 44_859_392,
            4864: 47_235_072,
            5888: 56_737_792,
            6400: 61_489_152,
        }
        for bq, exp_bytes in expected_modeled.items():
            modeled = score_tile_bytes(bq, 2048)
            total = modeled + unmodeled_output_bf16_2x_bytes(bq)
            self.assertEqual(modeled, exp_bytes)
            self.assertLessEqual(modeled, budget, f"bq={bq} exceeds 93% VMEM budget")
            self.assertLess(total, V7X_VMEM_CAPACITY_BYTES, f"bq={bq} exceeds 64 MiB VMEM")
        self.assertGreater(score_tile_bytes(6656, 2048), budget)

        # Larger blocks strictly beat smaller even blocks on hardware, refuting VMEM spills.
        self.assertGreater(4352, 4096)
        self.assertLess(
            MEASURED_TPU7X_BENCHMARKS[8191]["winner"][1],
            MEASURED_TPU7X_BENCHMARKS[8191]["prev"][1],
        )
        self.assertGreater(4864, 4608)
        self.assertLess(
            MEASURED_TPU7X_BENCHMARKS[13640]["winner"][1],
            MEASURED_TPU7X_BENCHMARKS[13640]["prev"][1],
        )
        self.assertGreater(5888, 4096)
        self.assertLess(
            MEASURED_TPU7X_BENCHMARKS[16384]["alt"][1],
            MEASURED_TPU7X_BENCHMARKS[16384]["prev"][1],
        )

    def test_power_of_two_padding_and_benchmark_deltas(self):
        # 4608 = 18 * 256 is NOT a power of two, yet suffers a 13.63% slowdown at S=13640.
        self.assertNotEqual(4608 & (4608 - 1), 0)
        self.assertEqual(math.ceil(13640 / 4608), 3)
        self.assertEqual(math.ceil(13640 / 4864), 3)
        # 4864 does +5.56% strictly more padded rows (14592 vs 13824) in the same 3 Q-cells.
        self.assertEqual(3 * 4608, 13824)
        self.assertEqual(3 * 4864, 14592)
        self.assertAlmostEqual((14592 - 13824) / 13824 * 100.0, 5.5555555, places=4)

        # At S=16384, 4096 divides evenly (4 cells, 0 wasted rows), yet 3328 (5 cells, 256 wasted)
        # and 5888 (3 cells, 1280 wasted) both beat 4096 by ~13%.
        self.assertEqual(16384 % 4096, 0)
        self.assertEqual(math.ceil(16384 / 3328), 5)
        self.assertEqual(math.ceil(16384 / 3328) * 3328 - 16384, 256)
        self.assertEqual(math.ceil(16384 / 5888), 3)
        self.assertEqual(math.ceil(16384 / 5888) * 5888 - 16384, 1280)

        # Verify all 5 PR #2919 percentage deltas are consistent with 3-decimal ms rounding.
        for seq, entry in MEASURED_TPU7X_BENCHMARKS.items():
            prev_ms = entry["prev"][1]
            win_ms = entry["winner"][1]
            claimed_pct = entry["delta_pct"]
            lo_pct = ((win_ms - 0.0005) - (prev_ms + 0.0005)) / (prev_ms + 0.0005) * 100.0
            hi_pct = ((win_ms + 0.0005) - (prev_ms - 0.0005)) / (prev_ms - 0.0005) * 100.0
            self.assertTrue(
                lo_pct <= claimed_pct <= hi_pct,
                f"S={seq}: claimed {claimed_pct}% outside [{lo_pct:.2f}%, {hi_pct:.2f}%]",
            )

    def test_mxu_tile_parity_invariant_across_all_shapes(self):
        for seq, entry in MEASURED_TPU7X_BENCHMARKS.items():
            prev_bq, prev_ms = entry["prev"]
            win_bq, win_ms = entry["winner"]
            alt_bq, _ = entry["alt"]
            self.assertEqual((prev_bq // MXU_DIM) % V7X_NUM_MXUS, 0, f"S={seq} prev must be even")
            self.assertEqual((win_bq // MXU_DIM) % V7X_NUM_MXUS, 1, f"S={seq} winner must be odd")
            self.assertEqual((alt_bq // MXU_DIM) % V7X_NUM_MXUS, 1, f"S={seq} alt must be odd")
            self.assertLess(win_ms, prev_ms)

    def test_teammate_workaround_and_hard_filter_fail(self):
        # 0.58 * 64 MiB = 38,923,141 B caps vmem_max at 3840 (37,732,352 <= 38,923,141 < 40,108,032).
        budget_58 = int(V7X_VMEM_CAPACITY_BYTES * 0.58)
        self.assertEqual(budget_58, 38_923_141)
        self.assertLessEqual(score_tile_bytes(3840, 2048), budget_58)
        self.assertGreater(score_tile_bytes(4096, 2048), budget_58)

        # Teammate's combined workaround (0.58 + skip powers of two):
        # - At S=13640, still selects even 3584 (14*256, 4 cells) instead of 4864 (3 cells).
        # - At S=8191 and S=32760, blocks the winning 4352 and 4864 tiles.
        bq_13640, _, _ = autotune_block_sizes_baseline(
            13640, 13640, vmem_budget_fraction=0.58, skip_powers_of_two=True
        )
        self.assertEqual(bq_13640, 3584)
        self.assertEqual((bq_13640 // MXU_DIM) % 2, 0)

        bq_8191, _, _ = autotune_block_sizes_baseline(
            8191, 8191, vmem_budget_fraction=0.58, skip_powers_of_two=True
        )
        bq_32760, _, _ = autotune_block_sizes_baseline(
            32760, 32760, vmem_budget_fraction=0.58, skip_powers_of_two=True
        )
        self.assertEqual(bq_8191, 2816)   # slower than 4352 (0.543 ms vs 0.536 ms)
        self.assertEqual(bq_32760, 3328)  # 10 cells vs 7 cells at 4864

        # Skip-powers-of-two alone (at 0.93) still picks even splits on 3/5 shapes.
        self.assertEqual(
            autotune_block_sizes_baseline(13640, 13640, skip_powers_of_two=True)[0], 4608
        )
        self.assertEqual(
            autotune_block_sizes_baseline(16384, 16384, skip_powers_of_two=True)[0], 5632
        )
        self.assertEqual(
            autotune_block_sizes_baseline(32760, 32760, skip_powers_of_two=True)[0], 5632
        )

        # Hard-filtering even (block_q // 256) regresses short sequences (+25% to +50% padded work).
        self.assertEqual(
            autotune_block_sizes_baseline(880, 3520, hard_filter_even_mxu=True)[0], 768
        )
        self.assertEqual(
            autotune_block_sizes_baseline(1024, 1024, hard_filter_even_mxu=True)[0], 768
        )
        self.assertEqual(
            autotune_block_sizes_baseline(2048, 2048, hard_filter_even_mxu=True)[0], 1280
        )

    def test_baseline_vs_fixed_autotuner_and_penalty_interval(self):
        for seq, entry in MEASURED_TPU7X_BENCHMARKS.items():
            prev_bq, _ = entry["prev"]
            win_bq, _ = entry["winner"]
            self.assertEqual(autotune_block_sizes_baseline(seq, seq), (prev_bq, 2048, 2048))
            self.assertEqual(autotune_block_sizes_fixed(seq, seq), (win_bq, 2048, 2048))
            # Opting out (single MXU or zero penalty) reverts cleanly to the baseline pick.
            self.assertEqual(
                autotune_block_sizes_fixed(seq, seq, mxus_per_core=1),
                (prev_bq, 2048, 2048),
            )
            self.assertEqual(
                autotune_block_sizes_fixed(seq, seq, mxu_lockstep_penalty=0.0),
                (prev_bq, 2048, 2048),
            )

        # Short-sequence protection with soft penalty=0.185.
        self.assertEqual(autotune_block_sizes_fixed(128, 4096), (256, 256, 256))
        self.assertEqual(autotune_block_sizes_fixed(256, 256), (256, 256, 256))
        self.assertEqual(autotune_block_sizes_fixed(512, 512), (256, 512, 512))
        self.assertEqual(autotune_block_sizes_fixed(880, 3520), (512, 2048, 2048))
        self.assertEqual(autotune_block_sizes_fixed(1024, 1024), (512, 1024, 1024))
        self.assertEqual(autotune_block_sizes_fixed(2048, 2048), (1024, 2048, 2048))

        # Exact soft-penalty interval [0.125, 0.25) satisfies all 5 production + all short shapes.
        self.assertEqual(autotune_block_sizes_fixed(4096, 4096, mxu_lockstep_penalty=0.1249)[0], 2048)
        self.assertEqual(autotune_block_sizes_fixed(4096, 4096, mxu_lockstep_penalty=0.125)[0], 2304)
        self.assertEqual(autotune_block_sizes_fixed(2048, 2048, mxu_lockstep_penalty=0.2499)[0], 1024)
        self.assertEqual(autotune_block_sizes_fixed(2048, 2048, mxu_lockstep_penalty=0.25)[0], 1280)

    def test_trial2_vmem_contradiction_and_missing_hardware_gating(self):
        # 1) Physical VMEM capacity contradiction in Trial 2's simultaneous qk + s_curr_bf16 claim.
        qk_5888 = 2048 * 5888 * 4
        s_bf16_5888 = 2048 * 5888 * 2
        self.assertEqual(qk_5888, 48_234_496)      # 46.00 MiB
        self.assertEqual(s_bf16_5888, 24_117_248)  # 23.00 MiB
        self.assertEqual(qk_5888 + s_bf16_5888, 72_351_744)  # 69.00 MiB > 64.00 MiB
        self.assertGreater(qk_5888 + s_bf16_5888, V7X_VMEM_CAPACITY_BYTES)
        self.assertEqual(score_tile_bytes(5888, 2048) + s_bf16_5888, 80_855_040)  # 77.11 MiB
        self.assertEqual(
            score_tile_bytes(5888, 2048) + unmodeled_output_bf16_2x_bytes(5888) + s_bf16_5888,
            83_869_696,  # 79.98 MiB
        )

        s_bf16_4864 = 2048 * 4864 * 2
        self.assertEqual(score_tile_bytes(4864, 2048) + s_bf16_4864, 67_158_016)  # 64.05 MiB > 64 MiB
        self.assertGreater(score_tile_bytes(4864, 2048) + s_bf16_4864, V7X_VMEM_CAPACITY_BYTES)
        self.assertEqual(
            score_tile_bytes(4864, 2048) + unmodeled_output_bf16_2x_bytes(4864) + s_bf16_4864,
            69_648_384,  # 66.42 MiB
        )

        # 2) Trial 2 hardcodes a 6/5 (1.20x) penalty without mxus_per_core or generation gating.
        # On TPU v6e (128 MiB VMEM, generation 6 -> mxu_lockstep_penalty=0.0 in PR #2919):
        v6e_expected_divergences = {
            4096: (2048, 2304),
            8191: (4096, 4352),
            16384: (8192, 8448),
            32760: (8192, 8448),
        }
        for seq, (upstream_bq, trial2_bq) in v6e_expected_divergences.items():
            got_up = autotune_block_sizes_fixed(
                seq, seq, vmem_capacity_bytes=V6E_VMEM_CAPACITY_BYTES, mxus_per_core=2, mxu_lockstep_penalty=0.0
            )[0]
            got_t2 = autotune_block_sizes_trial2(
                seq, seq, vmem_capacity_bytes=V6E_VMEM_CAPACITY_BYTES
            )[0]
            self.assertEqual(got_up, upstream_bq)
            self.assertEqual(got_t2, trial2_bq)

        # On a single-MXU core (mxus_per_core=1, 64 MiB), Trial 2 flips all 5 production shapes.
        for seq, entry in MEASURED_TPU7X_BENCHMARKS.items():
            self.assertEqual(
                autotune_block_sizes_fixed(seq, seq, mxus_per_core=1)[0], entry["prev"][0]
            )
            self.assertEqual(autotune_block_sizes_trial2(seq, seq)[0], entry["winner"][0])

        # 3) Minor rounding check in Trial 2's table at S=4096, block_q=2048.
        us_per_mscore = (0.165 * 1000.0) / ((4096 * 4096) / 1e6)
        self.assertAlmostEqual(us_per_mscore, 9.834766387939453, places=6)
        self.assertEqual(f"{us_per_mscore:.2f}", "9.83")

    def test_online_softmax_update_shapes_and_numerical_equivalence(self):
        # Exercise exact `online_softmax_update` across two KV chunks with D=3, block_q=4, block_kv_compute=2.
        block_q, block_kv_compute, head_dim = 4, 2, 3
        q_rows = [
            [0.4, -0.2, 0.7],
            [-0.5, 0.8, 0.1],
            [0.3, 0.6, -0.4],
            [-0.1, -0.3, 0.9],
        ]
        k_rows = [
            [0.2, 0.5, -0.1],
            [-0.6, 0.3, 0.8],
            [0.7, -0.4, 0.2],
            [0.1, 0.9, -0.5],
        ]
        v_rows = [
            [1.0, -0.5, 0.25],
            [-0.25, 0.75, 1.5],
            [0.5, 0.5, -1.0],
            [-1.25, 0.25, 0.5],
        ]
        scale = 1.0 / math.sqrt(head_dim)
        qk_scale = scale * math.log2(math.e)

        q_tile = _Mini2DArray(q_rows, dtype="bfloat16")
        m_state = _Mini2DArray([[-1e30] * block_q for _ in range(8)])
        l_state = _Mini2DArray([[0.0] * block_q for _ in range(8)])
        o_state = _Mini2DArray([[0.0] * block_q for _ in range(head_dim)])

        lax = _MiniLax()
        for start in (0, block_kv_compute):
            k_chunk = _Mini2DArray(k_rows[start : start + block_kv_compute], dtype="bfloat16")
            v_chunk = _Mini2DArray(v_rows[start : start + block_kv_compute], dtype="bfloat16")
            m_state, l_state, o_state = online_softmax_update(
                q_tile, k_chunk, v_chunk, m_state, l_state, o_state, qk_scale, lax, _MiniJNP
            )

        # Verify exact dot_general operand & output shapes:
        # 1) QK^T: [block_kv_compute, head_dim] x [block_q, head_dim] -> [block_kv_compute, block_q]
        #    confirming block_q is the N-dimension tiled in 256-wide MXU columns.
        # 2) PV:   [block_kv_compute, head_dim] x [block_kv_compute, block_q] -> [head_dim, block_q]
        self.assertEqual(
            lax.observed_dot_shapes[0],
            ((block_kv_compute, head_dim), (block_q, head_dim), (block_kv_compute, block_q)),
        )
        self.assertEqual(
            lax.observed_dot_shapes[1],
            ((block_kv_compute, head_dim), (block_kv_compute, block_q), (head_dim, block_q)),
        )
        self.assertEqual(m_state.shape, (8, block_q))
        self.assertEqual(l_state.shape, (8, block_q))
        self.assertEqual(o_state.shape, (head_dim, block_q))

        # Finalize out = (o_state / l_state[0:1]).T and compare against exact single-pass softmax attention.
        online_out = [
            [o_state.rows[d][q] / l_state.rows[0][q] for d in range(head_dim)]
            for q in range(block_q)
        ]
        for q in range(block_q):
            logits = [
                sum(q_rows[q][d] * k_rows[k][d] for d in range(head_dim)) * scale
                for k in range(len(k_rows))
            ]
            m = max(logits)
            weights = [math.exp(x - m) for x in logits]
            denom = sum(weights)
            probs = [w / denom for w in weights]
            for d in range(head_dim):
                ref_val = sum(probs[k] * v_rows[k][d] for k in range(len(v_rows)))
                self.assertAlmostEqual(online_out[q][d], ref_val, delta=5e-3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
