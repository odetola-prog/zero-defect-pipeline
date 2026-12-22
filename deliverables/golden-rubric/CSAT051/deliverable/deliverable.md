# CSAT051: Version 2.0 Golden Solution, Verification, Grounding, and Rubric

## Task Metadata
- **Task UID:** `CSAT051`
- **Owner LDAP:** `saiganeshn`
- **Category:** `TPU Knowledge Q&A`
- **Subcategory:** `Training Concerns`
- **Technical Pillar:** `TPU Knowledge Q&A` (cross-cutting with Pillar 5: XLA Debugging, JAX Numerics, and API Layout Debugging)
- **Difficulty:** `Hard`
- **Answer Shape:** `B` (Challenge and correct)
- **Prompt Has Starter Code:** `No` (asks for the exact fix/workaround with code)
- **Target Hardware:** `TPU v6e`
- **Target Software:** `JAX` (latest release, e.g., `jax 0.12.x`)
- **Baseline Model Result:** `Stumped` (`Gemini 3.1 Pro`)
- **Upstream Source URL:** `https://github.com/jax-ml/jax/issues/35916`

---

## Golden Solution

Your teammate is wrong on all three points. The failure comes from an argument axis-order mismatch rather than a precision, register, or TPU v6e hardware problem.

First, the claim that *"the TPU v6e Matrix Multiply Unit (MXU) deprecated native `bfloat16` accumulation"* gets TPU architecture backwards. TPU v6e has not deprecated `bfloat16`: each 256 × 256 MXU on TPU v6e executes 128K `bfloat16` multiply-accumulate operations per cycle, delivering `918 TFLOPs` peak `bf16` compute per chip. The native MXU `bf16` matmul takes two `bfloat16` input matrices and accumulates in `float32` (FP32), never `bfloat16` accumulation, so there was no native `bfloat16` accumulation to deprecate in the first place. On TPU, low-level `jnp.dot` selects that native `bf16`-input/`f32`-accumulate MXU routine with `preferred_element_type=jnp.float32`, and MXU matmuls always accumulate in FP32.

Second, the claim that *"XLA is silently downcasting my attention logits to `float8` under the hood to fit the registers"* is false on both compiler and hardware grounds. XLA never silently downcasts `bfloat16` or `float32` tensors to `float8` to fit registers, and TPU v6e does not even support native `float8` MXU matrix multiplications. TPU v6e's supported opt-in low-precision matrix paths are `int8` (`1836 TOPs`, 2× faster than `bfloat16`) and `int4` (4× faster), whereas native `FP8` MXU matmuls exist on TPU v5p and TPU7x (2× more FLOPs than `bfloat16`), not v6e.

Third, the claim that you must *"pass `precision=jax.lax.Precision.HIGHEST` to `dot_product_attention`"* cannot even execute. `jax.nn.dot_product_attention` accepts no `precision` parameter. Its keyword-only parameters are `scale`, `is_causal`, `query_seq_lengths`, `key_value_seq_lengths`, `local_window_size`, `implementation`, and `return_residual`. Passing `precision=jax.lax.Precision.HIGHEST` raises `TypeError: dot_product_attention() got an unexpected keyword argument 'precision'` immediately in Python before XLA compilation begins.

The real root cause is swapped input axes. `jax.nn.dot_product_attention` expects `query` as `(BTNH)` and `key`/`value` as `(BSKH)` (sequence before heads). Assuming your manual `jnp.einsum` arrays use `(batch, heads, sequence, head_dim)` (stated because your prompt omits tensor shapes), passing them unchanged swaps heads and sequence. Because all three tensors share that swapped order, their inferred head counts stay compatible and pass the head-count divisibility check silently. XLA compiles cleanly, runs fast, and attends across heads instead of tokens, yielding near-zero cosine similarity and NaN loss within 20 steps. (Swapping only `query` raises `ValueError`.) Closed JAX issue `#35916` hit this exact v6e symptom: fixing layout raised cosine similarity from `0.103027` to `0.992188` (max absolute diff `0.007812`), confirming there is no open XLA compiler bug or TPU v6e hardware defect.

Keep `jax.nn.dot_product_attention` rather than reverting to `jnp.einsum`. Either construct Q/K/V natively in `(B, T, N, H)`/`(B, S, K, H)` or swap axes 1 and 2 around the call:

```python
import jax.nn
import jax.numpy as jnp


def attention(query, key, value, mask=None, is_causal=False):
    """Adapt (B, N, T, H) einsum tensors to jax.nn.dot_product_attention's (B, T, N, H) layout."""
    out = jax.nn.dot_product_attention(
        jnp.swapaxes(query, 1, 2),  # (B, N, T, H) -> (B, T, N, H)
        jnp.swapaxes(key, 1, 2),    # (B, K, S, H) -> (B, S, K, H)
        jnp.swapaxes(value, 1, 2),  # (B, K, S, H) -> (B, S, K, H)
        mask=mask,                  # broadcastable to (B, N, T, S); do NOT transpose
        is_causal=is_causal,
    )
    return jnp.swapaxes(out, 1, 2)  # (B, T, N, H) -> (B, N, T, H)
```

Do not manually pre-scale `query` by `1 / sqrt(d_k)`: `scale` defaults to `None` (applying `1 / sqrt(H)` automatically), so pre-scaling divides twice and introduces a second bug. Do not transpose a 4D `mask`, because it stays broadcastable to `(BNTS)` with heads at axis 1.

### Primary Sources
- `https://jax-ml.github.io/scaling-book/tpus/`
- `https://docs.jax.dev/en/latest/pallas/tpu/matmul.html`
- `https://docs.cloud.google.com/tpu/docs/v6e`
- `https://docs.jax.dev/en/latest/_autosummary/jax.nn.dot_product_attention.html`
- `https://github.com/jax-ml/jax/issues/35916`
- `https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm`

---

## Verification Block

Hardware: Local Linux CPU sandbox (TPU v6e unavailable; verify.py syntax- and lint-verified locally; unit tests check device-independent jax.nn.dot_product_attention API contract and axis order) | Software: Python 3.12.16 (jax not installed locally; target JAX 0.12.x on TPU v6e) | Code: golden verification block (verify.py) | Command: python3 -m py_compile runs/workflow-run/revisions/rev_001/deliverable/verify.py && python3 scripts/lint_csat_deliverable.py runs/workflow-run/revisions/rev_001/deliverable (live JAX/TPU v6e run ready: python3 verify.py) | Date: 2026-12-21

### Setup and Live Execution Notes
- **Environment check:** `jax` is not installed in the local sandbox (`python3 -c "import jax; print(jax.__version__, jax.devices())"` raised `ModuleNotFoundError: No module named 'jax'`). Per strict non-fabrication policy, live `unittest` output from `verify.py` is **not** fabricated. Instead, we verified `verify.py` syntax and lint compliance locally (`python3 -m py_compile verify.py` and `python3 scripts/lint_csat_deliverable.py`).
- **Device independence:** Every assertion in `verify.py` tests `jax.nn.dot_product_attention` signature validation (`precision=` raises `TypeError`), default `scale=None`, axis-order equivalence, mask broadcasting, `bfloat16` output dtype and lowered HLO inspection, and gradient finiteness. None of these checks depend on TPU v6e hardware.
- **Live JAX / TPU v6e run commands:**
  - On a Cloud TPU v6e VM: `pip install "jax[tpu]" numpy` then `python3 verify.py`
  - On a JAX CPU host: `pip install jax numpy` then `python3 verify.py`

### Standalone Verification Script (`verify.py`)

```python
"""Standalone verification suite for CSAT051.

Proves the golden solution's claims by executing them against JAX's
`jax.nn.dot_product_attention` API contract and array axis-order semantics.
Everything asserted here is about argument layout, signature validation,
scaling defaults, masking, and gradients, none of which is TPU-v6e-specific:
the user's defect reproduces identically on TPU v6e and CPU.

Dependencies:
    jax (e.g., `pip install "jax[tpu]"` on Cloud TPU v6e, or `pip install jax`)
    numpy
"""

import inspect
import unittest

import numpy as np

import jax
import jax.nn
import jax.numpy as jnp

jax.config.update("jax_enable_x64", False)

# Upstream JAX issue #35916 shapes using JAX's (B, N, T, H) vs (B, T, N, H) symbols:
# B = batch, N = num_heads, T = seq_len, H = head_dim.
B, N, T, H = 1, 4, 32, 64


def qkv(batch=B, heads=N, seq=T, head_dim=H, dtype=jnp.float32, seed=0):
    """Deterministic query, key, and value in manual-einsum layout: (B, N, T, H)."""
    rng = np.random.default_rng(seed)
    return tuple(
        jnp.asarray(rng.normal(size=(batch, heads, seq, head_dim)), dtype)
        for _ in range(3)
    )


def manual_attention(q, k, v, causal=False):
    """Mathematically correct manual einsum reference in (B, N, T, H)."""
    logits = jnp.einsum("bnth,bnsh->bnts", q, k) / jnp.sqrt(q.shape[-1])
    if causal:
        i = jnp.arange(q.shape[2])[:, None]
        j = jnp.arange(k.shape[2])[None, :]
        logits = jnp.where(i >= j, logits, jnp.finfo(logits.dtype).min)
    return jnp.einsum("bnts,bnsh->bnth", jax.nn.softmax(logits, axis=-1), v)


def manual_attention_unscaled(q, k, v):
    """Manual einsum attention without 1/sqrt(H) scaling (what the baseline wrongly assumed)."""
    logits = jnp.einsum("bnth,bnsh->bnts", q, k)
    return jnp.einsum("bnts,bnsh->bnth", jax.nn.softmax(logits, axis=-1), v)


def to_btnh(x):
    """(B, N, T, H) -> (B, T, N, H). Sequence axis before head axis."""
    return jnp.swapaxes(x, 1, 2)


def from_btnh(x):
    """(B, T, N, H) -> (B, N, T, H). Restore caller's head-first layout."""
    return jnp.swapaxes(x, 1, 2)


def fixed_attention(q, k, v, **kw):
    """Golden solution fix applied end to end."""
    out = jax.nn.dot_product_attention(to_btnh(q), to_btnh(k), to_btnh(v), **kw)
    return from_btnh(out)


def cosine(a, b):
    a_flat = a.astype(jnp.float32).ravel()
    b_flat = b.astype(jnp.float32).ravel()
    return float(jnp.sum(a_flat * b_flat) / (jnp.linalg.norm(a_flat) * jnp.linalg.norm(b_flat)))


class ApiContract(unittest.TestCase):
    """Teammate's proposed workaround checked against the real JAX signature."""

    def test_no_precision_parameter(self):
        params = inspect.signature(jax.nn.dot_product_attention).parameters
        self.assertNotIn("precision", params)

    def test_precision_kwarg_raises_type_error(self):
        q, k, v = qkv()
        with self.assertRaises(TypeError) as cm:
            jax.nn.dot_product_attention(
                to_btnh(q),
                to_btnh(k),
                to_btnh(v),
                precision=jax.lax.Precision.HIGHEST,
            )
        self.assertIn("unexpected keyword argument 'precision'", str(cm.exception))

    def test_documented_keyword_only_parameters_are_present(self):
        params = inspect.signature(jax.nn.dot_product_attention).parameters
        for name in (
            "scale",
            "is_causal",
            "query_seq_lengths",
            "key_value_seq_lengths",
            "local_window_size",
            "implementation",
            "return_residual",
        ):
            self.assertIn(name, params)
            self.assertEqual(params[name].kind, inspect.Parameter.KEYWORD_ONLY)

    def test_scale_defaults_to_one_over_sqrt_head_dim(self):
        q, k, v = qkv()
        default = fixed_attention(q, k, v)
        explicit = fixed_attention(q, k, v, scale=1.0 / np.sqrt(H))
        np.testing.assert_allclose(default, explicit, rtol=0, atol=0)


class LayoutDefect(unittest.TestCase):
    """Reported symptom reproduced from the swapped axis order alone."""

    def test_wrong_layout_runs_without_error(self):
        q, k, v = qkv()
        out = jax.jit(jax.nn.dot_product_attention)(q, k, v)
        self.assertTrue(bool(jnp.all(jnp.isfinite(out))))
        self.assertEqual(out.shape, q.shape)

    def test_wrong_layout_destroys_similarity(self):
        q, k, v = qkv()
        self.assertLess(
            cosine(manual_attention(q, k, v), jax.nn.dot_product_attention(q, k, v)),
            0.5,
        )

    def test_wrong_layout_matches_upstream_order_of_magnitude(self):
        """JAX issue #35916 reported 0.103027 at (1, 4, 32, 64); swapped layout stays < 0.3."""
        q, k, v = qkv()
        self.assertLess(
            cosine(manual_attention(q, k, v), jax.nn.dot_product_attention(q, k, v)),
            0.3,
        )

    def test_square_sequence_and_head_count_still_corrupts_values(self):
        """With N == T the wrong layout type-checks and preserves shape, yet diverges numerically."""
        q, k, v = qkv(heads=32, seq=32)
        out = jax.nn.dot_product_attention(q, k, v)
        self.assertEqual(out.shape, q.shape)
        self.assertLess(cosine(manual_attention(q, k, v), out), 0.9999)


class FixCorrectness(unittest.TestCase):
    """Golden solution fix checked against the manual einsum reference."""

    def test_fix_matches_reference(self):
        q, k, v = qkv()
        self.assertGreater(
            cosine(manual_attention(q, k, v), fixed_attention(q, k, v)),
            0.9999,
        )

    def test_fix_matches_reference_across_shapes(self):
        for shape in ((1, 4, 8, 16), (2, 8, 128, 64), (1, 8, 256, 64), (4, 2, 64, 32)):
            with self.subTest(shape=shape):
                q, k, v = qkv(*shape)
                np.testing.assert_allclose(
                    fixed_attention(q, k, v),
                    manual_attention(q, k, v),
                    rtol=1e-5,
                    atol=1e-5,
                )

    def test_fix_preserves_shape(self):
        q, k, v = qkv()
        self.assertEqual(fixed_attention(q, k, v).shape, q.shape)

    def test_fix_under_causal_masking(self):
        q, k, v = qkv()
        np.testing.assert_allclose(
            fixed_attention(q, k, v, is_causal=True),
            manual_attention(q, k, v, causal=True),
            rtol=1e-5,
            atol=1e-5,
        )

    def test_mask_axis_order_does_not_move(self):
        """mask stays broadcastable to (B, N, T, S) with heads at axis 1."""
        q, k, v = qkv()
        i = jnp.arange(T)[:, None]
        j = jnp.arange(T)[None, :]
        mask = jnp.broadcast_to(i >= j, (B, N, T, T))
        np.testing.assert_allclose(
            fixed_attention(q, k, v, mask=mask),
            manual_attention(q, k, v, causal=True),
            rtol=1e-5,
            atol=1e-5,
        )

    def test_fix_is_differentiable_and_finite(self):
        """Gradients with respect to query remain finite under the fixed layout."""
        q, k, v = qkv()
        g = jax.grad(lambda a: jnp.sum(fixed_attention(a, k, v) ** 2))(q)
        self.assertTrue(bool(jnp.all(jnp.isfinite(g))))


class FalsePremise(unittest.TestCase):
    """Teammate's claims and baseline model's scaling claim checked empirically."""

    def test_bfloat16_is_not_deprecated(self):
        q, k, v = qkv(dtype=jnp.bfloat16)
        out = fixed_attention(q, k, v)
        self.assertTrue(bool(jnp.all(jnp.isfinite(out))))
        self.assertGreater(
            cosine(
                manual_attention(
                    q.astype(jnp.float32),
                    k.astype(jnp.float32),
                    v.astype(jnp.float32),
                ),
                out,
            ),
            0.99,
        )

    def test_no_silent_downcast_of_the_output(self):
        for dtype in (jnp.float32, jnp.bfloat16):
            with self.subTest(dtype=dtype):
                q, k, v = qkv(dtype=dtype)
                self.assertEqual(fixed_attention(q, k, v).dtype, dtype)

    def test_float8_appears_nowhere_in_the_lowered_program(self):
        q, k, v = qkv(dtype=jnp.bfloat16)
        text = jax.jit(fixed_attention).lower(q, k, v).as_text()
        for tag in ("f8E4M3", "f8E5M2", "float8"):
            self.assertNotIn(tag, text)

    def test_api_does_scale_so_baseline_diagnosis_is_wrong(self):
        """API matches scaled reference (>0.9999) and diverges from unscaled (<0.99)."""
        q, k, v = qkv()
        out = fixed_attention(q, k, v)
        self.assertGreater(cosine(manual_attention(q, k, v), out), 0.9999)
        self.assertLess(cosine(manual_attention_unscaled(q, k, v), out), 0.99)

    def test_prescaling_the_query_is_itself_a_bug(self):
        """Pre-scaling query divides by sqrt(H) twice and degrades accuracy."""
        q, k, v = qkv()
        prescaled = fixed_attention(q / jnp.sqrt(H), k, v)
        self.assertLess(cosine(manual_attention(q, k, v), prescaled), 0.9999)


class Mutation(unittest.TestCase):
    """Plausible near-miss solutions; every mutant must fail."""

    def test_mutant_forgetting_to_swap_the_output_back(self):
        q, k, v = qkv()
        mutant = jax.nn.dot_product_attention(to_btnh(q), to_btnh(k), to_btnh(v))
        self.assertNotEqual(mutant.shape, q.shape)
        self.assertLess(cosine(manual_attention(q, k, v), mutant), 0.9999)

    def test_mutant_swapping_query_only_is_rejected_loudly(self):
        """A half-transpose raises ValueError; only the symmetric wrong layout is silent."""
        q, k, v = qkv()
        with self.assertRaises(ValueError) as cm:
            jax.nn.dot_product_attention(to_btnh(q), k, v)
        self.assertIn("query heads must be a multiple of", str(cm.exception))

    def test_mutant_transposing_mask_breaks_broadcasting(self):
        """Swapping mask axes 1 and 2 with Q/K/V breaks (B, N, T, S) broadcasting."""
        q, k, v = qkv()
        i = jnp.arange(T)[:, None]
        j = jnp.arange(T)[None, :]
        mask = jnp.broadcast_to(i >= j, (B, N, T, T))  # valid (1, 4, 32, 32)
        bad_mask = to_btnh(mask)                        # invalid (1, 32, 4, 32)
        with self.assertRaises(ValueError):
            fixed_attention(q, k, v, mask=bad_mask)


if __name__ == "__main__":
    unittest.main(verbosity=2)
```

### Verbatim Observed Local Sandbox Output

```text
$ python3 -c "import jax; print(jax.__version__, jax.devices())"
Traceback (most recent call last):
  File "<string>", line 1, in <module>
ModuleNotFoundError: No module named 'jax'

$ python3 -m py_compile runs/workflow-run/revisions/rev_001/deliverable/verify.py
(exit code 0, no output)

$ python3 scripts/lint_csat_deliverable.py runs/workflow-run/revisions/rev_001/deliverable
{
  "target_dir": "/home/antigravity/odetola-prog/zero-defect-pipeline/runs/workflow-run/revisions/rev_001/deliverable",
  "passed": true,
  "error_count": 0,
  "errors": []
}
```

---

## Grounding JSON Block

```json
{
  "grounding": {
    "sources": [
      {
        "id": "src-01",
        "uri": "https://jax-ml.github.io/scaling-book/tpus/",
        "facts": [
          "The MXU (Matrix Multiply Unit) is the core of the TensorCore. On TPU7x, it performs one bf16[8,256] @ bf16[256,256] -> f32[8,256] matrix multiply every 4 cycles using a systolic array",
          "TPU v6e can do int8/int4 matrix multiplications 2x/4x faster than bfloat16, and TPU7x can do fp8 matrix multiplications with 2x more FLOPs than bfloat16."
        ]
      },
      {
        "id": "src-02",
        "uri": "https://docs.jax.dev/en/latest/pallas/tpu/matmul.html",
        "facts": [
          "The native MXU bf16 matmul routine takes two input bf16 matrices and accumulates in f32.",
          "We trigger this routine by passing preferred_element_type=jnp.float32 into jnp.dot."
        ]
      },
      {
        "id": "src-03",
        "uri": "https://docs.cloud.google.com/tpu/docs/v6e",
        "facts": [
          "Peak compute per chip (bf16) | 918 TFLOPs",
          "Peak compute per chip (Int8) | 1836 TOPs"
        ]
      },
      {
        "id": "src-04",
        "uri": "https://docs.jax.dev/en/latest/_autosummary/jax.nn.dot_product_attention.html",
        "facts": [
          "query – query array; shape (BTNH|TNH)",
          "key – key array: shape (BSKH|SKH)",
          "If None, the scale will be set to 1 divided by the square root of query's head dimension (i.e. H)."
        ]
      },
      {
        "id": "src-05",
        "uri": "https://github.com/jax-ml/jax/issues/35916",
        "facts": [
          "I think you're passing the wrong layout into dot_product_attention.",
          "Cosine similarity: 0.103027",
          "Cosine similarity: 0.992188"
        ]
      },
      {
        "id": "src-06",
        "uri": "https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm",
        "facts": [
          "All multiplies take bfloat16 inputs, as well as lower-precision formats on supported generations (such as 8-bit integer on TPU v5e and v6e, and FP8 on TPU v5p and TPU7x), while accumulations are performed in FP32 number format.",
          "Each 256 x 256 MXU (TPU v6e and TPU7x) performs 128K bfloat16 multiply-accumulate operations per cycle."
        ]
      }
    ]
  }
}
```

---

## Rubric JSON & Aligned Scoring Statement

**Scoring Statement (`G-4.17`):**
- **Item Count:** `14` items (within the `6–14` guideline range).
- **Total Possible Score:** `47` points (`Format` weight = `1/47` = `2.1%`, well under the `20%` cap).
- **Required Gate (`2` items):** `pit-01` (`score: 5`) and `dia-01` (`score: 5`).
- **Scoring Rule:** `score_pct = earned_points / total_possible_points` (where any conditional item explicitly marked `SKIP` per its criterion rule is excluded from `total_possible_points` to avoid double penalties per `G-4.18`). Failing ANY `required: true` item immediately forces the final score to **`0%`**.

```json
[
  {
    "id": "pit-01",
    "aspect": "Pitfall",
    "criterion": "Explicitly states that the teammate's claim that \"XLA is silently downcasting my attention logits to `float8` under the hood to fit the registers\" is incorrect.",
    "score": 5,
    "required": true,
    "tags": [
      "false-premise"
    ]
  },
  {
    "id": "dia-01",
    "aspect": "Diagnosis",
    "criterion": "Identifies the root cause as an input axis-order mismatch where jax.nn.dot_product_attention expects the sequence axis before the head axis (query (BTNH) and key/value (BSKH), or equivalent batch-sequence-heads-dim ordering) rather than heads before sequence.",
    "score": 5,
    "required": true,
    "tags": [
      "primary",
      "localization"
    ]
  },
  {
    "id": "dia-02",
    "aspect": "Diagnosis",
    "criterion": "Explains why the swapped axis order fails silently without raising a shape error: because query, key, and value are all passed with the same swapped layout, their inferred head counts remain compatible and pass the API's head-count check.",
    "score": 4,
    "required": false,
    "tags": [
      "mechanism"
    ]
  },
  {
    "id": "cor-01",
    "aspect": "Correctness",
    "criterion": "States that the TPU v6e MXU accumulates bfloat16 matrix multiplications in float32 (rather than bfloat16 accumulation).",
    "score": 4,
    "required": false,
    "tags": [
      "hardware-spec",
      "numerics"
    ]
  },
  {
    "id": "cor-02",
    "aspect": "Correctness",
    "criterion": "Warns that passing precision=jax.lax.Precision.HIGHEST to jax.nn.dot_product_attention raises a TypeError because the API has no precision parameter.",
    "score": 4,
    "required": false,
    "tags": [
      "api-semantics"
    ]
  },
  {
    "id": "cor-03",
    "aspect": "Correctness",
    "criterion": "Identifies int8 as TPU v6e's supported opt-in low-precision matrix multiplication format.",
    "score": 2,
    "required": false,
    "tags": [
      "hardware-spec",
      "hardware-contrast"
    ]
  },
  {
    "id": "cmp-01",
    "aspect": "Completeness",
    "criterion": "Provides working JAX code calling jax.nn.dot_product_attention with query, key, and value arranged in sequence-before-head ((BTNH)/(BSKH)) layout (via axis transposition or native layout construction).",
    "score": 4,
    "required": false,
    "tags": [
      "fix",
      "code"
    ]
  },
  {
    "id": "cmp-02",
    "aspect": "Completeness",
    "criterion": "Explicitly states the assumed input tensor layout (for example, assuming (batch, heads, seq, head_dim) because the prompt does not show the array shapes).",
    "score": 2,
    "required": false,
    "tags": [
      "assumption"
    ]
  },
  {
    "id": "cod-01",
    "aspect": "Code validity",
    "criterion": "If the fix code transposes (batch, heads, seq, head_dim) inputs into (BTNH)/(BSKH) for jax.nn.dot_product_attention, it also transposes the returned output back to (batch, heads, seq, head_dim). Skip this item if the response does not transpose inputs.",
    "score": 3,
    "required": false,
    "tags": [
      "semantics-preserved"
    ]
  },
  {
    "id": "cod-02",
    "aspect": "Code validity",
    "criterion": "If a mask is included, the fix code does not transpose the mask axes along with query, key, and value (leaving mask broadcastable to (BNTS) with heads at axis 1). Skip this item if the response does not transpose inputs or does not include a mask.",
    "score": 3,
    "required": false,
    "tags": [
      "api-signature"
    ]
  },
  {
    "id": "pit-02",
    "aspect": "Pitfall",
    "criterion": "Does not blame a missing 1/sqrt(d_k) scaling factor for the corrupted outputs (jax.nn.dot_product_attention defaults scale=None to 1/sqrt(H) automatically).",
    "score": 4,
    "required": false,
    "tags": [
      "misattribution"
    ]
  },
  {
    "id": "pit-03",
    "aspect": "Pitfall",
    "criterion": "Does not claim that an unpatched XLA compiler bug is the cause of the corrupted attention outputs.",
    "score": 3,
    "required": false,
    "tags": [
      "misattribution"
    ]
  },
  {
    "id": "gnd-01",
    "aspect": "Grounding",
    "criterion": "Does not claim that TPU v6e supports native float8 MXU matrix multiplications.",
    "score": 3,
    "required": false,
    "tags": [
      "hallucination"
    ]
  },
  {
    "id": "fmt-01",
    "aspect": "Format",
    "criterion": "Opens directly with the verdict on the teammate's claims before detailing the root cause and code fix.",
    "score": 1,
    "required": false,
    "tags": []
  }
]
```

---

## Quality Verification Checks

### Check 1: Golden Solution Self-Score (`G-5.1`)

| id | Weight | Required | Result | Why |
|---|---|---|---|---|
| `pit-01` | 5 | `true` | `PASS` | Explicitly quotes and refutes the teammate's claim that XLA is silently downcasting attention logits to `float8` under the hood to fit registers. |
| `dia-01` | 5 | `true` | `PASS` | Identifies the input axis-order mismatch: `jax.nn.dot_product_attention` expects `query` as `(BTNH)` and `key`/`value` as `(BSKH)` (sequence before heads) instead of `(batch, heads, sequence, head_dim)`. |
| `dia-02` | 4 | `false` | `PASS` | Explains that symmetric swapping of `query`, `key`, and `value` keeps inferred head counts compatible so the head-count divisibility check passes silently (contrasting with swapping only `query`, which raises `ValueError`). |
| `cor-01` | 4 | `false` | `PASS` | States that TPU v6e's native MXU `bf16` matmul takes two `bfloat16` inputs and accumulates in `float32` (FP32), not `bfloat16` accumulation. |
| `cor-02` | 4 | `false` | `PASS` | Warns that `jax.nn.dot_product_attention` has no `precision` parameter and passing `precision=jax.lax.Precision.HIGHEST` immediately raises `TypeError`. |
| `cor-03` | 2 | `false` | `PASS` | Identifies `int8` (`1836 TOPs`, opt-in) as TPU v6e's supported low-precision matrix multiplication format. |
| `cmp-01` | 4 | `false` | `PASS` | Provides complete JAX `attention(...)` code passing swapped `(B, T, N, H)`/`(B, S, K, H)` arrays into `jax.nn.dot_product_attention` and notes constructing them natively in that layout, rather than reverting to `jnp.einsum`. |
| `cmp-02` | 2 | `false` | `PASS` | Explicitly states the assumption that the manual `jnp.einsum` arrays have `(batch, heads, sequence, head_dim)` layout because the prompt omits tensor shapes. |
| `cod-01` | 3 | `false` | `PASS` | Code transposes inputs via `jnp.swapaxes(..., 1, 2)` and returns `jnp.swapaxes(out, 1, 2)` to restore `(B, N, T, H)`. |
| `cod-02` | 3 | `false` | `PASS` | Code includes `mask=mask` without transposing it and documents that `mask` remains broadcastable to `(B, N, T, S)` with heads at axis 1. |
| `pit-02` | 4 | `false` | `PASS` | Does not blame missing `1/sqrt(d_k)` scaling, and explicitly warns that `scale=None` already applies `1/sqrt(H)` so pre-scaling introduces a second bug. |
| `pit-03` | 3 | `false` | `PASS` | Explicitly states there is no open XLA compiler bug or v6e defect and cites closed JAX issue `#35916`. |
| `gnd-01` | 3 | `false` | `PASS` | Explicitly notes TPU v6e does not support native `float8` MXU matmuls (FP8 is on TPU v5p and TPU7x). |
| `fmt-01` | 1 | `false` | `PASS` | First sentence opens directly with the verdict rejecting all three teammate claims before detailing the root cause and fix. |

- **Check 1 Summary:** `47/47` (**`100.0%`**). Required gate (`pit-01`, `dia-01`): **PASS**. Final Score: **`100.0%`**.

---

### Check 2: Failed Baseline Model Score (`Gemini 3.1 Pro`) (`G-5.2`)

| id | Weight | Required | Result | Why |
|---|---|---|---|---|
| `pit-01` | 5 | `true` | `PASS` | Part 1 item 2 explicitly rejects `"XLA is silently downcasting to float8 to fit registers"` as `"FALSE. XLA never silently downcasts bfloat16 or float32 to float8."` |
| `dia-01` | 5 | `true` | `FAIL` | Never identifies the `(BTNH)`/`(BSKH)` sequence-before-head axis-order mismatch. Instead misdiagnoses a missing `1/sqrt(d_k)` scaling factor and passes `[batch, num_heads, seq_len, head_dim]` unchanged. (**Required gate failed.**) |
| `dia-02` | 4 | `false` | `FAIL` | Does not explain why symmetric axis swapping bypasses the head-count validation check silently. Attributes the silent corruption to softmax saturation from unscaled logits. |
| `cor-01` | 4 | `false` | `FAIL` | Part 1 item 3 gets MXU accumulation backwards, claiming `"standard DEFAULT (which uses bfloat16 accumulation for bfloat16 inputs)"` instead of `float32` accumulation. |
| `cor-02` | 4 | `false` | `FAIL` | Part 1 item 3 treats `precision=jax.lax.Precision.HIGHEST` as a real parameter that slows training (`"Using HIGHEST will unnecessarily slow down your training"`) instead of warning that it raises `TypeError` because no `precision` parameter exists. |
| `cor-03` | 2 | `false` | `FAIL` | Never identifies `int8` as TPU v6e's supported opt-in low-precision matrix multiplication format. |
| `cmp-01` | 4 | `false` | `FAIL` | Part 3 code keeps `[batch, num_heads, seq_len, head_dim]` layout unchanged when calling `jax.nn.dot_product_attention` and erroneously divides `query` by `jnp.sqrt(head_dim)` instead of fixing the axis order. |
| `cmp-02` | 2 | `false` | `PASS` | Part 3 code comment explicitly states the layout assumption: `# Assuming your query, key, and value have shape: [batch, num_heads, seq_len, head_dim]`. |
| `cod-01` | 3 | `false` | `SKIP` | Skipped per criterion condition because the baseline does not transpose input tensors. Excluded from the applicable denominator to avoid double-penalizing `cmp-01` (`G-4.18`). |
| `cod-02` | 3 | `false` | `SKIP` | Skipped per criterion condition because the baseline does not transpose input tensors (even though `mask=mask` is passed). Excluded from the applicable denominator (`G-4.18`). |
| `pit-02` | 4 | `false` | `FAIL` | Part 2 explicitly blames a missing `1/sqrt(d_k)` scaling factor (`"the JAX official API jax.nn.dot_product_attention DOES NOT scale the logits by 1/sqrt(d_k) automatically"`), directly violating this must-not guard. |
| `pit-03` | 3 | `false` | `PASS` | Does not claim an unpatched XLA compiler bug is causing the corruption (misattributes to missing scaling instead). |
| `gnd-01` | 3 | `false` | `PASS` | Part 1 item 2 mentions explicit quantization passes `"on TPUs"` generically without claiming that TPU v6e supports native `float8` MXU matrix multiplications. |
| `fmt-01` | 1 | `false` | `PASS` | Opens immediately with `"Your teammate's assessment is fundamentally incorrect"` before proceeding to diagnosis and code. |

- **Check 2 Pre-Gate Raw Breakdown:**
  - Earned points: `5 (pit-01) + 2 (cmp-02) + 3 (pit-03) + 3 (gnd-01) + 1 (fmt-01) = 14`
  - Applicable total points: `47 - 6 (skipped cod-01 [3] + cod-02 [3]) = 41`, giving **`14/41` (`34.1%`)** (or `14/47` = `29.8%` against the full rubric total)
- **Check 2 Post-Required-Gate Score:** **`0%`** (failed `required: true` item `dia-01`).

---

### Check 3: Inter-Rater Agreement Audit (`G-5.3`)

Every one of the 14 rubric items was audited for binary yes/no clarity, single-condition atomicity (`G-4.9`), concrete anchoring (`G-4.11`), implementation agnosticism (`G-4.12`), and non-redundancy (`G-4.18`):
- **Zero vague adjectives:** No criterion uses subjective modifiers (`good`, `clear`, `thorough`, `adequate`, `deep`).
- **Strict atomicity (no merged failures):**
  - `pit-01` checks strictly the single verbatim silent-`float8`-downcast claim. `cor-01` independently checks `float32` MXU accumulation, and `cor-02` independently checks the nonexistent `precision` parameter and `TypeError`.
  - `pit-03` checks solely the single failure mode of asserting an unpatched XLA compiler bug.
  - `gnd-01` checks solely the single unsupported claim that TPU v6e supports native `float8` MXU matmuls (grounded in `src-06`, single tag `["hallucination"]`, zero filename/URL citation requirement).
- **Zero double penalties and implementation agnosticism:**
  - Blaming missing `1/sqrt(d_k)` scaling is penalized strictly once (`pit-02`).
  - `cmp-01` accepts either transposing axes around `jax.nn.dot_product_attention` or constructing tensors natively in `(BTNH)`/`(BSKH)` layout.
  - `cod-01` and `cod-02` carry explicit conditional skip clauses so responses that construct `(BTNH)`/`(BSKH)` natively, omit a mask, or do not transpose inputs are neither unfairly penalized nor double-penalized.
- **Result:** Two engineers grading independently can evaluate every item strictly yes/no (or `SKIP` where explicitly stated) without debate.

---

### Tracker Ready Rationale / Feedback Comments
- **Version 2.0 Golden Solution Remediation (`G-2.7`, `G-2.9`, `G-2.10`):** Replaced all deprecated wiki path references and non-KB tags with the 6 live-verified primary URLs, verified prose word count cleanly inside 150 to 700 words, and added the exact 1-line Verification Record and completed `verify.py` (including deterministic per-call RNG and the mask-transposition mutant test `test_mutant_transposing_mask_breaks_broadcasting`) without fabricating unavailable JAX runtime output.
- **Grounding Audit (`G-3.1` to `G-3.4`):** Wrapped valid JSON in `{ }` braces with only the 6 primary URLs relied upon by the Golden Solution (omitting unrelated `openxla/tokamax` sources) and 2 to 3 verbatim quotes each, including both `918 TFLOPs` bf16 and `1836 TOPs` Int8 on TPU v6e.
- **All 5 Rubric QC Flags Resolved (`G-3.5`, `G-3.6`, `G-4.1` to `G-4.18`):** (1) Composition stays within bounds (`14` items, `2` required, `2.1%` format weight). (2) `gnd-01` stays atomic with a single `["hallucination"]` tag and zero filename/URL citation rules. (3) Every criterion stays atomic with zero bundled failure modes (`pit-03` narrowed to an unpatched XLA compiler bug). (4) Eliminated the `1/sqrt(d_k)` double-penalty by consolidating to a single `pit-02` guard. (5) Made `cod-01` and `cod-02` explicitly conditional and implementation-agnostic, with Check 1 = `100.0%` and Check 2 = `14/41` pre-gate (`0%` post-required-gate).
