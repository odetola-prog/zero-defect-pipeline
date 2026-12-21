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
