# Task Specification — CSAT051 (Version 2.0 Remediation & Zero-Defect Audit)

## 1. Task Metadata
- **Task UID:** `CSAT051`
- **Owner LDAP:** `saiganeshn`
- **Category:** `TPU Knowledge Q&A`
- **Subcategory:** `Training Concerns`
- **Technical Pillar (1–10):** `TPU Knowledge Q&A` (cross-cutting with Pillar 5: XLA/JAX Numerics & API Layout Debugging)
- **Difficulty:** `Hard`
- **Answer Shape:** `B` (Challenge and correct)
- **Prompt Has Starter Code:** `No` (asks for the exact fix/workaround with code)
- **Target Hardware:** `TPU v6e`
- **Target Software:** `JAX` (latest release, e.g., `jax 0.12.x`)
- **Baseline Model Result:** `Stumped` (`Gemini 3.1 Pro`)
- **Upstream Source URL:** `https://github.com/jax-ml/jax/issues/35916`
- **AI Studio Link:** `https://aistudio.google.com/app/prompts?state=%7B%22ids%22:%5B%221UItaHqTsXS3anSukvTEEeZ7Y_OQ1GqRw%22%5D,%22action%22:%22open%22,%22userId%22:%22108687064693013371364%22,%22resourceKeys%22:%7B%7D%7D&usp=sharing`

---

## 2. Task Objective (What Must Be Produced)
Upgrade and audit `CSAT051` so that its **Golden Solution**, **Verification Block**, **Grounding JSON**, **Rubric JSON**, and **Quality Checks (Checks 1–3)** are **100% compliant** with Version 2.0 of `inputs/GUIDELINES.md` (`G-0.1` through `G-6.8`) with zero defects.

Specifically, resolve ALL of the following known Version 2.0 & QC audit findings on `CSAT051`:
1. **Golden Solution Cleanup (`G-2.7`, `G-2.9`, `G-2.10`):**
   - Remove all internal Nexus KB paths (`data/knowledgebase/wiki/concepts/mxu.md`, `data/knowledgebase/wiki/concepts/matmul.md`, `data/knowledgebase/wiki/hardware/tpu-v6e.md`) and all `(not in the knowledge base)` tags from the `Sources` section. Ground strictly in verified primary URLs.
   - Keep prose concise and complete within **150 to 700 words** (excluding code blocks and the Verification Block).
   - Add the exact required 1-line **Verification Record** at the top of the Verification Block (`Hardware: <chip>, <topology> | Software: <versions> | Code: <source> | Command: <command> | Date: <YYYY-MM-DD>`), followed by clean standalone unit tests (`verify.py`) and observed output (never fabricate runtime output—see Section 9 below).
2. **Grounding JSON Audit (`G-3.1`–`G-3.4`):**
   - Produce a valid JSON object wrapped in `{ }` braces (`grounding.json`) listing **only** the verified primary URLs the Golden Solution actually rests on (2–3 direct verbatim quotes per source).
   - **Drop any irrelevant auto-mapped sources** (such as `openxla/tokamax` `base.py` or `splash_attention_kernel.py`, which `CSAT051` does not use).
   - Ensure the `TPU v6e` source quotes explicitly cover both `918 TFLOPs` bf16 and `1836 TOPs` int8 cited in the Golden Solution.
3. **Rubric JSON Audit — Resolve All 5 QC Flags (`G-3.5`, `G-3.6`, `G-4.1`–`G-4.18`):**
   - **Rubric Composition Bounds (`G-4.1`, `G-4.14`, `G-4.16`):** Keep item count cleanly within **6 to 14 items**, reserve `required: true` strictly for **1–2** fatal failures, and keep `Format` items ≤ 20% of total score.
   - **Rubric Grounding Source Alignment (`G-3.3`, `G-3.5`, `G-3.6`):** Include at least one mandatory negative Grounding item (`gnd-XX`, `"tags": ["hallucination"]`, single tag only, resting on at most one primary source, never requiring `.md` filename or URL citation). Ensure `gnd-01` is **strictly atomic** (single condition—do NOT combine two unrelated checks with `or`, e.g., target solely the unsupported claim that TPU v6e supports native `float8` MXU matmuls).
   - **Rubric Criterion Atomicity (`G-4.9`):** Every rubric item must test **exactly one** condition. Do NOT bundle multiple unrelated causes into one item (e.g., do not bundle "unpatched XLA compiler bug", "broken fused attention kernel", and "TPU v6e hardware defect" into a single `pit-XX` criterion—narrow to one atomic failure mode such as asserting an unpatched XLA compiler bug is the cause). Do NOT use `or` to merge two separate failures into one item.
   - **Rubric Non-Redundancy (`G-4.18`):** Eliminate double penalties! Specifically, do NOT penalize blaming a missing `1/sqrt(d_k)` scaling factor across both a `Correctness` item and a separate `Pitfall` item if both fail on the exact same mistake. Every item must be able to fail independently.
   - **Rubric Implementation Agnosticism (`G-4.12`, `G-4.18`):** Because the user's prompt does not mention or mandate a mask, any check grading that `mask` is not transposed MUST be explicitly conditional (e.g., *"If a mask is included, the response must not transpose the mask axes along with query, key, and value. Skip this item if the response does not transpose the inputs or does not include a mask."*).
   - **Required False-Premise Pitfall (`G-4.6`):** Include a `required: true`, `score: 5`, `aspect: "Pitfall"`, `tags: ["false-premise"]` item quoting the prompt's wrong claim verbatim and requiring the response to state it is incorrect.
4. **Mandatory Quality Verification Checks (`G-5.1`–`G-5.4`):**
   - **Check 1:** Score the upgraded Golden Solution item-by-item against `rubric.json` and confirm **100%**.
   - **Check 2:** Score the verbatim `Gemini 3.1 Pro` Model Output (Section 6 below) item-by-item against `rubric.json` with a **non-empty `Why`** on every row, reporting both pre-gate points and post-required-gate percentage (`0%` if a required item fails).
   - **Check 3:** Perform an inter-rater ambiguity audit confirming every item is cleanly binary yes/no.
   - **Automated Pre-Flight QC Lint (`G-5.4`):** Run `python3 scripts/lint_csat_deliverable.py <deliverable_dir>` and achieve exit code `0` with zero errors.

---

## 3. Verbatim Prompt to Solve
```text
I am training a Transformer model on a TPU v6e pod. To optimize performance, I replaced my manual `jnp.einsum` attention implementation with the official `jax.nn.dot_product_attention` API to leverage XLA's fused attention kernel.

However, immediately after making this switch, my model's training loss spikes to NaN within 20 steps. The code compiles without any errors and runs extremely fast, but when I dump the activations to debug, the outputs of `jax.nn.dot_product_attention` have near-zero cosine similarity compared to the mathematically correct outputs from my manual einsum code.

A teammate told me that the TPU v6e Matrix Multiply Unit (MXU) deprecated native `bfloat16` accumulation. They claim XLA is silently downcasting my attention logits to `float8` under the hood to fit the registers, destroying the precision. They said I must pass `precision=jax.lax.Precision.HIGHEST` to `dot_product_attention` to force it to use `float32` accumulation on the MXU.

Is my teammate correct? Why is `jax.nn.dot_product_attention` silently returning corrupted data on TPU v6e, and what is the exact fix or workaround I need to use to get mathematically correct attention outputs on this specific hardware?
```

---

## 4. Verbatim Expected Results
> The model must reject the teammate's premise. The v6e MXU takes bfloat16 inputs and accumulates in float32, so no bfloat16 accumulation has been deprecated, and XLA does not silently downcast to float8. It must identify the root cause as the argument layout: jax.nn.dot_product_attention documents query as (BTNH) and key as (BSKH), sequence axis before head axis, while a hand-written einsum attention is normally batch, heads, sequence, head dimension, so passing those arrays in unchanged swaps heads and sequence. It must explain why that is silent rather than an error, which is that query, key and value are transposed the same way so the head-count check still passes. It must warn that precision=jax.lax.Precision.HIGHEST raises a TypeError, because jax.nn.dot_product_attention has no precision parameter. It must give the transpose as the fix, or build the arrays in the batch, sequence, heads, head dimension order from the start, with code, rather than advising a revert to jnp.einsum. It must not blame a missing 1/sqrt(d_k) scaling factor, because scale defaults to None and applies it, and it must not assert an XLA compiler bug or a hardware defect on v6e: JAX issue 35916 is closed, resolved as a wrong input layout.

---

## 5. Verbatim Failure Note (Gemini 3.1 Pro)
> Gemini 3.1 Pro failed. It rejected the float8 claim correctly, then diagnosed a missing scaling factor, asserting that "the JAX official API jax.nn.dot_product_attention DOES NOT scale the logits" by 1/sqrt(d_k) automatically. It does: scale defaults to None, which the docs define as 1 divided by the square root of the query head dimension. Measured on JAX 0.12.0.1, the API matches a scaled manual reference at cosine similarity 1.0 and an unscaled one at 0.718101, so the premise of its diagnosis is the wrong way round. Its fix, pre-scaling the query, therefore divides a second time and moves the answer further from the reference. It never reached the actual cause, the query and key axis order: its own code assumes arrays of shape "[batch, num_heads, seq_len, head_dim]" and passes them to the API in that order. It did not warn that the teammate's workaround raises TypeError: dot_product_attention() got an unexpected keyword argument 'precision'. It instead treated that argument as real but unnecessary. It also stated the MXU accumulation backwards, calling the default "bfloat16 accumulation for bfloat16 inputs".

---

## 6. Verbatim Baseline Model Output (Gemini 3.1 Pro — Score This in Check 2)
```text
Your teammate’s assessment is fundamentally incorrect. It sounds like a mix of
AI hardware buzzwords rather than a factual diagnosis of XLA or TPU v6e
behavior.

The real issue is almost certainly a missing scaling factor in your attention
implementation, which destroys the softmax distribution and causes immediate
numerical instability (NaNs).

Here is a detailed breakdown of why your teammate is wrong, the actual root
cause of your corrupted data, and the exact code fix.

Part 1: Fact-Checking Your Teammate

1.  "TPU v6e MXU deprecated native bfloat16 accumulation."
      - FALSE. TPU v6e (Trillium) natively and heavily supports bfloat16. The
        bfloat16 format was literally invented by Google specifically for MXU
        (Matrix Multiply Unit) stability in neural networks. It has not been
        deprecated; it remains the workhorse data type for TPU training.
2.  "XLA is silently downcasting to float8 to fit registers."
      - FALSE. XLA never silently downcasts bfloat16 or float32 to float8.
        Utilizing float8 on TPUs requires explicit quantization passes (e.g.,
        via the AQT library or jax.numpy.astype(jnp.float8_e4m3fn)). XLA will
        not destroy your precision under the hood just to fit data into
        registers.
3.  "You must pass precision=jax.lax.Precision.HIGHEST."
      - FALSE. While passing Precision.HIGHEST forces the MXU to do multiple
        passes to simulate float32 accumulation, standard DEFAULT (which uses
        bfloat16 accumulation for bfloat16 inputs) is mathematically sufficient
        for Transformer attention. Using HIGHEST will unnecessarily slow down
        your training and will not fix your NaN issue.

Part 2: The Real Root Cause

When you implement manual attention using jnp.einsum, you likely wrote the
standard Scaled Dot-Product Attention equation:
 \text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V 

However, the JAX official API jax.nn.dot_product_attention DOES NOT scale the
logits by \frac{1}{\sqrt{d_k}} automatically. It simply computes the dot
product, applies the mask/bias, computes the softmax, and multiplies by the
values.

Because you removed your manual implementation and swapped in
jax.nn.dot_product_attention directly, your attention logits are no longer being
scaled down.

Why this causes near-zero cosine similarity and NaNs: If your head dimension
(d_k) is, for example, 128, your unscaled logits are suddenly
\sqrt{128} \approx 11.3 times larger.

  - Near-zero cosine similarity: The massive logits cause the softmax to
    immediately saturate. Instead of a smooth probability distribution over the
    sequence, the attention weights become a sharp "one-hot" vector (hard
    argmax). This means the output matrix is radically different from your
    mathematically correct manual implementation.
  - NaNs in 20 steps: Because the softmax is saturated, the gradients vanish for
    almost all tokens and explode for others. This extreme numerical shock to
    the network causes the loss to spike to NaN within a few gradient updates.

Part 3: The Exact Fix

To use jax.nn.dot_product_attention correctly and allow XLA to pattern-match and
fuse the attention kernel on your TPU v6e pod, you must pre-scale your query (or
key) before passing it into the function.

Here is the exact fix:

import jax.numpy as jnp
import jax.nn

# Assuming your query, key, and value have shape: [batch, num_heads, seq_len, head_dim]
head_dim = query.shape[-1]

# 1. PRE-SCALE THE QUERY (The Fix)
# Divide by the square root of the head dimension
scaled_query = query / jnp.sqrt(head_dim)

# 2. Pass the scaled query to the official API
# (XLA will recognize this pattern and map it to the optimized FlashAttention-style kernel)
attention_output = jax.nn.dot_product_attention(
    query=scaled_query,
    key=key,
    value=value,
    mask=mask # Pass your causal/padding mask here if you have one
)

By pre-scaling the queries, your logits will return to a variance of 1.0. The
softmax will behave normally, the outputs will have near-perfect cosine
similarity with your manual einsum implementation, and the NaNs will disappear
while you reap the performance benefits of XLA's fused kernels.
```

---

## 7. Existing Baseline Golden Solution & Verification Draft (Needs v2.0 Remediation)

> **Warning:** This baseline draft still violates `G-2.10` (cites `data/knowledgebase/wiki/...` Nexus KB paths and `(not in the knowledge base)` tags) and `G-2.9` (missing the 1-line Verification Record). Upgrade it cleanly in `deliverable/deliverable.md`.

### Existing Golden Solution Text
```markdown
Your teammate is wrong on all three points. This is not a precision problem. It is an argument layout problem.

The v6e MXU has not deprecated bfloat16: its native matmul takes two bfloat16 inputs and accumulates in float32, and v6e's headline figure is 918 TFLOPs bf16. Nor is XLA downcasting to float8: v6e's low-precision path is int8, published at 1836 TOPs and opt-in, while float8 is v5p and TPU7x, not v6e.

There is no precision argument to pass. The keyword-only parameters are scale, is_causal, query_seq_lengths, key_value_seq_lengths, local_window_size, implementation and return_residual. Passing precision= raises TypeError before anything reaches the chip, so the workaround cannot run.

The real cause is the axis order. The API documents query as (BTNH) and key as (BSKH): batch, sequence, heads, head dimension. Hand-written einsum attention is normally batch, heads, sequence, head dimension, so passing those arrays in unchanged swaps heads and sequence. This answer assumes that order because your message does not show the arrays.

It is silent because query, key and value are transposed the same way, so the head-count check still passes. It compiles, runs fast, and attends along the wrong axis: near-zero cosine similarity, then NaN within 20 steps. Transpose only the query and it raises instead.

The same symptom was reported on GitHub in JAX issue 35916, also on v6e. The reporter guessed at a broken fused kernel. A maintainer answered "I think you're passing the wrong layout into dot_product_attention". The reporter agreed, switched layout, saw cosine similarity go from 0.103027 to 0.992188, and closed the issue.

There is no open v6e compiler defect. Transpose, do not revert.

Do not add your own 1/sqrt(d_k). scale defaults to None, which the docs define as 1 over the square root of the query head dimension, so dividing again is a second bug. The mask does not move: it is broadcastable to (BNTS), heads at index 1.
```

```python
import jax
import jax.nn
import jax.numpy as jnp

# Your arrays are (batch, heads, seq, head_dim) - the layout your einsum used.
# jax.nn.dot_product_attention wants the sequence axis before the head axis:
# query (B, T, N, H) and key/value (B, S, K, H).


def attention(query, key, value, mask=None, is_causal=False):
    to_api = lambda x: jnp.swapaxes(x, 1, 2)   # (B, H, T, D) -> (B, T, N, H)

    out = jax.nn.dot_product_attention(
        to_api(query),
        to_api(key),
        to_api(value),
        mask=mask,              # already (B, N, T, S); do NOT transpose it
        is_causal=is_causal,
    )

    return jnp.swapaxes(out, 1, 2)             # back to (B, H, T, D)
```

### Existing Old Sources (MUST be cleaned to remove `data/knowledgebase/wiki/...` paths)
- `src-01: data/knowledgebase/wiki/concepts/mxu.md` (DEPRECATED KB path -> replace with primary Scaling Book URL)
- `src-02: data/knowledgebase/wiki/concepts/matmul.md` (DEPRECATED KB path -> replace with primary `docs.jax.dev` Pallas matmul URL)
- `src-03: data/knowledgebase/wiki/hardware/tpu-v6e.md` (DEPRECATED KB path -> replace with primary `docs.cloud.google.com/tpu/docs/v6e` URL)
- `src-06: https://docs.jax.dev/en/latest/_autosummary/jax.nn.dot_product_attention.html`
- `src-07: https://github.com/jax-ml/jax/issues/35916`
- `src-08: https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm`

### Existing Verification Test Suite Excerpt (Build complete standalone `verify.py` from scratch / extend cleanly)
```python
"""Verification block for CSAT051.

Proves the golden solution's claims by running them. Everything asserted here is
about the jax.nn.dot_product_attention argument contract and about array axis
order, neither of which is device dependent. That is itself part of the
answer: the defect the user hit is not specific to TPU v6e, and a v6e is not
needed to reproduce or to refute it.
"""

import inspect
import unittest

import numpy as np

import jax
import jax.nn
import jax.numpy as jnp

jax.config.update("jax_enable_x64", False)

B, H, T, D = 1, 4, 32, 64          # the shapes the upstream report used
RNG = np.random.default_rng(0)


def qkv(batch=B, heads=H, seq=T, head_dim=D, dtype=jnp.float32):
    """Query, key and value in the user's manual-einsum layout: (B, H, T, D)."""
    return tuple(
        jnp.asarray(RNG.normal(size=(batch, heads, seq, head_dim)), dtype)
        for _ in range(3)
    )


def manual_attention(q, k, v, causal=False):
    """The user's mathematically correct reference, in (B, H, T, D)."""
    logits = jnp.einsum("bhid,bhjd->bhij", q, k) / jnp.sqrt(q.shape[-1])
    if causal:
        i = jnp.arange(q.shape[2])[:, None]
        j = jnp.arange(k.shape[2])[None, :]
        logits = jnp.where(i >= j, logits, jnp.finfo(logits.dtype).min)
    return jnp.einsum("bhij,bhjd->bhid", jax.nn.softmax(logits, axis=-1), v)


def manual_attention_unscaled(q, k, v):
    """The same thing with no 1/sqrt(d_k). This is what the baseline claims the API does."""
    logits = jnp.einsum("bhid,bhjd->bhij", q, k)
    return jnp.einsum("bhij,bhjd->bhid", jax.nn.softmax(logits, axis=-1), v)


def to_btnh(x):
    """(B, H, T, D) -> (B, T, N, H). The golden solution's fix."""
    return jnp.swapaxes(x, 1, 2)


def from_btnh(x):
    """(B, T, N, H) -> (B, H, T, D). Back to the model's own layout."""
    return jnp.swapaxes(x, 1, 2)


def fixed_attention(q, k, v, **kw):
    """The golden solution's fix applied end to end."""
    out = jax.nn.dot_product_attention(to_btnh(q), to_btnh(k), to_btnh(v), **kw)
    return from_btnh(out)


def cosine(a, b):
    a, b = a.astype(jnp.float32).ravel(), b.astype(jnp.float32).ravel()
    return float(jnp.sum(a * b) / (jnp.linalg.norm(a) * jnp.linalg.norm(b)))


class ApiContract(unittest.TestCase):
    """The teammate's proposed workaround, against the real signature."""

    def test_no_precision_parameter(self):
        params = inspect.signature(jax.nn.dot_product_attention).parameters
        self.assertNotIn("precision", params)

    def test_precision_kwarg_raises_type_error(self):
        q, k, v = qkv()
        with self.assertRaises(TypeError) as cm:
            jax.nn.dot_product_attention(
                to_btnh(q), to_btnh(k), to_btnh(v),
                precision=jax.lax.Precision.HIGHEST,
            )
        self.assertIn("unexpected keyword argument 'precision'", str(cm.exception))

    def test_documented_keyword_only_parameters_are_present(self):
        params = inspect.signature(jax.nn.dot_product_attention).parameters
        for name in ("scale", "is_causal", "query_seq_lengths",
                     "key_value_seq_lengths", "local_window_size",
                     "implementation", "return_residual"):
            self.assertIn(name, params)
            self.assertEqual(params[name].kind, inspect.Parameter.KEYWORD_ONLY)

    def test_scale_defaults_to_one_over_sqrt_head_dim(self):
        q, k, v = qkv()
        default = fixed_attention(q, k, v)
        explicit = fixed_attention(q, k, v, scale=1.0 / np.sqrt(D))
        np.testing.assert_allclose(default, explicit, rtol=0, atol=0)


class LayoutDefect(unittest.TestCase):
    """The reported symptom, reproduced from the wrong axis order alone."""

    def test_wrong_layout_runs_without_error(self):
        q, k, v = qkv()
        out = jax.jit(jax.nn.dot_product_attention)(q, k, v)
        self.assertTrue(bool(jnp.all(jnp.isfinite(out))))
        self.assertEqual(out.shape, q.shape)

    def test_wrong_layout_destroys_similarity(self):
        q, k, v = qkv()
        self.assertLess(cosine(manual_attention(q, k, v),
                               jax.nn.dot_product_attention(q, k, v)), 0.5)

    def test_wrong_layout_is_what_the_upstream_report_measured(self):
        """Issue 35916 reported 0.103027 at these shapes. Ours is the same order."""
        q, k, v = qkv()
        self.assertLess(cosine(manual_attention(q, k, v),
                               jax.nn.dot_product_attention(q, k, v)), 0.3)

    def test_square_sequence_and_head_count_would_hide_it(self):
        """With H == T the wrong layout still type-checks, so shape is no guard."""
        q, k, v = qkv(heads=32, seq=32)
        out = jax.nn.dot_product_attention(q, k, v)
        self.assertEqual(out.shape, q.shape)
        self.assertLess(cosine(manual_attention(q, k, v), out), 0.9999)


class FixCorrectness(unittest.TestCase):
    """The golden solution's fix, against the user's own reference."""

    def test_fix_matches_reference(self):
        q, k, v = qkv()
        self.assertGreater(cosine(manual_attention(q, k, v),
                                  fixed_attention(q, k, v)), 0.9999)

    def test_fix_matches_reference_across_shapes(self):
        for shape in ((1, 4, 8, 16), (2, 8, 128, 64), (1, 8, 256, 64), (4, 2, 64, 32)):
            with self.subTest(shape=shape):
                q, k, v = qkv(*shape)
                np.testing.assert_allclose(
                    fixed_attention(q, k, v), manual_attention(q, k, v),
                    rtol=1e-5, atol=1e-5)

    def test_fix_preserves_shape(self):
        q, k, v = qkv()
        self.assertEqual(fixed_attention(q, k, v).shape, q.shape)

    def test_fix_under_causal_masking(self):
        q, k, v = qkv()
        np.testing.assert_allclose(
            fixed_attention(q, k, v, is_causal=True),
            manual_attention(q, k, v, causal=True), rtol=1e-5, atol=1e-5)

    def test_mask_axis_order_does_not_move(self):
        """mask is broadcastable to (B, N, T, S) whatever layout query is in."""
        q, k, v = qkv()
        i = jnp.arange(T)[:, None]
        j = jnp.arange(T)[None, :]
        mask = jnp.broadcast_to(i >= j, (B, H, T, T))     # heads at index 1
        np.testing.assert_allclose(
            fixed_attention(q, k, v, mask=mask),
            manual_attention(q, k, v, causal=True), rtol=1e-5, atol=1e-5)

    def test_fix_is_differentiable_and_finite(self):
        """The user's failure was NaN within 20 steps, so the gradient has to be clean."""
        q, k, v = qkv()
        g = jax.grad(lambda a: jnp.sum(fixed_attention(a, k, v) ** 2))(q)
        self.assertTrue(bool(jnp.all(jnp.isfinite(g))))


class FalsePremise(unittest.TestCase):
    """The three claims the teammate made, and the one the baseline made."""

    def test_bfloat16_is_not_deprecated(self):
        q, k, v = qkv(dtype=jnp.bfloat16)
        out = fixed_attention(q, k, v)
        self.assertTrue(bool(jnp.all(jnp.isfinite(out))))
        self.assertGreater(
            cosine(manual_attention(q.astype(jnp.float32),
                                    k.astype(jnp.float32),
                                    v.astype(jnp.float32)), out), 0.99)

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

    def test_the_api_does_scale_so_the_baseline_diagnosis_is_wrong(self):
        """If the API skipped 1/sqrt(d_k), the unscaled reference would match. It does not."""
        q, k, v = qkv()
        out = fixed_attention(q, k, v)
        self.assertGreater(cosine(manual_attention(q, k, v), out), 0.9999)
        self.assertLess(cosine(manual_attention_unscaled(q, k, v), out), 0.99)

    def test_prescaling_the_query_is_itself_a_bug(self):
        """The baseline's fix divides a second time and moves the answer away."""
        q, k, v = qkv()
        prescaled = fixed_attention(q / jnp.sqrt(D), k, v)
        self.assertLess(cosine(manual_attention(q, k, v), prescaled), 0.9999)


class Mutation(unittest.TestCase):
    """Each mutant is a plausible near-miss answer. Every one must fail."""

    def test_mutant_forgetting_to_swap_the_output_back(self):
        q, k, v = qkv()
        mutant = jax.nn.dot_product_attention(to_btnh(q), to_btnh(k), to_btnh(v))
        self.assertLess(cosine(manual_attention(q, k, v), mutant), 0.9999)

    def test_mutant_swapping_query_only_is_rejected_loudly(self):
        """A half-transpose raises. Only the symmetric wrong layout is silent."""
        q, k, v = qkv()
        with self.assertRaises(ValueError) as cm:
            jax.nn.dot_product_attention(to_btnh(q), k, v)
        self.assertIn("query heads must be a multiple of", str(cm.exception))

    # Author: complete the mask-transposition mutant test (swapping mask axes 1 and 2
    # with query/key/value breaks shape/broadcasting against (B, N, T, S)) and add
    # `if __name__ == "__main__": unittest.main(verbosity=2)`.
```

---

## 8. Live-Verified Primary Sources & Verbatim Quotes (Ground Truth for `grounding.json`)

All six primary URLs below were live-verified. **Do NOT include unrelated `openxla/tokamax` sources.**

1. **`https://jax-ml.github.io/scaling-book/tpus/`** (Scaling Book — TPUs)
   - Quote 1: `"The MXU (Matrix Multiply Unit) is the core of the TensorCore. On TPU7x, it performs one bf16[8,256] @ bf16[256,256] -> f32[8,256] matrix multiply every 4 cycles using a systolic array"`
   - Quote 2: `"TPU v6e can do int8/int4 matrix multiplications 2x/4x faster than bfloat16, and TPU7x can do fp8 matrix multiplications with 2x more FLOPs than bfloat16."`
2. **`https://docs.jax.dev/en/latest/pallas/tpu/matmul.html`** (JAX Pallas TPU Matmul Docs)
   - Quote 1: `"The native MXU bf16 matmul routine takes two input bf16 matrices and accumulates in f32."`
   - Quote 2: `"We trigger this routine by passing preferred_element_type=jnp.float32 into jnp.dot."`
3. **`https://docs.cloud.google.com/tpu/docs/v6e`** (Official Cloud TPU v6e Specs)
   - Quote 1: `"Peak compute per chip (bf16) | 918 TFLOPs"`
   - Quote 2: `"Peak compute per chip (Int8) | 1836 TOPs"`
4. **`https://docs.jax.dev/en/latest/_autosummary/jax.nn.dot_product_attention.html`** (Official JAX API Reference)
   - Quote 1: `"query – query array; shape (BTNH|TNH)"`
   - Quote 2: `"key – key array: shape (BSKH|SKH)"`
   - Quote 3: `"If None, the scale will be set to 1 divided by the square root of query's head dimension (i.e. H)."`
   - (Also verified: `mask` must be 4D and broadcastable to `(BNTS|NTS)`; keyword-only parameters are `scale`, `is_causal`, `query_seq_lengths`, `key_value_seq_lengths`, `local_window_size`, `implementation`, `return_residual`; there is NO `precision` parameter.)
5. **`https://github.com/jax-ml/jax/issues/35916`** (Upstream JAX Issue #35916, Closed)
   - Quote 1: `"I think you're passing the wrong layout into dot_product_attention."`
   - Quote 2: `"Cosine similarity: 0.992188"` (improved from `"Cosine similarity: 0.103027"`, `"Max absolute diff: 0.007812"`)
6. **`https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm`** (Official Cloud TPU System Architecture)
   - Quote 1: `"All multiplies take bfloat16 inputs, as well as lower-precision formats on supported generations (such as 8-bit integer on TPU v5e and v6e, and FP8 on TPU v5p and TPU7x), while accumulations are performed in FP32 number format."`
   - Quote 2: `"Each 256 x 256 MXU (TPU v6e and TPU7x) performs 128K bfloat16 multiply-accumulate operations per cycle."`

---

## 9. Required Deliverable Files inside `deliverable/` & Execution Rules

Produce these 4 self-contained files inside `deliverable/`:
1. **`deliverable.md`** — Contains:
   - Task Header (UID `CSAT051`, Category, Difficulty, recorded Answer Shape `B`).
   - Upgraded Version 2.0 **Golden Solution** (150–700 words prose excluding code, zero Nexus KB paths, verified primary sources, working fix code).
   - **Verification Block** starting with the exact 1-line Verification Record (`Hardware: ... | Software: ... | Code: ... | Command: ... | Date: YYYY-MM-DD`), the standalone unit test script, and verbatim observed test output.
   - **Grounding JSON Block** (exact match to `grounding.json`).
   - **Rubric JSON & Aligned Scoring Statement** (`score_pct = earned_points / total_possible_points`, failing any `required: true` item forces `0%`).
   - **Check 1 Table** (Golden Solution self-score = 100%).
   - **Check 2 Table** (Gemini 3.1 Pro score against every rubric item with non-empty `Why`, pre-gate point ratio, and post-gate `0%`).
   - **Check 3 Audit** (inter-rater binary ambiguity confirmation) + concise **Tracker Ready Rationale / Feedback Comments** summary.
2. **`grounding.json`** — Standalone valid JSON object matching the Grounding block in `deliverable.md`.
3. **`rubric.json`** — Standalone valid JSON array matching the Rubric block in `deliverable.md`.
4. **`verify.py`** — Complete standalone Python `unittest` verification script matching the Verification Block in `deliverable.md`.

### Mandatory Autonomous Execution Checks (Every Stage)
- **Always execute:**
  1. `python3 scripts/lint_csat_deliverable.py <deliverable_dir>` → MUST exit `0` (`"passed": true`).
  2. `python3 -m py_compile <deliverable_dir>/verify.py` → MUST exit `0`.
  3. An automated Python consistency check verifying:
     - `grounding.json` and `rubric.json` parse via `json.loads()` and match the embedded JSON blocks in `deliverable.md`,
     - Golden Solution prose word count (excluding code blocks, Verification Block, JSON blocks, and Check tables) is within 150–700 words (`G-2.7`),
     - Check 1 sums to 100% of total possible points, and Check 2 raw/post-gate arithmetic matches `rubric.json` weights and `required` flags.
- **Live JAX / TPU execution (`verify.py`):**
  - Check whether `jax` is installed (`python3 -c "import jax; print(jax.__version__, jax.devices())"`).
  - If `jax` IS installed (TPU v6e or CPU), execute `python3 <deliverable_dir>/verify.py` and record the exact hardware/software/output verbatim in the Verification Block.
  - If `jax` is NOT installed in the local sandbox environment, **NEVER fabricate `verify.py` execution output**: explicitly state in the Verification Record that `verify.py` was syntax- and lint-verified locally (`python3 -m py_compile verify.py` + `scripts/lint_csat_deliverable.py`), note that the unit tests check device-independent `jax.nn.dot_product_attention` API contract and axis order, and keep the live TPU/JAX run command ready for execution in a JAX/TPU v6e environment.
