import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu.splash_attention import (
    splash_attention_kernel as splash,
    splash_attention_mask as mask_lib,
)

config = splash.SplashConfig(
    block_q=1024,
    block_kv=2048,
    block_kv_compute=1024,
    block_q_dkv=2048,
    block_kv_dkv=2048,
    block_kv_dkv_compute=256,
    # Either of these triggers the crash independently:
    q_layout=splash.QKVLayout.SEQ_MINOR,   # HEAD_DIM_MINOR works
    k_layout=splash.QKVLayout.HEAD_DIM_MINOR,
    v_layout=splash.QKVLayout.SEQ_MINOR,   # HEAD_DIM_MINOR works
    use_experimental_scheduler=True,        # False works (if layouts are also default)
    dq_reduction_steps=3,
)

batch, num_heads, num_kv_heads, seq_len, head_dim = 4, 8, 2, 4096, 256
mask = mask_lib.CausalMask(shape=(seq_len, seq_len))
kernel = splash.make_splash_mha_single_device(mask, config=config)

key = jax.random.PRNGKey(0)
k1, k2, k3 = jax.random.split(key, 3)
scale = head_dim ** -0.5
q = jax.random.normal(k1, (batch, num_heads, seq_len, head_dim), dtype=jnp.bfloat16) * scale
k = jax.random.normal(k2, (batch, num_kv_heads, seq_len, head_dim), dtype=jnp.bfloat16) * scale
v = jax.random.normal(k3, (batch, num_kv_heads, seq_len, head_dim), dtype=jnp.bfloat16) * scale

f = jax.jit(jax.vmap(kernel))
grad_fn = jax.jit(jax.grad(lambda q, k, v: f(q, k, v).mean(), argnums=(0, 1, 2)))
dq, dk, dv = grad_fn(q, k, v)  # crashes here
