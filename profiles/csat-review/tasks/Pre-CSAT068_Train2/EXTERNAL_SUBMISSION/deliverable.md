# External CSAT Submission: Pre-CSAT068_Train2

## Tracker Metadata
- **UID:** `Pre-CSAT068_Train2`
- **Owner LDAP:** `igebru`
- **Category:** `Hardware profiling and debugging`
- **Subcategory:** `Compilation cache and runtime failures`
- **Date:** `(blank)`
- **Difficulty:** `Hard`
- **Has code:** `Yes`
- **Model Result:** `Stumped`
- **Source (URL / repo path):** `https://github.com/jax-ml/jax/issues/35925`
- **AI Studio Link:** `https://aistudio.google.com/app/prompts?state=%7B%22ids%22:%5B%221wogd14YVfx1domw6UNdAvOKAaOBhKqiS%22%5D,%22action%22:%22open%22,%22userId%22:%22108584834306259962778%22,%22resourceKeys%22:%7B%221wogd14YVfx1domw6UNdAvOKAaOBhKqiS%22:%220-AknxERtBcrGpidga1Qfhrw%22%7D%7D&usp=sharing`

## Prompt

```text
Needs multi-host v6e. Single-host probably won't trigger it since the scheck is about mismatched launch IDs across peers.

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

We train a GQA protein language model on v6e-16 (Trillium, 4 hosts). We ran the tokamax Splash attention benchmarking tool to tune kernel block sizes, and the tuner picked use_experimental_scheduler=True and QKVLayout.SEQ_MINOR layouts as faster. Applying that config to training crashes every time with a core halt:

Core halted unexpectedly at tag:pc TensorCoreSequencer:1:0xba
(from TensorCoreSequencer:1:0x1ea): scheck ne:
***
An unexpected peer shows up in the launch group with a different launch id
than the current group leader.

We narrowed it down to two independent triggers — either one alone is enough to crash:

use_experimental_scheduler=True (with any layout)
q_layout=SEQ_MINOR and/or v_layout=SEQ_MINOR with dq_reduction_steps=3 (with default scheduler)
Using HEAD_DIM_MINOR layouts + use_experimental_scheduler=False with the same block sizes works fine.

Trace the compilation path from jax.grad/vmap through Pallas and Mosaic to the TPU executable. Explain why use_experimental_scheduler=True can create an invalid launch-group relationship and why the failure manifests as a hardware check rather than a normal compiler error.
```

## Expected Results

Elaborating on the launch break regarding the chosen schedule, specifically "use_experiemental_scheduler=True," pinpoint the exact trigger for the launch ID mismatch following process compilation. Additional context on multihost launch ID synchronization—such as where the launch ID is seeded, whether they are synchronized across multiple hosts—would significantly aid the engineer in diagnosing the error more effectively.

## Failure Note

Given the kernel code and the error message, the key configuration and kernel figures appear correct. Enabling use_experimental_scheduler=True might disrupt cross-host agreement and trigger launch consistency checks. Is this a scheduling hazard check or a compilation error? Since the error manifests solely on multi-host launches, the model output seems otherwise correct. Nevertheless, confirmation requires comparing single-host versus multi-host (4 hosts) execution on v6e-16.

## Model Output

````markdown
# Gemini 3.7 Flash

## 1. Compilation Path Trace: From `jax.grad` to the TPU Executable

```text
jax.grad / jax.vmap
       │
       ▼
JAXpr Representation (Pallas Custom VJP & pallas_call primitives)
       │
       ▼
Pallas TPU Compiler (Grid lowering, HBM/VMEM/SMEM allocation, Memory layouts)
       │
       ▼
Mosaic MLIR Dialect (`tpu` / `mosaic` ops: DMAs, Vector/Matrix compute, Semaphores)
       │
       ▼
LLO (Low-Level Optimizer) / TPU Instruction Scheduling
       │
       ▼
TPU Machine Code & Sequencer Control Streams (VPU, MXU, DMA, TensorCore Sequencer)
```

* **JAX Frontend (`jax.grad` + `jax.vmap` + `jax.jit`):**
  * `jax.grad` inspects the custom VJP registered for `splash_attention_kernel`. It decomposes the MHA operation into forward activations and backward gradient kernels ($dQ$, $dK$, $dV$).
  * `vmap` vectorizes across the `(batch, num_heads)` dimensions, mapping them to outer grid dimensions or batched kernel invocations.
  * JAX produces a high-level JAXpr where each kernel is represented as a `pallas_call` primitive with tensor references and grid iteration spaces.
* **Pallas TPU Lowering:**
  * Pallas lowers the abstract iteration grid into physical TPU memory spaces: HBM (device memory), VMEM (Vector Memory), and SMEM (Scalar Memory).
  * It computes tiling intervals based on `SplashConfig` (`block_q`, `block_kv`, etc.) and determines sublane packing (e.g., $128 \times 128$ tiling requirements for Trillium/v6e MXUs).
  * Memory layout flags (`SEQ_MINOR` vs. `HEAD_DIM_MINOR`) determine how multidimensional tensors are strided and transposed when staged into VMEM.
* **Mosaic MLIR Pipeline:**
  * Pallas emits Mosaic dialect MLIR. Mosaic represents explicit hardware capabilities: asynchronous DMAs (`tpu.async_copy`), vector operations, matrix multiplications, barrier semaphores, and pipeline stages.
  * The scheduler (default vs. `use_experimental_scheduler=True`) performs software pipelining (overlapping DMA reads/writes with MXU compute) and loop unrolling.
* **Low-Level Optimizer (LLO) & Machine Code Generation:**
  * LLO compiles Mosaic MLIR into the binary instruction bundles for TPU v6e (Trillium).
  * A TPU v6e TensorCore consists of multiple decoupled execution units (Vector Unit, Matrix Execution Unit, DMA engine) coordinated by the TensorCore Sequencer (TCS) and Scalar Sequencer.
  * Synchronization instructions (barriers, launch IDs, and `scheck` assertions) are emitted into the sequencer stream to ensure deterministic coordination between parallel cores.

---

## 2. Launch Groups and the `scheck` Instruction on TPU v6e

On Trillium (v6e) multi-core/multi-host architectures:

* **Launch Groups & Launch IDs:** When kernels execute across multi-core clusters (or multi-host pods), operations requiring synchronized execution—such as cross-core reductions, synchronized barrier semaphores, or coordinated DMAs—are assigned a launch group and dynamically tracked via a hardware launch ID.
* **`scheck` (Sequencer Check):** `scheck` is a hardware-level sequencer assertion instruction. When a core reaches a synchronized barrier or collective step, it checks incoming synchronization tokens from peer cores against its own state (`scheck ne` checks that peer identifiers and launch tags match the expected group contract).
* **The halt:**

  ```text
  Core halted unexpectedly at tag:pc TensorCoreSequencer:1:0xba
  (from TensorCoreSequencer:1:0x1ea): scheck ne:
  An unexpected peer shows up in the launch group with a different launch id than the current group leader.
  ```

  This indicates that one core reached a rendezvous point with a distinct launch context/ID while its peer was either in a different execution epoch, had skipped the stage, or had advanced past it.

---

## 3. Root Cause of the Mismatched Launch ID

Both independent triggers alter how synchronization tokens and pipeline stages are assigned across hardware cores:

### A. `use_experimental_scheduler=True`

* **Asymmetric Software Pipelining:** The experimental scheduler aggressively unrolls loops and restructures prologue/kernel-loop/epilogue stages to maximize DMA/MXU overlap.
* **Desynchronized Barrier Progression:** When loop bounds or reduction stages across cores have uneven trip counts or asymmetric boundary handling, the experimental scheduler can schedule barrier increment/token retirement instructions differently across peers.
* One core finishes its loop and transitions to the epilogue (advancing its launch ID / sequencer epoch), while a peer is still executing an unrolled iteration expecting a synchronized handshake on the previous launch ID.

### B. `q_layout=SEQ_MINOR` / `v_layout=SEQ_MINOR` with `dq_reduction_steps=3`

* **Layout Transposition & Reduction Contention:** The Trillium MXU natively expects head dimensions packed along vector sublanes ($128$-element lanes). `SEQ_MINOR` forces extra in-register or in-VMEM transpositions during the backward pass ($dQ$ accumulation).
* **Multi-Step Reduction Desynchronization:** With `dq_reduction_steps > 1`, $dQ$ updates require multi-step atomic or semaphore-synchronized partial accumulations across tiles/cores.
* Combining `SEQ_MINOR` with non-power-of-two / odd reduction steps (`dq_reduction_steps=3`) causes the compiler's layout transformation pipeline to emit asymmetric prologue/epilogue transfer sequences across cores, creating an unaligned launch group sequence.

---

## 4. Why the Failure Manifests as a Hardware Check Rather Than a Compiler Error

* **Locally Valid, Globally Desynchronized:**
  * The Mosaic compiler and LLO optimize instruction streams on a per-core / per-block CFG (Control Flow Graph) basis.
  * Every emitted instruction (DMAs, vector ops, `scheck` assertions, and sequencer tokens) is syntactically and structurally valid within that core's local schedule.
* **Absence of Global Inter-Core State Verification:**
  * Static analysis in Mosaic does not simulate the full dynamic lockstep execution of multi-core sequencer interactions across all execution paths.
  * The compiler assumes that the generated schedule guarantees matched launch ID transitions at runtime.
* **Hardware-Enforced Fail-Safe:**
  * The `scheck` instruction is specifically designed to catch runtime race conditions, missed rendezvous, or sequencer phase shifts before they result in silent data corruption or undefined memory overwrites in HBM/VMEM.
  * When the sequencer detects that peer launch IDs do not match the group leader, the TensorCore Sequencer halts the core immediately.

---

## Summary & Workaround Recommendation

| Trigger Component | Issue | Safe Alternative |
| :--- | :--- | :--- |
| **Scheduler** | `use_experimental_scheduler=True` creates asymmetric pipeline unrolling across sequencer peers. | Set `use_experimental_scheduler=False`. |
| **Memory Layout** | `SEQ_MINOR` requires layout permutations that conflict with multi-step $dQ$ reductions (`dq_reduction_steps=3`). | Use `HEAD_DIM_MINOR` (or set `dq_reduction_steps=1` / power-of-two reduction steps if `SEQ_MINOR` is strictly required). |
````
