# Unsloth Puzzles — Tasks A (Triton NF4), B (FSDP2 + QLoRA), C (torch.compile), E (mem-efficient backprop)

**Start here: [`SUBMISSION.md`](SUBMISSION.md)** — results at a glance + the five self-contained Run-All
notebooks. This file is the rubric-by-rubric detail.

Developed and verified on a single **RTX A2000 12 GB** (Ampere); the rubric's **Tesla T4** / **2× T4**
figures were measured on Kaggle. Numbers here are what was actually measured, not extrapolated silently.

## A) Convert NF4 to Triton — [`triton_nf4.py`](triton_nf4.py)

A **single** Triton kernel does the full **double dequant** (bitsandbytes `compress_statistics=True`):
it reconstructs the nested per-64-block `absmax` on the fly
(`state2.code[absmax_u8[blk]] * state2.absmax[blk//256] + offset`) and applies the 16-entry NF4
codebook per nibble — one launch, no intermediate absmax buffer.

| rubric item | status |
|---|---|
| single Triton kernel | ✅ both dequants fused in one kernel |
| correct in f16 **and** bf16 | ✅ `assert_close` vs `bnb.dequantize_4bit` (bf16 bit-exact, fp16 within ULP) — `tests/test_triton_nf4.py` |
| cache eviction | ✅ `eviction_policy="evict_first"` on the streaming weight load |
| works in `torch.compile` | ✅ registered as a `torch.library.triton_op`; compiles `fullgraph=True` (no graph breaks) — tested |
| custom PTX asm (+3) | ✅ nibble unpack via inline PTX `bfe.u32` (`tl.inline_asm_elementwise`); matches bnb, all tests pass |
| speedup ≥ 1.15× | **Tesla T4 (rubric HW): geomean 1.20× vs Unsloth `fast_dequantize`, 1.23× vs bnb** (1.11–1.71× by shape) — [`bench_triton_nf4.py`](bench_triton_nf4.py) |

**Honest caveats on the speedup:** measured directly on the rubric hardware (**Tesla T4**) against both
baselines. Vs Unsloth's `fast_dequantize` (the literal rubric comparison): **geomean 1.20×**; vs bnb:
**1.23×** — Unsloth and bnb are near-parity on the T4 (`unsloth µs ≈ bnb µs`), so the two ratios nearly
coincide (my earlier "Unsloth is ~1.05× slower than bnb" guess didn't hold — hence measuring it). The
win is **shape-dependent**: largest on small matrices (**1.71×** vs Unsloth at 1024×4096, where
kernel-launch efficiency dominates) and **~1.11–1.13× on the large MLP matrices** — so the geomean
clears 1.15× but the big shapes individually sit just under it. On the A2000 dev card it's 1.16× vs bnb.
One subtlety mattered: `your_dequantize_nf4` used to call `float(qs.offset)`, which forces a per-call
`.item()` **host sync** (`qs.offset` is a CUDA tensor) — that dominated wall-clock and hid the kernel's
real win. Passing the offset as a device pointer (loaded in-kernel) removed it, so this is both the
speedup *and* one fewer sync per forward during training. Reproduce:

```bash
pytest tests/test_triton_nf4.py               # correctness (f16 + bf16) + torch.compile
python bench_triton_nf4.py    # speedup vs bnb (+ Unsloth if importable), any CUDA GPU
```

**On a Kaggle T4** (the rubric hardware) — open [`task_a_triton_nf4.ipynb`](task_a_triton_nf4.ipynb) and
Run All (self-contained, outputs embedded), or a one-cell `curl | bash`:

```bash
curl -sSL https://raw.githubusercontent.com/pjordanandrsn/unsloth-puzzles/main/run_kaggle_triton.sh | bash
```

Prefix with `WITH_UNSLOTH=1` (i.e. `curl … | WITH_UNSLOTH=1 bash`) to also install Unsloth and benchmark
against its `fast_dequantize` for the exact rubric comparison.

## B) FSDP2 + QLoRA — [`fsdp2_qlora_sft.py`](fsdp2_qlora_sft.py) + [`fsdp2_config.yaml`](fsdp2_config.yaml)

A single transformers-native script (`SFTTrainer`) launched under an FSDP2 accelerate config. Two
things make FSDP2 + bnb-NF4 actually shard: `bnb_4bit_quant_storage=<bf16/fp16>` (so the packed
weights live in a shardable dtype) and **no** `device_map` (FSDP2 places the model).

**What was verified here (single A2000):** [`_validate_fsdp2.py`](_validate_fsdp2.py) runs FSDP2
`fully_shard` in a single-rank group over a tiny Llama (SmolLM2-135M), 4-bit + LoRA:

```
[fsdp2] wrapped 30 decoder layers + root; offload=CPU, mp=bf16
[fsdp2] trainable=4,884,480 (base-trainable params=0)
[fsdp2] losses=[13.63, 13.32, 13.48, 13.22, 13.22, 13.15]  finite=True  learned=True
        lora_has_grad=True  base_has_grad=False
RESULT: PASS — FSDP2 shards + trains a 4-bit QLoRA model (only LoRA learns)
```

i.e. FSDP2's parameter flattening/sharding + **CPU offload + bf16 mixed precision + activation
checkpointing** all accept the bnb-4-bit + LoRA params, and only the adapters learn — the part that
normally breaks. This is world_size=1, so it does not test cross-rank comms.

**Confirmed on 2× T4 (Kaggle).** `fsdp2_qlora_sft.py` was run end-to-end on a Kaggle **2× T4** box via
[`run_kaggle.sh`](run_kaggle.sh): the single-GPU reference **and** the 2× T4 FSDP2 + QLoRA job both
train Llama-3.2-3B to completion, FSDP2 shards the bnb-4-bit base + LoRA across both cards (Gloo/NCCL
comms up, only the adapters learn), and the two converge to the same final loss. (Default is 3B so the
single-GPU reference fits one 16 GB T4; the recipe is identical for 8B on a ≥24 GB card or with FSDP
CPU-offload loading.)

**Equivalence, done honestly.** The two legs are compared with the **global batch held constant** —
`per_device_bs × grad_accum × world_size` — so the script divides `grad_accum` by `world_size` (4→2 on
2 GPUs) and both legs then consume the **same tokens per optimizer step**. Step-for-step loss is *not*
expected to be bit-identical under data-parallel FSDP2: the `DistributedSampler` reshards examples
across ranks, and the cross-rank gradient all-reduce sums in a different (non-deterministic) float
order than single-GPU accumulation. Equivalence is therefore shown by **(a)** identical tokens/step
across legs, **(b)** closely-tracking loss curves with no systematic drift, and **(c)** final
`train_loss` agreement within a few percent. `run_kaggle.sh` prints the `step / single / fsdp2` table
and `MAX_ABS_LOSS_DIFF`. (An initial run left `grad_accum` un-scaled, so the 2× leg trained a 2×-larger
global batch — its per-step losses sampled a different data schedule; the `//world_size` scaling above
is what makes the per-step comparison apples-to-apples.)

**Measured (Kaggle 2× T4, Llama-3.2-3B, 20 steps, bf16).** With the global batch matched, `num_tokens`
is **identical per step** across both legs and the loss curves track tightly:

| metric | value |
|---|---|
| per-step loss diff — max / mean / median | **0.028** / 0.008 / 0.005 |
| final `train_loss` — single vs FSDP2 | 1.718 vs 1.724 (**0.35 %**) |
| tokens/step, single vs FSDP2 | identical (802, 1527, 2099, … on both legs) |
| wall-clock | 12.0 s/step (1× T4) → 8.0 s/step (2× T4), ~1.5× faster |

The un-matched-batch first run reported `MAX_ABS_LOSS_DIFF = 0.54`; matching the global batch drops it
**~19× to 0.028** — confirming the earlier gap was the doubled-batch data-schedule artifact, not a
sharding error. (Sample rows, single / fsdp2: step 1 `2.251 / 2.272`, step 10 `1.695 / 1.697`, step 20
`1.214 / 1.220`.) The residual ~0.028 is cross-rank all-reduce float-order noise — bf16 mixed precision,
CPU parameter offload, activation checkpointing, and transformer-layer auto-wrap are all active.

**Ready-to-run.** One Kaggle cell (2× T4, Internet on) — installs deps, runs both legs, prints the
equivalence table:

```bash
curl -sSL https://raw.githubusercontent.com/pjordanandrsn/unsloth-puzzles/main/run_kaggle.sh | bash
```

or the notebook [`task_b_kaggle_2xT4.ipynb`](task_b_kaggle_2xT4.ipynb) (set the accelerator to **GPU
T4 ×2**, Run All). From a shell on any 2× NVIDIA box (or a Windows machine via **WSL2** — native
Windows can't do NCCL FSDP2):

```bash
# 2x GPU
accelerate launch --config_file fsdp2_config.yaml fsdp2_qlora_sft.py
# single-GPU reference loss for equivalence
CUDA_VISIBLE_DEVICES=0 python fsdp2_qlora_sft.py --single
```

Training is in **bf16** (native on Ampere+, emulated but functional on a T4), and the YAML uses
`mixed_precision: bf16` to match — so no fp16 `GradScaler` is involved. (fp16 would crash the
single-GPU leg: its `unscale_` kernel has no bf16 implementation and this bnb-4-bit + PEFT stack
produces a bf16 gradient there.)

**Scaling to 8B (FSDP2-only, measured).** [`task_b_8b_kaggle_2xT4.ipynb`](task_b_8b_kaggle_2xT4.ipynb)
runs the same recipe on **Llama-3.1-8B** across 2× T4 — **20 steps complete, peak 12.16 GB per rank,
loss 2.02 → 1.15 (`train_loss` 1.534), 16.2 s/step**, with `num_tokens`/step identical to the 3B
schedule (the matched-global-batch discipline holds at 8B). There is **no single-GPU reference leg** —
an 8B 4-bit QLoRA load+train doesn't fit one 16 GB T4, so we don't fake one; the 3B single-vs-2×
equivalence (`MAX_ABS_LOSS_DIFF` 0.028) is the correctness anchor. Getting it to run surfaced three
measured, documented issues (see the notebook markdown): the v5 loader's full-bf16 materialization
under an explicit `device_map` (→ no `device_map` + `set_device`), the Kaggle image doing the same even
without one (→ pin `transformers==5.12.1`), and torch 2.10 × 5.12.1 leaving FSDP2-offloaded root params
on CPU (→ `offload_params: false` for 8B; the offload feature stays exercised by the 3B run). Shell
equivalent: `MODEL=NousResearch/Meta-Llama-3.1-8B SKIP_SINGLE=1 bash run_kaggle.sh`.

## C) torch.compile QLoRA, no graph breaks — [`torch_compile_qlora.py`](torch_compile_qlora.py)

Regional, **class-level** compilation via patching (never `torch.compile(model)`): each region compiles
once and the graph is reused by every layer. The 4-bit base routes through the **Task A triton_op**
(`use_part_A`) so Dynamo sees one opaque op + a GEMM instead of tracing bitsandbytes.

| rubric item | status |
|---|---|
| no graph breaks, bounded recompiles (≤30) | ✅ **0 breaks, 6 unique graphs** — asserted in-run via `torch._dynamo.utils.counters` |
| attention compiled | ✅ `LlamaAttention.forward` — **flex-attention on the T4** (measured; sdpa fallback via `USE_FLEX=0`) |
| MLP compiled | ✅ `LlamaMLP.forward` |
| layernorms compiled | ✅ `LlamaRMSNorm.forward` |
| loss compiled | ✅ TRL 1.7's chunked-CE compute (`trl.trainer.sft_trainer._chunk`) |
| uses Part A (`use_part_A`) | ✅ `Linear4bit.forward` → `experts4bit::dequantize_nf4` triton_op + `F.linear` |
| dynamic sequence length | ✅ **T4-measured with flex**: per-batch lengths varied across all 10 steps, **0 breaks / 7 graphs** (and 17/128/511 in the test) |
| loss matches non-compiled | ✅ max per-step diff **1.14e-2** (A2000) / **1.98e-2** (T4, 10 steps) — bf16 kernel-difference scale; same ~1e-2 class as Task E's bf16 controls |
| `max_autotune` Triton GEMMs | requested (`MAX_AUTOTUNE=1`) but **Inductor declined GEMM templates on the 40-SM T4** ("Not enough SMs") — honestly not earned on rubric hardware |

Measured. **T4 (flex tier, 10 steps):** 0 breaks / 7 graphs, compiled median **0.79 s/step, 5.43 GB
peak** vs eager-sdpa 0.67 s/step, 5.70 GB — compiled+flex is ~18 % *slower* on the T4 (the legs also
differ in attention impl; flex's Triton kernels fight the T4's 64 KB shared-memory limit) but leaner.
**A2000 (sdpa tier, 6 steps):** compiled **0.14 s/step, 3.94 GB** vs eager 0.16 s/step, 4.99 GB —
faster *and* leaner. Honest note: flex could not run on the A2000 at all (Inductor SM-gating), and a
first T4 attempt hit a torch-2.10-only `RecursionError` in bitsandbytes' `Params4bit.__torch_function__`
when the live 4-bit param entered a compiled region — fixed by storing the packed weight as a plain
`as_subclass(torch.Tensor)` view (zero-copy), documented in the notebook.

```bash
pytest tests/test_torch_compile_qlora.py   # Part-A parity, 0-breaks @ seq 17/128/511, compiled CE loss
USE_FLEX=0 python torch_compile_qlora.py   # compiled leg; NO_COMPILE=1 for the eager A/B
```

**On a Kaggle T4:** [`task_c_torch_compile.ipynb`](task_c_torch_compile.ipynb) — Run All.

## E) Memory-Efficient Backprop — [`memory_efficient_linear.py`](memory_efficient_linear.py)

The last-layer projection to a large vocab materializes the full `(bsz·seq, vocab)` logits — a VRAM
spike (128K-vocab fp32 logits ≈ 8 GB at bsz 4, seq 4096). `MemoryEfficientLinear` (a
`torch.autograd.Function`) computes the loss in **chunks over the token dimension** so the full logits
never exist, and — crucially — **differentiates a black-box `transformation_function` by recompute**
(`torch.autograd.grad`), **not** a hand-written derivative. That avoids the rubric's `hardcoded_gradients
⇒ 0` gate, and it's why the *same* code handles cross-entropy, MSE, and the GRPO surrogate.

| rubric item | status |
|---|---|
| ≥50 % VRAM reduction | ✅ **80.8 %** on A2000 (64K vocab); **rubric shape on T4: naive OOM (>16 GB), chunked 3.34 GB** — [`task_e_kaggle_T4.ipynb`](task_e_kaggle_T4.ipynb) |
| keep the fp32 `.float()` upcast (else score 0) | ✅ upcast kept *inside* each chunk — one chunk's fp32 logits, never all |
| CE works | ✅ loss + `grad_x`/`grad_W`/`grad_bias` `assert_close` to naive (~4e-8) |
| other functions work | ✅ generic MSE and a GRPO surrogate, same Function, allclose |
| no hardcoded gradients (else score 0) | ✅ recompute via `torch.autograd.grad` — CE→MSE→GRPO needs zero backward changes |
| dynamic chunk sizes | ✅ `n_chunks` or explicit `chunk_size`; near-equal splits, uneven handled |
| training-loss match | ✅ SmolLM2 9.8e-6 (A2000); **Llama-3.2-1B on T4: 8.82e-6** (fp32+SGD, 30 steps — bf16 divergence diagnosed + documented in the notebook) |
| GRPO memory-efficient linear (+4) | ✅ GRPO surrogate grads allclose vs naive |

Plus a drop-in `chunked_lm_head_loss(hidden, lm_head_weight, labels, chunk_size=…)` (tie-safe: grads
flow to a tied `embed_tokens.weight` once), `ignore_index=-100` handled exactly (excluded from the
mean's denominator), fp32 loss/`grad_W` accumulation, and `torch.compile` compatibility (the Function is
Dynamo's isolation boundary — forward compiles, its recompute-backward stays eager, `fullgraph=False`).

**Honest cost:** this is a memory-for-compute trade like gradient checkpointing — backward recomputes the
forward, so it runs **~1.5–1.8× slower** (measured: naive 86k tok/s vs chunked 46–58k tok/s at
`n_chunks` 4–16). Reported, not hidden.

```bash
pytest tests/test_memory_efficient_linear.py    # 16 tests: CE/MSE/GRPO grads, tying, VRAM, compile
python smoke_smollm2_ce.py                       # SmolLM2-135M naive-vs-chunked loss overlay
```
