# Unsloth Puzzles — submission

Four puzzles (A, B, C, E), all solved and **measured**. Developed on a single RTX A2000 12 GB; the
Tesla-T4 figures the rubric cares about were measured on Kaggle (T4 for A, C and E, 2× T4 for B). Every number is stamped with its hardware, versions, date, and producing script in
[`PROVENANCE.md`](PROVENANCE.md).

## Start here — four runnable notebooks

| Task | Notebook | Runtime | Result (measured) |
|---|---|---|---|
| **A** — fused Triton NF4 kernel | [`task_a_triton_nf4.ipynb`](task_a_triton_nf4.ipynb) | GPU **T4** | **1.20× vs Unsloth `fast_dequantize`, 1.23× vs bnb** (geomean; 1.11–1.71× by shape) |
| **B** — FSDP2 + QLoRA on 2 GPUs | [`task_b_kaggle_2xT4.ipynb`](task_b_kaggle_2xT4.ipynb) | GPU **T4 ×2** | 1× vs 2× **MAX_ABS_LOSS_DIFF 0.028**, final loss 1.718 vs 1.724 (**0.35 %**) |
| **C** — torch.compile QLoRA | [`task_c_torch_compile.ipynb`](task_c_torch_compile.ipynb) | GPU **T4** | **flex-attention tier ran: 0 breaks, 7 graphs**, dynamic seq lengths; attention+MLP+norms+loss all compiled; parity 1.98e-2; leaner (5.43 vs 5.70 GB) |
| **E** — memory-efficient backprop | [`task_e_kaggle_T4.ipynb`](task_e_kaggle_T4.ipynb) | GPU **T4** | rubric shape 4×4096×128256: naive **OOM**, chunked **3.34 GB**; Llama-1B loss-match **8.82e-6** (fp32); CE/MSE/GRPO grads allclose |

Each notebook is **self-contained** (installs deps, writes the kernel/script inline — no external repo
fetch) and ships with its **captured Kaggle outputs embedded**. Open in Kaggle, set the accelerator, Run
All to reproduce. Embedded logs in the repo notebooks are lightly condensed for readability
(progress bars and repeated per-step lines elided, marked with `...`); the public Kaggle links
above carry the unedited runs.

Task B also scales to 8B — **measured**: [`task_b_8b_kaggle_2xT4.ipynb`](task_b_8b_kaggle_2xT4.ipynb)
runs Llama-3.1-8B FSDP2-only on 2× T4 (no single-GPU reference — 8B won't fit one T4; the 3B
equivalence is the anchor): 20 steps complete, **peak 12.16 GB/rank**, loss 2.02 → 1.15
(`train_loss` 1.534), tokens/step identical to the 3B schedule. Outputs embedded.

## Submission links

- **License:** [Apache-2.0](LICENSE) (per the challenge spec).
- **Public Kaggle notebooks (fully run):**
  - Task A — https://www.kaggle.com/code/pjordanandrsn/task-a-triton-nf4
  - Task B (3B equivalence) — https://www.kaggle.com/code/pjordanandrsn/task-b-fsdp2-qlora-on-2-t4
  - Task B (8B) — https://www.kaggle.com/code/pjordanandrsn/task-b-8b
  - Task C — https://www.kaggle.com/code/pjordanandrsn/task-c
  - Task E — https://www.kaggle.com/code/pjordanandrsn/notebook07f7c47c76
    *(supplementary: the superseded bf16 run cited in PROVENANCE as the bit-identical divergence
    reproduction — https://www.kaggle.com/code/pjordanandrsn/notebooke7c6683de1)*
- **Supporting work:**
  - [`experts4bit-qlora`](https://github.com/pjordanandrsn/experts4bit-qlora) — 4-bit quantization +
    QLoRA for transformers-v5 **fused MoE experts** (the [bitsandbytes #1849](https://github.com/bitsandbytes-foundation/bitsandbytes/issues/1849)
    gap): OLMoE/Qwen3-MoE/Gemma-4 loaders, expert CPU-offload that trains **Qwen3-30B-A3B on a 12 GB
    card** (peak 7.16 GB), reference-parity tests, measured methodology.
  - [bitsandbytes PR #1965](https://github.com/bitsandbytes-foundation/bitsandbytes/pull/1965) —
    `Experts4bit`, the upstream quantization primitive for fused 3-D expert stacks (38 tests, CPU+CUDA).

## Task A — [`triton_nf4.py`](triton_nf4.py)

A **single** Triton kernel does the full **double dequant** (bitsandbytes `compress_statistics=True`):
nested per-64-block `absmax` reconstructed on the fly, 16-entry NF4 codebook per nibble — one launch, no
intermediate buffer. Custom PTX (`bfe.u32`) nibble unpack; registered as a `torch.library.triton_op` so
it compiles `fullgraph=True` with no graph breaks. `your_dequantize_nf4(module)` matches the puzzle's
`test_dequantize` signature. Correctness is bit-exact vs `bnb.dequantize_4bit` (bf16) / within ULP (fp16).

## Task B — [`fsdp2_qlora_sft.py`](fsdp2_qlora_sft.py) + [`fsdp2_config.yaml`](fsdp2_config.yaml)

A transformers-native `SFTTrainer` under an FSDP2 accelerate config. `bnb_4bit_quant_storage=bf16` +
**no** `device_map` are what let FSDP2 flatten/shard the bnb-4-bit base alongside the LoRA params. FSDP2
parameter CPU offload, activation checkpointing, bf16 mixed precision, and transformer-layer auto-wrap
are all active. The global batch is held constant across launches (`grad_accum // world_size`) so the
single-GPU and 2× runs consume the same tokens per step, making the loss curves directly comparable.

## Reproduce & tests

- `pytest tests/` → **26 passed** (7 Triton incl. `torch.compile fullgraph`, 16 memory-efficient-linear, 3 torch.compile-QLoRA).
- All five notebooks Run-All on Kaggle; or use [`run_kaggle_triton.sh`](run_kaggle_triton.sh) (Task A, 1× T4)
  and [`run_kaggle.sh`](run_kaggle.sh) (Task B, 2× T4) as one-cell `curl | bash` runners.
- Rubric-by-rubric detail and honest caveats: [`README.md`](README.md).

## Honesty notes (what the numbers do and don't say)

- **Task A speedup is shape-dependent** — 1.71× vs Unsloth on small matrices, ~1.11–1.13× on large MLP
  matrices; the geomean (1.20×) clears the 1.15× bar, the big shapes individually sit just under it.
  Unsloth ≈ bnb on the T4 (not ~1.05× slower, as I'd first assumed — which is why I measured it).
- **Task B is not step-wise bit-identical** — data-parallel FSDP2 reshards examples across ranks and the
  all-reduce sums in a non-deterministic float order; equivalence = matched tokens/step + closely-tracking
  curves + final-loss agreement, not an "identical curve" claim.
- Building the Task A benchmark surfaced a real bug: `your_dequantize_nf4` called `float(qs.offset)` every
  invocation — a per-forward `cudaStreamSynchronize` on a CUDA tensor. Passing the offset as a device
  pointer (loaded in-kernel) removed it: the measured speedup *and* one fewer sync per training forward.
