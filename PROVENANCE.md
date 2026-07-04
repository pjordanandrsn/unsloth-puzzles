# Provenance — every measured number, stamped

Each figure in this repo traces to a committed script and the hardware it ran on. Nothing here is an
extrapolation unless labelled as one.

## Environments

| role | hardware | key versions |
|---|---|---|
| **Dev / A2000** (correctness, VRAM, CPU-viable) | RTX A2000 12 GB (Ampere, cc 8.6) | Python 3.11.2 · torch 2.11.0+cu128 · bitsandbytes 0.49.2 · transformers 5.12.1 · triton 3.6.0 · trl 1.7.0 · peft 0.19.1 · accelerate 1.14.0 · datasets 5.0.0 |
| **Rubric / Kaggle** (Task A/B/E headline numbers) | Tesla T4 (Turing, cc 7.5) — Kaggle "GPU T4 ×2" machines; single-GPU workloads (A, E) run on GPU 0, Task B uses both | torch 2.10.0+cu128 (Kaggle image) |

- **Date:** 2026-07-02 (first stamp; re-stamped same day after the Task E T4 evidence landed — the
  OTS footer below chains the prior disclosed hash)
- **Repo:** `pjordanandrsn/unsloth-puzzles` @ main (code state per this file's commit)
- T4/2×T4 figures were captured on Kaggle from the committed `run_kaggle*.sh` / notebooks and pasted
  back verbatim (T4 notebooks ship with those outputs embedded); A2000 figures were produced here from
  the committed scripts/tests below.

## Verifying this file's OTS stamp

Two independent checks (the footer below explains the trust model):

```bash
ots verify PROVENANCE.md.ots -f PROVENANCE.md          # the anchored payload = this exact file
# reproduce the disclosed pre-footer hash (pre-footer = bytes BEFORE the \n\n---\n\n<!-- ... --> separator):
python3 -c "import hashlib; b=open('PROVENANCE.md','rb').read(); \
print(hashlib.sha256(b.split(b'\n\n---\n\n<!-- ots-attestation-footer -->')[0]).hexdigest())"
```

The second command must print the footer's **disclosed pre-footer content hash**. (Stripping only from
the HTML marker onward — without the `---` separator — yields a different hash; use the exact split
above.)

## A) Triton NF4 kernel

| claim | value | HW | source |
|---|---|---|---|
| speedup vs Unsloth `fast_dequantize` (rubric) | **geomean 1.20×** (1.11–1.71× by shape) | Tesla T4 | `bench_triton_nf4.py` via `run_kaggle_triton.sh WITH_UNSLOTH=1` |
| speedup vs bitsandbytes | **geomean 1.23×** (1.11–1.93× by shape) | Tesla T4 | same run |
| speedup vs bitsandbytes | 1.16–1.18× geomean | RTX A2000 | `bench_triton_nf4.py` |
| correctness + `torch.compile fullgraph` | 7/7 pass | RTX A2000 | `pytest tests/test_triton_nf4.py` |

Per-shape (T4, ours/bnb · ours/unsloth): 1024×4096 1.93·1.71 · 2048×8192 1.11·1.11 · 4096×4096
1.12·1.12 · 4096×14336 1.12·1.12 · 14336×4096 1.13·1.13 · 8192×8192 1.13·1.13. Honest note: the
geomean clears the 1.15× bar mainly on the small-matrix win; large MLP shapes sit ~1.11–1.13×.

## B) FSDP2 + QLoRA (Llama-3.2-3B)

| claim | value | HW | source |
|---|---|---|---|
| per-step loss diff, single vs 2× (matched global batch) | **max 0.0281**, mean 0.0080, median 0.0047 | 2× Tesla T4 | `run_kaggle.sh` → `fsdp2_qlora_sft.py` |
| final `train_loss`, single vs 2× | 1.718 vs 1.724 (**0.35 %**) | 2× Tesla T4 | same |
| tokens/step across legs | identical (802, 1527, …) | 2× Tesla T4 | same (`num_tokens` telemetry) |
| wall-clock | 12.0 s/step (1×) → 8.0 s/step (2×) | 2× Tesla T4 | same |

Correctness anchor for the equivalence framing was also validated on the A2000: `--single` +
`accelerate`/FSDP2 `num_processes=1` track step-for-step at matched batch (2.271==2.271, 2.532 vs 2.535).

**8B (Llama-3.1-8B, FSDP2-only — no single-GPU reference leg is faked; 8B doesn't fit one T4):**

| claim | value | HW | source |
|---|---|---|---|
| 8B FSDP2 + QLoRA completes 20 steps | loss 2.02 → 1.15, `train_loss` **1.534** | 2× Tesla T4 | `task_b_8b_kaggle_2xT4.ipynb` (outputs embedded) |
| peak GPU per rank | **12.16 GB** on both ranks (14.56 GiB cards) | 2× Tesla T4 | same |
| throughput | 354.4 s / 20 steps (16.2 s/step), 43 tokens/s | 2× Tesla T4 | same |
| matched-batch discipline holds at 8B | `num_tokens`/step identical to the 3B schedule (802, 1527, 2099, …) | 2× Tesla T4 | same (`num_tokens` telemetry) |

Getting the 8B to run surfaced three real, now-documented issues (notebook markdown has the full
story, each measured): an explicit `device_map` makes the v5 loader materialize the full 16 GB bf16
checkpoint on the mapped GPU (OOM) → load with no `device_map` + `set_device(LOCAL_RANK)`; Kaggle's
image transformers does that even without a map → pin `transformers==5.12.1` (the version measured to
stream: 3B load-peak 2.28 GB, 8B load completes at 7.58 GiB); and on Kaggle's torch 2.10 + 5.12.1,
FSDP2 `offload_params` left root (lm_head) params on CPU at the first matmul → `offload_params: false`
for the 8B (not needed for memory; validated loss-identical at 3B; the offload feature stays exercised
by the 3B run).

**Kernel reuse (Task A → Task B), `E4B_TASK_A_KERNEL=1` — measured 2026-07-04:**

| claim | value | HW | source |
|---|---|---|---|
| FSDP2 base dequant routed through the Task-A Triton kernel | **196 `Linear4bit` projections/rank** | 2× Tesla T4 | `run_kaggle_taskB_kernel.sh` → [3-leg A/B](https://www.kaggle.com/code/pjordanandrsn/3-leg-a-b-runner) |
| per-step loss diff, FSDP2-stock vs FSDP2-kernel (same math, different dequant impl) | **max 0.0039** | 2× Tesla T4 | same |
| per-step loss diff, single-GPU vs FSDP2-kernel | **max 0.0281** (= the stock single-vs-2× figure above; kernel adds no divergence) | 2× Tesla T4 | same |
| peak GPU per rank, stock vs kernel | 4.01 GB both | 2× Tesla T4 | same |

FSDP2 flattens the packed weight into a plain `Parameter` and strips bitsandbytes' `quant_state`, so
the splice caches the quant_state pre-wrap and reads the gathered weight live (uint8 view of the bf16
`quant_storage`). Default-off; the §B baseline above is the untouched stock path.

## C) torch.compile QLoRA (regional, zero graph breaks)

| claim | value | HW | source |
|---|---|---|---|
| graph breaks / unique graphs (attention+MLP+RMSNorm+CE-loss all compiled, dynamic seq) | **0 breaks, 6 graphs** (bar ≤30) | RTX A2000 | `torch_compile_qlora.py` (in-run asserts) + `tests/test_torch_compile_qlora.py` (3/3, seq 17/128/511) |
| compiled vs eager loss parity (same Part-A patch both legs) | max per-step diff **1.14e-2** (bf16 kernel-difference scale) | RTX A2000 | `losses_compile_{compiled,eager}.json` A/B |
| speed / memory | compiled **0.14 s/step, 3.94 GB peak** vs eager 0.16 s/step, 4.99 GB | RTX A2000 | same run |
| **T4: flex-attention tier ran** (dynamic seq, all regions compiled) | **0 breaks, 7 unique graphs**, 10 steps | Tesla T4 | `task_c_torch_compile.ipynb` (outputs embedded; `TIER OK: flex + max_autotune`) |
| T4 compiled-vs-eager parity | max **1.98e-2** (bf16 kernel-difference scale) | Tesla T4 | same (parity cell) |
| T4 speed / memory | compiled+flex median 0.79 s/step, **5.43 GB** vs eager-sdpa 0.67 s/step, 5.70 GB — slower, leaner (legs differ in attn impl; honest) | Tesla T4 | same |
| `max_autotune` GEMMs | requested; Inductor declined on 40 SMs ("Not enough SMs") — not earned on rubric HW | Tesla T4 | same |
| torch-2.10 finding | live `Params4bit` (tensor subclass) in a compiled region → infinite `__torch_function__` recursion (2.11 unaffected); fixed via plain `as_subclass` view | Tesla T4 | notebook markdown + commit `834254a` |

## E) Memory-Efficient Backprop

| claim | value | HW | source |
|---|---|---|---|
| peak-mem at the rubric shape (bsz 4 × seq 4096 × vocab 128256; fp32 logits alone = 8.4 GB) | naive loss path **OOM** (> 16 GB); chunked(16) **3.34 GB** (3.31 GB in a 2nd session) | Tesla T4 | `task_e_kaggle_T4.ipynb` section 1, peak-memory A/B (outputs embedded) |
| Llama-3.2-1B 30-step training-loss match (fp32 + SGD, matched precision) | **MAX_ABS_LOSS_DIFF 8.82e-06**, mean 2.56e-06, peak 13.22 GB | Tesla T4 | `task_e_kaggle_T4.ipynb` section 3, Llama loss-match |
| CE grad parity | grad_x 1.12e-08 · grad_W 3.73e-09 | Tesla T4 | `task_e_kaggle_T4.ipynb` section 2, grad parity |
| VRAM reduction (64K vocab, 4096 tok) | naive 3.31 → chunked **0.64 GB (80.8 %)** | RTX A2000 | `pytest tests/test_memory_efficient_linear.py::test_vram_reduction` |
| CE / MSE / GRPO grads vs naive | `assert_close` ~4e-8 | RTX A2000 | `tests/test_memory_efficient_linear.py` (16/16) |
| SmolLM2-135M 30-step training-loss match | **MAX_ABS_LOSS_DIFF 9.8e-6** | RTX A2000 | `python smoke_smollm2_ce.py` |
| throughput (recompute cost) | naive 86.0k → chunked 57.8k/54.5k/46.8k tok/s (`n_chunks` 4/8/16) | RTX A2000 | `test_throughput_table` |

**Why the loss-match is fp32 + SGD:** a first bf16 run measured MAX_ABS_LOSS_DIFF **1.77e-01** —
reproduced bit-identically in a second bf16 session (deterministic), and diagnosed as pure-bf16
trajectory divergence, not a gradient bug: controls (`diag_bf16_divergence.py`, A2000) show an
identical-seed naive rerun diverges 0.0, while two *correct* chunk counts (4 vs 8) diverge from each
other (2.0e-02) as much as chunked-vs-naive (1.7e-02), with step 1 bit-identical; in fp32 the same
comparison is 9.8e-06. fp32 isolates correctness; SGD because fp32+AdamW (~20 GB) exceeds a 16 GB T4.

---

<!-- ots-attestation-footer -->

**OpenTimestamps anchor (self-attestation footer):**

- **OTS proof timestamp for visible document:** `2026-07-04T06:27:28Z` (the moment the current `.ots` was submitted to the calendars; this is the legally operative timestamp for the visible file as published).
- **Disclosed pre-footer content hash:** `b299c74ec36f536d8a2657d435f5aafba642d719ac65dbbe79fcc8089351fbd4` (the SHA-256 of the document *before* this footer was appended — disclosed inside the OTS-anchored visible document for human-readable historical reference; this hash is *not* the payload of the current `.ots` file).
- **Prior disclosed pre-footer hashes (chain, newest first):**
  - `2026-07-02T16:02:37Z` `8232d83f62f6c516f41a85f5301a7dcd58af15c20431c3808d0a66449c4e0c56`
  - `2026-07-02T14:53:10Z` `75970221a6313cdf22f5d151afc1092be3b6fe5f690c3f4e860399a89fadd13f`
  - `2026-07-02T13:57:20Z` `159931fea0da77ce233d9dd8e63a819460423bf7400b45a52ae1bb5395e99339`
  - `2026-07-02T13:36:30Z` `aff34f5b92b6bf3059cf1877c479b62fd34f03335a57217a0c1bf5edba37498e`
  - `2026-07-02T12:21:08Z` `1701e8d2f826624bf0167ed6b7d1f11b99625d5848e2ffadca75551483399133`
  - `2026-07-02T11:24:12Z` `ee930b23bbb1c1d6583b888eaaca6673aa01f682b7b494b78ccec26db608d8b4`
- integrity-attestor glyph (`core.fingerprint`, first 8 bytes of the disclosed pre-footer hash): `[@+##&=o?&~0$O~0!]`
- Drunken-bishop randomart (full disclosed pre-footer SHA-256, OpenSSH-style):

```
+----[SHA256]-----+
|                o|
|               .o|
|            .o .o|
|           ...*o |
|      . S ...*o=E|
|       B  .o=+* .|
|      + *.+=.o.o |
|       +.oBo.+..=|
|        .=.o+++o=|
+-----------------+
```

- **Payload hash actually covered by the current `.ots`:** see `ots info PROVENANCE.md.ots`; by construction this is `SHA-256(this entire file including this footer)` and `ots verify PROVENANCE.md.ots PROVENANCE.md` succeeds against the on-disk bytes.
- Anchor file: `PROVENANCE.md.ots`
- Calendars: a.pool.opentimestamps.org, b.pool.opentimestamps.org, a.pool.eternitywall.com, ots.btc.catallaxy.com
- **Provenance posture (load-bearing):** the **OTS proof timestamp** above is the legal anchoring time for the visible document — that is what the calendars witnessed. The **disclosed pre-footer content hash** is *not* anchored by the current `.ots` file; it is *disclosed inside* the OTS-anchored visible document as a human-readable historical record of what the file's bytes hashed to immediately before this footer was appended. A reviewer verifying the visible file runs `ots verify` against the on-disk bytes; a reviewer wanting to confirm the disclosed pre-footer hash recomputes `SHA-256` of the file with everything from `<!-- ots-attestation-footer -->` onward stripped. Both checks are independent; neither replaces the other.
