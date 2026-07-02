# Provenance — every measured number, stamped

Each figure in this repo traces to a committed script and the hardware it ran on. Nothing here is an
extrapolation unless labelled as one.

## Environments

| role | hardware | key versions |
|---|---|---|
| **Dev / A2000** (correctness, VRAM, CPU-viable) | RTX A2000 12 GB (Ampere, cc 8.6) | Python 3.11.2 · torch 2.11.0+cu128 · bitsandbytes 0.49.2 · transformers 5.12.1 · triton 3.6.0 · trl 1.7.0 · peft 0.19.1 · accelerate 1.14.0 · datasets 5.0.0 |
| **Rubric / Kaggle** (Task A/B headline numbers) | Tesla T4 (Turing, cc 7.5) — 1× for A, 2× for B | torch 2.10.0+cu128 (Kaggle image) |

- **Date:** 2026-07-02
- **Repo commit:** `ddd7671` (`unsloth-puzzles` @ main)
- T4/2×T4 figures were captured on Kaggle from the committed `run_kaggle*.sh` / notebooks and pasted
  back verbatim; A2000 figures were produced here from the committed scripts/tests below.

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
8B is FSDP2-only (`task_b_8b_kaggle_2xT4.ipynb`) — 8B 4-bit doesn't fit one T4 for a reference leg
(OOM ~14.6 GiB); numbers pending a 2× T4 run.

## E) Memory-Efficient Backprop

| claim | value | HW | source |
|---|---|---|---|
| VRAM reduction (64K vocab, 4096 tok) | naive 3.31 → chunked **0.64 GB (80.8 %)** | RTX A2000 | `pytest tests/test_memory_efficient_linear.py::test_vram_reduction` |
| CE / MSE / GRPO grads vs naive | `assert_close` ~4e-8 | RTX A2000 | `tests/test_memory_efficient_linear.py` (16/16) |
| SmolLM2-135M 30-step training-loss match | **MAX_ABS_LOSS_DIFF 9.8e-6** | RTX A2000 | `python smoke_smollm2_ce.py` |
| throughput (recompute cost) | naive 86.0k → chunked 57.8k/54.5k/46.8k tok/s (`n_chunks` 4/8/16) | RTX A2000 | `test_throughput_table` |

Exact 4×4096×128256 peak-mem A/B + Llama-1B loss-match are the T4 items still to capture.

---

<!-- ots-attestation-footer -->

**OpenTimestamps anchor (self-attestation footer):**

- **OTS proof timestamp for visible document:** `2026-07-02T11:24:12Z` (the moment the current `.ots` was submitted to the calendars; this is the legally operative timestamp for the visible file as published).
- **Disclosed pre-footer content hash:** `ee930b23bbb1c1d6583b888eaaca6673aa01f682b7b494b78ccec26db608d8b4` (the SHA-256 of the document *before* this footer was appended — disclosed inside the OTS-anchored visible document for human-readable historical reference; this hash is *not* the payload of the current `.ots` file).
- integrity-attestor glyph (`core.fingerprint`, first 8 bytes of the disclosed pre-footer hash): `[??#~.@+~@@@:&:!0]`
- Drunken-bishop randomart (full disclosed pre-footer SHA-256, OpenSSH-style):

```
+----[SHA256]-----+
|                 |
|                 |
|                 |
|                 |
|...   . S        |
|=o.= = o         |
|*.E.X * ..       |
|+&o% B =o        |
|&*&.B.  oo       |
+-----------------+
```

- **Payload hash actually covered by the current `.ots`:** see `ots info PROVENANCE.md.ots`; by construction this is `SHA-256(this entire file including this footer)` and `ots verify PROVENANCE.md.ots PROVENANCE.md` succeeds against the on-disk bytes.
- Anchor file: `PROVENANCE.md.ots`
- Calendars: a.pool.opentimestamps.org, b.pool.opentimestamps.org, a.pool.eternitywall.com, ots.btc.catallaxy.com
- **Provenance posture (load-bearing):** the **OTS proof timestamp** above is the legal anchoring time for the visible document — that is what the calendars witnessed. The **disclosed pre-footer content hash** is *not* anchored by the current `.ots` file; it is *disclosed inside* the OTS-anchored visible document as a human-readable historical record of what the file's bytes hashed to immediately before this footer was appended. A reviewer verifying the visible file runs `ots verify` against the on-disk bytes; a reviewer wanting to confirm the disclosed pre-footer hash recomputes `SHA-256` of the file with everything from `<!-- ots-attestation-footer -->` onward stripped. Both checks are independent; neither replaces the other.
