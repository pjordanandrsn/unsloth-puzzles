#!/usr/bin/env bash
# One-shot Task A (Triton NF4) benchmark for a Kaggle single-T4 notebook cell:
#   !curl -sSL https://raw.githubusercontent.com/pjordanandrsn/unsloth-puzzles/main/run_kaggle_triton.sh | bash
# Fetches the kernel + benchmark, checks it is bit-exact vs bitsandbytes (the benchmark asserts this
# per shape before timing), then times it vs bnb — and vs Unsloth's fast_dequantize if WITH_UNSLOTH=1
# installs cleanly. Prints per-shape median latency + speedup + a geomean. Run on GPU T4 (Internet on).
set -eo pipefail
# ROOT intentionally tracks `main` (raw.githubusercontent.com caches branches ~5 min, so a just-pushed
# change may take a few minutes to serve; pin a commit SHA here instead if you need immediacy).
ROOT=https://raw.githubusercontent.com/pjordanandrsn/unsloth-puzzles/main

pip install -q -U bitsandbytes
if [ "${WITH_UNSLOTH:-0}" = "1" ]; then
  # Best-effort: Unsloth's fast_dequantize is the literal rubric baseline, but the package is heavy and
  # may perturb torch/triton — so it is opt-in and non-fatal. The benchmark auto-detects it either way.
  pip install -q unsloth && echo "[unsloth installed]" || echo "[unsloth install failed — reporting ours-vs-bnb only]"
fi

# The kernel is self-contained (torch + triton only); the benchmark imports it from the cwd.
wget -qO triton_nf4.py "$ROOT/triton_nf4.py"
wget -qO bench_triton_nf4.py "$ROOT/bench_triton_nf4.py"
python bench_triton_nf4.py
