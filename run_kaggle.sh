#!/usr/bin/env bash
# One-shot Task B runner for a Kaggle 2x T4 notebook cell:
#   !curl -sSL https://raw.githubusercontent.com/pjordanandrsn/unsloth-puzzles/main/run_kaggle.sh | bash
# Installs deps, fetches the SFT script, writes a bf16 FSDP2 config, runs the single-GPU
# reference + the 2x T4 FSDP2 job, and prints the two loss curves side by side (equivalence).
#
# 8B (FSDP2-only): an 8B 4-bit QLoRA load + train does not fit one 16 GB T4 for the single-GPU
# reference leg, so run it FSDP2-only with the 3B equivalence (MAX_ABS_LOSS_DIFF 0.028) as the anchor:
#   MODEL=NousResearch/Meta-Llama-3.1-8B SKIP_SINGLE=1 MAX_SEQ=512 bash run_kaggle.sh
set -eo pipefail
BASE=https://raw.githubusercontent.com/pjordanandrsn/unsloth-puzzles/main
MAX_STEPS="${MAX_STEPS:-20}"
SKIP_SINGLE="${SKIP_SINGLE:-0}"   # 1 => skip the single-GPU reference (e.g. 8B, which won't fit one T4)
export MAX_SEQ="${MAX_SEQ:-512}"  # keep the demo tractable on a T4
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"  # reduce load-time fragmentation

pip install -q -U bitsandbytes accelerate peft trl datasets
wget -qO fsdp2_qlora_sft.py "$BASE/fsdp2_qlora_sft.py"

cat > fsdp2_config.yaml <<'YAML'
compute_environment: LOCAL_MACHINE
distributed_type: FSDP
mixed_precision: bf16          # bf16 (emulated but functional on a T4); avoids the fp16 GradScaler
num_machines: 1
num_processes: 2
rdzv_backend: static
use_cpu: false
fsdp_config:
  fsdp_version: 2
  fsdp_offload_params: true
  fsdp_activation_checkpointing: false
  fsdp_auto_wrap_policy: TRANSFORMER_BASED_WRAP
  fsdp_transformer_layer_cls_to_wrap: LlamaDecoderLayer
  fsdp_reshard_after_forward: true
  fsdp_state_dict_type: SHARDED_STATE_DICT
  fsdp_cpu_ram_efficient_loading: false
  fsdp_use_orig_params: true
YAML

rm -f losses_single.json losses_fsdp2.json
if [ "$SKIP_SINGLE" != "1" ]; then
  echo "########## 1) SINGLE-GPU REFERENCE (${MAX_STEPS} steps) ##########"
  MAX_STEPS="$MAX_STEPS" CUDA_VISIBLE_DEVICES=0 python fsdp2_qlora_sft.py --single
else
  echo "########## 1) SINGLE-GPU REFERENCE — SKIPPED (SKIP_SINGLE=1; e.g. 8B won't fit one T4) ##########"
fi

echo "########## 2) 2x T4 FSDP2 + QLoRA (${MAX_STEPS} steps) ##########"
MAX_STEPS="$MAX_STEPS" accelerate launch --config_file fsdp2_config.yaml fsdp2_qlora_sft.py

echo "########## 3) LOSS EQUIVALENCE ##########"
python - <<'PY'
import json, os
f = dict(json.load(open("losses_fsdp2.json")))
if not os.path.exists("losses_single.json"):
    print("FSDP2-only run (no single-GPU reference — model too big for one T4).")
    print("Correctness anchor: the 3B single-vs-2x equivalence (MAX_ABS_LOSS_DIFF 0.028). fsdp2 curve:")
    for k in sorted(f):
        print(f"{k:>4}   {f[k]:.4f}")
else:
    s = dict(json.load(open("losses_single.json")))
    ks = sorted(set(s) & set(f))
    print("step   single    fsdp2")
    for k in ks:
        print(f"{k:>4}   {s[k]:.4f}   {f[k]:.4f}")
    print("MAX_ABS_LOSS_DIFF =", round(max(abs(s[k] - f[k]) for k in ks), 4) if ks else "n/a")
PY
