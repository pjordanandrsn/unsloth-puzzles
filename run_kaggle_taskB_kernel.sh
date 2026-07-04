#!/usr/bin/env bash
# Task B kernel-reuse A/B for a Kaggle 2x T4 notebook cell:
#   !curl -sSL https://raw.githubusercontent.com/pjordanandrsn/unsloth-puzzles/task-b-kernel-reuse/run_kaggle_taskB_kernel.sh | bash
#
# Three matched-global-batch legs on the SAME script, to substantiate the +3 kernel-reuse bonus:
#   1) single-GPU reference           (stock bitsandbytes dequant)
#   2) 2x T4 FSDP2                     (stock bitsandbytes dequant)   <- the existing Task B result
#   3) 2x T4 FSDP2 + Task-A kernel     (E4B_TASK_A_KERNEL=1)          <- the bonus: dequant via triton_nf4
#
# The claim is substantiated iff leg 3 converges with legs 1/2: (a) fsdp2 stock vs fsdp2+kernel is
# ~identical (same math, only the dequant implementation differs), and (b) single vs fsdp2+kernel
# holds the established equivalence anchor (MAX_ABS_LOSS_DIFF ~<= 0.028 on 3B). No claim without
# these numbers.
set -eo pipefail
REF="${REF:-task-b-kernel-reuse}"                 # branch carrying the wired fsdp2_qlora_sft.py
BASE="https://raw.githubusercontent.com/pjordanandrsn/unsloth-puzzles/${REF}"
export MAX_STEPS="${MAX_STEPS:-20}"
export MAX_SEQ="${MAX_SEQ:-512}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

pip install -q -U bitsandbytes accelerate peft trl datasets triton
wget -qO fsdp2_qlora_sft.py "$BASE/fsdp2_qlora_sft.py"
wget -qO triton_nf4.py       "$BASE/triton_nf4.py"      # the Task-A kernel the wiring imports

cat > fsdp2_config.yaml <<'YAML'
compute_environment: LOCAL_MACHINE
distributed_type: FSDP
mixed_precision: bf16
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

rm -f losses_single.json losses_fsdp2.json losses_fsdp2_taskA.json

echo "########## 1) SINGLE-GPU REFERENCE — stock bnb (${MAX_STEPS} steps) ##########"
CUDA_VISIBLE_DEVICES=0 python fsdp2_qlora_sft.py --single

echo "########## 2) 2x T4 FSDP2 — stock bnb (${MAX_STEPS} steps) ##########"
accelerate launch --config_file fsdp2_config.yaml fsdp2_qlora_sft.py

echo "########## 3) 2x T4 FSDP2 + Task-A Triton NF4 kernel (${MAX_STEPS} steps) ##########"
E4B_TASK_A_KERNEL=1 accelerate launch --config_file fsdp2_config.yaml fsdp2_qlora_sft.py

echo "########## 4) PARITY (the bonus evidence) ##########"
python - <<'PY'
import json, os
def load(p): return dict(json.load(open(p))) if os.path.exists(p) else None
s, f, k = load("losses_single.json"), load("losses_fsdp2.json"), load("losses_fsdp2_taskA.json")
assert k, "leg 3 (Task-A kernel) produced no loss curve — the splice failed; do NOT claim the bonus"
def maxdiff(a, b):
    ks = sorted(set(a) & set(b));  return (round(max(abs(a[x]-b[x]) for x in ks), 4), ks) if ks else (None, [])
print("step   single    fsdp2     fsdp2+taskA")
for x in sorted(set(s or {}) & set(f or {}) & set(k)):
    print(f"{x:>4}   {(s or {}).get(x,float('nan')):.4f}   {f[x]:.4f}   {k[x]:.4f}")
if f: print("MAX_ABS_LOSS_DIFF fsdp2(stock) vs fsdp2+taskA =", maxdiff(f, k)[0], "(same math, expect ~0)")
if s: print("MAX_ABS_LOSS_DIFF single       vs fsdp2+taskA =", maxdiff(s, k)[0], "(equivalence anchor, expect <= ~0.028)")
PY
