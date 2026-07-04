"""FSDP2 + QLoRA SFT on 2+ GPUs — Unsloth Puzzles "Task B".

A single script, launched with ``accelerate launch`` using an FSDP2 config (see fsdp2_config.yaml).
It stays fully transformers-native (``SFTTrainer`` / ``SFTConfig``). With the *global* batch held
constant across launches (``per_device_bs * grad_accum * world_size`` — see ``main()``), the
single-GPU and FSDP2 loss curves track closely and converge to the same final loss. They are
*statistically equivalent*, not bit-identical: data-parallel FSDP2 shards examples differently across
ranks (``DistributedSampler``) and the cross-rank gradient all-reduce sums in a different
(non-deterministic) float order than single-GPU accumulation. Equivalence is shown by (a) identical
tokens consumed per optimizer step across legs, (b) closely-tracking curves with no systematic drift,
and (c) final ``train_loss`` agreement within a few percent.

Two things make FSDP2 + bitsandbytes-NF4 QLoRA actually work (both handled below):

1. ``bnb_4bit_quant_storage`` is set to the training dtype (bf16/fp16). bitsandbytes then stores the
   packed 4-bit weights *inside* a tensor of that dtype, so FSDP2 can flatten + shard them uniformly
   with the (bf16) LoRA / norm params. Without this, the uint8 4-bit params can't join an FSDP2
   flat-parameter group and sharding fails.
2. The model is loaded with **no** ``device_map`` — FSDP2 places and shards it. (``device_map="auto"``
   pins layers to devices and is incompatible with FSDP.)

FSDP2 features exercised (all via fsdp2_config.yaml): parameter CPU offload, activation checkpointing,
bf16 mixed precision, and transformer-layer auto-wrap.

Run (2x GPU, e.g. Kaggle 2x T4 or any 2x NVIDIA / WSL2 box):

    accelerate launch --config_file fsdp2_config.yaml \
        fsdp2_qlora_sft.py

Single-GPU reference loss (to prove equivalence):

    CUDA_VISIBLE_DEVICES=0 python fsdp2_qlora_sft.py --single
"""

import os
import sys

import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
from trl import SFTConfig, SFTTrainer

# Task-A kernel reuse (opt-in via E4B_TASK_A_KERNEL=1; default OFF so the baseline Task B parity run
# is byte-for-byte the stock-bitsandbytes path it was measured on). When on, the frozen 4-bit base's
# dequantization routes through the Task-A Triton NF4 kernel instead of bitsandbytes' own — the same
# splice the Task C compile path uses, adapted to be FSDP2-safe: the weight is read *live* from the
# module at forward time (via ``your_dequantize_nf4``), so it works whatever FSDP2 has all-gathered
# for that layer's forward, rather than caching a pre-shard view.
USE_TASK_A_KERNEL = os.environ.get("E4B_TASK_A_KERNEL", "0") == "1"


def patch_linear4bit_with_task_a_kernel(model):
    """Route every ``bnb.nn.Linear4bit`` base projection through the Task-A Triton dequant + F.linear.

    FSDP2 flattens the packed weight into a plain ``Parameter`` and **strips bitsandbytes'
    ``Params4bit`` subclass** — so ``self.weight.quant_state`` is gone by forward time (the naive
    live splice ``AttributeError``s there). So we **cache the quant_state fields now**, at build /
    pre-wrap — they are small, non-parameter tensors FSDP2 does not shard or move — and at forward
    read only the **weight data** from whatever FSDP2 all-gathered (``use_orig_params`` restores the
    original per-module shape). With ``bnb_4bit_quant_storage=bf16`` the packed nibbles live inside a
    bf16 tensor, so a ``uint8`` view recovers the exact packed bytes the kernel expects. This mirrors
    Task C's ``_prep_linear4bit`` caching, with the weight read live instead of cached (FSDP2 owns it).
    Returns the count patched (0 => failed splice, caller must not silently claim the bonus)."""
    from bitsandbytes.nn import Linear4bit

    from triton_nf4 import _dequantize_nf4_op

    if _dequantize_nf4_op is None:  # older torch without torch.library.triton_op
        raise RuntimeError("triton_op unavailable — cannot route the FSDP2 dequant through the Task-A kernel")

    n = 0
    for m in model.modules():
        if isinstance(m, Linear4bit):
            qs = m.weight.quant_state  # present now (pre-FSDP2-wrap); gone after the flatten/gather
            m._e4b_qs = (qs.absmax, qs.state2.code, qs.state2.absmax, qs.code, qs.offset,
                         int(qs.shape[0]), int(qs.shape[1]), int(qs.blocksize * qs.state2.blocksize))
            n += 1

    def _forward(self, x):
        fields = getattr(self, "_e4b_qs", None)
        if fields is None:
            raise RuntimeError("Task-A forward reached a Linear4bit with no cached quant_state (patched too early?)")
        absmax, s2c, s2a, code, off, o, i, nested = fields
        packed = self.weight.data.reshape(-1)
        if packed.dtype != torch.uint8:  # bnb_4bit_quant_storage=bf16/fp16 -> reinterpret as packed bytes
            packed = packed.view(torch.uint8)
        # FSDP2 (use_orig_params) restores the full per-module weight for the forward; its packed size
        # must be out*in/2 bytes. Fail loud on any shard/padding leak instead of dequantizing garbage.
        assert packed.numel() == o * i // 2, (
            f"gathered packed weight is {packed.numel()} B, expected {o * i // 2} (o={o}, i={i}) — "
            "FSDP2 gather/padding mismatch; refusing to dequantize garbage"
        )
        dev = packed.device
        w = _dequantize_nf4_op(packed, absmax.to(dev), s2c.to(dev), s2a.to(dev), code.to(dev),
                               off.to(dev), o, i, nested, x.dtype)
        return F.linear(x, w, self.bias)

    Linear4bit.forward = _forward
    return n

# A 16-bit checkpoint (non-gated) — bitsandbytes quantizes it to NF4 on load *with* a shardable
# quant_storage (below). A pre-quantized `...-bnb-4bit` model can't set quant_storage, so FSDP2
# can't flatten its 4-bit params — hence a full-precision source is required here.
# Default is Llama-3.2-3B (4-bit ~2 GB) so the single-GPU reference fits one 16 GB T4; the 8B recipe
# is identical on a >=24 GB card (or with FSDP CPU-offload loading). Override with MODEL=... .
MODEL = os.environ.get("MODEL", "unsloth/Llama-3.2-3B-Instruct")
MAX_SEQ = int(os.environ.get("MAX_SEQ", "2048"))
MAX_STEPS = int(os.environ.get("MAX_STEPS", "60"))
SEED = 3407
# Train in bf16 wherever it's available. torch.cuda.is_bf16_supported() is True on Ampere+ (native)
# and on a Tesla T4 (bf16 is *emulated* but functional — a full 20-step run completes cleanly). We
# deliberately do NOT fall back to fp16 on the T4: SFTConfig(fp16=True) turns on a GradScaler whose
# unscale kernel (_amp_foreach_non_finite_check_and_unscale_) has no bf16 implementation, and this
# bnb-4bit + PEFT stack produces a bf16 gradient on the single-GPU leg — so fp16 crashes there. bf16
# needs no scaler, so both legs (and the fp16-only fallback for pre-Pascal cards) stay simple.
DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def build_model_and_tokenizer():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=DTYPE,
        # (1) pack the 4-bit weights inside a bf16/fp16 tensor so FSDP2 can shard them uniformly.
        bnb_4bit_quant_storage=DTYPE,
    )
    # (2) bnb quantizes onto the CURRENT cuda device — pin it to this rank's GPU before loading so
    # each rank's quantized copy lands on its own card (then FSDP2 shards the per-rank copy).
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        quantization_config=bnb_config,
        dtype=DTYPE,
        attn_implementation="sdpa",
        # NO device_map — measured, this is load-bearing at 8B: with an explicit device_map the v5
        # loader materializes ~the full bf16 checkpoint on the mapped GPU before quantization frees it
        # (8B = 16 GB > a 14.6 GiB T4 -> OOM at load, observed). With no device_map the bnb path
        # quantizes as tensors stream, so GPU peak ~= the quantized size (measured: 2.28 GB for 3B).
    )
    model.config.use_cache = False
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    if USE_TASK_A_KERNEL:
        n = patch_linear4bit_with_task_a_kernel(model)
        # Fail loud rather than silently claim the splice: a 0 here means no Linear4bit was routed.
        assert n > 0, "E4B_TASK_A_KERNEL=1 but no bnb.nn.Linear4bit modules found to patch"
        print(f"[task-a-kernel] routed {n} Linear4bit projections through the Triton NF4 dequant")
    return model, tok


def main():
    single = "--single" in sys.argv
    set_seed(SEED)
    model, tok = build_model_and_tokenizer()

    url = "https://huggingface.co/datasets/laion/OIG/resolve/main/unified_chip2.jsonl"
    dataset = load_dataset("json", data_files={"train": url}, split="train[:10%]")

    # Hold the *global* batch (per_device_bs * grad_accum * world_size) constant across launches so
    # the single-GPU and FSDP2 loss curves are directly comparable. `accelerate launch` sets
    # WORLD_SIZE (= num_processes); a plain `python ... --single` run leaves it unset (=> 1). With
    # base grad_accum=4 and 2 GPUs this gives 4//2=2, so 2*2*2 == 2*4*1 == 8 seqs/step either way.
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    base_grad_accum = 4
    grad_accum = max(1, base_grad_accum // world_size)
    args = SFTConfig(
        output_dir="outputs-fsdp2-qlora",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=grad_accum,
        warmup_steps=1,
        max_steps=MAX_STEPS,
        learning_rate=2e-4,
        logging_steps=1,
        seed=SEED,
        max_length=MAX_SEQ,  # SFTConfig renamed max_seq_length -> max_length as of trl 1.x
        bf16=DTYPE == torch.bfloat16,
        fp16=DTYPE == torch.float16,
        report_to="none",
        dataset_num_proc=2,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # Under `accelerate launch` with fsdp2_config.yaml, the Trainer picks up the FSDP2 plugin
        # (sharding, CPU offload, activation checkpointing, bf16 mixed precision) automatically.
    )
    trainer = SFTTrainer(model=model, train_dataset=dataset, processing_class=tok, args=args)
    torch.cuda.reset_peak_memory_stats()
    train_out = trainer.train()

    tag = ("single" if single else "fsdp2") + ("_taskA" if USE_TASK_A_KERNEL else "")
    # Peak GPU is per-rank (each rank prints its own — the number that decides whether it fits a T4).
    rank = int(os.environ.get("RANK", "0"))
    print(f"[{tag}] rank{rank} peak_gpu={torch.cuda.max_memory_allocated() / 1e9:.2f}GB")

    # Dump the loss curve (main rank) so single-GPU vs FSDP2 can be compared for equivalence.
    if trainer.accelerator.is_main_process:
        import json

        hist = trainer.state.log_history
        curve = [(h["step"], h["loss"]) for h in hist if "loss" in h]
        json.dump(curve, open(f"losses_{tag}.json", "w"))
        rt = float(train_out.metrics.get("train_runtime", 0.0) or 0.0)
        toks = max((float(h.get("num_tokens", 0) or 0) for h in hist), default=0.0)
        tps = f"{toks / rt:.0f}" if rt else "n/a"
        print(f"[{tag}] dtype={DTYPE} steps={MAX_STEPS} runtime={rt:.1f}s tokens/s={tps} "
              f"| loss curve ({len(curve)} pts) -> losses_{tag}.json")


if __name__ == "__main__":
    main()
