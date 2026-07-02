"""torch.compile a QLoRA model with NO graph breaks — Unsloth Puzzles Task C.

Strategy: **regional, class-level compilation via patching** (never ``torch.compile(model)`` — that
would drag the Trainer's python control flow into one brittle graph). Because the patches are
class-/module-level, each region compiles **once** and the compiled graph is reused by every layer,
keeping total compilations far under the rubric's 30/60 bar.

1. **Part-A splice** (``use_part_A``). ``bitsandbytes.nn.Linear4bit.forward`` is patched to dequantize
   the packed NF4 weight with our Task-A Triton ``triton_op`` (``experts4bit::dequantize_nf4``) then
   ``F.linear``. The triton_op is opaque to Dynamo (registered with a fake impl), so every frozen
   4-bit projection becomes pure ATen inside the surrounding compiled region — Dynamo never tries to
   trace bitsandbytes itself (the ``no_torch_compile_BnB`` failure mode).
2. **Attention** — loaded with ``attn_implementation="flex_attention"`` (``USE_FLEX=0`` falls back to
   sdpa, needed on cards where Inductor lacks flex kernels, e.g. small-SM parts) and
   ``LlamaAttention.forward`` compiled. transformers' ``compile_friendly_flex_attention`` detects it
   is already under Dynamo and uses the raw flex HOP, so the two compose without nesting compiles.
3. **MLP** — ``LlamaMLP.forward`` compiled (with Part-A the gate/up/down projections are fp16 GEMMs
   Inductor can fuse and, on a T4, ``max_autotune``).
4. **RMSNorms** — ``LlamaRMSNorm.forward`` compiled (rubric: uncompiled layernorms cost -3).
5. **Loss** — TRL 1.7 computes the LM loss via its chunked cross-entropy; the per-chunk compute is the
   module-level ``trl.trainer.sft_trainer._chunk`` (matmul → log_softmax → nll + accuracy + entropy),
   which we compile (rubric: uncompiled loss costs -1). It runs under non-reentrant
   ``torch.utils.checkpoint``, which re-invokes the same compiled callable on recompute.

``dynamic=True`` everywhere: sequence length varies per batch (TRL pads per-batch), so each region's
graph generalizes over the seq dim instead of recompiling per length.

Proof: after training we read ``torch._dynamo.utils.counters`` and **assert zero graph breaks and a
bounded unique-graph count (≤30)**; the run also logs VRAM + median step time and dumps the loss curve
so ``NO_COMPILE=1`` (eager, same Part-A patch — only the compile wrappers differ) is an apples-to-
apples A/B.

Env: ``NO_COMPILE=1`` eager reference | ``USE_FLEX=0`` sdpa attention | ``MAX_AUTOTUNE=1`` Inductor
Triton-GEMM autotune (needs a T4-class SM count; the A2000 lacks it) | ``MAX_STEPS``, ``MAX_SEQ``.
"""

import os
import statistics
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF",
                      "expandable_segments:True,roundup_power2_divisions:[32:256,64:128,256:64,>:32]")

import torch
import torch.nn.functional as F
from bitsandbytes.nn import Linear4bit
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

from triton_nf4 import _dequantize_nf4_op

MODEL = os.environ.get("MODEL", "unsloth/Llama-3.2-1B-Instruct-bnb-4bit")
MAX_SEQ = int(os.environ.get("MAX_SEQ", "1024"))
MAX_STEPS = int(os.environ.get("MAX_STEPS", "10"))
COMPILE = os.environ.get("NO_COMPILE", "0") != "1"
USE_FLEX = os.environ.get("USE_FLEX", "1") == "1"
MAX_AUTOTUNE = os.environ.get("MAX_AUTOTUNE", "0") == "1"
# bf16, not the spec's fp16: same reason as Task B — SFTConfig(fp16=True) inserts a GradScaler whose
# unscale kernel has no bf16 implementation, and this bnb-4bit + PEFT stack emits a bf16 gradient
# (crashes, observed). bf16 needs no scaler (emulated but functional on a T4).
DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
SEED = 3407


# ---------------------------------------------------------------------------------------------------
# 1) Part-A patch: Linear4bit.forward -> our Triton dequant + F.linear (opaque to Dynamo, pure ATen).
#    Applied in BOTH legs so eager-vs-compiled compares only the compilation, not the math.
# ---------------------------------------------------------------------------------------------------
def _prep_linear4bit(m):
    qs = m.weight.quant_state
    # Store the packed weight as a PLAIN flattened tensor view (`as_subclass` shares storage — no
    # copy). The live parameter is a `Params4bit` tensor subclass whose `__torch_function__` hook
    # infinitely recurses inside torch 2.10's compiled-graph runtime (RecursionError in
    # bitsandbytes/nn/modules.py, observed on a Kaggle T4; torch 2.11 is fine) — so nothing that
    # enters a compiled region may carry the subclass.
    w_plain = m.weight.data.reshape(-1).as_subclass(torch.Tensor)
    m._e4b = (w_plain, qs.absmax, qs.state2.code, qs.state2.absmax, qs.code, qs.offset,
              int(qs.shape[0]), int(qs.shape[1]), int(qs.blocksize * qs.state2.blocksize))


def _patched_linear4bit_forward(self, x):
    w_packed, a, s2c, s2a, code, off, o, i, nested = self._e4b
    w = _dequantize_nf4_op(w_packed, a, s2c, s2a, code, off, o, i, nested, x.dtype)
    return F.linear(x, w, self.bias)


def patch_linear4bit(model):
    n = 0
    for mod in model.modules():
        if isinstance(mod, Linear4bit):
            _prep_linear4bit(mod)
            n += 1
    Linear4bit.forward = _patched_linear4bit_forward
    return n


# ---------------------------------------------------------------------------------------------------
# 2) regional compile: attention + MLP + RMSNorm + the TRL chunked-CE loss (class/module level, so
#    one compiled graph serves all 16 layers of each kind).
# ---------------------------------------------------------------------------------------------------
def _compile_opts():
    opts = {"epilogue_fusion": True, "shape_padding": True, "trace.enabled": False,
            "triton.cudagraphs": False}
    if MAX_AUTOTUNE:
        opts["max_autotune"] = True
    return opts


def compile_regions():
    import transformers.models.llama.modeling_llama as ll
    import trl.trainer.sft_trainer as sft_mod

    opts = _compile_opts()

    def rc(fn):  # regional compile: dynamic seq dim -> one graph across varying lengths
        return torch.compile(fn, dynamic=True, options=opts)

    ll.LlamaMLP.forward = rc(ll.LlamaMLP.forward)
    ll.LlamaAttention.forward = rc(ll.LlamaAttention.forward)
    ll.LlamaRMSNorm.forward = rc(ll.LlamaRMSNorm.forward)  # rubric: uncompiled layernorms = -3
    sft_mod._chunk = rc(sft_mod._chunk)  # rubric: uncompiled loss = -1 (TRL's chunked-CE compute)
    return ["LlamaAttention", "LlamaMLP", "LlamaRMSNorm", "trl._chunk (CE loss)"]


def build():
    torch.manual_seed(SEED)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True,
                             bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=DTYPE)
    attn = "flex_attention" if USE_FLEX else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, device_map={"": 0}, attn_implementation=attn, quantization_config=bnb, dtype=DTYPE)
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    from peft import LoraConfig, TaskType, get_peft_model
    lora = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, bias="none", task_type=TaskType.CAUSAL_LM,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.enable_input_require_grads()
    model.config.use_cache = False

    n = patch_linear4bit(model)
    info = {"linear4bit_patched": n, "attn_impl": attn}
    if COMPILE:
        info["compiled_regions"] = compile_regions()
    return model, tok, info


def main():
    tag = "compiled" if COMPILE else "eager"
    model, tok, info = build()
    print(f"[{tag}] {info}")

    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer
    url = "https://huggingface.co/datasets/laion/OIG/resolve/main/unified_chip2.jsonl"
    dataset = load_dataset("json", data_files={"train": url}, split="train[:5%]")

    args = SFTConfig(
        output_dir="outputs-compile-qlora", per_device_train_batch_size=1,
        gradient_accumulation_steps=2, warmup_steps=1, max_steps=MAX_STEPS, logging_steps=1,
        learning_rate=2e-4, seed=SEED, max_length=MAX_SEQ,
        bf16=DTYPE == torch.bfloat16, fp16=DTYPE == torch.float16, report_to="none",
        dataset_num_proc=2, gradient_checkpointing=False,  # GC would disable torch.compile (spec note)
    )

    import torch._dynamo as dyn
    dyn.reset()
    dyn.utils.counters.clear()

    step_times = []

    class _Timer:
        def __enter__(self):
            torch.cuda.synchronize(); self.t = time.time()

        def __exit__(self, *a):
            torch.cuda.synchronize(); step_times.append(time.time() - self.t)

    trainer = SFTTrainer(model=model, train_dataset=dataset, processing_class=tok, args=args)
    _orig_step = trainer.training_step

    def timed_step(*a, **k):
        with _Timer():
            return _orig_step(*a, **k)

    trainer.training_step = timed_step
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    wall = time.time() - t0

    peak = torch.cuda.max_memory_allocated() / 1e9
    gbreaks = sum(dyn.utils.counters.get("graph_break", {}).values())
    n_graphs = dyn.utils.counters["stats"].get("unique_graphs", 0)
    warm = step_times[len(step_times) // 2:]  # post-warmup half (skips compile/autotune steps)
    med = statistics.median(warm) if warm else float("nan")
    print(f"[{tag}] steps={MAX_STEPS} wall={wall:.1f}s median_step={med:.2f}s "
          f"peak_gpu={peak:.2f}GB graph_breaks={gbreaks} unique_graphs={n_graphs}")
    if COMPILE:
        assert gbreaks == 0, f"graph breaks detected: {gbreaks}"
        assert 0 < n_graphs <= 30, f"unique_graphs={n_graphs} (must be 1..30; >60 is definitely wrong)"

    import json
    curve = [(h["step"], h["loss"]) for h in trainer.state.log_history if "loss" in h]
    json.dump(curve, open(f"losses_compile_{tag}.json", "w"))
    print(f"[{tag}] loss curve ({len(curve)} pts) -> losses_compile_{tag}.json")


if __name__ == "__main__":
    main()
