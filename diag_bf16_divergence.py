"""Diagnose the Kaggle T4 Llama-1B loss-mismatch (MAX_ABS_LOSS_DIFF 1.77e-1 in bf16).

Controls, SmolLM2-135M, 30 identical-batch steps:
  (a) bf16 naive vs naive       — identical-seed RERUN of the SAME leg: inherent run-to-run noise.
  (b) bf16 naive vs chunked(8)  — the observed Kaggle comparison.
  (c) bf16 chunked(4) vs chunked(8) — two *correct* chunked variants: reorder sensitivity.
  (d) fp32 naive vs chunked(8)  — the numerics anchor (expected ~1e-5, as measured before).

If (b) ~ (a)/(c) and (d) is tiny, the divergence is bf16 trajectory noise (any bf16 path difference
compounds through the optimizer), not a chunked-gradient bug. If (b) >> (a) and (c), chunked is biased.
"""
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from memory_efficient_linear import chunked_lm_head_loss

MODEL, STEPS, SEED, SEQ, BSZ, LR = "HuggingFaceTB/SmolLM2-135M", 30, 3407, 256, 2, 1e-4

tok = AutoTokenizer.from_pretrained(MODEL)
url = "https://huggingface.co/datasets/laion/OIG/resolve/main/unified_chip2.jsonl"
ds = load_dataset("json", data_files={"train": url}, split=f"train[:{STEPS * BSZ + 8}]")
ids_all = [t for ex in ds
           if (t := tok(ex["text"], truncation=True, max_length=SEQ, return_tensors="pt")["input_ids"][0]).numel() >= 8]
batches = []
i = 0
while len(batches) < STEPS and i + BSZ <= len(ids_all):
    chunk = ids_all[i:i + BSZ]
    L = min(SEQ, max(x.numel() for x in chunk))
    pad = tok.pad_token_id or tok.eos_token_id
    b = torch.full((BSZ, L), pad, dtype=torch.long)
    for r, x in enumerate(chunk):
        b[r, :x.numel()] = x[:L]
    batches.append(b)
    i += BSZ


def run(mode, dtype, nc=8):
    set_seed(SEED)
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).cuda().train()
    opt = torch.optim.AdamW(m.parameters(), lr=LR)
    losses = []
    for s in range(STEPS):
        ids = batches[s].cuda()
        if mode == "naive":
            loss = m(input_ids=ids, labels=ids).loss
        else:
            hs = m.model(input_ids=ids).last_hidden_state
            loss = chunked_lm_head_loss(hs[:, :-1, :].contiguous(), m.lm_head.weight,
                                        ids[:, 1:].contiguous(), n_chunks=nc)
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(loss.item())
    del m, opt
    torch.cuda.empty_cache()
    return losses


def mx(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


print("== bf16 ==")
n1 = run("naive", torch.bfloat16)
n2 = run("naive", torch.bfloat16)
c8 = run("chunked", torch.bfloat16, nc=8)
c4 = run("chunked", torch.bfloat16, nc=4)
print(f"(a) naive vs naive (identical rerun) : {mx(n1, n2):.3e}")
print(f"(b) naive vs chunked(8)              : {mx(n1, c8):.3e}")
print(f"(c) chunked(4) vs chunked(8)         : {mx(c4, c8):.3e}")
print("    step-1 diffs (b):", f"{abs(n1[0]-c8[0]):.3e}", " last-5:",
      [f"{abs(x-y):.2e}" for x, y in zip(n1[-5:], c8[-5:])])

print("== fp32 anchor ==")
fn = run("naive", torch.float32)
fc = run("chunked", torch.float32)
print(f"(d) naive vs chunked(8), fp32        : {mx(fn, fc):.3e}")
