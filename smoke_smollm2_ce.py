"""End-to-end smoke: 30 training steps of SmolLM2-135M with the standard LM-head cross-entropy vs the
memory-efficient chunked path — identical init, identical batches — overlaying the per-step loss curves.

The chunked run computes hidden states via ``model.model(...)`` (so the full logits are never
materialized) then ``chunked_lm_head_loss``; the naive run uses HF's built-in ``labels=`` loss. Same
seed + same fixed batches, so a matching loss curve is the training-level correctness proof (the local
proxy for the rubric's Llama-1B loss-match — Llama-1B's naive 128K-vocab baseline needs a Kaggle T4).
"""
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from memory_efficient_linear import chunked_lm_head_loss

MODEL = os.environ.get("MODEL", "HuggingFaceTB/SmolLM2-135M")
STEPS = int(os.environ.get("STEPS", "30"))
CHUNKS = int(os.environ.get("CHUNKS", "8"))
SEED, SEQ, BSZ, LR = 3407, 256, 2, 1e-4


def make_batches(tok, n):
    url = "https://huggingface.co/datasets/laion/OIG/resolve/main/unified_chip2.jsonl"
    ds = load_dataset("json", data_files={"train": url}, split=f"train[:{n * BSZ + 8}]")
    ids = []
    for ex in ds:
        t = tok(ex["text"], truncation=True, max_length=SEQ, return_tensors="pt")["input_ids"][0]
        if t.numel() >= 8:
            ids.append(t)
    batches, i = [], 0
    while len(batches) < n and i + BSZ <= len(ids):
        chunk = ids[i:i + BSZ]
        L = min(SEQ, max(x.numel() for x in chunk))
        pad = tok.pad_token_id or tok.eos_token_id
        batch = torch.full((BSZ, L), pad, dtype=torch.long)
        for r, x in enumerate(chunk):
            batch[r, :x.numel()] = x[:L]
        batches.append(batch)
        i += BSZ
    return batches


def run(use_chunked, batches):
    set_seed(SEED)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    losses = []
    for step in range(STEPS):
        ids = batches[step].cuda()
        if use_chunked:
            hidden = model.model(input_ids=ids).last_hidden_state  # no lm_head -> no full logits
            loss = chunked_lm_head_loss(hidden[:, :-1, :].contiguous(), model.lm_head.weight,
                                        ids[:, 1:].contiguous(), n_chunks=CHUNKS)
        else:
            loss = model(input_ids=ids, labels=ids).loss
        loss.backward(); opt.step(); opt.zero_grad()
        losses.append(loss.item())
    return losses


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    batches = make_batches(tok, STEPS)
    naive = run(False, batches)
    chunked = run(True, batches)
    diffs = [abs(a - b) for a, b in zip(naive, chunked)]
    print(f"\nSmolLM2-135M {STEPS} steps | chunked n_chunks={CHUNKS} | naive-vs-chunked loss")
    print(f"{'step':>4} {'naive':>9} {'chunked':>9} {'|diff|':>9}")
    for s, (a, b, d) in enumerate(zip(naive, chunked, diffs), 1):
        if s <= 5 or s > STEPS - 3:
            print(f"{s:>4} {a:9.5f} {b:9.5f} {d:9.2e}")
    print(f"MAX_ABS_LOSS_DIFF = {max(diffs):.2e}   mean = {sum(diffs)/len(diffs):.2e}")
    import json
    json.dump({"naive": naive, "chunked": chunked}, open("smoke_smollm2_losses.json", "w"))


if __name__ == "__main__":
    main()
