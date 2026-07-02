"""Memory-efficient backprop — Unsloth Puzzles Task E.

The last-layer projection to a large vocab materializes the full logits (``bsz*qlen*vocab``), a VRAM
spike (e.g. 4 GB bf16 / 8 GB fp32 at bsz=4, qlen=4096, vocab=128K). :class:`MemoryEfficientLinear`
computes a scalar loss ``forward_function(linear(X).float(), labels)`` in **chunks over the token
dimension**, so the full logits are never materialized, and differentiates the transformation by
**recompute** (``torch.autograd.grad``) — no derivative is hardcoded, so any *pure* transformation
(cross-entropy, MSE, a GRPO policy-gradient surrogate, …) works unchanged.

Correctness (``reduction="mean"``): each chunk's local mean loss is over its own ``w_c`` contributing
targets; scaling it by ``w_c / W`` (``W = sum_c w_c``) turns each local mean into its exact share of
the global mean, so the chunk contributions sum to the full-batch mean and the grads scale identically
(then multiplied by the upstream grad ``dY``). ``w_c`` respects ``ignore_index`` for integer (CE)
labels, so padded/-100 tokens are handled exactly. Matches the naive materialize-everything path to
~1e-7 (``torch.allclose``) for the loss and for ``grad_X`` / ``grad_weight`` / ``grad_bias``.

The mandated ``linear(X).float()`` upcast is kept **inside** the per-chunk call, so only one chunk's
fp32 logits ever exist at once — the upcast and the memory win coexist.
"""

from __future__ import annotations

import torch

_INT_DTYPES = (torch.long, torch.int, torch.int64, torch.int32, torch.int16, torch.int8)


def transformation_function(batch, linear, labels):
    """Rubric skeleton: up-project to vocab (KEEP the ``.float()`` upcast) then mean cross-entropy."""
    x = linear(batch).float()  # up-projection to the large space — fp32 upcast is mandatory (do NOT drop)
    from torch.nn import CrossEntropyLoss

    return CrossEntropyLoss(reduction="mean")(x.view(-1, x.shape[-1]), labels.view(-1))


# --------------------------------------------------------------------------------------------------
# chunking helpers
# --------------------------------------------------------------------------------------------------
def _chunk_bounds(n_total, n_chunks=None, chunk_size=None):
    """Token-dim [start, end) bounds. Dynamic: an explicit ``chunk_size`` or ``n_chunks`` near-equal
    splits (handles non-divisor sizes; empty chunks dropped)."""
    if chunk_size is not None:
        return [(a, min(a + chunk_size, n_total)) for a in range(0, n_total, chunk_size)]
    n_chunks = max(1, int(n_chunks or 1))
    edges = torch.linspace(0, n_total, n_chunks + 1).round().long().tolist()
    return [(edges[i], edges[i + 1]) for i in range(n_chunks) if edges[i + 1] > edges[i]]


def _primary(labels):
    """The label tensor that carries the ignore mask (first element if labels is an aux tuple)."""
    return labels[0] if isinstance(labels, (tuple, list)) else labels


def _slice(labels, a, b):
    if isinstance(labels, (tuple, list)):
        return type(labels)(_slice(x, a, b) for x in labels)
    return labels[a:b]


def _flatten_labels(labels, n_total):
    """Collapse leading (token) dims to ``n_total``, keep any trailing feature dim (e.g. MSE targets
    (…, vocab) -> (n_total, vocab); CE labels (…,) -> (n_total,))."""
    if isinstance(labels, (tuple, list)):
        return type(labels)(_flatten_labels(x, n_total) for x in labels)
    flat = labels.reshape(n_total, -1)
    return flat.squeeze(-1) if flat.shape[-1] == 1 else flat


def _weight(labels_chunk, ignore_index):
    """Contributing-target count for a chunk (fp32 scalar tensor). Respects ``ignore_index`` for
    integer/CE labels; for float labels every token contributes (the constant feature dim cancels in
    the ``w_c / W`` ratio)."""
    lab = _primary(labels_chunk)
    if lab.dtype in _INT_DTYPES:
        return (lab != ignore_index).sum().float()
    return torch.tensor(float(lab.shape[0]), device=lab.device)


# --------------------------------------------------------------------------------------------------
# the autograd.Function
# --------------------------------------------------------------------------------------------------
class MemoryEfficientLinear(torch.autograd.Function):
    """Chunked forward/backward around an arbitrary pure ``forward_function(batch, linear, labels)``
    that returns a scalar loss. Grads w.r.t. ``linear.weight``/``bias`` are accumulated in-place into
    their ``.grad`` (``linear`` is a non-tensor input, so autograd routes no grad to it)."""

    @staticmethod
    def forward(ctx, X, linear, labels, forward_function, n_chunks, chunk_size, reduction, ignore_index):
        n_total = X.reshape(-1, X.shape[-1]).shape[0]
        Xf = X.reshape(n_total, X.shape[-1])
        labels_f = _flatten_labels(labels, n_total)
        bounds = _chunk_bounds(n_total, n_chunks, chunk_size)

        prim = _primary(labels_f)
        is_int = prim.dtype in _INT_DTYPES
        W = (prim != ignore_index).sum().float() if is_int else torch.tensor(float(n_total), device=Xf.device)

        loss = Xf.new_zeros((), dtype=torch.float32)
        with torch.no_grad():
            for a, b in bounds:
                lb = _slice(labels_f, a, b)
                local = forward_function(Xf[a:b], linear, lb)
                if reduction == "mean":
                    w = _weight(lb, ignore_index)
                    # REGRESSION GUARD (do not simplify away): an all-ignored chunk makes a
                    # mean-reducing ff return 0/0 = NaN, and NaN*0 still poisons the sum.
                    # Gate it out sync-free (no .item()/branch on data). See
                    # tests/test_memory_efficient_linear.py::test_all_ignored_chunk_stays_finite.
                    local = torch.where(w > 0, local.float(), local.new_zeros((), dtype=torch.float32))
                    scale = torch.where(w > 0, w / W, w.new_zeros(()))
                else:  # "sum"
                    scale = 1.0
                loss = loss + local.float() * scale

        ctx.save_for_backward(Xf)
        ctx.linear = linear
        ctx.forward_function = forward_function
        ctx.labels_f = labels_f
        ctx.bounds = bounds
        ctx.reduction = reduction
        ctx.ignore_index = ignore_index
        ctx.W = W
        ctx.orig_shape = X.shape
        return loss

    @staticmethod
    def backward(ctx, dY):
        (Xf,) = ctx.saved_tensors
        linear, ff = ctx.linear, ctx.forward_function
        labels_f, bounds = ctx.labels_f, ctx.bounds
        reduction, ignore_index, W = ctx.reduction, ctx.ignore_index, ctx.W

        gX = torch.zeros_like(Xf)
        weight = getattr(linear, "weight", None)
        bias = getattr(linear, "bias", None)
        want_w = weight is not None and weight.requires_grad
        want_b = bias is not None and bias.requires_grad
        gW = torch.zeros_like(weight) if want_w else None
        gB = torch.zeros_like(bias) if want_b else None

        for a, b in bounds:
            xb = Xf[a:b].detach().requires_grad_(True)
            lb = _slice(labels_f, a, b)
            with torch.enable_grad():
                local = ff(xb, linear, lb)  # recompute — builds a LOCAL graph, no hardcoded derivative
            inputs = [xb] + ([weight] if want_w else []) + ([bias] if want_b else [])
            grads = torch.autograd.grad(local, inputs)  # differentiate the transformation itself
            if reduction == "mean":
                w = _weight(lb, ignore_index)
                # Mirror the forward's all-ignored-chunk gate: grads of a NaN local are not
                # guaranteed zero for every transformation, and NaN*0 = NaN would leak into gX/gW.
                grads = [torch.where(w > 0, g, torch.zeros_like(g)) for g in grads]
                scale = torch.where(w > 0, w / W, w.new_zeros(())) * dY
            else:
                scale = 1.0 * dY
            gi = 0
            gX[a:b] = grads[gi] * scale
            gi += 1
            if want_w:
                gW += grads[gi] * scale
                gi += 1
            if want_b:
                gB += grads[gi] * scale
                gi += 1

        if want_w:  # accumulate in-place: weight is a non-tensor input, so this is the only grad path
            weight.grad = gW if weight.grad is None else weight.grad + gW
        if want_b:
            bias.grad = gB if bias.grad is None else bias.grad + gB
        # grads must line up with forward's 8 inputs (only X is a differentiable tensor input)
        return gX.reshape(ctx.orig_shape), None, None, None, None, None, None, None


def memory_efficient_linear(X, linear, labels, forward_function=transformation_function,
                            n_chunks=None, chunk_size=None, reduction="mean", ignore_index=-100):
    """Chunked, memory-efficient ``forward_function(linear(X).float(), labels)``.

    Pass ``n_chunks`` (near-equal splits) or ``chunk_size`` (explicit). ``labels`` may be a single
    tensor or an aux tuple (e.g. ``(labels, advantages)`` for GRPO) — it is sliced per chunk. Grads
    for ``linear.weight``/``bias`` land in their ``.grad``; the returned scalar's ``.backward()`` fills
    ``X.grad``.
    """
    if n_chunks is None and chunk_size is None:
        n_chunks = 4
    return MemoryEfficientLinear.apply(
        X, linear, labels, forward_function, n_chunks, chunk_size, reduction, ignore_index
    )


# --------------------------------------------------------------------------------------------------
# example generic transformations (prove the Function is not CE-specific)
# --------------------------------------------------------------------------------------------------
def mse_transformation(batch, linear, targets):
    """A non-CE transformation: up-project (fp32) then mean-squared-error to a dense target."""
    x = linear(batch).float()
    return torch.nn.functional.mse_loss(x, targets.float(), reduction="mean")


def grpo_transformation(batch, linear, aux):
    """GRPO policy-gradient surrogate: ``-(logp(token) * advantage).mean()`` over tokens (fp32).

    ``aux = (target_ids, advantages)``; up-project on the fly (no full-logit materialization)."""
    target_ids, advantages = aux
    x = linear(batch).float()  # (tokens, vocab) — one chunk's worth
    logp = torch.log_softmax(x, dim=-1)
    token_logp = logp.gather(-1, target_ids.view(-1, 1)).squeeze(-1)
    return -(token_logp * advantages.view(-1)).mean()


# --------------------------------------------------------------------------------------------------
# Drop-in LM-head cross-entropy (the common case) built on the generic Function above.
# --------------------------------------------------------------------------------------------------
class _WeightHolder:
    """Duck-typed stand-in for an ``nn.Linear`` — exposes ``.weight``/``.bias`` so the Function can read
    them and accumulate their ``.grad`` in-place, using the passed tensors directly (no copy) so grads
    flow to a **tied** weight (e.g. ``lm_head.weight is embed_tokens.weight``) exactly once."""

    def __init__(self, weight, bias=None):
        self.weight = weight
        self.bias = bias

    def __call__(self, x):
        return torch.nn.functional.linear(x, self.weight, self.bias)


def _ce_loss(logits_fp32, labels, ignore_index, softcap):
    if softcap is not None:  # Gemma-2-style logit soft-capping (off by default)
        logits_fp32 = softcap * torch.tanh(logits_fp32 / softcap)
    return torch.nn.functional.cross_entropy(
        logits_fp32, labels, ignore_index=ignore_index, reduction="mean")


def chunked_lm_head_loss(hidden, lm_head_weight, labels, bias=None, chunk_size=None, n_chunks=8,
                         ignore_index=-100, softcap=None):
    """Memory-efficient LM-head cross-entropy — a drop-in for ``F.cross_entropy(hidden @ W.T, labels)``.

    ``hidden`` (…, hidden_dim), ``lm_head_weight`` (vocab, hidden_dim), ``labels`` (…) **already shifted
    by the caller** (``labels[i]`` is the target for ``hidden[i]``). Never materializes the full
    ``(tokens, vocab)`` logits; the ``.float()`` upcast happens inside each chunk. Grads flow to
    ``hidden.grad`` and ``lm_head_weight.grad`` (accumulated once, tie-safe). ``ignore_index`` tokens
    contribute 0 and are excluded from the mean's denominator.
    """
    holder = _WeightHolder(lm_head_weight, bias)

    def ce(batch, linear, lab):
        logits = linear(batch).float()  # up-project one chunk to vocab (fp32 upcast kept)
        return _ce_loss(logits, lab, ignore_index, softcap)

    return memory_efficient_linear(hidden, holder, labels, ce, n_chunks=n_chunks,
                                   chunk_size=chunk_size, ignore_index=ignore_index)
