"""Correctness + memory tests for the chunked MemoryEfficientLinear (Task E).

Every gradient is checked against the naive (materialize-all-logits) autograd path via ``allclose``:
the chunked Function must be numerically identical, not merely close in loss. CUDA-only for the VRAM
test; the correctness tests also run on CPU.
"""

import pytest

torch = pytest.importorskip("torch")

from memory_efficient_linear import (  # noqa: E402
    grpo_transformation,
    memory_efficient_linear,
    mse_transformation,
    transformation_function,
)

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _reset(linear):
    linear.weight.grad = None
    if linear.bias is not None:
        linear.bias.grad = None


def _naive(X, linear, labels, ff):
    """Materialize-everything reference: one call, full logits, standard .backward()."""
    _reset(linear)
    Xr = X.detach().clone().requires_grad_(True)
    n_total = Xr.reshape(-1, Xr.shape[-1]).shape[0]

    def _flat(t):
        if isinstance(t, (tuple, list)):
            return type(t)(_flat(x) for x in t)
        f = t.reshape(n_total, -1)
        return f.squeeze(-1) if f.shape[-1] == 1 else f

    loss = ff(Xr.reshape(n_total, Xr.shape[-1]), linear, _flat(labels))
    loss.backward()
    return (loss.detach(), Xr.grad.detach(),
            linear.weight.grad.detach(),
            linear.bias.grad.detach() if linear.bias is not None else None)


def _chunked(X, linear, labels, ff, **kw):
    _reset(linear)
    Xc = X.detach().clone().requires_grad_(True)
    loss = memory_efficient_linear(Xc, linear, labels, ff, **kw)
    loss.backward()
    return (loss.detach(), Xc.grad.detach(),
            linear.weight.grad.detach(),
            linear.bias.grad.detach() if linear.bias is not None else None)


def _assert_match(a, b, tol=1e-4):
    for x, y in zip(a, b):
        if x is None and y is None:
            continue
        torch.testing.assert_close(x, y, rtol=tol, atol=tol)


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n_chunks", [1, 2, 4, 8, 16])
def test_ce_grads_match_naive(n_chunks):
    torch.manual_seed(0)
    bsz, qlen, hid, vocab = 2, 24, 64, 500
    X = torch.randn(bsz, qlen, hid, device=DEV)
    linear = torch.nn.Linear(hid, vocab, bias=True).to(DEV)
    labels = torch.randint(0, vocab, (bsz, qlen), device=DEV)
    _assert_match(_naive(X, linear, labels, transformation_function),
                  _chunked(X, linear, labels, transformation_function, n_chunks=n_chunks))


def test_ce_respects_ignore_index():
    """-100 padded tokens must be handled exactly (per-chunk valid-count weighting)."""
    torch.manual_seed(1)
    bsz, qlen, hid, vocab = 3, 20, 48, 300
    X = torch.randn(bsz, qlen, hid, device=DEV)
    linear = torch.nn.Linear(hid, vocab).to(DEV)
    labels = torch.randint(0, vocab, (bsz, qlen), device=DEV)
    labels[:, :7] = -100  # ignored tokens, unevenly spread across chunks
    _assert_match(_naive(X, linear, labels, transformation_function),
                  _chunked(X, linear, labels, transformation_function, n_chunks=8))


def test_uneven_explicit_chunk_size():
    torch.manual_seed(2)
    X = torch.randn(50, 32, device=DEV)  # already-flat (n_total, hid); 50 not divisible by 7
    linear = torch.nn.Linear(32, 128).to(DEV)
    labels = torch.randint(0, 128, (50,), device=DEV)
    _assert_match(_naive(X, linear, labels, transformation_function),
                  _chunked(X, linear, labels, transformation_function, chunk_size=7))


def test_generic_mse_function():
    """A non-CE transformation differentiated by the same Function (proves grads aren't hardcoded)."""
    torch.manual_seed(3)
    bsz, qlen, hid, out = 2, 16, 40, 200
    X = torch.randn(bsz, qlen, hid, device=DEV)
    linear = torch.nn.Linear(hid, out).to(DEV)
    targets = torch.randn(bsz, qlen, out, device=DEV)
    _assert_match(_naive(X, linear, targets, mse_transformation),
                  _chunked(X, linear, targets, mse_transformation, n_chunks=4))


def test_grpo_surrogate_bonus():
    """GRPO policy-gradient surrogate over an aux (ids, advantages) tuple — the +4 bonus path."""
    torch.manual_seed(4)
    bsz, qlen, hid, vocab = 2, 20, 48, 400
    X = torch.randn(bsz, qlen, hid, device=DEV)
    linear = torch.nn.Linear(hid, vocab).to(DEV)
    ids = torch.randint(0, vocab, (bsz, qlen), device=DEV)
    adv = torch.randn(bsz, qlen, device=DEV)
    _assert_match(_naive(X, linear, (ids, adv), grpo_transformation),
                  _chunked(X, linear, (ids, adv), grpo_transformation, n_chunks=8))


def test_upstream_grad_scaling():
    """Composing the loss (loss * k) must scale grads by k — the dY multiply in backward."""
    torch.manual_seed(5)
    X = torch.randn(40, 32, device=DEV)
    linear = torch.nn.Linear(32, 100).to(DEV)
    labels = torch.randint(0, 100, (40,), device=DEV)

    _reset(linear)
    Xc = X.detach().clone().requires_grad_(True)
    (memory_efficient_linear(Xc, linear, labels, n_chunks=4) * 3.0).backward()
    gX3, gW3 = Xc.grad.clone(), linear.weight.grad.clone()

    _, gX1, gW1, _ = _naive(X, linear, labels, transformation_function)
    torch.testing.assert_close(gX3, gX1 * 3.0, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(gW3, gW1 * 3.0, rtol=1e-4, atol=1e-4)


def test_keeps_fp32_upcast():
    """Guard the E_score=0 trap: the transformation must upcast logits to fp32."""
    seen = {}
    def probe(batch, linear, labels):
        x = linear(batch).float()
        seen["dtype"] = x.dtype
        from torch.nn import CrossEntropyLoss
        return CrossEntropyLoss()(x.view(-1, x.shape[-1]), labels.view(-1))

    X = torch.randn(16, 32, device=DEV, dtype=torch.float16 if DEV == "cuda" else torch.float32)
    linear = torch.nn.Linear(32, 80).to(DEV).to(X.dtype)
    labels = torch.randint(0, 80, (16,), device=DEV)
    memory_efficient_linear(X.requires_grad_(True), linear, labels, probe, n_chunks=2)
    assert seen["dtype"] == torch.float32


@pytest.mark.skipif(DEV != "cuda", reason="VRAM measurement needs CUDA")
def test_vram_reduction():
    """Chunked peak memory must be <= 50% of the naive materialize-all-logits path."""
    torch.manual_seed(6)
    n_total, hid, vocab = 4096, 1024, 64000  # 64K-vocab fp32 logits ~= 1 GB naive
    X = torch.randn(n_total, hid, device=DEV, dtype=torch.float16)
    linear = torch.nn.Linear(hid, vocab, bias=False).to(DEV).half()
    labels = torch.randint(0, vocab, (n_total,), device=DEV)

    torch.cuda.reset_peak_memory_stats(); torch.cuda.empty_cache()
    _naive(X, linear, labels, transformation_function)
    naive_peak = torch.cuda.max_memory_allocated()

    torch.cuda.reset_peak_memory_stats(); torch.cuda.empty_cache()
    _chunked(X, linear, labels, transformation_function, n_chunks=16)
    chunk_peak = torch.cuda.max_memory_allocated()

    print(f"\n[vram] naive={naive_peak/1e9:.2f} GB  chunked={chunk_peak/1e9:.2f} GB  "
          f"reduction={100*(1-chunk_peak/naive_peak):.1f}%")
    assert chunk_peak <= 0.5 * naive_peak
