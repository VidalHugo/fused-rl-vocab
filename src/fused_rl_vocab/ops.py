"""First-order operators. Only inputs and O(tokens) statistics survive forward."""

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .kernels import score_grad, statistics

DEFAULT_BUDGET = 32 << 20


def _check(x, y, size, weight=None, bias=None):
    if not isinstance(size, int) or size <= 0:
        raise ValueError("Chunk size must be a positive integer")
    if x.ndim != 2 or not x.numel() or y.shape != x.shape[:1] or not x.is_floating_point():
        raise ValueError("Expected nonempty floating [N,D] and labels [N]")
    if y.device != x.device or y.dtype not in (torch.int32, torch.int64):
        raise ValueError("Labels must be int32/int64 on the input device")
    if weight is not None:
        if weight.ndim != 2 or not weight.numel() or weight.shape[1] != x.shape[1]:
            raise ValueError("Expected [V,D] weight")
        if bias is not None and bias.shape != weight.shape[:1]:
            raise ValueError("Expected [V] bias")
        for p in (weight, bias):
            if p is not None and (p.dtype != x.dtype or p.device != x.device):
                raise ValueError("Input and head must share a device and dtype")


class _Scores(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, entropy):
        lp, h, maximum, log_z = statistics(x, y, entropy)
        ctx.save_for_backward(x, y, maximum, log_z, h)
        ctx.set_materialize_grads(False)
        return lp, h

    @staticmethod
    @once_differentiable
    def backward(ctx, g, e):
        return score_grad(*ctx.saved_tensors, g, e), None, None


def fused_logprob_entropy(logits, labels, compute_entropy=True):
    """Score already projected [..., V] logits against integer [...] labels."""
    if logits.ndim < 2 or logits.shape[:-1] != labels.shape:
        raise ValueError("Need one label per logit row")
    x = logits.flatten(0, -2).contiguous()
    y = labels.reshape(-1)
    _check(x, y, 1)
    lp, h = _Scores.apply(x, y.long().contiguous(), compute_entropy)
    return lp.view_as(labels), h.view_as(labels) if compute_entropy else None


def _width(budget, rows, cols, itemsize):
    # At least one row must fit. Split even small batches to bound live logits.
    width = min((rows + 1) // 2, max(1, budget // (cols * itemsize)))
    return width // 128 * 128 if width >= 128 else width


def _slice(x, s):
    return None if x is None else x[s]


class ChunkedFusedLinearLogProbs(torch.autograd.Function):
    """Project token blocks in forward. Recompute vocabulary blocks for trainable heads."""

    @staticmethod
    def forward(ctx, hidden, weight, bias, labels, compute_entropy, chunk_budget_bytes):
        _check(hidden, labels, chunk_budget_bytes, weight, bias)
        y = labels.long().contiguous()
        n, v = len(y), len(weight)
        ctx.rows = _width(chunk_budget_bytes, n, v, hidden.element_size())
        ctx.cols = _width(chunk_budget_bytes, v, n, hidden.element_size())
        ctx.set_materialize_grads(False)
        dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        lp, maximum, log_z = torch.empty((3, n), device=hidden.device, dtype=dtype)
        h = torch.empty_like(lp) if compute_entropy else None
        with torch.autocast(hidden.device.type, enabled=False):
            for i in range(0, n, ctx.rows):
                s = slice(i, i + ctx.rows)
                logits = F.linear(hidden[s], weight, bias)
                lp[s], entropy, maximum[s], log_z[s] = statistics(logits, y[s], compute_entropy)
                if compute_entropy:
                    h[s] = entropy
                del logits
        ctx.save_for_backward(hidden, weight, bias, y, maximum, log_z, h)
        return lp, h

    @staticmethod
    @once_differentiable
    def backward(ctx, g, e):
        x, w, b, y, maximum, log_z, h = ctx.saved_tensors
        need_x, need_w, need_b = ctx.needs_input_grad[:3]
        acc = maximum.dtype
        dx = torch.zeros_like(x, dtype=acc) if need_x else None
        dw = torch.empty_like(w) if need_w else None
        db = torch.zeros_like(b, dtype=acc) if need_b else None
        with torch.autocast(x.device.type, enabled=False):
            if need_w:
                # Each dW tile is final after one GEMM over all tokens. Avoid
                # allocating a second full [V,D] gradient accumulator in fp32.
                for j in range(0, len(w), ctx.cols):
                    s = slice(j, j + ctx.cols)
                    z = F.linear(x, w[s], _slice(b, s))
                    dz = score_grad(z, y, maximum, log_z, h, g, e, j, reuse=True)
                    torch.mm(dz.T, x, out=dw[s])
                    if need_x:
                        dx.add_(dz @ w[s])
                    if need_b:
                        db[s] = dz.sum(0, dtype=acc)
                    del z, dz
            else:
                # Frozen weights allow dX to be emitted one token block at a time.
                for i in range(0, len(x), ctx.rows):
                    s = slice(i, i + ctx.rows)
                    z = F.linear(x[s], w, b)
                    dz = score_grad(
                        z,
                        y[s],
                        maximum[s],
                        log_z[s],
                        _slice(h, s),
                        _slice(g, s),
                        _slice(e, s),
                        reuse=True,
                    )
                    if need_x:
                        dx[s] = dz @ w
                    if need_b:
                        db.add_(dz.sum(0, dtype=acc))
                    del z, dz
        return (
            dx.to(x.dtype) if need_x else None,
            dw,
            db.to(b.dtype) if need_b else None,
            None,
            None,
            None,
        )


def fused_linear_logprob_entropy(hidden, weight, labels, bias=None, chunk_budget_bytes=DEFAULT_BUDGET):
    """Return two [N] tensors for hidden [N,D], weight [V,D] and targets [N]."""
    return ChunkedFusedLinearLogProbs.apply(hidden, weight, bias, labels, True, chunk_budget_bytes)


def fused_linear_nll(hidden, weight, labels, bias=None, chunk_budget_bytes=DEFAULT_BUDGET):
    """Mean negative log likelihood without entropy reduction."""
    lp, _ = ChunkedFusedLinearLogProbs.apply(hidden, weight, bias, labels, False, chunk_budget_bytes)
    return -lp.mean()


def _native(x, weight, labels, bias):
    z = F.linear(x, weight, bias)
    logp = (z if z.dtype == torch.float64 else z.float()).log_softmax(-1)
    return logp.gather(1, labels[:, None]).flatten(), -(logp.exp() * logp).sum(1)


def chunked_checkpoint_linear_logprob_entropy(hidden, weight, labels, bias=None, chunk_tokens=256):
    """PyTorch baseline with non-reentrant activation checkpointing."""
    _check(hidden, labels, chunk_tokens, weight, bias)
    parts = [
        checkpoint(_native, x, weight, y, bias, use_reentrant=False, preserve_rng_state=False)
        for x, y in zip(hidden.split(chunk_tokens), labels.long().split(chunk_tokens), strict=True)
    ]
    return tuple(torch.cat(t) for t in zip(*parts))
