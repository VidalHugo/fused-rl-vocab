"""Reproducible forward + backward comparisons, printed as JSON lines."""

import argparse
import gc
import inspect
import json
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from fused_rl_vocab import (
    chunked_checkpoint_linear_logprob_entropy,
    fused_linear_logprob_entropy,
    fused_linear_nll,
)
from fused_rl_vocab.kernels import supported


def eager_ce(x, w, y):
    return F.cross_entropy(F.linear(x, w).float(), y)


def regularized(lp, h):
    return -lp.mean() - 0.01 * h.mean()


def eager_rl(x, w, y):
    logp = F.linear(x, w).float().log_softmax(1)
    return regularized(logp.gather(1, y[:, None]), -(logp.exp() * logp).sum(1))


def liger_ce():
    from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss

    loss = LigerFusedLinearCrossEntropyLoss(reduction="mean")
    first = next(iter(inspect.signature(loss.forward).parameters))
    if first in ("_input", "input", "hidden_states"):
        return lambda x, w, y: loss(x, w, y)
    return lambda x, w, y: loss(w, x, y)


def measure(fn, x, w, y, reps, warmup):
    def step():
        loss = fn(x, w, y)
        torch.autograd.grad(loss, (x, w))
        return loss.detach()

    for _ in range(warmup):
        step()
    if x.is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        value = step()
        if x.is_cuda:
            torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - start))
    ms = statistics.median(times)
    peak = torch.cuda.max_memory_allocated() / 2**20 if x.is_cuda else None
    if not torch.isfinite(value):
        raise ArithmeticError("Nonfinite loss")
    return dict(
        status="ok",
        loss=value.item(),
        fwd_bwd_ms=ms,
        tokens_per_sec=len(x) * 1000 / ms,
        peak_fwd_bwd_mib=peak,
    )


def run(a):
    torch.manual_seed(42)
    device = torch.device(a.device)
    dtype = (
        torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    )
    n, d, v = (
        (512, 512, 32768)
        if a.smoke_test and device.type == "cuda"
        else ((64, 64, 1024) if a.smoke_test else (a.tokens, a.hidden, a.vocab))
    )
    reps, warmup = (5, 2) if a.smoke_test else (a.reps, 5)
    x = torch.randn(n, d, device=device, dtype=dtype, requires_grad=True)
    w = (torch.randn(v, d, device=device, dtype=dtype) / d**0.5).requires_grad_()
    y = torch.randint(v, (n,), device=device)
    name = torch.cuda.get_device_name() if x.is_cuda else "CPU"
    meta = dict(
        gpu_name=name,
        torch=str(torch.__version__),
        dtype=str(dtype),
        N=n,
        H=d,
        V=v,
        warmup=warmup,
        reps=reps,
        seed=42,
    )
    backend = "fused_triton" if supported(x) else "chunked_torch"
    methods = [
        ("nll", backend, lambda: fused_linear_nll),
        ("nll", "eager", lambda: eager_ce),
        ("nll", "liger", liger_ce),
        ("nll", "torch.compile", lambda: torch.compile(eager_ce, fullgraph=True)),
        (
            "nll-0.01*entropy",
            backend,
            lambda: lambda *xs: regularized(*fused_linear_logprob_entropy(*xs)),
        ),
        (
            "nll-0.01*entropy",
            "chunked_ckpt",
            lambda: lambda *xs: regularized(*chunked_checkpoint_linear_logprob_entropy(*xs)),
        ),
        ("nll-0.01*entropy", "eager", lambda: eager_rl),
        ("nll-0.01*entropy", "torch.compile", lambda: torch.compile(eager_rl, fullgraph=True)),
    ]
    for objective, impl, make in methods:
        gc.collect()
        if x.is_cuda:
            torch.cuda.empty_cache()
        row = dict(meta, objective=objective, impl=impl)
        try:
            if impl == "liger" and not x.is_cuda:
                row.update(status="cuda_required")
            elif impl == "torch.compile" and (a.skip_compile or (a.smoke_test and not x.is_cuda)):
                row.update(status="skipped")
            else:
                row.update(measure(make(), x, w, y, reps, warmup))
        except torch.cuda.OutOfMemoryError:
            row.update(status="cuda_oom")
        except Exception as exc:
            if impl not in ("liger", "torch.compile"):
                raise
            row.update(
                status="not_installed" if isinstance(exc, ImportError) else "error",
                reason=str(exc)[:500],
            )
        print(json.dumps(row), flush=True)
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--skip-compile", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--hidden", type=int, default=1536)
    parser.add_argument("--vocab", type=int, default=151936)
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--output", type=Path, help="Also write an array of all results")
    args = parser.parse_args()
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if min(args.tokens, args.hidden, args.vocab, args.reps) < 1:
        parser.error("Dimensions and repetitions must be positive")
    rows = list(run(args))
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8", newline="\n")
    if any(r["status"] != "ok" and r["impl"] in ("fused_triton", "chunked_torch") for r in rows):
        raise SystemExit("A primary benchmark failed")


if __name__ == "__main__":
    main()
