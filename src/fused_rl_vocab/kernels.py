"""Split-vocabulary reductions and vector-Jacobian products for finite logits."""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _partial_stats(X, Max, Mass, Moment, V, Tiles, ENT: tl.constexpr, BLOCK: tl.constexpr):
        # One program per contiguous tile. All reductions use fp32, including
        # when X is bf16. Store moments relative to the local max to avoid
        # subtracting large, nearly equal E[x] and log Z in the entropy.
        q = tl.program_id(0)
        row = (q // Tiles).to(tl.int64)
        cols = q % Tiles * BLOCK + tl.arange(0, BLOCK)
        mask = cols < V
        x = tl.load(X + row * V + cols, mask, other=-float("inf")).to(tl.float32)
        m = tl.max(x, 0)
        z = tl.where(mask, x - m, 0.0)
        p = tl.where(mask, tl.exp(z), 0.0)
        tl.store(Max + q, m)
        tl.store(Mass + q, tl.sum(p, 0))
        if ENT:
            tl.store(Moment + q, tl.sum(p * z, 0))

    @triton.jit
    def _row_stats(
        Target, Max, Mass, Moment, LP, H, M, LogZ, Tiles, ENT: tl.constexpr, BLOCK: tl.constexpr
    ):
        # For tile t, s_t = sum exp(x-m_t), u_t = sum (x-m_t) exp(x-m_t).
        # Rebase at m=max m_t. With d_t=m_t-m, the global denominator is
        # S=sum exp(d_t)s_t and the first moment is U=sum exp(d_t)(u_t+d_t*s_t).
        # Thus log p_y=(x_y-m)-log S, H=log S-U/S.
        row = tl.program_id(0)
        j = tl.arange(0, BLOCK)
        mask = j < Tiles
        idx = row * Tiles + j
        local = tl.load(Max + idx, mask, other=-float("inf"))
        m = tl.max(local, 0)
        d = tl.where(mask, local - m, 0.0)
        f = tl.exp(d)
        s = tl.load(Mass + idx, mask, other=0.0)
        total = tl.sum(f * s, 0)
        log_z = tl.log(total)
        tl.store(M + row, m)
        tl.store(LogZ + row, log_z)
        tl.store(LP + row, (tl.load(Target + row).to(tl.float32) - m) - log_z)
        if ENT:
            u = tl.load(Moment + idx, mask, other=0.0)
            tl.store(H + row, log_z - tl.sum(f * (u + d * s), 0) / total)

    @triton.jit
    def _score_grad(
        X,
        Y,
        M,
        LogZ,
        H,
        G,
        E,
        DX,
        V,
        Start,
        Tiles,
        USE_G: tl.constexpr,
        USE_E: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # log p_i = x_i - m - log S. For independent cotangents g and e,
        # dL/dx_i = g (1[i=y] - p_i) - e p_i (log p_i + H).
        # Start is the *global* vocabulary offset. Every tile uses full-row
        # statistics even when y lies outside the current projection.
        q = tl.program_id(0)
        row = (q // Tiles).to(tl.int64)
        col = q % Tiles * BLOCK + tl.arange(0, BLOCK)
        idx = row * V + col
        x = tl.load(X + idx, col < V, other=0.0).to(tl.float32)
        lp = (x - tl.load(M + row)) - tl.load(LogZ + row)
        p = tl.exp(lp)
        dx = tl.full((BLOCK,), 0.0, tl.float32)
        if USE_G:
            target = tl.load(Y + row)
            dx += tl.load(G + row) * ((col + Start == target).to(tl.float32) - p)
        if USE_E:
            dx -= tl.load(E + row) * p * (lp + tl.load(H + row))
        tl.store(DX + idx, dx, col < V)


def supported(x):
    return (
        x.is_cuda and triton is not None and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
    )


def statistics(x, labels, entropy):
    """Return selected log p, optional H, row max and shifted log normalizer."""
    n, v = x.shape
    # Gather checks label bounds before any native pointer indexing.
    target = x.gather(1, labels[:, None]).flatten()
    if not supported(x):
        z = x if x.dtype == torch.float64 else x.float()
        m = z.amax(1)
        shifted = z - m[:, None]
        log_z = shifted.logsumexp(1)
        h = log_z - (shifted * (shifted - log_z[:, None]).exp()).sum(1) if entropy else None
        return target - m - log_z, h, m, log_z
    block = 1024
    tiles = triton.cdiv(v, block)
    with torch.cuda.device(x.device):
        stats = torch.empty((3 if entropy else 2, n * tiles), device=x.device, dtype=torch.float32)
        mx, mass = stats[:2]
        moment = stats[2] if entropy else None
        lp, m, log_z = torch.empty((3, n), device=x.device, dtype=torch.float32)
        h = torch.empty_like(m) if entropy else None
        _partial_stats[(n * tiles,)](x, mx, mass, moment, v, tiles, entropy, block)
        _row_stats[(n,)](
            target,
            mx,
            mass,
            moment,
            lp,
            h,
            m,
            log_z,
            tiles,
            entropy,
            max(16, triton.next_power_of_2(tiles)),
        )
    return lp, h, m, log_z


def score_grad(x, y, m, log_z, h, g, e, start=0, *, reuse=False):
    """Overwrite only private recomputed logits. User inputs are immutable."""
    n, v = x.shape
    if not supported(x):
        logp = (x.to(m.dtype) - m[:, None]) - log_z[:, None]
        p = logp.exp()
        dx = torch.zeros_like(p)
        if g is not None:
            hit = y[:, None] == torch.arange(start, start + v, device=y.device)
            dx.add_(g[:, None] * (hit.to(p.dtype) - p))
        if e is not None:
            dx.sub_(e[:, None] * p * (logp + h[:, None]))
        return dx.to(x.dtype)
    dx = x if reuse else torch.empty_like(x)
    tiles = triton.cdiv(v, 1024)
    with torch.cuda.device(x.device):
        _score_grad[(n * tiles,)](
            x,
            y,
            m,
            log_z,
            h,
            g.contiguous() if g is not None else None,
            e.contiguous() if e is not None else None,
            dx,
            v,
            start,
            tiles,
            g is not None,
            e is not None,
            1024,
        )
    return dx
