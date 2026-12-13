"""Single-policy GRPO and Dr.GRPO objectives on padded response batches."""

import torch


def _variant(name):
    if name not in ("grpo", "dr_grpo"):
        raise ValueError("variant must be grpo or dr_grpo")


@torch.no_grad()
def compute_group_advantages(rewards, group_size, variant="grpo", eps=1e-6):
    """Return flat advantages and the fraction of nonconstant prompt groups."""
    _variant(variant)
    if group_size < 2 or not rewards.numel() or rewards.numel() % group_size or eps <= 0:
        raise ValueError("Need complete groups of at least two responses and positive eps")
    groups = rewards.float().reshape(-1, group_size)
    centered = groups - groups.mean(-1, keepdim=True)
    fraction = (groups.amax(-1) != groups.amin(-1)).float().mean()
    if variant == "grpo":
        centered = centered / (groups.std(-1, keepdim=True) + eps)
    return centered.flatten(), fraction


def _delta(a, b, mask):
    if a.shape != b.shape or mask.shape != a.shape or not a.numel():
        raise ValueError("Log probabilities and mask must share a nonempty shape")
    return (a.float() - b.detach().float()).masked_fill(~mask, 0)


@torch.no_grad()
def train_infer_drift_metrics(train_log_probs, infer_log_probs, response_mask=None):
    """Report drift on active tokens using the inference policy as denominator."""
    mask = (
        torch.ones_like(train_log_probs, dtype=torch.bool)
        if response_mask is None
        else response_mask > 0
    )
    diff = _delta(train_log_probs, infer_log_probs, mask)
    ratio_change = diff.expm1()
    n = mask.sum().clamp_min(1)
    return dict(
        train_infer_lp_max_abs=diff.abs().amax(),
        train_infer_lp_mean_abs=diff.abs().sum() / n,
        ratio_drift_max_abs=ratio_change.abs().amax(),
        kl_infer_train=(ratio_change - diff).clamp_min(0).sum() / n,
    )


def grpo_policy_loss(
    log_probs,
    old_log_probs,
    ref_log_probs,
    advantages,
    response_mask,
    *,
    entropy=None,
    variant="grpo",
    clip_eps=0.2,
    kl_coef=0.0,
    entropy_coef=0.001,
    max_response_len=1024,
):
    """Return scalar loss and detached metrics. Inputs [B,T], advantages [B] or [B,1]/[B,T]."""
    _variant(variant)
    if log_probs.ndim != 2 or max_response_len <= 0 or not 0 <= clip_eps < 1:
        raise ValueError("Expected [B,T], positive response limit and 0 <= clip_eps < 1")
    if kl_coef and ref_log_probs is None:
        raise ValueError("KL regularization requires reference log probabilities")
    mask = response_mask > 0
    diff = _delta(log_probs, old_log_probs, mask)
    ratio = diff.exp()
    adv = advantages.detach().float()
    if adv.ndim == 1:
        adv = adv[:, None]
    if adv.shape not in (log_probs.shape, (len(log_probs), 1)):
        raise ValueError("Invalid advantage shape")
    if entropy is not None and entropy.shape != mask.shape:
        raise ValueError("Invalid entropy shape")
    denominator = mask.sum(-1).clamp_min(1) if variant == "grpo" else max_response_len

    def reduce(t):
        return (t.masked_fill(~mask, 0).sum(-1) / denominator).mean()

    def mean(t):
        return t.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)

    raw = ratio * adv
    clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv
    pg = -reduce(torch.minimum(raw, clipped))
    kl = pg.new_zeros(())
    if ref_log_probs is not None:
        gap = -_delta(log_probs, ref_log_probs, mask)
        kl = reduce((gap.expm1() - gap).clamp_min(0))
    ent = mean(entropy) if entropy is not None else pg.new_zeros(())
    loss = pg + kl_coef * kl - entropy_coef * ent
    metrics = dict(
        pg_loss=pg,
        kl=kl,
        entropy=ent,
        clip_frac=mean((clipped < raw).float()),
        ratio_mean=mean(ratio),
        ratio_max=ratio.masked_fill(~mask, 0).amax(),
        approx_kl=mean(-diff),
    )
    return loss, {k: v.detach() for k, v in metrics.items()}
