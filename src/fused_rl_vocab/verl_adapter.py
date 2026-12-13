"""Response-only projection for unsharded causal language models."""

import math

import torch

from .ops import DEFAULT_BUDGET, ChunkedFusedLinearLogProbs


def extract_lm_backbone_hidden(model, input_ids, attention_mask=None, **kwargs):
    """Pair these features with input_ids[:, 1:] or its final response suffix."""
    output = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, **kwargs)
    head = model.lm_head
    return output.last_hidden_state[:, :-1], head.weight, getattr(head, "bias", None)


def compute_fused_logprob_entropy(
    hidden_states,
    lm_head_weight,
    labels,
    response_mask=None,
    *,
    lm_head_bias=None,
    temperature=1.0,
    chunk_budget_bytes=DEFAULT_BUDGET,
    compute_entropy=True,
):
    """Gather response positions before projection and scatter zeros to skipped positions."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")
    if hidden_states.ndim not in (2, 3) or hidden_states.shape[:-1] != labels.shape:
        raise ValueError("Expected aligned hidden states and labels")
    x = hidden_states.flatten(0, -2)
    y = labels.flatten()
    index = None
    if response_mask is not None:
        if response_mask.shape != labels.shape:
            raise ValueError("Mask and labels must have equal shapes")
        index = torch.where(response_mask.flatten() > 0)[0]
        x, y = x.index_select(0, index), y.index_select(0, index)
    if not y.numel():
        zero = x.sum().float() + lm_head_weight[:0].sum().float()
        if lm_head_bias is not None:
            zero = zero + lm_head_bias[:0].sum().float()
        lp = zero.expand_as(labels)
        return lp, lp if compute_entropy else None
    bias = lm_head_bias
    if temperature != 1.0:
        x = x / temperature
        if bias is not None:
            bias = bias / temperature
    lp, h = ChunkedFusedLinearLogProbs.apply(
        x, lm_head_weight, bias, y, compute_entropy, chunk_budget_bytes
    )

    def scatter(values):
        if index is not None:
            values = values.new_zeros(labels.numel()).index_copy_(0, index, values)
        return values.view_as(labels)

    return scatter(lp), scatter(h) if compute_entropy else None
