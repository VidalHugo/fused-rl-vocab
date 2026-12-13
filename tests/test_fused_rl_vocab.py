"""Numerical tests with a dense, independently differentiated reference."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

import fused_rl_vocab as fr
from fused_rl_vocab import kernels

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            kernels.triton is None or not torch.cuda.is_available(), reason="Requires CUDA and Triton"
        ),
    ),
]


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(83)


def dense(z, y):
    p = (z.double() if z.dtype == torch.float64 else z.float()).log_softmax(-1)
    return p.gather(-1, y.long().unsqueeze(-1)).squeeze(-1), -(p.exp() * p).sum(-1)


def compare(outputs, expected, inputs, mode="both", tol=2e-5):
    for got, ref in zip(outputs, expected, strict=True):
        torch.testing.assert_close(got, ref, atol=tol, rtol=tol)
    use = {"lp": [0], "entropy": [1], "both": [0, 1]}[mode]
    # Independent, non-contiguous upstream gradients exercise both backward paths.
    grads = [torch.randn(*expected[i].shape, 2, device=inputs[0].device)[..., 1] for i in use]

    def vjp(pair):
        return torch.autograd.grad([pair[i] for i in use], inputs, grads)

    for got, ref in zip(vjp(outputs), vjp(expected), strict=True):
        torch.testing.assert_close(got, ref, atol=tol, rtol=tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["lp", "entropy", "both"])
@pytest.mark.parametrize("train_weight", [False, True])
def test_head(device, mode, train_weight):
    x = torch.randn(11, 24, device=device, requires_grad=True)
    w = (torch.randn(2061, 24, device=device) * 0.1).requires_grad_(train_weight)
    b = torch.randn(2061, device=device, requires_grad=True)
    y = torch.tensor([0, 2060, 1024, 3, 512, 17, 1400, 278, 42, 1000, 1801], device=device)
    if device == "cuda":
        assert kernels.supported(x)
    out = fr.fused_linear_logprob_entropy(x, w, y, b, chunk_budget_bytes=17000)
    compare(out, dense(F.linear(x, w, b), y), [x, w, b] if train_weight else [x, b], mode)


@pytest.mark.parametrize("device", DEVICES)
def test_logits(device):
    x = (torch.randn(2, 7, 2053, device=device) + 10000).transpose(0, 1).requires_grad_()
    before = x.detach().clone()
    y = torch.randint(2053, x.shape[:-1], device=device, dtype=torch.int32)
    compare(fr.fused_logprob_entropy(x, y), dense(x, y), [x])
    assert torch.equal(before, x)


@pytest.mark.parametrize("device", DEVICES)
def test_nll_checkpoint_and_trainable_weight_only(device):
    x = torch.randn(5, 6, device=device)
    w = torch.randn(37, 6, device=device, requires_grad=True)
    y = torch.arange(5, device=device)
    compare(
        fr.chunked_checkpoint_linear_logprob_entropy(x, w, y, chunk_tokens=2), dense(x @ w.T, y), [w]
    )
    compare(
        [fr.fused_linear_nll(x, w, y, chunk_budget_bytes=79)], [F.cross_entropy(x @ w.T, y)], [w], "lp"
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("entropy", [True, False])
@pytest.mark.parametrize("temperature", [0.65, 1.0, 1.7])
def test_mask_and_temperature(device, entropy, temperature):
    x = torch.randn(2, 6, 9, device=device, requires_grad=True)
    w = torch.randn(55, 9, device=device, requires_grad=True)
    b = torch.randn(55, device=device, requires_grad=True)
    mask = torch.tensor([[0, 0, 1, 1, 0, 1], [0, 0, 0, 1, 1, 0]], device=device).bool()
    y = torch.randint(55, mask.shape, device=device)
    lp, h = fr.compute_fused_logprob_entropy(
        x,
        w,
        y.masked_fill(~mask, -100),
        mask,
        lm_head_bias=b,
        temperature=temperature,
        compute_entropy=entropy,
    )
    ref = [z.masked_fill(~mask, 0) for z in dense(F.linear(x, w, b) / temperature, y)]
    if entropy:
        compare([lp, h], ref, [x, w, b], tol=6e-5)
    else:
        assert h is None
        compare([lp], ref[:1], [x, w, b], "lp", 6e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_empty_mask(device):
    x, w, b = [torch.randn(*s, device=device, requires_grad=True) for s in [(3, 2), (5, 2), (5,)]]
    y = torch.full((3,), -100, device=device)
    lp, h = fr.compute_fused_logprob_entropy(x, w, y, y > 0, lm_head_bias=b)
    assert not lp.any() and not h.any()
    (lp + h).sum().backward()
    assert all(not p.grad.any() for p in (x, w, b))


@pytest.mark.parametrize("device", DEVICES[1:])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision(device, dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("bf16 unsupported")
    x = torch.randn(17, 64, device=device, dtype=dtype, requires_grad=True)
    w = (torch.randn(4099, 64, device=device, dtype=dtype) * 0.05).requires_grad_()
    y = torch.randint(len(w), (len(x),), device=device)
    compare(
        fr.fused_linear_logprob_entropy(x, w, y, chunk_budget_bytes=32768),
        dense(x @ w.T, y),
        [x, w],
        tol=0.005 if dtype == torch.float16 else 0.025,
    )


@pytest.mark.parametrize("variant", ["grpo", "dr_grpo"])
def test_objective(variant):
    a, frac = fr.compute_group_advantages(torch.tensor([0.0, 2.0, 1.0, 1.0]), 2, variant)
    assert frac == 0.5
    scale = 1 / (2**0.5 + 1e-6) if variant == "grpo" else 1.0
    torch.testing.assert_close(a, torch.tensor([-scale, scale, 0.0, 0.0]))
    lp = torch.zeros(2, 3, requires_grad=True)
    old = torch.zeros_like(lp, requires_grad=True)
    mask = torch.tensor([[1, 0, 0], [1, 1, 1]])
    h = torch.ones_like(lp, requires_grad=True)
    loss, metrics = fr.grpo_policy_loss(
        lp, old, None, a[:2], mask, variant=variant, entropy=h, entropy_coef=0.1, max_response_len=4
    )
    assert loss.item() == pytest.approx(-0.1 if variant == "grpo" else -0.35)
    assert metrics["ratio_mean"] == 1 and not metrics["pg_loss"].requires_grad
    loss.backward()
    assert old.grad is None and lp.grad[0, 1] == 0 and h.grad[1, 0].item() == pytest.approx(-0.025, abs=1e-6)


def test_clipping_kl_and_drift():
    lp = torch.tensor([[2.0, 0.5, 12.0]]).log().requires_grad_()
    mask = torch.tensor([[1, 1, 0]])
    ref = torch.zeros_like(lp, requires_grad=True)
    loss, m = fr.grpo_policy_loss(lp, ref, ref, torch.tensor([[1.0, -1.0, 0.0]]), mask, kl_coef=0.1)
    assert m["clip_frac"].item() == 1 and m["pg_loss"].item() == pytest.approx(-0.2, abs=1e-6)
    assert m["kl"].item() == pytest.approx(0.25, abs=1e-6)
    loss.backward()
    assert ref.grad is None and lp.grad[0, 2] == 0
    drift = fr.train_infer_drift_metrics(lp, ref, mask)
    assert drift["ratio_drift_max_abs"].item() == 1
    assert drift["kl_infer_train"].item() == pytest.approx(0.25, abs=1e-6)
    assert drift["train_infer_lp_max_abs"].item() == pytest.approx(0.693147, abs=1e-6)


def test_backbone_and_validation():
    ids = torch.arange(5)[None, :]
    head = torch.nn.Linear(1, 5)

    def model(input_ids, attention_mask, use_cache):
        assert not use_cache
        return SimpleNamespace(last_hidden_state=input_ids[..., None].float())

    x, w, b = fr.extract_lm_backbone_hidden(SimpleNamespace(lm_head=head, model=model), ids)
    assert torch.equal(x[..., 0], ids[:, :-1]) and w is head.weight and b is head.bias
    for temp in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            fr.compute_fused_logprob_entropy(x, w, ids[:, 1:], temperature=temp)
    with pytest.raises(ValueError):
        fr.compute_fused_logprob_entropy(x, w, ids[:, 1:], ids)
    with pytest.raises(ValueError):
        fr.compute_group_advantages(ids, 2)
    with pytest.raises(ValueError):
        fr.fused_linear_nll(x[0], w, ids[0, 1:], chunk_budget_bytes=0)


def test_double_gradcheck():
    x = torch.randn(3, 4, dtype=torch.double, requires_grad=True)
    w = torch.randn(5, 4, dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b: fr.fused_linear_logprob_entropy(a, b, torch.arange(3), chunk_budget_bytes=24),
        (x, w),
    )
