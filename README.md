# fused-rl-vocab

[![CI](https://github.com/VidalHugo/fused-rl-vocab/actions/workflows/ci.yml/badge.svg)](https://github.com/VidalHugo/fused-rl-vocab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[简体中文](README_ZH.md) · PyTorch 2.4+ · Python 3.10+ · Verified on **A100-SXM4-80GB / L4 / RTX 5060**

Compute selected token log probabilities and differentiable full-vocabulary entropy for a causal policy. Gather only response positions before the LM head. Backpropagate through both outputs without retaining a dense token-by-vocabulary activation.

## Install and run

Install the PyTorch build for your hardware first. CPU execution uses native PyTorch. The CUDA extra targets Linux with a compatible Triton build.

```bash
git clone https://github.com/VidalHugo/fused-rl-vocab.git
cd fused-rl-vocab
python -m pip install -e .
# Linux CUDA with tests
python -m pip install -e '.[cuda,dev]'
python -m pytest -q
```

The example uses already aligned prediction positions and targets. It trains a small head on synthetic data.

```python
import torch
from fused_rl_vocab import compute_fused_logprob_entropy

device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(2, 6, 64, device=device, requires_grad=True)
w = torch.nn.Parameter(torch.randn(4096, 64, device=device) / 8)
targets = torch.randint(4096, (2, 6), device=device)
mask = torch.arange(6, device=device).expand(2, -1) >= 2
lp, entropy = compute_fused_logprob_entropy(x, w, targets, mask, temperature=0.8)
loss = -(lp + 0.01 * entropy)[mask].mean()
loss.backward()
print(loss.item(), x.grad.norm().item(), w.grad.norm().item())
```

## How it works

```mermaid
graph LR
  A[Hidden states] --> B[Gather response rows]
  B --> C[Linear projection by token block]
  W[Head weight] --> C
  C --> D[Tile max, mass and moment]
  D --> E[Full-row reduction]
  E --> F[Log p and entropy]
  E --> G[Saved row statistics]
  F --> H[Policy loss]
  H -->|dLP and dH| I[Recompute and differentiate]
  G --> I
  W --> I
  I --> J[Hidden, weight and bias gradients]
```

For logits $z=(Wx+b)/T$, write $p=\mathrm{softmax}(z)$, $\ell=\log p_y$ and $H=-\sum_i p_i\log p_i$. The full row participates in the normalization, including tiles that do not contain the target. With $m=\max_i z_i$, the kernels reduce shifted sums in FP32.

$$
S=\sum_i e^{z_i-m},\qquad
H=\log S-\frac{\sum_i (z_i-m)e^{z_i-m}}{S}.
$$

For independent incoming derivatives $g=\partial L/\partial\ell$ and $e=\partial L/\partial H$, the fused backward computes

$$
\frac{\partial L}{\partial z_i}
=g(\mathbf{1}_{i=y}-p_i)-e\,p_i(\log p_i+H).
$$

Forward chunks tokens. For trainable weights, backward recomputes vocabulary slices and writes each weight-gradient slice once. Frozen heads recompute token blocks. The default 32 MiB budget targets one logits tile, with a minimum of one row or column. Parameters, gradients, GEMM workspace and native fallback temporaries consume additional memory. The custom operators implement first-order derivatives for finite logits.

## Interfaces

| Entry point | Inputs and result |
|---|---|
| `fused_logprob_entropy` | Existing logits `[..., V]` and integer labels `[...]` → log p and entropy in nats |
| `fused_linear_logprob_entropy` | Hidden `[N,D]`, weight `[V,D]`, labels `[N]`, optional bias `[V]` → two vectors |
| `fused_linear_nll` | Same inputs → mean NLL, skipping the entropy moment |
| `chunked_checkpoint_linear_logprob_entropy` | PyTorch checkpoint reference, default 256 tokens |
| `compute_fused_logprob_entropy` | Also accepts `[B,T,D]` with a response mask. Masked outputs are zero. Use `compute_entropy=False` to return `(lp, None)` |
| `train_infer_drift_metrics` | Active-token deviations of training log p and training/inference probability ratio |

Use the same dtype and device for hidden states, weights and bias. Labels must index the vocabulary on active rows. The adapter divides hidden states and bias by temperature before projection, so low-precision results can differ from post-projection division.

### GRPO and Dr.GRPO

```python
from fused_rl_vocab import compute_group_advantages, grpo_policy_loss

# Recompute after the first backward. Both responses share one prompt.
lp, entropy = compute_fused_logprob_entropy(x, w, targets, mask, temperature=0.8)
variant = "dr_grpo"
adv, active_fraction = compute_group_advantages(torch.tensor([0., 1.], device=device), 2, variant)
loss, stats = grpo_policy_loss(
    lp, lp.detach(), None, adv, mask, entropy=entropy, variant=variant,
    max_response_len=4, entropy_coef=0.001,
)
loss.backward()
```

Group contiguous samples by prompt. GRPO centers rewards, divides by sample standard deviation plus epsilon, and averages each response over its valid tokens. Dr.GRPO centers rewards and uses a fixed maximum response length. Both objectives apply PPO clipping and a token-mean entropy bonus. Supply stored rollout log probabilities in training and reference scores when enabling KL regularization. The example uses a ratio of one for a single update.

### veRL integration

The [reference patch](patches/verl/dp_actor_fused_entropy.patch) targets the padded branch in [veRL v0.5.0](https://github.com/verl-project/verl/blob/v0.5.0/verl/workers/actor/dp_actor.py). Install this package in the worker environment, then run these commands from the veRL checkout.

```bash
PATCH=/absolute/path/to/fused-rl-vocab/patches/verl/dp_actor_fused_entropy.patch
git apply --check "$PATCH"
git apply "$PATCH"
```

Set `use_response_fused_head=true`, `use_remove_padding=false` and `use_fused_kernels=false` in the actor config. Use a local, unsharded text model with a plain linear LM head and no extra logit transforms. The adapter pairs `hidden[:, :-1]` with next-token labels, selects the response suffix and returns zeros for padding. The patch reverses the output order for the actor. Packed, multimodal and sharded execution are outside this integration. The patch has been checked for application, without a distributed training run.

## Benchmarks

```bash
# Optional CE comparison on CUDA
python -m pip install --no-deps liger-kernel==0.8.6
python benchmarks/bench_linear_rl_head.py --smoke-test --output smoke.json
python benchmarks/bench_linear_rl_head.py --tokens 4096 --hidden 1536 --vocab 151936 --reps 30 --output full.json
```

### 1. Standalone Linear RL Head (`N=4096, H=1536, V=151,936, BF16`, Qwen2.5-1.5B shape)

Measured on **NVIDIA A100-SXM4-80GB** (`sm_80`, PyTorch 2.14.1+cu130, Triton 3.8.0, `liger-kernel==0.8.6`, 30 reps after 5 warmups, `pytest -q`: **37/37 passed**). Compare only rows with the same objective (`RL` = mean NLL − 0.01 × mean differentiable entropy).

| GPU | Objective | Method | Median ms | Tokens/s | Peak MiB | Notes |
|---|---|---|---:|---:|---:|---|
| A100-SXM4-80GB | RL (`nll - 0.01*ent`) | **Fused Triton (ours)** | **43.16** | **94,905** | **988.4** | **2.44×** faster than Checkpoint, **1.54×** faster & **12.5×** less VRAM than Eager |
| A100-SXM4-80GB | RL (`nll - 0.01*ent`) | PyTorch Chunked Ckpt | 105.31 | 38,894 | 1,813.8 | 256-token chunked recomputation |
| A100-SXM4-80GB | RL (`nll - 0.01*ent`) | PyTorch Eager | 66.46 | 61,632 | 12,344.3 | Materializes full `[4096, 151936]` logits + FP32 softmax |
| A100-SXM4-80GB | RL (`nll - 0.01*ent`) | `torch.compile` | 32.79 | 124,924 | 6,410.3 | 6.5× higher peak VRAM than Fused |
| A100-SXM4-80GB | NLL only | **Fused Triton (ours)** | **42.65** | **96,042** | **988.3** | **2.11×** faster than Liger 0.8.6 |
| A100-SXM4-80GB | NLL only | Liger-Kernel 0.8.6 | 90.18 | 45,420 | 950.8 | NLL only (no differentiable entropy) |
| A100-SXM4-80GB | NLL only | PyTorch Eager | 39.51 | 103,682 | 7,596.3 | 7.7× higher peak VRAM than Fused |
| A100-SXM4-80GB | NLL only | `torch.compile` | 25.51 | 160,556 | 2,120.3 | 2.1× higher peak VRAM than Fused |

At `N=8192, H=2048, V=151,936, BF16` (Qwen2.5 vocab scaling):

![A100-80GB Fused RL Vocab vs Liger Benchmark](docs/assets/a100_vocab_vs_liger.png)

- **NVIDIA A100-SXM4-80GB**: `Fused RL` runs in **116.86 ms / 1.36 GiB** (`100% FP32 parity`) vs `Eager RL` **148.42 ms / 23.81 GiB** (**17.5× less VRAM, 1.27× faster**), `Chunked Ckpt` **239.01 ms / 2.37 GiB** (**2.05× faster, 42.4% less VRAM**), and NLL-only `Liger 0.8.6` **136.13 ms** (**1.16× faster**, while Liger fails `grad_w` parity).
- **NVIDIA L4 (22 GiB)**: `Eager RL` hits **`CUDA OOM`**, while `Fused RL` runs in **613.79 ms / 1.36 GiB** (**2.30×** faster than `Chunked Ckpt`, **1.24×–9.31×** faster than `Liger 0.8.6` across `N=1024..8192`).

### 2. Whole-Model Full-Parameter GRPO Actor OOM Wall (`Qwen2.5`, `V=152K`, grad checkpointing)

| Model | GPU | Batch × Seq | `stock_dense` Peak | `fused_triton_rl` Peak | Step Time (`stock_ckpt` → `fused`) |
|---|---|---|---:|---:|---:|
| `Qwen2.5-1.5B-Instruct` | NVIDIA L4 (22 GiB) | `1 × 4096` | 16.00 GiB | **6.28 GiB (-60.8%)** | 1,663 → **1,367 ms (1.22×)** |
| `Qwen2.5-1.5B-Instruct` | NVIDIA L4 (22 GiB) | `4 × 4096` | **CUDA OOM** | **8.17 GiB** | 6,419 → **5,321 ms (1.21×)** |
| `Qwen2.5-7B-Instruct` | NVIDIA A100-80GB | `4 × 4096` | 68.78 GiB | **32.05 GiB (-53.4%)** | 4,701 → **4,519 ms (1.04×)** |
| `Qwen2.5-7B-Instruct` | NVIDIA A100-80GB | `8 × 4096` | **CUDA OOM** | **36.97 GiB** | 9,360 → **9,067 ms (1.03×)** |
| `Qwen2.5-14B-Instruct` | NVIDIA A100-80GB | `4 × 4096` | **CUDA OOM** | **57.98 GiB** | 9,341 → **9,163 ms (1.02×)** |

Also verified on **RTX 5060 Laptop (`sm_120`, 8 GiB)**: `pytest -q` **37/37 passed** (both Windows + WSL2 Linux CUDA).

## License

[MIT](LICENSE) © 2026 Bowen Zhao / VidalHugo.
