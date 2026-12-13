# fused-rl-vocab

[![CI](https://github.com/VidalHugo/fused-rl-vocab/actions/workflows/ci.yml/badge.svg)](https://github.com/VidalHugo/fused-rl-vocab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English](README.md) · Python 3.10+ · PyTorch 2.4+ · 已在 **A100-SXM4-80GB / L4 / RTX 5060** 真机验证

这个包用于因果语言模型的策略更新。它先筛出回答位置，再计算每个目标词的对数概率和完整词表上的熵。两个输出都可反向传播，前向结束后只保留输入和逐行统计量。

## 安装与最小示例

先安装适合本机的 PyTorch。CPU 使用原生算子，Linux CUDA 环境可安装 Triton 扩展。

```bash
git clone https://github.com/VidalHugo/fused-rl-vocab.git
cd fused-rl-vocab
python -m pip install -e .
python -m pip install -e '.[cuda,dev]'
python -m pytest -q
```

示例中的预测位置与目标词已经对齐。前两个位置作为提示词跳过。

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

## 原理与限制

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

设 $z=(Wx+b)/T$，$p=\mathrm{softmax}(z)$，$\ell=\log p_y$，$H=-\sum_i p_i\log p_i$。前向按词表分块计算局部最大值、指数和与一阶矩，再用全行最大值重新缩放。熵覆盖整个词表。若两个输出的上游梯度分别为 $g$ 和 $e$，反向计算

$$
\frac{\partial L}{\partial z_i}=g(\mathbf{1}_{i=y}-p_i)-e\,p_i(\log p_i+H).
$$

前向按 token 分块，训练词表权重时反向按词表分块重算，每块权重梯度写入一次。冻结权重时反向按 token 重算。默认 32 MiB 只约束单块 logits 的目标大小，至少处理一行或一列。参数、梯度、矩阵乘工作区和原生回退路径还会占用显存。自定义算子支持有限 logits 的一阶反向。

| 接口 | 使用方式 |
|---|---|
| `fused_logprob_entropy` | 传入已有 logits 和对应标签，返回逐词对数概率与熵 |
| `fused_linear_logprob_entropy` | 输入隐藏状态 [N,D]、权重 [V,D]、标签 [N] 与可选偏置 [V] |
| `fused_linear_nll` | 只计算平均负对数似然 |
| `chunked_checkpoint_linear_logprob_entropy` | 原生 PyTorch 检查点对照，默认每块 256 个 token |
| `compute_fused_logprob_entropy` | 支持 [B,T,D] 与回答掩码，跳过位置输出零。关闭熵时第二个返回值为 None |
| `train_infer_drift_metrics` | 计算有效位置上训练与推理对数概率差、概率比偏移量及 KL 估计 |

隐藏状态、权重和偏置需使用相同设备与数据类型。有效标签必须在词表范围内。温度缩放作用在投影前的隐藏状态和偏置上，低精度舍入可能与投影后相除略有差别。

## GRPO 与 Dr.GRPO

按同一提示词连续排列多条回答。调用 `compute_group_advantages(rewards, group_size, variant)` 得到优势和组内奖励有差异的组占比。再将优势、当前策略和采样策略的对数概率、参考策略分数及回答掩码传给 `grpo_policy_loss`，得到损失和诊断指标。启用 KL 时必须提供参考策略分数。

GRPO 对每组奖励减均值并除以样本标准差加微小常数，再按每条回答的有效长度归一化。Dr.GRPO 只减组均值，以固定最大回答长度归一化。两者都支持 PPO 裁剪与按有效 token 平均的熵奖励。可运行示例见[英文说明](README.md#grpo-and-drgrpo)。

## veRL 接入

[参考补丁](patches/verl/dp_actor_fused_entropy.patch)适配 veRL v0.5.0 的保留填充路径。在 worker 环境安装本包后，进入 veRL 仓库运行

```bash
PATCH=/absolute/path/to/fused-rl-vocab/patches/verl/dp_actor_fused_entropy.patch
git apply --check "$PATCH"
git apply "$PATCH"
```

在 actor 配置中设定 `use_response_fused_head=true`、`use_remove_padding=false` 和 `use_fused_kernels=false`。选用本地、未分片、词表头为普通线性层的纯文本模型。`extract_lm_backbone_hidden` 去掉最后一个隐藏位置，与向后移动一位的标签对齐。补丁截取回答后缀，按 actor 约定先返回熵，再返回对数概率。补丁已通过应用检查，尚未运行分布式训练。打包序列、多模态、额外 logits 变换和分片模型不在适配范围内。

## 实测数据与复现

```bash
python -m pip install --no-deps liger-kernel==0.8.6
python benchmarks/bench_linear_rl_head.py --smoke-test --output smoke.json
python benchmarks/bench_linear_rl_head.py --tokens 4096 --hidden 1536 --vocab 151936 --reps 30 --output full.json
```

### 1. 独立线性 RL 头实测（`N=4096, H=1536, V=151,936, BF16`，Qwen2.5-1.5B 词表尺寸）

在 **NVIDIA A100-SXM4-80GB**（`sm_80`，PyTorch 2.14.1+cu130，Triton 3.8.0，`liger-kernel==0.8.6`，5 次预热后取 30 次中位数，`pytest -q` **37/37 全部通过**）上实测。仅在相同目标函数内横向对比（`RL` = 平均 NLL − 0.01 × 平均可微熵）：

| GPU | 目标 | 实现 | 中位耗时 ms | token/s | 峰值 MiB | 对比结论 |
|---|---|---|---:|---:|---:|---|
| A100-SXM4-80GB | RL (`nll - 0.01*ent`) | **Fused Triton（本实现）** | **43.16** | **94,905** | **988.4** | 较 Checkpoint 快 **2.44×**，较 Eager 快 **1.54×** 且显存降 **12.5×** |
| A100-SXM4-80GB | RL (`nll - 0.01*ent`) | PyTorch Chunked Ckpt | 105.31 | 38,894 | 1,813.8 | 256-token 分块重算 |
| A100-SXM4-80GB | RL (`nll - 0.01*ent`) | PyTorch Eager | 66.46 | 61,632 | 12,344.3 | 落地完整 `[4096, 151936]` logits + FP32 softmax |
| A100-SXM4-80GB | RL (`nll - 0.01*ent`) | `torch.compile` | 32.79 | 124,924 | 6,410.3 | 峰值显存为本实现的 6.5× |
| A100-SXM4-80GB | 仅 NLL | **Fused Triton（本实现）** | **42.65** | **96,042** | **988.3** | 较 Liger 0.8.6 快 **2.11×** |
| A100-SXM4-80GB | 仅 NLL | Liger-Kernel 0.8.6 | 90.18 | 45,420 | 950.8 | 仅支持 NLL（不支持可微熵） |
| A100-SXM4-80GB | 仅 NLL | PyTorch Eager | 39.51 | 103,682 | 7,596.3 | 峰值显存为本实现的 7.7× |
| A100-SXM4-80GB | 仅 NLL | `torch.compile` | 25.51 | 160,556 | 2,120.3 | 峰值显存为本实现的 2.1× |

扩展到 `N=8192, H=2048, V=151,936, BF16` 时：

![A100-80GB 融合词表头与 Liger 对比](docs/assets/a100_vocab_vs_liger.png)

- **NVIDIA A100-SXM4-80GB**：`Fused RL` 耗时 **116.86 ms / 1.36 GiB**（100% 通过 FP32 数值校验），对比 `Eager RL`（**148.42 ms / 23.81 GiB**）**显存压低 17.5× 且反超速度 1.27×**；对比 `Chunked Ckpt`（239.01 ms / 2.37 GiB）**快 2.05× 且再省 42.4% 显存**；对比仅算 NLL 的 `Liger 0.8.6`（136.13 ms）仍快 **1.16×** 且 Liger 未通过 `grad_w` 校验。
- **NVIDIA L4 (22 GiB)**：`Eager RL` 直接触发 **`CUDA OOM`**，本实现以 **613.79 ms / 1.36 GiB** 稳定运行（较 `Chunked Ckpt` 快 **2.30×**，在 `N=1024..8192` 较 `Liger 0.8.6` 快 **1.24×–9.31×**）。

### 2. 全模型全参数 GRPO Actor 显存与 OOM 墙（`Qwen2.5`，`V=152K`，开启激活重算）

| 模型 | GPU | Batch × Seq | `stock_dense` 峰值 | `fused_triton_rl` 峰值 | 单步耗时（`stock_ckpt` → `fused`） |
|---|---|---|---:|---:|---:|
| `Qwen2.5-1.5B-Instruct` | NVIDIA L4 (22 GiB) | `1 × 4096` | 16.00 GiB | **6.28 GiB (-60.8%)** | 1,663 → **1,367 ms (1.22×)** |
| `Qwen2.5-1.5B-Instruct` | NVIDIA L4 (22 GiB) | `4 × 4096` | **CUDA OOM** | **8.17 GiB** | 6,419 → **5,321 ms (1.21×)** |
| `Qwen2.5-7B-Instruct` | NVIDIA A100-80GB | `4 × 4096` | 68.78 GiB | **32.05 GiB (-53.4%)** | 4,701 → **4,519 ms (1.04×)** |
| `Qwen2.5-7B-Instruct` | NVIDIA A100-80GB | `8 × 4096` | **CUDA OOM** | **36.97 GiB** | 9,360 → **9,067 ms (1.03×)** |
| `Qwen2.5-14B-Instruct` | NVIDIA A100-80GB | `4 × 4096` | **CUDA OOM** | **57.98 GiB** | 9,341 → **9,163 ms (1.02×)** |

同步在 **RTX 5060 Laptop (`sm_120`, 8 GiB)** 通过全量 **37/37** 单元与梯度校验测试。

[MIT 许可证](LICENSE) © 2026 Bowen Zhao / VidalHugo
