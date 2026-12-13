"""Memory-bounded policy scoring for large vocabularies."""

from .grpo import compute_group_advantages, grpo_policy_loss, train_infer_drift_metrics
from .ops import (
    ChunkedFusedLinearLogProbs,
    chunked_checkpoint_linear_logprob_entropy,
    fused_linear_logprob_entropy,
    fused_linear_nll,
    fused_logprob_entropy,
)
from .verl_adapter import compute_fused_logprob_entropy, extract_lm_backbone_hidden

__version__ = "0.1.0"
__all__ = [
    "ChunkedFusedLinearLogProbs",
    "chunked_checkpoint_linear_logprob_entropy",
    "compute_fused_logprob_entropy",
    "compute_group_advantages",
    "extract_lm_backbone_hidden",
    "fused_linear_logprob_entropy",
    "fused_linear_nll",
    "fused_logprob_entropy",
    "grpo_policy_loss",
    "train_infer_drift_metrics",
    "__version__",
]
