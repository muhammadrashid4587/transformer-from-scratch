"""
Layer Normalization

Normalizes the activations across the feature dimension (not the batch dimension
like BatchNorm). This stabilizes training by reducing internal covariate shift.

    LayerNorm(x) = gamma * (x - mean) / sqrt(variance + eps) + beta

Where mean and variance are computed across the last dimension (features),
and gamma/beta are learnable parameters.

Why LayerNorm instead of BatchNorm in Transformers?
1. BatchNorm normalizes across the batch — problematic with variable-length sequences
2. LayerNorm normalizes each sample independently — works with any batch size
3. No dependency on batch statistics during inference
"""

import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """
    Layer Normalization with learnable affine parameters.

    Args:
        d_model: Feature dimension to normalize over
        eps: Small constant for numerical stability (default: 1e-6)

    Example:
        >>> ln = LayerNorm(512)
        >>> x = torch.randn(2, 10, 512)
        >>> output = ln(x)  # Same shape, normalized
    """

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))   # Scale
        self.beta = nn.Parameter(torch.zeros(d_model))    # Shift
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            Normalized tensor with same shape
        """
        mean = x.mean(dim=-1, keepdim=True)
        variance = x.var(dim=-1, keepdim=True, unbiased=False)
        x_norm = (x - mean) / torch.sqrt(variance + self.eps)
        return self.gamma * x_norm + self.beta
