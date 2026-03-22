"""
Position-wise Feed-Forward Network

After attention computes relationships between positions, the FFN processes
each position INDEPENDENTLY with the same learned transformation.

    FFN(x) = max(0, x·W1 + b1)·W2 + b2

This is essentially two linear layers with a ReLU in between.
The inner dimension (d_ff) is typically 4x the model dimension.

Why "position-wise"?
    The same linear transformation is applied to every position independently.
    Think of it as a 1x1 convolution — it transforms features at each position
    without looking at neighboring positions (that's attention's job).

Why expand to 4x then compress back?
    The expansion (512 -> 2048) projects into a higher-dimensional space where
    the model can learn more complex feature interactions. The compression
    (2048 -> 512) projects back. This bottleneck pattern is common in deep learning.
"""

import torch
import torch.nn as nn


class PositionWiseFeedForward(nn.Module):
    """
    Two-layer feed-forward network applied independently to each position.

    Args:
        d_model: Input and output dimension (e.g., 512)
        d_ff: Inner layer dimension (e.g., 2048 = 4 * d_model)
        dropout: Dropout rate (default: 0.1)

    Example:
        >>> ffn = PositionWiseFeedForward(d_model=512, d_ff=2048)
        >>> x = torch.randn(2, 10, 512)
        >>> output = ffn(x)  # (2, 10, 512)
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(p=dropout)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            (batch, seq_len, d_model)
        """
        return self.linear2(self.dropout(self.relu(self.linear1(x))))
