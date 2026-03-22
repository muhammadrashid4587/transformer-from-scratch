"""
Transformer Encoder

The encoder maps an input sequence (x1, ..., xn) to a sequence of continuous
representations z = (z1, ..., zn). Each encoder layer has two sub-layers:

    1. Multi-Head Self-Attention
    2. Position-wise Feed-Forward Network

Each sub-layer has a residual connection and layer normalization:
    output = LayerNorm(x + SubLayer(x))

The encoder processes the ENTIRE input at once (no masking needed for
self-attention — every position can attend to every other position).
"""

import torch
import torch.nn as nn
from .attention import MultiHeadAttention
from .feed_forward import PositionWiseFeedForward
from .layer_norm import LayerNorm


class EncoderLayer(nn.Module):
    """
    Single encoder layer: Self-Attention -> Add & Norm -> FFN -> Add & Norm

    Args:
        d_model: Model dimension (e.g., 512)
        num_heads: Number of attention heads (e.g., 8)
        d_ff: Feed-forward inner dimension (e.g., 2048)
        dropout: Dropout rate (default: 0.1)
    """

    def __init__(
        self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1
    ):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
            mask: Optional padding mask

        Returns:
            (batch, seq_len, d_model)
        """
        # Sub-layer 1: Multi-Head Self-Attention with residual
        attn_output, _ = self.self_attention(x, x, x, mask)
        x = self.norm1(x + self.dropout1(attn_output))

        # Sub-layer 2: Feed-Forward with residual
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(ff_output))

        return x


class Encoder(nn.Module):
    """
    Full Transformer Encoder: stack of N identical EncoderLayers.

    The original paper uses N=6 layers.

    Args:
        num_layers: Number of encoder layers to stack (e.g., 6)
        d_model: Model dimension
        num_heads: Number of attention heads
        d_ff: Feed-forward inner dimension
        dropout: Dropout rate

    Example:
        >>> encoder = Encoder(num_layers=6, d_model=512, num_heads=8, d_ff=2048)
        >>> x = torch.randn(2, 10, 512)
        >>> output = encoder(x)  # (2, 10, 512)
    """

    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.norm = LayerNorm(d_model)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor = None
    ) -> torch.Tensor:
        """Pass input through all encoder layers sequentially."""
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)
