"""
Transformer Decoder

The decoder generates the output sequence one token at a time (autoregressively).
Each decoder layer has THREE sub-layers:

    1. Masked Multi-Head Self-Attention (can only attend to previous positions)
    2. Multi-Head Cross-Attention (attends to encoder output)
    3. Position-wise Feed-Forward Network

Why masked self-attention?
    During training, we feed the entire target sequence at once (teacher forcing).
    But position i should NOT see positions i+1, i+2, ... (that would be cheating).
    The mask prevents attending to future positions, preserving autoregressive property.

Cross-attention:
    Q comes from the decoder (previous layer output)
    K, V come from the encoder output
    This is how the decoder "reads" the input sequence.
"""

import torch
import torch.nn as nn
from .attention import MultiHeadAttention
from .feed_forward import PositionWiseFeedForward
from .layer_norm import LayerNorm


class DecoderLayer(nn.Module):
    """
    Single decoder layer:
        Masked Self-Attn -> Add & Norm -> Cross-Attn -> Add & Norm -> FFN -> Add & Norm

    Args:
        d_model: Model dimension
        num_heads: Number of attention heads
        d_ff: Feed-forward inner dimension
        dropout: Dropout rate
    """

    def __init__(
        self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1
    ):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.norm3 = LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        src_mask: torch.Tensor = None,
        tgt_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Decoder input (batch, tgt_len, d_model)
            encoder_output: Encoder output (batch, src_len, d_model)
            src_mask: Mask for encoder output (padding)
            tgt_mask: Mask for decoder input (causal + padding)

        Returns:
            (batch, tgt_len, d_model)
        """
        # Sub-layer 1: Masked Self-Attention
        self_attn_output, _ = self.self_attention(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout1(self_attn_output))

        # Sub-layer 2: Cross-Attention (Q from decoder, K/V from encoder)
        cross_attn_output, _ = self.cross_attention(
            x, encoder_output, encoder_output, src_mask
        )
        x = self.norm2(x + self.dropout2(cross_attn_output))

        # Sub-layer 3: Feed-Forward
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout3(ff_output))

        return x


class Decoder(nn.Module):
    """
    Full Transformer Decoder: stack of N identical DecoderLayers.

    Args:
        num_layers: Number of decoder layers (e.g., 6)
        d_model: Model dimension
        num_heads: Number of attention heads
        d_ff: Feed-forward inner dimension
        dropout: Dropout rate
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
            [DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.norm = LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        src_mask: torch.Tensor = None,
        tgt_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """Pass input through all decoder layers sequentially."""
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        return self.norm(x)
