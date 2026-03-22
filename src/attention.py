"""
Scaled Dot-Product Attention & Multi-Head Attention

The core mechanism of the Transformer architecture. Instead of processing
sequences recurrently (like RNNs), attention allows the model to look at
ALL positions simultaneously and learn which positions are relevant.

Math:
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V

    Where:
    - Q (Query): "What am I looking for?"
    - K (Key): "What do I contain?"
    - V (Value): "What information do I provide?"
    - d_k: dimension of keys (scaling factor to prevent softmax saturation)

Why scale by sqrt(d_k)?
    For large d_k, the dot products grow large in magnitude, pushing softmax
    into regions with extremely small gradients. Scaling counteracts this.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class ScaledDotProductAttention(nn.Module):
    """
    Computes attention weights and applies them to values.

    Given queries Q, keys K, and values V:
    1. Compute similarity scores: QK^T
    2. Scale by sqrt(d_k) to stabilize gradients
    3. (Optional) Apply mask for decoder self-attention
    4. Apply softmax to get attention weights
    5. Multiply weights by V to get output

    Args:
        dropout: Dropout rate for attention weights (default: 0.1)
    """

    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query: (batch, heads, seq_len_q, d_k)
            key:   (batch, heads, seq_len_k, d_k)
            value: (batch, heads, seq_len_v, d_v)  -- seq_len_k == seq_len_v
            mask:  (batch, 1, 1, seq_len_k) or (batch, 1, seq_len_q, seq_len_k)

        Returns:
            output: weighted sum of values, shape (batch, heads, seq_len_q, d_v)
            attention_weights: softmax scores, shape (batch, heads, seq_len_q, seq_len_k)
        """
        d_k = query.size(-1)

        # Step 1 & 2: Compute scaled attention scores
        # (batch, heads, seq_q, d_k) x (batch, heads, d_k, seq_k) -> (batch, heads, seq_q, seq_k)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

        # Step 3: Apply mask (for padding or causal/autoregressive decoding)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        # Step 4: Softmax to get probabilities
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        # Step 5: Weighted sum of values
        output = torch.matmul(attention_weights, value)

        return output, attention_weights


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention allows the model to attend to information from
    different representation subspaces at different positions.

    Instead of performing a single attention function with d_model-dimensional
    keys, values, and queries, we project them h times with different learned
    linear projections to d_k, d_k, and d_v dimensions respectively.

    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
    where head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)

    Args:
        d_model: Total dimension of the model (e.g., 512)
        num_heads: Number of parallel attention heads (e.g., 8)
        dropout: Dropout rate (default: 0.1)

    Example:
        >>> mha = MultiHeadAttention(d_model=512, num_heads=8)
        >>> x = torch.randn(2, 10, 512)  # (batch=2, seq_len=10, d_model=512)
        >>> output, weights = mha(x, x, x)  # Self-attention
        >>> output.shape  # (2, 10, 512)
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # Dimension per head

        # Linear projections for Q, K, V and output
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention(dropout=dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query: (batch, seq_len_q, d_model)
            key:   (batch, seq_len_k, d_model)
            value: (batch, seq_len_v, d_model)
            mask:  Optional mask tensor

        Returns:
            output: (batch, seq_len_q, d_model)
            attention_weights: (batch, num_heads, seq_len_q, seq_len_k)
        """
        batch_size = query.size(0)

        # 1. Linear projections: (batch, seq_len, d_model) -> (batch, seq_len, d_model)
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        # 2. Split into multiple heads: (batch, seq_len, d_model) -> (batch, num_heads, seq_len, d_k)
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # 3. Apply attention on all heads in parallel
        attn_output, attention_weights = self.attention(Q, K, V, mask)

        # 4. Concatenate heads: (batch, num_heads, seq_len, d_k) -> (batch, seq_len, d_model)
        attn_output = (
            attn_output.transpose(1, 2)
            .contiguous()
            .view(batch_size, -1, self.d_model)
        )

        # 5. Final linear projection
        output = self.W_o(attn_output)

        return output, attention_weights
