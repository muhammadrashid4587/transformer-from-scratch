"""
Positional Encoding

Transformers have no recurrence and no convolution — they process all positions
in parallel. So how does the model know the ORDER of tokens?

Answer: We add positional information directly to the input embeddings.

The original paper uses sinusoidal functions:
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

Why sinusoidal?
1. Each dimension corresponds to a different frequency (wavelength from 2π to 10000·2π)
2. For any fixed offset k, PE(pos+k) can be represented as a linear function of PE(pos)
   This means the model can easily learn to attend by RELATIVE positions
3. It generalizes to sequence lengths not seen during training

The result: a (max_len, d_model) matrix where each row is the encoding for a position.
"""

import math
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np


class PositionalEncoding(nn.Module):
    """
    Adds positional information to token embeddings using sinusoidal functions.

    The encoding is precomputed and stored as a buffer (not a parameter),
    meaning it won't be updated during training.

    Args:
        d_model: Dimension of the model embeddings
        max_len: Maximum sequence length to pre-compute (default: 5000)
        dropout: Dropout rate (default: 0.1)

    Example:
        >>> pe = PositionalEncoding(d_model=512, max_len=100)
        >>> x = torch.randn(2, 50, 512)  # (batch, seq_len, d_model)
        >>> output = pe(x)  # Same shape, now with position info added
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Create the positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        # Compute the division term: 10000^(2i/d_model)
        # Using log space for numerical stability:
        # exp(2i * -log(10000) / d_model) = 1 / 10000^(2i/d_model)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        # Apply sin to even indices, cos to odd indices
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # Add batch dimension: (max_len, d_model) -> (1, max_len, d_model)
        pe = pe.unsqueeze(0)

        # Register as buffer (saved in state_dict but not trained)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Token embeddings, shape (batch, seq_len, d_model)

        Returns:
            Embeddings with positional encoding added, same shape
        """
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


def visualize_positional_encoding(
    d_model: int = 128, max_len: int = 100, save_path: str = "positional_encoding.png"
):
    """
    Visualize the positional encoding matrix as a heatmap.

    Each row is a position, each column is a dimension.
    You'll see alternating sine and cosine waves at different frequencies.
    """
    pe = PositionalEncoding(d_model=d_model, max_len=max_len, dropout=0.0)
    encoding = pe.pe.squeeze(0).numpy()

    plt.figure(figsize=(12, 6))
    plt.pcolormesh(encoding, cmap="RdBu")
    plt.xlabel("Embedding Dimension")
    plt.ylabel("Position")
    plt.colorbar(label="Value")
    plt.title(f"Positional Encoding (d_model={d_model}, max_len={max_len})")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved positional encoding visualization to {save_path}")
