"""
Complete Transformer Model

Combines all components into the full Transformer architecture:
    1. Input Embeddings (shared between encoder and decoder)
    2. Positional Encoding
    3. Encoder (N layers)
    4. Decoder (N layers)
    5. Output Linear + Softmax

The original "Attention Is All You Need" configuration:
    d_model=512, num_heads=8, d_ff=2048, num_layers=6
    Total parameters: ~65M
"""

import torch
import torch.nn as nn
import numpy as np
from .encoder import Encoder
from .decoder import Decoder
from .positional_encoding import PositionalEncoding


class Transformer(nn.Module):
    """
    Full Transformer model for sequence-to-sequence tasks.

    Args:
        src_vocab_size: Source vocabulary size
        tgt_vocab_size: Target vocabulary size
        d_model: Model dimension (default: 512)
        num_heads: Number of attention heads (default: 8)
        num_layers: Number of encoder/decoder layers (default: 6)
        d_ff: Feed-forward inner dimension (default: 2048)
        max_len: Maximum sequence length (default: 5000)
        dropout: Dropout rate (default: 0.1)

    Example:
        >>> model = Transformer(src_vocab_size=1000, tgt_vocab_size=1000)
        >>> src = torch.randint(0, 1000, (2, 20))  # (batch=2, src_len=20)
        >>> tgt = torch.randint(0, 1000, (2, 15))  # (batch=2, tgt_len=15)
        >>> output = model(src, tgt)  # (2, 15, 1000) - logits over vocab
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        d_ff: int = 2048,
        max_len: int = 5000,
        dropout: float = 0.1,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.pad_idx = pad_idx

        # Embeddings (scale by sqrt(d_model) as in the paper)
        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_idx)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_idx)

        # Positional encoding
        self.positional_encoding = PositionalEncoding(d_model, max_len, dropout)

        # Encoder and Decoder
        self.encoder = Encoder(num_layers, d_model, num_heads, d_ff, dropout)
        self.decoder = Decoder(num_layers, d_model, num_heads, d_ff, dropout)

        # Output projection
        self.output_projection = nn.Linear(d_model, tgt_vocab_size)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Xavier uniform initialization for better training stability."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def make_src_mask(self, src: torch.Tensor) -> torch.Tensor:
        """Create mask for source padding tokens."""
        # (batch, 1, 1, src_len) - broadcast across heads and query positions
        src_mask = (src != self.pad_idx).unsqueeze(1).unsqueeze(2)
        return src_mask

    def make_tgt_mask(self, tgt: torch.Tensor) -> torch.Tensor:
        """
        Create mask for target: combines padding mask with causal mask.

        The causal mask is a lower-triangular matrix that prevents
        position i from attending to positions j > i.
        """
        batch_size, tgt_len = tgt.shape

        # Padding mask: (batch, 1, 1, tgt_len)
        padding_mask = (tgt != self.pad_idx).unsqueeze(1).unsqueeze(2)

        # Causal mask: (1, 1, tgt_len, tgt_len) - lower triangular
        causal_mask = torch.tril(torch.ones(tgt_len, tgt_len, device=tgt.device)).bool()
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)

        # Combine: both conditions must be True
        tgt_mask = padding_mask & causal_mask
        return tgt_mask

    def forward(
        self, src: torch.Tensor, tgt: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            src: Source token indices (batch, src_len)
            tgt: Target token indices (batch, tgt_len)

        Returns:
            Logits over target vocabulary (batch, tgt_len, tgt_vocab_size)
        """
        src_mask = self.make_src_mask(src)
        tgt_mask = self.make_tgt_mask(tgt)

        # Encode source
        src_emb = self.positional_encoding(
            self.src_embedding(src) * np.sqrt(self.d_model)
        )
        encoder_output = self.encoder(src_emb, src_mask)

        # Decode target
        tgt_emb = self.positional_encoding(
            self.tgt_embedding(tgt) * np.sqrt(self.d_model)
        )
        decoder_output = self.decoder(tgt_emb, encoder_output, src_mask, tgt_mask)

        # Project to vocabulary
        logits = self.output_projection(decoder_output)
        return logits

    @torch.no_grad()
    def generate(
        self,
        src: torch.Tensor,
        max_len: int = 100,
        start_token: int = 1,
        end_token: int = 2,
    ) -> torch.Tensor:
        """
        Autoregressive generation (greedy decoding).

        Args:
            src: Source token indices (batch, src_len)
            max_len: Maximum generation length
            start_token: Start-of-sequence token ID
            end_token: End-of-sequence token ID

        Returns:
            Generated token indices (batch, generated_len)
        """
        self.eval()
        batch_size = src.size(0)
        device = src.device

        # Encode source once
        src_mask = self.make_src_mask(src)
        src_emb = self.positional_encoding(
            self.src_embedding(src) * np.sqrt(self.d_model)
        )
        encoder_output = self.encoder(src_emb, src_mask)

        # Start with start token
        generated = torch.full(
            (batch_size, 1), start_token, dtype=torch.long, device=device
        )

        for _ in range(max_len - 1):
            tgt_mask = self.make_tgt_mask(generated)
            tgt_emb = self.positional_encoding(
                self.tgt_embedding(generated) * np.sqrt(self.d_model)
            )
            decoder_output = self.decoder(
                tgt_emb, encoder_output, src_mask, tgt_mask
            )
            logits = self.output_projection(decoder_output[:, -1:, :])
            next_token = logits.argmax(dim=-1)
            generated = torch.cat([generated, next_token], dim=1)

            # Stop if all sequences have produced end token
            if (next_token == end_token).all():
                break

        return generated

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
