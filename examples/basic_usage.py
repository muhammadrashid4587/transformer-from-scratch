"""
Basic Usage Examples for the Transformer Implementation

Shows how to instantiate and use each component individually,
then how to use the full Transformer model.
"""

import torch
from src.attention import ScaledDotProductAttention, MultiHeadAttention
from src.positional_encoding import PositionalEncoding, visualize_positional_encoding
from src.feed_forward import PositionWiseFeedForward
from src.encoder import Encoder
from src.decoder import Decoder
from src.transformer import Transformer


def demo_attention():
    """Demonstrate scaled dot-product attention."""
    print("=" * 60)
    print("1. SCALED DOT-PRODUCT ATTENTION")
    print("=" * 60)

    batch, heads, seq_len, d_k = 2, 1, 5, 64
    Q = torch.randn(batch, heads, seq_len, d_k)
    K = torch.randn(batch, heads, seq_len, d_k)
    V = torch.randn(batch, heads, seq_len, d_k)

    attn = ScaledDotProductAttention(dropout=0.0)
    output, weights = attn(Q, K, V)

    print(f"  Q, K, V shape: {Q.shape}")
    print(f"  Output shape:  {output.shape}")
    print(f"  Attention weights shape: {weights.shape}")
    print(f"  Weights sum per query (should be ~1.0): {weights[0, 0, 0].sum():.4f}")
    print()


def demo_multi_head_attention():
    """Demonstrate multi-head attention."""
    print("=" * 60)
    print("2. MULTI-HEAD ATTENTION (8 heads)")
    print("=" * 60)

    mha = MultiHeadAttention(d_model=512, num_heads=8, dropout=0.0)
    x = torch.randn(2, 10, 512)  # (batch, seq_len, d_model)

    # Self-attention: Q=K=V=x
    output, weights = mha(x, x, x)
    print(f"  Input shape:  {x.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Each head attends with d_k = 512/8 = {512 // 8}")
    print()


def demo_full_transformer():
    """Demonstrate the complete Transformer model."""
    print("=" * 60)
    print("3. FULL TRANSFORMER MODEL")
    print("=" * 60)

    model = Transformer(
        src_vocab_size=1000,
        tgt_vocab_size=1000,
        d_model=256,
        num_heads=4,
        num_layers=3,
        d_ff=1024,
    )

    src = torch.randint(3, 1000, (2, 20))  # Source: batch=2, len=20
    tgt = torch.randint(3, 1000, (2, 15))  # Target: batch=2, len=15

    logits = model(src, tgt)
    print(f"  Source shape: {src.shape}")
    print(f"  Target shape: {tgt.shape}")
    print(f"  Output logits: {logits.shape}  (batch, tgt_len, vocab_size)")
    print(f"  Parameters: {model.count_parameters():,}")

    # Generation
    generated = model.generate(src[:1], max_len=25, start_token=1, end_token=2)
    print(f"  Generated sequence length: {generated.shape[1]}")
    print()


if __name__ == "__main__":
    demo_attention()
    demo_multi_head_attention()
    demo_full_transformer()
    print("All demos complete!")
