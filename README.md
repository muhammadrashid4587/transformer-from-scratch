# Transformer from Scratch 🧠

Building the complete Transformer architecture from scratch in PyTorch — no HuggingFace, no pre-built layers. Pure implementation for deep understanding.

## Architecture

```
Input Embeddings + Positional Encoding
            │
    ┌───────▼───────┐
    │   ENCODER (Nx) │
    │  ┌───────────┐ │
    │  │ Multi-Head │ │
    │  │ Self-Attn  │ │
    │  ├───────────┤ │
    │  │ Add & Norm │ │
    │  ├───────────┤ │
    │  │ FFN        │ │
    │  ├───────────┤ │
    │  │ Add & Norm │ │
    │  └───────────┘ │
    └───────┬───────┘
            │
    ┌───────▼───────┐
    │  DECODER (Nx)  │
    │  ┌───────────┐ │
    │  │ Masked     │ │
    │  │ Self-Attn  │ │
    │  ├───────────┤ │
    │  │ Add & Norm │ │
    │  ├───────────┤ │
    │  │ Cross-Attn │ │◄── Encoder Output
    │  ├───────────┤ │
    │  │ Add & Norm │ │
    │  ├───────────┤ │
    │  │ FFN        │ │
    │  ├───────────┤ │
    │  │ Add & Norm │ │
    │  └───────────┘ │
    └───────┬───────┘
            │
    Linear + Softmax
            │
        Output
```

## What You'll Learn

- **Scaled Dot-Product Attention**: `Attention(Q,K,V) = softmax(QK^T / √d_k)V`
- **Multi-Head Attention**: Parallel attention heads for richer representations
- **Positional Encoding**: Sinusoidal functions to encode sequence order
- **Encoder-Decoder Architecture**: The full pipeline from "Attention Is All You Need"
- **Training with Warmup**: Learning rate scheduling for stable training

## Project Structure

```
transformer-from-scratch/
├── src/
│   ├── attention.py          # Scaled dot-product & multi-head attention
│   ├── positional_encoding.py # Sinusoidal positional encoding
│   ├── feed_forward.py       # Position-wise feed-forward network
│   ├── layer_norm.py         # Layer normalization
│   ├── encoder.py            # Transformer encoder
│   ├── decoder.py            # Transformer decoder
│   └── transformer.py        # Complete Transformer model
├── examples/
│   └── basic_usage.py        # How to use the model
├── train.py                  # Training on a toy copy task
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt
python train.py
```

## References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Vaswani et al., 2017
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) - Jay Alammar
