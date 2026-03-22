"""
Training Script - Toy Copy Task

The copy task: given an input sequence [3, 7, 2, 5], the model must learn
to output [3, 7, 2, 5]. This is a simple sanity check that verifies the
Transformer can learn sequence-to-sequence mapping.

If the model can perfectly copy, all components (attention, FFN, positional
encoding) are working correctly together.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np

from src.transformer import Transformer


def create_copy_data(
    batch_size: int, seq_len: int, vocab_size: int, pad_idx: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generate random sequences for the copy task.

    Source: [random tokens]
    Target: [START] + [same random tokens] + [END]
    """
    # Random tokens from [3, vocab_size) — reserve 0=PAD, 1=START, 2=END
    src = torch.randint(3, vocab_size, (batch_size, seq_len))

    # Target: prepend START token (1)
    start_tokens = torch.ones(batch_size, 1, dtype=torch.long)  # START=1
    tgt = torch.cat([start_tokens, src], dim=1)

    return src, tgt


class WarmupScheduler:
    """
    Learning rate scheduler from "Attention Is All You Need":
        lr = d_model^(-0.5) * min(step^(-0.5), step * warmup_steps^(-1.5))

    This increases lr linearly for the first warmup_steps, then decays it
    proportionally to the inverse square root of the step number.
    """

    def __init__(self, optimizer: optim.Optimizer, d_model: int, warmup_steps: int = 4000):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.step_num = 0

    def step(self):
        self.step_num += 1
        lr = self.d_model ** (-0.5) * min(
            self.step_num ** (-0.5),
            self.step_num * self.warmup_steps ** (-1.5),
        )
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
        return lr


def train():
    # Hyperparameters
    vocab_size = 50
    d_model = 128
    num_heads = 4
    num_layers = 2
    d_ff = 512
    seq_len = 10
    batch_size = 64
    num_epochs = 50
    warmup_steps = 500

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # Create model
    model = Transformer(
        src_vocab_size=vocab_size,
        tgt_vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        d_ff=d_ff,
        dropout=0.1,
    ).to(device)

    print(f"Model parameters: {model.count_parameters():,}")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.Adam(model.parameters(), lr=0.0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = WarmupScheduler(optimizer, d_model, warmup_steps)

    # Training loop
    losses = []
    accuracies = []

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        correct = 0
        total = 0
        num_batches = 100

        pbar = tqdm(range(num_batches), desc=f"Epoch {epoch + 1}/{num_epochs}")
        for _ in pbar:
            src, tgt = create_copy_data(batch_size, seq_len, vocab_size)
            src, tgt = src.to(device), tgt.to(device)

            # Teacher forcing: input is tgt[:-1], target is tgt[1:]
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]

            # Forward pass
            logits = model(src, tgt_input)

            # Reshape for loss: (batch * seq_len, vocab_size) vs (batch * seq_len)
            loss = criterion(
                logits.reshape(-1, vocab_size),
                tgt_output.reshape(-1),
            )

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            lr = scheduler.step()

            # Track metrics
            epoch_loss += loss.item()
            predictions = logits.argmax(dim=-1)
            correct += (predictions == tgt_output).sum().item()
            total += tgt_output.numel()

            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.6f}")

        avg_loss = epoch_loss / num_batches
        accuracy = correct / total * 100
        losses.append(avg_loss)
        accuracies.append(accuracy)

        print(f"  Loss: {avg_loss:.4f} | Accuracy: {accuracy:.1f}%")

        # Test generation every 10 epochs
        if (epoch + 1) % 10 == 0:
            model.eval()
            test_src = torch.randint(3, vocab_size, (1, seq_len)).to(device)
            generated = model.generate(test_src, max_len=seq_len + 2, start_token=1)
            print(f"  Input:     {test_src[0].tolist()}")
            print(f"  Generated: {generated[0].tolist()}")

    # Plot training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(losses)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training Loss")

    ax2.plot(accuracies)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Training Accuracy")

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    print("Saved training curves to training_curves.png")

    # Save model
    torch.save(model.state_dict(), "transformer_copy_task.pt")
    print("Saved model to transformer_copy_task.pt")


if __name__ == "__main__":
    train()
