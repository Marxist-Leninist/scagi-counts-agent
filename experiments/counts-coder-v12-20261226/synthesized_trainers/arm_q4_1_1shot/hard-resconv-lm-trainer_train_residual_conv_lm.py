import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class ResidualConvBlock(nn.Module):
    """Single residual convolution block with causal left-padded Conv1d."""

    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size - 1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, channels, seq_len)
        residual = x
        out = self.relu(self.conv1(x))
        out = self.relu(self.conv2(out))
        return x + out  # residual connection


class CausalResidualConvLM(nn.Module):
    """Causal byte-level 1D Residual ConvNet language model."""

    def __init__(self, vocab_size: int = 256, embedding_dim: int = 64,
                 num_blocks: int = 3, kernel_size: int = 3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.blocks = nn.ModuleList([
            ResidualConvBlock(embedding_dim, kernel_size)
            for _ in range(num_blocks)
        ])
        self.output_head = nn.Linear(embedding_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len) of byte tokens in [0, 255]
        Returns: (batch, seq_len, vocab_size) logits
        """
        # Embed: (batch, seq_len) -> (batch, embedding_dim, seq_len)
        h = self.embedding(x).transpose(1, 2)

        # Apply residual blocks (all causal due to left-padding)
        for block in self.blocks:
            h = block(h)

        # Project to vocab: (batch, embedding_dim, seq_len) -> (batch, seq_len, vocab_size)
        logits = self.output_head(h.transpose(1, 2))
        return logits


def train_residual_conv_lm(text: str, steps: int, checkpoint_path: str) -> Tuple[float, float]:
    """
    Train a small causal byte-level 1D Residual ConvNet language model.

    Args:
        text: UTF-8 text to train on
        steps: Number of training steps
        checkpoint_path: Path to save the checkpoint

    Returns:
        Tuple of (initial_val_loss, final_val_loss) as Python floats
    """
    # Byte tokenization
    byte_tokens = list(text.encode('utf-8'))
    byte_tokens = torch.tensor(byte_tokens, dtype=torch.long)

    # Split into train and validation
    val_size = max(1, len(byte_tokens) // 10)
    train_tokens = byte_tokens[:-val_size] if len(byte_tokens) > val_size else byte_tokens
    val_tokens = byte_tokens[-val_size:] if len(byte_tokens) > val_size else byte_tokens

    # Model configuration
    vocab_size = 256
    embedding_dim = 64
    num_blocks = 3
    kernel_size = 3
    batch_size = 32
    sequence_length = 128

    # Create model
    model = CausalResidualConvLM(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        num_blocks=num_blocks,
        kernel_size=kernel_size
    )

    # Create optimizer (AdamW)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # Loss function
    criterion = nn.CrossEntropyLoss()

    def compute_val_loss(model: CausalResidualConvLM, tokens: torch.Tensor) -> float:
        """Compute validation loss on a slice of tokens."""
        model.eval()
        with torch.no_grad():
            # Create input/target pairs
            inputs = tokens[:-1].unsqueeze(0)  # (1, seq_len-1)
            targets = tokens[1:].unsqueeze(0)  # (1, seq_len-1)

            if inputs.shape[1] < sequence_length:
                inputs = inputs[:, :sequence_length]
                targets = targets[:, :sequence_length]

            logits = model(inputs)
            loss = criterion(logits.transpose(1, 2), targets)
            return loss.item()

    # Compute initial validation loss
    initial_val_loss = compute_val_loss(model, val_tokens)

    # Training loop
    model.train()
    for step in range(steps):
        # Prepare batch
        if len(train_tokens) >= sequence_length + 1:
            # Random slice from training data
            start_idx = torch.randint(0, len(train_tokens) - sequence_length - 1, (1,)).item()
            batch_inputs = train_tokens[start_idx:start_idx + sequence_length].unsqueeze(0)
            batch_targets = train_tokens[start_idx + 1:start_idx + sequence_length + 1].unsqueeze(0)
        else:
            # Use available data
            seq_len = min(sequence_length, len(train_tokens) - 1)
            batch_inputs = train_tokens[:seq_len].unsqueeze(0)
            batch_targets = train_tokens[1:seq_len + 1].unsqueeze(0)

        # Forward pass
        logits = model(batch_inputs)
        logits = logits.transpose(1, 2)  # (batch, seq_len, vocab_size)

        # Compute loss
        loss = criterion(logits, batch_targets)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Compute final validation loss
    final_val_loss = compute_val_loss(model, val_tokens)

    # Save checkpoint
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }
    torch.save(checkpoint, checkpoint_path)

    return (float(initial_val_loss), float(final_val_loss))