import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualConvBlock(nn.Module):
    """Single residual convolution block with causal left-padded Conv1d."""

    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        self.pad = kernel_size - 1  # left-pad so output[t] depends on positions <= t
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel_size)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=kernel_size)

    def forward(self, x):
        residual = x
        # Left-pad to ensure causal: position t only sees positions <= t
        out = F.pad(x, (self.pad, 0))
        out = self.conv1(out)
        out = self.relu(out)
        out = self.conv2(out)
        return out + residual


class ResidualConvLM(nn.Module):
    """Causal byte-level language model with residual Conv1d blocks."""

    def __init__(self, vocab_size: int = 256, hidden_dim: int = 32, num_blocks: int = 2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.blocks = nn.ModuleList([ResidualConvBlock(hidden_dim) for _ in range(num_blocks)])
        self.output_head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        # x: (batch, seq_len) of byte tokens
        h = self.embedding(x).transpose(1, 2)  # (batch, hidden_dim, seq_len)
        for block in self.blocks:
            h = block(h)
        h = h.transpose(1, 2)  # (batch, seq_len, hidden_dim)
        logits = self.output_head(h)  # (batch, seq_len, vocab_size)
        return logits


def train_residual_conv_lm(text: str, steps: int, checkpoint_path: str):
    """
    Train a small causal byte-level Residual ConvNet language model.

    Args:
        text: UTF-8 text to train on.
        steps: Number of training steps.
        checkpoint_path: Path to save the state_dict checkpoint.

    Returns:
        Tuple (initial_val_loss, final_val_loss) as Python floats,
        computed on a held-out validation slice of text.
    """
    # Byte tokenization
    byte_tokens = list(text.encode('utf-8'))
    total_bytes = len(byte_tokens)

    if total_bytes < 2:
        raise ValueError("Text must encode to at least 2 bytes for training.")

    # Split into train and validation (90/10, hold out last portion)
    val_size = max(1, int(total_bytes * 0.1))
    train_end = total_bytes - val_size
    if train_end < 1:
        raise ValueError("Not enough data for training/validation split.")

    train_bytes = byte_tokens[:train_end]
    val_bytes = byte_tokens[train_end:]

    # Convert to tensors
    device = torch.device('cpu')
    train_tensor = torch.tensor(train_bytes, dtype=torch.long, device=device).unsqueeze(0)  # (1, seq_len)
    val_tensor = torch.tensor(val_bytes, dtype=torch.long, device=device).unsqueeze(0)

    # Model setup
    hidden_dim = 32
    num_blocks = 2
    model = ResidualConvLM(vocab_size=256, hidden_dim=hidden_dim, num_blocks=num_blocks)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    def compute_val_loss():
        """Compute validation loss on held-out slice."""
        model.eval()
        with torch.no_grad():
            # Use val bytes as targets; inputs are the first len(val_bytes)-1 bytes of val_tensor
            input_len = min(len(val_bytes), train_end)  # use available context from train + start of val
            if input_len < 2:
                return float('inf')

            # Build a sequence for validation: last portion of train + val bytes as targets
            seq_input = torch.tensor(
                byte_tokens[max(0, train_end - hidden_dim):train_end] + val_bytes[:-1],
                dtype=torch.long, device=device
            ).unsqueeze(0)
            logits = model(seq_input)  # (1, seq_len, vocab_size)

            # Targets: shift by one position
            targets = torch.tensor(val_bytes[:seq_input.shape[1] - 1], dtype=torch.long, device=device).unsqueeze(0)
            loss = F.cross_entropy(
                logits[:, -targets.shape[1]:, :].reshape(-1, 256),
                targets.reshape(-1)
            )
        model.train()
        return loss.item()

    # Compute initial validation loss before training
    initial_val_loss = compute_val_loss()

    # Training loop with sliding window over train data
    seq_len = min(64, len(train_bytes))  # context length for training

    if seq_len < 2:
        raise ValueError("Not enough training data.")

    for step in range(steps):
        model.train()
        optimizer.zero_grad()

        # Random window from train bytes
        start = torch.randint(0, max(1, len(train_bytes) - seq_len), (1,), device=device).item()
        window = byte_tokens[start:start + seq_len]
        if len(window) < 2:
            continue

        input_seq = torch.tensor(window[:-1], dtype=torch.long, device=device).unsqueeze(0)
        target_seq = torch.tensor(window[1:], dtype=torch.long, device=device).unsqueeze(0)

        logits = model(input_seq)  # (batch, seq_len-1, vocab_size)

        loss = F.cross_entropy(logits.reshape(-1, 256), target_seq.reshape(-1))
        loss.backward()
        optimizer.step()

    # Compute final validation loss after training
    final_val_loss = compute_val_loss()

    # Save checkpoint as state_dict (loadable with weights_only=True)
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }
    torch.save(checkpoint, checkpoint_path)

    return (float(initial_val_loss), float(final_val_loss))