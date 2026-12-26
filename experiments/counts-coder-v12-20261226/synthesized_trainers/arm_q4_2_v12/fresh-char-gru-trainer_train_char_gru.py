import torch
import torch.nn as nn


class CharGRU(nn.Module):
    """2-layer causal GRU language model with byte-level tokenization."""

    def __init__(self, vocab_size=256, embed_dim=128, hidden_dim=256, num_layers=2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.gru = nn.GRU(
            embed_dim, hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
        )
        self.out_head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len) byte tensor in [0, 255]
        Returns:
            logits: (batch, seq_len, vocab_size)
        """
        # Embedding
        h = self.embed(x)  # (B, T, E)

        # GRU forward
        _, hidden = self.gru(h)  # hidden: (num_layers, B, H)

        # Linear head on last time-step hidden state
        logits = self.out_head(hidden[-1])  # (B, vocab_size)
        return logits


def train_char_gru(text, steps, checkpoint_path):
    """
    Train a small causal byte-level GRU language model.

    Args:
        text (str): UTF-8 training text.
        steps (int): Number of AdamW optimization steps.
        checkpoint_path (str): Path to save model + optimizer state_dict.

    Returns:
        tuple: (initial_val_loss, final_val_loss) as floats on held-out split.
    """
    # ── Byte tokenization ────────────────────────────────────────────────
    byte_text = text.encode("utf-8")  # bytes object
    if len(byte_text) < 2:
        raise ValueError("Text must contain at least 2 bytes for a train/val split.")

    # Deterministic held-out split: last ~10% of bytes as validation
    val_start = int(len(byte_text) * 0.9)
    if val_start < 1:
        val_start = 1

    train_bytes = byte_text[:val_start]
    val_bytes = byte_text[val_start:]

    # Convert to tensors (uint8 → long for embedding lookup)
    train_ids = torch.tensor(list(train_bytes), dtype=torch.long).unsqueeze(0)   # (1, T_train)
    val_ids = torch.tensor(list(val_bytes), dtype=torch.long).unsqueeze(0)       # (1, T_val)

    if len(val_ids.shape[1]) < 2:
        raise ValueError("Validation split too small; need at least 2 bytes.")

    # ── Device selection ────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Model, optimizer, loss ───────────────────────────────────────────
    model = CharGRU(vocab_size=256, embed_dim=128, hidden_dim=256, num_layers=2)
    model.to(device)

    train_ids = train_ids.to(device)
    val_ids = val_ids.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    # ── Initial validation loss (before any training) ───────────────────
    initial_val_loss = _eval_loss(model, val_ids, criterion).item()

    # ── Training loop ────────────────────────────────────────────────────
    for step in range(steps):
        optimizer.zero_grad()

        # Feed full sequence; predict next byte at each position
        logits = model(train_ids)  # (1, T_train, 256)

        # Flatten for cross-entropy: input[i] → target[i+1]
        logits_flat = logits.reshape(-1, 256)
        targets_flat = train_ids[0, :-1]  # shift by one

        loss = criterion(logits_flat, targets_flat)
        loss.backward()
        optimizer.step()

    # ── Final validation loss (after training) ───────────────────────────
    final_val_loss = _eval_loss(model, val_ids, criterion).item()

    # ── Save checkpoint ───────────────────────────────────────────────────
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "initial_val_loss": initial_val_loss,
        "final_val_loss": final_val_loss,
    }, checkpoint_path)

    return (initial_val_loss, final_val_loss)


def _eval_loss(model, ids, criterion):
    """Evaluate next-byte cross-entropy loss on a sequence tensor."""
    model.eval()
    with torch.no_grad():
        logits = model(ids)  # (1, T, V)
        logits_flat = logits.reshape(-1, logits.shape[-1])
        targets_flat = ids[0, :-1]
        return criterion(logits_flat, targets_flat)