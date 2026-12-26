import torch
import torch.nn as nn
import torch.optim as optim


class CharGRU(nn.Module):
    """2-layer causal GRU language model with byte-level tokenization."""

    def __init__(self, vocab_size=256, embed_dim=64, hidden_dim=128, num_layers=2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.gru = nn.GRU(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
        )
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, h=None):
        """
        x: (batch, seq_len) byte indices
        h: optional initial hidden state (num_layers, batch, hidden_dim)
        Returns: logits (batch, seq_len, vocab_size), hidden state
        """
        emb = self.embed(x)  # (batch, seq_len, embed_dim)
        out, h = self.gru(emb, h)  # out: (batch, seq_len, hidden_dim)
        logits = self.fc(out)  # (batch, seq_len, vocab_size)
        return logits, h


def _byte_tokenize(text: str) -> torch.Tensor:
    """Encode UTF-8 text as a byte tensor of shape (len,) with values in [0, 255]."""
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long)


def _make_batches(byte_tensor: torch.Tensor, seq_len: int, batch_size: int):
    """
    Create sliding-window batches from a byte tensor.
    Each batch has shape (batch_size, seq_len) where the target is the next byte.
    Returns list of (input, target) pairs.
    """
    batches = []
    num_batches = (len(byte_tensor) - seq_len) // batch_size
    for i in range(num_batches):
        # Extract a contiguous chunk of batch_size * seq_len bytes
        start = i * batch_size * seq_len
        end = start + batch_size * seq_len
        chunk = byte_tensor[start:end]
        # Reshape to (batch_size, seq_len + 1) then split
        reshaped = chunk.view(batch_size, seq_len + 1)
        inputs = reshaped[:, :-1]  # (batch_size, seq_len)
        targets = reshaped[:, 1:]  # (batch_size, seq_len)
        batches.append((inputs, targets))
    return batches


def train_char_gru(text: str, steps: int, checkpoint_path: str):
    """
    Train a small causal byte-level GRU language model on the supplied UTF-8 text.

    Parameters:
        text (str): UTF-8 training text.
        steps (int): Number of training steps (batches).
        checkpoint_path (str): Path to save model + optimizer state_dict.

    Returns:
        tuple: (initial_val_loss, final_val_loss) as floats, computed on a
               deterministic held-out split of text.
    """
    # --- Device selection ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Hyperparameters ---
    seq_len = 64
    batch_size = 32
    embed_dim = 64
    hidden_dim = 128
    num_layers = 2
    vocab_size = 256

    # --- Deterministic held-out split (last 10% of text) ---
    split_idx = int(len(text) * 0.9)
    train_text = text[:split_idx]
    val_text = text[split_idx:]

    # --- Byte tokenization ---
    train_bytes = _byte_tokenize(train_text)
    val_bytes = _byte_tokenize(val_text)

    # --- Build validation batches ---
    val_batches = _make_batches(val_bytes, seq_len, batch_size)

    # --- Build model ---
    model = CharGRU(vocab_size, embed_dim, hidden_dim, num_layers).to(device)

    # --- Optimizer: AdamW ---
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # --- Loss function: cross-entropy over next-byte prediction ---
    criterion = nn.CrossEntropyLoss()

    # --- Helper: compute average loss over validation batches ---
    def compute_val_loss():
        model.eval()
        total_loss = 0.0
        count = 0
        with torch.no_grad():
            for inputs, targets in val_batches:
                inputs = inputs.to(device)
                targets = targets.to(device)
                logits, _ = model(inputs)
                # Flatten for cross-entropy: (batch*seq, vocab) vs (batch*seq,)
                loss = criterion(
                    logits.view(-1, vocab_size), targets.view(-1)
                )
                total_loss += loss.item()
                count += 1
        model.train()
        return total_loss / max(count, 1)

    # --- Compute initial validation loss (before training) ---
    initial_val_loss = compute_val_loss()

    # --- Build training batches ---
    train_batches = _make_batches(train_bytes, seq_len, batch_size)

    # --- Training loop ---
    for step in range(steps):
        # Cycle through training batches
        batch_idx = step % len(train_batches)
        inputs, targets = train_batches[batch_idx]
        inputs = inputs.to(device)
        targets = targets.to(device)

        # Forward pass
        optimizer.zero_grad()
        logits, _ = model(inputs)

        # Compute loss
        loss = criterion(logits.view(-1, vocab_size), targets.view(-1))

        # Backpropagation
        loss.backward()

        # Optimizer step
        optimizer.step()

    # --- Compute final validation loss (after training) ---
    final_val_loss = compute_val_loss()

    # --- Save checkpoint (model + optimizer state_dict) ---
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": {
            "vocab_size": vocab_size,
            "embed_dim": embed_dim,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "seq_len": seq_len,
        },
    }
    torch.save(checkpoint, checkpoint_path)

    return (initial_val_loss, final_val_loss)