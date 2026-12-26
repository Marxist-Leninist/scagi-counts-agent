import torch
import torch.nn as nn
import torch.optim as optim


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, block_size):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.block_size = block_size

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.permute(2, 0, 1, 3, 4)

        attn = (q @ k.transpose(-2, -1)) / (self.d_head ** 0.5)
        causal_mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        attn = attn.masked_fill(causal_mask.unsqueeze(0), float('-inf'))
        attn = attn.softmax(dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(B, T, C)
        return self.proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, block_size):
        super().__init__()
        self.attn = CausalSelfAttention(d_model, n_heads, block_size)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=64, n_heads=4, block_size=128, n_layers=2):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, block_size, d_model))
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, block_size) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        x = self.token_emb(idx) + self.pos_emb[:, :T]
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))


def train_tiny(text, steps, checkpoint_path):
    # Byte tokenization
    vocab_size = 256

    def tokenize(s):
        return torch.tensor(list(s.encode('utf-8', errors='replace')), dtype=torch.long)

    tokens = tokenize(text)
    if len(tokens) < 2:
        raise ValueError("Input text must have at least 2 bytes for next-token prediction.")

    # Split into train and held-out (last ~10%)
    split_idx = max(1, int(len(tokens) * 0.9))
    train_tokens = tokens[:split_idx]
    val_tokens = tokens[split_idx:] if len(tokens) - split_idx >= 2 else tokens

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    block_size = min(128, len(train_tokens))
    model = TinyTransformer(vocab_size=vocab_size, d_model=64, n_heads=4, block_size=block_size, n_layers=2)
    model = model.to(device)

    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

    def compute_loss(input_ids):
        """Compute next-token prediction loss on a sequence."""
        T = min(block_size, len(input_ids))
        x = input_ids[:T].to(device).unsqueeze(0)  # (1, T)
        outputs = model(x)  # (1, T-1, vocab_size) after head applied to positions 0..T-2

        # Predict next token at each position: logits[i] predicts tokens[i+1]
        targets = x[:, 1:T].to(device)  # (1, T-1)
        loss = nn.functional.cross_entropy(outputs.reshape(-1, vocab_size), targets.reshape(-1))
        return loss

    def evaluate():
        """Compute held-out loss."""
        model.eval()
        with torch.no_grad():
            val_loss = compute_loss(val_tokens).item()
        model.train()
        return val_loss

    # Initial held-out loss (before training)
    initial_val_loss = evaluate()

    # Training loop
    for step in range(steps):
        optimizer.zero_grad()
        train_loss = compute_loss(train_tokens)
        train_loss.backward()
        optimizer.step()

    # Final held-out loss (after training)
    final_val_loss = evaluate()

    # Save checkpoint with both model and optimizer state dicts
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'initial_val_loss': initial_val_loss,
        'final_val_loss': final_val_loss,
    }, checkpoint_path)

    return (initial_val_loss, final_val_loss)