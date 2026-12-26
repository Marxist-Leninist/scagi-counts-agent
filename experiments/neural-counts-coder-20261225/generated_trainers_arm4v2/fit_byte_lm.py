import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from typing import Tuple

class ByteTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # Self-attention with causal masking
        attn_out, _ = self.attn(x, x, x, attn_mask=mask, need_weights=False)
        x = x + self.dropout(attn_out)
        x = self.norm1(x)

        # Feed-forward network
        ffn_out = self.ffn(x)
        x = x + self.dropout(ffn_out)
        x = self.norm2(x)
        return x

class ByteLM(nn.Module):
    def __init__(self, vocab_size: int = 256, d_model: int = 256, n_heads: int = 8, n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = nn.Parameter(torch.zeros(1, 1024, d_model))  # Max sequence length
        self.blocks = nn.ModuleList([ByteTransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, vocab_size)
        self.d_model = d_model

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # Embedding + positional encoding
        x = self.embedding(x) * (self.d_model ** 0.5)
        seq_len = x.size(1)
        pos_enc = self.positional_encoding[:, :seq_len, :]
        x = x + pos_enc

        # Apply transformer blocks
        for block in self.blocks:
            x = block(x, mask)

        # Final layer norm and output projection
        x = self.ln(x)
        return self.output_proj(x)

def create_causal_mask(seq_len: int) -> torch.Tensor:
    """Create a causal mask for self-attention."""
    mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
    return mask

def text_to_tensor(text: str, device: torch.device) -> torch.Tensor:
    """Convert text string to tensor of byte indices."""
    return torch.tensor([ord(c) for c in text], dtype=torch.long, device=device)

def pad_sequence(tensor: torch.Tensor, target_len: int) -> torch.Tensor:
    """Pad tensor to target length with zeros."""
    if tensor.size(0) >= target_len:
        return tensor[:target_len]
    pad_len = target_len - tensor.size(0)
    return torch.cat([tensor, torch.zeros(pad_len, dtype=tensor.dtype, device=tensor.device)])

def get_batch(text: str, batch_size: int, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate a batch of input and target sequences."""
    text_tensor = text_to_tensor(text, device)
    total_len = text_tensor.size(0)
    inputs = []
    targets = []

    for _ in range(batch_size):
        start_idx = torch.randint(0, total_len - seq_len, (1,)).item()
        end_idx = start_idx + seq_len
        seq = text_tensor[start_idx:end_idx]
        inputs.append(seq[:-1])
        targets.append(seq[1:])

    # Pad sequences to same length
    inputs = torch.stack([pad_sequence(seq, seq_len - 1) for seq in inputs])
    targets = torch.stack([pad_sequence(seq, seq_len - 1) for seq in targets])

    return inputs, targets

def fit_byte_lm(train_text: str, validation_text: str, steps: int, checkpoint_path: str) -> Tuple[float, float]:
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Initialize model
    model = ByteLM(d_model=256, n_heads=8, n_layers=2, dropout=0.1).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding (0)

    # Load checkpoint if exists
    start_step = 0
    if checkpoint_path:
        try:
            if torch.path.exists(checkpoint_path):
                checkpoint = torch.load(checkpoint_path, map_location=device)
                model.load_state_dict(checkpoint['model_state_dict'])
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                start_step = checkpoint['step']
                print(f"Loaded checkpoint from step {start_step}")
        except Exception as e:
            print(f"Warning: Could not load checkpoint: {e}")

    # Prepare validation data
    val_tensor = text_to_tensor(validation_text, device)
    val_len = val_tensor.size(0)
    val_inputs = val_tensor[:-1].unsqueeze(0)  # [1, seq_len]
    val_targets = val_tensor[1:].unsqueeze(0)   # [1, seq_len]

    # Causal mask for validation
    val_mask = create_causal_mask(val_inputs.size(1)).to(device)

    # Training loop
    model.train()
    val_loss_before = float('inf')
    val_loss_after = float('inf')

    for step in range(start_step, steps):
        # Get batch
        inputs, targets = get_batch(train_text, batch_size=16, seq_len=128, device=device)
        seq_len = inputs.size(1)

        # Create causal mask
        mask = create_causal_mask(seq_len).to(device)

        # Forward pass
        outputs = model(inputs, mask=mask)  # [B, L, V]
        loss = criterion(outputs.view(-1, 256), targets.view(-1))

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # Evaluate validation loss every 100 steps
        if step % 100 == 0 or step == steps - 1:
            model.eval()
            with torch.no_grad():
                val_outputs = model(val_inputs, mask=val_mask)
                val_loss = criterion(val_outputs.view(-1, 256), val_targets.view(-1))
                if step == 0:
                    val_loss_before = val_loss.item()
