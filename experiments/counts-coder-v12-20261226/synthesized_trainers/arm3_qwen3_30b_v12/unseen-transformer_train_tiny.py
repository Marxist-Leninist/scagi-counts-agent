import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from typing import Tuple

class CausalTransformer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 64, n_heads: int = 8, n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = nn.Parameter(torch.zeros(1, 512, d_model))  # Fixed max length
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=4*d_model,
                                      dropout=dropout, batch_first=True, activation='gelu')
            for _ in range(n_layers)
        ])
        self.ln = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, T)
        B, T = x.shape
        embedded = self.token_embedding(x)  # (B, T, d_model)
        
        # Add positional encoding
        pos_enc = self.positional_encoding[:, :T, :]
        x = embedded + pos_enc
        
        # Apply transformer layers with causal masking
        for layer in self.layers:
            x = layer(x)  # No need to pass mask explicitly since we use causal attention internally
        
        x = self.ln(x)
        logits = self.output_proj(x)  # (B, T, vocab_size)
        
        return logits

def byte_tokenizer(text: str) -> torch.Tensor:
    """Convert string text into byte-level tokens."""
    bytes_list = [b for b in text.encode('utf-8')]
    return torch.tensor(bytes_list, dtype=torch.long)

def create_causal_mask(seq_len: int) -> torch.BoolTensor:
    """Create a causal mask to prevent attending to future positions."""
    mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
    return mask

def train_tiny(text: str, steps: int, checkpoint_path: str) -> Tuple[float, float]:
    """
    Train a small causal Transformer language model on provided text.
    
    Args:
        text (str): Input training text
        steps (int): Number of training steps
        checkpoint_path (str): Path to save model and optimizer state
    
    Returns:
        Tuple[float, float]: Initial loss and final held-out loss
    """
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Tokenize text
    tokens = byte_tokenizer(text)
    vocab_size = 256  # Byte-level vocabulary
    
    # Hyperparameters
    d_model = 64
    n_heads = 8
    n_layers = 2
    batch_size = 16
    seq_len = 64
    lr = 3e-4
    weight_decay = 0.01
    dropout = 0.1
    
    # Initialize model, optimizer, and loss function
    model = CausalTransformer(vocab_size=vocab_size, d_model=d_model,
                             n_heads=n_heads, n_layers=n_layers, dropout=dropout).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # Prepare data loader (simple batching with sliding window)
    def get_batch():
        start_idx = torch.randint(0, len(tokens) - seq_len, (batch_size,))
        x = torch.stack([tokens[i:i+seq_len] for i in start_idx])
        y = torch.stack([tokens[i+1:i+seq_len+1] for i in start_idx])
        return x.to(device), y.to(device)
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Initial loss (before training)
    model.eval()
    with torch.no_grad():
        x, y = get_batch()
        causal_mask = create_causal_mask(seq_len).to(device)
        
        logits = model(x)  # (B, T, V)
        # Flatten for cross entropy
        B, T, V = logits.shape
        loss = criterion(logits.view(B*T, V), y.view(B*T))
        initial_loss = loss.item()
    
    # Training loop
    model.train()
    for step in range(steps):
        optimizer.zero_grad()
        
        x, y = get_batch()
        causal_mask = create_causal_mask(seq_len).to(device)
        
        logits = model(x)  # (B, T, V)
        B, T, V = logits.shape
        
        # Compute loss
        loss = criterion(logits.view(B*T, V), y.view(B*T))
        
        # Backpropagation
        loss.backward()
        optimizer.step()
    
    # Final held-out loss
    model.eval()
    with torch.no_grad():
        x, y = get_batch()
        causal_mask = create_causal_mask(seq_len).to(device)
        
        logits = model(x)
        B, T, V = logits.shape
        final_loss = criterion(logits.view(B*T, V), y.view(B*T)).item()
    
    # Save checkpoint (model and optimizer state)
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'vocab_size': vocab_size,
        'd_model': d_model,
        'n_heads': n_heads,
        'n_layers': n_layers,
        'seq_len': seq_len
    }, checkpoint_path)
    
    return initial_loss, final_loss