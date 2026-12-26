import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

def fit_byte_lm(train_text, validation_text, steps, checkpoint_path):
    """
    Train a two-block causal Transformer byte language model end to end.
    
    Args:
        train_text (str): Training text data as string
        validation_text (str): Validation text data as string
        steps (int): Number of training steps
        checkpoint_path (str): Path to save model and optimizer state
    
    Returns:
        tuple: (validation_loss_before, validation_loss_after)
    """
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Hyperparameters
    vocab_size = 256  # Bytes
    d_model = 128     # Model dimension
    n_heads = 8       # Number of attention heads
    dropout = 0.1     # Dropout rate
    batch_size = 32   # Batch size for training
    
    # Tokenization: Convert text to byte indices
    def text_to_bytes(text):
        return [ord(c) for c in text]
    
    train_bytes = torch.tensor(text_to_bytes(train_text), dtype=torch.long, device=device)
    val_bytes = torch.tensor(text_to_bytes(validation_text), dtype=torch.long, device=device)
    
    # Create data loader function
    def get_batch(split):
        data = train_bytes if split == 'train' else val_bytes
        ix = torch.randint(len(data) - 1024, (batch_size,), device=device)
        x = torch.stack([data[i:i+1024] for i in ix])
        y = torch.stack([data[i+1:i+1025] for i in ix])
        return x, y
    
    # Positional encoding
    class PositionalEncoding(nn.Module):
        def __init__(self, d_model, max_len=1024):
            super().__init__()
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer('pe', pe.unsqueeze(0))
        
        def forward(self, x):
            return x + self.pe[:, :x.size(1), :]
    
    # Transformer Block
    class TransformerBlock(nn.Module):
        def __init__(self, d_model, n_heads, dropout):
            super().__init__()
            self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_model * 4),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 4, d_model),
                nn.Dropout(dropout)
            )
        
        def forward(self, x):
            # Causal masking
            seq_len = x.size(1)
            mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool().to(x.device)
            
            attn_out, _ = self.attn(x, x, x, key_padding_mask=None, need_weights=False, attn_mask=mask)
            x = x + attn_out
            x = self.norm1(x)
            
            ffn_out = self.ffn(x)
            x = x + ffn_out
            x = self.norm2(x)
            return x
    
    # Full Transformer Model
    class ByteLM(nn.Module):
        def __init__(self, vocab_size, d_model, n_heads, dropout, num_blocks=2):
            super().__init__()
            self.token_embedding = nn.Embedding(vocab_size, d_model)
            self.positional_encoding = PositionalEncoding(d_model)
            self.blocks = nn.Sequential(*[TransformerBlock(d_model, n_heads, dropout) for _ in range(num_blocks)])
            self.lm_head = nn.Linear(d_model, vocab_size)
        
        def forward(self, x):
            # Embed tokens and add positional encoding
            x = self.token_embedding(x)
            x = self.positional_encoding(x)
            
            # Apply transformer blocks
            x = self.blocks(x)
            
            # Final linear layer for next-byte prediction
            logits = self.lm_head(x)
            return logits
    
    # Initialize model, optimizer, and loss function
    model = ByteLM(vocab_size, d_model, n_heads, dropout).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Validation loss calculation function
    def compute_loss(data):
        model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for _ in range(len(data) // batch_size + 1):
                x, y = get_batch('val')
                logits = model(x)
                loss = criterion(logits.view(-1, vocab_size), y.view(-1))
                total_loss += loss.item()
        return total_loss / (len(data) // batch_size + 1)
    
    # Compute validation loss before training
    val_loss_before = compute_loss(val_bytes)
    
    # Training loop
    model.train()
    for step in range(steps):
        x, y = get_batch('train')
        
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits.view(-1, vocab_size), y.view(-1))
        loss.backward()
        optimizer.step()
        
        if (step + 1) % 50 == 0:
            print(f"Step {step+1}/{steps}, Loss: {loss.item():.4f}")
    
    # Compute validation loss after training
    val_loss_after = compute_loss(val_bytes)
    
    # Save model and optimizer state
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict()
    }, checkpoint_path)
    
    return (val_loss_before, val_loss_after)