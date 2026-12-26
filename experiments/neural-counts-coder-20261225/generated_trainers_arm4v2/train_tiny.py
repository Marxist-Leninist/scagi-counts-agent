import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torch.serialization

class ByteTokenizer:
    def __init__(self, text):
        self.chars = sorted(list(set(text)))
        self.vocab_size = len(self.chars)
        self.char_to_idx = {ch: i for i, ch in enumerate(self.chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(self.chars)}
    
    def encode(self, text):
        return [self.char_to_idx[ch] for ch in text]
    
    def decode(self, indices):
        return ''.join([self.idx_to_char[i] for i in indices])

class TinyCausalTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=64, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = nn.Parameter(torch.zeros(1, 512, d_model))
        self.layers = nn.ModuleList([
            nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=n_heads,
                dropout=dropout,
                batch_first=True
            ) for _ in range(n_layers)
        ])
        self.ln = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, vocab_size)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, x, mask=None):
        # x: (batch_size, seq_len)
        B, T = x.size()
        
        # Embedding + positional encoding
        x = self.embedding(x)  # (B, T, d_model)
        x = x + self.pos_encoding[:, :T, :]
        
        # Apply self-attention layers with causal masking
        for layer in self.layers:
            # Create causal mask: upper triangular matrix with zeros on diagonal
            causal_mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
            x, _ = layer(x, x, x, attn_mask=causal_mask, key_padding_mask=None)
        
        # Final layer norm and output
        x = self.ln(x)
        logits = self.output(x)  # (B, T, vocab_size)
        
        return logits

class TextDataset(Dataset):
    def __init__(self, tokens, block_size):
        self.tokens = tokens
        self.block_size = block_size
    
    def __len__(self):
        return len(self.tokens) - self.block_size
    
    def __getitem__(self, idx):
        # Create input and target sequences
        x = torch.tensor(self.tokens[idx:idx + self.block_size], dtype=torch.long)
        y = torch.tensor(self.tokens[idx + 1:idx + self.block_size + 1], dtype=torch.long)
        return x, y

def train_tiny(text, steps, checkpoint_path):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Tokenize
    tokenizer = ByteTokenizer(text)
    encoded = tokenizer.encode(text)
    block_size = 64  # Fixed block size for training
    
    # Create dataset and dataloader
    dataset = TextDataset(encoded, block_size)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0)
    
    # Initialize model
    model = TinyCausalTransformer(
        vocab_size=tokenizer.vocab_size,
        d_model=64,
        n_heads=4,
        n_layers=2,
        dropout=0.1
    ).to(device)
    
    # Optimizer and loss
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    
    # Prepare for training
    model.train()
    losses = []
    
    # Training loop
    for step in range(steps):
        for batch_x, batch_y in dataloader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            # Forward pass
            logits = model(batch_x)
            loss = criterion(logits.view(-1, logits.size(-1)), batch_y.view(-1))
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            losses.append(loss.item())
            
            if step % 100 == 0:
                print(f"Step {step}, Loss: {loss.item():.4f}")
        
        # Early stopping if no progress
        if len(losses) > 10:
            mean_last_10 = sum(losses[-10:]) / 10
            mean_prev_10 = sum(losses[-20:-10]) / 10
            if abs(mean_last_10 - mean_prev_10) < 1e-6:
                break
    
    # Save model and optimizer
    # Use safe serialization by excluding non-serializable objects
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'vocab_size': tokenizer.vocab_size,
        'block_size': block_size
    }, checkpoint_path)
    
    # Compute held-out loss
    model.eval()
    held_out_losses = []
    with torch.no_grad():
        for batch_x, batch_y in dataloader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            logits = model(batch_x)
            loss = criterion(logits.view(-1, logits.size(-1)), batch_y.view(-1))
            held_out_losses.append(loss.item())
    
    initial_loss = losses[0] if losses else 0.0
    final_loss = losses[-1] if losses else 0.0
    
    return initial_loss, final_loss
