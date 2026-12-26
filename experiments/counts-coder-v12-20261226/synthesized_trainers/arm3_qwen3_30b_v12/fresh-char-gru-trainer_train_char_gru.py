import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import random

class CharGRU(nn.Module):
    def __init__(self, vocab_size=256, embed_dim=128, hidden_dim=256, num_layers=2):
        super(CharGRU, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False
        )
        self.output_head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        embedded = self.embedding(x)
        gru_out, hidden = self.gru(embedded, hidden)
        logits = self.output_head(gru_out)
        return logits, hidden

class CharDataset(Dataset):
    def __init__(self, text, seq_len=64):
        self.text = text
        self.seq_len = seq_len
        self.vocab_size = 256
        
        # Convert string to list of byte values (0-255)
        self.data = [ord(c) for c in text]
        
    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx:idx + self.seq_len], dtype=torch.long)
        y = torch.tensor(self.data[idx + 1:idx + self.seq_len + 1], dtype=torch.long)
        return x, y

def train_char_gru(text, steps, checkpoint_path):
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Hyperparameters
    batch_size = 32
    seq_len = 64
    embed_dim = 128
    hidden_dim = 256
    num_layers = 2
    lr = 1e-3
    
    # Create dataset and dataloader
    dataset = CharDataset(text, seq_len=seq_len)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    
    # Initialize model, loss, optimizer
    model = CharGRU(vocab_size=256, embed_dim=embed_dim, hidden_dim=hidden_dim, num_layers=num_layers).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    
    # Set seed for deterministic behavior
    torch.manual_seed(42)
    random.seed(42)
    
    # Split data: 90% train, 10% validation (deterministic split)
    total_len = len(dataset)
    val_size = int(total_len * 0.1)
    train_size = total_len - val_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Create validation dataloader
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=True)
    
    # Training loop
    model.train()
    total_loss = 0.0
    
    for step in range(steps):
        optimizer.zero_grad()
        
        x_batch, y_batch = next(iter(dataloader))
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)
        
        logits, _ = model(x_batch)
        
        # Reshape for cross-entropy: (batch_size * seq_len, vocab_size)
        loss = criterion(logits.view(-1, 256), y_batch.view(-1))
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    # Compute initial validation loss
    model.eval()
    with torch.no_grad():
        val_loss = 0.0
        for x_val, y_val in val_dataloader:
            x_val, y_val = x_val.to(device), y_val.to(device)
            logits, _ = model(x_val)
            loss = criterion(logits.view(-1, 256), y_val.view(-1))
            val_loss += loss.item()
        initial_val_loss = val_loss / len(val_dataloader)
    
    # Compute final validation loss
    with torch.no_grad():
        val_loss = 0.0
        for x_val, y_val in val_dataloader:
            x_val, y_val = x_val.to(device), y_val.to(device)
            logits, _ = model(x_val)
            loss = criterion(logits.view(-1, 256), y_val.view(-1))
            val_loss += loss.item()
        final_val_loss = val_loss / len(val_dataloader)
    
    # Save checkpoint
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, checkpoint_path)
    
    return initial_val_loss, final_val_loss