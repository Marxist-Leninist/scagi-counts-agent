import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import random
import numpy as np

class CharGRU(nn.Module):
    def __init__(self, vocab_size=256, embed_dim=128, hidden_dim=256, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False
        )
        self.output_head = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, hidden=None):
        embedded = self.embedding(x)
        gru_out, hidden = self.gru(embedded, hidden)
        output = self.output_head(self.dropout(gru_out))
        return output, hidden

class ByteTextDataset(Dataset):
    def __init__(self, text, seq_len=64):
        self.seq_len = seq_len
        self.tokens = [ord(c) for c in text]
        self.data = []
        for i in range(len(self.tokens) - seq_len):
            self.data.append((self.tokens[i:i + seq_len], self.tokens[i + 1:i + seq_len + 1]))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        inp, target = self.data[idx]
        return torch.tensor(inp, dtype=torch.long), torch.tensor(target, dtype=torch.long)

def train_char_gru(text, steps, checkpoint_path):
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create dataset and dataloader
    dataset = ByteTextDataset(text, seq_len=64)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0)

    # Initialize model
    model = CharGRU(vocab_size=256, embed_dim=128, hidden_dim=256, num_layers=2).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    # Split data: 90% train, 10% validation
    total_len = len(dataset)
    train_size = int(0.9 * total_len)
    val_size = total_len - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    val_dataloader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)

    # Training loop
    model.train()
    total_loss = 0.0
    step = 0

    # Initial validation loss
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for inp, target in val_dataloader:
            inp, target = inp.to(device), target.to(device)
            output, _ = model(inp)
            loss = criterion(output.view(-1, 256), target.view(-1))
            val_loss += loss.item()
    initial_val_loss = val_loss / len(val_dataloader)

    # Training loop
    model.train()
    for epoch in range(steps):
        for inp, target in dataloader:
            inp, target = inp.to(device), target.to(device)
            optimizer.zero_grad()
            output, _ = model(inp)
            loss = criterion(output.view(-1, 256), target.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
            step += 1
            if step >= steps:
                break
        if step >= steps:
            break

    # Final validation loss
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for inp, target in val_dataloader:
            inp, target = inp.to(device), target.to(device)
            output, _ = model(inp)
            loss = criterion(output.view(-1, 256), target.view(-1))
            val_loss += loss.item()
    final_val_loss = val_loss / len(val_dataloader)

    # Save model and optimizer state
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, checkpoint_path)

    return initial_val_loss, final_val_loss
