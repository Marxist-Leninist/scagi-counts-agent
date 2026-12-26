import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np

class ByteDataset(Dataset):
    def __init__(self, text, seq_len=128):
        self.seq_len = seq_len
        # Convert text to bytes (UTF-8)
        self.bytes_ = [b for b in text.encode('utf-8')]
        # Create input-target pairs: input is all but last byte, target is next byte
        self.data = []
        for i in range(len(self.bytes_) - seq_len):
            x = torch.tensor(self.bytes_[i:i + seq_len], dtype=torch.long)
            y = torch.tensor(self.bytes_[i + 1:i + seq_len + 1], dtype=torch.long)
            self.data.append((x, y))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1):
        super().__init__()
        # Use padding to maintain sequence length and ensure causal (left-padded)
        pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size,
                              stride=1, padding=pad, dilation=dilation, bias=False)
        self.norm1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size,
                              stride=1, padding=pad, dilation=dilation, bias=False)
        self.norm2 = nn.BatchNorm1d(out_channels)
        # Skip connection
        if in_channels != out_channels:
            self.shortcut = nn.Conv1d(in_channels, out_channels, 1, bias=False)
        else:
            self.shortcut = None

    def forward(self, x):
        residual = x
        # First conv + norm + ReLU
        x = torch.relu(self.norm1(self.conv1(x)))
        # Second conv + norm (no activation yet)
        x = self.norm2(self.conv2(x))
        # Add shortcut if needed
        if self.shortcut is not None:
            residual = self.shortcut(residual)
        # Final ReLU after addition
        return torch.relu(x + residual)

class ResidualConvLM(nn.Module):
    def __init__(self, vocab_size=256, embed_dim=128, num_blocks=2, kernel_size=3, dilation_growth=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        # Build residual blocks with increasing dilations
        self.blocks = nn.ModuleList()
        in_channels = embed_dim
        for i in range(num_blocks):
            out_channels = embed_dim  # Keep same dimension
            dilation = dilation_growth ** i
            block = ResidualConvBlock(in_channels, out_channels, kernel_size=kernel_size, dilation=dilation)
            self.blocks.append(block)
            in_channels = out_channels

        # Final linear layer to output logits for next byte (256 classes)
        self.output_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        # x: [batch_size, seq_len] -> embed
        x = self.embedding(x)  # [B, L, D]
        x = x.transpose(1, 2)   # [B, D, L] for Conv1d

        # Apply residual blocks (each preserves length due to padding)
        for block in self.blocks:
            x = block(x)

        # Final linear layer
        x = self.output_head(x.transpose(1, 2))  # Back to [B, L, V]
        return x


def train_residual_conv_lm(text, steps, checkpoint_path):
    """
    Train a small causal byte-level 1D Residual ConvNet language model.

    Args:
        text (str): Input UTF-8 encoded training text.
        steps (int): Number of training steps.
        checkpoint_path (str): Path to save the state_dict.

    Returns:
        tuple: (initial_val_loss, final_val_loss) as Python floats.
    """
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Hyperparameters
    batch_size = 16
    seq_len = 128
    lr = 3e-4

    # Create dataset and dataloader
    dataset = ByteDataset(text, seq_len=seq_len)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Split data: use last 10% for validation
    val_ratio = 0.1
    n_total = len(dataset)
    n_val = int(n_total * val_ratio)
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [n_total - n_val, n_val]
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Initialize model
    model = ResidualConvLM(vocab_size=256, embed_dim=128, num_blocks=2).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    # Training loop
    model.train()
    total_loss = 0.0
    step_count = 0

    # Initial validation loss
    model.eval()
    val_loss_sum = 0.0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            # Reshape to [B*L, V] and targets [B*L]
            loss = criterion(logits.view(-1, 256), y.view(-1))
            val_loss_sum += loss.item()
    initial_val_loss = val_loss_sum / len(val_loader)

    # Training
    model.train()
    for step in range(steps):
        x, y = next(iter(dataloader))  # Get one batch
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits.view(-1, 256), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        step_count += 1

    # Final validation
    model.eval()
    val_loss_sum = 0.0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits.view(-1, 256), y.view(-1))
            val_loss_sum += loss.item()
    final_val_loss = val_loss_sum / len(val_loader)

    # Save checkpoint with weights_only=True
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, checkpoint_path, pickle_protocol=4)

    return (float(initial_val_loss), float(final_val_loss))