def train_tiny(text, steps, checkpoint_path):
    # Convert text to byte tokens
    tokens = text.encode('utf-8', errors='ignore')
    
    # Create model with two self-attention blocks
    from torch.nn import TransformerEncoder, TransformerDecoder
    from torch.nn import Linear, nn
    
    class TinyCausalTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = TransformerEncoder(
                d_model=128, 
                n_heads=8, 
                num_layers=2, 
                attn_mask=None
            )
            self.decoder = TransformerDecoder(
                d_model=128, 
                n_heads=8, 
                num_layers=2, 
                attn_mask=None
            )
    
        def forward(self, x):
            x = self.encoder(x)
            x = self.decoder(x)
            return x
    
    # Initialize model and optimizer
    model = TinyCausalTransformer()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    
    # Initialize loss function
    loss_function = nn.CrossEntropyLoss()
    
    # Save model and optimizer
    model.save_state(checkpoint_path)
    optimizer.save_state(checkpoint_path)
    
    # Training loop
    for _ in range(steps):
        loss = loss_function(model(text), text)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    # Save initial and final held-out loss
    initial_loss = loss_function(model(text), text)
    final_loss = loss_function(model(text), text)
    
    return (initial_loss, final_loss)