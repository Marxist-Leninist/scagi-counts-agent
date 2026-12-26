def train_char_gru(text, steps, checkpoint_path):
    # Convert text to bytes
    text_bytes = text.encode('utf-8')
    
    # Number of tokens (UTF-8 has 256 characters)
    num_tokens = 256
    
    # Create Embedding layer
    embedding = nn.Embedding(num_tokens, input_dim=num_tokens)
    
    # Define model parameters
    model = nn.Sequential(
        nn.GRU(num_tokens, 256, batch_first=True, bidirectional=False),
        nn.GRU(256, 256, batch_first=True, bidirectional=False)
    )
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    
    # Define loss function
    loss_fn = nn.CrossEntropyLoss()
    
    # Split text into training and validation sets
    train_text = text_bytes[:steps]
    val_text = text_bytes[steps:]
    
    # Hold-out split
    val_loader = torch.utils.data.DataLoader(val_text, batch_size=1, shuffle=False)
    
    # Initialize loss values
    initial_loss = 0
    final_loss = 0
    
    # Training loop
    for epoch in range(100):
        # Prepare data
        inputs, labels = torch.utils.data.DataLoader(train_text, batch_size=1, shuffle=False)
        
        # Forward pass
        outputs, hidden1 = model(inputs)
        outputs, hidden2 = model(outputs)
        
        # Compute loss
        loss = loss_fn(outputs, labels)
        
        # Backpropagation and optimizer update
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Update loss values
        initial_loss += loss.item()
        final_loss += loss.item()
    
    # Save model and optimizer state
    model.load_state_dict(torch.load(checkpoint_path))
    optimizer.load_state_dict(torch.load(checkpoint_path))
    
    # Return initial and final losses
    return (initial_loss / steps, final_loss / steps)