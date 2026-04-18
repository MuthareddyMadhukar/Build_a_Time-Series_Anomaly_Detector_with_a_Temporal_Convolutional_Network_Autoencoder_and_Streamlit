import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

class CausalConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, **kwargs):
        super(CausalConv1d, self).__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=self.padding,
            dilation=dilation,
            **kwargs
        )

    def forward(self, x):
        out = self.conv(x)
        if self.padding > 0:
            out = out[:, :, :-self.padding]
        return out

class TCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation):
        super(TCNBlock, self).__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation=dilation)
        self.relu1 = nn.ReLU()
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation=dilation)
        self.relu2 = nn.ReLU()
        
        self.residual_conv = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None

    def forward(self, x):
        res = x
        out = self.relu1(self.conv1(x))
        out = self.relu2(self.conv2(out))
        if self.residual_conv:
            res = self.residual_conv(res)
        return out + res

class TCNEncoder(nn.Module):
    def __init__(self, in_channels, num_layers, kernel_size, latent_dim):
        super(TCNEncoder, self).__init__()
        layers = []
        channels = in_channels
        out_c = latent_dim
        for i in range(num_layers):
            dilation_size = 2 ** i
            layers.append(TCNBlock(channels, out_c, kernel_size, dilation=dilation_size))
            channels = out_c
        self.tcn = nn.Sequential(*layers)
        self.downsample = nn.Conv1d(out_c, latent_dim, kernel_size=2, stride=2)

    def forward(self, x):
        x = self.tcn(x)
        x = self.downsample(x)
        return x

class TCNDecoder(nn.Module):
    def __init__(self, out_channels, num_layers, kernel_size, latent_dim):
        super(TCNDecoder, self).__init__()
        self.upsample = nn.ConvTranspose1d(latent_dim, latent_dim, kernel_size=2, stride=2)
        
        layers = []
        channels = latent_dim
        for i in range(num_layers-1, -1, -1):
            dilation_size = 2 ** i
            layers.append(TCNBlock(channels, latent_dim, kernel_size, dilation=dilation_size))
        
        self.tcn = nn.Sequential(*layers)
        self.final_conv = nn.Conv1d(latent_dim, out_channels, 1)

    def forward(self, x):
        x = self.upsample(x)
        x = self.tcn(x)
        x = self.final_conv(x)
        return x

class TCNAutoencoder(nn.Module):
    def __init__(self, in_channels, num_layers, kernel_size, latent_dim):
        super(TCNAutoencoder, self).__init__()
        self.encoder = TCNEncoder(in_channels, num_layers, kernel_size, latent_dim)
        self.decoder = TCNDecoder(in_channels, num_layers, kernel_size, latent_dim)

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

def main():
    # Load settings
    with open('submission.json', 'r') as f:
        config = json.load(f)
        hp = config.get('model_hyperparameters', {})
        tcn_layers = hp.get('tcn_layers', 3)
        tcn_kernel_size = hp.get('tcn_kernel_size', 3)
        latent_dim = hp.get('latent_dim', 16)
    
    epochs = 20
    batch_size = 64
    lr = 0.001

    print("Loading data...")
    train_windows = np.load('data/processed/train_windows.npy')
    # train_windows is (num_samples, window_size, num_channels)
    # PyTorch wants (batch, channels, length)
    in_channels = train_windows.shape[2]
    
    train_windows = np.transpose(train_windows, (0, 2, 1))
    
    X_train = torch.tensor(train_windows, dtype=torch.float32)
    train_loader = DataLoader(TensorDataset(X_train, X_train), batch_size=batch_size, shuffle=True)

    print("Initializing model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TCNAutoencoder(in_channels=in_channels, num_layers=tcn_layers, 
                           kernel_size=tcn_kernel_size, latent_dim=latent_dim).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    print(f"Training on {device}...")
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0
        for batch_x, _ in train_loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_x)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss/len(train_loader):.6f}")

    os.makedirs('models', exist_ok=True)
    torch.save(model.state_dict(), 'models/tcn_autoencoder.pth')
    print("Model saved to models/tcn_autoencoder.pth")

if __name__ == '__main__':
    main()
