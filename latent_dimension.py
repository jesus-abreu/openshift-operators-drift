# ================================================================
# latent_dimension.py
# 🔎 AUTOENCODER LATENT DIMENSION OPTIMIZATION MODULE
# Jesus Natividad Rodriguez A, Nov 8th, 2025
# ================================================================
# Provides functions to:
#   - find optimal latent dimension
#   - train final AE with that dimension
#   - return latent features and reconstruction errors
# ================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ----------------------------------------------------------------
# Autoencoder class
# ----------------------------------------------------------------
class SmallAutoencoder(nn.Module):
    def __init__(self, in_len=21, latent_dim=8):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(8, 4, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        self.gap = nn.AdaptiveAvgPool1d(1)
        self.enc_lin = nn.Linear(4, latent_dim)

        self.dec_lin = nn.Linear(latent_dim, 4 * in_len)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(4, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(16, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

        self.in_len = in_len

    def forward(self, x):
        z = self.encoder(x)
        z = self.gap(z).squeeze(-1)
        z = self.enc_lin(z)

        h = self.dec_lin(z)
        h = h.view(-1, 4, self.in_len)
        x_hat = self.decoder(h)
        return x_hat

    def get_latent_feature_mapping(self, feature_names):
        weights = self.enc_lin.weight.detach().cpu().numpy()

        if len(feature_names) != weights.shape[1]:
            raise ValueError(
                f"Mismatch between feature_names ({len(feature_names)}) "
                f"and the number of input features in the model ({weights.shape[1]})."
            )

        feature_mapping = {}
        for latent_idx, weight_vector in enumerate(weights):
            ranked_features = np.argsort(-np.abs(weight_vector))
            feature_mapping[f"latent_dim_{latent_idx}"] = [
                feature_names[i] for i in ranked_features
            ]

        return feature_mapping

    @staticmethod
    def generate_latent_dimensions(num_features, min_dim=2, max_dim=None, num_steps=6):
        if max_dim is None:
            max_dim = max(2, num_features // 2)

        latent_dims = np.logspace(
            np.log10(min_dim),
            np.log10(max_dim),
            num=num_steps,
            dtype=int,
        )

        return sorted(set(latent_dims))


# ----------------------------------------------------------------
# Function: find_optimal_latent_dim
# ----------------------------------------------------------------
def find_optimal_latent_dim(X_train, X_val, latent_sizes=None,
                            device="cpu", epochs=5, batch_size=32):

    if latent_sizes is None:
        latent_sizes = SmallAutoencoder.generate_latent_dimensions(
            X_train.shape[1]
        )

    train_loader = DataLoader(
        TensorDataset(X_train, X_train),
        batch_size=batch_size,
        shuffle=True,
    )

    val_loader = DataLoader(
        TensorDataset(X_val, X_val),
        batch_size=batch_size,
        shuffle=False,
    )

    results = {}

    for latent_dim in latent_sizes:
        model = SmallAutoencoder(
            in_len=X_train.shape[1],
            latent_dim=latent_dim
        ).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        crit = nn.MSELoss()

        for ep in range(epochs):
            model.train()
            for xb, _ in train_loader:
                xb = xb.unsqueeze(1).to(device)
                x_hat = model(xb)
                loss = crit(x_hat, xb)

                opt.zero_grad()
                loss.backward()
                opt.step()

        model.eval()
        total = 0
        with torch.no_grad():
            for xb, _ in val_loader:
                xb = xb.unsqueeze(1).to(device)
                x_hat = model(xb)
                total += F.mse_loss(
                    x_hat, xb, reduction="sum"
                ).item()

        mse_val = total / len(val_loader.dataset)
        results[latent_dim] = mse_val
        print(f"Latent {latent_dim:2d} → Validation MSE = {mse_val:.6f}")

    plt.figure(figsize=(7, 5))
    plt.plot(list(results.keys()), list(results.values()), marker="o")
    plt.title("Reconstruction Error vs Latent Dimension")
    plt.xlabel("Latent Dimension (bottleneck size)")
    plt.ylabel("Validation MSE (lower is better)")
    plt.grid(True)
    plt.show()

    best_dim = min(results, key=results.get)
    print(f"Recommended latent dimension: {best_dim}")

    return best_dim


# ----------------------------------------------------------------
# Function: extract_latent_features
# ----------------------------------------------------------------
def extract_latent_features(X, model, feature_names=None, device="cpu"):

    model.eval()
    with torch.no_grad():
        x = X.unsqueeze(1).to(device)
        z = model.encoder(x)
        z = model.gap(z).squeeze(-1)
        z = model.enc_lin(z)

        x_hat = model(x)
        rec_error = torch.mean((x_hat - x) ** 2, dim=[1, 2]).cpu().numpy()
        latent = z.cpu().numpy()

    if feature_names is not None:
        latent_feature_mapping = model.get_latent_feature_mapping(feature_names)
    else:
        latent_feature_mapping = None

    ae_features = pd.DataFrame(
        latent,
        columns=[f"latent_{i}" for i in range(latent.shape[1])]
    )

    ae_features["reconstruction_error"] = rec_error

    return ae_features, latent_feature_mapping


# ----------------------------------------------------------------
# Function: train_final_autoencoder
# ----------------------------------------------------------------
def train_final_autoencoder(X_train, X_val, latent_dim,
                            device="cpu", epochs=20, batch_size=32):

    train_loader = DataLoader(
        TensorDataset(X_train, X_train),
        batch_size=batch_size,
        shuffle=True,
    )

    val_loader = DataLoader(
        TensorDataset(X_val, X_val),
        batch_size=batch_size,
        shuffle=False,
    )

    model = SmallAutoencoder(
        in_len=X_train.shape[1],
        latent_dim=latent_dim
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    crit = nn.MSELoss()

    for ep in range(epochs):
        model.train()
        for xb, _ in train_loader:
            xb = xb.unsqueeze(1).to(device)
            x_hat = model(xb)
            loss = crit(x_hat, xb)

            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = 0
            for xb, _ in val_loader:
                xb = xb.unsqueeze(1).to(device)
                val_loss += crit(model(xb), xb).item() * xb.size(0)

            val_loss /= len(val_loader.dataset)

        print(f"Epoch {ep+1}/{epochs}: val_loss={val_loss:.6f}")

    return model
