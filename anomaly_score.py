
# ==============================================================================
# 🧩 anomaly_score.py  –  PyTorch Version (No TensorFlow)
# ------------------------------------------------------------------------------
# Jesus Natividad Rodriguez A – Nov 2025
# ------------------------------------------------------------------------------
# Computes anomaly scores using a simple PyTorch Autoencoder
# trained on normalized numeric features.
# The bottleneck value corresponds to the latent dimension
# (NOT the number of clusters K).
# ==============================================================================

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler


# ------------------------------------------------------------------------------
# 🧠 Autoencoder class (simple fully-connected)
# ------------------------------------------------------------------------------
class SimpleAutoencoder(nn.Module):

    def __init__(self, input_dim: int, bottleneck_value: int = 6):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, bottleneck_value),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_value, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat


# ------------------------------------------------------------------------------
# ⚙ Function: getAnomalyScore
# ------------------------------------------------------------------------------
def getAnomalyScore(
    X: pd.DataFrame,
    bottleneck_value: int = 6,
    device: str = None
) -> pd.DataFrame:
    """
    Compute anomaly scores for a dataset using Autoencoder reconstruction error (PyTorch).

    Parameters
    ----------
    X : pd.DataFrame
        Input dataset (numeric features only).
    bottleneck_value : int, optional
        Size of the Autoencoder bottleneck layer. Default is 6.
    device : str, optional
        'cuda' or 'cpu'. Auto-detects if not specified.

    Returns
    -------
    pd.DataFrame
        Updated DataFrame with a new column 'anomaly_score' added (normalized 0–1).
    """

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- Prepare data ----
    X = X.drop(columns=["anomaly_score"], errors="ignore")
    X_numeric = X.select_dtypes(include=[np.number]).copy()

    if X_numeric.empty:
        raise ValueError("❌ No numeric columns found in input DataFrame.")

    # ---- Normalize features to [0, 1] ----
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X_numeric.values)
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(device)

    # ---- Build Autoencoder ----
    input_dim = X_tensor.shape[1]
    model = SimpleAutoencoder(input_dim, bottleneck_value).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4
    )

    criterion = nn.MSELoss()

    # ---- Train Autoencoder ----
    model.train()
    EPOCHS = 50
    BATCH_SIZE = 32

    dataset = torch.utils.data.TensorDataset(X_tensor, X_tensor)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    for ep in range(EPOCHS):

        total_loss = 0.0

        for xb, _ in loader:
            xb = xb.to(device)

            optimizer.zero_grad()
            x_hat = model(xb)
            loss = criterion(x_hat, xb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * xb.size(0)

        avg_loss = total_loss / len(loader.dataset)

        if (ep + 1) % 10 == 0:
            print(
                f"Epoch {ep+1}/{EPOCHS} – AE Training Loss: {avg_loss:.6f}"
            )

    # ---- Compute reconstruction errors ----
    model.eval()
    with torch.no_grad():
        X_hat = model(X_tensor)
        reconstruction_error = torch.mean(
            (X_hat - X_tensor) ** 2,
            dim=1
        ).cpu().numpy()

    # ---- Normalize errors to [0, 1] ----
    anomaly_score = (
        reconstruction_error - reconstruction_error.min()
    ) / (
        reconstruction_error.max() - reconstruction_error.min() + 1e-9
    )

    # ---- Return updated DataFrame ----
    X_out = X_numeric.copy()
    X_out["anomaly_score"] = anomaly_score

    print(
        f"✅ Anomaly scores computed using bottleneck={bottleneck_value} (PyTorch AE)."
    )

    return X_out
