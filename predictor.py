# ================================================================
# predictor.py
# 🧠 MODEL: DriftPredictor (CNN for Operator Drift Classification)
# ================================================================
# Author: Jesus Natividad Rodriguez A
# Date:   Nov 2025
# ----------------------------------------------------------------
# Summary:
#   - 1D CNN that ingests numerical feature vectors (e.g., 21 normalized metrics)
#   - Learns to predict drift probability (0.0–1.0)
#   - Output: sigmoid-activated scalar suitable for MSE or BCE loss
# ----------------------------------------------------------------
# Recommended Training Settings (as per spec):
#   Optimizer: torch.optim.AdamW(lr=1e-3, weight_decay=1e-4)
#   Loss: torch.nn.MSELoss()
#   Epochs: 30
#   Batch size: 32
# ================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class DriftPredictor(nn.Module):
    def __init__(self, in_len=21):
        """
        Parameters
        ----------
        in_len : int
            Number of input features per sample (e.g., 21 numeric metrics
            from operator state or AE features + anomaly score).
        """
        super().__init__()

        # --- Convolutional feature extractor ---
        # Captures local feature interactions among metrics
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(16),

            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(32),

            nn.AdaptiveAvgPool1d(1)  # Global average pooling → shape [B, 32, 1]
        )

        # --- Fully connected classification head ---
        # Maps global features to drift probability
        self.classifier = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(16, 1),
            nn.Sigmoid()  # Output probability of drift
        )

        self.in_len = in_len

    def forward(self, x):
        """
        Forward pass of the CNN.
        Input shape:  [batch_size, 1, in_len]
        Output shape: [batch_size, 1] (drift probability)
        """
        features = self.feature_extractor(x)
        features = features.view(features.size(0), -1)  # flatten to [B, 32]
        out = self.classifier(features)
        return out
