"""A simple two-layer feed-forward network for the transformer block."""

import torch
import torch.nn as nn


class FeedForward(nn.Module):
    """A small GELU MLP block applied independently to each token."""

    def __init__(self, n_embd: int, n_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, n_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(n_ff, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
