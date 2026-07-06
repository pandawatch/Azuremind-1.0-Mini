"""Simple positional encoding helpers for the mini-LLM model."""

import torch
import torch.nn as nn


class LearnedPositionalEncoding(nn.Module):
    """Learned positional embeddings for sequence positions."""

    def __init__(self, max_len: int, n_embd: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(max_len, n_embd)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return self.embedding(positions)
