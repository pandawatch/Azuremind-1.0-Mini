"""Compatibility wrapper exposing the token-embedding layer used by the model."""

import torch
import torch.nn as nn


class EmbeddingLayer(nn.Module):
    """Thin wrapper around nn.Embedding for the educational model stack."""

    def __init__(self, vocab_size: int, n_embd: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, n_embd)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.embedding(tokens)
