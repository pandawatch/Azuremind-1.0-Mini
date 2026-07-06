"""A simple token dataset for next-token prediction training."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset


class TokenSequenceDataset(Dataset):
    """Create sliding-window next-token prediction samples from token ids."""

    def __init__(self, tokens: torch.Tensor, block_size: int) -> None:
        self.tokens = tokens.long()
        self.block_size = block_size

    def __len__(self) -> int:
        return max(1, len(self.tokens) - self.block_size)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = index
        end = start + self.block_size
        chunk = self.tokens[start:end]
        if len(chunk) < self.block_size:
            padding = torch.zeros(self.block_size - len(chunk), dtype=torch.long)
            chunk = torch.cat([chunk, padding])
        x = chunk[:-1]
        y = chunk[1:]
        return x, y
