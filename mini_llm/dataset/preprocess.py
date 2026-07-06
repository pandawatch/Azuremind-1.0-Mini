"""Simple preprocessing helpers for creating a token corpus from text."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from ..tokenizer.train_tokenizer import SimpleTokenizer


def build_token_corpus(text: str, vocab_size: int = 8000, tokenizer: SimpleTokenizer | None = None) -> torch.Tensor:
    """Create a token sequence from text for local training."""
    if tokenizer is not None:
        token_ids = tokenizer.encode(text)
    else:
        token_ids = [ord(char) % vocab_size for char in text]
    return torch.tensor(token_ids, dtype=torch.long)


def cache_tokenized_corpus(tokens: torch.Tensor, cache_path: Path | str) -> Path:
    """Persist a tokenized corpus to disk for reuse across runs."""
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tokens, cache_path)
    return cache_path


def load_cached_corpus(cache_path: Path | str) -> torch.Tensor:
    """Load a cached tokenized corpus from disk."""
    return torch.load(cache_path, map_location="cpu")
