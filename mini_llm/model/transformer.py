"""A compact GPT-style decoder-only Transformer implementation."""

import torch
import torch.nn as nn

from .attention import CausalSelfAttention
from .feedforward import FeedForward
from .layernorm import LayerNorm
from ..training.config import ModelConfig


class TransformerBlock(nn.Module):
    """A single transformer block with self-attention and feed-forward sublayers."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.ln1 = LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config.n_embd, config.n_head, config.dropout)
        self.ln2 = LayerNorm(config.n_embd)
        self.mlp = FeedForward(config.n_embd, config.n_ff, config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPTModel(nn.Module):
    """A minimal GPT-style model with token and positional embeddings."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.ln_f = LayerNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, config.vocab_size)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = tokens.shape
        positions = torch.arange(seq_len, device=tokens.device).unsqueeze(0).expand(batch_size, -1)
        x = self.token_embedding(tokens) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.head(x)

    def count_parameters(self) -> int:
        """Return the number of trainable parameters in the model."""
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
