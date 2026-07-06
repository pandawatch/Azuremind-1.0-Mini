"""Tests for the initial manually implemented transformer components."""

import torch

from mini_llm.model.attention import CausalSelfAttention
from mini_llm.model.feedforward import FeedForward
from mini_llm.model.layernorm import LayerNorm
from mini_llm.model.transformer import GPTModel
from mini_llm.training.config import ModelConfig


def test_layernorm_normalizes_last_dimension() -> None:
    x = torch.tensor([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]])
    layer_norm = LayerNorm(dim=3)
    out = layer_norm(x)
    assert out.shape == x.shape
    assert torch.allclose(out.mean(dim=-1), torch.zeros(2), atol=1e-6)


def test_causal_self_attention_returns_expected_shape() -> None:
    x = torch.randn(2, 4, 8)
    attention = CausalSelfAttention(n_embd=8, n_head=2, dropout=0.0)
    out = attention(x)
    assert out.shape == x.shape


def test_feedforward_preserves_batch_and_sequence_dims() -> None:
    x = torch.randn(2, 5, 8)
    ffn = FeedForward(n_embd=8, n_ff=16, dropout=0.0)
    out = ffn(x)
    assert out.shape == x.shape


def test_gpt_model_forward_returns_logits() -> None:
    config = ModelConfig(vocab_size=32, block_size=16, n_layer=1, n_head=2, n_embd=8, n_ff=16, dropout=0.0)
    model = GPTModel(config)
    tokens = torch.randint(0, config.vocab_size, (2, 12))
    logits = model(tokens)
    assert logits.shape == (2, 12, config.vocab_size)
