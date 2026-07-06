# Azuremind 1.0 Mini

Azuremind 1.0 Mini is an educational GPT-style decoder-only language model implemented from scratch in PyTorch.

## What is implemented

- Manual token embeddings
- Learned positional embeddings
- Manual layer normalization
- Manual multi-head causal self-attention
- Manual feed-forward network
- A compact transformer block and GPT model
- A lightweight training loop with checkpointing and resume support
- Simple text generation helpers
- Configurable CLI training entry points

## Architecture summary

```text
Tokens -> Embeddings + Positional Embeddings
         -> Transformer Block x N
         -> LayerNorm
         -> Output Projection -> next-token logits
```

## Parameter estimate

The default configuration uses:

- vocabulary size: 8000
- embedding dimension: 256
- layers: 6
- attention heads: 8
- feed-forward hidden size: 1024

This yields a model size near the intended educational target when used with the full configuration.

## Quick start

```bash
.venv/bin/python main.py --epochs 1 --batch-size 2
```

## Resume training

```bash
.venv/bin/python main.py --epochs 2 --resume --checkpoint checkpoints/mini_llm_demo.pt
```

## Project layout

```text
mini_llm/
  dataset/      # Corpus download, preprocessing, and token datasets
  model/        # Attention, feed-forward, transformer, and generation
  tokenizer/    # Simple vocabulary-based tokenizer utilities
  training/     # Config, training loop, scheduler, and metrics helpers
```

## Architecture overview

```text
input tokens
  -> token embedding
  -> positional embedding
  -> transformer blocks (attention + MLP)
  -> final layer norm
  -> output projection to next-token logits
```

## Testing

```bash
.venv/bin/python -m pytest -q
```
