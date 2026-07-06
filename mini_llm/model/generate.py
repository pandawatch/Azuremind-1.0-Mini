"""Basic autoregressive text generation helpers for the mini-LLM model."""

from __future__ import annotations

import torch


def decode_token_ids(token_ids: list[int]) -> str:
    """Convert a list of token IDs into readable text using the current character-based vocabulary."""
    chars: list[str] = []
    for token_id in token_ids:
        if 0 <= token_id <= 127:
            chars.append(chr(token_id))
        else:
            chars.append(str(token_id))
    return "".join(chars)


def generate_text(
    model: torch.nn.Module,
    start_tokens: list[int],
    max_new_tokens: int,
    vocab_size: int,
    device: str = "cpu",
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    forbidden_tokens: list[int] | None = None,
) -> list[int]:
    """Generate tokens from a prompt using greedy decoding or sampling."""
    model.eval()
    tokens = torch.tensor(start_tokens, dtype=torch.long, device=device).unsqueeze(0)
    block_size = None
    if hasattr(model, "config") and hasattr(model.config, "block_size"):
        block_size = model.config.block_size

    with torch.no_grad():
        for _ in range(max_new_tokens):
            if block_size is not None and tokens.size(1) > block_size:
                context = tokens[:, -block_size:]
            else:
                context = tokens

            if hasattr(model, "token_embedding") or hasattr(model, "embedding"):
                model_input = context
            else:
                model_input = context
                for module in model.modules():
                    if isinstance(module, torch.nn.Linear):
                        input_dim = module.in_features
                        one_hot = torch.zeros(context.shape[0], context.shape[1], input_dim, device=device, dtype=torch.float32)
                        indices = torch.clamp(context, 0, input_dim - 1)
                        one_hot.scatter_(-1, indices.unsqueeze(-1), 1.0)
                        model_input = one_hot
                        break
                else:
                    model_input = context.float()

            logits = model(model_input)
            next_logits = logits[:, -1, :] if logits.dim() == 3 else logits[:, -1]
            if temperature != 1.0:
                next_logits = next_logits / temperature
            probs = torch.softmax(next_logits, dim=-1)
            # mask out any forbidden tokens (e.g. <unk>=0) to avoid degenerate
            # outputs where the model repeatedly emits the same unknown token.
            if forbidden_tokens is not None and len(forbidden_tokens) > 0:
                mask = torch.ones_like(probs)
                for t in forbidden_tokens:
                    if 0 <= t < probs.size(-1):
                        mask[:, t] = 0.0
                probs = probs * mask
                # renormalize, but if everything is zero, revert to uniform
                s = probs.sum(dim=-1, keepdim=True)
                zero_mask = s == 0
                if zero_mask.any():
                    probs = probs + zero_mask.to(probs.dtype) * (1.0 / probs.size(-1))
                    s = probs.sum(dim=-1, keepdim=True)
                probs = probs / s
            if top_k is not None and top_k > 0:
                top_k_val = min(top_k, probs.size(-1))
                top_probs, top_indices = torch.topk(probs, top_k_val)
                probs = torch.zeros_like(probs)
                probs.scatter_(1, top_indices, top_probs)
            if top_p is not None and top_p < 1.0:
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cumulative = torch.cumsum(sorted_probs, dim=-1)
                sorted_keep = cumulative <= top_p
                sorted_keep[..., 0] = True
                keep = torch.zeros_like(probs).scatter_(1, sorted_indices, sorted_keep.to(probs.dtype))
                probs = probs * keep
                probs = probs / probs.sum(dim=-1, keepdim=True)
            next_token = torch.multinomial(probs, 1).squeeze(-1)
            tokens = torch.cat([tokens, next_token.unsqueeze(1)], dim=1)
    return tokens.squeeze(0).tolist()
