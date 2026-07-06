"""Command-line entry point for running chat-style generation with the trained model."""

from __future__ import annotations

import argparse
from pathlib import Path

from mini_llm.training.config import ModelConfig, TrainingConfig
from mini_llm.training.trainer import MiniLLMTrainer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate text with the mini-LLM model")
    parser.add_argument("--prompt", type=str, default="Explain the meaning of life.")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/mini_llm_demo.pt")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    model_config = ModelConfig(vocab_size=128, block_size=32, n_layer=1, n_head=2, n_embd=16, n_ff=32, dropout=0.0)
    training_config = TrainingConfig(batch_size=2, learning_rate=1e-3, gradient_clip=1.0, device="cpu")
    trainer = MiniLLMTrainer(model_config=model_config, training_config=training_config)
    checkpoint_path = Path(args.checkpoint)
    if checkpoint_path.exists():
        trainer.load_checkpoint(checkpoint_path)
    prompt_text = f"User: {args.prompt}\nAssistant:"
    response = trainer.generate(
        prompt_text,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
        top_p=args.top_p,
    )
    print("Prompt:", args.prompt)
    print("Assistant:", response)


if __name__ == "__main__":
    main()
