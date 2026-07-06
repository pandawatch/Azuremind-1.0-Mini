"""Entry point for the educational mini-LLM project."""

import argparse
from pathlib import Path

from pathlib import Path

from mini_llm.dataset.download import download_openwebtext
from mini_llm.tokenizer.train_tokenizer import train_tokenizer
from mini_llm.training.config import ModelConfig, TrainingConfig
from mini_llm.training.trainer import MiniLLMTrainer


def build_parser() -> argparse.ArgumentParser:
    """Create a small CLI for training and generation."""
    parser = argparse.ArgumentParser(description="Train or run a tiny GPT-style model")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/mini_llm_demo.pt")
    parser.add_argument("--resume", action="store_true", help="Resume from an existing checkpoint")
    return parser


def main() -> None:
    """Run a quick synthetic training pass to verify the end-to-end pipeline."""
    args = build_parser().parse_args()
    model_config = ModelConfig(vocab_size=128, block_size=32, n_layer=1, n_head=2, n_embd=16, n_ff=32, dropout=0.0)
    training_config = TrainingConfig(batch_size=args.batch_size, learning_rate=args.lr, gradient_clip=1.0, device="cpu")
    raw_corpus_path = Path("data/raw/openwebtext_sample.txt")
    download_openwebtext(base_dir="data", subset=5)
    tokenizer_path = Path("tokenizer/tokenizer.json")
    train_tokenizer(tokenizer_path, corpus_path=raw_corpus_path)
    trainer = MiniLLMTrainer(model_config=model_config, training_config=training_config)
    checkpoint_path = Path(args.checkpoint)
    if args.resume and checkpoint_path.exists():
        trainer.load_checkpoint(checkpoint_path)
    if raw_corpus_path.exists():
        sample_text = raw_corpus_path.read_text(encoding="utf-8")
    else:
        sample_text = "the quick brown fox jumps over the lazy dog " * 20
    metrics = trainer.train(sample_text, epochs=args.epochs)
    print(f"Training complete with loss={metrics['loss']:.4f} val_loss={metrics['val_loss']:.4f} perplexity={metrics['perplexity']:.2f}")
    trainer.save_checkpoint(checkpoint_path)
    print(f"Checkpoint saved to {checkpoint_path}")


if __name__ == "__main__":
    main()
