"""A lightweight training script for the mini-LLM package."""

from pathlib import Path

from .config import ModelConfig, TrainingConfig
from .trainer import MiniLLMTrainer


def main() -> None:
    model_config = ModelConfig(vocab_size=128, block_size=32, n_layer=1, n_head=2, n_embd=16, n_ff=32, dropout=0.0)
    training_config = TrainingConfig(batch_size=2, learning_rate=1e-3, gradient_clip=1.0, device="cpu")
    trainer = MiniLLMTrainer(model_config=model_config, training_config=training_config)
    text = "the quick brown fox jumps over the lazy dog " * 20
    metrics = trainer.train(text, epochs=1)
    print(metrics)
    checkpoint_path = Path("checkpoints/mini_llm_demo.pt")
    trainer.save_checkpoint(checkpoint_path)


if __name__ == "__main__":
    main()
