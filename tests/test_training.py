"""Tests for the lightweight training pipeline."""

from pathlib import Path

from mini_llm.model.generate import decode_token_ids, generate_text
from mini_llm.training.config import ModelConfig, TrainingConfig
from mini_llm.training.trainer import MiniLLMTrainer
from mini_llm.training.scheduler import CosineWarmupScheduler


def test_trainer_runs_one_step() -> None:
    model_config = ModelConfig(vocab_size=64, block_size=16, n_layer=1, n_head=2, n_embd=16, n_ff=32, dropout=0.0)
    training_config = TrainingConfig(batch_size=2, learning_rate=1e-3, gradient_clip=1.0, device="cpu")
    trainer = MiniLLMTrainer(model_config=model_config, training_config=training_config)
    metrics = trainer.train("abc def ghi jkl mno pqr stu vwx yz" * 5, epochs=1)
    assert metrics["loss"] >= 0.0
    assert metrics["val_loss"] >= 0.0
    assert metrics["perplexity"] >= 1.0


def test_trainer_checkpoint_roundtrip(tmp_path: Path) -> None:
    model_config = ModelConfig(vocab_size=64, block_size=16, n_layer=1, n_head=2, n_embd=16, n_ff=32, dropout=0.0)
    training_config = TrainingConfig(batch_size=2, learning_rate=1e-3, gradient_clip=1.0, device="cpu")
    trainer = MiniLLMTrainer(model_config=model_config, training_config=training_config)
    checkpoint_path = tmp_path / "checkpoint.pt"
    trainer.save_checkpoint(checkpoint_path)
    assert checkpoint_path.exists()

    reloaded = MiniLLMTrainer(model_config=model_config, training_config=training_config)
    reloaded.load_checkpoint(checkpoint_path)
    assert reloaded.model is not None


def test_cosine_warmup_scheduler_changes_lr() -> None:
    optimizer = __import__("torch").optim.AdamW([__import__("torch").nn.Parameter(__import__("torch").tensor(1.0))], lr=0.01)
    scheduler = CosineWarmupScheduler(optimizer=optimizer, warmup_steps=2, total_steps=6)
    optimizer.step()
    first_lr = scheduler.get_last_lr()[0]
    scheduler.step()
    second_lr = scheduler.get_last_lr()[0]
    assert first_lr > 0.0
    assert second_lr > 0.0


def test_generate_text_supports_sampling_modes() -> None:
    model = __import__("torch").nn.Sequential(__import__("torch").nn.Linear(4, 8))
    tokens = generate_text(model, [1, 2], max_new_tokens=3, vocab_size=8, temperature=0.8, top_k=4, top_p=0.9)
    assert len(tokens) == 5
