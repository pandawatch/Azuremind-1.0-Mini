"""Sanity tests for the initial repository scaffold."""

from pathlib import Path

from mini_llm.training.config import ModelConfig, TrainingConfig
from mini_llm.tokenizer.train_tokenizer import train_tokenizer
from mini_llm.dataset.download import ensure_data_dirs


def test_model_config_defaults() -> None:
    config = ModelConfig()
    assert config.n_embd == 256
    assert config.head_dim == 32


def test_training_config_paths() -> None:
    config = TrainingConfig()
    assert config.data_dir == Path("data")
    assert config.batch_size == 8


def test_train_tokenizer_creates_file(tmp_path: Path) -> None:
    output_path = tmp_path / "tokenizer.json"
    created = train_tokenizer(output_path)
    assert created.exists()


def test_ensure_data_dirs_creates_folders(tmp_path: Path) -> None:
    raw_dir, processed_dir, cache_dir = ensure_data_dirs(tmp_path)
    assert raw_dir.exists()
    assert processed_dir.exists()
    assert cache_dir.exists()
