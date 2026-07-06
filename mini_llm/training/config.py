"""Configuration objects for the mini-LLM training pipeline."""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ModelConfig:
    """Configuration for the GPT-style decoder-only model."""

    vocab_size: int = 8000
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 256
    n_ff: int = 1024
    dropout: float = 0.1

    @property
    def head_dim(self) -> int:
        """Dimension of each attention head."""
        return self.n_embd // self.n_head


@dataclass
class TrainingConfig:
    """Configuration for dataset and training behavior."""

    data_dir: Path = Path("data")
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    cache_dir: Path = Path("data/cache")
    tokenizer_path: Path = Path("tokenizer/tokenizer.json")
    checkpoint_dir: Path = Path("checkpoints")
    batch_size: int = 8
    learning_rate: float = 3e-4
    max_steps: int = 1000
    eval_interval: int = 100
    save_interval: int = 500
    warmup_steps: int = 100
    weight_decay: float = 0.1
    gradient_clip: float = 1.0
    device: str = "cpu"
    seed: int = 1337
    dataset_subset: int | None = None
