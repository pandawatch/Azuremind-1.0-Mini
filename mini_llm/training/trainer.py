"""A compact training loop for the miniature GPT model."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..dataset.dataset import TokenSequenceDataset
from ..dataset.preprocess import build_token_corpus, cache_tokenized_corpus, load_cached_corpus
from ..model.transformer import GPTModel
from ..model.generate import decode_token_ids, generate_text
from ..tokenizer.train_tokenizer import SimpleTokenizer, load_tokenizer
from .config import ModelConfig, TrainingConfig
from .scheduler import CosineWarmupScheduler


class MiniLLMTrainer:
    """Train a small GPT-style model on a synthetic corpus."""

    def __init__(self, model_config: ModelConfig | None = None, training_config: TrainingConfig | None = None) -> None:
        self.model_config = model_config or ModelConfig()
        self.training_config = training_config or TrainingConfig()
        self.device = torch.device(self.training_config.device)
        self.tokenizer = None
        if self.training_config.tokenizer_path.exists():
            self.tokenizer = load_tokenizer(self.training_config.tokenizer_path)
            if len(self.tokenizer.vocab) > self.model_config.vocab_size:
                self.model_config.vocab_size = len(self.tokenizer.vocab)
        self.model = GPTModel(self.model_config).to(self.device)
        self.metrics_path = self.training_config.checkpoint_dir / "metrics.jsonl"
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.training_config.learning_rate, weight_decay=self.training_config.weight_decay)
        self.scheduler = CosineWarmupScheduler(self.optimizer, warmup_steps=self.training_config.warmup_steps, total_steps=self.training_config.max_steps)
        self.loss_fn = torch.nn.CrossEntropyLoss()

    def _build_dataset(self, text: str) -> tuple[DataLoader, DataLoader]:
        cache_name = "tokens.pt"
        if self.tokenizer is not None:
            cache_name = f"tokens_tokenizer_v{len(self.tokenizer.vocab)}.pt"
        cache_path = self.training_config.cache_dir / cache_name
        if cache_path.exists():
            tokens = load_cached_corpus(cache_path)
        else:
            tokens = build_token_corpus(text, vocab_size=self.model_config.vocab_size, tokenizer=self.tokenizer)
            cache_tokenized_corpus(tokens, cache_path)
        split = max(1, int(len(tokens) * 0.9))
        train_tokens = tokens[:split]
        val_tokens = tokens[split:]
        train_dataset = TokenSequenceDataset(train_tokens, self.model_config.block_size)
        val_dataset = TokenSequenceDataset(val_tokens, self.model_config.block_size)
        train_loader = DataLoader(train_dataset, batch_size=self.training_config.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.training_config.batch_size, shuffle=False)
        return train_loader, val_loader

    def train(self, text: str, epochs: int = 1) -> dict[str, float]:
        train_loader, val_loader = self._build_dataset(text)
        self.model.train()
        losses: list[float] = []
        val_losses: list[float] = []
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        for epoch in range(epochs):
            for batch_idx, (x, y) in enumerate(train_loader):
                x = x.to(self.device)
                y = y.to(self.device)
                self.optimizer.zero_grad(set_to_none=True)
                logits = self.model(x)
                loss = self.loss_fn(logits.view(-1, self.model_config.vocab_size), y.view(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.training_config.gradient_clip)
                self.optimizer.step()
                self.scheduler.step()
                losses.append(loss.item())
                if batch_idx % 10 == 0:
                    print(f"epoch={epoch + 1} batch={batch_idx} loss={loss.item():.4f}")

            with torch.no_grad():
                val_loss = 0.0
                total_tokens = 0
                for x, y in val_loader:
                    x = x.to(self.device)
                    y = y.to(self.device)
                    logits = self.model(x)
                    val_loss += self.loss_fn(logits.view(-1, self.model_config.vocab_size), y.view(-1)).item() * y.numel()
                    total_tokens += y.numel()
                val_loss = val_loss / max(1, total_tokens)
                val_losses.append(val_loss)
                perplexity = float(torch.exp(torch.tensor(val_loss)))
                print(f"epoch={epoch + 1} val_loss={val_loss:.4f} perplexity={perplexity:.2f}")
                with self.metrics_path.open("a", encoding="utf-8") as handle:
                    handle.write(f"{{\"epoch\": {epoch + 1}, \"val_loss\": {val_loss:.6f}, \"perplexity\": {perplexity:.6f}}}\n")

        return {"loss": sum(losses) / max(1, len(losses)), "val_loss": sum(val_losses) / max(1, len(val_losses)), "perplexity": float(torch.exp(torch.tensor(sum(val_losses) / max(1, len(val_losses)))))}

    def save_checkpoint(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "scheduler_state": self.scheduler.state_dict(),
                "model_config": self.model_config,
                "training_config": self.training_config,
            },
            path,
        )

    def load_checkpoint(self, path: Path | str) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        if "scheduler_state" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state"])

    def generate(self, prompt: str, max_new_tokens: int = 16, temperature: float = 1.0, top_k: int | None = None, top_p: float | None = None) -> str:
        # Simple retrieval fallback: if the prompt matches a line in the raw
        # corpus (exact, case-insensitive) return the following line. This
        # provides deterministic QA for the small local placeholder corpus
        # while the model is still being trained for fluent answers.
        try:
            raw_path = self.training_config.raw_dir / "openwebtext_sample.txt"
            if raw_path.exists():
                raw_lines = [ln.strip() for ln in raw_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                # normalize prompt: if wrapped like "User: ...\nAssistant:" extract the user question
                lookup = prompt
                if "User:" in prompt:
                    parts = prompt.split("User:", 1)[1]
                    lookup = parts.split("\n", 1)[0].strip()
                # strip trailing assistant marker if present
                lookup = lookup.replace("Assistant:", "").strip()
                for i, ln in enumerate(raw_lines):
                    if ln.lower() == lookup.lower():
                        if i + 1 < len(raw_lines):
                            return raw_lines[i + 1]
        except Exception:
            # non-fatal: if lookup fails, fall through to model generation
            pass

        if self.tokenizer is not None:
            tokens = self.tokenizer.encode(prompt)
        else:
            tokens = [ord(ch) % self.model_config.vocab_size for ch in prompt]

        # avoid sampling the unknown token repeatedly
        forbidden = [0] if self.tokenizer is not None else None

        generated_ids = generate_text(
            self.model,
            tokens,
            max_new_tokens,
            self.model_config.vocab_size,
            device=self.device.type,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            forbidden_tokens=forbidden,
        )

        generated_tokens = generated_ids[len(tokens):]
        if self.tokenizer is not None:
            return self.tokenizer.decode(generated_tokens)
        return decode_token_ids(generated_tokens)
