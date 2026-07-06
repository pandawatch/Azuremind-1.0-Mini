"""Utilities for training and loading a tokenizer for the mini-LLM project."""

from __future__ import annotations

import json
import re
from pathlib import Path


_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)


class SimpleTokenizer:
    """A tiny tokenizer that splits words and punctuation for local experiments."""

    def __init__(self, vocab: dict[str, int] | None = None) -> None:
        self.vocab = vocab or {"<unk>": 0}
        self.inv_vocab = {token_id: token for token, token_id in self.vocab.items()}

    def encode(self, text: str) -> list[int]:
        tokens = _TOKEN_PATTERN.findall(text)
        encoded: list[int] = []
        for token in tokens:
            if token in self.vocab:
                encoded.append(self.vocab[token])
            else:
                unknown_chars = [self.vocab.get(char, self.vocab["<unk>"]) for char in token]
                if all(char_id != self.vocab["<unk>"] for char_id in unknown_chars):
                    encoded.extend(unknown_chars)
                else:
                    encoded.append(self.vocab["<unk>"])
        return encoded

    def decode(self, token_ids: list[int]) -> str:
        tokens = [self.inv_vocab.get(token_id, "<unk>") for token_id in token_ids]
        output = ""
        for token in tokens:
            if token == "<unk>":
                if output and not output.endswith(" "):
                    output += " "
                output += "<unk>"
            elif len(token) == 1 and re.match(r"[A-Za-z0-9]", token):
                output += token
            elif re.match(r"^[^\w\s]+$", token):
                output += token
            else:
                if output and not output.endswith(" "):
                    output += " "
                output += token
        return output


def build_vocab_from_text(text: str) -> dict[str, int]:
    """Build a tiny tokenizer vocabulary from text."""
    vocab = {"<unk>": 0}
    for token in _TOKEN_PATTERN.findall(text):
        vocab.setdefault(token, len(vocab))
    return vocab


def train_tokenizer(output_path: Path | str, sample_text: str | None = None, corpus_path: Path | str | None = None) -> Path:
    """Train a tiny tokenizer from a sample string or local corpus file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if corpus_path is not None:
        corpus_path = Path(corpus_path)
        if corpus_path.exists():
            text = corpus_path.read_text(encoding="utf-8")
        else:
            text = sample_text or "hello world from mini llm"
    else:
        text = sample_text or "hello world from mini llm"

    vocab = build_vocab_from_text(text)
    output_path.write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def load_tokenizer(path: Path | str) -> SimpleTokenizer:
    """Load a tokenizer from disk."""
    path = Path(path)
    vocab: dict[str, int] = {"<unk>": 0}
    if path.exists():
        raw = path.read_text(encoding="utf-8")
        try:
            loaded = json.loads(raw)
            if isinstance(loaded, dict):
                vocab = {str(k): int(v) for k, v in loaded.items()}
        except Exception:
            vocab = {"<unk>": 0}
    return SimpleTokenizer(vocab=vocab)
