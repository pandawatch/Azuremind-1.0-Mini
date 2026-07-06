"""Tests for tokenizer and corpus download helpers."""

from pathlib import Path

from mini_llm.dataset.download import download_openwebtext, ensure_data_dirs
from mini_llm.tokenizer.train_tokenizer import load_tokenizer, train_tokenizer


def test_tokenizer_round_trip(tmp_path: Path) -> None:
    tokenizer_path = tmp_path / "tokenizer.json"
    created_path = train_tokenizer(tokenizer_path, sample_text="hello world from mini llm")
    tokenizer = load_tokenizer(created_path)
    text = "hello world"
    ids = tokenizer.encode(text)
    assert ids
    assert tokenizer.decode(ids) == text


def test_download_openwebtext_creates_corpus(tmp_path: Path) -> None:
    raw_dir, processed_dir, cache_dir = ensure_data_dirs(tmp_path)
    corpus_path = download_openwebtext(base_dir=tmp_path, subset=3)
    assert corpus_path.exists()
    assert corpus_path.read_text(encoding="utf-8")
    assert raw_dir.exists()
    assert processed_dir.exists()
    assert cache_dir.exists()
