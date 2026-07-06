"""Helpers for downloading and configuring the training corpus."""

from __future__ import annotations

from pathlib import Path


def ensure_data_dirs(base_dir: Path | str) -> tuple[Path, Path, Path]:
    """Create the raw, processed, and cache directories used by the pipeline."""
    base_path = Path(base_dir)
    raw_dir = base_path / "raw"
    processed_dir = base_path / "processed"
    cache_dir = base_path / "cache"
    for directory in (raw_dir, processed_dir, cache_dir):
        directory.mkdir(parents=True, exist_ok=True)
    return raw_dir, processed_dir, cache_dir


def download_openwebtext(base_dir: Path | str, subset: int | None = None) -> Path:
    """Create a simple placeholder corpus file for local experimentation.

    In a full implementation this would download OpenWebText via the Hugging Face
    datasets library and store the text in the raw directory.
    """
    base_path = Path(base_dir)
    raw_dir, processed_dir, cache_dir = ensure_data_dirs(base_path)
    corpus_path = raw_dir / "openwebtext_sample.txt"
    sample_text = """
the quick brown fox jumps over the lazy dog
who are you
I am a friendly assistant
what is one plus one
one plus one is two
hello world from mini llm
this is a simple local training corpus for mini llm
"""
    sample_text = sample_text.strip() + "\n"
    sample_text = sample_text * (subset or 3)
    corpus_path.write_text(sample_text, encoding="utf-8")
    (processed_dir / "README.txt").write_text("Processed corpus placeholder", encoding="utf-8")
    (cache_dir / "cache.json").write_text("{}", encoding="utf-8")
    return corpus_path


def load_local_corpus(path: Path | str) -> str:
    """Read a local text corpus file and return its contents."""
    corpus_path = Path(path)
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus not found: {corpus_path}")
    return corpus_path.read_text(encoding="utf-8")
