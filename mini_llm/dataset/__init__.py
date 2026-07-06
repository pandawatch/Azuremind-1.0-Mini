"""Dataset pipeline package for loading and preprocessing text data."""

from .dataset import TokenSequenceDataset
from .download import download_openwebtext, ensure_data_dirs, load_local_corpus
from .preprocess import build_token_corpus, cache_tokenized_corpus, load_cached_corpus

__all__ = [
    "TokenSequenceDataset",
    "download_openwebtext",
    "ensure_data_dirs",
    "load_local_corpus",
    "build_token_corpus",
    "cache_tokenized_corpus",
    "load_cached_corpus",
]
