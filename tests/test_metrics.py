"""Tests for the metrics summary helper."""

from pathlib import Path

from mini_llm.training.metrics import summarize_metrics


def test_summarize_metrics_reads_jsonl(tmp_path: Path) -> None:
    metrics_path = tmp_path / "metrics.jsonl"
    metrics_path.write_text('{"epoch": 1, "val_loss": 3.2, "perplexity": 10.0}\n', encoding="utf-8")
    summary = summarize_metrics(metrics_path)
    assert summary["rows"] == 1
    assert summary["best_epoch"] == 1
    assert summary["best_val_loss"] == 3.2
