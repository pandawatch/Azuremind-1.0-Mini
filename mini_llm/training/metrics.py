"""Helpers for summarizing training metrics from the JSONL log."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def summarize_metrics(metrics_path: Path | str) -> dict[str, Any]:
    """Read a metrics JSONL file and return a short summary."""
    metrics_path = Path(metrics_path)
    if not metrics_path.exists():
        return {"rows": 0, "best_val_loss": None}

    rows = []
    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))

    if not rows:
        return {"rows": 0, "best_val_loss": None}

    best_row = min(rows, key=lambda row: row.get("val_loss", float("inf")))
    return {"rows": len(rows), "best_val_loss": best_row.get("val_loss"), "best_epoch": best_row.get("epoch")}
