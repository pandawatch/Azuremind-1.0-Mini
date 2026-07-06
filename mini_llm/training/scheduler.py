"""Learning-rate schedulers for the mini-LLM training loop."""

from __future__ import annotations

import math

import torch


class CosineWarmupScheduler(torch.optim.lr_scheduler.LambdaLR):
    """Combine warmup and cosine decay for stable training."""

    def __init__(self, optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int) -> None:
        self.warmup_steps = warmup_steps
        self.total_steps = max(1, total_steps)

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return (step + 1) / max(1, warmup_steps)
            progress = (step - warmup_steps) / max(1, self.total_steps - warmup_steps)
            progress = min(1.0, max(0.0, progress))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        super().__init__(optimizer, lr_lambda=lr_lambda)
