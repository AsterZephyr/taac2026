"""Training utilities: scheduler, early stopping, checkpointing."""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, asdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


# ---------------------------------------------------------------------------
# Cosine scheduler with linear warmup
# ---------------------------------------------------------------------------

def cosine_with_warmup(
    optimizer: Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.01,
) -> LambdaLR:
    """
    Cosine annealing with linear warmup.

    Args:
        warmup_steps: number of warmup steps (linear ramp from 0 to base_lr)
        total_steps: total training steps (epochs * steps_per_epoch)
        min_lr_ratio: minimum LR as fraction of base LR (default 1%)
    """
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------

@dataclass
class EarlyStopState:
    best_score: float = -float("inf")
    best_epoch: int = 0
    wait: int = 0

    def step(self, score: float, epoch: int, patience: int) -> bool:
        """
        Returns True if training should stop.

        Args:
            score: metric to maximize (e.g. eval AUC)
            epoch: current epoch (1-based)
            patience: how many epochs to wait without improvement
        """
        if score > self.best_score:
            self.best_score = score
            self.best_epoch = epoch
            self.wait = 0
            return False
        self.wait += 1
        return self.wait >= patience


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LambdaLR | None,
    epoch: int,
    best_eval_auc: float,
    args_dict: dict | None = None,
) -> None:
    """Save model + optimizer + scheduler + metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": epoch,
        "best_eval_auc": best_eval_auc,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    if scheduler is not None:
        state["scheduler_state_dict"] = scheduler.state_dict()
    if args_dict is not None:
        state["args"] = args_dict
    torch.save(state, path)


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    scheduler: LambdaLR | None = None,
) -> dict:
    """
    Load checkpoint. Returns metadata dict with keys: epoch, best_eval_auc, args.
    Model/optimizer/scheduler are loaded in-place.
    """
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in state:
        optimizer.load_state_dict(state["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in state:
        scheduler.load_state_dict(state["scheduler_state_dict"])
    return {
        "epoch": state.get("epoch", 0),
        "best_eval_auc": state.get("best_eval_auc", 0.0),
        "args": state.get("args"),
    }
