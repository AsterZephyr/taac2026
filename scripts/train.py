"""
Training script for TAAC 2026 baseline.

Usage:
    python -m scripts.train --data data/sample_data.parquet --epochs 10
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

from src.data.dataset import create_dataloader
from src.model.baseline import BaselineDIN
from src.utils.metrics import compute_auc


def train_epoch(
    model: nn.Module,
    dataloader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Train one epoch. Returns (avg_loss, auc)."""
    model.train()
    total_loss = 0.0
    all_labels = []
    all_preds = []

    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop("labels")

        logits = model(batch)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        all_labels.append(labels.cpu().numpy())
        all_preds.append(torch.sigmoid(logits).detach().cpu().numpy())

    all_labels = np.concatenate(all_labels)
    all_preds = np.concatenate(all_preds)
    avg_loss = total_loss / len(all_labels)
    auc = compute_auc(all_labels, all_preds)
    return avg_loss, auc


@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate one epoch. Returns (avg_loss, auc)."""
    model.eval()
    total_loss = 0.0
    all_labels = []
    all_preds = []

    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop("labels")

        logits = model(batch)
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        all_labels.append(labels.cpu().numpy())
        all_preds.append(torch.sigmoid(logits).cpu().numpy())

    all_labels = np.concatenate(all_labels)
    all_preds = np.concatenate(all_preds)
    avg_loss = total_loss / len(all_labels)
    auc = compute_auc(all_labels, all_preds)
    return avg_loss, auc


def main():
    parser = argparse.ArgumentParser(description="TAAC 2026 Baseline Training")
    parser.add_argument("--data", type=str, required=True, help="Path to parquet file")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--embed-dim", type=int, default=16)
    parser.add_argument("--max-action-len", type=int, default=128)
    parser.add_argument("--max-content-len", type=int, default=64)
    parser.add_argument("--max-item-len", type=int, default=64)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--eval-ratio", type=float, default=0.2)
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Device: {device}")

    # Load data
    print(f"Loading data from {args.data}...")
    full_loader = create_dataloader(
        args.data,
        batch_size=args.batch_size,
        max_action_len=args.max_action_len,
        max_content_len=args.max_content_len,
        max_item_len=args.max_item_len,
        shuffle=False,
    )

    # Simple train/eval split (by index, not time-based -- demo only)
    dataset = full_loader.dataset
    n = len(dataset)
    n_eval = int(n * args.eval_ratio)
    n_train = n - n_eval
    train_dataset, eval_dataset = torch.utils.data.random_split(
        dataset, [n_train, n_eval], generator=torch.Generator().manual_seed(42)
    )

    from src.data.dataset import collate_fn

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn
    )
    eval_loader = torch.utils.data.DataLoader(
        eval_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn
    )

    print(f"Train: {len(train_dataset)}, Eval: {len(eval_dataset)}")

    # Model
    model = BaselineDIN(embed_dim=args.embed_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,}")

    optimizer = Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()

    # Training loop
    print(f"\n{'Epoch':>5} {'Train Loss':>12} {'Train AUC':>12} {'Eval Loss':>12} {'Eval AUC':>12} {'Time':>8}")
    print("-" * 65)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_auc = train_epoch(model, train_loader, optimizer, criterion, device)
        eval_loss, eval_auc = eval_epoch(model, eval_loader, criterion, device)
        elapsed = time.time() - t0

        print(
            f"{epoch:>5} {train_loss:>12.4f} {train_auc:>12.4f} "
            f"{eval_loss:>12.4f} {eval_auc:>12.4f} {elapsed:>7.1f}s"
        )

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
