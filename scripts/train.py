"""
Training script for TAAC 2026.

Usage:
    # Baseline DIN
    python -m scripts.train --data data/sample_data.parquet --model din

    # OneTrans
    python -m scripts.train --data data/sample_data.parquet --model onetrans

    # OneTrans without mixed param or pyramid (ablation)
    python -m scripts.train --data data/sample_data.parquet --model onetrans --no-mixed-param --no-pyramid
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW

from src.data.dataset import create_dataloader, collate_fn
from src.utils.metrics import compute_auc


def build_model(args) -> nn.Module:
    if args.model == "din":
        from src.model.baseline import BaselineDIN
        return BaselineDIN(
            embed_dim=args.embed_dim,
            seq_event_dim=args.hidden_dim,
        )
    elif args.model == "onetrans":
        from src.model.config import OneTransConfig
        from src.model.onetrans import OneTrans
        config = OneTransConfig(
            sparse_embed_dim=args.embed_dim,
            hidden_dim=args.hidden_dim,
            num_ns_tokens=args.num_ns_tokens,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            ffn_mult=args.ffn_mult,
            dropout=args.dropout,
            mixed_param=not args.no_mixed_param,
            pyramid=not args.no_pyramid,
            pyramid_min_seq_queries=args.pyramid_min_queries,
            max_action_len=args.max_action_len,
            max_content_len=args.max_content_len,
            max_item_len=args.max_item_len,
            seq_strategy=args.seq_strategy,
        )
        return OneTrans(config)
    else:
        raise ValueError(f"Unknown model: {args.model}")


def train_epoch(
    model: nn.Module,
    dataloader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: float = 1.0,
) -> tuple[float, float]:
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
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        all_labels.append(labels.cpu().numpy())
        all_preds.append(torch.sigmoid(logits).detach().cpu().numpy())

    all_labels = np.concatenate(all_labels)
    all_preds = np.concatenate(all_preds)
    return total_loss / len(all_labels), compute_auc(all_labels, all_preds)


@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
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
    return total_loss / len(all_labels), compute_auc(all_labels, all_preds)


def main():
    parser = argparse.ArgumentParser(description="TAAC 2026 Training")
    # Data
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--max-action-len", type=int, default=128)
    parser.add_argument("--max-content-len", type=int, default=64)
    parser.add_argument("--max-item-len", type=int, default=64)
    parser.add_argument("--eval-ratio", type=float, default=0.2)
    # Model selection
    parser.add_argument("--model", type=str, default="onetrans", choices=["din", "onetrans"])
    # Shared params
    parser.add_argument("--embed-dim", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=128)
    # OneTrans specific
    parser.add_argument("--num-ns-tokens", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--ffn-mult", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--no-mixed-param", action="store_true")
    parser.add_argument("--no-pyramid", action="store_true")
    parser.add_argument("--pyramid-min-queries", type=int, default=16)
    parser.add_argument("--seq-strategy", type=str, default="merge", choices=["merge", "independent"])
    # Training
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Model: {args.model} | Device: {device}")

    # Data
    print(f"Loading {args.data}...")
    dataset_full = create_dataloader(
        args.data,
        batch_size=args.batch_size,
        max_action_len=args.max_action_len,
        max_content_len=args.max_content_len,
        max_item_len=args.max_item_len,
        shuffle=False,
    ).dataset

    n = len(dataset_full)
    n_eval = int(n * args.eval_ratio)
    train_ds, eval_ds = torch.utils.data.random_split(
        dataset_full, [n - n_eval, n_eval],
        generator=torch.Generator().manual_seed(42),
    )
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn,
    )
    eval_loader = torch.utils.data.DataLoader(
        eval_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn,
    )
    print(f"Train: {len(train_ds)}, Eval: {len(eval_ds)}")

    # Model
    model = build_model(args).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Params: {n_params:,}")

    if args.model == "onetrans":
        print(f"  hidden_dim={args.hidden_dim}, layers={args.num_layers}, heads={args.num_heads}")
        print(f"  ns_tokens={args.num_ns_tokens}, mixed_param={not args.no_mixed_param}, pyramid={not args.no_pyramid}")

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    # Train
    print(f"\n{'Epoch':>5} {'TrLoss':>8} {'TrAUC':>8} {'EvLoss':>8} {'EvAUC':>8} {'Time':>7}")
    print("-" * 50)

    best_eval_auc = 0.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_auc = train_epoch(model, train_loader, optimizer, criterion, device, args.grad_clip)
        ev_loss, ev_auc = eval_epoch(model, eval_loader, criterion, device)
        elapsed = time.time() - t0

        marker = " *" if ev_auc > best_eval_auc else ""
        best_eval_auc = max(best_eval_auc, ev_auc)

        print(
            f"{epoch:>5} {tr_loss:>8.4f} {tr_auc:>8.4f} "
            f"{ev_loss:>8.4f} {ev_auc:>8.4f} {elapsed:>6.1f}s{marker}"
        )

    print(f"\nBest eval AUC: {best_eval_auc:.4f}")


if __name__ == "__main__":
    main()
