"""
Training script for TAAC 2026.

Usage:
    # Baseline DIN
    python -m scripts.train --data data/sample_data.parquet --model din

    # OneTrans
    python -m scripts.train --data data/sample_data.parquet --model onetrans

    # OneTrans ablation
    python -m scripts.train --data data/sample_data.parquet --model onetrans --no-mixed-param --no-pyramid

    # Resume from checkpoint
    python -m scripts.train --data data/sample_data.parquet --model onetrans --resume runs/onetrans_20260330_120000/best.pt
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW

from src.data.dataset import create_dataloader, collate_fn
from src.utils.metrics import compute_auc
from src.utils.training import (
    cosine_with_warmup,
    EarlyStopState,
    save_checkpoint,
    load_checkpoint,
)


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
            pos_encoding=args.pos_encoding,
            backbone=args.backbone,
            block_ensemble=args.block_ensemble,
            mask_mode=args.mask_mode,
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
    scheduler=None,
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
        if scheduler is not None:
            scheduler.step()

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


def make_run_dir(args) -> Path:
    """Create a timestamped run directory under runs/."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{args.model}_{ts}"
    run_dir = Path("runs") / name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def setup_tensorboard(run_dir: Path):
    """Try to create a TensorBoard SummaryWriter. Returns None if unavailable."""
    try:
        from torch.utils.tensorboard import SummaryWriter
        return SummaryWriter(log_dir=str(run_dir))
    except ImportError:
        print("Warning: tensorboard not installed, skipping experiment tracking")
        return None


def log_epoch(writer, epoch: int, tr_loss: float, tr_auc: float, ev_loss: float, ev_auc: float, lr: float):
    """Log epoch metrics to TensorBoard."""
    if writer is None:
        return
    writer.add_scalars("loss", {"train": tr_loss, "eval": ev_loss}, epoch)
    writer.add_scalars("auc", {"train": tr_auc, "eval": ev_auc}, epoch)
    writer.add_scalar("lr", lr, epoch)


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
    parser.add_argument("--pos-encoding", type=str, default="rope", choices=["rope", "learnable", "none"])
    parser.add_argument("--backbone", type=str, default="onetrans", choices=["onetrans", "hyformer"])
    # Block ensemble & mask mode (from OneTrans_Pytorch)
    parser.add_argument("--block-ensemble", type=int, default=1, help="parallel blocks per layer (1=off)")
    parser.add_argument("--mask-mode", type=str, default="causal4",
                        choices=["causal4", "bimask", "full"],
                        help="attention mask mode: causal4(default), bimask(S sees NS), full(ablation)")
    # Training
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cpu")
    # Scheduler
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--min-lr-ratio", type=float, default=0.01)
    parser.add_argument("--no-scheduler", action="store_true")
    # Early stopping
    parser.add_argument("--patience", type=int, default=5, help="0 to disable early stopping")
    # Checkpoint
    parser.add_argument("--resume", type=str, default=None, help="path to checkpoint to resume from")
    parser.add_argument("--no-save", action="store_true", help="disable checkpoint saving")
    # Tracking
    parser.add_argument("--no-tensorboard", action="store_true")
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
        print(f"  backbone={args.backbone}, pos_encoding={args.pos_encoding}")
        print(f"  mask_mode={args.mask_mode}, block_ensemble={args.block_ensemble}")

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    # Scheduler
    scheduler = None
    if not args.no_scheduler:
        steps_per_epoch = len(train_loader)
        total_steps = args.epochs * steps_per_epoch
        warmup_steps = args.warmup_epochs * steps_per_epoch
        scheduler = cosine_with_warmup(optimizer, warmup_steps, total_steps, args.min_lr_ratio)
        print(f"Scheduler: cosine_warmup (warmup={warmup_steps} steps, total={total_steps} steps)")

    # Run directory + TensorBoard
    run_dir = make_run_dir(args)
    print(f"Run dir: {run_dir}")

    # Save args
    args_dict = vars(args)
    (run_dir / "args.json").write_text(json.dumps(args_dict, indent=2))

    writer = None
    if not args.no_tensorboard:
        writer = setup_tensorboard(run_dir)

    # Log hyperparams to TensorBoard
    if writer is not None:
        writer.add_text("args", json.dumps(args_dict, indent=2))

    # Resume
    start_epoch = 1
    best_eval_auc = 0.0
    if args.resume:
        meta = load_checkpoint(args.resume, model, optimizer, scheduler)
        start_epoch = meta["epoch"] + 1
        best_eval_auc = meta["best_eval_auc"]
        print(f"Resumed from epoch {meta['epoch']}, best_eval_auc={best_eval_auc:.4f}")

    # Early stopping
    early_stop = EarlyStopState(best_score=best_eval_auc, best_epoch=max(start_epoch - 1, 0))

    # Train
    print(f"\n{'Epoch':>5} {'TrLoss':>8} {'TrAUC':>8} {'EvLoss':>8} {'EvAUC':>8} {'LR':>10} {'Time':>7}")
    print("-" * 62)

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_auc = train_epoch(
            model, train_loader, optimizer, criterion, device, scheduler, args.grad_clip
        )
        ev_loss, ev_auc = eval_epoch(model, eval_loader, criterion, device)
        elapsed = time.time() - t0

        current_lr = optimizer.param_groups[0]["lr"]
        is_best = ev_auc > best_eval_auc
        best_eval_auc = max(best_eval_auc, ev_auc)
        marker = " *" if is_best else ""

        print(
            f"{epoch:>5} {tr_loss:>8.4f} {tr_auc:>8.4f} "
            f"{ev_loss:>8.4f} {ev_auc:>8.4f} {current_lr:>10.2e} {elapsed:>6.1f}s{marker}"
        )

        log_epoch(writer, epoch, tr_loss, tr_auc, ev_loss, ev_auc, current_lr)

        # Checkpoint
        if not args.no_save:
            save_checkpoint(
                run_dir / "last.pt", model, optimizer, scheduler, epoch, best_eval_auc, args_dict
            )
            if is_best:
                save_checkpoint(
                    run_dir / "best.pt", model, optimizer, scheduler, epoch, best_eval_auc, args_dict
                )

        # Early stopping
        if args.patience > 0 and early_stop.step(ev_auc, epoch, args.patience):
            print(f"\nEarly stopping at epoch {epoch} (best={early_stop.best_epoch}, AUC={early_stop.best_score:.4f})")
            break

    print(f"\nBest eval AUC: {best_eval_auc:.4f}")
    print(f"Run dir: {run_dir}")

    if writer is not None:
        # Log final hparams + metric for TensorBoard HParams
        hparam_dict = {
            "model": args.model, "lr": args.lr, "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers, "batch_size": args.batch_size,
            "dropout": args.dropout, "mixed_param": not args.no_mixed_param,
            "pyramid": not args.no_pyramid,
        }
        writer.add_hparams(hparam_dict, {"hparam/best_eval_auc": best_eval_auc})
        writer.close()


if __name__ == "__main__":
    main()
