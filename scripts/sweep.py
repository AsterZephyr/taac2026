"""
Hyperparameter sweep for TAAC 2026.

Usage:
    # Grid search (default)
    python -m scripts.sweep --data data/sample_data.parquet --mode grid

    # Random search (20 trials)
    python -m scripts.sweep --data data/sample_data.parquet --mode random --n-trials 20

    # Custom sweep config
    python -m scripts.sweep --data data/sample_data.parquet --config sweep_config.json

Sweep configs are JSON files defining parameter search spaces. See DEFAULT_SWEEP
for the expected format.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import subprocess
import sys
from datetime import datetime
from pathlib import Path


# Default search space -- override with --config
DEFAULT_SWEEP: dict[str, list] = {
    "lr": [1e-4, 5e-4, 1e-3],
    "hidden_dim": [64, 128, 256],
    "num_layers": [2, 4, 6],
    "dropout": [0.05, 0.1, 0.2],
}

# Parameters sampled uniformly in random mode (continuous ranges)
RANDOM_RANGES: dict[str, tuple[str, float, float]] = {
    "lr": ("log_uniform", 1e-5, 1e-2),
    "hidden_dim": ("choice", 64, 256),
    "num_layers": ("choice", 2, 6),
    "num_heads": ("choice", 2, 8),
    "dropout": ("uniform", 0.01, 0.3),
    "num_ns_tokens": ("choice", 4, 16),
    "batch_size": ("choice", 16, 64),
    "warmup_epochs": ("choice", 1, 5),
}


def sample_random_config(ranges: dict[str, tuple]) -> dict[str, float | int]:
    """Sample one config from random ranges."""
    config = {}
    for key, spec in ranges.items():
        mode = spec[0]
        lo, hi = spec[1], spec[2]
        if mode == "log_uniform":
            import math
            config[key] = math.exp(random.uniform(math.log(lo), math.log(hi)))
        elif mode == "uniform":
            config[key] = random.uniform(lo, hi)
        elif mode == "choice":
            lo_int, hi_int = int(lo), int(hi)
            if key == "hidden_dim":
                # Must be divisible by num_heads; use powers of 2
                choices = [v for v in [32, 64, 128, 256, 512] if lo_int <= v <= hi_int]
            elif key in ("num_heads",):
                choices = [v for v in [1, 2, 4, 8] if lo_int <= v <= hi_int]
            elif key in ("batch_size",):
                choices = [v for v in [16, 32, 64, 128] if lo_int <= v <= hi_int]
            else:
                choices = list(range(lo_int, hi_int + 1))
            config[key] = random.choice(choices)
    # Ensure hidden_dim divisible by num_heads
    if "hidden_dim" in config and "num_heads" in config:
        while config["hidden_dim"] % config["num_heads"] != 0:
            config["num_heads"] = max(1, config["num_heads"] // 2)
    return config


def grid_configs(sweep: dict[str, list]) -> list[dict]:
    """Generate all combinations from grid sweep."""
    keys = list(sweep.keys())
    values = list(sweep.values())
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def run_trial(
    trial_id: int,
    config: dict,
    base_args: list[str],
    sweep_dir: Path,
) -> dict:
    """Run a single training trial as a subprocess."""
    # Build command
    cmd = [sys.executable, "-m", "scripts.train"] + base_args
    for key, value in config.items():
        arg_name = f"--{key.replace('_', '-')}"
        cmd.extend([arg_name, str(value)])

    print(f"\n{'='*60}")
    print(f"Trial {trial_id}: {config}")
    print(f"{'='*60}")

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=str(Path(__file__).parent.parent),
    )

    # Parse best eval AUC from output
    best_auc = 0.0
    run_dir = None
    for line in result.stdout.split("\n"):
        if "Best eval AUC:" in line:
            best_auc = float(line.split(":")[-1].strip())
        if "Run dir:" in line:
            run_dir = line.split(":")[-1].strip()

    trial_result = {
        "trial_id": trial_id,
        "config": config,
        "best_eval_auc": best_auc,
        "run_dir": run_dir,
        "returncode": result.returncode,
    }

    if result.returncode != 0:
        print(f"Trial {trial_id} FAILED (exit {result.returncode})")
        error_file = sweep_dir / f"trial_{trial_id}_error.log"
        error_file.write_text(result.stderr)
    else:
        print(f"Trial {trial_id}: AUC={best_auc:.4f}")

    return trial_result


def main():
    parser = argparse.ArgumentParser(description="TAAC 2026 Hyperparameter Sweep")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--model", type=str, default="onetrans", choices=["din", "onetrans"])
    parser.add_argument("--mode", type=str, default="grid", choices=["grid", "random"])
    parser.add_argument("--config", type=str, default=None, help="JSON file with sweep config")
    parser.add_argument("--n-trials", type=int, default=20, help="number of random trials")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--max-action-len", type=int, default=128)
    parser.add_argument("--max-content-len", type=int, default=64)
    parser.add_argument("--max-item-len", type=int, default=64)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    # Sweep directory
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    sweep_dir = Path("runs") / f"sweep_{args.mode}_{ts}"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    # Base args passed to every trial
    base_args = [
        "--data", args.data,
        "--model", args.model,
        "--epochs", str(args.epochs),
        "--device", args.device,
        "--max-action-len", str(args.max_action_len),
        "--max-content-len", str(args.max_content_len),
        "--max-item-len", str(args.max_item_len),
        "--patience", str(args.patience),
    ]

    # Generate configs
    if args.config:
        sweep_space = json.loads(Path(args.config).read_text())
    else:
        sweep_space = DEFAULT_SWEEP

    if args.mode == "grid":
        configs = grid_configs(sweep_space)
        print(f"Grid search: {len(configs)} configurations")
    else:
        configs = [sample_random_config(RANDOM_RANGES) for _ in range(args.n_trials)]
        print(f"Random search: {args.n_trials} trials")

    # Save sweep config
    sweep_meta = {
        "mode": args.mode,
        "n_configs": len(configs),
        "base_args": base_args,
        "configs": configs,
    }
    (sweep_dir / "sweep_config.json").write_text(json.dumps(sweep_meta, indent=2))

    # Run trials
    results = []
    for i, config in enumerate(configs):
        trial_result = run_trial(i, config, base_args, sweep_dir)
        results.append(trial_result)
        # Save intermediate results
        (sweep_dir / "results.json").write_text(json.dumps(results, indent=2))

    # Summary
    successful = [r for r in results if r["returncode"] == 0]
    if successful:
        best = max(successful, key=lambda r: r["best_eval_auc"])
        print(f"\n{'='*60}")
        print(f"Sweep complete: {len(successful)}/{len(results)} trials succeeded")
        print(f"Best trial {best['trial_id']}: AUC={best['best_eval_auc']:.4f}")
        print(f"Best config: {best['config']}")
        print(f"Best run dir: {best['run_dir']}")
        print(f"Sweep dir: {sweep_dir}")
        print(f"{'='*60}")
    else:
        print("\nAll trials failed. Check error logs in", sweep_dir)


if __name__ == "__main__":
    main()
