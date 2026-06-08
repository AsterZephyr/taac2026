# TAAC 2026 — CVR Prediction (Industry Track)

Post-click Conversion Rate prediction for the [TAAC 2026 competition](https://algo.qq.com/) (Industry Track).

**Result: Test AUC 0.8505** (from baseline 0.8411, +0.0094)

## Architecture

**PCVRHyFormer** — a hybrid-feature transformer with:
- **Longer encoder**: cross-attention sequence encoder with top-k compression
- **RankMixer NS tokenizer**: learns to compress sparse features into fixed-count tokens
- **Residual feature injection**: time encoding, null indicators, dense projections added via linear→residual

## AUC Progression

```
0.8505 ──────────────────────────────────────── ★ Best (Exp AA)
0.8503 ─────────────────────────────────────── Exp V
0.8494 ──────────────────────────────────── Exp O
0.8469 ───────────────────────────────── Exp L
0.8460 ──────────────────────────────── Exp K
0.8458 ─────────────────────────────── Exp J
0.8449 ────────────────────────────── Exp I
0.8429 ─────────────────────────── Exp A
0.8411 ────────────────────────── Baseline
```

| # | Experiment | Key Change | Test AUC | Delta |
|---|-----------|-----------|----------|-------|
| 1 | Baseline | Single GPU, threshold=1M | 0.8411 | — |
| 2 | Exp A | d_model=128, 4 blocks, RoPE | 0.8429 | +0.0018 |
| 3 | Exp F | Longer encoder, no RoPE, 2 blocks | 0.8423 | -0.0006 |
| 4 | Exp I | + Time features (hour+dow sin/cos) | 0.8449 | +0.0026 |
| 5 | Exp J | + Dense_61 separate projection | 0.8458 | +0.0009 |
| 6 | Exp K | + Cosine LR + drop noise dense | 0.8460 | +0.0002 |
| 7 | Exp L | + Null indicators (8-bit mask) | 0.8469 | +0.0008 |
| 8 | Exp O | + batch_size=128 | 0.8494 | +0.0025 |
| 9 | Exp V | + Label smoothing 0.01 | 0.8503 | +0.0009 |
| 10 | **Exp AA** | **+ lr=7.5e-5** | **0.8505** | **+0.0002** |

> Exp F < Exp A because the encoder switch (Longer) has a higher ceiling despite initial regression. All subsequent gains build on the Longer architecture.

## Best Configuration (Exp AA)

| Component | Choice | Reason |
|-----------|--------|--------|
| Sequence Encoder | Longer (cross-attn + top_k=100) | Best among Transformer/SwiGLU/Longer |
| d_model | 128 | Accommodates all feature injections; 32 too small |
| Blocks | 2 | 4 overfits |
| Batch Size | 128 | Implicit regularization, +0.0025 |
| LR Schedule | Cosine (warmup 1 epoch, floor 0.1x) | +0.0014 after bug fix |
| Learning Rate | 7.5e-5 | Fine-tuned on top of label smoothing |
| Time Features | hour+dow sin/cos encoding (9d) | +0.0026 |
| Dense Handling | Only dense_61 (256d) separate projection; drop noise dense | Noise hurts |
| Null Indicators | 8 nullable feature presence bits | +0.0008 |
| Label Smoothing | eps=0.01 | +0.0009 |
| RoPE | Off | Conflicts with Longer encoder |
| CrossNet | Off | Verified ineffective |
| Hash Embedding | Off | Collision rate too high (660:1) |

## What Worked

1. **EDA-driven feature engineering** — quantify signal strength (Cohen's d / CVR ratio), rank, verify one by one
2. **Controlled experiments** — change one variable at a time for clear attribution
3. **Residual injection pattern** — new features → Linear(N, d_model) → add to backbone output; safe, modular, non-destructive
4. **Isolate after failure** — when bundled changes fail, split and test individually
5. **Noise removal** — dropping 363d of noise dense features improved results

## What Failed

1. **Changing multiple variables at once** — impossible to attribute gains
2. **Hash Embedding** — 100K buckets / 66M uniques = 660:1 collision = pure noise
3. **Blindly copying teammate configs** — their optimal at AUC 0.821 doesn't transfer to 0.847
4. **Adding model capacity** — larger top_k, larger d_model had no effect; bottleneck was signal quality, not capacity

## Repository Structure

```
├── baseline/       # Original baseline (Test AUC 0.8411)
│   ├── model.py    # PCVRHyFormer base model
│   ├── dataset.py  # Data loading
│   ├── train.py    # Training entry
│   ├── trainer.py  # Training loop
│   ├── utils.py    # Utilities
│   └── run.sh      # Launch script
├── best/           # Best submission — Exp AA (Test AUC 0.8505)
│   ├── model.py    # Extended model with time/null/dense features
│   ├── dataset.py  # Extended data pipeline
│   ├── train.py    # Training with cosine LR, label smoothing
│   ├── trainer.py  # Enhanced training loop
│   ├── infer.py    # Inference pipeline
│   ├── utils.py    # Utilities
│   └── run.sh      # Launch script with all flags
└── README.md
```

## Running

Training requires the TAAC 2026 dataset (not included). Platform: TAIJI (single GPU, ~12GB VRAM).

```bash
cd best/
bash run.sh
```

## License

Code for competition reference only. Dataset belongs to Tencent/TAAC organizers.
