# TAAC 2026 - Unified Sequence Modeling + Feature Interaction for CVR Prediction

KDD Cup 2026 / 腾讯广告算法大赛

## Structure

```
taac/
├── src/
│   ├── data/           # Data loading, preprocessing, tokenization
│   ├── model/          # Model architectures
│   └── utils/          # Shared utilities
├── scripts/            # Training, evaluation, EDA scripts
├── configs/            # Experiment configs
├── notebooks/          # Exploration notebooks
├── tests/              # Unit tests
└── data/               # Dataset (gitignored)
```

## Setup

```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Link demo data (from notes vault)
ln -s ~/notes/taac/data/sample_data.parquet data/sample_data.parquet
```

## Documentation

Detailed notes, paper reviews, and analysis are in the notes vault: `~/notes/taac/`
