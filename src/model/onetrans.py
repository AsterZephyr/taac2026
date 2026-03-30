"""
OneTrans: Unified model combining tokenizer, transformer backbone, and readout.

Full pipeline:
  batch -> UnifiedTokenizer -> PyramidStack -> Readout -> logits
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.model.config import OneTransConfig
from src.model.tokenizer import UnifiedTokenizer
from src.model.transformer import PyramidStack


class OneTrans(nn.Module):
    """
    OneTrans-style unified model for CVR prediction.

    Supports config-driven switching between:
      - Mixed vs shared parameterization
      - Pyramid vs flat stack
      - Merge vs independent sequence strategy
    """

    def __init__(self, config: OneTransConfig):
        super().__init__()
        self.config = config
        self.tokenizer = UnifiedTokenizer(config)
        self.backbone = PyramidStack(config)

        # Readout: pool all output tokens -> MLP -> scalar
        layers: list[nn.Module] = []
        prev_dim = config.hidden_dim
        for dim in config.readout_dims:
            layers.extend([nn.Linear(prev_dim, dim), nn.ReLU(), nn.Dropout(config.dropout)])
            prev_dim = dim
        layers.append(nn.Linear(prev_dim, 1))
        self.readout = nn.Sequential(*layers)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Args:
            batch: dict from collate_fn (labels should be popped before calling)
        Returns:
            (B,) logits
        """
        # Tokenize
        tokens, mask, num_ns = self.tokenizer(batch)

        # Backbone
        output = self.backbone(tokens, mask, num_ns)  # (B, N_out, D)

        # Readout: mean pool over valid tokens
        # For pyramid output, all tokens are valid (they were selected)
        out_mean = output.mean(dim=1)  # (B, D)

        return self.readout(out_mean).squeeze(-1)  # (B,)
