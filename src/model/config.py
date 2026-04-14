"""
Model configuration for OneTrans-style unified backbone.

All hyperparameters centralized here for easy tuning.
Designed with buffer for future changes (e.g., different seq strategies,
new feature types, HyFormer-style mixing).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class OneTransConfig:
    """Configuration for OneTrans model."""

    # --- Embedding ---
    sparse_embed_dim: int = 16  # per-feature embedding dimension
    hidden_dim: int = 128  # unified token dimension D

    # --- Unified Tokenizer ---
    # Auto-Split: concat all NS feature embeddings -> MLP -> split into K tokens
    num_ns_tokens: int = 8  # number of NS tokens after Auto-Split
    # Sequence event projection
    seq_event_proj: bool = True  # project multi-feature events to hidden_dim

    # --- Transformer ---
    num_layers: int = 4
    num_heads: int = 4
    ffn_mult: int = 4  # FFN hidden dim = hidden_dim * ffn_mult
    dropout: float = 0.1

    # --- Mixed Parameterization ---
    # S-tokens: shared Q/K/V/FFN across all S-tokens
    # NS-tokens: per-token independent Q/K/V/FFN
    mixed_param: bool = True

    # --- Pyramid Stack ---
    # Linearly reduce S-token query count across layers
    pyramid: bool = True
    pyramid_min_seq_queries: int = 16  # minimum S-queries at the deepest layer

    # --- Block Ensemble ---
    # Run N parallel OneTransBlocks per layer and average outputs (width scaling)
    # Inspired by OneTrans_Pytorch MultiOneTransBlock
    block_ensemble: int = 1  # 1 = single block (default), >1 = ensemble

    # --- Attention Mask Mode ---
    # "causal4": original 4-rule mask (S sees past S only, S cannot see NS)
    # "bimask": S can see NS + past S; NS fully open (sees all)
    # "full": all tokens see all tokens (ablation only)
    mask_mode: str = "causal4"

    # --- Sequence lengths ---
    max_action_len: int = 128
    max_content_len: int = 64
    max_item_len: int = 64

    # --- Readout ---
    readout_dims: tuple[int, ...] = (128, 64)

    # --- Training ---
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 32
    epochs: int = 10

    # --- Positional Encoding ---
    pos_encoding: str = "rope"  # "rope", "learnable", or "none"
    rope_base: float = 10000.0  # RoPE base frequency

    # --- Flexibility hooks ---
    # Switch between sequence strategies (for future HyFormer-style experiments)
    seq_strategy: str = "merge"  # "merge" (OneTrans) or "independent" (HyFormer)
    # Switch backbone type
    backbone: str = "onetrans"  # "onetrans" or "hyformer"
    # HyFormer specific
    mixer_expansion: int = 4  # MLP-Mixer hidden expansion factor
    cross_attn_heads: int = 4  # cross-attention heads in HyFormer

    @property
    def ffn_dim(self) -> int:
        return self.hidden_dim * self.ffn_mult

    @property
    def total_max_seq_len(self) -> int:
        return self.max_action_len + self.max_content_len + self.max_item_len
