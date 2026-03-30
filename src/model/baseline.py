"""
Baseline DIN-like model for TAAC 2026.

Architecture:
  1. Sparse features -> Embedding -> concat
  2. Dense features -> MLP projection
  3. Sequences -> Target-attention pooling (DIN-style)
  4. All representations -> MLP -> sigmoid

This is intentionally simple -- the goal is to validate the pipeline,
not to achieve good performance.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.schema import (
    USER_INT_VALUE_FIDS,
    ITEM_INT_VALUE_FIDS,
    SPARSE_CARDINALITIES,
    DENSE_DIMS,
    ACTION_SEQ,
    CONTENT_SEQ,
    ITEM_SEQ,
)


class SparseEmbedding(nn.Module):
    """Embedding layer for multiple sparse features with different cardinalities."""

    def __init__(self, feature_ids: tuple[int, ...], embed_dim: int):
        super().__init__()
        self.feature_ids = feature_ids
        self.embeddings = nn.ModuleDict()
        for fid in feature_ids:
            card = SPARSE_CARDINALITIES.get(fid, 1024)
            # +1 for padding/missing (index 0)
            self.embeddings[str(fid)] = nn.Embedding(card + 1, embed_dim, padding_idx=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, num_features) LongTensor, feature values in order of self.feature_ids
        Returns:
            (B, num_features * embed_dim) concatenated embeddings
        """
        parts = []
        for i, fid in enumerate(self.feature_ids):
            # Clamp to valid range
            card = SPARSE_CARDINALITIES.get(fid, 1024)
            indices = x[:, i].clamp(0, card)
            parts.append(self.embeddings[str(fid)](indices))
        return torch.cat(parts, dim=-1)  # (B, num_features * embed_dim)


class TargetAttentionPooling(nn.Module):
    """DIN-style target attention for sequence pooling."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
        )

    def forward(
        self,
        seq_emb: torch.Tensor,
        target_emb: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            seq_emb: (B, L, D) sequence embeddings
            target_emb: (B, D) target item embedding
            mask: (B, L) boolean mask (True = valid)
        Returns:
            (B, D) pooled sequence representation
        """
        B, L, D = seq_emb.shape
        target_expand = target_emb.unsqueeze(1).expand_as(seq_emb)  # (B, L, D)

        # Attention input: [seq, target, seq * target]
        attn_input = torch.cat(
            [seq_emb, target_expand, seq_emb * target_expand], dim=-1
        )  # (B, L, 3D)
        attn_scores = self.attn(attn_input).squeeze(-1)  # (B, L)

        # Mask invalid positions
        attn_scores = attn_scores.masked_fill(~mask, float("-inf"))
        attn_weights = F.softmax(attn_scores, dim=-1)  # (B, L)

        # Handle all-masked case
        attn_weights = attn_weights.masked_fill(~mask, 0.0)

        return torch.bmm(attn_weights.unsqueeze(1), seq_emb).squeeze(1)  # (B, D)


class BaselineDIN(nn.Module):
    """
    Baseline DIN model for CVR prediction.

    This is a minimal implementation to validate the data pipeline.
    """

    def __init__(
        self,
        embed_dim: int = 16,
        dense_proj_dim: int = 64,
        mlp_dims: tuple[int, ...] = (256, 128, 64),
    ):
        super().__init__()
        self.embed_dim = embed_dim

        # Sparse embeddings
        self.user_sparse_emb = SparseEmbedding(USER_INT_VALUE_FIDS, embed_dim)
        self.item_sparse_emb = SparseEmbedding(ITEM_INT_VALUE_FIDS, embed_dim)

        # Dense projections
        self.dense_proj_68 = nn.Linear(DENSE_DIMS[68], dense_proj_dim)
        self.dense_proj_81 = nn.Linear(DENSE_DIMS[81], dense_proj_dim)

        # Sequence ID embeddings (shared with item sparse where applicable)
        self.action_id_emb = nn.Embedding(
            SPARSE_CARDINALITIES[ACTION_SEQ.id_fid] + 1, embed_dim, padding_idx=0
        )
        self.content_id_emb = nn.Embedding(
            SPARSE_CARDINALITIES[CONTENT_SEQ.id_fid] + 1, embed_dim, padding_idx=0
        )
        self.item_seq_id_emb = nn.Embedding(
            SPARSE_CARDINALITIES[ITEM_SEQ.id_fid] + 1, embed_dim, padding_idx=0
        )

        # Target attention pooling for each sequence
        self.action_attn = TargetAttentionPooling(embed_dim)
        self.content_attn = TargetAttentionPooling(embed_dim)
        self.item_attn = TargetAttentionPooling(embed_dim)

        # Target item embedding for attention (use item sparse embedding mean)
        self.target_proj = nn.Linear(len(ITEM_INT_VALUE_FIDS) * embed_dim, embed_dim)

        # Final MLP
        n_user_sparse = len(USER_INT_VALUE_FIDS) * embed_dim
        n_item_sparse = len(ITEM_INT_VALUE_FIDS) * embed_dim
        n_dense = dense_proj_dim * 2
        n_seq = embed_dim * 3  # 3 sequence pooling outputs
        total_dim = n_user_sparse + n_item_sparse + n_dense + n_seq

        layers = []
        prev_dim = total_dim
        for dim in mlp_dims:
            layers.extend([nn.Linear(prev_dim, dim), nn.ReLU(), nn.Dropout(0.1)])
            prev_dim = dim
        layers.append(nn.Linear(prev_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Args:
            batch: dict from collate_fn
        Returns:
            (B,) logits (before sigmoid)
        """
        # Sparse embeddings
        user_emb = self.user_sparse_emb(batch["user_sparse"])  # (B, n_user * D)
        item_emb = self.item_sparse_emb(batch["item_sparse"])  # (B, n_item * D)

        # Dense projections
        dense_68 = F.relu(self.dense_proj_68(batch["user_dense_68"]))  # (B, proj_dim)
        dense_81 = F.relu(self.dense_proj_81(batch["user_dense_81"]))  # (B, proj_dim)

        # Target item representation for attention
        target = F.relu(self.target_proj(item_emb))  # (B, embed_dim)

        # Sequence embeddings + attention pooling
        action_emb = self.action_id_emb(batch["action_ids"])  # (B, L, D)
        action_pool = self.action_attn(action_emb, target, batch["action_mask"])

        content_emb = self.content_id_emb(batch["content_ids"])
        content_pool = self.content_attn(content_emb, target, batch["content_mask"])

        item_seq_emb = self.item_seq_id_emb(batch["item_ids"])
        item_pool = self.item_attn(item_seq_emb, target, batch["item_mask"])

        # Concatenate all
        combined = torch.cat(
            [user_emb, item_emb, dense_68, dense_81,
             action_pool, content_pool, item_pool],
            dim=-1,
        )

        return self.mlp(combined).squeeze(-1)  # (B,)
