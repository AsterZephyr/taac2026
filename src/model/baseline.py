"""
Baseline DIN-like model for TAAC 2026.

V2: Full multi-feature sequence tokens + combo/int_array user features.

Architecture:
  1. Sparse features -> Embedding -> concat
  2. Dense features -> MLP projection
  3. Combo weighted features -> Weighted sum pooling of embeddings
  4. Combo dense features -> MLP projection
  5. Int array features -> Mean pooling of embeddings
  6. Sequences -> Multi-feature event embedding -> Target-attention pooling
  7. All representations -> MLP -> sigmoid
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.schema import (
    USER_INT_VALUE_FIDS,
    USER_INT_ARRAY_FIDS,
    USER_FLOAT_ARRAY_FIDS,
    USER_COMBO_WEIGHTED_FIDS,
    USER_COMBO_DENSE_FIDS,
    USER_COMBO_DENSE_DIM,
    ITEM_INT_VALUE_FIDS,
    ITEM_INT_ARRAY_FIDS,
    SPARSE_CARDINALITIES,
    DENSE_DIMS,
    COMBO_WEIGHTED_MAX_LEN,
    INT_ARRAY_MAX_LEN,
    ACTION_SEQ_SPARSE_FIDS,
    CONTENT_SEQ_SPARSE_FIDS,
    ITEM_SEQ_SPARSE_FIDS,
)


class SparseEmbedding(nn.Module):
    """Embedding layer for multiple sparse features with different cardinalities."""

    def __init__(self, feature_ids: tuple[int, ...], embed_dim: int):
        super().__init__()
        self.feature_ids = feature_ids
        self.embeddings = nn.ModuleDict()
        for fid in feature_ids:
            card = SPARSE_CARDINALITIES.get(fid, 1024)
            self.embeddings[str(fid)] = nn.Embedding(card + 1, embed_dim, padding_idx=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, num_features) LongTensor
        Returns:
            (B, num_features * embed_dim)
        """
        parts = []
        for i, fid in enumerate(self.feature_ids):
            card = SPARSE_CARDINALITIES.get(fid, 1024)
            indices = x[:, i].clamp(0, card)
            parts.append(self.embeddings[str(fid)](indices))
        return torch.cat(parts, dim=-1)


class SeqEventEmbedding(nn.Module):
    """
    Embed a sequence event with multiple sparse features into a single vector.

    Each feature gets its own embedding table, then all are summed and projected.
    """

    def __init__(self, feature_ids: tuple[int, ...], embed_dim: int, output_dim: int):
        super().__init__()
        self.feature_ids = feature_ids
        self.embeddings = nn.ModuleDict()
        for fid in feature_ids:
            card = SPARSE_CARDINALITIES.get(fid, 1024)
            self.embeddings[str(fid)] = nn.Embedding(card + 1, embed_dim, padding_idx=0)
        self.proj = nn.Linear(len(feature_ids) * embed_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, num_features) LongTensor
        Returns:
            (B, L, output_dim)
        """
        parts = []
        for i, fid in enumerate(self.feature_ids):
            card = SPARSE_CARDINALITIES.get(fid, 1024)
            indices = x[:, :, i].clamp(0, card)  # (B, L)
            parts.append(self.embeddings[str(fid)](indices))  # (B, L, embed_dim)
        concat = torch.cat(parts, dim=-1)  # (B, L, num_features * embed_dim)
        return self.proj(concat)  # (B, L, output_dim)


class WeightedPooling(nn.Module):
    """Weighted sum pooling for combo features (IDs + weights)."""

    def __init__(self, fid: int, embed_dim: int):
        super().__init__()
        self.card = SPARSE_CARDINALITIES.get(fid, 1024)
        self.embedding = nn.Embedding(self.card + 1, embed_dim, padding_idx=0)

    def forward(
        self, ids: torch.Tensor, weights: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            ids: (B, max_len) LongTensor
            weights: (B, max_len) FloatTensor
            mask: (B, max_len) BoolTensor
        Returns:
            (B, embed_dim)
        """
        emb = self.embedding(ids.clamp(0, self.card))  # (B, max_len, D)
        # Normalize weights within valid positions
        w = weights.masked_fill(~mask, 0.0)
        w_sum = w.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        w_norm = w / w_sum  # (B, max_len)
        return (emb * w_norm.unsqueeze(-1)).sum(dim=1)  # (B, D)


class MeanPooling(nn.Module):
    """Mean pooling for multi-value int_array features."""

    def __init__(self, fid: int, embed_dim: int):
        super().__init__()
        self.card = SPARSE_CARDINALITIES.get(fid, 1024)
        self.embedding = nn.Embedding(self.card + 1, embed_dim, padding_idx=0)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            ids: (B, max_len) LongTensor
            mask: (B, max_len) BoolTensor
        Returns:
            (B, embed_dim)
        """
        emb = self.embedding(ids.clamp(0, self.card))  # (B, max_len, D)
        emb = emb * mask.unsqueeze(-1).float()
        count = mask.sum(dim=-1, keepdim=True).clamp(min=1).unsqueeze(-1)  # (B, 1, 1)
        return emb.sum(dim=1) / count.squeeze(-1)  # (B, D)


class TargetAttentionPooling(nn.Module):
    """DIN-style target attention for sequence pooling."""

    def __init__(self, seq_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(seq_dim * 3, seq_dim),
            nn.ReLU(),
            nn.Linear(seq_dim, 1),
        )

    def forward(
        self, seq_emb: torch.Tensor, target_emb: torch.Tensor, mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            seq_emb: (B, L, D)
            target_emb: (B, D)
            mask: (B, L) True = valid
        Returns:
            (B, D)
        """
        target_expand = target_emb.unsqueeze(1).expand_as(seq_emb)
        attn_input = torch.cat(
            [seq_emb, target_expand, seq_emb * target_expand], dim=-1
        )
        attn_scores = self.attn(attn_input).squeeze(-1)
        attn_scores = attn_scores.masked_fill(~mask, float("-inf"))
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = attn_weights.masked_fill(~mask, 0.0)
        return torch.bmm(attn_weights.unsqueeze(1), seq_emb).squeeze(1)


class BaselineDIN(nn.Module):
    """
    Baseline DIN model for CVR prediction.

    V2: uses all available features including multi-feature sequences,
    combo weighted features, combo dense features, and int_array features.
    """

    def __init__(
        self,
        embed_dim: int = 16,
        seq_event_dim: int = 64,
        dense_proj_dim: int = 64,
        mlp_dims: tuple[int, ...] = (256, 128, 64),
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.seq_event_dim = seq_event_dim

        # --- Non-sequential embeddings ---
        self.user_sparse_emb = SparseEmbedding(USER_INT_VALUE_FIDS, embed_dim)
        self.item_sparse_emb = SparseEmbedding(ITEM_INT_VALUE_FIDS, embed_dim)

        # Dense projections (fid 68, 81)
        self.dense_projs = nn.ModuleDict()
        for fid in USER_FLOAT_ARRAY_FIDS:
            self.dense_projs[str(fid)] = nn.Linear(DENSE_DIMS[fid], dense_proj_dim)

        # Combo dense projections (fid 83, 84, 85)
        self.combo_dense_projs = nn.ModuleDict()
        for fid in USER_COMBO_DENSE_FIDS:
            self.combo_dense_projs[str(fid)] = nn.Linear(USER_COMBO_DENSE_DIM, dense_proj_dim)

        # Combo weighted pooling (fid 69-73)
        self.combo_weighted_pools = nn.ModuleDict()
        for fid in USER_COMBO_WEIGHTED_FIDS:
            self.combo_weighted_pools[str(fid)] = WeightedPooling(fid, embed_dim)

        # Int array mean pooling (user fids + item fid 14)
        self.int_arr_pools = nn.ModuleDict()
        for fid in USER_INT_ARRAY_FIDS:
            self.int_arr_pools[str(fid)] = MeanPooling(fid, embed_dim)
        for fid in ITEM_INT_ARRAY_FIDS:
            self.int_arr_pools[str(fid)] = MeanPooling(fid, embed_dim)

        # --- Sequence event embeddings (multi-feature) ---
        self.action_event_emb = SeqEventEmbedding(
            ACTION_SEQ_SPARSE_FIDS, embed_dim, seq_event_dim
        )
        self.content_event_emb = SeqEventEmbedding(
            CONTENT_SEQ_SPARSE_FIDS, embed_dim, seq_event_dim
        )
        self.item_event_emb = SeqEventEmbedding(
            ITEM_SEQ_SPARSE_FIDS, embed_dim, seq_event_dim
        )

        # Target attention pooling
        self.action_attn = TargetAttentionPooling(seq_event_dim)
        self.content_attn = TargetAttentionPooling(seq_event_dim)
        self.item_attn = TargetAttentionPooling(seq_event_dim)

        # Target item projection for attention query
        self.target_proj = nn.Linear(len(ITEM_INT_VALUE_FIDS) * embed_dim, seq_event_dim)

        # --- Final MLP ---
        n_user_sparse = len(USER_INT_VALUE_FIDS) * embed_dim
        n_item_sparse = len(ITEM_INT_VALUE_FIDS) * embed_dim
        n_dense = dense_proj_dim * len(USER_FLOAT_ARRAY_FIDS)
        n_combo_dense = dense_proj_dim * len(USER_COMBO_DENSE_FIDS)
        n_combo_weighted = embed_dim * len(USER_COMBO_WEIGHTED_FIDS)
        n_user_int_arr = embed_dim * len(USER_INT_ARRAY_FIDS)
        n_item_int_arr = embed_dim * len(ITEM_INT_ARRAY_FIDS)
        n_seq = seq_event_dim * 3

        total_dim = (
            n_user_sparse + n_item_sparse + n_dense + n_combo_dense
            + n_combo_weighted + n_user_int_arr + n_item_int_arr + n_seq
        )

        layers: list[nn.Module] = []
        prev_dim = total_dim
        for dim in mlp_dims:
            layers.extend([nn.Linear(prev_dim, dim), nn.ReLU(), nn.Dropout(0.1)])
            prev_dim = dim
        layers.append(nn.Linear(prev_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        parts = []

        # User sparse
        parts.append(self.user_sparse_emb(batch["user_sparse"]))

        # Item sparse
        item_emb = self.item_sparse_emb(batch["item_sparse"])
        parts.append(item_emb)

        # User dense (fid 68, 81)
        for fid in USER_FLOAT_ARRAY_FIDS:
            parts.append(F.relu(self.dense_projs[str(fid)](batch[f"user_dense_{fid}"])))

        # User combo dense (fid 83, 84, 85)
        for fid in USER_COMBO_DENSE_FIDS:
            parts.append(F.relu(self.combo_dense_projs[str(fid)](batch[f"user_combo_dense_{fid}"])))

        # User combo weighted (fid 69-73)
        for fid in USER_COMBO_WEIGHTED_FIDS:
            pool = self.combo_weighted_pools[str(fid)](
                batch[f"user_combo_w_{fid}_ids"],
                batch[f"user_combo_w_{fid}_weights"],
                batch[f"user_combo_w_{fid}_mask"],
            )
            parts.append(pool)

        # User int_array (multi-value sparse)
        for fid in USER_INT_ARRAY_FIDS:
            pool = self.int_arr_pools[str(fid)](
                batch[f"user_int_arr_{fid}_ids"],
                batch[f"user_int_arr_{fid}_mask"],
            )
            parts.append(pool)

        # Item int_array
        for fid in ITEM_INT_ARRAY_FIDS:
            pool = self.int_arr_pools[str(fid)](
                batch[f"item_int_arr_{fid}_ids"],
                batch[f"item_int_arr_{fid}_mask"],
            )
            parts.append(pool)

        # Target item representation for attention
        target = F.relu(self.target_proj(item_emb))

        # Sequence multi-feature event embedding + attention pooling
        action_emb = self.action_event_emb(batch["action_feats"])
        parts.append(self.action_attn(action_emb, target, batch["action_mask"]))

        content_emb = self.content_event_emb(batch["content_feats"])
        parts.append(self.content_attn(content_emb, target, batch["content_mask"]))

        item_seq_emb = self.item_event_emb(batch["item_feats"])
        parts.append(self.item_attn(item_seq_emb, target, batch["item_mask"]))

        combined = torch.cat(parts, dim=-1)
        return self.mlp(combined).squeeze(-1)
