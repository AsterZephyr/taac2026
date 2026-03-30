"""
Unified Tokenizer: converts heterogeneous feature tensors into a single
token sequence (B, N_total, D) for the Transformer backbone.

Two token types:
  - NS-tokens: Non-sequential features, generated via Auto-Split
  - S-tokens: Sequential events, one token per event

Design follows OneTrans paper with buffer for alternative strategies.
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
from src.model.config import OneTransConfig


class SparseEmbeddingTable(nn.Module):
    """Shared embedding table for all sparse features."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.tables = nn.ModuleDict()

    def register_feature(self, fid: int, cardinality: int | None = None):
        card = cardinality or SPARSE_CARDINALITIES.get(fid, 1024)
        self.tables[str(fid)] = nn.Embedding(card + 1, self.embed_dim, padding_idx=0)

    def lookup(self, fid: int, indices: torch.Tensor) -> torch.Tensor:
        """
        Args:
            fid: feature ID
            indices: LongTensor of any shape
        Returns:
            same shape + (embed_dim,)
        """
        card = SPARSE_CARDINALITIES.get(fid, 1024)
        return self.tables[str(fid)](indices.clamp(0, card))


class NonSeqTokenizer(nn.Module):
    """
    Auto-Split tokenizer for non-sequential features.

    1. Embed all sparse features -> concat
    2. Project dense/combo features -> concat
    3. Concat everything -> MLP -> reshape into K NS-tokens of dim D
    """

    def __init__(self, config: OneTransConfig, emb_table: SparseEmbeddingTable):
        super().__init__()
        self.config = config
        self.emb_table = emb_table
        embed_dim = config.sparse_embed_dim

        # Register all non-seq sparse features
        all_ns_sparse = list(USER_INT_VALUE_FIDS) + list(ITEM_INT_VALUE_FIDS)
        for fid in all_ns_sparse:
            emb_table.register_feature(fid)

        # Combo weighted pooling embeddings
        for fid in USER_COMBO_WEIGHTED_FIDS:
            emb_table.register_feature(fid)

        # Int array embeddings
        for fid in USER_INT_ARRAY_FIDS:
            emb_table.register_feature(fid)
        for fid in ITEM_INT_ARRAY_FIDS:
            emb_table.register_feature(fid)

        # Dense projections
        self.dense_projs = nn.ModuleDict()
        for fid in USER_FLOAT_ARRAY_FIDS:
            self.dense_projs[str(fid)] = nn.Linear(DENSE_DIMS[fid], embed_dim)
        for fid in USER_COMBO_DENSE_FIDS:
            self.dense_projs[str(fid)] = nn.Linear(USER_COMBO_DENSE_DIM, embed_dim)

        # Calculate total raw dimension
        n_user_sparse = len(USER_INT_VALUE_FIDS) * embed_dim
        n_item_sparse = len(ITEM_INT_VALUE_FIDS) * embed_dim
        n_dense = len(USER_FLOAT_ARRAY_FIDS) * embed_dim
        n_combo_dense = len(USER_COMBO_DENSE_FIDS) * embed_dim
        n_combo_weighted = len(USER_COMBO_WEIGHTED_FIDS) * embed_dim
        n_user_int_arr = len(USER_INT_ARRAY_FIDS) * embed_dim
        n_item_int_arr = len(ITEM_INT_ARRAY_FIDS) * embed_dim
        self.raw_dim = (
            n_user_sparse + n_item_sparse + n_dense + n_combo_dense
            + n_combo_weighted + n_user_int_arr + n_item_int_arr
        )

        # Auto-Split MLP: raw_dim -> K * D
        total_output = config.num_ns_tokens * config.hidden_dim
        self.auto_split = nn.Sequential(
            nn.Linear(self.raw_dim, total_output),
            nn.ReLU(),
            nn.Linear(total_output, total_output),
        )

    def _weighted_pool(
        self, fid: int, ids: torch.Tensor, weights: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        emb = self.emb_table.lookup(fid, ids)  # (B, L, D)
        w = weights.masked_fill(~mask, 0.0)
        w_sum = w.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        w_norm = w / w_sum
        return (emb * w_norm.unsqueeze(-1)).sum(dim=1)

    def _mean_pool(
        self, fid: int, ids: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        emb = self.emb_table.lookup(fid, ids)  # (B, L, D)
        emb = emb * mask.unsqueeze(-1).float()
        count = mask.sum(dim=-1, keepdim=True).clamp(min=1).float()
        return emb.sum(dim=1) / count

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Args:
            batch: dict from collate_fn
        Returns:
            (B, num_ns_tokens, hidden_dim)
        """
        parts = []

        # User sparse
        user_sparse = batch["user_sparse"]  # (B, 41)
        for i, fid in enumerate(USER_INT_VALUE_FIDS):
            parts.append(self.emb_table.lookup(fid, user_sparse[:, i]))

        # Item sparse
        item_sparse = batch["item_sparse"]  # (B, 14)
        for i, fid in enumerate(ITEM_INT_VALUE_FIDS):
            parts.append(self.emb_table.lookup(fid, item_sparse[:, i]))

        # User dense
        for fid in USER_FLOAT_ARRAY_FIDS:
            parts.append(F.relu(self.dense_projs[str(fid)](batch[f"user_dense_{fid}"])))

        # User combo dense
        for fid in USER_COMBO_DENSE_FIDS:
            parts.append(F.relu(self.dense_projs[str(fid)](batch[f"user_combo_dense_{fid}"])))

        # User combo weighted
        for fid in USER_COMBO_WEIGHTED_FIDS:
            parts.append(self._weighted_pool(
                fid,
                batch[f"user_combo_w_{fid}_ids"],
                batch[f"user_combo_w_{fid}_weights"],
                batch[f"user_combo_w_{fid}_mask"],
            ))

        # User int_array
        for fid in USER_INT_ARRAY_FIDS:
            parts.append(self._mean_pool(
                fid,
                batch[f"user_int_arr_{fid}_ids"],
                batch[f"user_int_arr_{fid}_mask"],
            ))

        # Item int_array
        for fid in ITEM_INT_ARRAY_FIDS:
            parts.append(self._mean_pool(
                fid,
                batch[f"item_int_arr_{fid}_ids"],
                batch[f"item_int_arr_{fid}_mask"],
            ))

        # Concat all -> (B, raw_dim)
        raw = torch.cat(parts, dim=-1)

        # Auto-Split -> (B, K * D) -> (B, K, D)
        split = self.auto_split(raw)
        return split.view(-1, self.config.num_ns_tokens, self.config.hidden_dim)


class SeqTokenizer(nn.Module):
    """
    Sequence tokenizer: embeds multi-feature events into D-dim tokens.

    Supports two strategies:
      - "merge": interleave all sequences by timestamp (OneTrans style)
      - "independent": keep sequences separate (HyFormer style, for ablation)
    """

    def __init__(self, config: OneTransConfig, emb_table: SparseEmbeddingTable):
        super().__init__()
        self.config = config
        self.emb_table = emb_table
        embed_dim = config.sparse_embed_dim

        # Register sequence feature embeddings
        seq_fid_groups = [
            ACTION_SEQ_SPARSE_FIDS,
            CONTENT_SEQ_SPARSE_FIDS,
            ITEM_SEQ_SPARSE_FIDS,
        ]
        for fid_group in seq_fid_groups:
            for fid in fid_group:
                emb_table.register_feature(fid)

        # Per-sequence projection: concat sparse embeddings -> hidden_dim
        self.action_proj = nn.Linear(len(ACTION_SEQ_SPARSE_FIDS) * embed_dim, config.hidden_dim)
        self.content_proj = nn.Linear(len(CONTENT_SEQ_SPARSE_FIDS) * embed_dim, config.hidden_dim)
        self.item_proj = nn.Linear(len(ITEM_SEQ_SPARSE_FIDS) * embed_dim, config.hidden_dim)

        # Sequence type embeddings (to distinguish action/content/item after merge)
        self.seq_type_emb = nn.Embedding(3, config.hidden_dim)

    def _embed_events(
        self,
        feats: torch.Tensor,
        fid_list: tuple[int, ...],
        proj: nn.Linear,
        seq_type_id: int,
    ) -> torch.Tensor:
        """
        Args:
            feats: (B, L, num_features) LongTensor
            fid_list: feature IDs in order
            proj: projection layer
            seq_type_id: 0=action, 1=content, 2=item
        Returns:
            (B, L, D)
        """
        parts = []
        for i, fid in enumerate(fid_list):
            parts.append(self.emb_table.lookup(fid, feats[:, :, i]))  # (B, L, embed_dim)
        concat = torch.cat(parts, dim=-1)  # (B, L, num_features * embed_dim)
        projected = proj(concat)  # (B, L, D)
        # Add sequence type embedding
        projected = projected + self.seq_type_emb.weight[seq_type_id]
        return projected

    def forward(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            tokens: (B, total_seq_len, D) merged sequence tokens
            mask: (B, total_seq_len) BoolTensor
        """
        # Embed each sequence type
        action_emb = self._embed_events(
            batch["action_feats"], ACTION_SEQ_SPARSE_FIDS, self.action_proj, 0
        )
        content_emb = self._embed_events(
            batch["content_feats"], CONTENT_SEQ_SPARSE_FIDS, self.content_proj, 1
        )
        item_emb = self._embed_events(
            batch["item_feats"], ITEM_SEQ_SPARSE_FIDS, self.item_proj, 2
        )

        if self.config.seq_strategy == "merge":
            # Simple concatenation (timestamp-agnostic for now)
            # TODO: implement timestamp-aware interleaving when full data available
            tokens = torch.cat([action_emb, content_emb, item_emb], dim=1)
            mask = torch.cat(
                [batch["action_mask"], batch["content_mask"], batch["item_mask"]], dim=1
            )
        else:
            # "independent" strategy: still concat but mark boundaries
            # (actual independent processing happens in the transformer)
            tokens = torch.cat([action_emb, content_emb, item_emb], dim=1)
            mask = torch.cat(
                [batch["action_mask"], batch["content_mask"], batch["item_mask"]], dim=1
            )

        return tokens, mask


class UnifiedTokenizer(nn.Module):
    """
    Combines NS and S tokenizers into a single token sequence.

    Output: (B, num_ns_tokens + total_seq_len, D) with corresponding masks.
    """

    def __init__(self, config: OneTransConfig):
        super().__init__()
        self.config = config
        self.emb_table = SparseEmbeddingTable(config.sparse_embed_dim)
        self.ns_tokenizer = NonSeqTokenizer(config, self.emb_table)
        self.seq_tokenizer = SeqTokenizer(config, self.emb_table)

    def forward(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """
        Returns:
            tokens: (B, N_total, D)
            mask: (B, N_total) BoolTensor (True = valid)
            num_ns: int, number of NS tokens (always valid)
        """
        ns_tokens = self.ns_tokenizer(batch)  # (B, K, D)
        s_tokens, s_mask = self.seq_tokenizer(batch)  # (B, L, D), (B, L)

        B, K, D = ns_tokens.shape
        L = s_tokens.size(1)

        # Concat: [NS_1, ..., NS_K, S_1, ..., S_L]
        tokens = torch.cat([ns_tokens, s_tokens], dim=1)  # (B, K+L, D)

        # NS tokens are always valid
        ns_mask = torch.ones(B, K, dtype=torch.bool, device=tokens.device)
        mask = torch.cat([ns_mask, s_mask], dim=1)  # (B, K+L)

        return tokens, mask, K
