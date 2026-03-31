"""
HyFormer-style backbone: Cross-Attention + MLP-Mixer.

Alternative to OneTrans's self-attention backbone.
Key idea from HyFormer:
  - Cross-Attention: NS-tokens attend to S-tokens (feature-behavior interaction)
  - MLP-Mixer: token-mixing + channel-mixing for efficient sequence modeling
  - Lighter than full self-attention, good for long sequences

Switchable via config.backbone = "hyformer"
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.config import OneTransConfig
from src.model.transformer import RMSNorm


class CrossAttention(nn.Module):
    """
    NS-tokens (query) attend to S-tokens (key/value).

    This captures feature-behavior interaction without
    the O(N^2) cost of full self-attention.
    """

    def __init__(self, config: OneTransConfig):
        super().__init__()
        D = config.hidden_dim
        H = config.cross_attn_heads
        assert D % H == 0
        self.num_heads = H
        self.head_dim = D // H
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(D, D)
        self.k_proj = nn.Linear(D, D)
        self.v_proj = nn.Linear(D, D)
        self.out_proj = nn.Linear(D, D)
        self.attn_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        kv_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            query: (B, K, D) -- NS-tokens
            key_value: (B, S, D) -- S-tokens
            kv_mask: (B, S) BoolTensor -- padding mask for S-tokens
        Returns:
            (B, K, D)
        """
        B, K, D = query.shape
        S = key_value.size(1)
        H = self.num_heads
        hd = self.head_dim

        q = self.q_proj(query).view(B, K, H, hd).transpose(1, 2)   # (B, H, K, hd)
        k = self.k_proj(key_value).view(B, S, H, hd).transpose(1, 2)  # (B, H, S, hd)
        v = self.v_proj(key_value).view(B, S, H, hd).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, K, S)

        if kv_mask is not None:
            # (B, S) -> (B, 1, 1, S)
            scores = scores.masked_fill(~kv_mask.unsqueeze(1).unsqueeze(1), float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = attn.masked_fill(torch.isnan(attn), 0.0)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v)  # (B, H, K, hd)
        out = out.transpose(1, 2).contiguous().view(B, K, D)
        return self.out_proj(out)


class MLPMixerBlock(nn.Module):
    """
    MLP-Mixer block: token-mixing + channel-mixing.

    Applied to S-tokens for efficient sequence modeling.
    - Token-mixing: MLP across the sequence dimension (learns position interactions)
    - Channel-mixing: MLP across the feature dimension (learns feature interactions)
    """

    def __init__(self, config: OneTransConfig, max_seq_len: int):
        super().__init__()
        D = config.hidden_dim
        expansion = config.mixer_expansion

        # Token-mixing: (B, D, S) -> MLP -> (B, D, S)
        self.norm1 = RMSNorm(D)
        self.token_mix = nn.Sequential(
            nn.Linear(max_seq_len, max_seq_len * expansion),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(max_seq_len * expansion, max_seq_len),
            nn.Dropout(config.dropout),
        )

        # Channel-mixing: (B, S, D) -> MLP -> (B, S, D)
        self.norm2 = RMSNorm(D)
        self.channel_mix = nn.Sequential(
            nn.Linear(D, D * expansion),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(D * expansion, D),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            x: (B, S, D) -- padded to max_seq_len
            mask: (B, S) BoolTensor
        Returns:
            (B, S, D)
        """
        # Token-mixing (transpose to mix across sequence dim)
        normed = self.norm1(x)
        if mask is not None:
            normed = normed.masked_fill(~mask.unsqueeze(-1), 0.0)
        mixed = self.token_mix(normed.transpose(1, 2)).transpose(1, 2)  # (B, S, D)
        x = x + mixed

        # Channel-mixing
        x = x + self.channel_mix(self.norm2(x))

        return x


class HyFormerBlock(nn.Module):
    """
    Single HyFormer block:
      1. MLP-Mixer on S-tokens (sequence modeling)
      2. Cross-Attention: NS-tokens query S-tokens (feature-behavior interaction)
      3. FFN on NS-tokens
    """

    def __init__(self, config: OneTransConfig, max_seq_len: int):
        super().__init__()
        D = config.hidden_dim

        # S-token processing: MLP-Mixer
        self.mixer = MLPMixerBlock(config, max_seq_len)

        # Cross-attention: NS attend to S
        self.cross_norm_q = RMSNorm(D)
        self.cross_norm_kv = RMSNorm(D)
        self.cross_attn = CrossAttention(config)

        # NS-token FFN
        self.ns_norm = RMSNorm(D)
        self.ns_ffn = nn.Sequential(
            nn.Linear(D, D * config.mixer_expansion),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(D * config.mixer_expansion, D),
            nn.Dropout(config.dropout),
        )

    def forward(
        self,
        ns_tokens: torch.Tensor,
        s_tokens: torch.Tensor,
        s_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            ns_tokens: (B, K, D)
            s_tokens: (B, S, D)
            s_mask: (B, S) BoolTensor
        Returns:
            updated (ns_tokens, s_tokens)
        """
        # 1. MLP-Mixer on S-tokens
        s_tokens = self.mixer(s_tokens, s_mask)

        # 2. Cross-attention: NS queries S
        ns_tokens = ns_tokens + self.cross_attn(
            self.cross_norm_q(ns_tokens),
            self.cross_norm_kv(s_tokens),
            s_mask,
        )

        # 3. FFN on NS-tokens
        ns_tokens = ns_tokens + self.ns_ffn(self.ns_norm(ns_tokens))

        return ns_tokens, s_tokens


class HyFormerStack(nn.Module):
    """
    HyFormer backbone: stack of HyFormerBlocks.

    Processes NS-tokens and S-tokens separately with cross-attention
    for interaction. More efficient than full self-attention for
    long sequences.
    """

    def __init__(self, config: OneTransConfig):
        super().__init__()
        self.config = config
        max_seq_len = config.total_max_seq_len
        self.blocks = nn.ModuleList(
            [HyFormerBlock(config, max_seq_len) for _ in range(config.num_layers)]
        )

    def forward(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor,
        num_ns: int,
    ) -> torch.Tensor:
        """
        Args:
            tokens: (B, N, D) where N = num_ns + num_s
            mask: (B, N) padding mask
            num_ns: NS token count
        Returns:
            (B, K + S, D) -- all tokens
        """
        ns_tokens = tokens[:, :num_ns]
        s_tokens = tokens[:, num_ns:]
        s_mask = mask[:, num_ns:]

        for block in self.blocks:
            ns_tokens, s_tokens = block(ns_tokens, s_tokens, s_mask)

        return torch.cat([ns_tokens, s_tokens], dim=1)
