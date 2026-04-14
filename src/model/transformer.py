"""
Causal Transformer backbone with Mixed Parameterization and Pyramid Stack.

Key design from OneTrans:
  - S-tokens: shared Q/K/V and FFN params (homogeneous behavior events)
  - NS-tokens: per-token independent Q/K/V and FFN (heterogeneous features)
  - Causal mask: S sees past S only; NS sees all S + past NS
  - Pyramid: reduce S-token query count per layer (keys/values unchanged)
  - RoPE: rotary position embedding applied to S-tokens only
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.config import OneTransConfig


# ---------------------------------------------------------------------------
# Rotary Position Embedding (RoPE)
# ---------------------------------------------------------------------------

class RotaryPositionEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE).

    Applied only to S-tokens (sequential events have positional order).
    NS-tokens are unordered, so they skip RoPE.
    """

    def __init__(self, dim: int, base: float = 10000.0, max_len: int = 4096):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self._build_cache(max_len)

    def _build_cache(self, max_len: int):
        t = torch.arange(max_len, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)  # (max_len, dim/2)
        cos_cache = freqs.cos()
        sin_cache = freqs.sin()
        self.register_buffer("cos_cache", cos_cache, persistent=False)
        self.register_buffer("sin_cache", sin_cache, persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor, offset: int = 0):
        """
        Apply RoPE to q and k.

        Args:
            q, k: (B, H, L, head_dim) -- only the S-token portion
            offset: position offset (for pyramid query subsets)
        Returns:
            rotated q, k with same shape
        """
        L = q.size(2)
        hd = q.size(3)
        cos = self.cos_cache[offset:offset + L, :hd // 2]  # (L, hd/2)
        sin = self.sin_cache[offset:offset + L, :hd // 2]

        # Reshape for broadcast: (1, 1, L, hd/2)
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)

        q_rot = _apply_rotary(q, cos, sin)
        k_rot = _apply_rotary(k, cos, sin)
        return q_rot, k_rot


def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding: split into pairs, rotate, merge."""
    # x: (B, H, L, D) -> split last dim into (D/2, 2)
    x1 = x[..., 0::2]  # even indices
    x2 = x[..., 1::2]  # odd indices
    # Rotate
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    # Interleave back
    return torch.stack([out1, out2], dim=-1).flatten(-2)


class RMSNorm(nn.Module):
    """RMSNorm as used in OneTrans (pre-norm)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


class MixedMultiHeadAttention(nn.Module):
    """
    Multi-head attention with Mixed Parameterization.

    - Shared Q/K/V projections for S-tokens
    - Per-token independent Q/K/V for each NS-token

    If mixed_param is False, uses shared params for all tokens (standard MHA).
    """

    def __init__(self, config: OneTransConfig):
        super().__init__()
        self.config = config
        D = config.hidden_dim
        H = config.num_heads
        assert D % H == 0, f"hidden_dim {D} must be divisible by num_heads {H}"
        self.head_dim = D // H
        self.num_heads = H
        self.scale = self.head_dim ** -0.5

        # Shared params for S-tokens (also used for all tokens if not mixed_param)
        self.shared_q = nn.Linear(D, D)
        self.shared_k = nn.Linear(D, D)
        self.shared_v = nn.Linear(D, D)
        self.out_proj = nn.Linear(D, D)

        # Per-token params for NS-tokens (only if mixed_param)
        if config.mixed_param:
            K = config.num_ns_tokens
            self.ns_q = nn.Linear(D, K * D)
            self.ns_k = nn.Linear(D, K * D)
            self.ns_v = nn.Linear(D, K * D)
            # Simplification: ns_q/k/v project from D to K*D, then reshape
            # Each NS token i uses slice [i*D : (i+1)*D]
            # Actually, per-token params means different weights per token.
            # We implement as: for each NS-token position, independent linear.
            # Using batched form: parameterize as (K, D, D) weight matrices.
            del self.ns_q, self.ns_k, self.ns_v
            self.ns_q_weights = nn.Parameter(torch.randn(K, D, D) * 0.02)
            self.ns_k_weights = nn.Parameter(torch.randn(K, D, D) * 0.02)
            self.ns_v_weights = nn.Parameter(torch.randn(K, D, D) * 0.02)
            self.ns_q_bias = nn.Parameter(torch.zeros(K, D))
            self.ns_k_bias = nn.Parameter(torch.zeros(K, D))
            self.ns_v_bias = nn.Parameter(torch.zeros(K, D))

        self.attn_dropout = nn.Dropout(config.dropout)

    def _compute_qkv(
        self,
        x: torch.Tensor,
        num_ns: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute Q, K, V with mixed parameterization.

        Args:
            x: (B, N, D)
            num_ns: number of NS tokens at the front
        Returns:
            q, k, v: each (B, H, N, head_dim)
        """
        B, N, D = x.shape
        H = self.num_heads
        hd = self.head_dim

        if not self.config.mixed_param or num_ns == 0:
            q = self.shared_q(x).view(B, N, H, hd).transpose(1, 2)
            k = self.shared_k(x).view(B, N, H, hd).transpose(1, 2)
            v = self.shared_v(x).view(B, N, H, hd).transpose(1, 2)
            return q, k, v

        # Split NS and S
        x_ns = x[:, :num_ns]  # (B, K, D)
        x_s = x[:, num_ns:]   # (B, S, D)

        # S-tokens: shared params
        q_s = self.shared_q(x_s)  # (B, S, D)
        k_s = self.shared_k(x_s)
        v_s = self.shared_v(x_s)

        # NS-tokens: per-token params via einsum
        # x_ns: (B, K, D), weights: (K, D, D) -> (B, K, D)
        q_ns = torch.einsum("bkd,kde->bke", x_ns, self.ns_q_weights) + self.ns_q_bias
        k_ns = torch.einsum("bkd,kde->bke", x_ns, self.ns_k_weights) + self.ns_k_bias
        v_ns = torch.einsum("bkd,kde->bke", x_ns, self.ns_v_weights) + self.ns_v_bias

        # Merge back: [NS, S]
        q = torch.cat([q_ns, q_s], dim=1).view(B, N, H, hd).transpose(1, 2)
        k = torch.cat([k_ns, k_s], dim=1).view(B, N, H, hd).transpose(1, 2)
        v = torch.cat([v_ns, v_s], dim=1).view(B, N, H, hd).transpose(1, 2)

        return q, k, v

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        num_ns: int,
        query_indices: torch.Tensor | None = None,
        rope: RotaryPositionEmbedding | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, N, D)
            attn_mask: (B, N_q, N) or (N_q, N) BoolTensor (True = attend)
            num_ns: number of NS tokens
            query_indices: if Pyramid, which S-token indices to use as queries
                           None means all tokens are queries
            rope: optional RoPE module to apply to S-token Q/K
        Returns:
            (B, N_q, D) if query_indices is not None, else (B, N, D)
        """
        B, N, D = x.shape
        H = self.num_heads
        hd = self.head_dim

        q, k, v = self._compute_qkv(x, num_ns)
        # q, k, v: (B, H, N, hd)

        # Apply RoPE to S-tokens only (positions num_ns onwards)
        if rope is not None and num_ns < N:
            q_ns, q_s = q[:, :, :num_ns], q[:, :, num_ns:]
            k_ns, k_s = k[:, :, :num_ns], k[:, :, num_ns:]
            q_s, k_s = rope(q_s, k_s)
            q = torch.cat([q_ns, q_s], dim=2)
            k = torch.cat([k_ns, k_s], dim=2)

        # If pyramid: select only certain queries
        if query_indices is not None:
            # query_indices: (N_q,) -- indices into the full sequence
            # NS tokens always query, select subset of S tokens
            q = q[:, :, query_indices]  # (B, H, N_q, hd)

        # Attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, N_q, N)

        # Apply mask
        if attn_mask.dim() == 2:
            # (N_q, N) -> (1, 1, N_q, N)
            scores = scores.masked_fill(~attn_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        else:
            # (B, N_q, N) -> (B, 1, N_q, N)
            scores = scores.masked_fill(~attn_mask.unsqueeze(1), float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # Handle all-masked rows (set to zero)
        attn_weights = attn_weights.masked_fill(
            torch.isnan(attn_weights), 0.0
        )

        out = torch.matmul(attn_weights, v)  # (B, H, N_q, hd)
        out = out.transpose(1, 2).contiguous().view(B, -1, D)  # (B, N_q, D)
        return self.out_proj(out)


class MixedFFN(nn.Module):
    """
    Feed-forward network with Mixed Parameterization.

    - Shared FFN for S-tokens
    - Per-token independent FFN for NS-tokens (when mixed_param=True)
    """

    def __init__(self, config: OneTransConfig):
        super().__init__()
        self.config = config
        D = config.hidden_dim
        F_dim = config.ffn_dim

        # Shared FFN for S-tokens
        self.shared_ffn = nn.Sequential(
            nn.Linear(D, F_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(F_dim, D),
            nn.Dropout(config.dropout),
        )

        # Per-token FFN for NS-tokens
        if config.mixed_param:
            K = config.num_ns_tokens
            self.ns_w1 = nn.Parameter(torch.randn(K, D, F_dim) * 0.02)
            self.ns_b1 = nn.Parameter(torch.zeros(K, F_dim))
            self.ns_w2 = nn.Parameter(torch.randn(K, F_dim, D) * 0.02)
            self.ns_b2 = nn.Parameter(torch.zeros(K, D))

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, num_ns: int) -> torch.Tensor:
        """
        Args:
            x: (B, N, D) -- N may be < original N if pyramid queries only
            num_ns: number of NS tokens at the front
        Returns:
            (B, N, D)
        """
        if not self.config.mixed_param or num_ns == 0:
            return self.shared_ffn(x)

        B, N, D = x.shape
        x_ns = x[:, :num_ns]
        x_s = x[:, num_ns:]

        # S-tokens: shared
        out_s = self.shared_ffn(x_s)

        # NS-tokens: per-token
        # x_ns: (B, K, D), w1: (K, D, F) -> (B, K, F)
        h = torch.einsum("bkd,kdf->bkf", x_ns, self.ns_w1) + self.ns_b1
        h = F.gelu(h)
        h = self.dropout(h)
        out_ns = torch.einsum("bkf,kfd->bkd", h, self.ns_w2) + self.ns_b2
        out_ns = self.dropout(out_ns)

        return torch.cat([out_ns, out_s], dim=1)


class OneTransBlock(nn.Module):
    """
    Single OneTrans Transformer block.

    Pre-norm (RMSNorm) + Causal MHA + Pre-norm + Mixed FFN + Residuals.
    """

    def __init__(self, config: OneTransConfig):
        super().__init__()
        self.norm1 = RMSNorm(config.hidden_dim)
        self.attn = MixedMultiHeadAttention(config)
        self.norm2 = RMSNorm(config.hidden_dim)
        self.ffn = MixedFFN(config)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        num_ns: int,
        query_indices: torch.Tensor | None = None,
        rope: RotaryPositionEmbedding | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, N, D)
            attn_mask: causal attention mask
            num_ns: NS token count
            query_indices: pyramid query subset (or None for all)
            rope: optional RoPE module
        Returns:
            (B, N_q, D) where N_q = len(query_indices) or N
        """
        # If pyramid, we need to handle residual carefully
        if query_indices is not None:
            # Attention with subset queries
            normed = self.norm1(x)
            attn_out = self.attn(normed, attn_mask, num_ns, query_indices, rope)
            # Residual: only for the queried positions
            x_selected = x[:, query_indices]
            x_out = x_selected + attn_out
            # FFN
            x_out = x_out + self.ffn(self.norm2(x_out), num_ns)
        else:
            # Standard: all tokens are queries
            x_out = x + self.attn(self.norm1(x), attn_mask, num_ns, rope=rope)
            x_out = x_out + self.ffn(self.norm2(x_out), num_ns)

        return x_out


class PyramidStack(nn.Module):
    """
    Stack of OneTrans blocks with pyramid S-token query reduction.

    Layer l uses floor(S_max - l * (S_max - S_min) / (L-1)) S-token queries.
    NS tokens always fully query.
    Keys/Values cover the full sequence at every layer.
    """

    def __init__(self, config: OneTransConfig):
        super().__init__()
        self.config = config

        # Block ensemble: N parallel blocks per layer, averaged
        ensemble = config.block_ensemble
        if ensemble > 1:
            self.blocks = nn.ModuleList([
                nn.ModuleList([OneTransBlock(config) for _ in range(ensemble)])
                for _ in range(config.num_layers)
            ])
        else:
            self.blocks = nn.ModuleList(
                [OneTransBlock(config) for _ in range(config.num_layers)]
            )

        # Positional encoding
        self.rope = None
        if config.pos_encoding == "rope":
            self.rope = RotaryPositionEmbedding(
                dim=config.hidden_dim // config.num_heads,
                base=config.rope_base,
                max_len=config.total_max_seq_len + 64,
            )
        elif config.pos_encoding == "learnable":
            self.pos_emb = nn.Embedding(
                config.total_max_seq_len + 64, config.hidden_dim
            )

    def _build_causal_mask(
        self, num_ns: int, num_s: int, device: torch.device
    ) -> torch.Tensor:
        """
        Build attention mask based on config.mask_mode.

        Token order: [NS_0, ..., NS_{K-1}, S_0, ..., S_{L-1}]

        Modes:
          "causal4" (default):
            - S_i -> S_j where j <= i (causal among S)
            - S_i -> CANNOT see any NS token
            - NS_i -> ALL S tokens
            - NS_i -> NS_j where j <= i (causal among NS)
          "bimask":
            - S_i -> S_j where j <= i (causal among S)
            - S_i -> CAN see ALL NS tokens (key change)
            - NS_i -> ALL S + ALL NS tokens (fully open)
          "full":
            - All tokens see all tokens (ablation only)
        """
        N = num_ns + num_s
        mode = self.config.mask_mode

        if mode == "full":
            return torch.ones(N, N, dtype=torch.bool, device=device)

        mask = torch.zeros(N, N, dtype=torch.bool, device=device)

        if mode == "bimask":
            # NS: fully open (sees all NS + all S)
            mask[:num_ns, :] = True

            # S: can see all NS + causal among S
            mask[num_ns:, :num_ns] = True
            for i in range(num_s):
                si = num_ns + i
                mask[si, num_ns:si + 1] = True
        else:
            # "causal4" -- original 4-rule mask
            # NS-NS: causal
            for i in range(num_ns):
                mask[i, :i + 1] = True

            # NS-S: NS can see all S
            mask[:num_ns, num_ns:] = True

            # S-S: causal (S cannot see NS)
            for i in range(num_s):
                si = num_ns + i
                mask[si, num_ns:si + 1] = True

        return mask  # (N, N)

    def _get_pyramid_queries(
        self, layer_idx: int, num_ns: int, num_s: int
    ) -> torch.Tensor | None:
        """Get query indices for this layer's pyramid level."""
        if not self.config.pyramid or self.config.num_layers <= 1:
            return None

        L = self.config.num_layers
        S_max = num_s
        S_min = min(self.config.pyramid_min_seq_queries, S_max)

        # Linear interpolation of S-query count
        s_queries = max(S_min, S_max - layer_idx * (S_max - S_min) // (L - 1))

        if s_queries >= num_s:
            return None  # No reduction needed

        # Take the most recent s_queries S-tokens (they are already sorted recent-first)
        ns_indices = list(range(num_ns))
        s_indices = list(range(num_ns, num_ns + s_queries))
        return torch.tensor(ns_indices + s_indices, dtype=torch.long)

    def forward(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor,
        num_ns: int,
    ) -> torch.Tensor:
        """
        Args:
            tokens: (B, N, D)
            mask: (B, N) padding mask
            num_ns: NS token count
        Returns:
            (B, N_final, D) where N_final <= N due to pyramid
        """
        B, N, D = tokens.shape
        num_s = N - num_ns
        device = tokens.device

        # We maintain full KV but subset queries via pyramid
        # The causal mask is built once for the full sequence.
        full_causal_mask = self._build_causal_mask(num_ns, num_s, device)

        # Apply learnable positional embedding to S-tokens (additive)
        # RoPE is applied inside attention, not here
        if self.config.pos_encoding == "learnable":
            pos_ids = torch.arange(num_s, device=device)
            tokens = tokens.clone()
            tokens[:, num_ns:] = tokens[:, num_ns:] + self.pos_emb(pos_ids)

        x = tokens
        ensemble = self.config.block_ensemble
        for i, layer in enumerate(self.blocks):
            query_indices = self._get_pyramid_queries(i, num_ns, num_s)

            if query_indices is not None:
                query_indices = query_indices.to(device)
                # Subset the causal mask for these queries
                causal_sub = full_causal_mask[query_indices]  # (N_q, N)
                # Combine with padding mask: (1, N_q, N) & (B, 1, N) -> (B, N_q, N)
                layer_mask = causal_sub.unsqueeze(0) & mask.unsqueeze(1)
            else:
                # Full causal mask + padding
                layer_mask = full_causal_mask.unsqueeze(0) & mask.unsqueeze(1)  # (B, N, N)

            if ensemble > 1:
                # Run N parallel blocks, average outputs
                outs = [block(x, layer_mask, num_ns, query_indices, self.rope)
                        for block in layer]
                x_out = torch.stack(outs).mean(dim=0)
            else:
                x_out = layer(x, layer_mask, num_ns, query_indices, self.rope)

            if query_indices is not None:
                # Update only the queried positions, but for next layer
                # we need full KV -> reconstruct full tensor
                x_new = x.clone()
                x_new[:, query_indices] = x_out
                x = x_new
                # Update sequence length tracking for next pyramid level
                # (Pyramid reduces what we query, not what we store)
            else:
                x = x_out

        # Final output: return NS tokens + remaining S queries
        final_queries = self._get_pyramid_queries(
            self.config.num_layers - 1, num_ns, num_s
        )
        if final_queries is not None:
            return x[:, final_queries.to(device)]
        return x
