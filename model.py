"""PCVRHyFormer: A hybrid transformer model for post-click conversion rate prediction."""

import logging
import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, NamedTuple, Tuple, Optional, Union


class ModelInput(NamedTuple):
    user_int_feats: torch.Tensor
    item_int_feats: torch.Tensor
    user_dense_feats: torch.Tensor
    item_dense_feats: torch.Tensor
    user_int_missing_feats: torch.Tensor
    item_int_missing_feats: torch.Tensor
    user_dense_missing_feats: torch.Tensor
    timestamp: torch.Tensor
    seq_data: dict        # {domain: tensor [B, S, L]}
    seq_lens: dict        # {domain: tensor [B]}
    seq_time_buckets: dict  # {domain: tensor [B, L]}
    seq_time_feats: dict  # {domain: tensor [B, L, 12]} when enabled, else zeros
    attr_hit_feats: torch.Tensor  # (B, ATTR_HIT_DIM) or (B, 0) when disabled


# ═══════════════════════════════════════════════════════════════════════════════
# Rotary Position Embedding (RoPE)
# ═══════════════════════════════════════════════════════════════════════════════


class RotaryEmbedding(nn.Module):
    """Precomputes and caches RoPE cos/sin values.

    Attributes:
        dim: Rotary embedding dimension.
        max_seq_len: Maximum sequence length for cache.
        base: Base frequency for rotary encoding.
    """

    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        # Precompute inv_freq: (dim // 2,)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq, persistent=False)

        # Precompute cache
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, dtype=self.inv_freq.dtype, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)  # (seq_len, dim // 2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (seq_len, dim)
        self.register_buffer('cos_cached', emb.cos().unsqueeze(0), persistent=False)  # (1, seq_len, dim)
        self.register_buffer('sin_cached', emb.sin().unsqueeze(0), persistent=False)  # (1, seq_len, dim)

    def forward(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes cos/sin values for the given sequence length.

        Returns pre-computed slices from the cache. The cache is built once
        in __init__ with max_seq_len; no runtime expansion is performed so
        that the forward pass remains compatible with torch.compile().
        """
        cos = self.cos_cached[:, :seq_len, :].to(device)
        sin = self.sin_cached[:, :seq_len, :].to(device)
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Swaps and negates the first and second halves of the last dimension."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope_to_tensor(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Applies Rotary Position Embedding to a single tensor.

    Args:
        x: (B, num_heads, L, head_dim)
        cos: (1, L_max, head_dim) or (B, L, head_dim) for batch-specific positions.
        sin: Same shape as cos.

    Returns:
        Rotated tensor of shape (B, num_heads, L, head_dim).
    """
    L = x.shape[2]
    cos_ = cos[:, :L, :].unsqueeze(1)  # (*, 1, L, head_dim)
    sin_ = sin[:, :L, :].unsqueeze(1)
    return x * cos_ + rotate_half(x) * sin_


# ═══════════════════════════════════════════════════════════════════════════════
# HyFormer Basic Components
# ═══════════════════════════════════════════════════════════════════════════════


class SwiGLU(nn.Module):
    """SwiGLU activation: x1 * SiLU(x2)."""

    def __init__(self, d_model: int, hidden_mult: int = 4) -> None:
        super().__init__()
        hidden_dim = d_model * hidden_mult
        self.fc = nn.Linear(d_model, 2 * hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)
        x1, x2 = x.chunk(2, dim=-1)
        x = x1 * F.silu(x2)
        x = self.fc_out(x)
        return x


class RoPEMultiheadAttention(nn.Module):
    """Multi-head attention with Rotary Position Embedding support.

    Manually projects Q/K/V and reshapes for multi-head, then injects RoPE
    after projection and before dot-product. Uses F.scaled_dot_product_attention
    for efficient computation.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        rope_on_q: bool = True,
        use_hstu_u_gate: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.rope_on_q = rope_on_q
        self.use_hstu_u_gate = use_hstu_u_gate
        self.dropout = dropout

        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        if use_hstu_u_gate:
            self.attn_norm = nn.LayerNorm(d_model)
            self.W_u = nn.Linear(d_model, d_model)
            nn.init.zeros_(self.W_u.weight)
            nn.init.constant_(self.W_u.bias, 1.0)
        else:
            self.W_g = nn.Linear(d_model, d_model)
            nn.init.zeros_(self.W_g.weight)
            nn.init.constant_(self.W_g.bias, 1.0)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        q_rope_cos: Optional[torch.Tensor] = None,
        q_rope_sin: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> tuple:
        """Computes multi-head attention with optional RoPE.

        Args:
            query: (B, Lq, D)
            key: (B, Lk, D)
            value: (B, Lk, D)
            key_padding_mask: (B, Lk), True indicates padding positions.
            attn_mask: (Lq, Lk) or (B*num_heads, Lq, Lk), additive mask.
            rope_cos: (1, L, head_dim), RoPE for KV side (also used for Q
                unless q_rope_* is provided).
            rope_sin: Same shape as rope_cos.
            q_rope_cos: (B, Lq, head_dim) or (1, Lq, head_dim), Q-specific
                RoPE for cross-attention with gathered positions.
            q_rope_sin: Same shape as q_rope_cos.
            need_weights: Compatibility parameter, not used.

        Returns:
            Tuple of (output, None).
        """
        B, Lq, _ = query.shape
        Lk = key.shape[1]

        # 1. Linear projection
        Q = self.W_q(query)  # (B, Lq, D)
        K = self.W_k(key)    # (B, Lk, D)
        V = self.W_v(value)  # (B, Lk, D)

        # 2. Reshape to (B, num_heads, L, head_dim)
        Q = Q.view(B, Lq, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)

        # 3. Apply RoPE independently to Q and K
        if rope_cos is not None and rope_sin is not None:
            # K always uses rope_cos/rope_sin (KV-side positional encoding)
            K = apply_rope_to_tensor(K, rope_cos, rope_sin)

            if self.rope_on_q:
                # Q side: prefer dedicated q_rope_cos/sin (top_k positions in LongerEncoder cross-attn)
                q_cos = q_rope_cos if q_rope_cos is not None else rope_cos
                q_sin = q_rope_sin if q_rope_sin is not None else rope_sin
                Q = apply_rope_to_tensor(Q, q_cos, q_sin)

        # 4. Convert key_padding_mask to SDPA format
        sdpa_attn_mask = None
        if key_padding_mask is not None:
            # key_padding_mask: (B, Lk), True = padding
            # SDPA expects (B, 1, 1, Lk) bool mask, True = attend
            sdpa_attn_mask = ~key_padding_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, Lk)
            sdpa_attn_mask = sdpa_attn_mask.expand(B, self.num_heads, Lq, Lk)

        if attn_mask is not None:
            # attn_mask: additive float mask (Lq, Lk), -inf means do not attend
            # Convert to bool: positions that are not -inf are True
            bool_attn = (attn_mask == 0)  # (Lq, Lk)
            bool_attn = bool_attn.unsqueeze(0).unsqueeze(0).expand(B, self.num_heads, Lq, Lk)
            if sdpa_attn_mask is not None:
                sdpa_attn_mask = sdpa_attn_mask & bool_attn
            else:
                sdpa_attn_mask = bool_attn

        # 5. Scaled Dot-Product Attention
        dropout_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            Q, K, V,
            attn_mask=sdpa_attn_mask,
            dropout_p=dropout_p,
        )  # (B, num_heads, Lq, head_dim)

        # Replace NaN from all-padding softmax with 0 (zero vectors preserve original input via residual)
        out = torch.nan_to_num(out, nan=0.0)

        # 6. Reshape back and output projection
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        if self.use_hstu_u_gate:
            U = F.silu(self.W_u(query))
            out = self.attn_norm(out) * U
        else:
            G = self.W_g(query)
            out = out * torch.sigmoid(G)
        out = self.W_o(out)

        return out, None


class CrossAttention(nn.Module):
    """Cross-attention module.

    Query comes from global tokens (Q tokens), Key/Value comes from sequence
    tokens. Only applies RoPE to KV side (rope_on_q=False).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        ln_mode: str = 'pre',
        use_hstu_u_gate: bool = False,
    ) -> None:
        super().__init__()
        self.ln_mode = ln_mode

        self.attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=False,
            use_hstu_u_gate=use_hstu_u_gate,
        )

        if ln_mode in ['pre', 'post']:
            self.norm_q = nn.LayerNorm(d_model)
            self.norm_kv = nn.LayerNorm(d_model)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Computes cross-attention between query tokens and sequence tokens.

        Args:
            query: (B, Nq, D), query tokens.
            key_value: (B, L, D), sequence tokens.
            key_padding_mask: (B, L), True indicates padding positions.
            rope_cos: (1, L, head_dim), KV-side RoPE cosine values.
            rope_sin: (1, L, head_dim), KV-side RoPE sine values.

        Returns:
            Output tensor of shape (B, Nq, D).
        """
        residual = query

        if self.ln_mode == 'pre':
            query = self.norm_q(query)
            key_value = self.norm_kv(key_value)

        out, _ = self.attn(
            query=query,
            key=key_value,
            value=key_value,
            key_padding_mask=key_padding_mask,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
        )

        out = residual + out

        if self.ln_mode == 'post':
            out = self.norm_q(out)

        return out


class RankMixerBlock(nn.Module):
    """HyFormer Query Boosting block.

    Performs three steps:
    1. Token Mixing: Parameter-free tensor reshaping.
    2. Per-token FFN: Shared-parameter feedforward network.
    3. Residual connection: Q_boost = Q + Q_e.

    Constraint: d_model must be divisible by n_total in 'full' mode.
    """

    def __init__(
        self,
        d_model: int,
        n_total: int,  # T = Nq + Nns
        hidden_mult: int = 4,
        dropout: float = 0.0,
        mode: str = 'full'  # 'full' | 'ffn_only' | 'none'
    ) -> None:
        super().__init__()
        self.T = n_total
        self.D = d_model
        self.mode = mode

        if mode == 'none':
            # Pure identity mapping, no submodules created
            return

        if mode == 'full':
            if d_model % n_total != 0:
                raise ValueError(
                    f"d_model={d_model} must be divisible by T={n_total} for token mixing."
                )
            self.d_sub = d_model // n_total

        # Per-token FFN (shared parameters) — used by both 'full' and 'ffn_only'
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * hidden_mult)
        self.fc2 = nn.Linear(d_model * hidden_mult, d_model)
        self.dropout = nn.Dropout(dropout)
        # Post-LN after residual to stabilize stacked block outputs
        self.post_norm = nn.LayerNorm(d_model)

    def token_mixing(self, Q: torch.Tensor) -> torch.Tensor:
        """Performs parameter-free token mixing via reshape and transpose.

        Steps:
        1. Splits channels into T subspaces: (B, T, D) -> (B, T, T, d_sub).
        2. Swaps token and subspace axes: (B, token, h, d_sub) -> (B, h, token, d_sub).
        3. Flattens back: (B, T, D).

        Args:
            Q: (B, T, D)

        Returns:
            Mixed tensor of shape (B, T, D).
        """
        B, T, D = Q.shape

        # (B, T, D) -> (B, T, T, d_sub)
        Q_split = Q.view(B, T, self.T, self.d_sub)

        # (B, token, h, d_sub) -> (B, h, token, d_sub)
        Q_rewired = Q_split.transpose(1, 2).contiguous()

        # (B, T, T, d_sub) -> (B, T, D)
        Q_hat = Q_rewired.view(B, T, D)
        return Q_hat

    def forward(self, Q: torch.Tensor) -> torch.Tensor:
        """Applies query boosting: token mixing, FFN, and residual connection.

        Args:
            Q: (B, T, D) where T = Nq + Nns.

        Returns:
            Boosted tensor of shape (B, T, D).
        """
        if self.mode == 'none':
            return Q

        # Token Mixing (parameter-free rewire) or identity
        if self.mode == 'full':
            Q_hat = self.token_mixing(Q)
        else:  # 'ffn_only'
            Q_hat = Q

        # Per-token FFN
        x = self.norm(Q_hat)
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        Q_e = self.fc2(x)

        # Residual from original Q
        Q_boost = Q + Q_e
        Q_boost = self.post_norm(Q_boost)
        return Q_boost


class MultiSeqQueryGenerator(nn.Module):
    """Multi-sequence query generation module.

    Generates Q tokens independently for each sequence:
    For each sequence i:
        GlobalInfo_i = Concat(F1..FM, MeanPool(Seq_i))
        Q_i = [FFN_{i,1}(GlobalInfo_i), ..., FFN_{i,N}(GlobalInfo_i)]
    """

    def __init__(
        self,
        d_model: int,
        num_ns: int,
        num_queries: int,
        num_sequences: int,
        hidden_mult: int = 4
    ) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.num_sequences = num_sequences
        self.d_model = d_model

        global_info_dim = (num_ns + 1) * d_model

        # LayerNorm on global_info to prevent gradient explosion from large-dim concat
        self.global_info_norm = nn.LayerNorm(global_info_dim)

        # Each sequence has N independent FFNs
        self.query_ffns_per_seq = nn.ModuleList([
            nn.ModuleList([
                nn.Sequential(
                    nn.Linear(global_info_dim, d_model * hidden_mult),
                    nn.SiLU(),
                    nn.Linear(d_model * hidden_mult, d_model),
                    nn.LayerNorm(d_model),
                )
                for _ in range(num_queries)
            ])
            for _ in range(num_sequences)
        ])

    def forward(
        self,
        ns_tokens: torch.Tensor,
        seq_tokens_list: list,
        seq_padding_masks: list
    ) -> list:
        """Generates query tokens for each sequence.

        Args:
            ns_tokens: (B, M, D), shared NS tokens.
            seq_tokens_list: List of (B, L_i, D) tensors, length S.
            seq_padding_masks: List of (B, L_i) masks, length S. True
                indicates padding.

        Returns:
            List of (B, Nq, D) query token tensors, length S.
        """
        B = ns_tokens.shape[0]
        ns_flat = ns_tokens.view(B, -1)  # (B, M*D)

        q_tokens_list = []
        for i in range(self.num_sequences):
            # MeanPool(Seq_i)
            valid_mask = ~seq_padding_masks[i]  # True = valid
            valid_mask_expanded = valid_mask.unsqueeze(-1).float()  # (B, L_i, 1)
            seq_sum = (seq_tokens_list[i] * valid_mask_expanded).sum(dim=1)  # (B, D)
            seq_count = valid_mask_expanded.sum(dim=1).clamp(min=1)  # (B, 1)
            seq_pooled = seq_sum / seq_count  # (B, D)

            # GlobalInfo_i = Concat(NS_flat, seq_pooled_i)
            global_info = torch.cat([ns_flat, seq_pooled], dim=-1)  # (B, (M+1)*D)
            global_info = self.global_info_norm(global_info)

            # Generate N query tokens
            queries = [ffn(global_info) for ffn in self.query_ffns_per_seq[i]]
            q_tokens = torch.stack(queries, dim=1)  # (B, Nq, D)
            q_tokens_list.append(q_tokens)

        return q_tokens_list


# ═══════════════════════════════════════════════════════════════════════════════
# Sequence Encoders
# ═══════════════════════════════════════════════════════════════════════════════


class SwiGLUEncoder(nn.Module):
    """Efficient attention-free sequence encoder.

    Structure: x + Dropout(SwiGLU(LN(x))).
    """

    def __init__(
        self,
        d_model: int,
        hidden_mult: int = 4,
        dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.swiglu = SwiGLU(d_model, hidden_mult)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        **kwargs
    ) -> torch.Tensor:
        """Applies the SwiGLU encoder with residual connection.

        Args:
            x: (B, L, D)
            key_padding_mask: (B, L), True indicates padding. Not used by
                this encoder variant.
            **kwargs: Absorbs rope_cos/rope_sin and other unused parameters.

        Returns:
            Tuple of (output tensor of shape (B, L, D), key_padding_mask).
        """
        residual = x
        x = self.norm(x)
        x = self.swiglu(x)
        x = self.dropout(x)
        x = residual + x
        return x, key_padding_mask


class TransformerEncoder(nn.Module):
    """High-capacity sequence encoder with self-attention and RoPE.

    Structure: Standard Transformer Encoder Layer (Pre-LN).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        hidden_mult: int = 4,
        dropout: float = 0.0,
        use_hstu_u_gate: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.self_attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=True,
            use_hstu_u_gate=use_hstu_u_gate,
        )

        hidden_dim = d_model * hidden_mult
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout)
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Applies one Transformer encoder layer.

        Args:
            x: (B, L, D)
            key_padding_mask: (B, L), True indicates padding positions.
            rope_cos: (1, L, head_dim), RoPE cosine values.
            rope_sin: (1, L, head_dim), RoPE sine values.

        Returns:
            Tuple of (output tensor of shape (B, L, D), key_padding_mask).
        """
        # Self-Attention (Pre-LN) with RoPE
        residual = x
        x = self.norm1(x)
        x, _ = self.self_attn(
            query=x,
            key=x,
            value=x,
            key_padding_mask=key_padding_mask,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
        )
        x = residual + x

        # FFN (Pre-LN)
        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = residual + x

        return x, key_padding_mask

class LongerEncoder(nn.Module):
    """Top-K compressed sequence encoder.

    Adapts behavior based on input length:
    - L > top_k (first MultiSeqHyFormerBlock): Cross Attention.
      Q = latest top_k tokens, K/V = all seq tokens -> output (B, top_k, D).
    - L <= top_k (subsequent MultiSeqHyFormerBlocks): Self Attention.
      Q = K = V = top_k tokens -> output (B, top_k, D).

    Causal mask is only applied among top_k tokens (self-attention layers);
    the first cross-attention layer does not use a causal mask since Q and K
    have different lengths.

    Returns (output, new_key_padding_mask) so downstream can update the mask.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        top_k: int = 50,
        hidden_mult: int = 4,
        dropout: float = 0.0,
        causal: bool = False,
        use_hstu_u_gate: bool = False,
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.causal = causal

        # Pre-LN for attention
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)

        # Shared RoPEMHA for both cross and self attention
        self.attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=True,
            use_hstu_u_gate=use_hstu_u_gate,
        )

        # FFN (Pre-LN + residual)
        self.ffn_norm = nn.LayerNorm(d_model)
        hidden_dim = d_model * hidden_mult
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout)
        )

    def _gather_top_k(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Selects the latest top_k valid tokens from each sample.

        Args:
            x: (B, L, D)
            key_padding_mask: (B, L), True indicates padding.

        Returns:
            top_k_tokens: (B, top_k, D)
            new_padding_mask: (B, top_k), True indicates padding.
            position_indices: (B, top_k), original position index for each
                selected token, used for Q-side RoPE.
        """
        B, L, D = x.shape
        device = x.device

        # Valid lengths per sample
        valid_len = (~key_padding_mask).sum(dim=1)  # (B,)

        # Start position for each sample: max(valid_len - top_k, 0)
        actual_k = torch.clamp(valid_len, max=self.top_k)  # (B,)
        start_pos = valid_len - actual_k  # (B,)

        # Build gather indices: (B, top_k)
        offsets = torch.arange(self.top_k, device=device).unsqueeze(0).expand(B, -1)  # (B, top_k)
        indices = start_pos.unsqueeze(1) + offsets  # (B, top_k)

        # For samples with valid_len < top_k, early indices may exceed valid range;
        # clamp to [0, L-1] and handle via mask below
        indices = torch.clamp(indices, min=0, max=L - 1)

        # Gather: (B, top_k, D)
        indices_expanded = indices.unsqueeze(-1).expand(-1, -1, D)  # (B, top_k, D)
        top_k_tokens = torch.gather(x, dim=1, index=indices_expanded)

        # New padding mask: first (top_k - actual_k) positions are padding
        new_valid_len = actual_k  # (B,)
        pad_count = self.top_k - new_valid_len  # (B,)
        pos_indices = torch.arange(self.top_k, device=device).unsqueeze(0)  # (1, top_k)
        new_padding_mask = pos_indices < pad_count.unsqueeze(1)  # (B, top_k)

        # Zero out tokens at padding positions
        top_k_tokens = top_k_tokens * (~new_padding_mask).unsqueeze(-1).float()

        # position_indices for Q-side RoPE
        position_indices = indices  # (B, top_k)

        return top_k_tokens, new_padding_mask, position_indices

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Applies the LongerEncoder with adaptive cross/self attention.

        Args:
            x: (B, L, D), sequence tokens.
            key_padding_mask: (B, L), True indicates padding.
            rope_cos: (1, L, head_dim), RoPE cosine values (length must cover
                original sequence length L).
            rope_sin: (1, L, head_dim), RoPE sine values.

        Returns:
            output: (B, top_k, D), compressed sequence.
            new_key_padding_mask: (B, top_k), updated padding mask.
        """
        B, L, D = x.shape

        if L > self.top_k:
            # === Cross Attention mode (first MultiSeqHyFormerBlock) ===
            # 1. Extract latest top_k tokens as query
            q, new_mask, q_pos_indices = self._gather_top_k(x, key_padding_mask)

            # 2. Pre-LN
            q_normed = self.norm_q(q)
            kv_normed = self.norm_kv(x)

            # 3. Build Q-side RoPE cos/sin by gathering from global cos/sin at top_k positions
            q_rope_cos = None
            q_rope_sin = None
            if rope_cos is not None and rope_sin is not None:
                # rope_cos: (1, L_max, head_dim), q_pos_indices: (B, top_k)
                head_dim = rope_cos.shape[2]
                # Expand to batch dimension
                cos_expanded = rope_cos.expand(B, -1, -1)  # (B, L_max, head_dim)
                sin_expanded = rope_sin.expand(B, -1, -1)
                idx = q_pos_indices.unsqueeze(-1).expand(-1, -1, head_dim)  # (B, top_k, head_dim)
                q_rope_cos = torch.gather(cos_expanded, 1, idx)  # (B, top_k, head_dim)
                q_rope_sin = torch.gather(sin_expanded, 1, idx)

            # 4. Cross Attention (no causal mask since Q and K have different lengths)
            attn_out, _ = self.attn(
                query=q_normed,
                key=kv_normed,
                value=kv_normed,
                key_padding_mask=key_padding_mask,  # Original (B, L) mask
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                q_rope_cos=q_rope_cos,
                q_rope_sin=q_rope_sin,
            )
            out = q + attn_out  # Residual based on q
        else:
            # === Self Attention mode (subsequent MultiSeqHyFormerBlocks) ===
            new_mask = key_padding_mask

            # Pre-LN (Q and KV share norm_q)
            x_normed = self.norm_q(x)

            # Causal mask
            attn_mask = None
            if self.causal:
                attn_mask = nn.Transformer.generate_square_subsequent_mask(
                    L, device=x.device
                )

            attn_out, _ = self.attn(
                query=x_normed,
                key=x_normed,
                value=x_normed,
                key_padding_mask=key_padding_mask,
                attn_mask=attn_mask,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
            )
            out = x + attn_out

        # FFN (Pre-LN + residual)
        residual = out
        out = self.ffn_norm(out)
        out = self.ffn(out)
        out = residual + out

        return out, new_mask


def create_sequence_encoder(
    encoder_type: str,
    d_model: int,
    num_heads: int = 4,
    hidden_mult: int = 4,
    dropout: float = 0.0,
    top_k: int = 50,
    causal: bool = False,
    use_hstu_u_gate: bool = False,
) -> nn.Module:
    """Creates a sequence encoder of the specified type.

    Args:
        encoder_type: One of 'swiglu', 'transformer', or 'longer'.
        d_model: Model dimension.
        num_heads: Number of attention heads (used by transformer/longer).
        hidden_mult: FFN expansion multiplier.
        dropout: Dropout rate.
        top_k: Compression length for LongerEncoder (only used by longer).
        causal: Whether to use causal mask in LongerEncoder (only used by
            longer).

    Returns:
        A sequence encoder module.
    """
    if encoder_type == 'swiglu':
        return SwiGLUEncoder(d_model, hidden_mult, dropout)
    elif encoder_type == 'transformer':
        return TransformerEncoder(
            d_model, num_heads, hidden_mult, dropout, use_hstu_u_gate)
    elif encoder_type == 'longer':
        return LongerEncoder(
            d_model, num_heads, top_k, hidden_mult, dropout, causal,
            use_hstu_u_gate)
    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}")


# ═══════════════════════════════════════════════════════════════════════════════
# HyFormer Blocks
# ═══════════════════════════════════════════════════════════════════════════════


class MultiSeqHyFormerBlock(nn.Module):
    """Multi-sequence HyFormer block.

    Each of the S sequences independently performs Sequence Evolution and
    Query Decoding, then all Q tokens and shared NS tokens are merged for
    joint Query Boosting.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_queries: int,
        num_ns: int,
        num_sequences: int,
        seq_encoder_type: str = 'swiglu',
        hidden_mult: int = 4,
        dropout: float = 0.0,
        top_k: int = 50,
        causal: bool = False,
        rank_mixer_mode: str = 'full',
        use_hstu_u_gate: bool = False,
        use_rankmixer_token_gate: bool = False,
    ) -> None:
        super().__init__()
        self.num_sequences = num_sequences
        self.num_queries = num_queries
        self.num_ns = num_ns
        self.use_rankmixer_token_gate = use_rankmixer_token_gate

        # Independent sequence encoder per sequence
        self.seq_encoders = nn.ModuleList([
            create_sequence_encoder(
                encoder_type=seq_encoder_type,
                d_model=d_model,
                num_heads=num_heads,
                hidden_mult=hidden_mult,
                dropout=dropout,
                top_k=top_k,
                causal=causal,
                use_hstu_u_gate=use_hstu_u_gate,
            )
            for _ in range(num_sequences)
        ])

        # Independent cross-attention per sequence
        self.cross_attns = nn.ModuleList([
            CrossAttention(
                d_model=d_model,
                num_heads=num_heads,
                dropout=dropout,
                ln_mode='pre',
                use_hstu_u_gate=use_hstu_u_gate,
            )
            for _ in range(num_sequences)
        ])

        if use_rankmixer_token_gate:
            self.rankmixer_token_gate_norm = nn.LayerNorm(d_model)
            self.rankmixer_token_gate = nn.Linear(d_model, d_model)
            self.rankmixer_token_gate_scale = nn.Parameter(torch.tensor(0.0))
            nn.init.zeros_(self.rankmixer_token_gate.weight)
            nn.init.constant_(self.rankmixer_token_gate.bias, 1.0)

        # RankMixer: input token count = Nq * S + Nns
        n_total = num_queries * num_sequences + num_ns
        self.mixer = RankMixerBlock(
            d_model=d_model,
            n_total=n_total,
            hidden_mult=hidden_mult,
            dropout=dropout,
            mode=rank_mixer_mode
        )

    def forward(
        self,
        q_tokens_list: list,
        ns_tokens: torch.Tensor,
        seq_tokens_list: list,
        seq_padding_masks: list,
        rope_cos_list: Optional[List[torch.Tensor]] = None,
        rope_sin_list: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[list, torch.Tensor, list, list]:
        """Processes one multi-sequence HyFormer block step.

        Args:
            q_tokens_list: List of (B, Nq, D) tensors, length S.
            ns_tokens: (B, Nns, D)
            seq_tokens_list: List of (B, L_i, D) tensors, length S.
            seq_padding_masks: List of (B, L_i) masks, length S.
            rope_cos_list: List of (1, L_i, head_dim) tensors, length S.
            rope_sin_list: List of (1, L_i, head_dim) tensors, length S.

        Returns:
            A tuple (next_q_list, next_ns, next_seq_list, next_masks), where
            next_q_list is a list of (B, Nq, D) updated query tensors,
            next_ns is (B, Nns, D) updated non-sequence tokens,
            next_seq_list is a list of (B, L_i', D) encoded sequence tensors,
            and next_masks is a list of (B, L_i') updated padding masks.
        """
        S = self.num_sequences
        Nq = self.num_queries

        # 1. Independent Sequence Evolution per sequence
        next_seqs = []
        next_masks = []
        for i in range(S):
            rc = rope_cos_list[i] if rope_cos_list is not None else None
            rs = rope_sin_list[i] if rope_sin_list is not None else None
            result = self.seq_encoders[i](
                seq_tokens_list[i], seq_padding_masks[i],
                rope_cos=rc, rope_sin=rs,
            )
            next_seq_i, mask_i = result
            next_seqs.append(next_seq_i)
            next_masks.append(mask_i)

        # 2. Independent Query Decoding per sequence
        decoded_qs = []
        for i in range(S):
            rc = rope_cos_list[i] if rope_cos_list is not None else None
            rs = rope_sin_list[i] if rope_sin_list is not None else None
            decoded_q_i = self.cross_attns[i](
                q_tokens_list[i], next_seqs[i], next_masks[i],
                rope_cos=rc, rope_sin=rs,
            )
            decoded_qs.append(decoded_q_i)

        # 3. Token Fusion: concatenate all decoded_q + ns_tokens
        combined = torch.cat(decoded_qs + [ns_tokens], dim=1)  # (B, Nq*S + Nns, D)
        if self.use_rankmixer_token_gate:
            gate = F.silu(self.rankmixer_token_gate(
                self.rankmixer_token_gate_norm(combined)))
            combined = combined + self.rankmixer_token_gate_scale * gate * combined

        # 4. Query Boosting
        boosted = self.mixer(combined)  # (B, Nq*S + Nns, D)

        # 5. Split back into per-sequence Q and NS
        next_q_list = []
        offset = 0
        for i in range(S):
            next_q_list.append(boosted[:, offset:offset + Nq, :])
            offset += Nq
        next_ns = boosted[:, offset:, :]

        return next_q_list, next_ns, next_seqs, next_masks


# ═══════════════════════════════════════════════════════════════════════════════
# PCVRHyFormer Main Model
# ═══════════════════════════════════════════════════════════════════════════════


class GroupNSTokenizer(nn.Module):
    """NS tokenizer used by ns_tokenizer_type='group'.

    Groups discrete features by fid, applies shared embedding with mean
    pooling per multi-valued feature, then projects each group to a single
    NS token (one token per group).
    """

    def __init__(self, feature_specs: List[Tuple[int, int, int]],
                 groups: List[List[int]], emb_dim: int, d_model: int,
                 emb_skip_threshold: int = 0) -> None:
        super().__init__()
        self.feature_specs = feature_specs
        self.groups = groups
        self.emb_dim = emb_dim
        self.emb_skip_threshold = emb_skip_threshold

        # One embedding table per fid (None if skipped by emb_skip_threshold
        # or if vocab_size <= 0 / no vocab info).
        embs = []
        for vs, offset, length in feature_specs:
            skip = int(vs) <= 0 or (emb_skip_threshold > 0 and int(vs) > emb_skip_threshold)
            if skip:
                embs.append(None)
            else:
                embs.append(nn.Embedding(int(vs) + 1, emb_dim, padding_idx=0))
        self.embs = nn.ModuleList([e for e in embs if e is not None])
        # Map from fid index to position in self.embs (or -1 if filtered)
        self._emb_index = []
        real_idx = 0
        for e in embs:
            if e is not None:
                self._emb_index.append(real_idx)
                real_idx += 1
            else:
                self._emb_index.append(-1)

        # Per-group projection: num_fids_in_group * emb_dim -> d_model (with LayerNorm)
        self.group_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(len(group) * emb_dim, d_model),
                nn.LayerNorm(d_model),
            )
            for group in groups
        ])

    def forward(self, int_feats: torch.Tensor) -> torch.Tensor:
        """Embeds and projects grouped discrete features into NS tokens.

        Args:
            int_feats: (B, total_int_dim), concatenated integer features.

        Returns:
            Tokens of shape (B, num_groups, D).
        """
        tokens = []
        for group, proj in zip(self.groups, self.group_projs):
            fid_embs = []
            for fid_idx in group:
                vs, offset, length = self.feature_specs[fid_idx]
                emb_real_idx = self._emb_index[fid_idx]
                if emb_real_idx == -1:
                    # Filtered high-cardinality feature: output zero vector
                    fid_emb = int_feats.new_zeros(int_feats.shape[0], self.emb_dim)
                else:
                    emb_layer = self.embs[emb_real_idx]
                    if length == 1:
                        # Single-value feature: direct lookup
                        fid_emb = emb_layer(int_feats[:, offset].long())  # (B, emb_dim)
                    else:
                        # Multi-value feature: lookup then mean pooling (ignoring padding=0)
                        vals = int_feats[:, offset:offset + length].long()  # (B, length)
                        emb_all = emb_layer(vals)  # (B, length, emb_dim)
                        mask = (vals != 0).float().unsqueeze(-1)  # (B, length, 1)
                        count = mask.sum(dim=1).clamp(min=1)  # (B, 1)
                        fid_emb = (emb_all * mask).sum(dim=1) / count  # (B, emb_dim)
                fid_embs.append(fid_emb)
            cat_emb = torch.cat(fid_embs, dim=-1)  # (B, num_fids*emb_dim)
            tokens.append(F.silu(proj(cat_emb)).unsqueeze(1))  # (B, 1, D)
        return torch.cat(tokens, dim=1)  # (B, num_groups, D)


class RankMixerNSTokenizer(nn.Module):
    """NS Tokenizer following the RankMixer paper's approach.

    All group embedding vectors are concatenated into a single long vector,
    then equally split into num_ns_tokens segments, each projected to d_model.
    This allows num_ns_tokens to be chosen freely (independent of group count).
    """

    def __init__(
        self,
        feature_specs: List[Tuple[int, int, int]],
        groups: List[List[int]],
        emb_dim: int,
        d_model: int,
        num_ns_tokens: int,
        emb_skip_threshold: int = 0,
        fid_order_mode: str = 'default',
        fid_order_seed: int = 42,
        tokenizer_name: str = 'ns',
    ) -> None:
        """Initializes RankMixerNSTokenizer.

        Args:
            feature_specs: [(vocab_size, offset, length), ...] per feature.
            groups: List of feature index groups (defines semantic ordering).
            emb_dim: Embedding dimension per feature.
            d_model: Output token dimension.
            num_ns_tokens: Number of NS tokens to produce (T segments).
            emb_skip_threshold: Skip embedding for features with vocab > threshold.
            fid_order_mode: How to order fids inside the concat-then-split flow:
                'default' = preserve the order in ``groups`` (legacy behavior);
                'random' = deterministic random permutation seeded by
                ``fid_order_seed``;
                'semantic' = sort by fid index so adjacent schema slots stay
                adjacent inside each chunk (boosts intra-chunk semantic locality).
            fid_order_seed: Random seed for ``random`` mode (ignored otherwise).
            tokenizer_name: Logging label only (e.g. ``user_ns``/``item_ns``).
        """
        super().__init__()
        self.feature_specs = feature_specs
        self.groups = groups
        self.emb_dim = emb_dim
        self.num_ns_tokens = num_ns_tokens
        self.emb_skip_threshold = emb_skip_threshold
        self.fid_order_mode = fid_order_mode
        self.fid_order_seed = fid_order_seed

        # One embedding table per fid (None if skipped by emb_skip_threshold
        # or if vocab_size <= 0 / no vocab info).
        embs = []
        for vs, offset, length in feature_specs:
            skip = int(vs) <= 0 or (emb_skip_threshold > 0 and int(vs) > emb_skip_threshold)
            if skip:
                embs.append(None)
            else:
                embs.append(nn.Embedding(int(vs) + 1, emb_dim, padding_idx=0))
        self.embs = nn.ModuleList([e for e in embs if e is not None])
        # Map from fid index to position in self.embs (or -1 if filtered)
        self._emb_index = []
        real_idx = 0
        for e in embs:
            if e is not None:
                self._emb_index.append(real_idx)
                real_idx += 1
            else:
                self._emb_index.append(-1)

        # Compute total embedding dim: sum of all fids across all groups
        total_num_fids = sum(len(g) for g in groups)
        total_emb_dim = total_num_fids * emb_dim

        # Pad total_emb_dim to be divisible by num_ns_tokens
        self.chunk_dim = math.ceil(total_emb_dim / num_ns_tokens)
        self.padded_total_dim = self.chunk_dim * num_ns_tokens
        self._pad_size = self.padded_total_dim - total_emb_dim

        # Build the fid emission order. The legacy 'default' path walks groups
        # in the given order, which is the only behavior validated by every
        # prior experiment. The two new modes only reorder the emission
        # sequence; they do not change which fids are emitted or how many
        # tokens are produced.
        default_order: List[int] = [fid_idx for group in groups for fid_idx in group]
        if fid_order_mode == 'default':
            emit_order = list(default_order)
        elif fid_order_mode == 'random':
            rng = random.Random(fid_order_seed)
            emit_order = list(default_order)
            rng.shuffle(emit_order)
        elif fid_order_mode == 'semantic':
            emit_order = sorted(default_order)
        else:
            raise ValueError(
                f"Unknown fid_order_mode: {fid_order_mode!r}. "
                f"Expected one of: 'default', 'random', 'semantic'."
            )
        self._fid_emit_order: List[int] = emit_order

        # Per-chunk projection: chunk_dim -> d_model with LayerNorm
        self.token_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.chunk_dim, d_model),
                nn.LayerNorm(d_model),
            )
            for _ in range(num_ns_tokens)
        ])

        logging.info(
            f"RankMixerNSTokenizer[{tokenizer_name}]: {total_num_fids} fids, "
            f"total_emb_dim={total_emb_dim}, chunk_dim={self.chunk_dim}, "
            f"num_ns_tokens={num_ns_tokens}, pad={self._pad_size}, "
            f"fid_order_mode={fid_order_mode}, "
            f"fid_order_seed={fid_order_seed if fid_order_mode == 'random' else 'n/a'}"
        )

    def forward(self, int_feats: torch.Tensor) -> torch.Tensor:
        """Embeds all features, concatenates, splits, and projects.

        Args:
            int_feats: (B, total_int_dim) concatenated integer features.

        Returns:
            (B, num_ns_tokens, d_model) tensor.
        """
        # 1. Embed all fids in the configured emission order → flat cat.
        # The order is determined once at __init__ from fid_order_mode and
        # is independent of self.groups so that 'random'/'semantic' modes
        # can override the legacy group walk without touching downstream
        # consumers of self.groups.
        all_embs = []
        for fid_idx in self._fid_emit_order:
            vs, offset, length = self.feature_specs[fid_idx]
            emb_real_idx = self._emb_index[fid_idx]
            if emb_real_idx == -1:
                fid_emb = int_feats.new_zeros(int_feats.shape[0], self.emb_dim)
            else:
                emb_layer = self.embs[emb_real_idx]
                if length == 1:
                    fid_emb = emb_layer(int_feats[:, offset].long())
                else:
                    vals = int_feats[:, offset:offset + length].long()
                    emb_all = emb_layer(vals)
                    mask = (vals != 0).float().unsqueeze(-1)
                    count = mask.sum(dim=1).clamp(min=1)
                    fid_emb = (emb_all * mask).sum(dim=1) / count
            all_embs.append(fid_emb)

        cat_emb = torch.cat(all_embs, dim=-1)  # (B, total_emb_dim)

        # 2. Pad if needed
        if self._pad_size > 0:
            cat_emb = F.pad(cat_emb, (0, self._pad_size))  # (B, padded_total_dim)

        # 3. Split into num_ns_tokens chunks and project each
        chunks = cat_emb.split(self.chunk_dim, dim=-1)  # list of (B, chunk_dim)
        tokens = []
        for chunk, proj in zip(chunks, self.token_projs):
            tokens.append(F.silu(proj(chunk)).unsqueeze(1))  # (B, 1, d_model)

        return torch.cat(tokens, dim=1)  # (B, num_ns_tokens, d_model)


class UEPairFusion(nn.Module):
    """Element-wise (int, dense) pair fusion for user_*_feats_{62-66, 89-91}.

    Official schema description::

        user_int_feats_62:   [1, 2, 3]
        user_dense_feats_62: [10.5, 20, 15.5]

    The two arrays are aligned element by element: ``int[i]`` is a category
    id, ``dense[i]`` is a per-element statistic for that exact category
    (dwell time, score, probability, ...). The default model treats the int
    side (RankMixerNSTokenizer) and dense side (DenseGroupProjector) as two
    independent groups, so the per-position coupling has to be learned
    implicitly through the backbone.

    This module fuses them explicitly per position::

        for pair fid (62..66, 89..91):
            int_emb[i] = Embedding[fid](int_vals[i])            # (B, L, emb_dim)
            dense[i]   = signed_log1p(dense_vals[i]) if fid in LOG1P_FIDS
                         else dense_vals[i]
            stat[i]    = SiLU(Linear(1, emb_dim)(dense[i]))     # (B, L, emb_dim)
            gate[i]    = sigmoid(Linear(2*emb_dim, emb_dim)
                                 (concat(int_emb[i], stat[i]))) # (B, L, emb_dim)
            fused[i]   = gate[i] * int_emb[i]
                         + (1 - gate[i]) * stat[i]
        pair_repr = masked_mean(fused over i where int_vals[i] != 0)

    All pairs are concatenated and projected to one d_model vector that is
    added onto ``user_dense_tok``. The caller is expected to zero out the
    paired int/dense columns in the regular NS / dense paths to avoid
    double counting; see ``PCVRHyFormer._build_ns_and_seq_tokens``.

    Initialization: because the paired columns are zeroed out of the legacy
    paths, this module is the model's only access to those features. The
    output Linear is therefore initialized normally (xavier_normal_), NOT
    zero-init. The corresponding flag must be off-by-default at the CLI so
    that disabling it cleanly recovers the baseline architecture.
    """

    PAIR_FIDS: Tuple[int, ...] = (62, 63, 64, 65, 66, 89, 90, 91)
    LOG1P_FIDS = frozenset({89, 90, 91})

    def __init__(
        self,
        user_int_schema_entries: List[Tuple[int, int, int]],
        user_int_feature_specs: List[Tuple[int, int, int]],
        user_dense_feature_specs: List[Tuple[int, int, int]],
        emb_dim: int,
        d_model: int,
    ) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.d_model = d_model

        # ``user_int_schema_entries`` is parallel to ``user_int_feature_specs``:
        # element i in the former gives (fid, offset, length); element i in
        # the latter gives (vocab_size, offset, length). Walk them together
        # so we can recover vocab per fid in a single pass.
        int_pos_by_fid: dict = {}
        int_vocab_by_fid: dict = {}
        for i, (fid, offset, length) in enumerate(user_int_schema_entries):
            int_pos_by_fid[fid] = (offset, length)
            int_vocab_by_fid[fid] = int(user_int_feature_specs[i][0])

        dense_pos_by_fid = {fid: (offset, length)
                            for fid, offset, length in user_dense_feature_specs}

        # Only keep pairs that exist in BOTH schemas. The int and dense
        # lengths must agree (official schema guarantees element-wise
        # alignment); when they disagree we conservatively take the min and
        # log a warning so the issue surfaces.
        self.active_pairs: List[Tuple[int, int, int, int, int, int]] = []
        for fid in self.PAIR_FIDS:
            if fid in int_pos_by_fid and fid in dense_pos_by_fid:
                int_off, int_len = int_pos_by_fid[fid]
                dense_off, dense_len = dense_pos_by_fid[fid]
                length = min(int_len, dense_len)
                if int_len != dense_len:
                    logging.warning(
                        f"UEPairFusion fid {fid}: int_len={int_len} != "
                        f"dense_len={dense_len}; using min={length} for "
                        f"per-position fusion."
                    )
                self.active_pairs.append(
                    (fid, int_off, int_len, dense_off, dense_len, length)
                )
            elif fid in int_pos_by_fid or fid in dense_pos_by_fid:
                logging.warning(
                    f"UEPairFusion: fid {fid} only present on one side; "
                    f"skipping this pair."
                )

        if not self.active_pairs:
            logging.warning("UEPairFusion: no active pairs found; module is a no-op.")
            self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)
            self.embs = nn.ModuleList()
            self.dense_projs = nn.ModuleList()
            self.gates = nn.ModuleList()
            self.out_proj = None
            self.vocab_by_fid = {}
            return

        self.vocab_by_fid = {fid: int(int_vocab_by_fid[fid])
                             for fid, *_ in self.active_pairs}

        # Per-pair: independent embedding (vocab + 1 with padding_idx=0),
        # per-position dense projection (1 scalar -> emb_dim), and gate MLP.
        self.embs = nn.ModuleList()
        self.dense_projs = nn.ModuleList()
        self.gates = nn.ModuleList()
        for fid, *_ in self.active_pairs:
            vocab = self.vocab_by_fid[fid]
            self.embs.append(
                nn.Embedding(vocab + 1, emb_dim, padding_idx=0)
            )
            self.dense_projs.append(nn.Sequential(
                nn.Linear(1, emb_dim),  # scalar per position -> emb_dim
                nn.SiLU(),
            ))
            self.gates.append(nn.Linear(2 * emb_dim, emb_dim))

        # Output projection: cat of all pair_repr -> d_model.
        fused_dim = len(self.active_pairs) * emb_dim
        self.out_proj = nn.Sequential(
            nn.Linear(fused_dim, d_model),
            nn.LayerNorm(d_model),
        )

        for emb in self.embs:
            nn.init.xavier_normal_(emb.weight.data)
            emb.weight.data[0, :] = 0

        logging.info(
            f"UEPairFusion: {len(self.active_pairs)} pairs active "
            f"(fids={[p[0] for p in self.active_pairs]}, "
            f"lengths={[p[5] for p in self.active_pairs]}); "
            f"fused_dim={fused_dim} -> d_model={d_model}; "
            f"replacement mode (paired columns must be zeroed in the regular path)."
        )

    @property
    def is_noop(self) -> bool:
        return self.out_proj is None

    @staticmethod
    def _signed_log1p(x: torch.Tensor) -> torch.Tensor:
        """``sign(x) * log1p(|x|)`` — preserves the sign and compresses scale."""
        return torch.sign(x) * torch.log1p(torch.abs(x))

    def forward(
        self,
        user_int_feats: torch.Tensor,
        user_dense_feats: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the fused pair token.

        Returns ``(B, d_model)``. When no active pairs exist, returns a zero
        tensor so the caller can add it unconditionally.
        """
        B = user_int_feats.shape[0]
        if self.is_noop:
            return user_int_feats.new_zeros((B, self.d_model), dtype=torch.float)

        pieces: List[torch.Tensor] = []
        for k, (fid, int_off, _int_len, dense_off, _dense_len, length) in enumerate(
            self.active_pairs
        ):
            # Slice the aligned region. The int side is read as integer ids,
            # the dense side as float scalars; both have shape (B, length).
            int_vals = user_int_feats[:, int_off:int_off + length].long()
            dense_vals = user_dense_feats[:, dense_off:dense_off + length].float()
            if fid in self.LOG1P_FIDS:
                dense_vals = self._signed_log1p(dense_vals)

            int_emb = self.embs[k](int_vals)                       # (B, L, emb_dim)
            stat = self.dense_projs[k](dense_vals.unsqueeze(-1))   # (B, L, emb_dim)

            gate = torch.sigmoid(self.gates[k](
                torch.cat([int_emb, stat], dim=-1)
            ))                                                     # (B, L, emb_dim)
            fused = gate * int_emb + (1.0 - gate) * stat           # (B, L, emb_dim)

            # Masked mean pool over the length axis; positions with int=0
            # (padding) contribute nothing. If a row has no valid positions,
            # the count is clamped to 1 so we just return zeros for that row.
            mask = (int_vals != 0).float().unsqueeze(-1)           # (B, L, 1)
            count = mask.sum(dim=1).clamp(min=1)                   # (B, 1)
            pair_repr = (fused * mask).sum(dim=1) / count          # (B, emb_dim)
            pieces.append(pair_repr)

        cat = torch.cat(pieces, dim=-1)  # (B, fused_dim)
        return self.out_proj(cat)        # (B, d_model)


class DenseGroupProjector(nn.Module):
    GROUP_FIDS = (
        (61,),
        (87,),
        (62, 63, 64, 65, 66),
        (89, 90, 91),
    )

    def __init__(
        self,
        dense_feature_specs: List[Tuple[int, int, int]],
        input_dim: int,
        d_model: int,
    ) -> None:
        super().__init__()
        spec_by_fid = {
            fid: (offset, length)
            for fid, offset, length in dense_feature_specs
        }
        self.groups = []
        self.projectors = nn.ModuleList()
        for group_fids in self.GROUP_FIDS:
            entries = [
                spec_by_fid[fid]
                for fid in group_fids
                if fid in spec_by_fid
            ]
            if not entries:
                continue
            self.groups.append(entries)
            group_dim = sum(length for _, length in entries)
            self.projectors.append(nn.Sequential(
                nn.Linear(group_dim, d_model),
                nn.LayerNorm(d_model),
            ))
        if not self.groups:
            self.groups.append([(0, input_dim)])
            self.projectors.append(nn.Sequential(
                nn.Linear(input_dim, d_model),
                nn.LayerNorm(d_model),
            ))
        self.gate = nn.Linear(d_model, 1)

    def forward(self, dense_feats: torch.Tensor) -> torch.Tensor:
        group_tokens = []
        for entries, projector in zip(self.groups, self.projectors):
            parts = [
                dense_feats[:, offset:offset + length]
                for offset, length in entries
            ]
            group_input = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
            group_tokens.append(projector(group_input))
        stacked = torch.stack(group_tokens, dim=1)
        weights = torch.softmax(self.gate(stacked), dim=1)
        return (stacked * weights).sum(dim=1)


def _make_seq_position_ids(
    token_emb: torch.Tensor,
    time_bucket_ids: torch.Tensor,
    max_position: int,
    bucket_mode: str = 'none',
) -> torch.Tensor:
    """Build sequence position ids, with optional coarse log2 bucketing.

    Raw positions are 1-based because 0 is reserved for padding. The sequence
    data is newest-first, so position 1 is the most recent behavior.
    """
    B, L, _ = token_emb.shape
    pos_ids = torch.arange(L, device=token_emb.device).unsqueeze(0).expand(B, -1) + 1
    if bucket_mode == 'log2':
        pos_ids = torch.floor(torch.log2(pos_ids.float())).long() + 1
    elif bucket_mode != 'none':
        raise ValueError(f"Unknown seq position bucket mode: {bucket_mode}")
    pos_ids = torch.clamp(pos_ids, max=max_position)
    return pos_ids.masked_fill(time_bucket_ids <= 0, 0)


class SeqContentTimePositionGate(nn.Module):
    """Content-aware residual gate for sequence tokens.

    The input token already contains behavior content and time-bucket
    embedding. This module adds a learnable position embedding before
    generating the gate, so the gate can distinguish long-term high-value
    behaviors from stale low-value noise instead of using time alone.
    """

    def __init__(
        self,
        d_model: int,
        max_position: int = 4096,
        bucket_mode: str = 'none',
        hidden_mult: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.max_position = max_position
        self.bucket_mode = bucket_mode
        self.position_embedding = nn.Embedding(max_position + 1, d_model, padding_idx=0)
        hidden_dim = d_model * hidden_mult
        self.gate = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )
        self.scale = nn.Parameter(torch.tensor(0.0))

        nn.init.xavier_normal_(self.position_embedding.weight.data)
        self.position_embedding.weight.data[0, :] = 0

    def forward(
        self,
        token_emb: torch.Tensor,
        time_bucket_ids: torch.Tensor,
    ) -> torch.Tensor:
        pos_ids = _make_seq_position_ids(
            token_emb, time_bucket_ids, self.max_position, self.bucket_mode)
        gate_input = token_emb + self.position_embedding(pos_ids)
        gate = torch.tanh(self.gate(gate_input))
        return token_emb + self.scale * gate * token_emb


class SeqPositionGate(nn.Module):
    """Position-only residual gate for sequence tokens.

    This is intended for ablation: the gate is generated only from the
    behavior position inside the truncated history sequence. It does not look
    at the time bucket value or token content, so it isolates the contribution
    of recency-by-position.
    """

    def __init__(
        self,
        d_model: int,
        max_position: int = 4096,
        bucket_mode: str = 'none',
    ) -> None:
        super().__init__()
        self.max_position = max_position
        self.bucket_mode = bucket_mode
        self.position_embedding = nn.Embedding(max_position + 1, d_model, padding_idx=0)
        self.gate_norm = nn.LayerNorm(d_model)
        self.scale = nn.Parameter(torch.tensor(0.0))

        nn.init.xavier_normal_(self.position_embedding.weight.data)
        self.position_embedding.weight.data[0, :] = 0

    def forward(
        self,
        token_emb: torch.Tensor,
        time_bucket_ids: torch.Tensor,
    ) -> torch.Tensor:
        pos_ids = _make_seq_position_ids(
            token_emb, time_bucket_ids, self.max_position, self.bucket_mode)
        gate = torch.tanh(self.gate_norm(self.position_embedding(pos_ids)))
        return token_emb + self.scale * gate * token_emb


class TargetDINBranch(nn.Module):
    """DIN-style target-aware pooling over sequence domains.

    Uses the final item-side NS representation as the target query and learns
    a per-token relevance score for each behavior sequence. This branch is
    intended as a low-risk residual head, so the owning model should multiply
    its output by a zero-initialized scale.
    """

    def __init__(
        self,
        d_model: int,
        num_sequences: int,
        hidden_mult: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        hidden_dim = d_model * hidden_mult
        self.score_mlp = nn.Sequential(
            nn.Linear(4 * d_model, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.fuse = nn.Sequential(
            nn.Linear(num_sequences * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(
        self,
        target: torch.Tensor,
        seq_tokens_list: List[torch.Tensor],
        seq_masks_list: List[torch.Tensor],
    ) -> torch.Tensor:
        interests = []
        for seq_tokens, mask in zip(seq_tokens_list, seq_masks_list):
            target_expanded = target.unsqueeze(1).expand(-1, seq_tokens.shape[1], -1)
            din_features = torch.cat([
                seq_tokens,
                target_expanded,
                seq_tokens * target_expanded,
                seq_tokens - target_expanded,
            ], dim=-1)
            scores = self.score_mlp(din_features).squeeze(-1)
            scores = scores.masked_fill(mask, -1e9)
            weights = torch.softmax(scores, dim=1).masked_fill(mask, 0.0)
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
            interests.append(torch.sum(seq_tokens * weights.unsqueeze(-1), dim=1))

        return self.fuse(torch.cat(interests, dim=-1))


class PCVRHyFormer(nn.Module):
    """PCVRHyFormer model for post-click conversion rate prediction.

    Combines MultiSeqHyFormerBlock and MultiSeqQueryGenerator to process
    multiple input sequences with non-sequence features.
    """

    def __init__(
        self,
        # Data schema
        user_int_feature_specs: List[Tuple[int, int, int]],
        item_int_feature_specs: List[Tuple[int, int, int]],
        user_dense_dim: int,
        item_dense_dim: int,
        seq_vocab_sizes: "dict[str, List[int]]",  # {domain: [vocab_size_per_fid, ...]}
        # NS grouping config (grouped by fid index)
        user_ns_groups: List[List[int]],
        item_ns_groups: List[List[int]],
        user_dense_feature_specs: Optional[List[Tuple[int, int, int]]] = None,
        # Model hyperparameters
        d_model: int = 64,
        emb_dim: int = 64,
        num_queries: int = 1,
        num_hyformer_blocks: int = 2,
        num_heads: int = 4,
        seq_encoder_type: str = 'transformer',
        hidden_mult: int = 4,
        dropout_rate: float = 0.01,
        seq_top_k: int = 50,
        seq_causal: bool = False,
        action_num: int = 1,
        num_time_buckets: int = 65,
        rank_mixer_mode: str = 'full',
        use_rope: bool = False,
        rope_base: float = 10000.0,
        emb_skip_threshold: int = 0,
        seq_id_threshold: int = 10000,
        use_global_time_features: bool = False,
        global_time_scale: float = 1.0,
        use_global_day_bucket: bool = False,
        use_global_seq_len_features: bool = False,
        use_dense_group_projector: bool = False,
        use_dense_stat_log1p: bool = False,
        use_missing_indicators: bool = False,
        use_seq_recency_gate: bool = False,
        use_seq_time_features_12: bool = False,
        use_seq_position_embedding: bool = False,
        use_seq_position_gate: bool = False,
        use_seq_content_time_pos_gate: bool = False,
        seq_position_max_len: int = 4096,
        seq_position_bucket_mode: str = 'none',
        use_hstu_u_gate: bool = False,
        use_rankmixer_token_gate: bool = False,
        use_final_ns_residual: bool = False,
        use_target_din_branch: bool = False,
        # A1: RankMixer fid emission order (only used when ns_tokenizer_type='rankmixer')
        ns_fid_order_mode: str = 'default',
        ns_fid_order_seed: int = 42,
        # --use_raw_seq_din: when True and use_target_din_branch=True, DIN
        # attends to pre-encoder embeddings instead of curr_seqs.
        use_raw_seq_din: bool = False,
        # S2: shared-block loop with process supervision
        use_shared_block_loop: bool = False,
        loop_num_loops: int = 2,
        # NS tokenizer variant
        ns_tokenizer_type: str = 'rankmixer',
        user_ns_tokens: int = 0,
        item_ns_tokens: int = 0,
        # A2: EDA-confirmed attribute hard-hit residual
        use_attr_hit_features: bool = False,
        # UE Pair Fusion: explicit (int, dense) gating for paired columns
        # 62-66 and 89-91. Requires ``user_int_schema_entries`` (with fids).
        use_ue_pair_fusion: bool = False,
        user_int_schema_entries: Optional[List[Tuple[int, int, int]]] = None,
    ) -> None:
        super().__init__()

        self.d_model = d_model
        self.emb_dim = emb_dim
        self.action_num = action_num
        self.num_queries = num_queries
        self.seq_domains = sorted(seq_vocab_sizes.keys())  # deterministic order
        self.num_sequences = len(self.seq_domains)
        self.num_time_buckets = num_time_buckets
        self.rank_mixer_mode = rank_mixer_mode
        self.use_rope = use_rope
        self.emb_skip_threshold = emb_skip_threshold
        self.seq_id_threshold = seq_id_threshold
        self.use_global_time_features = use_global_time_features
        self.global_time_scale = global_time_scale
        self.use_global_day_bucket = use_global_day_bucket
        self.use_global_seq_len_features = use_global_seq_len_features
        self.use_dense_group_projector = use_dense_group_projector
        self.use_dense_stat_log1p = use_dense_stat_log1p
        self.use_missing_indicators = use_missing_indicators
        self.use_seq_recency_gate = use_seq_recency_gate and num_time_buckets > 0
        self.use_seq_time_features_12 = bool(use_seq_time_features_12)
        self.use_seq_position_embedding = use_seq_position_embedding
        self.use_seq_position_gate = use_seq_position_gate
        self.use_seq_content_time_pos_gate = (
            use_seq_content_time_pos_gate and num_time_buckets > 0
        )
        self.seq_position_max_len = seq_position_max_len
        self.seq_position_bucket_mode = seq_position_bucket_mode
        self.use_hstu_u_gate = use_hstu_u_gate
        self.use_rankmixer_token_gate = use_rankmixer_token_gate
        self.use_final_ns_residual = use_final_ns_residual
        self.use_target_din_branch = use_target_din_branch
        self.use_raw_seq_din = use_raw_seq_din and use_target_din_branch
        self.use_shared_block_loop = use_shared_block_loop
        self.loop_num_loops = max(1, int(loop_num_loops))
        self.ns_tokenizer_type = ns_tokenizer_type
        self.ns_fid_order_mode = ns_fid_order_mode
        self.ns_fid_order_seed = ns_fid_order_seed
        self.use_attr_hit_features = use_attr_hit_features
        self.use_ue_pair_fusion = bool(use_ue_pair_fusion)
        self.dense_stat_log1p_slices = [
            (offset, length)
            for fid, offset, length in (user_dense_feature_specs or [])
            if fid in {62, 63, 64, 65, 66}
        ]

        # ================== NS Tokens Construction ==================

        if ns_tokenizer_type == 'group':
            # Original: one NS token per group
            self.user_ns_tokenizer = GroupNSTokenizer(
                feature_specs=user_int_feature_specs,
                groups=user_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                emb_skip_threshold=emb_skip_threshold,
            )
            num_user_ns = len(user_ns_groups)

            self.item_ns_tokenizer = GroupNSTokenizer(
                feature_specs=item_int_feature_specs,
                groups=item_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                emb_skip_threshold=emb_skip_threshold,
            )
            num_item_ns = len(item_ns_groups)
        elif ns_tokenizer_type == 'rankmixer':
            # RankMixer paper style: all embeddings cat → split → project
            # 0 means auto: fall back to group count
            if user_ns_tokens <= 0:
                user_ns_tokens = len(user_ns_groups)
            if item_ns_tokens <= 0:
                item_ns_tokens = len(item_ns_groups)
            self.user_ns_tokenizer = RankMixerNSTokenizer(
                feature_specs=user_int_feature_specs,
                groups=user_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                num_ns_tokens=user_ns_tokens,
                emb_skip_threshold=emb_skip_threshold,
                fid_order_mode=ns_fid_order_mode,
                fid_order_seed=ns_fid_order_seed,
                tokenizer_name='user_ns',
            )
            num_user_ns = user_ns_tokens

            self.item_ns_tokenizer = RankMixerNSTokenizer(
                feature_specs=item_int_feature_specs,
                groups=item_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                num_ns_tokens=item_ns_tokens,
                emb_skip_threshold=emb_skip_threshold,
                fid_order_mode=ns_fid_order_mode,
                # Use a different sub-seed so user_ns / item_ns get
                # independent random permutations under 'random' mode.
                fid_order_seed=ns_fid_order_seed + 1,
                tokenizer_name='item_ns',
            )
            num_item_ns = item_ns_tokens
        else:
            raise ValueError(f"Unknown ns_tokenizer_type: {ns_tokenizer_type}")

        self.num_user_ns = num_user_ns
        self.num_item_ns = num_item_ns

        # User dense feature projection (if available)
        self.has_user_dense = user_dense_dim > 0
        if self.has_user_dense:
            if use_dense_group_projector:
                self.user_dense_proj = DenseGroupProjector(
                    user_dense_feature_specs or [],
                    user_dense_dim,
                    d_model,
                )
            else:
                self.user_dense_proj = nn.Sequential(
                    nn.Linear(user_dense_dim, d_model),
                    nn.LayerNorm(d_model),
                )

        if use_missing_indicators:
            self.user_int_missing_proj = nn.Sequential(
                nn.Linear(len(user_int_feature_specs), num_user_ns * d_model),
                nn.LayerNorm(num_user_ns * d_model),
            )
            self.item_int_missing_proj = nn.Sequential(
                nn.Linear(len(item_int_feature_specs), num_item_ns * d_model),
                nn.LayerNorm(num_item_ns * d_model),
            )
            if self.has_user_dense:
                self.user_dense_missing_proj = nn.Sequential(
                    nn.Linear(len(user_dense_feature_specs or []), d_model),
                    nn.LayerNorm(d_model),
                )

        # Item dense feature projection (if available)
        self.has_item_dense = item_dense_dim > 0
        if self.has_item_dense:
            self.item_dense_proj = nn.Sequential(
                nn.Linear(item_dense_dim, d_model),
                nn.LayerNorm(d_model),
            )

        # Total NS token count
        self.num_ns = (num_user_ns + (1 if self.has_user_dense else 0)
                       + num_item_ns + (1 if self.has_item_dense else 0))

        # ================== Check d_model % T == 0 constraint (full mode only) ==================
        T = num_queries * self.num_sequences + self.num_ns
        if rank_mixer_mode == 'full' and d_model % T != 0:
            valid_T_values = [t for t in range(1, d_model + 1) if d_model % t == 0]
            raise ValueError(
                f"d_model={d_model} must be divisible by T=num_queries*num_sequences+num_ns="
                f"{num_queries}*{self.num_sequences}+{self.num_ns}={T}. "
                f"Valid T values for d_model={d_model}: {valid_T_values}"
            )

        # ================== Seq Tokens Embedding ==================
        # seq_id_threshold decides which features inside the seq tokenizer are
        # treated as id features (they receive extra dropout). It is fully
        # independent of emb_skip_threshold (which skips Embedding creation).
        self.seq_id_emb_dropout = nn.Dropout(dropout_rate * 2)

        def _make_seq_embs(vocab_sizes):
            """Create embedding list, returning None for features skipped via
            emb_skip_threshold or with no vocab info (vs<=0)."""
            embs_raw = []
            for vs in vocab_sizes:
                skip = int(vs) <= 0 or (emb_skip_threshold > 0 and int(vs) > emb_skip_threshold)
                if skip:
                    embs_raw.append(None)
                else:
                    embs_raw.append(nn.Embedding(int(vs) + 1, emb_dim, padding_idx=0))
            module_list = nn.ModuleList([e for e in embs_raw if e is not None])
            # Map from position index to real index in module_list (-1 if skipped)
            index_map = []
            real_idx = 0
            for e in embs_raw:
                if e is not None:
                    index_map.append(real_idx)
                    real_idx += 1
                else:
                    index_map.append(-1)
            is_id = [int(vs) > seq_id_threshold for vs in vocab_sizes]
            return module_list, index_map, is_id

        # ================== Dynamic Sequence Embeddings ==================
        self._seq_embs = nn.ModuleDict()
        self._seq_emb_index = {}    # domain -> index_map
        self._seq_is_id = {}        # domain -> is_id list
        self._seq_vocab_sizes = {}  # domain -> vocab_sizes list
        self._seq_proj = nn.ModuleDict()

        for domain in self.seq_domains:
            vs = seq_vocab_sizes[domain]
            embs, idx_map, is_id = _make_seq_embs(vs)
            self._seq_embs[domain] = embs
            self._seq_emb_index[domain] = idx_map
            self._seq_is_id[domain] = is_id
            self._seq_vocab_sizes[domain] = vs
            self._seq_proj[domain] = nn.Sequential(
                nn.Linear(len(vs) * emb_dim, d_model),
                nn.LayerNorm(d_model),
            )

        # ================== Time Interval Bucket Embedding (optional) ==================
        if num_time_buckets > 0:
            self.time_embedding = nn.Embedding(num_time_buckets, d_model, padding_idx=0)
            if use_seq_recency_gate:
                self.seq_recency_gate = nn.Embedding(
                    num_time_buckets, d_model, padding_idx=0)
                self.seq_recency_gate_scale = nn.Parameter(torch.tensor(0.0))
            if use_seq_content_time_pos_gate:
                self.seq_content_time_pos_gate = SeqContentTimePositionGate(
                    d_model=d_model,
                    max_position=seq_position_max_len,
                    bucket_mode=seq_position_bucket_mode,
                    hidden_mult=2,
                    dropout=dropout_rate,
                )
        if self.use_seq_time_features_12:
            self.seq_time_feat_proj = nn.Sequential(
                nn.Linear(12, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
            )
            self.seq_time_feat_scale = nn.Parameter(torch.tensor(0.0))
        if use_seq_position_embedding:
            self.seq_position_embedding = nn.Embedding(
                seq_position_max_len + 1, d_model, padding_idx=0)
            nn.init.xavier_normal_(self.seq_position_embedding.weight.data)
            self.seq_position_embedding.weight.data[0, :] = 0
        if use_seq_position_gate:
            self.seq_position_gate = SeqPositionGate(
                d_model=d_model,
                max_position=seq_position_max_len,
                bucket_mode=seq_position_bucket_mode,
            )

        # ================== HyFormer Components ==================
        # MultiSeqQueryGenerator
        self.query_generator = MultiSeqQueryGenerator(
            d_model=d_model,
            num_ns=self.num_ns,
            num_queries=num_queries,
            num_sequences=self.num_sequences,
            hidden_mult=hidden_mult,
        )

        # MultiSeqHyFormerBlock stack.
        # In shared-block loop mode we materialize exactly one block and reuse
        # it ``loop_num_loops`` times in forward to get parameter sharing and
        # process supervision; ``num_hyformer_blocks`` is ignored in that mode.
        num_block_modules = 1 if self.use_shared_block_loop else num_hyformer_blocks
        self.blocks = nn.ModuleList([
            MultiSeqHyFormerBlock(
                d_model=d_model,
                num_heads=num_heads,
                num_queries=num_queries,
                num_ns=self.num_ns,
                num_sequences=self.num_sequences,
                seq_encoder_type=seq_encoder_type,
                hidden_mult=hidden_mult,
                dropout=dropout_rate,
                top_k=seq_top_k,
                causal=seq_causal,
                rank_mixer_mode=rank_mixer_mode,
                use_hstu_u_gate=use_hstu_u_gate,
                use_rankmixer_token_gate=use_rankmixer_token_gate,
            )
            for _ in range(num_block_modules)
        ])
        if self.use_shared_block_loop:
            logging.info(
                f"Shared-block loop enabled: 1 MultiSeqHyFormerBlock reused for "
                f"{self.loop_num_loops} loops (num_hyformer_blocks={num_hyformer_blocks} ignored)."
            )

        # ================== RoPE ==================
        if use_rope:
            head_dim = d_model // num_heads
            self.rotary_emb = RotaryEmbedding(dim=head_dim, base=rope_base)
        else:
            self.rotary_emb = None

        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(num_queries * self.num_sequences * d_model, d_model),
            nn.LayerNorm(d_model),
        )
        if use_final_ns_residual:
            self.final_ns_proj = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )
            self.final_ns_scale = nn.Parameter(torch.tensor(0.0))
        if use_target_din_branch:
            self.target_din_branch = TargetDINBranch(
                d_model=d_model,
                num_sequences=self.num_sequences,
                hidden_mult=2,
                dropout=dropout_rate,
            )
            self.target_din_scale = nn.Parameter(torch.tensor(0.0))

        if use_global_time_features:
            self.global_time_proj = nn.Sequential(
                nn.Linear(4, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
            )
        if use_global_day_bucket:
            self.global_day_embedding = nn.Embedding(512, d_model)
        if use_global_seq_len_features:
            self.global_seq_len_proj = nn.Sequential(
                nn.Linear(self.num_sequences * 2, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
            )

        # A2: attribute hard-hit residual projection (zero-init → starts as no-op)
        if use_attr_hit_features:
            from dataset import ATTR_HIT_DIM as _AHD
            self.attr_hit_proj = nn.Linear(_AHD, d_model)
            nn.init.zeros_(self.attr_hit_proj.weight)
            nn.init.zeros_(self.attr_hit_proj.bias)

        # UE Pair Fusion: explicit (int, dense) gate on 62-66 / 89-91.
        # Sliceing offsets used to zero out the corresponding columns before
        # they enter the standard NS / dense paths (avoids double counting).
        self.ue_pair_int_slices: List[Tuple[int, int]] = []
        self.ue_pair_dense_slices: List[Tuple[int, int]] = []
        if self.use_ue_pair_fusion:
            if user_int_schema_entries is None:
                raise ValueError(
                    "use_ue_pair_fusion=True requires user_int_schema_entries "
                    "(list of (fid, offset, length))."
                )
            self.ue_pair_fusion = UEPairFusion(
                user_int_schema_entries=user_int_schema_entries,
                user_int_feature_specs=user_int_feature_specs,
                user_dense_feature_specs=(user_dense_feature_specs or []),
                emb_dim=emb_dim,
                d_model=d_model,
            )
            for (fid, int_off, int_len, dense_off, dense_len, _length) in (
                self.ue_pair_fusion.active_pairs
            ):
                # Zero out the FULL int and dense column ranges in the
                # regular paths, not just the aligned head ``length``: any
                # padding slots beyond ``length`` should also be silenced so
                # the legacy NS / dense paths cannot pick up stale values.
                self.ue_pair_int_slices.append((int_off, int_len))
                self.ue_pair_dense_slices.append((dense_off, dense_len))

        # Dropout
        self.emb_dropout = nn.Dropout(dropout_rate)

        # Classifier
        self.clsfier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(d_model, action_num)
        )

        # Initialize parameters
        self._init_params()

        # Log emb_skip_threshold filtering stats
        if emb_skip_threshold > 0:
            def _count_filtered(vocab_sizes, emb_index):
                filtered = sum(1 for idx in emb_index if idx == -1)
                return filtered, len(vocab_sizes)
            for domain in self.seq_domains:
                f, t = _count_filtered(self._seq_vocab_sizes[domain], self._seq_emb_index[domain])
                if f > 0:
                    logging.info(f"emb_skip_threshold={emb_skip_threshold}: {domain} skipped {f}/{t} features")
            for name, tokenizer in [
                ("user_ns", self.user_ns_tokenizer),
                ("item_ns", self.item_ns_tokenizer),
            ]:
                f = sum(1 for idx in tokenizer._emb_index if idx == -1)
                t = len(tokenizer._emb_index)
                if f > 0:
                    logging.info(f"emb_skip_threshold={emb_skip_threshold}: {name} skipped {f}/{t} features")

    def _init_params(self) -> None:
        """Applies Xavier initialization to all embedding weights."""
        for domain in self.seq_domains:
            for emb in self._seq_embs[domain]:
                nn.init.xavier_normal_(emb.weight.data)
                emb.weight.data[0, :] = 0

        for tokenizer in [self.user_ns_tokenizer, self.item_ns_tokenizer]:
            for emb in tokenizer.embs:
                nn.init.xavier_normal_(emb.weight.data)
                emb.weight.data[0, :] = 0

        if self.num_time_buckets > 0:
            nn.init.xavier_normal_(self.time_embedding.weight.data)
            self.time_embedding.weight.data[0, :] = 0
            if self.use_seq_recency_gate:
                nn.init.xavier_normal_(self.seq_recency_gate.weight.data)
                self.seq_recency_gate.weight.data[0, :] = 0
        if self.use_global_day_bucket:
            nn.init.xavier_normal_(self.global_day_embedding.weight.data)

    def reinit_high_cardinality_params(
        self, cardinality_threshold: int = 10000
    ) -> "set[int]":
        """Reinitializes only high-cardinality embeddings.

        Preserves low-cardinality and time feature embeddings.

        Args:
            cardinality_threshold: Only embeddings with vocab_size exceeding
                this value are reinitialized.

        Returns:
            A set of data_ptr() values for reinitialized parameters.
        """
        reinit_count = 0
        skip_count = 0
        reinit_ptrs = set()

        for emb_list, vocab_sizes, emb_index in [
            (self._seq_embs[d], self._seq_vocab_sizes[d], self._seq_emb_index[d])
            for d in self.seq_domains
        ]:
            for i, vs in enumerate(vocab_sizes):
                real_idx = emb_index[i]
                if real_idx == -1:
                    # Skipped by emb_skip_threshold, no embedding to reinit
                    continue
                emb = emb_list[real_idx]
                if int(vs) > cardinality_threshold:
                    nn.init.xavier_normal_(emb.weight.data)
                    emb.weight.data[0, :] = 0
                    reinit_ptrs.add(emb.weight.data_ptr())
                    reinit_count += 1
                else:
                    skip_count += 1

        for tokenizer, specs in [
            (self.user_ns_tokenizer, self.user_ns_tokenizer.feature_specs),
            (self.item_ns_tokenizer, self.item_ns_tokenizer.feature_specs),
        ]:
            for i, (vs, offset, length) in enumerate(specs):
                real_idx = tokenizer._emb_index[i]
                if real_idx == -1:
                    continue
                emb = tokenizer.embs[real_idx]
                if int(vs) > cardinality_threshold:
                    nn.init.xavier_normal_(emb.weight.data)
                    emb.weight.data[0, :] = 0
                    reinit_ptrs.add(emb.weight.data_ptr())
                    reinit_count += 1
                else:
                    skip_count += 1

        # time_embedding is always preserved
        if self.num_time_buckets > 0:
            skip_count += 1

        logging.info(f"Re-initialized {reinit_count} high-cardinality Embeddings "
                     f"(vocab>{cardinality_threshold}), kept {skip_count}")
        return reinit_ptrs

    def get_sparse_params(self) -> List[nn.Parameter]:
        """Returns all embedding table parameters (optimized with Adagrad)."""
        sparse_params = set()
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                sparse_params.add(module.weight.data_ptr())
        return [p for p in self.parameters() if p.data_ptr() in sparse_params]

    def get_dense_params(self) -> List[nn.Parameter]:
        """Returns all non-embedding parameters (optimized with AdamW)."""
        sparse_ptrs = {p.data_ptr() for p in self.get_sparse_params()}
        return [p for p in self.parameters() if p.data_ptr() not in sparse_ptrs]

    def _embed_seq_domain(
        self,
        seq: torch.Tensor,
        sideinfo_embs: nn.ModuleList,
        proj: nn.Module,
        is_id: List[bool],
        emb_index: List[int],
        time_bucket_ids: torch.Tensor,
        time_feats: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Embeds a sequence domain by concatenating sideinfo embeddings and projecting to d_model."""
        B, S, L = seq.shape
        emb_list = []
        for i in range(S):
            real_idx = emb_index[i] if i < len(emb_index) else -1
            if real_idx == -1:
                # Feature skipped by emb_skip_threshold: output zero vector
                emb_list.append(seq.new_zeros(B, L, self.emb_dim, dtype=torch.float))
            else:
                emb = sideinfo_embs[real_idx]
                e = emb(seq[:, i, :])  # (B, L, emb_dim)
                if is_id[i] and self.training:
                    e = self.seq_id_emb_dropout(e)
                emb_list.append(e)
        cat_emb = torch.cat(emb_list, dim=-1)  # (B, L, S*emb_dim)
        token_emb = F.gelu(proj(cat_emb))  # (B, L, D)

        # Add time bucket embedding (all-zero ids produce zero vectors via padding_idx=0)
        if self.num_time_buckets > 0:
            token_emb = token_emb + self.time_embedding(time_bucket_ids)
        if self.use_seq_time_features_12 and time_feats is not None:
            token_emb = token_emb + self.seq_time_feat_scale * self.seq_time_feat_proj(
                time_feats.to(device=token_emb.device, dtype=token_emb.dtype)
            )
        if self.use_seq_position_embedding:
            pos_ids = _make_seq_position_ids(
                token_emb,
                time_bucket_ids,
                self.seq_position_max_len,
                self.seq_position_bucket_mode,
            )
            token_emb = token_emb + self.seq_position_embedding(pos_ids)
        if self.num_time_buckets > 0:
            if self.use_seq_recency_gate:
                gate = torch.tanh(self.seq_recency_gate(time_bucket_ids))
                token_emb = token_emb + self.seq_recency_gate_scale * gate * token_emb
            if self.use_seq_content_time_pos_gate:
                token_emb = self.seq_content_time_pos_gate(token_emb, time_bucket_ids)
        if self.use_seq_position_gate:
            token_emb = self.seq_position_gate(token_emb, time_bucket_ids)

        return token_emb

    def _make_padding_mask(
        self, seq_len: torch.Tensor, max_len: int
    ) -> torch.Tensor:
        """Generates a padding mask from sequence lengths."""
        device = seq_len.device
        idx = torch.arange(max_len, device=device).unsqueeze(0)  # (1, max_len)
        return idx >= seq_len.unsqueeze(1)  # (B, max_len)

    def _compute_output_from_state(
        self,
        curr_qs: list,
        curr_ns: torch.Tensor,
        curr_seqs: list,
        curr_masks: list,
        raw_seq_tokens_list: list,
        raw_seq_masks_list: list,
    ) -> torch.Tensor:
        """Materialize the per-loop output tensor.

        Concatenates the per-domain query tokens, applies the optional
        final-NS residual and the optional DIN branch (which may attend to
        raw pre-encoder embeddings when ``use_raw_seq_din`` is enabled).
        """
        B = curr_qs[0].shape[0]
        all_q = torch.cat(curr_qs, dim=1)  # (B, Nq*S, D)
        output = all_q.view(B, -1)  # (B, Nq*S*D)
        output = self.output_proj(output)  # (B, D)
        if self.use_final_ns_residual:
            ns_output = self.final_ns_proj(curr_ns.mean(dim=1))
            output = output + self.final_ns_scale * ns_output
        if self.use_target_din_branch:
            item_start = self.num_user_ns + (1 if self.has_user_dense else 0)
            item_end = item_start + self.num_item_ns
            item_target = curr_ns[:, item_start:item_end, :].mean(dim=1)
            if self.use_raw_seq_din:
                # Attend on pre-encoder embeddings: each position still maps
                # to a single original behavior, which preserves DIN's
                # "candidate selects a concrete history slot" semantics.
                din_seqs = raw_seq_tokens_list
                din_masks = raw_seq_masks_list
            else:
                din_seqs = curr_seqs
                din_masks = curr_masks
            din_output = self.target_din_branch(item_target, din_seqs, din_masks)
            output = output + self.target_din_scale * din_output

        return output

    def _finalize_to_logits(
        self,
        output: torch.Tensor,
        inputs: "ModelInput",
    ) -> torch.Tensor:
        """Apply global-time / seq-length residuals, then classify."""
        output = self._add_global_time_features(output, inputs.timestamp)
        output = self._add_global_seq_len_features(
            output, inputs.seq_lens, inputs.seq_data
        )
        return self.clsfier(output)

    def _run_multi_seq_blocks(
        self,
        q_tokens_list: list,
        ns_tokens: torch.Tensor,
        seq_tokens_list: list,
        seq_masks_list: list,
        apply_dropout: bool = True,
        inputs: Optional["ModelInput"] = None,
        return_aux_logits: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        """Run the multi-sequence block stack and produce the final output.

        Two modes:
        - Stack mode (default): walks ``self.blocks`` in order, exactly the
          legacy behavior.
        - Shared-block loop mode (``self.use_shared_block_loop=True``):
          reuses ``self.blocks[0]`` for ``self.loop_num_loops`` rounds.

        When ``return_aux_logits=True`` the method additionally emits a
        list of per-round classification logits for every round *except* the
        last one (the last round becomes the main supervision logit and is
        returned via the normal forward path). ``inputs`` is required in
        this case so that global-time / classifier can run per-loop.
        """
        if apply_dropout:
            q_tokens_list = [self.emb_dropout(q) for q in q_tokens_list]
            ns_tokens = self.emb_dropout(ns_tokens)
            seq_tokens_list = [self.emb_dropout(s) for s in seq_tokens_list]

        # Cache pre-block state so DIN/raw_seq_din can reference embeddings
        # that have NOT been mutated by the encoder + cross-attn loop.
        raw_seq_tokens_list = list(seq_tokens_list)
        raw_seq_masks_list = list(seq_masks_list)

        if self.use_shared_block_loop:
            num_iters = self.loop_num_loops
        else:
            num_iters = len(self.blocks)

        curr_qs = q_tokens_list
        curr_ns = ns_tokens
        curr_seqs = list(seq_tokens_list)
        curr_masks = list(seq_masks_list)

        aux_logits_list: List[torch.Tensor] = []

        for k in range(num_iters):
            # In loop mode we reuse blocks[0]; in stack mode we walk blocks[k].
            block = self.blocks[0] if self.use_shared_block_loop else self.blocks[k]
            # Precompute RoPE cos/sin for each sequence (lengths may shrink
            # after a LongerEncoder pass, so this must be re-done per loop).
            rope_cos_list = None
            rope_sin_list = None
            if self.rotary_emb is not None:
                rope_cos_list = []
                rope_sin_list = []
                device = curr_seqs[0].device
                for seq_i in curr_seqs:
                    seq_len = seq_i.shape[1]
                    cos, sin = self.rotary_emb(seq_len, device)
                    rope_cos_list.append(cos)
                    rope_sin_list.append(sin)

            curr_qs, curr_ns, curr_seqs, curr_masks = block(
                q_tokens_list=curr_qs,
                ns_tokens=curr_ns,
                seq_tokens_list=curr_seqs,
                seq_padding_masks=curr_masks,
                rope_cos_list=rope_cos_list,
                rope_sin_list=rope_sin_list,
            )

            is_last = (k == num_iters - 1)
            # Process supervision only fires in shared-block loop mode.
            # In stack mode aux_logits_list stays empty, so the baseline
            # ``--num_hyformer_blocks=2`` behavior is fully preserved.
            collect_aux = (
                return_aux_logits and self.use_shared_block_loop and not is_last
            )
            if collect_aux:
                assert inputs is not None, (
                    "return_aux_logits=True requires inputs (for global-time "
                    "features and the classifier head)."
                )
                output_k = self._compute_output_from_state(
                    curr_qs, curr_ns, curr_seqs, curr_masks,
                    raw_seq_tokens_list, raw_seq_masks_list,
                )
                aux_logits_list.append(self._finalize_to_logits(output_k, inputs))

        output = self._compute_output_from_state(
            curr_qs, curr_ns, curr_seqs, curr_masks,
            raw_seq_tokens_list, raw_seq_masks_list,
        )

        if return_aux_logits:
            return output, aux_logits_list
        return output

    def _add_global_time_features(
        self,
        output: torch.Tensor,
        timestamp: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_global_time_features and not self.use_global_day_bucket:
            return output

        ts = timestamp.to(device=output.device, dtype=torch.float32)
        if self.use_global_time_features:
            day_phase = torch.remainder(ts, 86400.0) / 86400.0
            week_phase = torch.remainder(ts, 604800.0) / 604800.0
            two_pi = 2.0 * math.pi
            time_feats = torch.stack([
                torch.sin(two_pi * day_phase),
                torch.cos(two_pi * day_phase),
                torch.sin(two_pi * week_phase),
                torch.cos(two_pi * week_phase),
            ], dim=-1)
            output = output + self.global_time_scale * self.global_time_proj(time_feats)
        if self.use_global_day_bucket:
            day_ids = torch.div(timestamp.to(output.device), 86400, rounding_mode='floor').long()
            output = output + self.global_day_embedding(torch.remainder(day_ids, 512))
        return output

    def _add_global_seq_len_features(
        self,
        output: torch.Tensor,
        seq_lens: dict,
        seq_data: dict,
    ) -> torch.Tensor:
        if not self.use_global_seq_len_features:
            return output

        len_feats = []
        for domain in self.seq_domains:
            lengths = seq_lens[domain].to(device=output.device, dtype=torch.float32)
            max_len = float(seq_data[domain].shape[2])
            len_feats.append(lengths / max_len)
            len_feats.append(torch.log1p(lengths) / math.log1p(max_len))
        return output + self.global_seq_len_proj(torch.stack(len_feats, dim=-1))

    def _add_missing_indicator_tokens(
        self,
        inputs: ModelInput,
        user_ns: torch.Tensor,
        item_ns: torch.Tensor,
        user_dense_tok: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if not self.use_missing_indicators:
            return user_ns, item_ns, user_dense_tok

        B = user_ns.shape[0]
        user_missing = inputs.user_int_missing_feats.to(device=user_ns.device, dtype=torch.float32)
        user_ns = user_ns + F.silu(
            self.user_int_missing_proj(user_missing)
        ).view(B, self.num_user_ns, self.d_model)

        item_missing = inputs.item_int_missing_feats.to(device=item_ns.device, dtype=torch.float32)
        item_ns = item_ns + F.silu(
            self.item_int_missing_proj(item_missing)
        ).view(B, self.num_item_ns, self.d_model)

        if user_dense_tok is not None:
            dense_missing = inputs.user_dense_missing_feats.to(
                device=user_dense_tok.device, dtype=torch.float32)
            user_dense_tok = user_dense_tok + F.silu(
                self.user_dense_missing_proj(dense_missing)
            ).unsqueeze(1)

        return user_ns, item_ns, user_dense_tok

    def _transform_user_dense_feats(self, user_dense_feats: torch.Tensor) -> torch.Tensor:
        if not self.use_dense_stat_log1p or not self.dense_stat_log1p_slices:
            return user_dense_feats

        transformed = user_dense_feats.clone()
        for offset, length in self.dense_stat_log1p_slices:
            values = transformed[:, offset:offset + length]
            transformed[:, offset:offset + length] = torch.log1p(torch.clamp(values, min=0.0))
        return transformed

    def _build_ns_and_seq_tokens(
        self, inputs: ModelInput
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        """Tokenize NS + per-domain sequences once and return all reusable parts.

        Returns:
            ns_tokens: (B, num_ns, D)
            seq_tokens_list: per-domain pre-encoder token embeddings
            seq_masks_list: per-domain padding masks aligned with the above
            q_tokens_list: per-domain query tokens
        """
        # UE Pair Fusion path: compute paired (int, dense) fusion from the
        # ORIGINAL inputs, then zero out the paired columns in BOTH int and
        # dense inputs so the regular NS / dense paths cannot double count
        # the same signal. The fusion result is added as a zero-init residual
        # to user_dense_tok below.
        ue_pair_residual: Optional[torch.Tensor] = None
        user_int_feats_in = inputs.user_int_feats
        user_dense_feats_in = inputs.user_dense_feats
        if self.use_ue_pair_fusion and not self.ue_pair_fusion.is_noop:
            ue_pair_residual = self.ue_pair_fusion(
                user_int_feats_in, user_dense_feats_in
            )
            # Mask out the paired int columns (zero -> embedding padding_idx=0).
            user_int_feats_in = user_int_feats_in.clone()
            for off, ln in self.ue_pair_int_slices:
                user_int_feats_in[:, off:off + ln] = 0
            # Mask out the paired dense columns (zero contributions to Linear).
            user_dense_feats_in = user_dense_feats_in.clone()
            for off, ln in self.ue_pair_dense_slices:
                user_dense_feats_in[:, off:off + ln] = 0.0

        user_ns = self.user_ns_tokenizer(user_int_feats_in)
        item_ns = self.item_ns_tokenizer(inputs.item_int_feats)

        user_dense_tok = None
        if self.has_user_dense:
            user_dense_feats = self._transform_user_dense_feats(user_dense_feats_in)
            user_dense_tok = F.silu(self.user_dense_proj(user_dense_feats)).unsqueeze(1)
        if ue_pair_residual is not None:
            residual = ue_pair_residual.to(
                dtype=user_ns.dtype, device=user_ns.device
            ).unsqueeze(1)  # (B, 1, D)
            if user_dense_tok is not None:
                user_dense_tok = user_dense_tok + residual
            else:
                # Fallback: add onto user_ns[:, :1, :] when user_dense is absent.
                user_ns = torch.cat(
                    [user_ns[:, :1, :] + residual, user_ns[:, 1:, :]], dim=1
                )
        user_ns, item_ns, user_dense_tok = self._add_missing_indicator_tokens(
            inputs, user_ns, item_ns, user_dense_tok)

        # A2: add attribute hard-hit residual to user_dense_tok (or user_ns[:,0] as fallback).
        if self.use_attr_hit_features and inputs.attr_hit_feats.shape[-1] > 0:
            attr_delta = self.attr_hit_proj(
                inputs.attr_hit_feats.to(dtype=user_ns.dtype, device=user_ns.device)
            ).unsqueeze(1)  # (B, 1, D)
            if user_dense_tok is not None:
                user_dense_tok = user_dense_tok + attr_delta
            else:
                user_ns = torch.cat(
                    [user_ns[:, :1, :] + attr_delta, user_ns[:, 1:, :]], dim=1)

        ns_parts = [user_ns]
        if user_dense_tok is not None:
            ns_parts.append(user_dense_tok)
        ns_parts.append(item_ns)
        if self.has_item_dense:
            item_dense_tok = F.silu(self.item_dense_proj(inputs.item_dense_feats)).unsqueeze(1)
            ns_parts.append(item_dense_tok)
        ns_tokens = torch.cat(ns_parts, dim=1)

        seq_tokens_list: List[torch.Tensor] = []
        seq_masks_list: List[torch.Tensor] = []
        for domain in self.seq_domains:
            tokens = self._embed_seq_domain(
                inputs.seq_data[domain],
                self._seq_embs[domain], self._seq_proj[domain],
                self._seq_is_id[domain], self._seq_emb_index[domain],
                inputs.seq_time_buckets[domain],
                inputs.seq_time_feats.get(domain))
            seq_tokens_list.append(tokens)
            mask = self._make_padding_mask(
                inputs.seq_lens[domain], inputs.seq_data[domain].shape[2])
            seq_masks_list.append(mask)

        q_tokens_list = self.query_generator(ns_tokens, seq_tokens_list, seq_masks_list)
        return ns_tokens, seq_tokens_list, seq_masks_list, q_tokens_list

    def forward(self, inputs: ModelInput) -> torch.Tensor:
        """Runs the forward pass of the PCVRHyFormer model."""
        ns_tokens, seq_tokens_list, seq_masks_list, q_tokens_list = (
            self._build_ns_and_seq_tokens(inputs))

        output = self._run_multi_seq_blocks(
            q_tokens_list, ns_tokens, seq_tokens_list, seq_masks_list,
            apply_dropout=self.training,
        )
        return self._finalize_to_logits(output, inputs)

    def forward_train(
        self, inputs: ModelInput
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Training-time forward that also exposes per-loop auxiliary logits.

        Always returns ``(final_logits, aux_logits_list)``. When
        ``use_shared_block_loop`` is False (or ``loop_num_loops <= 1``),
        ``aux_logits_list`` is empty and the result matches ``forward``.
        """
        ns_tokens, seq_tokens_list, seq_masks_list, q_tokens_list = (
            self._build_ns_and_seq_tokens(inputs))

        result = self._run_multi_seq_blocks(
            q_tokens_list, ns_tokens, seq_tokens_list, seq_masks_list,
            apply_dropout=self.training,
            inputs=inputs,
            return_aux_logits=True,
        )
        # In return_aux_logits=True branch we always get a tuple.
        output, aux_logits_list = result  # type: ignore[misc]
        final_logits = self._finalize_to_logits(output, inputs)
        return final_logits, aux_logits_list

    def predict(self, inputs: ModelInput) -> Tuple[torch.Tensor, torch.Tensor]:
        """Runs inference without dropout, returning both logits and the
        pre-classifier feature vector."""
        ns_tokens, seq_tokens_list, seq_masks_list, q_tokens_list = (
            self._build_ns_and_seq_tokens(inputs))

        output = self._run_multi_seq_blocks(
            q_tokens_list, ns_tokens, seq_tokens_list, seq_masks_list,
            apply_dropout=False,
        )
        output = self._add_global_time_features(output, inputs.timestamp)
        output = self._add_global_seq_len_features(output, inputs.seq_lens, inputs.seq_data)
        logits = self.clsfier(output)
        return logits, output
