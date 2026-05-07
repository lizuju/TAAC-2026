"""PCVRHyFormer: A hybrid transformer model for post-click conversion rate prediction."""

import logging
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, NamedTuple, Tuple, Optional, Union


class ModelInput(NamedTuple):
    user_int_feats: torch.Tensor
    item_int_feats: torch.Tensor
    user_dense_feats: torch.Tensor
    item_dense_feats: torch.Tensor
    seq_data: dict        # {domain: tensor [B, S, L]}
    seq_lens: dict        # {domain: tensor [B]}
    seq_time_buckets: dict  # {domain: tensor [B, L]}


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
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.rope_on_q = rope_on_q
        self.dropout = dropout

        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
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
        ln_mode: str = 'pre'
    ) -> None:
        super().__init__()
        self.ln_mode = ln_mode

        self.attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=False,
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


class QuantileTrendEncoder(nn.Module):
    """Encodes three rank-vector dense features into one NS token."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        mid_dim = max(16, d_model // 2)
        self.conv1 = nn.Conv1d(3, mid_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(mid_dim, d_model, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.norm = nn.LayerNorm(d_model)

        # Start as a near no-op residual source; the model can learn trend usage
        # only when the quantile features help validation.
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x of shape (B, 3, 10). Returns: (B, D)."""
        x = F.silu(self.conv1(x))
        x = self.conv2(x)
        x = self.pool(x).squeeze(-1)
        return self.norm(x)


class DenseGroupProjector(nn.Module):
    """Splits user_dense into typed groups and emits three NS tokens.

    The fid groups follow the TAAC v7 diagram:
    - emb/stat-like group: fids 61 and 87
    - raw statistic group: fids 62..66
    - quantile trend group: fids 89..91, each expected to have length 10

    Missing fids are tolerated and simply contribute a zero token.
    """

    EMB_FIDS = (61, 87)
    STAT_FIDS = (62, 63, 64, 65, 66)
    QUANTILE_FIDS = (89, 90, 91)

    def __init__(
        self,
        feature_specs: List[Tuple[int, int, int]],
        d_model: int,
    ) -> None:
        super().__init__()
        self.feature_specs = feature_specs
        self.fid_to_entry = {fid: (offset, length) for fid, offset, length in feature_specs}
        self.d_model = d_model

        emb_dim = sum(self.fid_to_entry[fid][1] for fid in self.EMB_FIDS
                      if fid in self.fid_to_entry)
        stat_dim = sum(self.fid_to_entry[fid][1] for fid in self.STAT_FIDS
                       if fid in self.fid_to_entry)

        self.emb_proj = (
            nn.Sequential(nn.Linear(emb_dim, d_model), nn.LayerNorm(d_model))
            if emb_dim > 0 else None
        )
        self.stat_proj = (
            nn.Sequential(nn.Linear(stat_dim, d_model), nn.LayerNorm(d_model))
            if stat_dim > 0 else None
        )
        self.quantile_encoder = QuantileTrendEncoder(d_model)

    def _collect_group(
        self,
        dense_feats: torch.Tensor,
        fids: Tuple[int, ...],
    ) -> Optional[torch.Tensor]:
        parts = []
        for fid in fids:
            if fid not in self.fid_to_entry:
                continue
            offset, length = self.fid_to_entry[fid]
            parts.append(dense_feats[:, offset:offset + length])
        if not parts:
            return None
        return torch.cat(parts, dim=-1)

    def _collect_quantiles(self, dense_feats: torch.Tensor) -> torch.Tensor:
        rows = []
        B = dense_feats.shape[0]
        for fid in self.QUANTILE_FIDS:
            if fid not in self.fid_to_entry:
                row = dense_feats.new_zeros(B, 10)
            else:
                offset, length = self.fid_to_entry[fid]
                raw = dense_feats[:, offset:offset + length]
                if length >= 10:
                    row = raw[:, :10]
                else:
                    row = F.pad(raw, (0, 10 - length))
            rows.append(row)
        return torch.stack(rows, dim=1)  # (B, 3, 10)

    def forward(self, dense_feats: torch.Tensor) -> torch.Tensor:
        B = dense_feats.shape[0]
        zero = dense_feats.new_zeros(B, self.d_model)

        emb_group = self._collect_group(dense_feats, self.EMB_FIDS)
        if emb_group is None or self.emb_proj is None:
            emb_tok = zero
        else:
            emb_tok = F.silu(self.emb_proj(F.normalize(emb_group, p=2, dim=-1)))

        stat_group = self._collect_group(dense_feats, self.STAT_FIDS)
        if stat_group is None or self.stat_proj is None:
            stat_tok = zero
        else:
            stat_tok = F.silu(self.stat_proj(torch.log1p(torch.clamp(stat_group, min=0.0))))

        quantile_tok = F.silu(self.quantile_encoder(self._collect_quantiles(dense_feats)))
        return torch.stack([emb_tok, stat_tok, quantile_tok], dim=1)


class SemanticSeqEmbedder(nn.Module):
    """Role-aware sequence embedder for TAAC v7.

    Each domain token is the sum of item/action/stat roles plus optional
    high-signal "other" side-info, time and domain embeddings. Output shape
    remains (B, L, D), so downstream blocks do not need dataset changes.
    """

    ROLE_MAP: Dict[str, Dict[str, Union[int, List[int], None]]] = {
        'seq_a': {
            'item': 38, 'action': 40, 'stat': [42, 43, 44, 45],
            'other': [41, 46],
        },
        'seq_b': {
            'item': 69, 'action': 68, 'stat': list(range(70, 80)),
            'other': [88],
        },
        'seq_c': {
            'item': 29, 'action': 28, 'stat': list(range(30, 38)),
            'other': [47],
        },
        'seq_d': {
            'item': None, 'action': 17, 'stat': list(range(18, 26)),
            'other': [],
        },
    }

    def __init__(
        self,
        seq_vocab_sizes: Dict[str, List[int]],
        seq_feature_ids: Dict[str, List[int]],
        d_model: int,
        emb_dim: int,
        emb_skip_threshold: int = 0,
        semantic_hash_bucket_size: int = 500000,
        use_semantic_other: bool = False,
        semantic_role_dropout: float = 0.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.seq_domains = sorted(seq_vocab_sizes.keys())
        self.seq_feature_ids = seq_feature_ids
        self.d_model = d_model
        self.emb_dim = emb_dim
        self.semantic_hash_bucket_size = semantic_hash_bucket_size
        self.use_semantic_other = use_semantic_other
        self.semantic_role_dropout = semantic_role_dropout
        self.dropout = nn.Dropout(dropout)
        self.domain_to_idx = {domain: i for i, domain in enumerate(self.seq_domains)}
        self.domain_embedding = nn.Embedding(len(self.seq_domains), d_model)
        self.out_norm = nn.LayerNorm(d_model)

        self.item_embs = nn.ModuleDict()
        self.item_projs = nn.ModuleDict()
        self.action_embs = nn.ModuleDict()
        self.action_projs = nn.ModuleDict()
        self.other_embs = nn.ModuleDict()
        self.other_projs = nn.ModuleDict()
        self.stat_projs = nn.ModuleDict()
        self.role_indices: Dict[str, Dict[str, Union[int, List[int], None]]] = {}
        self.role_vocab_sizes: Dict[str, Dict[str, Optional[int]]] = {}
        self.role_hash_sizes: Dict[str, Dict[str, Optional[int]]] = {}
        self.other_specs: Dict[str, List[Tuple[int, str]]] = {}
        self.other_key_to_domain: Dict[str, str] = {}
        self.skipped_roles: Dict[str, int] = {}
        self.hashed_roles: Dict[str, int] = {}
        self.other_roles: Dict[str, int] = {}

        for domain in self.seq_domains:
            fids = seq_feature_ids.get(domain, [])
            vocab_sizes = seq_vocab_sizes[domain]
            fid_to_idx = {fid: i for i, fid in enumerate(fids)}
            role_cfg = self.ROLE_MAP.get(domain, {})
            self.role_indices[domain] = {'item': None, 'action': None, 'stat': []}
            self.role_vocab_sizes[domain] = {'item': None, 'action': None}
            self.role_hash_sizes[domain] = {'item': None, 'action': None}
            self.other_specs[domain] = []
            skipped = 0
            hashed = 0
            other_count = 0

            for role in ('item', 'action'):
                fid = role_cfg.get(role)
                if fid is None or fid not in fid_to_idx:
                    continue
                idx = fid_to_idx[int(fid)]
                vs = int(vocab_sizes[idx])
                self.role_indices[domain][role] = idx
                self.role_vocab_sizes[domain][role] = vs
                if vs <= 0:
                    skipped += 1
                    continue
                use_hash = (
                    semantic_hash_bucket_size > 0
                    and (
                        vs > semantic_hash_bucket_size
                        or (emb_skip_threshold > 0 and vs > emb_skip_threshold)
                    )
                )
                if use_hash:
                    num_embeddings = semantic_hash_bucket_size + 1
                    self.role_hash_sizes[domain][role] = semantic_hash_bucket_size
                    hashed += 1
                else:
                    num_embeddings = vs + 1
                emb = nn.Embedding(num_embeddings, emb_dim, padding_idx=0)
                proj = nn.Sequential(nn.Linear(emb_dim, d_model), nn.LayerNorm(d_model))
                if role == 'item':
                    self.item_embs[domain] = emb
                    self.item_projs[domain] = proj
                else:
                    self.action_embs[domain] = emb
                    self.action_projs[domain] = proj

            if use_semantic_other:
                for fid in role_cfg.get('other', []):
                    if fid not in fid_to_idx:
                        continue
                    idx = fid_to_idx[int(fid)]
                    vs = int(vocab_sizes[idx])
                    role_key = f'{domain}_other_{fid}'
                    self.role_vocab_sizes[domain][role_key] = vs
                    self.role_hash_sizes[domain][role_key] = None
                    if vs <= 0:
                        skipped += 1
                        continue
                    use_hash = (
                        semantic_hash_bucket_size > 0
                        and (
                            vs > semantic_hash_bucket_size
                            or (emb_skip_threshold > 0 and vs > emb_skip_threshold)
                        )
                    )
                    if use_hash:
                        num_embeddings = semantic_hash_bucket_size + 1
                        self.role_hash_sizes[domain][role_key] = semantic_hash_bucket_size
                        hashed += 1
                    else:
                        num_embeddings = vs + 1
                    self.other_embs[role_key] = nn.Embedding(
                        num_embeddings, emb_dim, padding_idx=0)
                    self.other_projs[role_key] = nn.Sequential(
                        nn.Linear(emb_dim, d_model), nn.LayerNorm(d_model))
                    self.other_specs[domain].append((idx, role_key))
                    self.other_key_to_domain[role_key] = domain
                    other_count += 1

            stat_indices = [
                fid_to_idx[fid]
                for fid in role_cfg.get('stat', [])
                if fid in fid_to_idx
            ]
            self.role_indices[domain]['stat'] = stat_indices
            if stat_indices:
                self.stat_projs[domain] = nn.Sequential(
                    nn.Linear(len(stat_indices), d_model),
                    nn.LayerNorm(d_model),
                )
            self.skipped_roles[domain] = skipped
            self.hashed_roles[domain] = hashed
            self.other_roles[domain] = other_count

    def init_embedding_weights(self) -> None:
        for emb in (
            list(self.item_embs.values())
            + list(self.action_embs.values())
            + list(self.other_embs.values())
        ):
            nn.init.xavier_normal_(emb.weight.data)
            emb.weight.data[0, :] = 0
        nn.init.xavier_normal_(self.domain_embedding.weight.data)

    def iter_role_embeddings(self):
        for domain, emb in self.item_embs.items():
            vs = self.role_vocab_sizes[domain]['item']
            if vs is not None:
                yield int(vs), emb
        for domain, emb in self.action_embs.items():
            vs = self.role_vocab_sizes[domain]['action']
            if vs is not None:
                yield int(vs), emb
        for role_key, emb in self.other_embs.items():
            domain = self.other_key_to_domain[role_key]
            vs = self.role_vocab_sizes[domain].get(role_key)
            if vs is not None:
                yield int(vs), emb

    def _role_ids(self, domain: str, role: str, raw_ids: torch.Tensor) -> torch.Tensor:
        """Map raw ids to embedding ids, preserving 0 as padding.

        High-cardinality semantic roles use hash buckets instead of being
        dropped. Non-zero ids map to [1, bucket_size], while 0 remains padding.
        """
        hash_size = self.role_hash_sizes[domain].get(role)
        raw_ids = raw_ids.long()
        if hash_size is None:
            vs = self.role_vocab_sizes[domain].get(role)
            if vs is None:
                return raw_ids
            valid = (raw_ids > 0) & (raw_ids <= int(vs))
            return torch.where(valid, raw_ids, torch.zeros_like(raw_ids))
        nonzero = raw_ids > 0
        hashed = ((torch.clamp(raw_ids, min=1) - 1) % hash_size) + 1
        return torch.where(nonzero, hashed, torch.zeros_like(raw_ids))

    def _drop_role(self, role_emb: torch.Tensor) -> torch.Tensor:
        """Drops whole semantic role channels to reduce ID memorization."""
        if not self.training or self.semantic_role_dropout <= 0:
            return role_emb
        keep = torch.rand(
            role_emb.shape[0], 1, 1, device=role_emb.device,
            dtype=role_emb.dtype,
        ) >= self.semantic_role_dropout
        return role_emb * keep

    def forward(
        self,
        domain: str,
        seq: torch.Tensor,
        time_bucket_ids: torch.Tensor,
        time_embedding: Optional[nn.Embedding] = None,
    ) -> torch.Tensor:
        B, _, L = seq.shape
        token = seq.new_zeros(B, L, self.d_model, dtype=torch.float)
        indices = self.role_indices[domain]

        item_idx = indices['item']
        if isinstance(item_idx, int) and domain in self.item_embs:
            item_ids = self._role_ids(domain, 'item', seq[:, item_idx, :])
            item_e = self.item_embs[domain](item_ids)
            item_e = self._drop_role(item_e)
            token = token + self.item_projs[domain](self.dropout(item_e))

        action_idx = indices['action']
        if isinstance(action_idx, int) and domain in self.action_embs:
            action_ids = self._role_ids(domain, 'action', seq[:, action_idx, :])
            action_e = self.action_embs[domain](action_ids)
            token = token + self.action_projs[domain](self.dropout(action_e))

        stat_indices = indices['stat']
        if isinstance(stat_indices, list) and stat_indices and domain in self.stat_projs:
            stat_raw = seq[:, stat_indices, :].transpose(1, 2).float()  # (B, L, num_stat)
            stat_raw = torch.log1p(torch.clamp(stat_raw, min=0.0))
            token = token + F.silu(self.stat_projs[domain](stat_raw))

        for other_idx, role_key in self.other_specs.get(domain, []):
            other_ids = self._role_ids(domain, role_key, seq[:, other_idx, :])
            other_e = self.other_embs[role_key](other_ids)
            other_e = self._drop_role(other_e)
            token = token + self.other_projs[role_key](self.dropout(other_e))

        if time_embedding is not None:
            token = token + time_embedding(time_bucket_ids)

        domain_idx = torch.tensor(self.domain_to_idx[domain], device=seq.device)
        token = token + self.domain_embedding(domain_idx).view(1, 1, -1)
        return self.out_norm(token)


class TokenSE(nn.Module):
    """Squeeze-excitation over token positions."""

    def __init__(self, num_tokens: int, reduce: int = 4) -> None:
        super().__init__()
        hidden = max(1, num_tokens // reduce)
        self.fc1 = nn.Linear(num_tokens, hidden)
        self.fc2 = nn.Linear(hidden, num_tokens)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        score = x.mean(dim=-1)  # (B, T)
        if padding_mask is not None:
            score = score.masked_fill(padding_mask, 0.0)
        gate = 0.1 * torch.tanh(self.fc2(F.silu(self.fc1(score)))).unsqueeze(-1)
        if padding_mask is not None:
            gate = gate.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        return x * (1.0 + gate)


class DomainGate(nn.Module):
    """NS-conditioned softmax over domain summaries."""

    def __init__(self, d_model: int, num_domains: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, num_domains),
        )
        self.fused_norm = nn.LayerNorm(d_model)
        self.residual_scale = nn.Parameter(torch.tensor(0.0))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(
        self,
        ns_tokens: torch.Tensor,
        seq_tokens_list: List[torch.Tensor],
        seq_masks_list: List[torch.Tensor],
    ) -> torch.Tensor:
        summaries = []
        for seq_tokens, mask in zip(seq_tokens_list, seq_masks_list):
            valid = (~mask).unsqueeze(-1).float()
            count = valid.sum(dim=1).clamp(min=1.0)
            summaries.append((seq_tokens * valid).sum(dim=1) / count)
        domain_summary = torch.stack(summaries, dim=1)  # (B, S, D)
        ns_mean = ns_tokens.mean(dim=1)
        weights = torch.softmax(self.gate(ns_mean), dim=-1).unsqueeze(-1)
        fused = (domain_summary * weights).sum(dim=1)
        scale = torch.tanh(self.residual_scale)
        return ns_tokens + scale * self.fused_norm(fused).unsqueeze(1)


class LowRankCrossNet(nn.Module):
    """Low-rank DCN-style explicit cross feature interaction."""

    def __init__(self, d_model: int, num_layers: int = 2, rank: Optional[int] = None) -> None:
        super().__init__()
        rank = rank or max(1, d_model // 2)
        self.u_layers = nn.ModuleList([
            nn.Linear(d_model, rank, bias=False)
            for _ in range(num_layers)
        ])
        self.v_layers = nn.ModuleList([
            nn.Linear(rank, d_model, bias=False)
            for _ in range(num_layers)
        ])
        self.biases = nn.ParameterList([
            nn.Parameter(torch.zeros(d_model))
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        x = x0
        for u, v, b in zip(self.u_layers, self.v_layers, self.biases):
            cross = v(u(x))
            x = x + x0 * cross + b
        return self.norm(x)


class AdvancedPredictionHead(nn.Module):
    """Slightly stronger v7 prediction head after LowRankCrossNet."""

    def __init__(self, d_model: int, action_num: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, action_num),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HomogeneousHybridBlock(nn.Module):
    """TAAC v7 homogeneous block: seq evolve, NS reads seq, then token mixing."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_ns: int,
        num_sequences: int,
        seq_encoder_type: str,
        hidden_mult: int,
        dropout: float,
        top_k: int,
        causal: bool,
        mixed_recent_k: int = 32,
        cross_recent_k: int = 0,
        residual_scale_init: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_ns = num_ns
        self.num_sequences = num_sequences
        self.mixed_recent_k = mixed_recent_k
        self.cross_recent_k = cross_recent_k
        self.ns_cross_scale = nn.Parameter(torch.tensor(float(residual_scale_init)))
        self.mixed_attn_scale = nn.Parameter(torch.tensor(float(residual_scale_init)))
        self.ffn_scale = nn.Parameter(torch.tensor(float(residual_scale_init)))

        self.seq_encoders = nn.ModuleList([
            create_sequence_encoder(
                encoder_type=seq_encoder_type,
                d_model=d_model,
                num_heads=num_heads,
                hidden_mult=hidden_mult,
                dropout=dropout,
                top_k=top_k,
                causal=causal,
            )
            for _ in range(num_sequences)
        ])
        self.ns_cross = CrossAttention(d_model, num_heads, dropout, ln_mode='pre')
        self.mixed_norm = nn.LayerNorm(d_model)
        self.mixed_self_attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=False,
        )
        self.mixed_post_norm = nn.LayerNorm(d_model)
        hidden_dim = d_model * hidden_mult
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )
        self.token_se = TokenSE(num_ns + num_sequences * mixed_recent_k)

    def _gather_recent(
        self,
        seq_tokens: torch.Tensor,
        mask: torch.Tensor,
        k: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, D = seq_tokens.shape
        k = self.mixed_recent_k if k is None else k
        device = seq_tokens.device
        valid_len = (~mask).sum(dim=1)
        actual_k = torch.clamp(valid_len, max=k)
        start = valid_len - actual_k
        offsets = torch.arange(k, device=device).unsqueeze(0).expand(B, -1)
        idx = torch.clamp(start.unsqueeze(1) + offsets, min=0, max=max(L - 1, 0))
        gathered = torch.gather(seq_tokens, 1, idx.unsqueeze(-1).expand(-1, -1, D))
        pad_count = k - actual_k
        new_mask = torch.arange(k, device=device).unsqueeze(0) < pad_count.unsqueeze(1)
        gathered = gathered * (~new_mask).unsqueeze(-1).float()
        return gathered, new_mask

    def forward(
        self,
        ns_tokens: torch.Tensor,
        seq_tokens_list: List[torch.Tensor],
        seq_masks_list: List[torch.Tensor],
        rope_cos_list: Optional[List[torch.Tensor]] = None,
        rope_sin_list: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        next_seqs = []
        next_masks = []
        for i, seq_tokens in enumerate(seq_tokens_list):
            rc = rope_cos_list[i] if rope_cos_list is not None else None
            rs = rope_sin_list[i] if rope_sin_list is not None else None
            seq_i, mask_i = self.seq_encoders[i](
                seq_tokens,
                seq_masks_list[i],
                rope_cos=rc,
                rope_sin=rs,
            )
            next_seqs.append(seq_i)
            next_masks.append(mask_i)

        cross_seqs = []
        cross_masks = []
        if self.cross_recent_k > 0:
            for seq_i, mask_i in zip(next_seqs, next_masks):
                tok, m = self._gather_recent(seq_i, mask_i, k=self.cross_recent_k)
                cross_seqs.append(tok)
                cross_masks.append(m)
        else:
            cross_seqs = next_seqs
            cross_masks = next_masks
        all_seq = torch.cat(cross_seqs, dim=1)
        all_mask = torch.cat(cross_masks, dim=1)
        ns_crossed = self.ns_cross(ns_tokens, all_seq, all_mask)
        ns_tokens = ns_tokens + torch.tanh(self.ns_cross_scale) * (ns_crossed - ns_tokens)

        recent_tokens = []
        recent_masks = []
        for seq_i, mask_i in zip(next_seqs, next_masks):
            tok, m = self._gather_recent(seq_i, mask_i)
            recent_tokens.append(tok)
            recent_masks.append(m)
        mixed = torch.cat([ns_tokens] + recent_tokens, dim=1)
        ns_mask = torch.zeros(
            ns_tokens.shape[0],
            self.num_ns,
            dtype=torch.bool,
            device=ns_tokens.device,
        )
        mixed_mask = torch.cat([ns_mask] + recent_masks, dim=1)

        residual = mixed
        x = self.mixed_norm(mixed)
        attn_out, _ = self.mixed_self_attn(
            query=x,
            key=x,
            value=x,
            key_padding_mask=mixed_mask,
        )
        mixed = residual + torch.tanh(self.mixed_attn_scale) * attn_out

        residual = mixed
        mixed = residual + torch.tanh(self.ffn_scale) * self.ffn(self.ffn_norm(mixed))
        mixed = self.token_se(mixed, mixed_mask)
        next_ns = mixed[:, :self.num_ns, :]
        return next_ns, next_seqs, next_masks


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
        dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.self_attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=True,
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
        causal: bool = False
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
    causal: bool = False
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
        return TransformerEncoder(d_model, num_heads, hidden_mult, dropout)
    elif encoder_type == 'longer':
        return LongerEncoder(d_model, num_heads, top_k, hidden_mult, dropout, causal)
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
        rank_mixer_mode: str = 'full'
    ) -> None:
        super().__init__()
        self.num_sequences = num_sequences
        self.num_queries = num_queries
        self.num_ns = num_ns

        # Independent sequence encoder per sequence
        self.seq_encoders = nn.ModuleList([
            create_sequence_encoder(
                encoder_type=seq_encoder_type,
                d_model=d_model,
                num_heads=num_heads,
                hidden_mult=hidden_mult,
                dropout=dropout,
                top_k=top_k,
                causal=causal
            )
            for _ in range(num_sequences)
        ])

        # Independent cross-attention per sequence
        self.cross_attns = nn.ModuleList([
            CrossAttention(
                d_model=d_model,
                num_heads=num_heads,
                dropout=dropout,
                ln_mode='pre'
            )
            for _ in range(num_sequences)
        ])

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
    ) -> None:
        """Initializes RankMixerNSTokenizer.

        Args:
            feature_specs: [(vocab_size, offset, length), ...] per feature.
            groups: List of feature index groups (defines semantic ordering).
            emb_dim: Embedding dimension per feature.
            d_model: Output token dimension.
            num_ns_tokens: Number of NS tokens to produce (T segments).
            emb_skip_threshold: Skip embedding for features with vocab > threshold.
        """
        super().__init__()
        self.feature_specs = feature_specs
        self.groups = groups
        self.emb_dim = emb_dim
        self.num_ns_tokens = num_ns_tokens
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

        # Compute total embedding dim: sum of all fids across all groups
        total_num_fids = sum(len(g) for g in groups)
        total_emb_dim = total_num_fids * emb_dim

        # Pad total_emb_dim to be divisible by num_ns_tokens
        self.chunk_dim = math.ceil(total_emb_dim / num_ns_tokens)
        self.padded_total_dim = self.chunk_dim * num_ns_tokens
        self._pad_size = self.padded_total_dim - total_emb_dim

        # Per-chunk projection: chunk_dim -> d_model with LayerNorm
        self.token_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.chunk_dim, d_model),
                nn.LayerNorm(d_model),
            )
            for _ in range(num_ns_tokens)
        ])

        logging.info(
            f"RankMixerNSTokenizer: {total_num_fids} fids, "
            f"total_emb_dim={total_emb_dim}, chunk_dim={self.chunk_dim}, "
            f"num_ns_tokens={num_ns_tokens}, pad={self._pad_size}"
        )

    def forward(self, int_feats: torch.Tensor) -> torch.Tensor:
        """Embeds all features, concatenates, splits, and projects.

        Args:
            int_feats: (B, total_int_dim) concatenated integer features.

        Returns:
            (B, num_ns_tokens, d_model) tensor.
        """
        # 1. Embed all fids in group order → flat cat
        all_embs = []
        for group in self.groups:
            for fid_idx in group:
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
        seq_feature_ids: Optional["dict[str, List[int]]"] = None,
        user_dense_feature_specs: Optional[List[Tuple[int, int, int]]] = None,
        # NS grouping config (grouped by fid index)
        user_ns_groups: Optional[List[List[int]]] = None,
        item_ns_groups: Optional[List[List[int]]] = None,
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
        # NS tokenizer variant
        ns_tokenizer_type: str = 'rankmixer',
        user_ns_tokens: int = 0,
        item_ns_tokens: int = 0,
        # Experimental structure switches. All default to False so old
        # checkpoints and baseline runs keep the original architecture.
        use_target_aware_seq: bool = False,
        use_seq_domain_gate: bool = False,
        use_ns_seq_modulation: bool = False,
        use_taac_v7: bool = False,
        no_dense_groups: bool = False,
        no_semantic_seq: bool = False,
        no_domain_gate: bool = False,
        no_lowrank_cross_head: bool = False,
        semantic_hash_bucket_size: int = 500000,
        use_semantic_other: bool = False,
        semantic_role_dropout: float = 0.0,
        taac_cross_recent_k: int = 0,
        taac_residual_scale_init: float = 0.0,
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
        self.ns_tokenizer_type = ns_tokenizer_type
        self.use_target_aware_seq = use_target_aware_seq
        self.use_seq_domain_gate = use_seq_domain_gate
        self.use_ns_seq_modulation = use_ns_seq_modulation
        self.use_taac_v7 = use_taac_v7
        self.no_dense_groups = no_dense_groups
        self.no_semantic_seq = no_semantic_seq
        self.no_domain_gate = no_domain_gate
        self.no_lowrank_cross_head = no_lowrank_cross_head
        self.semantic_hash_bucket_size = semantic_hash_bucket_size
        self.use_semantic_other = use_semantic_other
        self.semantic_role_dropout = semantic_role_dropout
        self.taac_cross_recent_k = taac_cross_recent_k
        self.taac_residual_scale_init = taac_residual_scale_init
        self.use_semantic_seq = use_taac_v7 and not no_semantic_seq
        self.use_dense_groups = use_taac_v7 and not no_dense_groups
        self.use_taac_domain_gate = use_taac_v7 and not no_domain_gate
        self.use_lowrank_cross_head = use_taac_v7 and not no_lowrank_cross_head

        if user_ns_groups is None:
            user_ns_groups = [[i] for i in range(len(user_int_feature_specs))]
        if item_ns_groups is None:
            item_ns_groups = [[i] for i in range(len(item_int_feature_specs))]
        if seq_feature_ids is None:
            seq_feature_ids = {
                domain: list(range(len(vocab_sizes)))
                for domain, vocab_sizes in seq_vocab_sizes.items()
            }
        if user_dense_feature_specs is None:
            user_dense_feature_specs = []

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
            )
            num_user_ns = user_ns_tokens

            self.item_ns_tokenizer = RankMixerNSTokenizer(
                feature_specs=item_int_feature_specs,
                groups=item_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                num_ns_tokens=item_ns_tokens,
                emb_skip_threshold=emb_skip_threshold,
            )
            num_item_ns = item_ns_tokens
        else:
            raise ValueError(f"Unknown ns_tokenizer_type: {ns_tokenizer_type}")

        # User dense feature projection (if available)
        self.has_user_dense = user_dense_dim > 0
        if self.has_user_dense:
            if self.use_dense_groups:
                self.user_dense_group_projector = DenseGroupProjector(
                    feature_specs=user_dense_feature_specs,
                    d_model=d_model,
                )
            self.user_dense_proj = nn.Sequential(
                nn.Linear(user_dense_dim, d_model),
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
        user_dense_tokens = 3 if (self.has_user_dense and self.use_dense_groups) else (
            1 if self.has_user_dense else 0
        )
        self.num_ns = (num_user_ns + user_dense_tokens
                       + num_item_ns + (1 if self.has_item_dense else 0))

        # ================== Check d_model % T == 0 constraint (full mode only) ==================
        T = num_queries * self.num_sequences + self.num_ns
        if (not self.use_taac_v7) and rank_mixer_mode == 'full' and d_model % T != 0:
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
            self._seq_vocab_sizes[domain] = vs
            if self.use_semantic_seq:
                self._seq_embs[domain] = nn.ModuleList()
                self._seq_emb_index[domain] = [-1] * len(vs)
                self._seq_is_id[domain] = [False] * len(vs)
            else:
                embs, idx_map, is_id = _make_seq_embs(vs)
                self._seq_embs[domain] = embs
                self._seq_emb_index[domain] = idx_map
                self._seq_is_id[domain] = is_id
                self._seq_proj[domain] = nn.Sequential(
                    nn.Linear(len(vs) * emb_dim, d_model),
                    nn.LayerNorm(d_model),
                )

        if self.use_semantic_seq:
            self.semantic_seq_embedder = SemanticSeqEmbedder(
                seq_vocab_sizes=seq_vocab_sizes,
                seq_feature_ids=seq_feature_ids,
                d_model=d_model,
                emb_dim=emb_dim,
                emb_skip_threshold=emb_skip_threshold,
                semantic_hash_bucket_size=semantic_hash_bucket_size,
                use_semantic_other=use_semantic_other,
                semantic_role_dropout=semantic_role_dropout,
                dropout=dropout_rate,
            )

        # ================== Time Interval Bucket Embedding (optional) ==================
        if num_time_buckets > 0:
            self.time_embedding = nn.Embedding(num_time_buckets, d_model, padding_idx=0)

        # ================== HyFormer / TAAC Backbone Components ==================
        if self.use_taac_v7:
            self.query_generator = None
            self.blocks = nn.ModuleList()
            self.taac_blocks = nn.ModuleList([
                HomogeneousHybridBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    num_ns=self.num_ns,
                    num_sequences=self.num_sequences,
                    seq_encoder_type=seq_encoder_type,
                    hidden_mult=hidden_mult,
                    dropout=dropout_rate,
                    top_k=seq_top_k,
                    causal=seq_causal,
                    mixed_recent_k=32,
                    cross_recent_k=taac_cross_recent_k,
                    residual_scale_init=taac_residual_scale_init,
                )
                for _ in range(num_hyformer_blocks)
            ])
            if self.use_taac_domain_gate:
                self.taac_domain_gates = nn.ModuleList([
                    DomainGate(d_model, self.num_sequences)
                    for _ in range(num_hyformer_blocks)
                ])
            self.taac_ns_recalibration = TokenSE(self.num_ns)
            if self.use_lowrank_cross_head:
                self.lowrank_cross = LowRankCrossNet(d_model, num_layers=2, rank=d_model // 2)
                self.advanced_prediction_head = AdvancedPredictionHead(
                    d_model=d_model,
                    action_num=action_num,
                    dropout=dropout_rate,
                )
        else:
            # MultiSeqQueryGenerator
            self.query_generator = MultiSeqQueryGenerator(
                d_model=d_model,
                num_ns=self.num_ns,
                num_queries=num_queries,
                num_sequences=self.num_sequences,
                hidden_mult=hidden_mult,
            )

            # MultiSeqHyFormerBlock stack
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
                )
                for _ in range(num_hyformer_blocks)
            ])
            self.taac_blocks = nn.ModuleList()

        # ================== RoPE ==================
        if use_rope:
            head_dim = d_model // num_heads
            self.rotary_emb = RotaryEmbedding(dim=head_dim, base=rope_base)
        else:
            self.rotary_emb = None

        # Output projection (legacy HyFormer path only).
        if not self.use_taac_v7:
            self.output_proj = nn.Sequential(
                nn.Linear(num_queries * self.num_sequences * d_model, d_model),
                nn.LayerNorm(d_model),
            )

        # ================== Experimental Structure Branches ==================
        # Target-aware branch: use the candidate/item NS summary as query and
        # let it directly read each behavior sequence. This is a DIN-style
        # complement to the original HyFormer query tokens.
        if self.use_target_aware_seq:
            self.target_seq_attns = nn.ModuleList([
                CrossAttention(
                    d_model=d_model,
                    num_heads=num_heads,
                    dropout=dropout_rate,
                    ln_mode='pre',
                )
                for _ in range(self.num_sequences)
            ])
            self.target_seq_proj = nn.Sequential(
                nn.Linear(self.num_sequences * d_model, d_model),
                nn.LayerNorm(d_model),
            )

        # Domain gate: learn per-sample weights for seq_a/seq_b/seq_c/seq_d
        # before flattening query tokens. The gate is initialized as a normal
        # small MLP and scaled by num_sequences in forward to preserve the
        # magnitude of the original all-domains concat path.
        if self.use_seq_domain_gate:
            self.seq_domain_gate = nn.Sequential(
                nn.Linear(d_model + self.num_sequences, d_model),
                nn.SiLU(),
                nn.Linear(d_model, self.num_sequences),
            )

        # NS-conditioned sequence modulation: a lightweight InterFormer-style
        # path where non-sequence context gently adjusts each sequence domain
        # before query generation. The 0.1 scale is applied in forward.
        if self.use_ns_seq_modulation:
            self.ns_seq_modulators = nn.ModuleList([
                nn.Linear(d_model, 2 * d_model)
                for _ in range(self.num_sequences)
            ])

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
            if self.use_semantic_seq:
                for domain in self.seq_domains:
                    skipped = self.semantic_seq_embedder.skipped_roles.get(domain, 0)
                    hashed = self.semantic_seq_embedder.hashed_roles.get(domain, 0)
                    other = self.semantic_seq_embedder.other_roles.get(domain, 0)
                    if skipped > 0:
                        logging.info(
                            f"emb_skip_threshold={emb_skip_threshold}: "
                            f"{domain} semantic roles skipped {skipped}")
                    if hashed > 0:
                        logging.info(
                            f"semantic_hash_bucket_size={semantic_hash_bucket_size}: "
                            f"{domain} semantic roles hashed {hashed}")
                    if other > 0:
                        logging.info(
                            f"use_semantic_other=True: {domain} encoded "
                            f"{other} additional side-info fields")
            else:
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
        if self.use_semantic_seq:
            self.semantic_seq_embedder.init_embedding_weights()
        else:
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

        if self.use_semantic_seq:
            for vs, emb in self.semantic_seq_embedder.iter_role_embeddings():
                if int(vs) > cardinality_threshold:
                    nn.init.xavier_normal_(emb.weight.data)
                    emb.weight.data[0, :] = 0
                    reinit_ptrs.add(emb.weight.data_ptr())
                    reinit_count += 1
                else:
                    skip_count += 1
        else:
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

        return token_emb

    def _embed_seq_domain_taac_v7(
        self,
        domain: str,
        seq: torch.Tensor,
        time_bucket_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Embeds a sequence domain with the TAAC v7 semantic role embedder."""
        if self.use_semantic_seq:
            time_embedding = self.time_embedding if self.num_time_buckets > 0 else None
            return self.semantic_seq_embedder(
                domain,
                seq,
                time_bucket_ids,
                time_embedding=time_embedding,
            )
        return self._embed_seq_domain(
            seq,
            self._seq_embs[domain],
            self._seq_proj[domain],
            self._seq_is_id[domain],
            self._seq_emb_index[domain],
            time_bucket_ids,
        )

    def _build_ns_tokens(
        self,
        inputs: ModelInput,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Builds NS tokens and returns (ns_tokens, user_ns, item_ns)."""
        user_ns = self.user_ns_tokenizer(inputs.user_int_feats)
        item_ns = self.item_ns_tokenizer(inputs.item_int_feats)

        ns_parts = [user_ns]
        if self.has_user_dense:
            if self.use_dense_groups:
                user_dense_tok = self.user_dense_group_projector(inputs.user_dense_feats)
            else:
                user_dense_tok = F.silu(
                    self.user_dense_proj(inputs.user_dense_feats)
                ).unsqueeze(1)
            ns_parts.append(user_dense_tok)
        ns_parts.append(item_ns)
        if self.has_item_dense:
            item_dense_tok = F.silu(self.item_dense_proj(inputs.item_dense_feats)).unsqueeze(1)
            ns_parts.append(item_dense_tok)

        ns_tokens = torch.cat(ns_parts, dim=1)
        return ns_tokens, user_ns, item_ns

    def _build_seq_tokens(
        self,
        inputs: ModelInput,
        taac_v7: bool = False,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Builds per-domain sequence tokens and padding masks."""
        seq_tokens_list = []
        seq_masks_list = []
        for domain in self.seq_domains:
            if taac_v7:
                tokens = self._embed_seq_domain_taac_v7(
                    domain,
                    inputs.seq_data[domain],
                    inputs.seq_time_buckets[domain],
                )
            else:
                tokens = self._embed_seq_domain(
                    inputs.seq_data[domain],
                    self._seq_embs[domain],
                    self._seq_proj[domain],
                    self._seq_is_id[domain],
                    self._seq_emb_index[domain],
                    inputs.seq_time_buckets[domain],
                )
            seq_tokens_list.append(tokens)
            mask = self._make_padding_mask(
                inputs.seq_lens[domain],
                inputs.seq_data[domain].shape[2],
            )
            seq_masks_list.append(mask)
        return seq_tokens_list, seq_masks_list

    def _make_padding_mask(
        self, seq_len: torch.Tensor, max_len: int
    ) -> torch.Tensor:
        """Generates a padding mask from sequence lengths."""
        device = seq_len.device
        idx = torch.arange(max_len, device=device).unsqueeze(0)  # (1, max_len)
        return idx >= seq_len.unsqueeze(1)  # (B, max_len)

    def _apply_ns_seq_modulation(
        self,
        seq_tokens_list: list,
        ns_tokens: torch.Tensor,
    ) -> list:
        """Lightly modulates each sequence domain with NS context."""
        if not self.use_ns_seq_modulation:
            return seq_tokens_list

        ns_summary = ns_tokens.mean(dim=1)  # (B, D)
        modulated = []
        for i, seq_tokens in enumerate(seq_tokens_list):
            scale_shift = self.ns_seq_modulators[i](ns_summary)  # (B, 2D)
            scale, shift = scale_shift.chunk(2, dim=-1)
            scale = 0.1 * torch.tanh(scale).unsqueeze(1)
            shift = 0.1 * torch.tanh(shift).unsqueeze(1)
            modulated.append(seq_tokens * (1.0 + scale) + shift)
        return modulated

    def _target_aware_sequence_summary(
        self,
        item_ns: torch.Tensor,
        seq_tokens_list: list,
        seq_masks_list: list,
    ) -> torch.Tensor:
        """Uses item NS context to read every behavior sequence."""
        target_query = item_ns.mean(dim=1, keepdim=True)  # (B, 1, D)
        summaries = []
        for i, seq_tokens in enumerate(seq_tokens_list):
            summary_i = self.target_seq_attns[i](
                target_query,
                seq_tokens,
                seq_masks_list[i],
            ).squeeze(1)  # (B, D)
            summaries.append(summary_i)
        return F.silu(self.target_seq_proj(torch.cat(summaries, dim=-1)))

    def _run_multi_seq_blocks(
        self,
        q_tokens_list: list,
        ns_tokens: torch.Tensor,
        seq_tokens_list: list,
        seq_masks_list: list,
        apply_dropout: bool = True
    ) -> torch.Tensor:
        """Runs the multi-sequence block stack with dropout and output projection."""
        if apply_dropout:
            q_tokens_list = [self.emb_dropout(q) for q in q_tokens_list]
            ns_tokens = self.emb_dropout(ns_tokens)
            seq_tokens_list = [self.emb_dropout(s) for s in seq_tokens_list]

        curr_qs = q_tokens_list
        curr_ns = ns_tokens
        curr_seqs = seq_tokens_list
        curr_masks = seq_masks_list

        for block in self.blocks:
            # Precompute RoPE cos/sin for each sequence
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

        # Output: concatenate all sequences' Q tokens then project via MLP
        B = curr_qs[0].shape[0]
        if self.use_seq_domain_gate:
            ns_summary = curr_ns.mean(dim=1)  # (B, D)
            valid_ratios = torch.stack(
                [(~mask).float().mean(dim=1) for mask in curr_masks],
                dim=1,
            )  # (B, S)
            gate_logits = self.seq_domain_gate(torch.cat([ns_summary, valid_ratios], dim=-1))
            # Scale by S so uniform gates preserve the original query magnitude.
            gate = torch.softmax(gate_logits, dim=-1) * self.num_sequences
            curr_qs = [
                q * gate[:, i].view(B, 1, 1)
                for i, q in enumerate(curr_qs)
            ]

        all_q = torch.cat(curr_qs, dim=1)  # (B, Nq*S, D)
        output = all_q.view(B, -1)  # (B, Nq*S*D)
        output = self.output_proj(output)  # (B, D)

        return output

    def _run_taac_v7_blocks(
        self,
        ns_tokens: torch.Tensor,
        seq_tokens_list: List[torch.Tensor],
        seq_masks_list: List[torch.Tensor],
        apply_dropout: bool = True,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """Runs the TAAC v7 homogeneous block stack."""
        if apply_dropout:
            ns_tokens = self.emb_dropout(ns_tokens)
            seq_tokens_list = [self.emb_dropout(s) for s in seq_tokens_list]

        curr_ns = ns_tokens
        curr_seqs = seq_tokens_list
        curr_masks = seq_masks_list

        for i, block in enumerate(self.taac_blocks):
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

            curr_ns, curr_seqs, curr_masks = block(
                curr_ns,
                curr_seqs,
                curr_masks,
                rope_cos_list=rope_cos_list,
                rope_sin_list=rope_sin_list,
            )
            if self.use_taac_domain_gate:
                curr_ns = self.taac_domain_gates[i](curr_ns, curr_seqs, curr_masks)

        return curr_ns, curr_seqs, curr_masks

    def _forward_taac_v7(
        self,
        inputs: ModelInput,
        apply_dropout: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Runs the TAAC v7 / SPHINX+ path and returns (logits, embedding)."""
        ns_tokens, _, _ = self._build_ns_tokens(inputs)
        seq_tokens_list, seq_masks_list = self._build_seq_tokens(inputs, taac_v7=True)

        ns_tokens, _, _ = self._run_taac_v7_blocks(
            ns_tokens,
            seq_tokens_list,
            seq_masks_list,
            apply_dropout=apply_dropout,
        )

        ns_tokens = self.taac_ns_recalibration(ns_tokens)
        pooled = ns_tokens.mean(dim=1)
        if self.use_lowrank_cross_head:
            output = self.lowrank_cross(pooled)
            logits = self.advanced_prediction_head(output)
        else:
            output = pooled
            logits = self.clsfier(output)
        return logits, output

    def forward(self, inputs: ModelInput) -> torch.Tensor:
        """Runs the forward pass of the PCVRHyFormer model."""
        if self.use_taac_v7:
            logits, _ = self._forward_taac_v7(inputs, apply_dropout=self.training)
            return logits

        # 1. NS tokens: grouped projection
        ns_tokens, _, item_ns = self._build_ns_tokens(inputs)

        # 2. Embed each sequence domain (dynamic)
        seq_tokens_list, seq_masks_list = self._build_seq_tokens(inputs)

        seq_tokens_list = self._apply_ns_seq_modulation(seq_tokens_list, ns_tokens)

        # 3. Generate independent Q tokens per sequence via MultiSeqQueryGenerator
        q_tokens_list = self.query_generator(ns_tokens, seq_tokens_list, seq_masks_list)

        # 4. Dropout + MultiSeqHyFormerBlock stack + output projection
        output = self._run_multi_seq_blocks(
            q_tokens_list, ns_tokens, seq_tokens_list, seq_masks_list,
            apply_dropout=self.training
        )

        if self.use_target_aware_seq:
            output = output + self._target_aware_sequence_summary(
                item_ns, seq_tokens_list, seq_masks_list)

        # 5. Classifier
        logits = self.clsfier(output)  # (B, action_num)
        return logits

    def predict(self, inputs: ModelInput) -> Tuple[torch.Tensor, torch.Tensor]:
        """Runs inference without dropout, returning both logits and embeddings."""
        if self.use_taac_v7:
            return self._forward_taac_v7(inputs, apply_dropout=False)

        # Reuses forward logic but without dropout
        ns_tokens, _, item_ns = self._build_ns_tokens(inputs)

        seq_tokens_list, seq_masks_list = self._build_seq_tokens(inputs)

        seq_tokens_list = self._apply_ns_seq_modulation(seq_tokens_list, ns_tokens)

        q_tokens_list = self.query_generator(ns_tokens, seq_tokens_list, seq_masks_list)

        output = self._run_multi_seq_blocks(
            q_tokens_list, ns_tokens, seq_tokens_list, seq_masks_list,
            apply_dropout=False
        )

        if self.use_target_aware_seq:
            output = output + self._target_aware_sequence_summary(
                item_ns, seq_tokens_list, seq_masks_list)

        logits = self.clsfier(output)
        return logits, output
