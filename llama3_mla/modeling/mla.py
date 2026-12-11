"""MLA attention with optional DAR-opt (distance-adaptive content latents).

Starting point is TransMLA's LLaMA-3 MLA attention (DeepSeek-V3 layout):
a content latent ``c = h W_kv_a`` (rank ``kv_lora_rank``) is up-projected by
``kv_b_proj`` to per-head no-RoPE keys and values, plus one decoupled RoPE key
shared by all heads.

DAR-opt adds a second, lower-rank content latent (``kv_a_proj_lt`` /
``kv_b_proj_lt``, rank ``kv_lora_rank_lt``) used for distant keys:

    score(i, j) = q_i . [k_nope_j ; k_rope_j]       if i - j <  w  (local latent)
                = q_i . [k_nope_lt_j ; k_rope_j]    if i - j >= w  (distant latent)

with a single softmax over all keys, and values taken from the same latent as
the key. The RoPE key and the queries are shared by both paths. ``w = 0`` uses
the distant latent for every key, which is plain MLA with rank
``kv_lora_rank_lt`` (the Uniform baseline).

Paths:
- eager: both score matrices, merged by a window mask (any batch, padding, KV cache);
- FlashAttention-2: two calls (local window, shifted causal over the distant
  region) merged through their log-sum-exp; packed batches go through varlen.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from transformers.cache_utils import Cache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3RMSNorm,
    apply_rotary_pos_emb_interleave,
)
from transformers.models.gemma2.modeling_gemma2 import eager_attention_forward
from transformers.utils import logging

logger = logging.get_logger(__name__)

try:
    from flash_attn import flash_attn_func, flash_attn_varlen_func

    _FLASH_ATTN_AVAILABLE = True
except Exception:  # pragma: no cover
    flash_attn_func = None
    flash_attn_varlen_func = None
    _FLASH_ATTN_AVAILABLE = False

# Log-sum-exp of a branch that has no key for a query. Large enough that
# exp(_EMPTY_LSE - lse) underflows to 0, finite so the merge never sees inf - inf.
_EMPTY_LSE = -3.0e4


def _dar_positions(q_len, kv_len, device, past_len=0, position_ids=None):
    """Query/key positions and, for a packed batch, the document id of each token."""
    if position_ids is None:
        q_pos = torch.arange(past_len, past_len + q_len, device=device)
        k_pos = torch.arange(kv_len, device=device)
        return q_pos, k_pos, None
    pos = position_ids.flatten().to(device)
    doc_id = (pos == 0).cumsum(0) - 1
    return pos, pos, doc_id


def _build_dar_st_mask(q_len, kv_len, window, device, past_len=0, position_ids=None):
    """Bool masks [1, 1, q_len, kv_len]: (key uses the local latent, key is attendable).

    With packed ``position_ids`` both masks stay within a document and the
    distance is measured inside it.
    """
    q_pos, k_pos, doc_id = _dar_positions(q_len, kv_len, device, past_len, position_ids)
    allowed = k_pos[None, :] <= q_pos[:, None]
    if doc_id is not None:
        allowed = allowed & (doc_id[:, None] == doc_id[None, :])
    local = allowed & (k_pos[None, :] >= (q_pos - window + 1).clamp_min(0)[:, None])
    return local[None, None], allowed[None, None]


def _build_dar_st_mask_generate(
    q_len, kv_len, window, batch_size, device, past_len=0, cache_position=None
):
    """Batch-aware masks [B, 1, q_len, kv_len] for cached decoding.

    Uses sequence indices, not RoPE position ids: left-padded batches restart
    RoPE ids per row, and mixing them with key indices would drop real keys as
    "future". ``past_len`` is the cache length before this step's update.
    """
    k_idx = torch.arange(kv_len, device=device, dtype=torch.long)[None, :].expand(batch_size, -1)
    q_idx = None
    if cache_position is not None:
        cp = cache_position.to(device=device, dtype=torch.long).reshape(-1)
        if cp.numel() == q_len:
            q_idx = cp[None, :].expand(batch_size, -1)
        elif cp.numel() == batch_size * q_len:
            q_idx = cp.view(batch_size, q_len)
    if q_idx is None:
        q_idx = torch.arange(past_len, past_len + q_len, device=device, dtype=torch.long)
        q_idx = q_idx[None, :].expand(batch_size, -1)
    allowed = k_idx[:, None, :] <= q_idx[:, :, None]
    local = allowed & (k_idx[:, None, :] >= (q_idx[:, :, None] - window + 1).clamp_min(0))
    return local[:, None], allowed[:, None]


def _expand_attn_mask_for_eager(attention_mask, q_len, kv_len, dtype, device):
    """Normalize an HF mask to an additive [B, 1, q_len, kv_len] mask (None stays None)."""
    if attention_mask is None or attention_mask.dim() == 4:
        return attention_mask
    if attention_mask.dim() != 2:
        raise ValueError(f"Unsupported attention_mask shape {tuple(attention_mask.shape)}")
    pad = attention_mask.to(device=device)  # [B, kv], 1 = keep
    if pad.shape[-1] != kv_len:
        if pad.shape[-1] == q_len and kv_len >= q_len:  # mask covers only the new tokens
            pad = torch.cat([pad.new_ones(pad.shape[0], kv_len - q_len), pad], dim=-1)
        else:
            raise ValueError(f"2D attention_mask of length {pad.shape[-1]} vs kv_len={kv_len}")
    min_val = torch.finfo(dtype).min
    pad_bias = (1.0 - pad[:, None, None, :].to(dtype)) * min_val
    causal = torch.tril(torch.ones(q_len, kv_len, device=device, dtype=dtype), diagonal=kv_len - q_len)
    return pad_bias + (1.0 - causal)[None, None] * min_val


def _merge_attn_lse(out_a, lse_a, out_b, lse_b):
    """Merge two attention outputs over disjoint key sets (= one softmax over both).

    out_*: [B, T, H, D], lse_*: [B, H, T].
    """
    dtype = out_a.dtype
    lse_a = lse_a.transpose(1, 2).unsqueeze(-1).to(torch.float32)
    lse_b = lse_b.transpose(1, 2).unsqueeze(-1).to(torch.float32)
    lse = torch.logaddexp(lse_a, lse_b)
    out = torch.exp(lse_a - lse) * out_a.float() + torch.exp(lse_b - lse) * out_b.float()
    return out.to(dtype)


def init_dar_weights_from_st_(module: "MLAAttention") -> None:
    """Initialize the distant latent from the local one (standard MLA rank truncation).

    - ``kv_a_proj_lt``  <- first ``kv_lora_rank_lt`` latent rows of ``kv_a_proj_with_mqa``
      (the RoPE rows are not copied: the RoPE key stays shared);
    - ``kv_b_proj_lt``  <- first ``kv_lora_rank_lt`` columns of ``kv_b_proj``,
      scaled by ``sqrt(kv_lora_rank / kv_lora_rank_lt)``.
    """
    if not module.dar_enabled:
        return
    lt_rank, st_rank = module.kv_lora_rank_lt, module.kv_lora_rank
    module.kv_a_proj_lt.weight.data.copy_(module.kv_a_proj_with_mqa.weight.data[:lt_rank])
    if module.kv_a_proj_with_mqa.bias is not None and module.kv_a_proj_lt.bias is not None:
        module.kv_a_proj_lt.bias.data.copy_(module.kv_a_proj_with_mqa.bias.data[:lt_rank])
    if module.qk_latent_layernorm:
        module.kv_a_layernorm_lt.weight.data.copy_(module.kv_a_layernorm.weight.data[:lt_rank])
    scale = math.sqrt(st_rank / lt_rank)
    module.kv_b_proj_lt.weight.data.copy_(module.kv_b_proj.weight.data[:, :lt_rank] * scale)


class MLAAttention(nn.Module):
    """DeepSeek-V3-style MLA attention with an optional DAR-opt distant latent."""

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.attention_dropout = config.attention_dropout
        self.num_heads = config.num_attention_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.v_head_dim = config.v_head_dim
        self.qk_head_dim = config.qk_head_dim
        self.qk_latent_layernorm = getattr(config, "qk_latent_layernorm", True)
        self.is_causal = True
        self.scaling = self.qk_head_dim**-0.5

        if self.q_lora_rank is None:
            self.q_proj = nn.Linear(
                config.hidden_size, self.num_heads * self.qk_head_dim, bias=config.attention_bias
            )
        else:
            self.q_a_proj = nn.Linear(config.hidden_size, config.q_lora_rank, bias=False)
            if self.qk_latent_layernorm:
                self.q_a_layernorm = DeepseekV3RMSNorm(self.q_lora_rank)
            self.q_b_proj = nn.Linear(
                config.q_lora_rank, self.num_heads * self.qk_head_dim, bias=config.attention_bias
            )

        # Local (or only) latent, plus the decoupled RoPE key.
        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=config.attention_bias
        )
        if self.qk_latent_layernorm:
            self.kv_a_layernorm = DeepseekV3RMSNorm(self.kv_lora_rank)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim), bias=False
        )

        # DAR-opt distant latent (content only; the RoPE key is shared).
        self.kv_lora_rank_lt = getattr(config, "kv_lora_rank_lt", None)
        window = getattr(config, "dar_st_window_size", 256)
        self.dar_st_window_size = 256 if window is None else int(window)
        if self.dar_st_window_size < 0:
            raise ValueError(f"dar_st_window_size must be >= 0, got {self.dar_st_window_size}")
        self.dar_enabled = self.kv_lora_rank_lt is not None
        # Runtime-only switch (not saved): run the plain-MLA path with the local
        # latent even when DAR weights exist. Distillation uses it to get the
        # teacher (the original MLA model) from the same, frozen weights.
        self.force_disable_dar = False
        if self.dar_enabled:
            self.kv_a_proj_lt = nn.Linear(
                config.hidden_size, self.kv_lora_rank_lt, bias=config.attention_bias
            )
            if self.qk_latent_layernorm:
                self.kv_a_layernorm_lt = DeepseekV3RMSNorm(self.kv_lora_rank_lt)
            self.kv_b_proj_lt = nn.Linear(
                self.kv_lora_rank_lt,
                self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
                bias=False,
            )

        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, config.hidden_size, bias=False)

    # ------------------------------------------------------------------ projections

    def _project_lt_kv(self, hidden_states, batch_size, seq_length):
        """No-RoPE keys and values from the distant latent: [B, H, T, d] each."""
        key_shape = (batch_size, seq_length, -1, self.qk_nope_head_dim + self.v_head_dim)
        latent = self.kv_a_proj_lt(hidden_states)
        if self.qk_latent_layernorm:
            latent = self.kv_a_layernorm_lt(latent)
        kv = self.kv_b_proj_lt(latent).view(key_shape).transpose(1, 2)
        return torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)

    def _project_qkv(self, hidden_states, position_embeddings):
        """Queries, local-latent keys/values (RoPE applied) and the shared RoPE key."""
        batch_size, seq_length = hidden_states.shape[:-1]
        query_shape = (batch_size, seq_length, -1, self.qk_head_dim)
        key_shape = (batch_size, seq_length, -1, self.qk_nope_head_dim + self.v_head_dim)

        if self.q_lora_rank is None:
            q_states = self.q_proj(hidden_states)
        elif self.qk_latent_layernorm:
            q_states = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        else:
            q_states = self.q_b_proj(self.q_a_proj(hidden_states))
        q_states = q_states.view(query_shape).transpose(1, 2)
        q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        k_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        if self.qk_latent_layernorm:
            k_pass = self.kv_a_layernorm(k_pass)
        k_pass = self.kv_b_proj(k_pass).view(key_shape).transpose(1, 2)
        k_pass, value_states = torch.split(k_pass, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)
        cos, sin = position_embeddings
        q_rot, k_rot = apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin)
        k_rot = k_rot.expand(*k_pass.shape[:-1], -1).contiguous()

        query_states = torch.cat((q_pass, q_rot), dim=-1)
        key_states = torch.cat((k_pass, k_rot), dim=-1)
        return query_states, key_states, value_states, k_rot

    # ------------------------------------------------------------------ eager DAR

    def _eager_dual_attention(
        self,
        query_states,
        key_st,
        value_st,
        key_lt,
        value_lt,
        attention_mask,
        q_len,
        kv_seq_len,
        past_len=0,
        position_ids=None,
        cache_position=None,
        generate_mode=False,
    ):
        """Reference DAR attention: [B, H, T, d] in, ([B, H, T, d_v], probs) out."""
        score_st = torch.matmul(query_states, key_st.transpose(2, 3)) * self.scaling
        score_lt = torch.matmul(query_states, key_lt.transpose(2, 3)) * self.scaling
        if generate_mode:
            local, allowed = _build_dar_st_mask_generate(
                q_len,
                kv_seq_len,
                self.dar_st_window_size,
                query_states.shape[0],
                query_states.device,
                past_len=past_len,
                cache_position=cache_position,
            )
        else:
            local, allowed = _build_dar_st_mask(
                q_len,
                kv_seq_len,
                self.dar_st_window_size,
                query_states.device,
                past_len=past_len,
                position_ids=position_ids,
            )
        # `local` is False outside the window *and* for future / other-document
        # keys; those pick the distant score, so mask them explicitly.
        attn_weights = torch.where(local, score_st, score_lt)
        attn_weights = attn_weights.masked_fill(~allowed, torch.finfo(attn_weights.dtype).min)
        attention_mask = _expand_attn_mask_for_eager(
            attention_mask, q_len, kv_seq_len, attn_weights.dtype, attn_weights.device
        )
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = F.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        local_f = local.to(attn_weights.dtype)
        attn_output = torch.matmul(attn_weights * local_f, value_st) + torch.matmul(
            attn_weights * (1.0 - local_f), value_lt
        )
        return attn_output, attn_weights

    # ------------------------------------------------------------------ flash DAR

    def _flash_attn_with_lse(self, q, k, v, dropout, causal, window_size=(-1, -1)):
        """[B, T, H, D] in; out [B, T, H, D], lse [B, H, T]."""
        out, lse, _ = flash_attn_func(
            q,
            k,
            v,
            dropout,
            softmax_scale=self.scaling,
            causal=causal,
            window_size=window_size,
            return_attn_probs=True,
        )
        return out, lse

    def _flash_varlen_with_lse(
        self, q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen, dropout, causal, window_size=(-1, -1)
    ):
        """[T, H, D] unpadded in; out [T, H, D], lse [H, T]."""
        out, lse, _ = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen,
            max_seqlen,
            dropout,
            softmax_scale=self.scaling,
            causal=causal,
            window_size=window_size,
            return_attn_probs=True,
        )
        return out, lse

    @staticmethod
    def _dar_packed_positions(position_ids, batch_size, q_len):
        """Flattened position ids for the document-aware varlen path (batch size 1 only).

        Deliberately no data-dependent check (e.g. ``bool(tensor.any())``): a
        CUDA sync here can deadlock DDP when other ranks are in a collective.
        Varlen is correct for a single contiguous sequence as well.
        """
        if position_ids is None or batch_size != 1:
            return None
        pos = position_ids.reshape(-1)
        if pos.numel() != q_len or q_len < 2:
            return None
        return pos

    def _dar_flash_attention(self, q, k_st, v_st, k_lt, v_lt, dropout, q_len, position_ids=None):
        """DAR via two FlashAttention calls merged by log-sum-exp. Layout [B, T, H, D].

        The local call covers keys ``i - window < j <= i``; the distant call is a
        causal call over queries shifted by ``window`` against keys truncated by
        ``window``, i.e. exactly ``j <= i - window``. The two key sets are disjoint.
        """
        packed_pos = self._dar_packed_positions(position_ids, q.shape[0], q_len)
        if packed_pos is not None:
            return self._dar_flash_attention_varlen(q, k_st, v_st, k_lt, v_lt, dropout, packed_pos)

        window = self.dar_st_window_size
        if window == 0:  # every key is distant: plain causal attention on the distant latent
            out, _ = self._flash_attn_with_lse(q, k_lt, v_lt, dropout, True)
            return out

        out_st, lse_st = self._flash_attn_with_lse(
            q, k_st, v_st, dropout, self.is_causal, window_size=(window - 1, 0)
        )
        if q_len <= window:
            return out_st
        out_shift, lse_shift = self._flash_attn_with_lse(
            q[:, window:], k_lt[:, : q_len - window], v_lt[:, : q_len - window], dropout, True
        )
        batch_size, _, num_heads, head_dim = out_shift.shape
        out_lt = torch.cat((out_shift.new_zeros(batch_size, window, num_heads, head_dim), out_shift), dim=1)
        lse_lt = torch.cat((lse_shift.new_full((batch_size, num_heads, window), _EMPTY_LSE), lse_shift), dim=2)
        return _merge_attn_lse(out_st, lse_st, out_lt, lse_lt)

    def _dar_flash_attention_varlen(self, q, k_st, v_st, k_lt, v_lt, dropout, pos):
        """DAR for a packed batch (batch size 1), honouring document boundaries."""
        q_len = pos.numel()
        window = self.dar_st_window_size
        q_flat = q[0]
        k_st_flat, v_st_flat = k_st[0], v_st[0]
        k_lt_flat, v_lt_flat = k_lt[0], v_lt[0]

        # cu_seqlens are built on CPU: a mid-forward CUDA sync can deadlock DDP.
        pos_cpu = pos.detach().cpu()
        doc_starts = (pos_cpu == 0).nonzero().flatten()
        cu_seqlens = torch.cat((doc_starts, doc_starts.new_tensor([q_len]))).to(
            device=pos.device, dtype=torch.int32
        )

        if window == 0:  # every key is distant: per-document causal attention on the distant latent
            out, _ = self._flash_varlen_with_lse(
                q_flat, k_lt_flat, v_lt_flat, cu_seqlens, cu_seqlens, q_len, dropout, True
            )
            return out[None]

        out_st, lse_st = self._flash_varlen_with_lse(
            q_flat,
            k_st_flat,
            v_st_flat,
            cu_seqlens,
            cu_seqlens,
            q_len,
            dropout,
            self.is_causal,
            window_size=(window - 1, 0),
        )

        # A token has distant keys iff it is at least `window` tokens into its
        # document; they are that document's tokens up to index i - window, so
        # the shift is a gather at q_idx - window.
        q_idx_cpu = (pos_cpu >= window).nonzero().flatten()
        out_lt = torch.zeros_like(out_st)
        lse_lt = torch.full_like(lse_st, _EMPTY_LSE)
        if q_idx_cpu.numel() > 0:
            q_idx = q_idx_cpu.to(device=pos.device)
            k_idx = q_idx - window
            seg_starts = ((pos_cpu[q_idx_cpu] - window) == 0).nonzero().flatten()
            cu_far = torch.cat((seg_starts, seg_starts.new_tensor([int(q_idx_cpu.numel())]))).to(
                device=pos.device, dtype=torch.int32
            )
            out_shift, lse_shift = self._flash_varlen_with_lse(
                q_flat[q_idx], k_lt_flat[k_idx], v_lt_flat[k_idx], cu_far, cu_far, q_len, dropout, True
            )
            out_lt = out_lt.index_copy(0, q_idx, out_shift)
            lse_lt = lse_lt.index_copy(1, q_idx, lse_shift.to(lse_lt.dtype))
        else:
            # No token is `window` deep into its document (all documents short).
            # Keep the distant projections in the autograd graph anyway: with
            # gradient checkpointing DDP expects every trainable parameter to
            # get a gradient each step, and a missing one can hang all-reduce.
            out_lt = out_lt + 0.0 * (k_lt_flat.sum() + v_lt_flat.sum())
        return _merge_attn_lse(out_st[None], lse_st[None], out_lt[None], lse_lt[None])

    # ------------------------------------------------------------------ forward

    def _plain_mla_attention(self, query_states, key_states, value_states, attention_mask, **kwargs):
        impl = self.config._attn_implementation
        if impl == "flash_attention_2" and self.qk_head_dim != self.v_head_dim:
            value_states = F.pad(value_states, [0, self.qk_head_dim - self.v_head_dim])
        attention_interface = eager_attention_forward
        if impl != "eager":
            if impl == "sdpa" and kwargs.get("output_attentions", False):
                logger.warning_once("sdpa does not support output_attentions=True; using eager.")
            else:
                attention_interface = ALL_ATTENTION_FUNCTIONS[impl]
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            softcap=getattr(self.config, "attn_logit_softcapping", None),
            **kwargs,
        )
        if impl == "flash_attention_2" and self.qk_head_dim != self.v_head_dim:
            attn_output = attn_output[:, :, :, : self.v_head_dim]
        return attn_output, attn_weights

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        cache = past_key_values if past_key_values is not None else kwargs.pop("past_key_value", None)
        kwargs.pop("use_cache", None)
        batch_size, seq_length = hidden_states.shape[:-1]
        query_states, key_st, value_st, k_rot = self._project_qkv(hidden_states, position_embeddings)
        cos, sin = position_embeddings
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}

        if not self.dar_enabled or self.force_disable_dar:
            if cache is not None:
                key_st, value_st = cache.update(key_st, value_st, self.layer_idx, **cache_kwargs)
            attn_output, attn_weights = self._plain_mla_attention(
                query_states, key_st, value_st, attention_mask, position_ids=position_ids, **kwargs
            )
            attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
            return self.o_proj(attn_output), attn_weights

        k_nope_lt, value_lt = self._project_lt_kv(hidden_states, batch_size, seq_length)
        key_lt = torch.cat((k_nope_lt, k_rot), dim=-1)

        # KV cache: local and distant keys/values are stored side by side in one
        # cache entry (concatenated on the last dim). Distant keys keep their
        # local copy here; evicting it is an inference-time optimization.
        past_len = 0
        if cache is not None:
            past_len = cache.get_seq_length(self.layer_idx) or 0
            packed_k = torch.cat((key_st, key_lt), dim=-1)
            packed_v = torch.cat((value_st, value_lt), dim=-1)
            packed_k, packed_v = cache.update(packed_k, packed_v, self.layer_idx, **cache_kwargs)
            key_st, key_lt = packed_k.split(self.qk_head_dim, dim=-1)
            value_st, value_lt = packed_v.split(self.v_head_dim, dim=-1)

        use_flash = _FLASH_ATTN_AVAILABLE and self.config._attn_implementation == "flash_attention_2"
        if cache is None:
            # Training / no-cache forward: packed batches are handled by varlen.
            use_flash = use_flash and attention_mask is None
            flash_position_ids = position_ids
        else:
            no_padding = attention_mask is None or (
                attention_mask.dim() == 2 and bool(torch.all(attention_mask == 1))
            )
            use_flash = (
                use_flash
                and past_len == 0
                and no_padding
                and (position_ids is None or (position_ids.dim() == 2 and position_ids.shape[0] == 1))
            )
            flash_position_ids = None

        if use_flash:
            to_bthd = lambda t: t.transpose(1, 2)  # noqa: E731
            q, k_st, v_st, k_lt, v_lt = map(to_bthd, (query_states, key_st, value_st, key_lt, value_lt))
            if self.qk_head_dim != self.v_head_dim:
                v_st = F.pad(v_st, [0, self.qk_head_dim - self.v_head_dim])
                v_lt = F.pad(v_lt, [0, self.qk_head_dim - self.v_head_dim])
            dropout = 0.0 if not self.training else self.attention_dropout
            attn_output = self._dar_flash_attention(
                q, k_st, v_st, k_lt, v_lt, dropout, key_st.shape[2], position_ids=flash_position_ids
            )
            attn_output = attn_output[:, :, :, : self.v_head_dim]
            attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
            return self.o_proj(attn_output), None

        if cache is None:
            attn_output, attn_weights = self._eager_dual_attention(
                query_states,
                key_st,
                value_st,
                key_lt,
                value_lt,
                attention_mask,
                seq_length,
                seq_length,
                position_ids=self._dar_packed_positions(position_ids, batch_size, seq_length),
            )
        else:
            attn_output, attn_weights = self._eager_dual_attention(
                query_states,
                key_st,
                value_st,
                key_lt,
                value_lt,
                attention_mask,
                seq_length,
                key_st.shape[2],
                past_len=past_len,
                cache_position=cache_position,
                generate_mode=True,
            )
        attn_output = attn_output.transpose(1, 2).reshape(batch_size, seq_length, -1).contiguous()
        if not kwargs.get("output_attentions", False):
            attn_weights = None
        return self.o_proj(attn_output), attn_weights
