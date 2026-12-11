# Copyright (c) 2026 The DAR authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Hugging Face implementation of DAR-opt (DAR in an MLA-style formulation).

Mirrors `megatron/model/dar_opt.py` (added to gpt-neox by patches/0003). Each token j
produces a local content latent c^L_j = RMSNorm(h_j W^{LD}) used while
i - j < w, a distant content latent c^D_j = RMSNorm(h_j W^{DD}) used beyond
the window, and a rotary key k^R_j = RoPE(h_j W^{KR}) shared across heads.
Scores are alpha * (q^C . k^C + q^R . k^R) with alpha = 1/sqrt(d_h + d_r);
all projections are bias-free, as in MLA. `dar_window_size = 0` is the
uniform-latent (plain MLA) baseline.

Only the attention is replaced; embeddings, MLP, layer norms and masks are the
stock `transformers` GPT-NeoX ones. With a KV cache, only the latents
[c^L | c^D | k^R] are stored (in the standard `DynamicCache`), and keys/values
are re-projected from them at every step; weight absorption and eviction of
c^L outside the window are not implemented here.

Loaded through `trust_remote_code=True`; written by convert_neox_to_hf.py.
"""

import math
from typing import Optional

import torch
from torch import nn

from transformers.models.gpt_neox.configuration_gpt_neox import GPTNeoXConfig
from transformers.models.gpt_neox.modeling_gpt_neox import (
    GPTNeoXForCausalLM,
    GPTNeoXModel,
    GPTNeoXPreTrainedModel,
    rotate_half,
)


class DAROptConfig(GPTNeoXConfig):
    model_type = "gpt_neox_dar_opt"

    def __init__(
        self,
        dar_window_size=128,
        dar_local_latent_dim=480,
        dar_distant_latent_dim=120,
        dar_rotary_dim=32,
        rms_norm_eps=1e-8,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if dar_window_size is None or dar_window_size < 0:
            raise ValueError(
                f"dar_window_size must be a non-negative integer, got {dar_window_size}"
            )
        if dar_distant_latent_dim is None or dar_distant_latent_dim <= 0:
            raise ValueError(
                f"dar_distant_latent_dim must be a positive integer, got {dar_distant_latent_dim}"
            )
        if dar_window_size > 0 and (
            dar_local_latent_dim is None or dar_local_latent_dim <= 0
        ):
            raise ValueError(
                f"dar_local_latent_dim must be a positive integer, got {dar_local_latent_dim}"
            )
        if dar_rotary_dim is None or dar_rotary_dim <= 0 or dar_rotary_dim % 2 != 0:
            raise ValueError(
                f"dar_rotary_dim must be a positive even integer, got {dar_rotary_dim}"
            )
        self.dar_window_size = dar_window_size
        self.dar_local_latent_dim = (
            dar_local_latent_dim if dar_window_size > 0 else None
        )
        self.dar_distant_latent_dim = dar_distant_latent_dim
        self.dar_rotary_dim = dar_rotary_dim
        self.rms_norm_eps = rms_norm_eps


def build_local_window_mask(query_positions, key_length, window_size):
    """Bool mask [1, 1, q, k], True where key j is in the local window of the
    query at absolute position i, i.e. 0 <= i - j < window_size."""
    key_positions = torch.arange(key_length, device=query_positions.device)
    distance = query_positions[:, None] - key_positions[None, :]
    return ((distance >= 0) & (distance < window_size))[None, None]


def masked_softmax(scores, attention_mask, query_positions):
    """Softmax over keys in fp32. `attention_mask` is the model's additive or
    boolean causal mask; if it is None, a causal mask is built here."""
    key_length = scores.shape[-1]
    if attention_mask is None:
        key_positions = torch.arange(key_length, device=scores.device)
        attention_mask = key_positions[None, :] <= query_positions[:, None]
    else:
        attention_mask = attention_mask[..., :key_length]
    scores = scores.float()
    if attention_mask.dtype == torch.bool:
        scores = scores.masked_fill(~attention_mask, torch.finfo(scores.dtype).min)
    else:
        scores = scores + attention_mask.float()
    return nn.functional.softmax(scores, dim=-1)


class LatentRMSNorm(nn.Module):
    """RMSNorm over a content latent, computed in fp32 (as in MLA)."""

    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (self.scale.float() * x).to(dtype)


class DAROptAttention(nn.Module):
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.is_causal = True
        self.num_heads = config.num_attention_heads
        self.head_size = config.hidden_size // config.num_attention_heads
        self.window_size = config.dar_window_size
        self.rotary_dim = config.dar_rotary_dim
        self.local_dim = config.dar_local_latent_dim
        self.distant_dim = config.dar_distant_latent_dim
        self.attention_dropout = config.attention_dropout
        self.scaling = 1.0 / math.sqrt(self.head_size + self.rotary_dim)

        hidden, heads_dim = config.hidden_size, self.num_heads * self.head_size

        # Content query W^{CQ}.
        self.query = nn.Linear(hidden, heads_dim, bias=False)
        # Distant path: W^{DD}, latent RMSNorm and [W^{DK}; W^{DV}].
        self.distant_latent_proj = nn.Linear(hidden, self.distant_dim, bias=False)
        self.distant_latent_norm = LatentRMSNorm(self.distant_dim, config.rms_norm_eps)
        self.distant_kv_proj = nn.Linear(self.distant_dim, 2 * heads_dim, bias=False)
        # Local path: W^{LD}, latent RMSNorm and [W^{LK}; W^{LV}]. Absent when w = 0.
        if self.window_size > 0:
            self.local_latent_proj = nn.Linear(hidden, self.local_dim, bias=False)
            self.local_latent_norm = LatentRMSNorm(self.local_dim, config.rms_norm_eps)
            self.local_kv_proj = nn.Linear(self.local_dim, 2 * heads_dim, bias=False)
        # Decoupled RoPE: shared rotary key W^{KR}, per-head rotary query W^{QR}.
        self.rotary_key = nn.Linear(hidden, self.rotary_dim, bias=False)
        self.rotary_query = nn.Linear(
            hidden, self.num_heads * self.rotary_dim, bias=False
        )
        # Output W^O.
        self.dense = nn.Linear(heads_dim, hidden, bias=False)

        # Full-width RoPE over the d_r rotary channels.
        inv_freq = 1.0 / (
            config.rotary_emb_base
            ** (
                torch.arange(0, self.rotary_dim, 2, dtype=torch.int64).float()
                / self.rotary_dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _rotary(self, x, positions):
        """Rotate x [b, heads, s, d_r] by its absolute positions [b or 1, s]."""
        freqs = positions[:, :, None].float() * self.inv_freq[None, None, :].float()
        emb = torch.cat((freqs, freqs), dim=-1)[:, None]  # [b, 1, s, d_r]
        cos, sin = emb.cos().to(x.dtype), emb.sin().to(x.dtype)
        return x * cos + rotate_half(x) * sin

    def _content_kv(self, latent, kv_proj):
        """Up-project a content latent [b, s, d_c] to keys/values [b, np, s, hn]."""
        b, s, _ = latent.shape
        key, value = kv_proj(latent).chunk(2, dim=-1)
        return tuple(
            t.view(b, s, self.num_heads, self.head_size).transpose(1, 2)
            for t in (key, value)
        )

    def forward(
        self,
        hidden_states: torch.FloatTensor,
        attention_mask: Optional[torch.Tensor],
        head_mask: Optional[torch.FloatTensor] = None,
        layer_past=None,
        output_attentions: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[tuple] = None,
        position_ids: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        b, s, _ = hidden_states.shape
        np_, hn, dr = self.num_heads, self.head_size, self.rotary_dim
        positions = position_ids if position_ids is not None else cache_position[None]

        # Queries and rotary key. [b, np, s, hn], [b, np, s, dr], [b, 1, s, dr]
        query_content = self.query(hidden_states).view(b, s, np_, hn).transpose(1, 2)
        query_rot = self.rotary_query(hidden_states).view(b, s, np_, dr).transpose(1, 2)
        key_rot = self.rotary_key(hidden_states).view(b, s, 1, dr).transpose(1, 2)
        query_rot = self._rotary(query_rot, positions)
        key_rot = self._rotary(key_rot, positions)

        # Content latents. [b, s, d_c]
        distant_latent = self.distant_latent_norm(
            self.distant_latent_proj(hidden_states)
        )
        if self.window_size > 0:
            local_latent = self.local_latent_norm(self.local_latent_proj(hidden_states))

        if layer_past is not None:
            # Cache only [c^L | c^D | k^R] as one "key" of a single head.
            parts = [distant_latent, key_rot[:, 0]]
            if self.window_size > 0:
                parts.insert(0, local_latent)
            packed = torch.cat(parts, dim=-1)[:, None]
            packed, _ = layer_past.update(packed, packed[..., :0], self.layer_idx)
            packed = packed[:, 0]
            sizes = [self.distant_dim, dr]
            if self.window_size > 0:
                sizes.insert(0, self.local_dim)
            parts = list(packed.split(sizes, dim=-1))
            if self.window_size > 0:
                local_latent = parts.pop(0)
            distant_latent, key_rot = parts[0], parts[1][:, None]

        # Scores alpha * (q^C . k^C + q^R . k^R). [b, np, q, k]
        query_content = query_content * self.scaling
        distant_key, distant_value = self._content_kv(
            distant_latent, self.distant_kv_proj
        )
        scores = torch.matmul(query_content, distant_key.transpose(-1, -2))
        if self.window_size > 0:
            local_key, local_value = self._content_kv(local_latent, self.local_kv_proj)
            local_mask = build_local_window_mask(
                cache_position, distant_key.shape[-2], self.window_size
            )
            scores = torch.where(
                local_mask,
                torch.matmul(query_content, local_key.transpose(-1, -2)),
                scores,
            )
        scores = scores + torch.matmul(
            query_rot * self.scaling, key_rot.transpose(-1, -2)
        )

        probs = masked_softmax(scores, attention_mask, cache_position).to(
            distant_value.dtype
        )
        if head_mask is not None:
            probs = probs * head_mask
        probs = nn.functional.dropout(
            probs,
            p=self.attention_dropout if self.training else 0.0,
            training=self.training,
        )

        if self.window_size > 0:
            local_mask = local_mask.to(probs.dtype)
            context = torch.matmul(probs * local_mask, local_value) + torch.matmul(
                probs * (1.0 - local_mask), distant_value
            )
        else:
            context = torch.matmul(probs, distant_value)
        context = context.transpose(1, 2).reshape(b, s, np_ * hn).contiguous()
        output = self.dense(context)
        return output, (probs if output_attentions else None)


class DAROptPreTrainedModel(GPTNeoXPreTrainedModel):
    config_class = DAROptConfig
    # The attention is always eager; keep transformers from picking another
    # backend (which could also drop the causal mask).
    _supports_flash_attn = False
    _supports_sdpa = False
    _supports_flex_attn = False
    _supports_attention_backend = False


class DAROptModel(DAROptPreTrainedModel, GPTNeoXModel):
    def __init__(self, config):
        GPTNeoXModel.__init__(self, config)
        for i, layer in enumerate(self.layers):
            layer.attention = DAROptAttention(config, i)
        self.post_init()


class DAROptForCausalLM(DAROptPreTrainedModel, GPTNeoXForCausalLM):
    def __init__(self, config):
        DAROptPreTrainedModel.__init__(self, config)
        self.gpt_neox = DAROptModel(config)
        self.embed_out = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()
