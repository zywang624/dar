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

"""Hugging Face implementation of DAR (Distance-Adaptive Representation).

Mirrors `megatron/model/dar.py` (added to gpt-neox by patches/0002). A stock GPT-NeoX
model whose attention keeps full-dimensional keys/values for the last
`dar_window_size` positions (local path) and uses keys/values computed from
h W_down W_up beyond them (global path); both share the fused QKV projection
and RoPE and are normalized by one softmax. `dar_window_size = 0` is the
Uniform reduction baseline.

Only the attention is replaced; embeddings, MLP, layer norms, rotary
embeddings and masks are the stock `transformers` GPT-NeoX ones. The attention
is computed in eager mode. With a KV cache, local and global keys/values are
concatenated along the head dimension and stored in the standard
`DynamicCache`.

Loaded through `trust_remote_code=True`; written by convert_neox_to_hf.py.
"""

from typing import Optional

import torch
from torch import nn

from transformers.models.gpt_neox.configuration_gpt_neox import GPTNeoXConfig
from transformers.models.gpt_neox.modeling_gpt_neox import (
    GPTNeoXAttention,
    GPTNeoXForCausalLM,
    GPTNeoXModel,
    GPTNeoXPreTrainedModel,
    apply_rotary_pos_emb,
)


class DARConfig(GPTNeoXConfig):
    model_type = "gpt_neox_dar"

    def __init__(self, dar_window_size=128, dar_down_dim=128, **kwargs):
        super().__init__(**kwargs)
        if dar_window_size is None or dar_window_size < 0:
            raise ValueError(
                f"dar_window_size must be a non-negative integer, got {dar_window_size}"
            )
        if dar_down_dim is None or dar_down_dim <= 0:
            raise ValueError(
                f"dar_down_dim must be a positive integer, got {dar_down_dim}"
            )
        self.dar_window_size = dar_window_size
        self.dar_down_dim = dar_down_dim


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


class DARAttention(GPTNeoXAttention):
    def __init__(self, config, layer_idx=None):
        super().__init__(config, layer_idx)
        self.window_size = config.dar_window_size
        # [W_down, W_up]: linear, no bias, no activation.
        self.down_up_proj = nn.Sequential(
            nn.Linear(config.hidden_size, config.dar_down_dim, bias=False),
            nn.Linear(config.dar_down_dim, config.hidden_size, bias=False),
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
        **kwargs,
    ):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, 3 * self.head_size)

        # Local path from h, global path from h' = h W_down W_up; queries
        # always come from h. [b, np, s, hn]
        qkv = self.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
        query, key, value = qkv.chunk(3, dim=-1)
        global_qkv = (
            self.query_key_value(self.down_up_proj(hidden_states))
            .view(hidden_shape)
            .transpose(1, 2)
        )
        _, global_key, global_value = global_qkv.chunk(3, dim=-1)

        cos, sin = position_embeddings
        _, global_key = apply_rotary_pos_emb(query, global_key, cos, sin)
        query, key = apply_rotary_pos_emb(query, key, cos, sin)

        if layer_past is not None:
            keys, values = layer_past.update(
                torch.cat((key, global_key), dim=-1),
                torch.cat((value, global_value), dim=-1),
                self.layer_idx,
            )
            key, global_key = keys.split(self.head_size, dim=-1)
            value, global_value = values.split(self.head_size, dim=-1)

        # Scores: local inside the window, global outside it. [b, np, q, k]
        query = query * self.scaling
        local_mask = build_local_window_mask(
            cache_position, key.shape[-2], self.window_size
        )
        scores = torch.where(
            local_mask,
            torch.matmul(query, key.transpose(-1, -2)),
            torch.matmul(query, global_key.transpose(-1, -2)),
        )

        probs = masked_softmax(scores, attention_mask, cache_position).to(value.dtype)
        if head_mask is not None:
            probs = probs * head_mask
        probs = nn.functional.dropout(
            probs,
            p=self.attention_dropout if self.training else 0.0,
            training=self.training,
        )

        local_mask = local_mask.to(probs.dtype)
        context = torch.matmul(probs * local_mask, value) + torch.matmul(
            probs * (1.0 - local_mask), global_value
        )
        context = context.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        output = self.dense(context)
        return output, (probs if output_attentions else None)


class DARPreTrainedModel(GPTNeoXPreTrainedModel):
    config_class = DARConfig
    # The attention is always eager; keep transformers from picking another
    # backend (which could also drop the causal mask).
    _supports_flash_attn = False
    _supports_sdpa = False
    _supports_flex_attn = False
    _supports_attention_backend = False


class DARModel(DARPreTrainedModel, GPTNeoXModel):
    def __init__(self, config):
        GPTNeoXModel.__init__(self, config)
        for i, layer in enumerate(self.layers):
            layer.attention = DARAttention(config, i)
        self.post_init()


class DARForCausalLM(DARPreTrainedModel, GPTNeoXForCausalLM):
    def __init__(self, config):
        DARPreTrainedModel.__init__(self, config)
        self.gpt_neox = DARModel(config)
        self.embed_out = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()
