"""LLaMA-3 MLA (+ DAR-opt) causal LM, and its hidden-state distillation wrapper.

- ``LlamaMLAForCausalLM``: inference / evaluation model (KV cache supported).
- ``LlamaMLADistillForCausalLM``: training-only wrapper whose loss is the
  masked L2 distance between the last hidden states of the original MLA model
  (teacher) and the DAR-opt model (student), as in DuoAttention (Eq. 1). The
  teacher is the same set of weights run with the DAR path switched off
  (``MLAAttention.force_disable_dar``): only the distant-latent projections
  (``*_lt*``) are trained, everything else stays frozen and identical to the
  original model, so no second model copy is needed.
"""

from __future__ import annotations

from typing import Optional, Union

import torch
from torch import nn
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.llama.modeling_llama import (
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaModel,
    LlamaPreTrainedModel,
)

try:
    from .configuration_llamamla import LlamaMLAConfig
    from .mla import MLAAttention, init_dar_weights_from_st_
except ImportError:  # flat import (trust_remote_code / scripts)
    from configuration_llamamla import LlamaMLAConfig
    from mla import MLAAttention, init_dar_weights_from_st_


class LlamaMLADecoderLayer(LlamaDecoderLayer):
    def __init__(self, config: LlamaMLAConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.self_attn = MLAAttention(config, layer_idx)


class LlamaMLAPreTrainedModel(LlamaPreTrainedModel):
    config_class = LlamaMLAConfig
    _no_split_modules = ["LlamaMLADecoderLayer"]


class LlamaMLAModel(LlamaMLAPreTrainedModel, LlamaModel):
    def __init__(self, config: LlamaMLAConfig):
        super().__init__(config)
        self.layers = nn.ModuleList(
            [LlamaMLADecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )


class LlamaMLAForCausalLM(LlamaMLAPreTrainedModel, LlamaForCausalLM):
    def __init__(self, config):
        super().__init__(config)
        self.model = LlamaMLAModel(config)


def init_dar_weights_(model) -> int:
    """Initialize every layer's distant latent from its local latent; returns #layers."""
    n = 0
    for module in model.modules():
        if isinstance(module, MLAAttention) and module.dar_enabled:
            init_dar_weights_from_st_(module)
            n += 1
    return n


def set_dar_forced_disabled(model, flag: bool) -> None:
    """Switch every layer to the plain-MLA (teacher) path, or back."""
    for module in model.modules():
        if isinstance(module, MLAAttention):
            module.force_disable_dar = flag


def dar_distill_loss(teacher_hidden, student_hidden, labels):
    """Mean squared hidden-state error over positions with ``labels != -100``.

    The mask is applied without any data-dependent branch, so no CUDA sync
    happens inside the forward (which could desynchronize DDP ranks).
    """
    mask = (labels != -100).to(teacher_hidden.dtype)
    per_token = (teacher_hidden.float() - student_hidden.float()).pow(2).mean(dim=-1)
    loss = (per_token * mask).sum() / mask.sum().clamp_min(1.0)
    return loss.to(student_hidden.dtype)


class LlamaMLADistillForCausalLM(LlamaMLAForCausalLM):
    """Training-only: teacher forward (DAR off, no grad), student forward (DAR on).

    Returns the distillation loss as ``loss`` (not next-token cross-entropy), so
    ms-swift must be run without ``--loss_type``. Only ``*_lt*`` parameters may
    be trainable: if the shared local-latent weights were trained too, teacher
    and student could drift together and the loss would collapse.
    """

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        if past_key_values is not None or use_cache:
            raise NotImplementedError("LlamaMLADistillForCausalLM is training-only (no KV cache).")
        model_kwargs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=False,
            **kwargs,
        )

        set_dar_forced_disabled(self, True)
        with torch.no_grad():
            teacher_hidden = self.model(**model_kwargs).last_hidden_state
        set_dar_forced_disabled(self, False)
        student_hidden = self.model(**model_kwargs).last_hidden_state

        # ms-swift may pass a boolean `logits_to_keep` mask together with labels
        # compacted to the supervised positions; slice both hidden states the
        # same way so they line up with `labels`.
        keep = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        teacher_hidden = teacher_hidden[:, keep, :]
        student_hidden = student_hidden[:, keep, :]

        loss = dar_distill_loss(teacher_hidden, student_hidden, labels) if labels is not None else None
        return CausalLMOutputWithPast(loss=loss, logits=self.lm_head(student_hidden))


# Name used by the original training code (checkpoints may still reference it).
LlamaMLADuoDistillForCausalLM = LlamaMLADistillForCausalLM

__all__ = [
    "LlamaMLAConfig",
    "LlamaMLAModel",
    "LlamaMLAPreTrainedModel",
    "LlamaMLAForCausalLM",
    "LlamaMLADistillForCausalLM",
    "LlamaMLADuoDistillForCausalLM",
    "init_dar_weights_",
    "set_dar_forced_disabled",
    "dar_distill_loss",
]
