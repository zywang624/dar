"""Config for LLaMA-3 converted to MLA (TransMLA), with optional DAR-opt.

Same fields as the TransMLA LLaMA-MLA config plus two DAR fields:

- ``kv_lora_rank_lt``: rank of the distant (low-dimensional) content latent.
  ``None`` disables DAR, i.e. plain MLA with ``kv_lora_rank``.
- ``dar_st_window_size``: local window w. Keys with ``i - j < w`` use the
  ``kv_lora_rank`` latent, the rest use the ``kv_lora_rank_lt`` latent.
  ``0`` sends every key through the distant latent (the Uniform baseline).
"""

from transformers.models.llama.configuration_llama import LlamaConfig


class LlamaMLAConfig(LlamaConfig):
    model_type = "deepseek_v3"

    def __init__(
        self,
        *args,
        kv_lora_rank=512,
        kv_lora_rank_lt=None,
        dar_st_window_size=256,
        q_lora_rank=None,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        v_head_dim=128,
        qk_latent_layernorm=True,
        rope_theta=None,
        **kwargs,
    ):
        # transformers >= 5 reads rope_parameters; keep plain rope_theta configs loading.
        if rope_theta is not None and "rope_parameters" not in kwargs:
            kwargs["rope_parameters"] = {"rope_theta": rope_theta, "rope_type": "default"}
        super().__init__(*args, **kwargs)

        self.kv_lora_rank = kv_lora_rank
        self.kv_lora_rank_lt = kv_lora_rank_lt
        self.dar_st_window_size = dar_st_window_size
        self.q_lora_rank = q_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_head_dim = qk_rope_head_dim + qk_nope_head_dim
        self.v_head_dim = v_head_dim
        self.qk_latent_layernorm = qk_latent_layernorm
        if rope_theta is not None:
            self.rope_theta = rope_theta
        elif getattr(self, "rope_parameters", None):
            self.rope_theta = self.rope_parameters.get("rope_theta", 10000.0)
