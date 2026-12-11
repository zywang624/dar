"""Correctness checks for the LLaMA-MLA + DAR-opt modeling on a tiny random model.

    python -m pytest llama3_mla/tests -q      (or: python llama3_mla/tests/test_modeling.py)

CPU-only checks use the eager path; FlashAttention checks run only when
flash-attn and a GPU are available.
"""

import copy
import os
import sys

import torch

try:
    import pytest
except ImportError:  # plain `python test_modeling.py` without pytest installed
    pytest = None

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "modeling"))

from configuration_llamamla import LlamaMLAConfig  # noqa: E402
from mla import _FLASH_ATTN_AVAILABLE, MLAAttention  # noqa: E402
from modeling_llamamla import (  # noqa: E402
    LlamaMLADistillForCausalLM,
    LlamaMLAForCausalLM,
    init_dar_weights_,
)

HAS_FLASH = _FLASH_ATTN_AVAILABLE and torch.cuda.is_available()


def tiny_config(**overrides):
    cfg = dict(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=256,
        q_lora_rank=24,
        kv_lora_rank=32,
        kv_lora_rank_lt=16,
        dar_st_window_size=4,
        qk_rope_head_dim=8,
        qk_nope_head_dim=16,
        v_head_dim=16,
        qk_latent_layernorm=False,
        rope_theta=10000.0,
        attention_bias=False,
        tie_word_embeddings=False,
    )
    cfg.update(overrides)
    # As in the real config: LLaMA's rotary module sizes cos/sin by head_dim,
    # which must equal the decoupled RoPE dimension.
    cfg["head_dim"] = cfg["qk_rope_head_dim"]
    config = LlamaMLAConfig(**cfg)
    config._attn_implementation = "eager"
    return config


def tiny_model(seed=0, cls=LlamaMLAForCausalLM, **overrides):
    torch.manual_seed(seed)
    model = cls(tiny_config(**overrides)).eval()
    # Random (not truncated) distant latent, so the two paths really differ.
    for m in model.modules():
        if isinstance(m, MLAAttention) and m.dar_enabled:
            torch.nn.init.normal_(m.kv_a_proj_lt.weight, std=0.2)
            torch.nn.init.normal_(m.kv_b_proj_lt.weight, std=0.2)
    return model


def logits(model, ids, **kw):
    with torch.no_grad():
        return model(input_ids=ids, use_cache=False, **kw).logits.float()


def test_window_mask_selects_local_keys():
    model = tiny_model(dar_st_window_size=3)
    attn = model.model.layers[0].self_attn
    from mla import _build_dar_st_mask

    local, allowed = _build_dar_st_mask(6, 6, attn.dar_st_window_size, "cpu")
    i, j = torch.meshgrid(torch.arange(6), torch.arange(6), indexing="ij")
    assert torch.equal(allowed[0, 0], j <= i)
    assert torch.equal(local[0, 0], (j <= i) & (i - j < 3))


def test_large_window_equals_plain_mla_and_zero_distill_loss():
    """w >= T: every key is local, so DAR == the teacher (plain MLA)."""
    ids = torch.randint(0, 97, (2, 12))
    dar = tiny_model(dar_st_window_size=64)
    plain_cfg = tiny_config(kv_lora_rank_lt=None)
    plain = LlamaMLAForCausalLM(plain_cfg).eval()
    plain.load_state_dict(dar.state_dict(), strict=False)
    assert torch.allclose(logits(dar, ids), logits(plain, ids), atol=1e-5)

    distill = tiny_model(cls=LlamaMLADistillForCausalLM, dar_st_window_size=64)
    out = distill(input_ids=ids, labels=ids)
    assert out.loss.item() < 1e-10


def test_distill_loss_positive_and_only_lt_gets_grad():
    ids = torch.randint(0, 97, (2, 20))
    model = tiny_model(cls=LlamaMLADistillForCausalLM).train()
    for name, p in model.named_parameters():
        p.requires_grad_("_lt" in name)
    out = model(input_ids=ids, labels=ids)
    assert out.loss.item() > 0
    out.loss.backward()
    lt_grads = [p.grad for n, p in model.named_parameters() if "_lt" in n]
    assert all(g is not None and g.abs().sum() > 0 for g in lt_grads)
    assert all(p.grad is None for n, p in model.named_parameters() if "_lt" not in n)


def test_window_zero_equals_merged_low_rank_mla():
    """w = 0 (Uniform) == plain MLA of rank kv_lora_rank_lt with the RoPE rows kept."""
    ids = torch.randint(0, 97, (2, 16))
    for latent_norm in (False, True):
        dar = tiny_model(dar_st_window_size=0, qk_latent_layernorm=latent_norm)
        merged = LlamaMLAForCausalLM(
            tiny_config(kv_lora_rank=16, kv_lora_rank_lt=None, qk_latent_layernorm=latent_norm)
        ).eval()
        sd = {}
        for k, v in dar.state_dict().items():
            if "_lt" in k:
                continue
            if k.endswith("kv_a_proj_with_mqa.weight"):
                v = torch.cat([dar.state_dict()[k.replace("kv_a_proj_with_mqa", "kv_a_proj_lt")], v[32:]])
            elif k.endswith("kv_b_proj.weight"):
                v = dar.state_dict()[k.replace("kv_b_proj", "kv_b_proj_lt")]
            elif k.endswith("kv_a_layernorm.weight"):
                v = dar.state_dict()[k.replace("kv_a_layernorm", "kv_a_layernorm_lt")]
            sd[k] = v
        merged.load_state_dict(sd, strict=True)
        assert torch.allclose(logits(dar, ids), logits(merged, ids), atol=1e-5)


def test_cached_decoding_matches_full_forward():
    ids = torch.randint(0, 97, (2, 14))
    for window in (0, 4, 64):
        model = tiny_model(dar_st_window_size=window)
        full = logits(model, ids)
        with torch.no_grad():
            out = model(input_ids=ids[:, :9], use_cache=True)
            steps, past = [out.logits[:, -1]], out.past_key_values
            for t in range(9, 13):
                out = model(input_ids=ids[:, t : t + 1], past_key_values=past, use_cache=True)
                past = out.past_key_values
                steps.append(out.logits[:, -1])
        inc = torch.stack(steps, dim=1).float()
        assert torch.allclose(inc, full[:, 8:13], atol=1e-4), f"window={window}"


def test_packed_documents_match_separate_forwards():
    a, b = torch.randint(0, 97, (1, 9)), torch.randint(0, 97, (1, 7))
    packed = torch.cat([a, b], dim=1)
    pos = torch.cat([torch.arange(9), torch.arange(7)])[None]
    for window in (0, 4):
        model = tiny_model(dar_st_window_size=window)
        out = logits(model, packed, position_ids=pos)
        assert torch.allclose(out[:, :9], logits(model, a), atol=1e-5)
        assert torch.allclose(out[:, 9:], logits(model, b), atol=1e-5)


def test_init_from_local_latent():
    model = tiny_model()
    assert init_dar_weights_(model) == 2
    attn = model.model.layers[0].self_attn
    assert torch.equal(attn.kv_a_proj_lt.weight, attn.kv_a_proj_with_mqa.weight[:16])
    assert torch.allclose(attn.kv_b_proj_lt.weight, attn.kv_b_proj.weight[:, :16] * (32 / 16) ** 0.5)


# ---------------------------------------------------------------- FlashAttention


def _flash_vs_eager(window, packed):
    torch.manual_seed(0)
    eager = tiny_model(dar_st_window_size=window, qk_rope_head_dim=16, qk_nope_head_dim=48, v_head_dim=64)
    eager = eager.cuda().to(torch.bfloat16)
    flash = copy.deepcopy(eager)
    flash.config._attn_implementation = "flash_attention_2"
    if packed:
        ids = torch.randint(0, 97, (1, 300), device="cuda")
        pos = torch.cat([torch.arange(170), torch.arange(130)])[None].cuda()
    else:
        ids = torch.randint(0, 97, (2, 300), device="cuda")
        pos = None
    ref = logits(eager, ids, position_ids=pos)
    out = logits(flash, ids, position_ids=pos)
    # bf16 noise is ~0.01 here; a wrong window (e.g. all keys local) moves logits by ~0.5-1.
    assert (out - ref).abs().max().item() < 0.05, (window, packed, (out - ref).abs().max().item())


if pytest is not None:

    @pytest.mark.skipif(not HAS_FLASH, reason="needs flash-attn and a GPU")
    @pytest.mark.parametrize("window", [0, 4, 128])
    @pytest.mark.parametrize("packed", [False, True])
    def test_flash_matches_eager(window, packed):
        _flash_vs_eager(window, packed)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and name != "test_flash_matches_eager":
            fn()
            print("ok", name)
    if HAS_FLASH:
        for w in (0, 4, 128):
            for p in (False, True):
                _flash_vs_eager(w, p)
                print("ok flash", w, p)
    else:
        print("skip flash tests (no flash-attn / GPU)")
