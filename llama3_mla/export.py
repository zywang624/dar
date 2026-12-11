"""Turn a distillation checkpoint into an inference-ready HF folder.

- DAR-opt (window > 0): weights unchanged; config switched to the inference
  model (``LlamaMLAForCausalLM``) with ``use_cache=True``.
- Uniform (window 0): the local latent is never used, so the model is rewritten
  as a plain MLA model of rank ``kv_lora_rank_lt`` (exactly equivalent):
  ``kv_a_proj_with_mqa`` = [distant latent rows ; original RoPE rows],
  ``kv_b_proj`` = ``kv_b_proj_lt``. Its KV cache is then the usual rank + 64.
- Plain MLA input (no distant latent, e.g. the converted model itself =
  MLA-512): weights unchanged, re-saved with this repo's modeling code so
  every Table 6 row is evaluated with the same code.

    python export.py --ckpt work/dar_w256_r256/train/checkpoint-332 --out work/dar_w256_r256/hf
    python export.py --ckpt fxmeng/TransMLA-llama3-8b-32k --out work/mla512/hf
"""

import argparse
import json
import os
import shutil
import sys

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
MODELING = os.path.join(HERE, "modeling")
sys.path.insert(0, MODELING)

from configuration_llamamla import LlamaMLAConfig  # noqa: E402
from modeling_llamamla import LlamaMLAForCausalLM  # noqa: E402

CODE_FILES = ["configuration_llamamla.py", "mla.py", "modeling_llamamla.py"]
INFER_AUTO_MAP = {
    "AutoConfig": "configuration_llamamla.LlamaMLAConfig",
    "AutoModel": "modeling_llamamla.LlamaMLAModel",
    "AutoModelForCausalLM": "modeling_llamamla.LlamaMLAForCausalLM",
}


def load_state_dict(folder):
    index = os.path.join(folder, "model.safetensors.index.json")
    files = sorted(set(json.load(open(index))["weight_map"].values())) if os.path.exists(index) else [
        "model.safetensors"
    ]
    sd = {}
    for f in files:
        sd.update(load_file(os.path.join(folder, f)))
    return sd


def merge_uniform(sd, config):
    """Rewrite a window-0 DAR state dict as plain MLA with rank kv_lora_rank_lt."""
    st_rank = config.kv_lora_rank
    out = {}
    for k, v in sd.items():
        if "_lt." in k:
            continue
        if k.endswith("kv_a_proj_with_mqa.weight"):
            v = torch.cat([sd[k.replace("kv_a_proj_with_mqa", "kv_a_proj_lt")], v[st_rank:]], dim=0)
        elif k.endswith("kv_a_proj_with_mqa.bias"):
            v = torch.cat([sd[k.replace("kv_a_proj_with_mqa", "kv_a_proj_lt")], v[st_rank:]], dim=0)
        elif k.endswith("kv_b_proj.weight"):
            v = sd[k.replace("kv_b_proj", "kv_b_proj_lt")]
        elif k.endswith("kv_a_layernorm.weight"):
            v = sd[k.replace("kv_a_layernorm", "kv_a_layernorm_lt")]
        out[k] = v
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="training checkpoint folder, or an MLA model (folder / HF id)")
    p.add_argument("--out", required=True)
    p.add_argument("--keep-dual", action="store_true", help="for window 0, keep the DAR layout (no merge)")
    args = p.parse_args()

    if not os.path.isdir(args.ckpt):
        from huggingface_hub import snapshot_download

        args.ckpt = snapshot_download(args.ckpt, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    config = LlamaMLAConfig.from_pretrained(args.ckpt)
    sd = load_state_dict(args.ckpt)
    has_lt = getattr(config, "kv_lora_rank_lt", None) is not None
    merged = has_lt and config.dar_st_window_size == 0 and not args.keep_dual
    if merged:
        sd = merge_uniform(sd, config)
        config.kv_lora_rank = config.kv_lora_rank_lt
        config.kv_lora_rank_lt = None
    config.use_cache = True
    config.architectures = ["LlamaMLAForCausalLM"]
    config.auto_map = INFER_AUTO_MAP

    model = LlamaMLAForCausalLM(config).to(torch.bfloat16)
    model.load_state_dict(sd, strict=True)
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out, max_shard_size="5GB")
    for name in CODE_FILES:
        shutil.copy2(os.path.join(MODELING, name), os.path.join(args.out, name))
    AutoTokenizer.from_pretrained(args.ckpt).save_pretrained(args.out)
    with open(os.path.join(args.out, "export_info.json"), "w") as f:
        json.dump({"source": os.path.abspath(args.ckpt), "merged_to_plain_mla": merged}, f, indent=2)
    if has_lt and not merged:
        kind = f"DAR-opt, ranks {config.kv_lora_rank}/{config.kv_lora_rank_lt}, window {config.dar_st_window_size}"
    else:
        kind = f"plain MLA, rank {config.kv_lora_rank}"
    print(f"saved {args.out} ({kind})")


if __name__ == "__main__":
    main()
