"""Build a distillation student from the converted MLA model (MLA-512, the teacher).

Adds a distant content latent of rank ``--rank`` to every layer, initialized by
standard MLA rank truncation of the local latent (first ``rank`` latent rows of
``kv_a_proj_with_mqa``; first ``rank`` columns of ``kv_b_proj`` scaled by
``sqrt(kv_lora_rank / rank)``), and sets the local window ``--window``:

    --window 256 --rank 256   DAR-opt   (d_c^L = 512 within 256 tokens, d_c^D = 256 beyond)
    --window 0   --rank 256   MLA-256 (every key uses the rank-256 latent)
    --window 0   --rank 272   MLA-272 (matched average cache at 8K)

All original weights are copied unchanged; they stay frozen during distillation
and also serve as the teacher. The output folder is ready for
``train_distill.sh`` (its auto_map points at the distillation wrapper).

    python init_student.py --base fxmeng/TransMLA-llama3-8b-32k --out work/dar_w256_r256 --rank 256 --window 256
"""

import argparse
import json
import os
import shutil
import sys

import torch
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
MODELING = os.path.join(HERE, "modeling")
sys.path.insert(0, MODELING)

from configuration_llamamla import LlamaMLAConfig  # noqa: E402
from modeling_llamamla import LlamaMLADistillForCausalLM, init_dar_weights_  # noqa: E402

CODE_FILES = ["configuration_llamamla.py", "mla.py", "modeling_llamamla.py"]
TRAIN_AUTO_MAP = {
    "AutoConfig": "configuration_llamamla.LlamaMLAConfig",
    "AutoModel": "modeling_llamamla.LlamaMLAModel",
    "AutoModelForCausalLM": "modeling_llamamla.LlamaMLADistillForCausalLM",
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="fxmeng/TransMLA-llama3-8b-32k", help="MLA model (HF id or folder)")
    p.add_argument("--out", required=True)
    p.add_argument("--rank", type=int, default=256, help="rank of the distant latent (kv_lora_rank_lt)")
    p.add_argument("--window", type=int, default=256, help="local window w; 0 = Uniform")
    args = p.parse_args()

    config = LlamaMLAConfig.from_pretrained(args.base)
    if getattr(config, "kv_lora_rank_lt", None) is not None:
        raise SystemExit(f"{args.base} already has a distant latent; expected the plain MLA model")
    if not 0 < args.rank <= config.kv_lora_rank:
        raise SystemExit(f"--rank must be in (0, {config.kv_lora_rank}]")
    if args.window < 0:
        raise SystemExit("--window must be >= 0")
    config.kv_lora_rank_lt = args.rank
    config.dar_st_window_size = args.window
    config.use_cache = False
    config.architectures = ["LlamaMLADistillForCausalLM"]
    config.auto_map = TRAIN_AUTO_MAP

    model, info = LlamaMLADistillForCausalLM.from_pretrained(
        args.base, config=config, dtype=torch.bfloat16, output_loading_info=True
    )
    missing = sorted(info["missing_keys"])
    unexpected = sorted(info["unexpected_keys"])
    if unexpected or any("_lt" not in k for k in missing):
        raise SystemExit(f"unexpected weight mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    n = init_dar_weights_(model)
    print(f"initialized the rank-{args.rank} distant latent in {n} layers (window {args.window})")

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out, max_shard_size="5GB")
    for name in CODE_FILES:
        shutil.copy2(os.path.join(MODELING, name), os.path.join(args.out, name))
    AutoTokenizer.from_pretrained(args.base).save_pretrained(args.out)
    with open(os.path.join(args.out, "student_init.json"), "w") as f:
        json.dump(
            {
                "base": args.base,
                "kv_lora_rank": config.kv_lora_rank,
                "kv_lora_rank_lt": args.rank,
                "dar_st_window_size": args.window,
                "init": "distant latent = first `rank` latent rows of kv_a_proj_with_mqa; "
                "kv_b_proj_lt = kv_b_proj[:, :rank] * sqrt(kv_lora_rank / rank); RoPE key shared",
            },
            f,
            indent=2,
        )
    print("saved", args.out)


if __name__ == "__main__":
    main()
