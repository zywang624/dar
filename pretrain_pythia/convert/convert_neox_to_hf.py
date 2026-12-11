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

"""Convert a GPT-NeoX checkpoint (Vanilla, DAR or DAR-opt) to Hugging Face.

The model type comes from `dar_type` in the training configs, which NeoX saves
next to the weights in <checkpoint>/global_stepN/configs/:

    dar_type: null     -> transformers.GPTNeoXForCausalLM (no custom code)
    dar_type: dar      -> modeling_dar.DARForCausalLM
    dar_type: dar_opt  -> modeling_dar_opt.DAROptForCausalLM

For DAR / DAR-opt the modeling file is copied into the output directory and
registered in config.json's auto_map, so the result loads with
`AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True)`. After
saving, the model is reloaded that way and its logits are checked against the
converted model.

Usage:
    python convert_neox_to_hf.py \
        --input_dir ../checkpoints/pythia-70m/dar_d128_w128/global_step19073 \
        --output_dir ../hf_models/pythia-70m-dar_d128_w128 \
        --tokenizer_file ../data/pythia_pile_idxmaps/20B_tokenizer.json
"""

import argparse
import glob
import os
import sys

import torch
import yaml
from transformers import AutoModelForCausalLM, GPTNeoXConfig, GPTNeoXForCausalLM
from transformers import GPTNeoXTokenizerFast

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modeling_dar import DARConfig, DARForCausalLM  # noqa: E402
from modeling_dar_opt import DAROptConfig, DAROptForCausalLM  # noqa: E402

MODEL_CLASSES = {
    None: (GPTNeoXConfig, GPTNeoXForCausalLM),
    "dar": (DARConfig, DARForCausalLM),
    "dar_opt": (DAROptConfig, DAROptForCausalLM),
}

# Buffers NeoX saves in its layer state dicts that have no HF counterpart.
IGNORED_SUFFIXES = ("rotary_emb.inv_freq",)


def load_neox_config(config_files):
    """Merge NeoX yml files like NeoXArgs.from_ymls, with '-' -> '_' in keys."""
    config = {}
    for path in config_files:
        with open(path) as f:
            for key, value in yaml.safe_load(f).items():
                key = key.replace("-", "_")
                if key in config:
                    raise ValueError(f"{path}: duplicate key {key}")
                config[key] = value
    return config


def load_layer(input_dir, layer_idx):
    path = os.path.join(input_dir, f"layer_{layer_idx:02d}-model_00-model_states.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found: expected a pipeline-parallel NeoX checkpoint "
            "(pipe-parallel-size >= 1) saved with model-parallel-size 1."
        )
    state = torch.load(path, map_location="cpu")
    return {k: v for k, v in state.items() if not k.endswith(IGNORED_SUFFIXES)}


def build_hf_config(neox, vocab_size, eos_token_id, dtype):
    def check(key, expected, default=None):
        value = neox.get(key, default)
        if value != expected:
            raise ValueError(
                f"unsupported {key}={value!r}; HF GPT-NeoX needs {expected!r}"
            )

    check("model_parallel_size", 1, default=1)
    check("pos_emb", "rotary", default="learned")
    check("norm", "layernorm", default="layernorm")
    check("activation", "gelu", default="gelu")
    check("gpt_j_tied", False, default=False)
    check("no_weight_tying", True, default=False)

    hidden_size = neox["hidden_size"]
    kwargs = dict(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=neox["num_layers"],
        num_attention_heads=neox["num_attention_heads"],
        intermediate_size=4 * hidden_size,
        hidden_act="gelu",
        rotary_pct=neox.get("rotary_pct", 1.0),
        rotary_emb_base=neox.get("rotary_emb_base", 10000),
        max_position_embeddings=neox["max_position_embeddings"],
        layer_norm_eps=neox.get("layernorm_epsilon", 1.0e-5),
        use_parallel_residual=neox.get("gpt_j_residual", False),
        tie_word_embeddings=False,
        bos_token_id=eos_token_id,
        eos_token_id=eos_token_id,
        torch_dtype=dtype,
    )

    dar_type = neox.get("dar_type")
    if dar_type == "dar":
        kwargs.update(
            dar_window_size=neox["dar_window_size"],
            dar_down_dim=neox["dar_down_dim"],
        )
    elif dar_type == "dar_opt":
        kwargs.update(
            dar_window_size=neox["dar_window_size"],
            dar_local_latent_dim=neox.get("dar_local_latent_dim"),
            dar_distant_latent_dim=neox["dar_distant_latent_dim"],
            dar_rotary_dim=neox["dar_rotary_dim"],
            rms_norm_eps=neox.get("rms_norm_epsilon", 1.0e-8),
        )
    elif dar_type is not None:
        raise ValueError(f"unknown dar_type {dar_type!r}")
    return MODEL_CLASSES[dar_type][0](**kwargs)


def convert(input_dir, neox, tokenizer, dtype):
    num_layers = neox["num_layers"]
    eos_token_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")

    embed = load_layer(input_dir, 0)
    vocab_size = embed["word_embeddings.weight"].shape[0]
    config = build_hf_config(neox, vocab_size, eos_token_id, dtype)
    model = MODEL_CLASSES[neox.get("dar_type")][1](config).float()

    # Pipeline layout: 0 embedding, 1 _pre_transformer_block, 2..L+1
    # transformer layers, L+2 _post_transformer_block, L+3 final norm,
    # L+4 output projection. Layer parameter names match HF GPT-NeoX.
    model.gpt_neox.embed_in.load_state_dict(
        {"weight": embed["word_embeddings.weight"]}, strict=True
    )
    for i in range(num_layers):
        model.gpt_neox.layers[i].load_state_dict(
            load_layer(input_dir, i + 2), strict=True
        )
    final_norm = load_layer(input_dir, num_layers + 3)
    model.gpt_neox.final_layer_norm.load_state_dict(
        {"weight": final_norm["norm.weight"], "bias": final_norm["norm.bias"]},
        strict=True,
    )
    model.embed_out.load_state_dict(
        {"weight": load_layer(input_dir, num_layers + 4)["final_linear.weight"]},
        strict=True,
    )
    # Cast parameters only: the rotary inv_freq buffers stay fp32, as they are
    # when the saved model is loaded with from_pretrained.
    for param in model.parameters():
        param.data = param.data.to(dtype)
    return model


@torch.no_grad()
def verify_reload(model, output_dir):
    """Reload through AutoModelForCausalLM and compare logits on random tokens."""
    reloaded = AutoModelForCausalLM.from_pretrained(
        output_dir, trust_remote_code=True, torch_dtype=model.dtype
    )
    if type(reloaded).__name__ != type(model).__name__:
        raise RuntimeError(
            f"reloaded as {type(reloaded).__name__}, expected {type(model).__name__}"
        )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, reloaded = model.to(device).eval(), reloaded.to(device).eval()
    seq_len = min(512, model.config.max_position_embeddings)
    tokens = torch.randint(0, model.config.vocab_size, (1, seq_len), device=device)
    diff = (model(tokens).logits - reloaded(tokens).logits).abs().max().item()
    if diff != 0.0:
        raise RuntimeError(
            f"reloaded model differs from the converted one (max |dlogit| = {diff})"
        )
    print(f"verified: reloads as {type(reloaded).__name__} with identical logits")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--input_dir",
        required=True,
        help="NeoX checkpoint dir, e.g. .../global_step19073",
    )
    parser.add_argument(
        "--output_dir", required=True, help="where to write the HF model"
    )
    parser.add_argument(
        "--config_files",
        nargs="+",
        default=None,
        help="NeoX yml files (default: all files in <input_dir>/configs)",
    )
    parser.add_argument(
        "--tokenizer_file",
        default=None,
        help="20B_tokenizer.json (default: vocab-file from the configs)",
    )
    parser.add_argument(
        "--dtype", choices=["float16", "float32", "bfloat16"], default="float16"
    )
    args = parser.parse_args()

    config_files = args.config_files or sorted(
        glob.glob(os.path.join(args.input_dir, "configs", "*.yml"))
    )
    if not config_files:
        raise FileNotFoundError(
            f"no configs in {args.input_dir}/configs; pass --config_files"
        )
    neox = load_neox_config(config_files)

    tokenizer_file = args.tokenizer_file or neox.get("vocab_file")
    if not tokenizer_file or not os.path.exists(tokenizer_file):
        raise FileNotFoundError(
            f"tokenizer file {tokenizer_file!r} not found; pass --tokenizer_file"
        )
    tokenizer = GPTNeoXTokenizerFast(
        tokenizer_file=tokenizer_file,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        unk_token="<|endoftext|>",
    )

    dtype = getattr(torch, args.dtype)
    print(
        f"converting {args.input_dir} (dar_type={neox.get('dar_type')}) to {args.dtype}"
    )
    model = convert(args.input_dir, neox, tokenizer, dtype)

    if neox.get("dar_type") is not None:
        # Copy the modeling file into output_dir and record it in auto_map.
        type(model.config).register_for_auto_class()
        type(model).register_for_auto_class("AutoModelForCausalLM")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"saved to {args.output_dir}")

    verify_reload(model, args.output_dir)


if __name__ == "__main__":
    main()
