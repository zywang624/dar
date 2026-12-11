"""Decoding speed and KV-cache size of converted Pythia models (vanilla vs MLA vs DAR-opt).

check: token-by-token decoding with the explicit caches must reproduce the HF
       full forward (fp32) of the same checkpoint.
    python bench_decode.py check <hf_model_dir> [--tokens 300]

speed: per-step decoding latency of the whole model at context length T and
       batch B. The caches are filled with random values up to T - 1 tokens
       (values do not affect speed), one decoding step is captured in a CUDA
       graph and replayed; the median over repeats is reported.
    python bench_decode.py speed <hf_model_dir> [...] --batch 1 8 32 --context 2048 8192 32768
"""

import argparse
import json
import os
import statistics

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from latent_decode import CachedDecoder, kernels


def load(model_dir, dtype, device):
    model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, dtype=dtype)
    return model.to(device).eval()


def describe(model):
    cfg = model.config
    if getattr(cfg, "dar_distant_latent_dim", None) is None:
        return f"vanilla (K/V {2 * cfg.hidden_size} per token per layer)"
    w = cfg.dar_window_size
    if w == 0:
        return f"MLA d_c={cfg.dar_distant_latent_dim} d_r={cfg.dar_rotary_dim}"
    return (f"DAR-opt d_c^L={cfg.dar_local_latent_dim} d_c^D={cfg.dar_distant_latent_dim} "
            f"d_r={cfg.dar_rotary_dim} w={w}")


@torch.no_grad()
def check(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load(args.model, torch.float32, device)
    torch.manual_seed(0)
    ids = torch.randint(0, model.config.vocab_size, (2, args.tokens), device=device)
    full = model(ids, use_cache=False).logits.float()
    dec = CachedDecoder(model, batch=2, max_len=args.tokens, dtype=torch.float32, kernel=args.kernel)
    steps = torch.stack([dec.step(ids[:, t], t) for t in range(args.tokens)], dim=1).float()
    diff = (steps - full).abs()
    rel = diff.max() / full.abs().max()
    agree = (steps.argmax(-1) == full.argmax(-1)).float().mean()
    print(f"{os.path.basename(args.model.rstrip('/'))} [{args.kernel}]: {describe(model)} | max|d|={diff.max():.2e} "
          f"(rel {rel:.1e}) argmax agree={agree:.4f}")
    assert rel < 1e-4, "cached decoding does not match the full forward"


@torch.no_grad()
def time_step(dec, batch, context, repeats, warmup, device):
    pos = context - 1  # cache holds `pos` tokens; this step writes and attends position pos
    dec.fill_random(pos)
    ids = torch.zeros(batch, dtype=torch.long, device=device)
    cos_sin = dec.rope_tables(pos, next(dec.model.parameters()).dtype, device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            dec.step(ids, pos, cos_sin)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dec.step(ids, pos, cos_sin)
    for _ in range(warmup):
        graph.replay()
    times = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(10):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / 10)
    del graph
    return statistics.median(times)


def speed(args):
    device = "cuda"
    dtype = torch.bfloat16
    rows = []
    if args.tune and args.kernel != "torch":
        decode_kernels = kernels(args.kernel)

        latent, mha = set(), set()
        for model_dir in args.models:  # the cache widths these models need
            cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
            if getattr(cfg, "dar_distant_latent_dim", None) is None:
                mha.add(cfg.hidden_size // cfg.num_attention_heads)
                continue
            dr = cfg.dar_rotary_dim
            latent.add((-(-(cfg.dar_distant_latent_dim + dr) // 8) * 8, cfg.dar_distant_latent_dim))
            if cfg.dar_window_size > 0:
                latent.add((-(-(cfg.dar_local_latent_dim + dr) // 8) * 8, cfg.dar_local_latent_dim))
        decode_kernels.tune(sorted(latent), sorted(mha))
    for model_dir in args.models:
        model = load(model_dir, dtype, device)
        name = os.path.basename(model_dir.rstrip("/"))
        print(f"== {name}: {describe(model)}", flush=True)
        for batch in args.batch:
            for context in args.context:
                torch.cuda.empty_cache()
                try:
                    dec = CachedDecoder(model, batch=batch, max_len=context, dtype=dtype, kernel=args.kernel)
                    ms = time_step(dec, batch, context, args.repeats, args.warmup, device)
                    cache_gb = dec.cache_bytes(context) / 2**30
                    per_tok = dec.cache_bytes(context) / (batch * context * model.config.num_hidden_layers)
                    row = dict(model=name, kernel=args.kernel, batch=batch, context=context, ms_per_step=round(ms, 4),
                               tokens_per_s=round(batch / ms * 1e3, 1), cache_gib=round(cache_gb, 3),
                               cache_values_per_token_per_layer=round(per_tok / 2, 1))
                except torch.cuda.OutOfMemoryError:
                    row = dict(model=name, batch=batch, context=context, oom=True)
                finally:
                    dec = None
                rows.append(row)
                print(json.dumps(row), flush=True)
        del model
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("model")
    c.add_argument("--tokens", type=int, default=300)
    c.add_argument("--kernel", choices=["torch", "triton", "triton-paper"], default="torch")
    s = sub.add_parser("speed")
    s.add_argument("models", nargs="+")
    s.add_argument("--batch", type=int, nargs="+", default=[1, 8, 32])
    s.add_argument("--context", type=int, nargs="+", default=[2048, 8192, 32768])
    s.add_argument("--repeats", type=int, default=20)
    s.add_argument("--warmup", type=int, default=10)
    s.add_argument("--out")
    s.add_argument("--tune", action="store_true", help="tune the Triton launch configs on this GPU first")
    s.add_argument("--kernel", choices=["torch", "triton", "triton-paper"], default="triton",
                   help="triton: fused one-pass attention over the cache (optimized); triton-paper: the "
                        "kernel used for the paper's Figure 3; torch: separate score / value matmuls")
    args = p.parse_args()
    check(args) if args.cmd == "check" else speed(args)


if __name__ == "__main__":
    main()
