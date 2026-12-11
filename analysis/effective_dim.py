"""Query-conditioned effective dimensionality of attention across token distance (Figure 1, Appendix C).

For each query position i and distance bin b (64 tokens wide, 29 bins covering
distances 1-1,856) we form the attention-weighted value aggregate

    m_i(b) = sum_{j : i - j in b} a_ij v_j        (one vector of size d_head per head)

and, per layer, head and bin, run PCA on a fixed budget of such vectors (24,000
by default). d90 is the number of principal components needed to explain 90% of
the variance; we report d90 / d_head averaged over the heads of each layer.

Only queries whose whole bin lies inside the context are used. Each 2,048-token
sequence contributes the same number of randomly chosen queries to every bin
(192 = the number of valid queries of the farthest bin), so all bins get the
same number of vectors from the same sequences. Covariances are accumulated on
the fly (float64), so no aggregate vector is stored.

Works with any GPT-NeoX (Pythia) checkpoint in Hugging Face format.

    python effective_dim.py --model EleutherAI/pythia-70m-deduped --pile-bin /path/to/pile_..._document.bin \
        --out results/pythia-70m-deduped.json
    python effective_dim.py --model EleutherAI/pythia-2.8b-deduped --jsonl docs.jsonl --out results/p2.8b.json
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def pile_sequences(path, seq_len, seed):
    """Random contiguous windows from a pre-tokenized Pile .bin (uint16 tokens, documents back to back)."""
    tokens = np.memmap(path, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(seed)
    while True:
        start = int(rng.integers(0, len(tokens) - seq_len))
        yield torch.from_numpy(tokens[start : start + seq_len].astype(np.int64))


def jsonl_sequences(path, tokenizer, seq_len):
    """The first seq_len tokens of every document with at least seq_len tokens."""
    with open(path) as f:
        for line in f:
            ids = tokenizer(json.loads(line)["text"])["input_ids"]
            if len(ids) >= seq_len:
                yield torch.tensor(ids[:seq_len])


class Collector:
    """Per layer: captures value states and attention probabilities, accumulates bin statistics."""

    def __init__(self, model, n_bins, bin_width, rows_per_bin, seed):
        cfg = model.config
        self.h, self.dh = cfg.num_attention_heads, cfg.hidden_size // cfg.num_attention_heads
        self.n_layers, self.n_bins, self.bw, self.rows = cfg.num_hidden_layers, n_bins, bin_width, rows_per_bin
        dev = next(model.parameters()).device
        shape = (self.n_layers, n_bins, self.h)
        self.count = torch.zeros(shape, dtype=torch.float64, device=dev)
        self.s1 = torch.zeros(shape + (self.dh,), dtype=torch.float64, device=dev)
        self.s2 = torch.zeros(shape + (self.dh, self.dh), dtype=torch.float64, device=dev)
        self.values = {}
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        self.dist = torch.arange(1, bin_width + 1, device=dev)  # offsets inside a bin
        for idx, layer in enumerate(model.gpt_neox.layers):
            layer.attention.query_key_value.register_forward_hook(self._grab_values(idx))
            layer.attention.register_forward_hook(self._use_probs(idx))

    def _grab_values(self, idx):
        def hook(module, inputs, output):  # output [B, T, 3 * hidden] -> values [B, H, T, d_head]
            b, t, _ = output.shape
            self.values[idx] = output.view(b, t, self.h, 3 * self.dh)[..., 2 * self.dh :].transpose(1, 2).float()

        return hook

    def _use_probs(self, idx):
        def hook(module, inputs, output):
            probs = output[1]  # [B, H, T, T]
            self.accumulate(idx, probs.float(), self.values.pop(idx))
            return (output[0], None) + tuple(output[2:])  # drop the probabilities right away

        return hook

    @torch.no_grad()
    def accumulate(self, layer, probs, values):
        t = probs.shape[-1]
        for b in range(self.n_bins):
            lo = b * self.bw + 1  # bin b covers distances lo .. lo + bw - 1
            first = lo + self.bw - 1  # earliest query whose whole bin is in context
            valid = t - first
            rows = torch.randperm(valid, generator=self.gen)[: self.rows].to(probs.device) + first
            keys = rows[:, None] - (lo - 1) - self.dist[None, :]  # [R, bw] key positions
            for s in range(probs.shape[0]):
                a = probs[s][:, rows[:, None], keys]  # [H, R, bw]
                v = values[s][:, keys]  # [H, R, bw, d_head]
                m = torch.einsum("hrk,hrkd->hrd", a, v).double()  # [H, R, d_head]
                self.count[layer, b] += m.shape[1]
                self.s1[layer, b] += m.sum(1)
                self.s2[layer, b] += torch.einsum("hrd,hre->hde", m, m)

    def d90(self, frac=0.9):
        """d90 / d_head for every (layer, bin, head); eigendecompositions on CPU, one layer at a time
        (a single batched GPU call needs a very large cuSOLVER workspace for big models)."""
        out = []
        for layer in range(self.n_layers):
            count, s1, s2 = (t[layer].cpu() for t in (self.count, self.s1, self.s2))
            mean = s1 / count[..., None]
            cov = (s2 - count[..., None, None] * mean[..., :, None] * mean[..., None, :]) / (count[..., None, None] - 1)
            eig = torch.linalg.eigvalsh(cov).flip(-1).clamp_min(0)  # descending
            ratio = eig.cumsum(-1) / eig.sum(-1, keepdim=True)
            out.append(((ratio < frac).sum(-1) + 1).float() / self.dh)  # [bins, H]
        return torch.stack(out)  # [L, bins, H]

    def save_stats(self, path):
        torch.save({"count": self.count.cpu(), "s1": self.s1.cpu(), "s2": self.s2.cpu()}, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="HF model id or folder (GPT-NeoX / Pythia)")
    p.add_argument("--revision", default=None, help="e.g. step143000")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--pile-bin", help="pre-tokenized Pile .bin (uint16); random 2,048-token windows")
    src.add_argument("--jsonl", help="jsonl with a 'text' field; documents of >= 2,048 tokens")
    p.add_argument("--out", required=True)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--bins", type=int, default=29)
    p.add_argument("--bin-width", type=int, default=64)
    p.add_argument("--vectors", type=int, default=24000, help="aggregates per (layer, head, bin)")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    max_dist = args.bins * args.bin_width
    rows = args.seq_len - max_dist  # valid queries of the farthest bin
    assert rows > 0, "seq-len must exceed bins * bin-width"
    n_seq = math.ceil(args.vectors / rows)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False

    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, dtype=getattr(torch, args.dtype), attn_implementation="eager"
    ).to(dev).eval()
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    col = Collector(model, args.bins, args.bin_width, rows, args.seed)
    seqs = pile_sequences(args.pile_bin, args.seq_len, args.seed) if args.pile_bin else jsonl_sequences(
        args.jsonl, tok, args.seq_len
    )

    t0, done = time.time(), 0
    with torch.no_grad():
        while done < n_seq:
            batch = []
            for x in seqs:
                batch.append(x)
                if len(batch) == min(args.batch, n_seq - done):
                    break
            if not batch:
                raise SystemExit(f"ran out of sequences after {done}; need {n_seq}")
            model(torch.stack(batch).to(dev), output_attentions=True, use_cache=False)
            done += len(batch)
            if done % 25 == 0 or done == n_seq:
                print(f"{done}/{n_seq} sequences, {time.time() - t0:.0f}s", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    col.save_stats(os.path.splitext(args.out)[0] + ".stats.pt")  # raw sums, to recompute without re-collecting
    d90 = col.d90()  # [L, bins, H]
    centers = [b * args.bin_width + (args.bin_width + 1) / 2 for b in range(args.bins)]
    result = {
        "model": args.model,
        "revision": args.revision,
        "data": args.pile_bin or args.jsonl,
        "seq_len": args.seq_len,
        "bin_width": args.bin_width,
        "bin_centers": centers,
        "vectors_per_bin": int(col.count[0, 0, 0].item()),
        "d_head": col.dh,
        "d90_over_dhead": d90.mean(-1).tolist(),  # [layer][bin], averaged over heads
        "d90_over_dhead_per_head": d90.tolist(),  # [layer][bin][head]
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(result, open(args.out, "w"))
    pick = [0, 7, 14, 21, 28] if args.bins >= 29 else list(range(args.bins))
    print("layer " + " ".join(f"bin{b + 1:>3}" for b in pick))
    for l in range(d90.shape[0]):
        print(f"L{l:<4} " + " ".join(f"{d90[l, b].mean().item():6.3f}" for b in pick))


if __name__ == "__main__":
    main()
