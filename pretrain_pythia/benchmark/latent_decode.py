"""Single-token decoding with explicit KV caches for converted Pythia models.

Two cache layouts, both driven by the weights of a converted HF checkpoint:

- Vanilla (GPT-NeoX MHA): per layer, keys and values ``[B, H, T, d_h]``
  (2 * d = 1024 values per token for 70M).
- DAR-opt / MLA (``modeling_dar_opt``): latent caching with weight absorption
  (Appendix A). Per layer, a distant cache ``[B, T, d_c^D + d_r]`` holding
  ``[c^D | k^R]`` for every token, and for DAR-opt a ring buffer
  ``[B, w, d_c^L + d_r]`` holding ``[c^L | k^R]`` for the last ``w`` tokens
  only; a token's local latent is overwritten once it leaves the window.
  MLA (DAR-opt with window 0) has the distant cache only.

Absorption: the content query of head h is mapped straight into each latent
space (``W^CQ_h`` folded into ``W^DK_h`` / ``W^LK_h``), and the value
up-projection is folded into the output projection (``W^DV_h W^O_h``), so
keys and values are never decompressed. Scores and outputs are computed with
plain batched matmuls over the cached latents; all heads share one latent
cache, so each decoding step reads the cache once.

Positions are shared across the batch (every sequence has the same length),
which is all the benchmark needs.
"""

import torch
import torch.nn.functional as F
from torch import nn


def _rope_neox(x, cos, sin):
    """GPT-NeoX rotate-half RoPE on the leading cos.shape[-1] channels of x."""
    d = cos.shape[-1]
    x_rot, x_pass = x[..., :d], x[..., d:]
    x1, x2 = x_rot[..., : d // 2], x_rot[..., d // 2 :]
    rotated = torch.cat((-x2, x1), dim=-1)
    return torch.cat((x_rot * cos + rotated * sin, x_pass), dim=-1)


def _cos_sin(inv_freq, position, dtype, device):
    freqs = torch.tensor(float(position), device=device) * inv_freq.float().to(device)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)



def kernels(kernel):
    """The Triton kernel module for --kernel: triton (optimized) or triton-paper (as in the paper)."""
    import importlib

    return importlib.import_module({"triton": "decode_kernels", "triton-paper": "decode_kernels_paper"}[kernel])

class VanillaLayerCache(nn.Module):
    """MHA decoding for one GPT-NeoX attention layer with a [B, H, T, d_h] K/V cache."""

    def __init__(self, attn, rotary_emb, batch, max_len, dtype, kernel="torch"):
        super().__init__()
        self.attn = attn
        self.kernel = kernel
        self.inv_freq = rotary_emb.inv_freq
        self.rot = attn.rotary_ndims
        self.h, self.dh = attn.config.num_attention_heads, attn.head_size
        self.scaling = attn.scaling
        dev = attn.dense.weight.device
        self.register_buffer("k", torch.zeros(batch, self.h, max_len, self.dh, device=dev, dtype=dtype))
        self.register_buffer("v", torch.zeros_like(self.k))

    def cache_bytes(self, length):
        return 2 * self.k.shape[0] * self.h * length * self.dh * self.k.element_size()

    def fill_random(self, length):
        self.k[:, :, :length].normal_()
        self.v[:, :, :length].normal_()

    def forward(self, x, pos, cos_sin=None):  # x [B, d]
        b = x.shape[0]
        qkv = self.attn.query_key_value(x).view(b, self.h, 3 * self.dh)
        q, k, v = qkv.chunk(3, dim=-1)  # [B, H, d_h]
        cos, sin = cos_sin if cos_sin is not None else _cos_sin(self.inv_freq, pos, x.dtype, x.device)
        q, k = _rope_neox(q, cos, sin), _rope_neox(k, cos, sin)
        self.k[:, :, pos] = k
        self.v[:, :, pos] = v
        t = pos + 1
        if self.kernel != "torch":  # one pass over K and V
            ctx = kernels(self.kernel).mha_attention(q, self.k, self.v, t, self.scaling)
        else:
            scores = torch.matmul(q[:, :, None], self.k[:, :, :t].transpose(-1, -2)) * self.scaling
            probs = F.softmax(scores.float(), dim=-1).to(x.dtype)
            ctx = torch.matmul(probs, self.v[:, :, :t])[:, :, 0]  # [B, H, d_h]
        return self.attn.dense(ctx.reshape(b, self.h * self.dh))


class LatentLayerCache(nn.Module):
    """Absorbed latent decoding for one DAR-opt (or MLA, window 0) attention layer."""

    def __init__(self, attn, batch, max_len, dtype, kernel="torch"):
        super().__init__()
        self.attn = attn
        self.kernel = kernel
        h, dh, dr = attn.num_heads, attn.head_size, attn.rotary_dim
        self.h, self.dh, self.dr, self.w = h, dh, dr, attn.window_size
        self.dd = attn.distant_dim
        self.dl = attn.local_dim if self.w > 0 else 0
        self.scaling = attn.scaling
        dev = attn.dense.weight.device
        wq = attn.query.weight.float().view(h, dh, -1)  # W^CQ_h  [H, d_h, d]
        wo = attn.dense.weight.float().view(-1, h, dh)  # W^O_h   [d, H, d_h]

        def absorb(kv_proj):
            wk, wv = kv_proj.weight.float().chunk(2, dim=0)  # [H*d_h, d_c] each
            wk, wv = wk.view(h, dh, -1), wv.view(h, dh, -1)
            q_abs = torch.einsum("hec,hed->hcd", wk, wq).reshape(-1, wq.shape[-1])  # [H*d_c, d]
            o_abs = torch.einsum("ohe,hec->ohc", wo, wv).reshape(wo.shape[0], -1)  # [d, H*d_c]
            return q_abs.to(dtype), o_abs.to(dtype)

        self.q_dist, self.o_dist = absorb(attn.distant_kv_proj)
        if self.w > 0:
            self.q_local, self.o_local = absorb(attn.local_kv_proj)
        # Cache rows are padded to a multiple of 8 values (zeros; queries padded to match): bf16
        # matmuls over odd widths such as 150 + 32 = 182 are much slower on tensor cores.
        self.wd = -(-(self.dd + dr) // 8) * 8
        self.wl = -(-(self.dl + dr) // 8) * 8 if self.w > 0 else 0
        self.register_buffer("dist", torch.zeros(batch, max_len, self.wd, device=dev, dtype=dtype))
        if self.w > 0:
            self.register_buffer("ring", torch.zeros(batch, self.w, self.wl, device=dev, dtype=dtype))

    def cache_bytes(self, length):
        n = self.dist.shape[0] * length * self.wd  # allocated (padded) width
        if self.w > 0:
            n += self.ring.numel()
        return n * self.dist.element_size()

    def fill_random(self, length):
        self.dist[:, :length, : self.dd + self.dr].normal_()
        if self.w > 0:
            self.ring[..., : self.dl + self.dr].normal_()

    def forward(self, x, pos, cos_sin=None):  # x [B, d]
        a, b = self.attn, x.shape[0]
        q_rot = a.rotary_query(x).view(b, self.h, self.dr)
        k_rot = a.rotary_key(x)  # [B, d_r]
        cos, sin = cos_sin if cos_sin is not None else _cos_sin(a.inv_freq, pos, x.dtype, x.device)
        q_rot, k_rot = _rope_neox(q_rot, cos, sin), _rope_neox(k_rot, cos, sin)

        c_dist = a.distant_latent_norm(a.distant_latent_proj(x))
        self.dist[:, pos, : self.dd + self.dr] = torch.cat((c_dist, k_rot), dim=-1)
        q_dist = torch.cat((F.linear(x, self.q_dist).view(b, self.h, self.dd), q_rot), dim=-1)
        q_dist = F.pad(q_dist, (0, self.wd - self.dd - self.dr))

        if self.kernel != "torch":  # each cache row read once, as key and as value
            return self._triton_attend(x, pos, q_dist, k_rot)

        if self.w == 0:
            scores = torch.matmul(q_dist, self.dist[:, : pos + 1].transpose(1, 2)) * self.scaling
            probs = F.softmax(scores.float(), dim=-1).to(x.dtype)
            # Read whole (padded) rows and slice afterwards: a strided d_c-wide slice is slow when
            # d_c is not a multiple of 8.
            ctx = torch.matmul(probs, self.dist[:, : pos + 1])[..., : self.dd]  # [B, H, d_c]
            return F.linear(ctx.reshape(b, -1), self.o_dist)

        c_local = a.local_latent_norm(a.local_latent_proj(x))
        self.ring[:, pos % self.w, : self.dl + self.dr] = torch.cat((c_local, k_rot), dim=-1)
        q_local = torch.cat((F.linear(x, self.q_local).view(b, self.h, self.dl), q_rot), dim=-1)
        q_local = F.pad(q_local, (0, self.wl - self.dl - self.dr))
        n_local = min(pos + 1, self.w)  # local keys: positions pos-w+1 .. pos (ring slots)
        n_dist = pos + 1 - n_local  # distant keys: positions 0 .. pos-w
        ring = self.ring[:, :n_local]
        s_local = torch.matmul(q_local, ring.transpose(1, 2))
        if n_dist > 0:
            dist = self.dist[:, :n_dist]
            s_dist = torch.matmul(q_dist, dist.transpose(1, 2))
            scores = torch.cat((s_dist, s_local), dim=-1) * self.scaling
        else:
            scores = s_local * self.scaling
        probs = F.softmax(scores.float(), dim=-1).to(x.dtype)
        out = F.linear(torch.matmul(probs[..., n_dist:], ring)[..., : self.dl].reshape(b, -1), self.o_local)
        if n_dist > 0:
            out = out + F.linear(torch.matmul(probs[..., :n_dist], dist)[..., : self.dd].reshape(b, -1), self.o_dist)
        return out

    def _triton_attend(self, x, pos, q_dist, k_rot):
        """Fused path: every cache row is read once (as key and as value); the local and distant
        parts are merged through their log-sum-exp, i.e. one softmax over all keys."""
        latent_attention = kernels(self.kernel).latent_attention
        a, b = self.attn, x.shape[0]
        if self.w == 0:
            ctx, _ = latent_attention(q_dist, self.dist, pos + 1, self.dd, self.scaling)
            return F.linear(ctx.reshape(b, -1), self.o_dist)
        c_local = a.local_latent_norm(a.local_latent_proj(x))
        self.ring[:, pos % self.w, : self.dl + self.dr] = torch.cat((c_local, k_rot), dim=-1)
        q_rot = q_dist[..., self.dd : self.dd + self.dr]
        q_local = F.pad(torch.cat((F.linear(x, self.q_local).view(b, self.h, self.dl), q_rot), dim=-1),
                        (0, self.wl - self.dl - self.dr))
        n_local = min(pos + 1, self.w)
        n_dist = pos + 1 - n_local
        o_l, lse_l = latent_attention(q_local, self.ring, n_local, self.dl, self.scaling)
        if n_dist == 0:
            return F.linear(o_l.reshape(b, -1), self.o_local)
        o_d, lse_d = latent_attention(q_dist, self.dist, n_dist, self.dd, self.scaling)
        lse = torch.logaddexp(lse_l, lse_d)  # one softmax over both key sets
        w_l = torch.exp(lse_l - lse).unsqueeze(-1).to(x.dtype)
        w_d = torch.exp(lse_d - lse).unsqueeze(-1).to(x.dtype)
        return F.linear((o_l * w_l).reshape(b, -1), self.o_local) + F.linear((o_d * w_d).reshape(b, -1), self.o_dist)


class CachedDecoder(nn.Module):
    """Token-by-token decoding of a converted Pythia model (vanilla or DAR-opt/MLA)."""

    def __init__(self, model, batch, max_len, dtype=torch.bfloat16, kernel="torch"):
        super().__init__()
        self.model = model.eval()
        neox = model.gpt_neox
        self.kind = "latent" if hasattr(neox.layers[0].attention, "distant_kv_proj") else "vanilla"
        caches = []
        for layer in neox.layers:
            if self.kind == "latent":
                caches.append(LatentLayerCache(layer.attention, batch, max_len, dtype, kernel))
            else:
                caches.append(VanillaLayerCache(layer.attention, neox.rotary_emb, batch, max_len, dtype, kernel))
        self.caches = nn.ModuleList(caches)
        self.batch, self.max_len = batch, max_len

    def cache_bytes(self, length):
        return sum(c.cache_bytes(length) for c in self.caches)

    def fill_random(self, length):
        for c in self.caches:
            c.fill_random(length)

    @torch.no_grad()
    def step(self, input_ids, pos, cos_sin=None):
        """Logits [B, V] for tokens input_ids [B] at position pos (pos tokens already cached)."""
        neox = self.model.gpt_neox
        h = neox.embed_in(input_ids)
        for layer, cache in zip(neox.layers, self.caches):
            attn_out = cache(layer.input_layernorm(h), pos, cos_sin)
            if layer.use_parallel_residual:
                h = h + attn_out + layer.mlp(layer.post_attention_layernorm(h))
            else:
                h = h + attn_out
                h = h + layer.mlp(layer.post_attention_layernorm(h))
        return self.model.embed_out(neox.final_layer_norm(h))

    def rope_tables(self, pos, dtype, device):
        """Precomputed (cos, sin) for a fixed position (used for CUDA-graph capture)."""
        c = self.caches[0]
        inv = c.attn.inv_freq if self.kind == "latent" else c.inv_freq
        return _cos_sin(inv, pos, dtype, device)
