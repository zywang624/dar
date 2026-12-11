"""Single-query (decoding) attention kernels in Triton: the version used for the paper's Figure 3.

A latent row is processed as one tile whose width is padded to the next power of
two (Triton block shapes must be powers of two), so latents such as 120 + 32 = 152
load and compute on 256 columns. decode_kernels.py removes this padding by
splitting a row into up to three power-of-two segments and is faster for
DAR-opt; use this file (--kernel triton-paper) to reproduce the paper's numbers.


Every cache row is read from memory exactly once per decoding step: each program
loads a tile of rows, computes the scores of all its queries against it and
accumulates the softmax-weighted values from the same tile (online softmax). The
context is split into chunks processed in parallel and merged by log-sum-exp.

- latent_attention: one cache shared by all heads (MLA / DAR-opt latents). Scores
  use the first `dk` columns of a row, values its first `dv` columns, so a latent
  row [c | k^R] serves as both key and value.
- mha_attention: per-head keys and values (vanilla multi-head attention).

Both return the normalized output and the log-sum-exp of the scores, so two key
sets (DAR-opt's local and distant parts) can be merged exactly.
"""

import math

import torch
import triton
import triton.language as tl


def _next_pow2(x):
    return 1 << (int(x) - 1).bit_length()


@triton.jit
def _latent_partial(Q, C, O, L, s_qb, s_qh, s_cb, s_ct, s_ob, s_os, s_oh, s_lb, s_ls, n_keys, chunk, scale,
                    H: tl.constexpr, HP: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, BD: tl.constexpr,
                    BT: tl.constexpr, IEEE: tl.constexpr, STAGES: tl.constexpr):
    b = tl.program_id(0)
    s = tl.program_id(1)
    h = tl.arange(0, HP)
    d = tl.arange(0, BD)
    q = tl.load(Q + b * s_qb + h[:, None] * s_qh + d[None, :], mask=(h[:, None] < H) & (d[None, :] < DK), other=0.0)
    m = tl.full([HP], float("-inf"), tl.float32)
    l = tl.zeros([HP], tl.float32)
    acc = tl.zeros([HP, BD], tl.float32)
    start = s * chunk
    end = tl.minimum(start + chunk, n_keys)
    for t0 in tl.range(start, end, BT, num_stages=STAGES):
        t = t0 + tl.arange(0, BT)
        valid = t < end
        c = tl.load(C + b * s_cb + t[:, None] * s_ct + d[None, :], mask=valid[:, None] & (d[None, :] < DK), other=0.0)
        if IEEE:
            sc = tl.dot(q, tl.trans(c), input_precision="ieee") * scale
        else:
            sc = tl.dot(q, tl.trans(c)) * scale
        sc = tl.where(valid[None, :], sc, float("-inf"))
        m_new = tl.maximum(m, tl.max(sc, 1))
        p = tl.exp(sc - m_new[:, None])
        alpha = tl.exp(m - m_new)
        l = l * alpha + tl.sum(p, 1)
        cv = tl.where(d[None, :] < DV, c, 0.0)  # the value part of the same rows (no second read)
        if IEEE:
            acc = acc * alpha[:, None] + tl.dot(p.to(c.dtype), cv, input_precision="ieee")
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(c.dtype), cv)
        m = m_new
    tl.store(O + b * s_ob + s * s_os + h[:, None] * s_oh + d[None, :], acc / l[:, None],
             mask=(h[:, None] < H) & (d[None, :] < DV))
    tl.store(L + b * s_lb + s * s_ls + h, m + tl.log(l), mask=h < H)


@triton.jit
def _mha_partial(Q, K, V, O, L, s_qbh, s_kbh, s_kt, s_obh, s_os, s_lbh, n_keys, chunk, scale,
                 DH: tl.constexpr, BT: tl.constexpr):
    bh = tl.program_id(0)
    s = tl.program_id(1)
    d = tl.arange(0, DH)
    q = tl.load(Q + bh * s_qbh + d).to(tl.float32)
    m = tl.full([1], float("-inf"), tl.float32)
    l = tl.zeros([1], tl.float32)
    acc = tl.zeros([DH], tl.float32)
    start = s * chunk
    end = tl.minimum(start + chunk, n_keys)
    for t0 in range(start, end, BT):
        t = t0 + tl.arange(0, BT)
        valid = t < end
        off = bh * s_kbh + t[:, None] * s_kt + d[None, :]
        k = tl.load(K + off, mask=valid[:, None], other=0.0).to(tl.float32)
        v = tl.load(V + off, mask=valid[:, None], other=0.0).to(tl.float32)
        sc = tl.sum(k * q[None, :], 1) * scale
        sc = tl.where(valid, sc, float("-inf"))
        m_new = tl.maximum(m, tl.max(sc, 0))
        p = tl.exp(sc - m_new)
        alpha = tl.exp(m - m_new)
        l = l * alpha + tl.sum(p, 0)
        acc = acc * alpha + tl.sum(p[:, None] * v, 0)
        m = m_new
    tl.store(O + bh * s_obh + s * s_os + d, acc / l)
    tl.store(L + bh * s_lbh + s + tl.arange(0, 1), m + tl.log(l))


def _merge(o, lse):
    """o [..., S, X, D], lse [..., S, X] over S chunks -> ([..., X, D], [..., X])."""
    total = torch.logsumexp(lse, dim=-2)
    w = torch.exp(lse - total.unsqueeze(-2))
    return (o * w.unsqueeze(-1)).sum(-3), total


LATENT_CFG = {}  # (padded width, dtype) -> (chunk, rows per tile, warps, stages); filled by tuning


def latent_attention(q, cache, n_keys, dv, scale, chunk=None, bt=None, warps=None, stages=None):
    """q [B, H, Dq] (Dq <= cache width; extra cache columns are ignored), cache [B, T_alloc, Dc].

    Attends to cache rows [0, n_keys). Returns (out [B, H, dv] in q.dtype, lse [B, H] fp32)."""
    b, h, dk = q.shape
    bd = max(16, _next_pow2(max(dk, dv)))
    d_chunk, d_bt, d_warps, d_stages = LATENT_CFG.get(
        (bd, cache.dtype), (256, max(16, min(64, 32768 // (bd * cache.element_size()))), 4 if bd <= 256 else 8, 2))
    chunk, bt = chunk or d_chunk, bt or d_bt
    warps, stages = warps or d_warps, stages or d_stages
    splits = max(1, math.ceil(n_keys / chunk))
    o = torch.empty(b, splits, h, dv, device=q.device, dtype=torch.float32)
    lse = torch.empty(b, splits, h, device=q.device, dtype=torch.float32)
    _latent_partial[(b, splits)](
        q, cache, o, lse, q.stride(0), q.stride(1), cache.stride(0), cache.stride(1), o.stride(0), o.stride(1),
        o.stride(2), lse.stride(0), lse.stride(1), n_keys, chunk, scale, H=h, HP=max(16, _next_pow2(h)), DK=dk,
        DV=dv, BD=bd, BT=bt, IEEE=q.dtype == torch.float32, STAGES=stages, num_warps=warps,
    )
    out, total = _merge(o, lse)
    return out.to(q.dtype), total


MHA_CFG = {}  # (head dim, dtype) -> (chunk, rows per tile, warps); filled by tuning


def mha_attention(q, k, v, n_keys, scale, chunk=None, bt=None, warps=None):
    """q [B, H, Dh], k / v [B, H, T_alloc, Dh]. Returns out [B, H, Dh] in q.dtype (keys [0, n_keys))."""
    b, h, dh = q.shape
    q = q.contiguous()
    d_chunk, d_bt, d_warps = MHA_CFG.get((dh, k.dtype), (512, 64, 4))
    chunk, bt, warps = chunk or d_chunk, bt or d_bt, warps or d_warps
    splits = max(1, math.ceil(n_keys / chunk))
    o = torch.empty(b * h, splits, dh, device=q.device, dtype=torch.float32)
    lse = torch.empty(b * h, splits, device=q.device, dtype=torch.float32)
    _mha_partial[(b * h, splits)](
        q, k, v, o, lse, dh, k.stride(1), k.stride(2), o.stride(0), o.stride(1), lse.stride(0), n_keys, chunk,
        scale, DH=dh, BT=bt, num_warps=warps,
    )
    out, _ = _merge(o.unsqueeze(2), lse.unsqueeze(2))  # [BH, S, 1, Dh] -> merge over the chunk dim S
    return out.view(b, h, dh).to(q.dtype)


def _time(fn, n=30):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(n):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / n


def tune(latent_shapes, mha_dims, batch=8, n_keys=32768, heads=8, dtype=torch.bfloat16, log=print):
    """Pick the fastest launch config on this GPU for each latent (dk, dv) and each MHA head dim.

    Fills LATENT_CFG / MHA_CFG; every kernel gets the same search (fair comparison)."""
    import itertools

    dev = "cuda"
    for dk, dv in latent_shapes:
        q = torch.randn(batch, heads, dk, device=dev, dtype=dtype)
        c = torch.randn(batch, n_keys, dk, device=dev, dtype=dtype)
        ref, _ = latent_attention(q, c, n_keys, dv, 0.1, 256, 16, 4, 2)
        best = None
        for cfg in itertools.product([128, 256, 512, 1024], [16, 32, 64], [4, 8], [2, 3, 4]):
            try:
                out, _ = latent_attention(q, c, n_keys, dv, 0.1, *cfg)
                if (out.float() - ref.float()).abs().max() > 5e-2:
                    continue
                ms = _time(lambda: latent_attention(q, c, n_keys, dv, 0.1, *cfg))
            except Exception:  # config does not fit (shared memory / registers)
                continue
            if best is None or ms < best[0]:
                best = (ms, cfg)
        bd = max(16, _next_pow2(max(dk, dv)))
        LATENT_CFG[(bd, dtype)] = best[1]
        log(f"latent dk={dk} dv={dv}: {best[0]:.3f} ms ({c.numel() * c.element_size() / best[0] / 1e6:.0f} GB/s) "
            f"chunk/rows/warps/stages={best[1]}")
    for dh in mha_dims:
        q = torch.randn(batch, heads, dh, device=dev, dtype=dtype)
        k = torch.randn(batch, heads, n_keys, dh, device=dev, dtype=dtype)
        v = torch.randn_like(k)
        best = None
        for cfg in itertools.product([128, 256, 512, 1024], [16, 32, 64, 128], [2, 4, 8]):
            try:
                ms = _time(lambda: mha_attention(q, k, v, n_keys, 0.125, *cfg))
            except Exception:
                continue
            if best is None or ms < best[0]:
                best = (ms, cfg)
        MHA_CFG[(dh, dtype)] = best[1]
        log(f"mha dh={dh}: {best[0]:.3f} ms ({2 * k.numel() * k.element_size() / best[0] / 1e6:.0f} GB/s) "
            f"chunk/rows/warps={best[1]}")
