"""Single-query (decoding) attention kernels in Triton, flash-decoding style (optimized).

Compared with decode_kernels_paper.py (the version behind the paper's Figure 3),
a latent row is split into up to three power-of-two segments instead of being
padded to the next power of two, and tuning picks the faster of the two layouts
per cache width. This removes wasted work for widths such as 120 + 32 = 152.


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


def _segments(width, n=3, minimum=16):
    """Split `width` into at most n (1-3) power-of-two segments covering it (the last one may be padded):
    768 -> (512, 256, 0), 184 -> (128, 32, 32), 512 -> (512, 0, 0); n=1 pads to one power of two
    (184 -> (256, 0, 0)). Always returns three entries; unused segments are 0."""
    segs, rest = [], width
    while rest > 0 and len(segs) < n - 1:
        seg = max(minimum, 1 << (rest.bit_length() - 1))  # largest power of two <= rest
        segs.append(seg)
        rest -= seg
    if rest > 0:
        segs.append(max(minimum, _next_pow2(rest)))
    return tuple(segs + [0] * (3 - len(segs)))


@triton.jit
def _seg_scores(Q, C, q_row, c_rows, valid, h_ok, OFF: tl.constexpr, S: tl.constexpr, DK: tl.constexpr,
                IEEE: tl.constexpr):
    """Partial scores q[:, OFF:OFF+S] . c[rows, OFF:OFF+S]^T and the loaded cache segment."""
    d = OFF + tl.arange(0, S)
    q = tl.load(Q + q_row + d[None, :], mask=h_ok[:, None] & (d[None, :] < DK), other=0.0)
    c = tl.load(C + c_rows + d[None, :], mask=valid[:, None] & (d[None, :] < DK), other=0.0)
    if IEEE:
        sc = tl.dot(q, tl.trans(c), input_precision="ieee")
    else:
        sc = tl.dot(q, tl.trans(c))
    return sc, c


@triton.jit
def _seg_update(acc, p, c, alpha, OFF: tl.constexpr, S: tl.constexpr, DV: tl.constexpr, IEEE: tl.constexpr):
    """acc * alpha + p @ c[:, :DV] for one width segment (the value part of the same loaded rows)."""
    d = OFF + tl.arange(0, S)
    cv = tl.where(d[None, :] < DV, c, 0.0)
    if IEEE:
        return acc * alpha[:, None] + tl.dot(p.to(c.dtype), cv, input_precision="ieee")
    return acc * alpha[:, None] + tl.dot(p.to(c.dtype), cv)


@triton.jit
def _latent_partial(Q, C, O, L, s_qb, s_qh, s_cb, s_ct, s_ob, s_os, s_oh, s_lb, s_ls, n_keys, chunk, scale,
                    H: tl.constexpr, HP: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
                    S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr,
                    BT: tl.constexpr, IEEE: tl.constexpr, STAGES: tl.constexpr):
    """One (batch, chunk) program. The latent row width is split into up to three power-of-two segments
    S0 + S1 + S2 >= DK (Triton block shapes must be powers of two), so a 768-wide row is computed as
    512 + 256 instead of being padded to 1024; every segment keeps its own accumulator."""
    b = tl.program_id(0)
    s = tl.program_id(1)
    h = tl.arange(0, HP)
    h_ok = h < H
    q_row = b * s_qb + h[:, None] * s_qh  # element offsets of the query rows
    m = tl.full([HP], float("-inf"), tl.float32)
    l = tl.zeros([HP], tl.float32)
    acc0 = tl.zeros([HP, S0], tl.float32)
    acc1 = tl.zeros([HP, S1 if S1 > 0 else 16], tl.float32)
    acc2 = tl.zeros([HP, S2 if S2 > 0 else 16], tl.float32)
    start = s * chunk
    end = tl.minimum(start + chunk, n_keys)
    for t0 in tl.range(start, end, BT, num_stages=STAGES):
        t = t0 + tl.arange(0, BT)
        valid = t < end
        c_rows = b * s_cb + t[:, None] * s_ct  # element offsets of the cache rows
        sc, c0 = _seg_scores(Q, C, q_row, c_rows, valid, h_ok, 0, S0, DK, IEEE)
        if S1 > 0:
            sc1, c1 = _seg_scores(Q, C, q_row, c_rows, valid, h_ok, S0, S1, DK, IEEE)
            sc += sc1
        if S2 > 0:
            sc2, c2 = _seg_scores(Q, C, q_row, c_rows, valid, h_ok, S0 + S1, S2, DK, IEEE)
            sc += sc2
        sc = tl.where(valid[None, :], sc * scale, float("-inf"))
        m_new = tl.maximum(m, tl.max(sc, 1))
        p = tl.exp(sc - m_new[:, None])
        alpha = tl.exp(m - m_new)
        l = l * alpha + tl.sum(p, 1)
        acc0 = _seg_update(acc0, p, c0, alpha, 0, S0, DV, IEEE)
        if S1 > 0:
            acc1 = _seg_update(acc1, p, c1, alpha, S0, S1, DV, IEEE)
        if S2 > 0:
            acc2 = _seg_update(acc2, p, c2, alpha, S0 + S1, S2, DV, IEEE)
        m = m_new
    o_row = O + b * s_ob + s * s_os + h[:, None] * s_oh
    d0 = tl.arange(0, S0)
    tl.store(o_row + d0[None, :], acc0 / l[:, None], mask=h_ok[:, None] & (d0[None, :] < DV))
    if S1 > 0:
        d1 = S0 + tl.arange(0, S1)
        tl.store(o_row + d1[None, :], acc1 / l[:, None], mask=h_ok[:, None] & (d1[None, :] < DV))
    if S2 > 0:
        d2 = S0 + S1 + tl.arange(0, S2)
        tl.store(o_row + d2[None, :], acc2 / l[:, None], mask=h_ok[:, None] & (d2[None, :] < DV))
    tl.store(L + b * s_lb + s * s_ls + h, m + tl.log(l), mask=h_ok)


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


# (dk, dv, dtype) -> (width segments, chunk, rows per tile, warps, stages); filled by tuning. Narrow latents run
# fastest padded to one power of two, wide ones split into segments (768 = 512 + 256); tuning picks per shape.
LATENT_CFG = {}


def latent_attention(q, cache, n_keys, dv, scale, chunk=None, bt=None, warps=None, stages=None, segs=None):
    """q [B, H, Dq] (Dq <= cache width; extra cache columns are ignored), cache [B, T_alloc, Dc].

    Attends to cache rows [0, n_keys). Returns (out [B, H, dv] in q.dtype, lse [B, H] fp32)."""
    b, h, dk = q.shape
    w = max(dk, dv)
    d_segs = _segments(w, 1 if w <= 512 else 3)
    width = sum(d_segs)
    d_segs, d_chunk, d_bt, d_warps, d_stages = LATENT_CFG.get(
        (dk, dv, cache.dtype),
        (d_segs, 256, max(16, min(64, 1 << ((32768 // (width * cache.element_size())).bit_length() - 1))),
         4 if width <= 256 else 8, 2))
    segs = segs or d_segs
    chunk, bt = chunk or d_chunk, bt or d_bt
    warps, stages = warps or d_warps, stages or d_stages
    splits = max(1, math.ceil(n_keys / chunk))
    o = torch.empty(b, splits, h, dv, device=q.device, dtype=torch.float32)
    lse = torch.empty(b, splits, h, device=q.device, dtype=torch.float32)
    _latent_partial[(b, splits)](
        q, cache, o, lse, q.stride(0), q.stride(1), cache.stride(0), cache.stride(1), o.stride(0), o.stride(1),
        o.stride(2), lse.stride(0), lse.stride(1), n_keys, chunk, scale, H=h, HP=max(16, _next_pow2(h)), DK=dk,
        DV=dv, S0=segs[0], S1=segs[1], S2=segs[2], BT=bt, IEEE=q.dtype == torch.float32, STAGES=stages,
        num_warps=warps,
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
        ref, _ = latent_attention(q, c, n_keys, dv, 0.1, 256, 16, 4, 2, _segments(max(dk, dv), 1))
        best = None
        seg_options = sorted({_segments(max(dk, dv), n) for n in (1, 2, 3)})  # padded, 2 or 3 segments
        for segs, cfg in itertools.product(seg_options,
                                           itertools.product([128, 256, 512, 1024], [16, 32, 64], [4, 8], [2, 3, 4])):
            try:
                out, _ = latent_attention(q, c, n_keys, dv, 0.1, *cfg, segs)
                if (out.float() - ref.float()).abs().max() > 5e-2:
                    continue
                ms = _time(lambda: latent_attention(q, c, n_keys, dv, 0.1, *cfg, segs))
            except Exception:  # config does not fit (shared memory / registers)
                continue
            if best is None or ms < best[0]:
                best = (ms, segs, cfg)
        LATENT_CFG[(dk, dv, dtype)] = (best[1], *best[2])
        log(f"latent dk={dk} dv={dv}: {best[0]:.3f} ms ({c.numel() * c.element_size() / best[0] / 1e6:.0f} GB/s) "
            f"segments={best[1]} chunk/rows/warps/stages={best[2]}")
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
