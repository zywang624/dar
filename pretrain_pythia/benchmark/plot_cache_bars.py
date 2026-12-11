"""Figure: average KV-cache size per token per layer across context lengths (Pythia-70M, Table 4 models).

Cache sizes follow the paper's accounting (Table 4 "Avg. cache"): vanilla 2d; MLA
d_c + d_r; DAR-opt d_c^D + d_r + d_c^L * w / T. Vanilla is drawn as a reference line; each
DAR-opt bar is labelled with its size and its compression relative to MLA-480 (the
baseline with similar perplexity). One y-axis only.

    python plot_cache_bars.py --out cache.pdf
    python plot_cache_bars.py --models MLA-480 DAR-opt --out cache.pdf   # two bars per context
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

W, DR = 128, 32  # local window and rotary dim (all scales)
CONTEXTS = [2048, 8192, 32768, 131072]
# per scale: d, the three MLA latents (largest = baseline with similar perplexity) and DAR-opt (local, distant)
SCALES = {
    "70m": dict(d=512, mla=(480, 150, 120), dar=(480, 120)),
}
# Categorical slots 1-3 of the reference palette for the MLA baselines (one blue family, darker = larger);
# DAR-opt in red with a dark outline (a second cue besides color) and direct labels.
MLA_COLORS = ["#2b5c8a", "#6a9bc3", "#a9c6de"]
INK, MUTED, RED = "#0b0b0b", "#52514e", "#d1495b"


def set_scale(tag):
    """Point the module globals (D, BARS, CACHE, BASE, DIST) at one model scale."""
    global D, BARS, CACHE, BASE, DIST
    cfg = SCALES[tag]
    D = cfg["d"]
    loc, DIST = cfg["dar"]
    BARS = [(f"MLA-{c}", col, (lambda T, c=c: c + DR)) for c, col in zip(cfg["mla"], MLA_COLORS)]
    BARS.append(("DAR-opt", RED, lambda T: DIST + DR + loc * W / T))
    CACHE = {label: cache for label, _, cache in BARS}
    BASE = BARS[0][0]


set_scale("70m")


def pick(names):
    """The BARS entries named in `names` (all if None), in BARS order."""
    return [b for b in BARS if names is None or b[0] in names]


def bar_offsets(n):
    """Bar width and per-bar x offsets for n bars per context group."""
    width = min(0.2 * 4 / n, 0.3) if n < 4 else 0.2
    return width, [(k - (n - 1) / 2) * width for k in range(n)]


def ratio_curve(ax, layout, label="Compression ratio (×)"):
    """Compression of DAR-opt relative to the largest MLA against context length (x positions match the bars)."""
    ts = np.array([2048 * 2**k for k in range(7)])  # 2K .. 128K
    pos = np.log2(ts / 2048) / 2  # bar groups sit at 0, 1, 2, 3 for 2K, 8K, 32K, 128K
    ratio = CACHE[BASE](0) / np.array([CACHE["DAR-opt"](t) for t in ts])
    limit = CACHE[BASE](0) / (DIST + DR)
    red = RED
    if layout == "stack":
        ax.axhline(limit, color=red, ls=(0, (2, 2)), lw=0.8, alpha=0.7)
    ax.plot(pos, ratio, color=red, lw=1.6, marker="o", ms=3.2, mec="white", mew=0.6, zorder=3)
    for p_, r, t in zip(pos, ratio, ts):
        if t in CONTEXTS:
            ax.text(p_, r - 0.07, f"{r:.2f}×", ha="center", va="top", fontsize=6.5, color=INK)
    if layout == "stack":
        ax.text(3.45, limit + 0.03, f"limit {limit:.2f}×", ha="right", va="bottom", fontsize=6.5, color=red)
        ax.set_ylim(2.5, 3.6)
        ax.set_yticks([2.5, 3.0, 3.5])
        ax.set_ylabel(f"Compression\nvs. {BASE} (×)", fontsize=7)
        ax.yaxis.set_label_coords(-0.12, 0.5)
        ax.grid(axis="y", color="#e6e5e1", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", length=0)
    else:  # right axis in the curve's color
        ax.set_ylim(0.25, 3.8)  # maps 2.8-3.4x just above the tallest bars (512 of 800 on the left axis)
        ax.set_yticks([1, 2, 3])
        ax.set_ylabel(label, color=red, fontsize=8)
        ax.tick_params(axis="y", colors=red, labelsize=7)
        ax.spines["right"].set_color(red)
        ax.spines[["top"]].set_visible(False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--width", type=float, default=3.6, help="figure width in inches")
    p.add_argument("--vanilla", action="store_true", help="draw the vanilla cache (1024) as a reference line")
    p.add_argument("--ratio-label", default="Compression ratio (×)")
    p.add_argument("--layout", choices=["labels", "stack", "twin"], default="twin",
                   help="compression vs. the largest MLA as bar labels, a curve in a panel above, or a curve on a right axis")
    p.add_argument("--scale", choices=list(SCALES), default="70m")
    p.add_argument("--models", nargs="+", help="bars to draw (default: all four), e.g. MLA-480 DAR-opt")
    p.add_argument("--rename", nargs="+", default=[], metavar="OLD=NEW",
                   help="legend names, e.g. DAR-opt=DAR MLA-480=MLA")
    args = p.parse_args()
    set_scale(args.scale)
    top = CACHE[BASE](0)  # tallest bar (the largest MLA)

    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 7.5,
                         "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.labelcolor": INK})
    if args.layout == "stack":
        fig, (ax_r, ax) = plt.subplots(2, 1, figsize=(args.width, args.width * 0.95), dpi=300, sharex=True,
                                       gridspec_kw={"height_ratios": [1, 2.4], "hspace": 0.1})
        fig.subplots_adjust(left=0.17, right=0.97, top=0.97, bottom=0.11)
    else:
        fig, ax = plt.subplots(figsize=(args.width, args.width * 0.72), dpi=300)
    x = np.arange(len(CONTEXTS))
    bars_drawn = pick(args.models)
    width, offsets = bar_offsets(len(bars_drawn))

    if args.vanilla:
        ax.axhline(2 * D, color=MUTED, ls=(0, (4, 3)), lw=0.9, zorder=1)
        ax.text(len(CONTEXTS) - 0.55, 2 * D + 18, f"Vanilla ({2 * D})", ha="right", va="bottom", fontsize=7,
                color=MUTED)

    for k, (label, color, cache) in enumerate(bars_drawn):
        vals = np.array([cache(t) for t in CONTEXTS])
        hero = label == "DAR-opt"
        bars = ax.bar(x + offsets[k], vals, width * 0.92, color=color, label=dict(r.split("=", 1) for r in args.rename).get(label, label), zorder=2,
                      edgecolor=INK if hero else "white", linewidth=0.7 if hero else 0.5)
        if hero and args.layout == "labels":
            base = np.array([CACHE[BASE](t) for t in CONTEXTS])
            for b, v, r in zip(bars, vals, base / vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 14, f"{v:.0f}\n{r:.1f}×", ha="center", va="bottom",
                        fontsize=6.5, color=INK, linespacing=1.1)

    ax.set_xticks(x, [f"{t // 1024}K" for t in CONTEXTS])
    ax.set_xlabel("Context length")
    ax.set_ylabel("Avg. cache size")
    if args.layout == "stack":
        ax.yaxis.set_label_coords(-0.12, 0.5)
    if args.vanilla or args.layout != "twin":
        ax.set_ylim(0, 2 * D * 1.075)
        ax.set_yticks(np.linspace(0, 2 * D, 5))
    else:  # bars in the lower ~2/3, the compression curve above them
        ax.set_ylim(0, top / 0.64)  # bars in the lower ~2/3, the compression curve above them
        ax.set_yticks(np.linspace(0, top, 5))
    ax.set_xlim(-0.55, len(CONTEXTS) - 0.45)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color="#e6e5e1", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if args.layout == "twin":  # legend above the axes, out of the curve's way
        ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.01),
                  handlelength=1.0, handleheight=0.8, columnspacing=1.2, labelspacing=0.3, borderaxespad=0)
    else:
        ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(0.0, 0.93),
                  handlelength=1.0, handleheight=0.8, columnspacing=1.0, labelspacing=0.3)
    if args.layout == "labels":
        ax.text(0.015, 0.70, f"DAR-opt labels: size / compression vs. {BASE}", transform=ax.transAxes,
                fontsize=6.5, color=MUTED, va="top")
    else:
        ratio_curve(ax_r if args.layout == "stack" else ax.twinx(), args.layout, args.ratio_label)
    if args.layout != "stack":
        fig.tight_layout(pad=0.3)
    fig.savefig(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
