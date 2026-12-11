"""Plot d90 / d_head against token distance (Figure 1).

    # one curve per layer (all layers, or a subset)
    python plot_effective_dim.py results/pythia-2.8b-deduped.fineweb.json --title Pythia-2.8B --out fig1.pdf
    python plot_effective_dim.py results/pythia-2.8b-deduped.fineweb.json --layers 3 7 11 15 19 23 27 31 --mean --no-title --legend-size 9 --out fig1.pdf
    # mean over all layers with a band (min-max or interquartile), plus optional highlighted layers
    python plot_effective_dim.py results/pythia-2.8b-deduped.fineweb.json --band iqr --layers 0 15 31 --out fig1.pdf
    # highlight early layers (dashed, own colors) on top of any of the above
    python plot_effective_dim.py results/pythia-2.8b-deduped.fineweb.json --layers 3 7 11 15 19 23 27 31 --mean --highlight 0 1 --out fig1.pdf
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("result", help="JSON written by effective_dim.py")
    p.add_argument("--out", required=True, help=".pdf / .png")
    p.add_argument("--title", default=None, help="default: the model name")
    p.add_argument("--no-title", action="store_true")
    p.add_argument("--legend-size", type=float, default=None, help="legend font size (default: by #entries)")
    p.add_argument("--layers", type=int, nargs="+", help="layers to draw (default: all)")
    p.add_argument("--band", choices=["minmax", "iqr"], help="draw the mean over all layers with a band")
    p.add_argument("--mean", action="store_true", help="also draw the mean over all layers (no band)")
    p.add_argument("--highlight", type=int, nargs="+", default=[],
                   help="layers drawn with their own color and a dashed line on top (e.g. 0 1)")
    p.add_argument("--figsize", type=float, nargs=2, default=(5.2, 3.5))
    p.add_argument("--font-size", type=float, default=None, help="base font size for labels and ticks (poster)")
    p.add_argument("--legend-outside", action="store_true", help="one-column legend to the right of the axes")
    p.add_argument("--lw", type=float, default=1.2, help="line width of the per-layer curves")
    p.add_argument("--dpi", type=float, default=None, help="PNG resolution (default: 200)")
    p.add_argument("--xticks", type=float, nargs="+", help="x tick positions (default: matplotlib)")
    args = p.parse_args()

    r = json.load(open(args.result))
    x = np.array(r["bin_centers"])
    curves = np.array(r["d90_over_dhead"])  # [layers, bins]
    n = len(curves)
    layers = args.layers if args.layers is not None else (list(range(n)) if not args.band else [])
    cmap = plt.get_cmap("viridis")
    if args.font_size:
        fs = args.font_size
        plt.rcParams.update({"font.size": fs, "axes.labelsize": fs * 1.1, "xtick.labelsize": fs,
                             "ytick.labelsize": fs})
    fig, ax = plt.subplots(figsize=tuple(args.figsize), dpi=200)

    if args.band:
        lo, hi = (curves.min(0), curves.max(0)) if args.band == "minmax" else np.percentile(curves, [25, 75], axis=0)
        label = "range over layers" if args.band == "minmax" else "interquartile range over layers"
        ax.fill_between(x, lo, hi, color="0.75", alpha=0.45, lw=0, label=label)
        ax.plot(x, curves.mean(0), color="black", lw=2.0, label=f"mean over {n} layers")
    if args.mean and not args.band:
        ax.plot(x, curves.mean(0), color="black", lw=args.lw + 0.8, label=f"mean ({n} layers)", zorder=3)
    for layer in layers:
        ax.plot(x, curves[layer], color=cmap(layer / max(n - 1, 1)), lw=args.lw if not args.band else 1.0,
                label=f"L{layer}")

    hl_colors = ["#d1495b", "#edae49", "#00798c", "#66a182"]
    for k, layer in enumerate(args.highlight):
        ax.plot(x, curves[layer], color=hl_colors[k % len(hl_colors)], lw=1.6, ls=(0, (4, 1.5)),
                label=f"L{layer}", zorder=4)
    ax.set_xlabel("Distance")
    if args.xticks:
        ax.set_xticks(args.xticks)
    ax.set_ylabel(r"$d_{90}/d_{head}$")
    ax.set_ylim(0, 1)
    if not args.no_title:
        ax.set_title(args.title or r["model"].split("/")[-1], loc="left")
    ax.grid(alpha=0.2, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    n_items = len(layers) + len(args.highlight) + (2 if args.band else 0) + (1 if args.mean and not args.band else 0)
    size = args.legend_size or (6 if n_items > 12 else 7)
    if args.legend_outside:
        ax.legend(ncol=1, fontsize=size, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5),
                  handlelength=1.4, labelspacing=0.35, borderaxespad=0)
    else:
        ax.legend(ncol=3 if n_items > 12 else (2 if n_items > 6 else 1), fontsize=size,
                  frameon=False, loc="upper right", handlelength=1.4, columnspacing=0.8, labelspacing=0.3)
    fig.tight_layout()
    fig.savefig(args.out, dpi=args.dpi)
    print("saved", args.out)


if __name__ == "__main__":
    main()
