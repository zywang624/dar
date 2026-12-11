"""Figure: decoding latency per token (bars) and the speed-up of DAR-opt over the largest MLA (curve, right axis).

Companion of plot_cache_bars.py (same models, contexts, palette and size).

    python plot_latency_bars.py results/speed_70m_triton_a100_40g.json --batch 32 --out latency.pdf
    python plot_latency_bars.py results/speed_70m_triton_a100_40g.json --models MLA-480 DAR-opt --out latency.pdf
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import plot_cache_bars as pcb  # noqa: E402
from plot_cache_bars import CONTEXTS, INK, MUTED, RED, bar_offsets, pick  # noqa: E402

# checkpoint names in the benchmark JSON, per scale
CKPTS = {
    "70m": {"MLA-480": "pythia-70m-uniform_mla_480", "MLA-150": "pythia-70m-uniform_mla_150_seed1235",
            "MLA-120": "pythia-70m-uniform_mla_120", "DAR-opt": "pythia-70m-dar_opt_480_120"},
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("result")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--out", required=True)
    p.add_argument("--width", type=float, default=3.6)
    p.add_argument("--speedup-label", default="Speed-up (×)")
    p.add_argument("--models", nargs="+", help="bars to draw (default: all four), e.g. MLA-480 DAR-opt")
    p.add_argument("--rename", nargs="+", default=[], metavar="OLD=NEW",
                   help="legend names, e.g. DAR-opt=DAR MLA-480=MLA")
    p.add_argument("--scale", choices=list(CKPTS), default="70m")
    args = p.parse_args()
    pcb.set_scale(args.scale)
    CKPT, base = CKPTS[args.scale], pcb.BASE

    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 7.5,
                         "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.labelcolor": INK})
    rows = [r for r in json.load(open(args.result)) if r["batch"] == args.batch and not r.get("oom")]
    lat = {label: {r["context"]: r["ms_per_step"] for r in rows if r["model"] == CKPT[label]} for label in CKPT}
    bars_drawn = pick(args.models)

    fig, ax = plt.subplots(figsize=(args.width, args.width * 0.72), dpi=300)
    x = np.arange(len(CONTEXTS))
    width, offsets = bar_offsets(len(bars_drawn))
    top = max(v for label, _, _ in bars_drawn for v in lat[label].values())
    for k, (label, color, _) in enumerate(bars_drawn):
        hero = label == "DAR-opt"
        vals = [lat[label].get(t, 0.0) for t in CONTEXTS]  # missing = out of memory at this batch / context
        ax.bar(x + offsets[k], vals, width * 0.92, color=color, label=dict(r.split("=", 1) for r in args.rename).get(label, label),
               zorder=2, edgecolor=INK if hero else "white", linewidth=0.7 if hero else 0.5)
        for xi, t in zip(x, CONTEXTS):
            if t not in lat[label]:
                ax.text(xi + offsets[k], top * 0.02, "OOM", ha="center", va="bottom", fontsize=6, color=MUTED,
                        rotation=90)
    ax.set_xticks(x, [f"{t // 1024}K" for t in CONTEXTS])
    ax.set_xlabel("Context length")
    ax.set_ylabel("Decoding latency (ms / token)")
    ax.set_ylim(0, top / 0.66)  # bars in the lower ~2/3, the speed-up curve above them
    ax.set_xlim(-0.55, len(CONTEXTS) - 0.45)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color="#e6e5e1", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.01),
              handlelength=1.0, handleheight=0.8, columnspacing=1.2, labelspacing=0.3, borderaxespad=0)

    # speed-up of DAR-opt over the largest MLA at every measured context (positions match the bar groups)
    ts = sorted(set(lat[base]) & set(lat["DAR-opt"]))
    pos = np.log2(np.array(ts) / CONTEXTS[0]) / 2
    speed = np.array([lat[base][t] / lat["DAR-opt"][t] for t in ts])
    red = RED
    ax2 = ax.twinx()
    ax2.axhline(1.0, color=red, ls=(0, (2, 2)), lw=0.7, alpha=0.5)
    ax2.plot(pos, speed, color=red, lw=1.6, marker="o", ms=3.2, mec="white", mew=0.6, zorder=3)
    for p_, s, t in zip(pos, speed, ts):
        if t in CONTEXTS:
            ax2.text(p_, s + 0.06, f"{s:.2f}×", ha="center", va="bottom", fontsize=6.5, color=INK)
    ymax = max(2.25, float(speed.max()) * 1.15)  # 2.25 keeps the 70M figure unchanged
    ax2.set_ylim(0, ymax)
    step = 0.5 if ymax <= 2.5 else 1.0
    ax2.set_yticks(np.arange(0, ymax, step))
    ax2.set_ylabel(args.speedup_label, color=red, fontsize=8)
    ax2.tick_params(axis="y", colors=red, labelsize=7)
    ax2.spines["right"].set_color(red)
    ax2.spines[["top"]].set_visible(False)

    fig.tight_layout(pad=0.3)
    fig.savefig(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
