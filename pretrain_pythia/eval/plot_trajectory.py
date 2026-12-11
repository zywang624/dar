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

"""Figure 5: Rel.(%) to Vanilla across pretraining steps at Pythia-70M.

Rel.(%) at step s compares each model with the Vanilla checkpoint of the same
step. It reads eval_ppl.sh results from results/pythia-70m-<experiment>-step<s>
(the final step 19073 from results/pythia-70m-<experiment>); see ../README.md.

usage: python plot_trajectory.py --out fig5.pdf
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from summarize import TASKS, word_perplexity  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = [512, 1000, 2000, 4000, 8000, 10000, 14000, 19073]
D = 512
RUNS = [("uniform_d256", "Uniform", 256), ("uniform_d128", "Uniform", 128), ("uniform_d64", "Uniform", 64),
        ("dar_d256_w128", "DAR", 256), ("dar_d128_w128", "DAR", 128), ("dar_d64_w128", "DAR", 64)]
COLOR = {"DAR": "#1F77B4", "Uniform": "#D62728"}
# line style and marker by compression ratio d / d_down
RATIO_STYLE = {2: ("-", "^"), 4: ("--", "*"), 8: (":", "D")}


def results_dir(exp, step):
    name = f"pythia-70m-{exp}" + ("" if step == STEPS[-1] else f"-step{step}")
    return os.path.join(HERE, "results", name)


def rel_curve(exp):
    curve = []
    for step in STEPS:
        ppl = [word_perplexity(results_dir(exp, step), t) for t, _ in TASKS]
        base = [word_perplexity(results_dir("vanilla", step), t) for t, _ in TASKS]
        curve.append(100.0 * sum(p / b for p, b in zip(ppl, base)) / len(TASKS))
    return curve


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    args = p.parse_args()

    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman"],
                         "mathtext.fontset": "cm", "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 9,
                         "xtick.labelsize": 9, "ytick.labelsize": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for exp, kind, d_down in RUNS:
        ls, mk = RATIO_STYLE[D // d_down]
        ax.plot(STEPS, rel_curve(exp), color=COLOR[kind], linestyle=ls, marker=mk, markersize=6,
                linewidth=1.5, zorder=5 if kind == "DAR" else 2, label=rf"{kind}, $d_{{\rm down}}={d_down}$")
    ax.axhline(100, color="#A855F7", linewidth=1.0, alpha=0.8, zorder=0, label="Vanilla")
    ax.set_xscale("log")
    ax.set_xticks(STEPS)
    ax.set_xticklabels([f"{s // 1000}k" if s >= 1000 else str(s) for s in STEPS])
    ax.minorticks_off()
    ax.set_xlabel("Training step (log scale)")
    ax.set_ylabel("Rel. (%)")
    ax.grid(True, which="major", linestyle="-", alpha=0.2)
    handles, labels = ax.get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda i: (labels[i] != "Vanilla", labels[i].startswith("DAR"), i))
    ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper right", frameon=True,
              framealpha=0.95)
    ax.set_ylim(97, 145)
    fig.tight_layout()
    fig.savefig(args.out, bbox_inches="tight")
    print("saved", args.out)


if __name__ == "__main__":
    main()
