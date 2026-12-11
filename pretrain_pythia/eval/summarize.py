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

"""Tabulate word perplexity and Rel.(%) from eval_ppl.sh outputs.

Rel.(%) follows the paper: the per-dataset perplexity ratio to the baseline,
averaged over FineWeb-Edu, C4 and WikiText-103, times 100 (lower is better).

usage: python summarize.py <baseline_results_dir> [<results_dir> ...]
"""

import glob
import json
import os
import sys

TASKS = [
    ("fineweb_edu_valid", "FineWeb-Edu"),
    ("c4", "C4"),
    ("wikitext103", "WikiText-103"),
]


def word_perplexity(results_dir, task):
    """Word perplexity from the newest lm_eval results file of `task`."""
    files = glob.glob(
        os.path.join(results_dir, task, "**", "results_*.json"), recursive=True
    )
    if not files:
        raise FileNotFoundError(f"no lm_eval results for {task} under {results_dir}")
    with open(max(files, key=os.path.getmtime)) as f:
        results = json.load(f)["results"][task]
    return results["word_perplexity,none"]


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    runs = sys.argv[1:]
    ppl = {run: [word_perplexity(run, task) for task, _ in TASKS] for run in runs}
    baseline = ppl[runs[0]]

    name_width = max(len(os.path.basename(os.path.normpath(r))) for r in runs)
    header = f"{'model':<{name_width}}" + "".join(f"{label:>14}" for _, label in TASKS)
    print(header + f"{'Rel.(%)':>10}")
    for run in runs:
        rel = 100.0 * sum(p / b for p, b in zip(ppl[run], baseline)) / len(TASKS)
        name = os.path.basename(os.path.normpath(run))
        print(
            f"{name:<{name_width}}"
            + "".join(f"{p:>14.2f}" for p in ppl[run])
            + f"{rel:>10.2f}"
        )


if __name__ == "__main__":
    main()
