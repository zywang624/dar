"""Table 6 summary from run_eval.sh outputs.

usage: python eval/summarize.py <name>=<out_dir> [<name>=<out_dir> ...]
  e.g. python eval/summarize.py MLA-512=work/eval/mla512 MLA-256=work/eval/uniform_r256 \
           DAR-opt=work/eval/dar_w256_r256

MMLU = acc of the `mmlu` group; GSM8K = exact match (strict-match, flexible-extract);
RULER = mean of the 12 subtasks' 8K score, in [0, 1].
"""

import glob
import json
import os
import sys

RULER = [
    "niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2",
    "niah_multikey_3", "niah_multiquery", "niah_multivalue", "ruler_vt", "ruler_cwe", "ruler_fwe",
    "ruler_qa_squad",
]


def results(out, task):
    files = sorted(glob.glob(os.path.join(out, task, "*", "results_*.json")))
    return json.load(open(files[-1]))["results"] if files else None


def fmt(x):
    return f"{x:.4f}" if x is not None else "   -  "


rows = [arg.split("=", 1) for arg in sys.argv[1:]]
if not rows:
    sys.exit(__doc__)
print(f"{'model':<16}{'MMLU':>8}{'GSM8K':>8}{'GSM8K-flex':>12}{'RULER@8K':>10}{'#ruler':>8}")
for name, out in rows:
    mmlu, gsm, ruler = results(out, "mmlu"), results(out, "gsm8k"), results(out, "ruler")
    m = mmlu["mmlu"]["acc,none"] if mmlu else None
    gs = gsm["gsm8k"]["exact_match,strict-match"] if gsm else None
    gf = gsm["gsm8k"]["exact_match,flexible-extract"] if gsm else None
    vals = [ruler[t]["8192,none"] for t in RULER if ruler and "8192,none" in ruler.get(t, {})]
    r = sum(vals) / len(vals) / 100 if vals else None
    print(f"{name:<16}{fmt(m):>8}{fmt(gs):>8}{fmt(gf):>12}{fmt(r):>10}{len(vals):>8}")
