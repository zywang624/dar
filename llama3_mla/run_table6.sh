#!/usr/bin/env bash
# Reproduce Table 6 end to end on one 8-GPU node:
#   MLA-512  = the converted MLA model itself (teacher; no training)
#   MLA-256  = rank-256 latent for every key       (window 0)
#   MLA-272  = rank-272 latent for every key       (window 0, matched cache at 8K)
#   DAR-opt      = rank 512 within 256 tokens, 256 beyond (window 256)
# The three students go through the same init, data, objective and global batch.
#
# usage: bash run_table6.sh <work_dir> [variant ...]
#   variants: mla512 uniform_r256 uniform_r272 dar_w256_r256 (default: all)
#   env: BASE (fxmeng/TransMLA-llama3-8b-32k), plus NPROC / BATCH_SIZE / GLOBAL_BATCH
#        for train_distill.sh and TASKS for eval/run_eval.sh
# Each stage is skipped when its output already exists, so the script can be re-run.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${1:?work folder}
shift
BASE=${BASE:-fxmeng/TransMLA-llama3-8b-32k}
VARIANTS=("$@")
[ ${#VARIANTS[@]} -eq 0 ] && VARIANTS=(mla512 uniform_r256 uniform_r272 dar_w256_r256)
mkdir -p "$WORK"

spec() {  # variant -> "rank window"
  case $1 in
    uniform_r256) echo "256 0" ;;
    uniform_r272) echo "272 0" ;;
    dar_w256_r256) echo "256 256" ;;
    *) echo "unknown variant $1" >&2; return 1 ;;
  esac
}

last_ckpt() { ls -d "$1"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1; }

DATA=$WORK/data/perfectblend-8192
for v in "${VARIANTS[@]}"; do
  if [ "$v" = mla512 ]; then
    [ -f "$WORK/mla512/hf/config.json" ] || python "$HERE/export.py" --ckpt "$BASE" --out "$WORK/mla512/hf"
  else
    read -r rank window < <(spec "$v")
    D=$WORK/$v
    [ -f "$D/student/config.json" ] || python "$HERE/init_student.py" --base "$BASE" --out "$D/student" \
      --rank "$rank" --window "$window"
    [ -d "$DATA/train" ] || bash "$HERE/prepare_data.sh" "$D/student" "$DATA"
    if [ ! -f "$D/train/.done" ]; then
      bash "$HERE/train_distill.sh" "$D/student" "$DATA/train" "$D/train"
      touch "$D/train/.done"
    fi
    [ -f "$D/hf/config.json" ] || python "$HERE/export.py" --ckpt "$(last_ckpt "$D/train")" --out "$D/hf"
  fi
  bash "$HERE/eval/run_eval.sh" "$WORK/$v/hf" "$WORK/$v/eval"
done

args=()
for v in "${VARIANTS[@]}"; do args+=("$v=$WORK/$v/eval"); done
python "$HERE/eval/summarize.py" "${args[@]}" | tee "$WORK/table5.txt"
