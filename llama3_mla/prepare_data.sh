#!/usr/bin/env bash
# Tokenize Open-PerfectBlend once (llama3 chat template, max_length 8192) into an
# ms-swift cached dataset. CPU only. All students share the tokenizer, so one
# cache serves DAR-opt and every MLA baseline (same data, same order).
#
# usage: bash prepare_data.sh <student_or_base_model_dir> <out_dir>
#   env: MAX_LENGTH (8192), DATASET (mlabonne/open-perfectblend), NUM_PROC (8)
set -euo pipefail
MODEL=${1:?model folder (for the tokenizer)}
OUT=${2:?output folder}
MAX_LENGTH=${MAX_LENGTH:-8192}
DATASET=${DATASET:-mlabonne/open-perfectblend}
NUM_PROC=${NUM_PROC:-8}

CUDA_VISIBLE_DEVICES= swift export \
  --model "$MODEL" \
  --template llama3 \
  --use_hf true \
  --dataset "$DATASET" \
  --to_cached_dataset true \
  --max_length "$MAX_LENGTH" \
  --dataset_num_proc "$NUM_PROC" \
  --output_dir "$OUT" \
  --exist_ok true

[ -d "$OUT/train" ] || { echo "export finished but $OUT/train is missing" >&2; exit 1; }
printf 'dataset=%s\nmax_length=%s\ntemplate=llama3\ntokenizer=%s\n' "$DATASET" "$MAX_LENGTH" "$MODEL" > "$OUT/cache_info.txt"
echo "cached dataset: $OUT/train"
