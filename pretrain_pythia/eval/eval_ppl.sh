#!/usr/bin/env bash
# Word perplexity of a converted HF model on FineWeb-Edu, C4 and WikiText-103
# (Sec. 3 and Appendix B of the paper), with lm-evaluation-harness. Documents
# longer than 2,048 tokens are scored with rolling windows.
#
# usage: bash eval_ppl.sh <hf_model_dir> [output_dir]
#   output_dir defaults to results/<basename of hf_model_dir> next to this script
# env:
#   NUM_GPUS  data-parallel processes (default: all visible GPUs)
#   PORT      accelerate main process port (default: 29500)
#   LIMIT     only score the first LIMIT documents of each task (for testing)
set -euo pipefail

if [[ $# -lt 1 ]]; then
  sed -n '2,12p' "$0"
  exit 1
fi

MODEL=$(realpath "$1")
HERE=$(dirname "$(realpath "$0")")
if [[ $# -ge 2 ]]; then
  OUT=$(realpath -m "$2")
else
  OUT="$HERE/results/$(basename "$MODEL")"
fi
cd "$HERE"

if [[ ! -f tasks/fineweb_edu_valid/fineweb_edu_valid.jsonl ]]; then
  echo "missing tasks/fineweb_edu_valid/fineweb_edu_valid.jsonl (see ../README.md)" >&2
  exit 1
fi

NUM_GPUS=${NUM_GPUS:-$(python -c "import torch; print(torch.cuda.device_count())")}
PORT=${PORT:-29500}
LAUNCH=(accelerate launch --num_processes "$NUM_GPUS" --main_process_port "$PORT")
if [[ "$NUM_GPUS" -gt 1 ]]; then
  LAUNCH+=(--multi_gpu)
fi

mkdir -p "$OUT"
for spec in "fineweb_edu_valid 16" "c4 8" "wikitext103 16"; do
  read -r task batch_size <<< "$spec"
  echo "[$(date '+%F %T')] $task -> $OUT/$task"
  "${LAUNCH[@]}" -m lm_eval --model hf \
    --model_args "pretrained=$MODEL,trust_remote_code=True,max_length=2048,attn_implementation=eager,dtype=float16" \
    --tasks "$task" --include_path tasks --batch_size "$batch_size" \
    --output_path "$OUT/$task" ${LIMIT:+--limit "$LIMIT"}
done
echo "[$(date '+%F %T')] done; summarize with: python summarize.py <vanilla_results> $OUT"
