#!/usr/bin/env bash
# Table 6 evaluation of one exported model: MMLU and GSM8K (5-shot, chat template,
# multi-turn few-shot) and RULER at 8K (12 subtasks; HotpotQA left out).
# lm_eval hf backend, bf16, max_length 8192, data parallel over the GPUs.
# Finished tasks are skipped, so the script can simply be re-run; the batch
# size is halved on CUDA OOM.
#
# usage: bash eval/run_eval.sh <model_dir> <out_dir>
#   env: TASKS ("mmlu gsm8k ruler"), NPROC (8), PORT (29613), BATCH_SIZE (8),
#        ATTN (flash_attention_2; eager without flash-attn, much slower and needs more
#        memory for RULER), LIMIT (examples per task, for quick smoke tests only)
set -uo pipefail
MODEL=${1:?model folder from export.py}
OUT=${2:?output folder}
HERE=$(cd "$(dirname "$0")" && pwd)
TASKS=${TASKS:-"mmlu gsm8k ruler"}
NPROC=${NPROC:-8}
PORT=${PORT:-29613}
BATCH_SIZE=${BATCH_SIZE:-8}
ATTN=${ATTN:-flash_attention_2}
RULER_TASKS=niah_single_1,niah_single_2,niah_single_3,niah_multikey_1,niah_multikey_2,niah_multikey_3,niah_multiquery,niah_multivalue,ruler_vt,ruler_cwe,ruler_fwe,ruler_qa_squad

export HF_ALLOW_CODE_EVAL=1 PYTHONUNBUFFERED=1
export RULER_SQUAD_JSON=${RULER_SQUAD_JSON:-$HERE/data/dev-v2.0.json}
mkdir -p "$OUT"
log() { echo "$(date '+%F %T') $MODEL $*" | tee -a "$OUT/status.txt"; }

if [[ " $TASKS " == *" ruler "* && ! -s $RULER_SQUAD_JSON ]]; then
  mkdir -p "$(dirname "$RULER_SQUAD_JSON")"
  curl -sL -m 300 -o "$RULER_SQUAD_JSON" https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json
fi

launch=(accelerate launch --num_processes "$NPROC" --main_process_port "$PORT")
[[ $NPROC -gt 1 ]] && launch+=(--multi_gpu)

run_task() {  # <name> <batch size> <lm_eval args...>
  local name=$1 bsz=$2; shift 2
  [[ " $TASKS " == *" $name "* ]] || return 0
  if ls "$OUT/$name"/*/results_*.json >/dev/null 2>&1; then log "$name done already, skip"; return 0; fi
  local entry=(-m lm_eval)
  [[ $name == ruler ]] && entry=("$HERE/lm_eval_ruler_entry.py")
  while true; do
    log "$name start (batch $bsz)"
    "${launch[@]}" "${entry[@]}" --model hf \
      --model_args "pretrained=$MODEL,trust_remote_code=True,dtype=bfloat16,max_length=8192,attn_implementation=$ATTN" \
      --output_path "$OUT/$name" --log_samples --batch_size "$bsz" ${LIMIT:+--limit "$LIMIT"} "$@" >> "$OUT/$name.log" 2>&1
    local rc=$?
    log "$name exit=$rc (batch $bsz)"
    [[ $rc == 0 ]] && return 0
    if grep -qiE "out of memory|OutOfMemoryError" "$OUT/$name.log" && [[ $bsz -gt 1 ]]; then
      bsz=$((bsz / 2)); continue
    fi
    return 1
  done
}

run_task mmlu "$BATCH_SIZE" --tasks mmlu --num_fewshot 5 --apply_chat_template --fewshot_as_multiturn
run_task gsm8k "$BATCH_SIZE" --tasks gsm8k --num_fewshot 5 --apply_chat_template --fewshot_as_multiturn
run_task ruler 1 --tasks "$RULER_TASKS" --metadata '{"max_seq_lengths":[8192]}'
log "done"
