#!/usr/bin/env bash
# Hidden-state distillation of a student built by init_student.py (DAR-opt or an MLA baseline).
#
# Teacher = the same weights with DAR switched off (= the original MLA model);
# loss = masked L2 between the teacher's and the student's last hidden states
# on supervised (assistant) tokens. Only the distant-latent projections
# (*_lt*) are trained; everything else, including the RoPE key, stays frozen.
# Every variant uses this script unchanged, so data, objective, optimizer and
# the global batch are identical across Table 6 rows.
#
# usage: bash train_distill.sh <student_dir> <cached_dataset_train_dir> <output_dir> [extra swift args]
#   env: NPROC (GPUs, 8), BATCH_SIZE (per GPU, 2), GLOBAL_BATCH (256 packed 8K sequences),
#        LR (1e-4), MAX_LENGTH (8192)
set -euo pipefail
STUDENT=${1:?student folder from init_student.py}
DATA=${2:?cached dataset train folder from prepare_data.sh}
OUT=${3:?output folder}
shift 3
NPROC=${NPROC:-8}
BATCH_SIZE=${BATCH_SIZE:-2}
GLOBAL_BATCH=${GLOBAL_BATCH:-256}
LR=${LR:-1e-4}
MAX_LENGTH=${MAX_LENGTH:-8192}

if (( GLOBAL_BATCH % (BATCH_SIZE * NPROC) != 0 )); then
  echo "GLOBAL_BATCH=$GLOBAL_BATCH is not divisible by BATCH_SIZE*NPROC=$((BATCH_SIZE * NPROC))" >&2
  exit 1
fi
GRAD_ACCUM=$(( GLOBAL_BATCH / (BATCH_SIZE * NPROC) ))

python - "$STUDENT" <<'EOF'
import json, sys
c = json.load(open(f"{sys.argv[1]}/config.json"))
assert c.get("kv_lora_rank_lt"), "student has no distant latent; run init_student.py first"
cls = c.get("auto_map", {}).get("AutoModelForCausalLM", "")
assert cls.endswith("LlamaMLADistillForCausalLM"), f"auto_map points at {cls!r}, not the distillation wrapper"
print(f"student: ranks {c['kv_lora_rank']}/{c['kv_lora_rank_lt']}, window {c['dar_st_window_size']}")
EOF
echo "GPUs $NPROC x batch $BATCH_SIZE x accum $GRAD_ACCUM = $GLOBAL_BATCH sequences of $MAX_LENGTH tokens per step"

export NPROC_PER_NODE=$NPROC
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
mkdir -p "$OUT"

# No --loss_type: ms-swift must use the loss returned by the model (the distillation loss).
# No --model_type: that would select the DeepSeek-V3 MoE loader for model_type "deepseek_v3".
swift sft \
  --model "$STUDENT" \
  --cached_dataset "$DATA" \
  --template llama3 \
  --use_hf true \
  --tuner_type full \
  --freeze_parameters_ratio 1.0 \
  --trainable_parameters_regex '.*_lt.*' \
  --torch_dtype bfloat16 \
  --attn_impl flash_attn \
  --num_train_epochs 1 \
  --per_device_train_batch_size "$BATCH_SIZE" \
  --per_device_eval_batch_size "$BATCH_SIZE" \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  --learning_rate "$LR" \
  --lr_scheduler_type linear \
  --warmup_ratio 0.03 \
  --adam_beta1 0.9 \
  --adam_beta2 0.95 \
  --max_grad_norm 1.0 \
  --max_length "$MAX_LENGTH" \
  --packing true \
  --packing_length "$MAX_LENGTH" \
  --packing_num_proc 8 \
  --gradient_checkpointing true \
  --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
  --ddp_find_unused_parameters true \
  --logging_steps 10 \
  --save_steps 100 \
  --save_total_limit 3 \
  --dataloader_num_workers 4 \
  --dataset_num_proc 8 \
  --output_dir "$OUT" \
  --add_version false \
  "$@" 2>&1 | tee -a "$OUT/train.log"
