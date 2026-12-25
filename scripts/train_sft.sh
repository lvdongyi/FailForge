#!/usr/bin/env bash
set -euo pipefail

# Full-parameter SFT training script for FailForge student models (Qwen3.5-4B / 9B)
# Requires ms-swift: https://github.com/modelscope/ms-swift

MODEL="${MODEL:-Qwen/Qwen3.5-4B}"
DATA_RFT="${DATA_RFT:?Please set DATA_RFT to your RFT JSONL dataset path}"
DATA_RECOVERED="${DATA_RECOVERED:?Please set DATA_RECOVERED to your skill-stripped recovered JSONL path}"
OUTPUT_DIR="${OUTPUT_DIR:-./checkpoints/failforge-sft}"

NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"

NPROC_PER_NODE="${NPROC_PER_NODE}" \
swift sft \
  --model "${MODEL}" \
  --dataset "${DATA_RFT}" "${DATA_RECOVERED}" \
  --train_type full \
  --torch_dtype bfloat16 \
  --num_train_epochs 5 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps "${GRAD_ACCUM}" \
  --learning_rate 1e-5 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --max_length 131072 \
  --save_strategy epoch \
  --logging_steps 5 \
  --output_dir "${OUTPUT_DIR}"
