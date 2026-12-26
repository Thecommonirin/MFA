#!/usr/bin/env bash
set -euo pipefail

NUM_PROCESSES="${NUM_PROCESSES:-8}"
MODEL_NAME="${MODEL_NAME:-meta-llama/Llama-3.1-8B-Instruct}"
MODEL_FAMILY="${MODEL_FAMILY:-llama3}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-accelerate_configs/deepspeed_zero2.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/long_context/llama_3_8b}"

accelerate launch \
  --config_file="${ACCELERATE_CONFIG}" \
  --num_processes "${NUM_PROCESSES}" \
  finetune.py \
  --model_name_or_path="${MODEL_NAME}" \
  --dataset_name=long_context \
  --model_family="${MODEL_FAMILY}" \
  --learning_rate=2e-5 \
  --per_device_train_batch_size=4 \
  --gradient_accumulation_steps=1 \
  --output_dir="${OUTPUT_DIR}" \
  --logging_steps=1 \
  --num_train_epochs="${NUM_TRAIN_EPOCHS:-3}" \
  --gradient_checkpointing \
  --report_to=none \
  --torch_dtype=bfloat16 \
  --bf16=True \
  --bf16_full_eval=True \
  --save_strategy=no \
  --sft_type=sft \
  --use_warmup=True
