#!/usr/bin/env bash
set -euo pipefail
# Explicitly launching this script WILL TRAIN and consume GPU rental time.
# Downloads and prepare must have completed according to README.
: "${SWANLAB_API_KEY:?Set SWANLAB_API_KEY; never commit it}"
ROOT="${CLOUD_ROOT:-/root/autodl-tmp/deepresearch-work}"
MODEL="$ROOT/models/qwen"
DATA="$ROOT/data/prepared"
CONFIG="${TRAIN_CONFIG:-configs/cloud/default.json}"
python -m cloud_research train sft --model "$MODEL" --data "$DATA" --config "$CONFIG" --output "$ROOT/outputs/sft"
python -m cloud_research train grpo --model "$MODEL" --data "$DATA" --config "$CONFIG" \
  --sft-adapter "$ROOT/outputs/sft/final" --output "$ROOT/outputs/grpo"
python -m cloud_research evaluate --name base --model "$MODEL" --data "$DATA" --output "$ROOT/outputs/eval-base"
python -m cloud_research evaluate --name sft --model "$MODEL" --data "$DATA" \
  --adapter "$ROOT/outputs/sft/final" --output "$ROOT/outputs/eval-sft"
python -m cloud_research evaluate --name grpo --model "$MODEL" --data "$DATA" \
  --adapter "$ROOT/outputs/grpo/final" --output "$ROOT/outputs/eval-grpo"
