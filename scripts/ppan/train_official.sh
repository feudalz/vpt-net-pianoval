#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PPAN_REPO:-external/ppan}:${PYTHONPATH:-}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export PPAN_DATASET_NO_WORKERS="${PPAN_DATASET_NO_WORKERS:-12}"

DATASET_DIR="${DATASET_DIR:-data/ppan_pianoyt_processed_shift_minus2}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/ppan_pianoyt_shift_minus2_aug}"
BATCH_SIZE="${BATCH_SIZE:-96}"
EPOCHS="${EPOCHS:-10}"
LR="${LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.05}"
EVAL_EVERY="${EVAL_EVERY:-250}"
SAVE_EVERY="${SAVE_EVERY:-250}"

python -m ppan train \
  --dataset-dir "${DATASET_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --skip-start-end true \
  --model-architecture vit_s \
  --window-size 6 \
  --grayscale true \
  --spatial-jitter true \
  --color-jitter true \
  --rand-rotate true \
  --gaussian-noise true \
  --batch-size "${BATCH_SIZE}" \
  --learning-rate "${LR}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --no-epochs "${EPOCHS}" \
  --eval-every "${EVAL_EVERY}" \
  --save-every "${SAVE_EVERY}"
