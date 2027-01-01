#!/bin/bash
# Serial 5-fold LoRA training for Qwen3.5-27B RGB-only grounding.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/root/autodl-tmp/AIC_QWENVL/runtime35/bin/python
SRC=/root/autodl-tmp/AIC_QWENVL/p0/src/train_lora_qwen35.py
DATA=/root/autodl-tmp/AIC_QWENVL/data/external/rgbdt_training_dataset/rgbdt_training_dataset
OUT=/root/autodl-tmp/AIC_QWENVL/models/qwen35-27b-rgbonly-qkv-r8-cv5
CV=$DATA/queries/cv5_sequence_seed0.json
MAXPIX="${1:-1605632}"
for K in 0 1 2 3 4; do
    LOG=/root/autodl-tmp/AIC_QWENVL/logs/train_qwen35_cv5_fold${K}.log
    echo "[$(date)] === fold $K start (max_pixels=$MAXPIX) ===" >> "$LOG"
    $PY "$SRC" --data-root "$DATA" --output-root "$OUT" --fold "$K" \
        --cv-file "$CV" --max-pixels "$MAXPIX" >> "$LOG" 2>&1
    echo "[$(date)] === fold $K done rc=$? ===" >> "$LOG"
done
