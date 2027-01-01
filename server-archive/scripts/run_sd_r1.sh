#!/bin/bash
# Self-distillation round-1: Qwen3.5-27B RGB-only LoRA on model-generated pseudo-labels
# (finals+initial lf/lr IoU>=0.7 consensus, 13641 queries / 3261 images). 808 official
# annotations are held out entirely for validation. No human-annotated finals boxes used.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /root/autodl-tmp/AIC_QWENVL
OUT=models/qwen35-27b-sd-r1-all-r16
LOG=logs/train_sd_r1_all_r16.log
mkdir -p "$OUT"
echo "[$(date)] === sd r1 start ===" >> "$LOG"
runtime35/bin/python p0/src/train_lora_qwen35.py \
  --data-root data/external/rgbdt_training_dataset/rgbdt_training_dataset --holdout-all \
  --train-files /root/autodl-tmp/AIC_QWENVL/data/selfdistill/r1_iou70.json \
  --output-root "$OUT" \
  --lora-scope all_linear --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
  --learning-rate 1e-4 --warmup-steps 20 --epochs 2 --examples-per-epoch 0 --grad-accum 8 \
  --pack-prob 1.0 --crop-prob 0.3 --sample-mode images \
  --max-pixels 2088960 --eval-max-pixels 2088960 \
  --save-every 204 --eval-every 408 --eval-limit 0 >> "$LOG" 2>&1
echo "[$(date)] === sd r1 done rc=$? ===" >> "$LOG"
