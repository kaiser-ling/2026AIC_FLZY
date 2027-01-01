#!/bin/bash
# Self-distillation round-2: from base Qwen3.5-27B, pseudo-labels = finals e+A+B fused output
# (st/lf pair IoU>=0.5, A/B rows x2) + initial-round lf/lr consensus; 808 official GT enters
# training via 5-fold CV fold0 (646 train / 162 val). No human-annotated finals boxes used.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /root/autodl-tmp/AIC_QWENVL
OUT=models/qwen35-27b-sd-r2-all-r16
LOG=logs/train_sd_r2_all_r16.log
mkdir -p "$OUT"
echo "[$(date)] waiting for ab4" >> "$LOG"
while ! grep -q "ab4 all done" logs/ab4.log 2>/dev/null; do sleep 120; done
echo "[$(date)] === sd r2 start ===" >> "$LOG"
runtime35/bin/python p0/src/train_lora_qwen35.py \
  --data-root data/external/rgbdt_training_dataset/rgbdt_training_dataset --cv-file data/selfdistill/cv5_808.json --fold 0 --n-folds 5 \
  --train-files /root/autodl-tmp/AIC_QWENVL/data/selfdistill/r2_eab.json \
  --output-root "$OUT" \
  --lora-scope all_linear --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
  --learning-rate 1e-4 --warmup-steps 20 --epochs 2 --examples-per-epoch 0 --grad-accum 8 \
  --pack-prob 1.0 --crop-prob 0.3 --sample-mode images \
  --max-pixels 2088960 --eval-max-pixels 2088960 \
  --save-every 225 --eval-every 450 --eval-limit 0 >> "$LOG" 2>&1
echo "[$(date)] === sd r2 done rc=$? ===" >> "$LOG"
