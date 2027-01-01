#!/bin/bash
# Full 808 runs: fewshot_rgb @2088960, then rgbonly @2560x1440/3686400.
PY=/root/autodl-tmp/AIC_QWENVL/runtime35/bin/python
ROOT=/root/autodl-tmp/AIC_QWENVL
DATA=$ROOT/data/external/rgbdt_training_dataset/rgbdt_training_dataset
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[$(date)] === fewshot 808 @2088960 ==="
$PY "$ROOT/p0/src/run_local_qwen35.py" \
    --data-root "$DATA" \
    --output "$ROOT/output/local_qwen35_27b_808_fewshot.jsonl" \
    --prompt-variant fewshot_rgb \
    --exemplar-queries "$DATA/queries/queries.json" \
    > "$ROOT/logs/infer_local_808_fewshot.log" 2>&1
echo "[$(date)] === fewshot done rc=$? ==="

echo "[$(date)] === rgbonly 808 @2560x1440 ==="
$PY "$ROOT/p0/src/run_local_qwen35.py" \
    --data-root "$DATA" \
    --output "$ROOT/output/local_qwen35_27b_808_rgbonly_up1440.jsonl" \
    --prompt-variant rgbonly \
    --upscale-all-to 2560x1440 --max-pixels 3686400 \
    > "$ROOT/logs/infer_local_808_up1440.log" 2>&1
echo "[$(date)] === up1440 done rc=$? ==="
