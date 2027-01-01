#!/bin/bash
# Attribution inference: (A) fewshot_rgb @2088960, (B) rgbonly upscaled 2560x1440.
PY=/root/autodl-tmp/AIC_QWENVL/runtime35/bin/python
ROOT=/root/autodl-tmp/AIC_QWENVL
DATA=$ROOT/data/external/rgbdt_training_dataset/rgbdt_training_dataset
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[$(date)] === fewshot smoke 8 ==="
$PY "$ROOT/p0/src/run_local_qwen35.py" \
    --data-root "$DATA" \
    --output "$ROOT/output/smoke_up1440_8.jsonl" \
    --prompt-variant rgbonly --upscale-all-to 2560x1440 --max-pixels 3686400 \
    --limit 8 > "$ROOT/logs/smoke_up1440.log" 2>&1
echo "[$(date)] === up1440 smoke done rc=$? ==="
grep -h "DONE\|Error\|Traceback" "$ROOT/logs/smoke_up1440.log" | tail -3
