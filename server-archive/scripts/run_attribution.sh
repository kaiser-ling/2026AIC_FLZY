#!/bin/bash
# Attribution experiment: base @1605632 + per-fold step90 LoRA eval @1605632.
PY=/root/autodl-tmp/AIC_QWENVL/runtime35/bin/python
ROOT=/root/autodl-tmp/AIC_QWENVL
DATA=$ROOT/data/external/rgbdt_training_dataset/rgbdt_training_dataset
OUT=$ROOT/models/qwen35-27b-rgbonly-qkv-r8-cv5
CV=$DATA/queries/cv5_sequence_seed0.json
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[$(date)] === base 808 @1605632 ==="
$PY "$ROOT/p0/src/run_local_qwen35.py" \
    --data-root "$DATA" \
    --output "$ROOT/output/local_qwen35_27b_808_rgbonly_mp1605632.jsonl" \
    --max-pixels 1605632 \
    > "$ROOT/logs/infer_base_mp1605632.log" 2>&1
echo "[$(date)] === base done rc=$? ==="

for K in 0 1 2 3 4; do
    echo "[$(date)] === fold $K step90 eval @1605632 ==="
    $PY "$ROOT/p0/src/train_lora_qwen35.py" \
        --data-root "$DATA" --output-root "$OUT" --fold "$K" \
        --cv-file "$CV" --eval-only \
        --adapter "$OUT/fold$K/checkpoint-90" \
        --eval-max-pixels 1605632 \
        > "$ROOT/logs/eval_lora_mp1605632_fold$K.log" 2>&1
    echo "[$(date)] === fold $K eval done rc=$? ==="
done
