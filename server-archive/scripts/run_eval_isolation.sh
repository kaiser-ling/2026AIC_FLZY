#!/bin/bash
set -e
cd /root/autodl-tmp/AIC_QWENVL

QUERY=/root/autodl-tmp/AIC_QWENVL/models/qwen3vl-8b-grounding-lora-v7-mosaic-fixed/best
DEPTH=/root/autodl-tmp/AIC_QWENVL/models/qwen3vl-8b-depth-lora-v1/best
IR=/root/autodl-tmp/AIC_QWENVL/models/qwen3vl-8b-ir-lora-v1/final
PY=/root/autodl-tmp/AIC_QWENVL/runtime/bin/python

# Run 1: Query + IR + Depth (same as joint initial) — check if we get 0.875 or 0.900
echo "=== Run 1: Query + IR + Depth (repeat joint initial) ==="
$PY p0/src/train_modality_lora.py --stage eval \
  --query-adapter $QUERY \
  --ir-adapter $IR \
  --depth-adapter $DEPTH \
  --output-dir /root/autodl-tmp/AIC_QWENVL/models/eval_qid_run1 \
  --eval-samples 40 --mosaic-eval-pairs 10 --max-pixels 802816 2>&1

# Run 2: Same config again — test determinism
echo "=== Run 2: Query + IR + Depth (same config, test determinism) ==="
$PY p0/src/train_modality_lora.py --stage eval \
  --query-adapter $QUERY \
  --ir-adapter $IR \
  --depth-adapter $DEPTH \
  --output-dir /root/autodl-tmp/AIC_QWENVL/models/eval_qid_run2 \
  --eval-samples 40 --mosaic-eval-pairs 10 --max-pixels 802816 2>&1

# Run 3: Query + Depth (no IR) — test if IR removal helps
echo "=== Run 3: Query + Depth (no IR) ==="
$PY p0/src/train_modality_lora.py --stage eval \
  --query-adapter $QUERY \
  --depth-adapter $DEPTH \
  --output-dir /root/autodl-tmp/AIC_QWENVL/models/eval_qd_run3 \
  --eval-samples 40 --mosaic-eval-pairs 10 --max-pixels 802816 2>&1

# Run 4: Query only (baseline, no visual LoRA)
echo "=== Run 4: Query only (baseline) ==="
$PY p0/src/train_modality_lora.py --stage eval \
  --query-adapter $QUERY \
  --output-dir /root/autodl-tmp/AIC_QWENVL/models/eval_q_only \
  --eval-samples 40 --mosaic-eval-pairs 10 --max-pixels 802816 2>&1

# Run 5: Query + IR + Depth with 200 eval samples — reduce noise
echo "=== Run 5: Query + IR + Depth (200 samples, reduce noise) ==="
$PY p0/src/train_modality_lora.py --stage eval \
  --query-adapter $QUERY \
  --ir-adapter $IR \
  --depth-adapter $DEPTH \
  --output-dir /root/autodl-tmp/AIC_QWENVL/models/eval_qid_large \
  --eval-samples 200 --mosaic-eval-pairs 20 --max-pixels 802816 2>&1

echo ALL_DONE
