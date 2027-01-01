#!/bin/bash
set -e
cd /root/autodl-tmp/AIC_QWENVL

QUERY=/root/autodl-tmp/AIC_QWENVL/models/qwen3vl-8b-grounding-lora-v7-mosaic-fixed/best
DEPTH=/root/autodl-tmp/AIC_QWENVL/models/qwen3vl-8b-depth-lora-v1/best
IR=/root/autodl-tmp/AIC_QWENVL/models/qwen3vl-8b-ir-lora-v1/final
PY=/root/autodl-tmp/AIC_QWENVL/runtime/bin/python

# 200-sample eval for all adapter combinations
# Run 5 already did Q+IR+Depth=0.82, but re-run for completeness

echo "=== A: Query only (200 samples) ==="
$PY p0/src/train_modality_lora.py --stage eval \
  --query-adapter $QUERY \
  --output-dir /root/autodl-tmp/AIC_QWENVL/models/eval200_q_only \
  --eval-samples 200 --mosaic-eval-pairs 30 --max-pixels 802816 2>&1

echo "=== B: Query + IR (200 samples) ==="
$PY p0/src/train_modality_lora.py --stage eval \
  --query-adapter $QUERY \
  --ir-adapter $IR \
  --output-dir /root/autodl-tmp/AIC_QWENVL/models/eval200_q_ir \
  --eval-samples 200 --mosaic-eval-pairs 30 --max-pixels 802816 2>&1

echo "=== C: Query + Depth (200 samples) ==="
$PY p0/src/train_modality_lora.py --stage eval \
  --query-adapter $QUERY \
  --depth-adapter $DEPTH \
  --output-dir /root/autodl-tmp/AIC_QWENVL/models/eval200_q_depth \
  --eval-samples 200 --mosaic-eval-pairs 30 --max-pixels 802816 2>&1

echo "=== D: Query + IR + Depth (200 samples) ==="
$PY p0/src/train_modality_lora.py --stage eval \
  --query-adapter $QUERY \
  --ir-adapter $IR \
  --depth-adapter $DEPTH \
  --output-dir /root/autodl-tmp/AIC_QWENVL/models/eval200_qid \
  --eval-samples 200 --mosaic-eval-pairs 30 --max-pixels 802816 2>&1

echo "=== E: Full val set (395 samples, Q+IR+Depth) ==="
$PY p0/src/train_modality_lora.py --stage eval \
  --query-adapter $QUERY \
  --ir-adapter $IR \
  --depth-adapter $DEPTH \
  --output-dir /root/autodl-tmp/AIC_QWENVL/models/eval395_qid \
  --eval-samples 395 --mosaic-eval-pairs 50 --max-pixels 802816 2>&1

echo "=== F: Full val set (395 samples, Query only) ==="
$PY p0/src/train_modality_lora.py --stage eval \
  --query-adapter $QUERY \
  --output-dir /root/autodl-tmp/AIC_QWENVL/models/eval395_q_only \
  --eval-samples 395 --mosaic-eval-pairs 50 --max-pixels 802816 2>&1

echo ALL_DONE
