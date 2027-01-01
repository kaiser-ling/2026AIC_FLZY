#!/bin/bash
set -e
cd /root/autodl-tmp/AIC_QWENVL

QUERY=/root/autodl-tmp/AIC_QWENVL/models/qwen3vl-8b-grounding-lora-v7-mosaic-fixed/best
PY=/root/autodl-tmp/AIC_QWENVL/runtime/bin/python
SCRIPT=p0/src/train_modality_lora.py

run_eval() {
  local pixels=$1
  local output=$2
  echo "=== Query only: max_pixels=${pixels} ==="
  $PY $SCRIPT --stage eval \
    --query-adapter "$QUERY" \
    --output-dir "$output" \
    --eval-samples 395 \
    --mosaic-eval-pairs 50 \
    --max-pixels "$pixels" &
  local pid=$!
  local peak=0
  while kill -0 "$pid" 2>/dev/null; do
    local memory
    memory=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F, -v pid="$pid" '$1 + 0 == pid {gsub(/ /, "", $2); print $2}')
    if [[ -n "$memory" && "$memory" -gt "$peak" ]]; then
      peak=$memory
    fi
    sleep 5
  done
  wait "$pid"
  echo "peak_memory_mib=${peak} max_pixels=${pixels}"
}

run_eval 1003520 /root/autodl-tmp/AIC_QWENVL/models/eval395_q_only_1003520
run_eval 1204224 /root/autodl-tmp/AIC_QWENVL/models/eval395_q_only_1204224
echo ALL_DONE
