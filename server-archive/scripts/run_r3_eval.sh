#!/bin/bash
set -u
cd /root/autodl-tmp/AIC_QWENVL
LOG=logs/r3_eval.log
VLLMPY=runtime_vllm/bin/python
mkdir -p output/r3
say() { echo "[$(date -Is)] $*" | tee -a $LOG; }
gpu_clean() {
  pkill -f 'VLLM::EngineCore' 2>/dev/null; pkill -f 'multiprocessing.resource_tracker' 2>/dev/null
  sleep 5
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  say "  gpu_clean used=${used}MiB"
  if [ "$used" -gt 4000 ]; then say "  GPU NOT FREE -> ABORT"; exit 1; fi
}
gpu_clean
for ck in 1045 900 600 300; do
  C=models/qwen35-27b-sd-r3-all-r16/fold0/checkpoint-$ck
  [ -d "$C" ] || { say "missing $C"; continue; }
  say "finals infer ckpt-$ck"
  $VLLMPY p0/src/vllm_probe.py --mode sample --data-root data/finals --adapter $C --limit 0 --out output/r3/finals_r3_ck$ck.jsonl --summary output/r3/finals_r3_ck$ck.summary.json >> logs/r3_infer.log 2>&1 || say "  ck$ck FAILED"
  gpu_clean
done
say "R3 EVAL DONE"
