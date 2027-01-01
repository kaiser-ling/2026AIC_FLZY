#!/bin/bash
set -u
cd /root/autodl-tmp/AIC_QWENVL
LOG=logs/guide.log
VLLMPY=runtime_vllm/bin/python
CK=models/qwen35-27b-sd-r3-all-r16/fold0/checkpoint-1045
mkdir -p output/guide
say() { echo "[$(date -Is)] $*" | tee -a $LOG; }
gpu_clean() {
  pkill -f 'VLLM::[E]ngineCore' 2>/dev/null; sleep 5
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  say "  gpu_clean used=${used}MiB"; [ "$used" -gt 4000 ] && { say "GPU NOT FREE -> ABORT"; exit 1; }
}
gpu_clean
for q in hint_glm hint_ds fb_glm fb_ds; do
  [ -s data/finals/queries/queries_$q.json ] || { say "skip $q"; continue; }
  for m in base r3; do
    AD=""; [ $m = r3 ] && AD="--adapter $CK"
    say "run $q $m"
    $VLLMPY p0/src/vllm_probe.py --mode sample --data-root data/finals --queries queries/queries_$q.json $AD --limit 0 --out output/guide/${q}_$m.jsonl --summary output/guide/${q}_$m.summary.json >> logs/guide_vllm.log 2>&1 || say "  FAILED $q $m"
    gpu_clean
  done
done
say "GUIDE DONE"
