#!/bin/bash
set -u
cd /root/autodl-tmp/AIC_QWENVL
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VPY=runtime_vllm/bin/python
LOG=logs/q36_eval.log
EV=output/q36
M=models/Qwen3.6-27B-FP8
say() { echo "[$(date -Is)] $*" | tee -a $LOG; }
gpu_clean() {
  pkill -f 'VLLM::[E]ngineCore' 2>/dev/null; pkill -f 'multiprocessing.resource_tracker' 2>/dev/null; sleep 5
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  say "  gpu_clean used=${used}MiB"; [ "$used" -gt 4000 ] && { say "GPU NOT FREE -> ABORT"; return 1; }
  return 0
}
mkdir -p $EV
for n in semifinal finals; do
  o=$n; [ $n = semifinal ] && o=semi
  gpu_clean || exit 1
  say "EVAL $n q36 base (greedy, 96 tok) -> ${o}_q36_base.jsonl"
  $VPY p0/src/vllm_probe.py --mode sample --model-path $M \
    --data-root data/$n --main-temperature 0.0 --max-new-tokens 96 \
    --limit 0 --chunk-size 512 \
    --out $EV/${o}_q36_base.jsonl --summary $EV/${o}_q36_base.summary.json \
    >> logs/q36_vllm.log 2>&1 || say "  EVAL $n FAILED"
  say "  $n rows=$(wc -l < $EV/${o}_q36_base.jsonl 2>/dev/null)"
done
say "ALL DONE"
