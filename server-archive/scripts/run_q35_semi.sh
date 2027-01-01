#!/bin/bash
set -u
cd /root/autodl-tmp/AIC_QWENVL
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VPY=runtime_vllm/bin/python
LOG=logs/q35_semi.log
EV=output/q36
OLDPID=210839
say() { echo "[$(date -Is)] $*" | tee -a $LOG; }
gpu_clean() {
  pkill -f 'VLLM::[E]ngineCore' 2>/dev/null; pkill -f 'multiprocessing.resource_tracker' 2>/dev/null; sleep 5
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  say "  gpu_clean used=${used}MiB"; [ "$used" -gt 4000 ] && { say "GPU NOT FREE -> ABORT"; return 1; }
  return 0
}
say "waiting for q36 chain PID=$OLDPID"
while kill -0 $OLDPID 2>/dev/null; do sleep 30; done
say "q36 chain done:"
tail -4 logs/q36_eval.log | tee -a $LOG
gpu_clean || exit 1
say "EVAL semifinal q35 base (greedy, 96 tok) -> semi_q35_base.jsonl"
$VPY p0/src/vllm_probe.py --mode sample --model-path models/Qwen3.5-27B \
  --data-root data/semifinal --main-temperature 0.0 --max-new-tokens 96 \
  --limit 0 --chunk-size 512 \
  --out $EV/semi_q35_base.jsonl --summary $EV/semi_q35_base.summary.json \
  >> logs/q36_vllm.log 2>&1 || say "  EVAL semifinal FAILED"
say "  semifinal rows=$(wc -l < $EV/semi_q35_base.jsonl 2>/dev/null)"
say "ALL DONE"
