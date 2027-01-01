#!/bin/bash
set -u
cd /root/autodl-tmp/AIC_QWENVL
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VPY=runtime_vllm/bin/python
LOG=logs/cs1_hard.log
EV=output/coldstart_eval
OUT=models/qwen35-27b-think-cs1
OLDPID=192835
say() { echo "[$(date -Is)] $*" | tee -a $LOG; }
gpu_clean() {
  pkill -f 'VLLM::[E]ngineCore' 2>/dev/null; pkill -f 'multiprocessing.resource_tracker' 2>/dev/null; sleep 5
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  say "  gpu_clean used=${used}MiB"; [ "$used" -gt 4000 ] && { say "GPU NOT FREE -> ABORT"; return 1; }
  return 0
}

say "watcher: waiting for old chain PID=$OLDPID"
while kill -0 $OLDPID 2>/dev/null; do
  if grep -q "run finals" logs/coldstart_cs1_eval.log 2>/dev/null; then
    say "old chain hit full-run gate -> kill $OLDPID + its vllm"
    kill $OLDPID 2>/dev/null; pkill -f vllm_probe 2>/dev/null; sleep 5
    break
  fi
  sleep 10
done
say "old chain finished/intercepted"
tail -12 logs/coldstart_cs1_eval.log | tee -a $LOG
gpu_clean || exit 1

say "build hard ids"
python3 output/coldstart/build_hard_ids.py | tee -a $LOG

BESTSTEP=""
[ -f $EV/best_step.txt ] && BESTSTEP=$(cat $EV/best_step.txt)
if [ -z "$BESTSTEP" ]; then
  BESTSTEP=$(ls -d $OUT/fold0/checkpoint-* | awk -F'checkpoint-' '{print $NF}' | sort -n | tail -1)
  say "best_step.txt missing -> fallback to max step $BESTSTEP"
fi
BCK=$OUT/fold0/checkpoint-$BESTSTEP
say "hard eval on $BCK (fold0 think acc=$(cat $EV/best_acc.txt 2>/dev/null))"

for n in finals semifinal; do
  gpu_clean || exit 1
  say "EVAL $n HARD think s$BESTSTEP (2048 tok, full raws)"
  $VPY p0/src/vllm_probe.py --mode sample --data-root data/$n --adapter $BCK \
    --enable-thinking --main-temperature 0.0 --max-new-tokens 2048 --limit 0 \
    --only-ids $EV/hard_ids_$n.json --full-raws --chunk-size 512 \
    --out $EV/cs1_s${BESTSTEP}_${n}_hard_think.jsonl \
    --summary $EV/cs1_s${BESTSTEP}_${n}_hard_think.summary.json \
    >> logs/cs1_vllm.log 2>&1 || say "  EVAL $n FAILED"
  say "  $n rows=$(wc -l < $EV/cs1_s${BESTSTEP}_${n}_hard_think.jsonl 2>/dev/null)"
done
say "ALL DONE"
