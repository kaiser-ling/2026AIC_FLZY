#!/bin/bash
set -u
cd /root/autodl-tmp/AIC_QWENVL
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VPY=runtime_vllm/bin/python
LOG=logs/coldstart_cs1_eval.log
EV=output/coldstart_eval
D808=data/external/rgbdt_training_dataset/rgbdt_training_dataset
OUT=models/qwen35-27b-think-cs1
say() { echo "[$(date -Is)] $*" | tee -a $LOG; }
gpu_clean() {
  pkill -f 'VLLM::[E]ngineCore' 2>/dev/null; pkill -f 'multiprocessing.resource_tracker' 2>/dev/null; sleep 5
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  say "  gpu_clean used=${used}MiB"; [ "$used" -gt 4000 ] && { say "GPU NOT FREE -> ABORT"; return 1; }
  return 0
}
mkdir -p $EV

python3 - <<'EOF'
import json
q = json.load(open('data/external/rgbdt_training_dataset/rgbdt_training_dataset/queries/queries.json'))
fold = set(json.load(open('data/selfdistill/cv5_808.json'))['fold_0'])
ids = [i for i in q if i.split('_')[0] in fold]
json.dump(ids, open('output/coldstart/fold0_ids.json', 'w'))
print('fold0 ids:', len(ids))
EOF

FINAL=$(ls -d $OUT/fold0/checkpoint-* | awk -F'checkpoint-' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2)
CK100=$OUT/fold0/checkpoint-100
TARGETS=""
[ -d "$CK100" ] && TARGETS="$CK100"
[ -n "$FINAL" ] && [ "$FINAL" != "$CK100" ] && TARGETS="$TARGETS $FINAL"
say "FINAL=$FINAL targets=$TARGETS"

for CK in $TARGETS; do
  S=${CK##*checkpoint-}
  gpu_clean || exit 1
  say "EVAL s$S fold0 think (greedy, 2048 tok, full raws)"
  $VPY p0/src/vllm_probe.py --mode sample --data-root $D808 --adapter $CK \
    --enable-thinking --main-temperature 0.0 --max-new-tokens 2048 --limit 0 \
    --only-ids output/coldstart/fold0_ids.json --full-raws --chunk-size 256 \
    --out $EV/cs1_s${S}_fold0_think.jsonl --summary $EV/cs1_s${S}_fold0_think.summary.json \
    >> logs/cs1_vllm.log 2>&1 || say "  think s$S FAILED"
  python3 output/coldstart/score_cs.py $EV/cs1_s${S}_fold0_think.jsonl $D808/queries/queries.json | tee -a $LOG
  gpu_clean || exit 1
  say "EVAL s$S fold0 nothink (greedy, 96 tok)"
  $VPY p0/src/vllm_probe.py --mode sample --data-root $D808 --adapter $CK \
    --main-temperature 0.0 --max-new-tokens 96 --limit 0 \
    --only-ids output/coldstart/fold0_ids.json --chunk-size 256 \
    --out $EV/cs1_s${S}_fold0_nothink.jsonl --summary $EV/cs1_s${S}_fold0_nothink.summary.json \
    >> logs/cs1_vllm.log 2>&1 || say "  nothink s$S FAILED"
  python3 output/coldstart/score_cs.py $EV/cs1_s${S}_fold0_nothink.jsonl $D808/queries/queries.json | tee -a $LOG
done

say "STATS think traces vs r3 (s50=cs1_fold0_think)"
python3 output/coldstart/stats_cs.py | tee -a $LOG

BESTSTEP=""
BESTACC="0"
[ -f $EV/best_step.txt ] && BESTSTEP=$(cat $EV/best_step.txt) && BESTACC=$(cat $EV/best_acc.txt)
say "best ckpt step=$BESTSTEP acc=$BESTACC"
if [ -n "$BESTSTEP" ] && python3 -c "import sys; sys.exit(0 if $BESTACC >= 0.90 else 1)"; then
  BCK=$OUT/fold0/checkpoint-$BESTSTEP
  say "best think >= 0.90 -> run finals + semifinal on $BCK"
  for n in finals semifinal; do
    gpu_clean || exit 1
    say "EVAL $n think (greedy, 2048 tok, full raws) s$BESTSTEP"
    $VPY p0/src/vllm_probe.py --mode sample --data-root data/$n --adapter $BCK \
      --enable-thinking --main-temperature 0.0 --max-new-tokens 2048 --limit 0 \
      --full-raws --chunk-size 512 \
      --out $EV/cs1_s${BESTSTEP}_${n}_think.jsonl --summary $EV/cs1_s${BESTSTEP}_${n}_think.summary.json \
      >> logs/cs1_vllm.log 2>&1 || say "  EVAL $n FAILED"
    say "  $n rows=$(wc -l < $EV/cs1_s${BESTSTEP}_${n}_think.jsonl 2>/dev/null)"
  done
else
  say "best think < 0.90 -> skip finals/semifinal"
fi
say "ALL DONE"
