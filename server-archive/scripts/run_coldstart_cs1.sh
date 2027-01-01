#!/bin/bash
set -u
cd /root/autodl-tmp/AIC_QWENVL
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
HFPY=runtime35/bin/python
VPY=runtime_vllm/bin/python
LOG=logs/coldstart_cs1.log
EV=output/coldstart_eval
D808=data/external/rgbdt_training_dataset/rgbdt_training_dataset
INIT=models/qwen35-27b-sd-r3-all-r16/fold0/checkpoint-1045
OUT=models/qwen35-27b-think-cs1
say() { echo "[$(date -Is)] $*" | tee -a $LOG; }
gpu_clean() {
  pkill -f 'VLLM::[E]ngineCore' 2>/dev/null; pkill -f 'multiprocessing.resource_tracker' 2>/dev/null; sleep 5
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  say "  gpu_clean used=${used}MiB"; [ "$used" -gt 4000 ] && { say "GPU NOT FREE -> ABORT"; return 1; }
  return 0
}
mkdir -p $EV

say "TRAIN think-cs1: 1202 traces, 1 epoch, from r3 ck1045"
$HFPY p0/src/train_lora_qwen35.py --data-root $D808 \
  --cv-file data/selfdistill/cv5_808.json --fold 0 --n-folds 5 \
  --model-path models/Qwen3.5-27B --output-root $OUT \
  --think-traces data/selfdistill/coldstart_think_v1.jsonl \
  --init-adapter $INIT \
  --lora-scope all_linear --learning-rate 5e-5 --warmup-steps 10 --epochs 1 \
  --examples-per-epoch 0 --grad-accum 8 \
  --max-pixels 2088960 --eval-max-pixels 2088960 \
  --save-every 50 >> logs/train_think_cs1.log 2>&1 || { say "TRAIN FAILED"; exit 1; }
CKPT=$(ls -d $OUT/fold0/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
say "TRAIN DONE ckpt=$CKPT"
[ -z "$CKPT" ] && { say "no checkpoint -> ABORT"; exit 1; }

python3 - <<'EOF'
import json
q = json.load(open('data/external/rgbdt_training_dataset/rgbdt_training_dataset/queries/queries.json'))
fold = set(json.load(open('data/selfdistill/cv5_808.json'))['fold_0'])
ids = [i for i in q if i.split('_')[0] in fold]
json.dump(ids, open('output/coldstart/fold0_ids.json', 'w'))
print('fold0 ids:', len(ids))
EOF

gpu_clean || exit 1
say "EVAL fold0 think (greedy, 2048 tok, full raws)"
$VPY p0/src/vllm_probe.py --mode sample --data-root $D808 --adapter $CKPT \
  --enable-thinking --main-temperature 0.0 --max-new-tokens 2048 --limit 0 \
  --only-ids output/coldstart/fold0_ids.json --full-raws --chunk-size 256 \
  --out $EV/cs1_fold0_think.jsonl --summary $EV/cs1_fold0_think.summary.json \
  >> logs/cs1_vllm.log 2>&1 || say "  EVAL think FAILED"
python3 output/coldstart/score_cs.py $EV/cs1_fold0_think.jsonl $D808/queries/queries.json | tee -a $LOG
THINK_OK=$?

gpu_clean || exit 1
say "EVAL fold0 nothink (greedy, 96 tok)"
$VPY p0/src/vllm_probe.py --mode sample --data-root $D808 --adapter $CKPT \
  --main-temperature 0.0 --max-new-tokens 96 --limit 0 \
  --only-ids output/coldstart/fold0_ids.json --chunk-size 256 \
  --out $EV/cs1_fold0_nothink.jsonl --summary $EV/cs1_fold0_nothink.summary.json \
  >> logs/cs1_vllm.log 2>&1 || say "  EVAL nothink FAILED"
python3 output/coldstart/score_cs.py $EV/cs1_fold0_nothink.jsonl $D808/queries/queries.json | tee -a $LOG

if python3 output/coldstart/score_cs.py $EV/cs1_fold0_think.jsonl $D808/queries/queries.json 0.90 >> $LOG 2>&1; then
  say "fold0 think >= 0.90 -> run finals + semifinal"
  for n in finals semifinal; do
    gpu_clean || exit 1
    say "EVAL $n think (greedy, 2048 tok, full raws)"
    $VPY p0/src/vllm_probe.py --mode sample --data-root data/$n --adapter $CKPT \
      --enable-thinking --main-temperature 0.0 --max-new-tokens 2048 --limit 0 \
      --full-raws --chunk-size 512 \
      --out $EV/cs1_${n}_think.jsonl --summary $EV/cs1_${n}_think.summary.json \
      >> logs/cs1_vllm.log 2>&1 || say "  EVAL $n FAILED"
    say "  $n rows=$(wc -l < $EV/cs1_${n}_think.jsonl 2>/dev/null)"
  done
else
  say "fold0 think < 0.90 -> skip finals/semifinal"
fi
say "ALL DONE"
