#!/bin/bash
# Replaces the tail of run_ab_r4.sh: finish A (round-2 V patch) and B (init GLM verify, r4_train stats only,
# NO r4 training). GPU in parallel: thinking traces on 808 (base + r3) for RL cold start.
set -u
cd /root/autodl-tmp/AIC_QWENVL
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export AIC_BASE_MODEL=models/Qwen3.5-27B
PY=runtime_vllm/bin/python
MODEL=zai-org/GLM-5.3-Flash
EXTRA='{"thinking_budget":2048}'
VP=output/vpatch
CK3=models/qwen35-27b-sd-r3-all-r16/fold0/checkpoint-1045
D808=data/external/rgbdt_training_dataset/rgbdt_training_dataset
LOG=logs/night2.log
mkdir -p output/coldstart
say() { echo "[$(date -Is)] $*" | tee -a $LOG; }
gpu_clean() {
  pkill -f 'VLLM::[E]ngineCore' 2>/dev/null; pkill -f 'multiprocessing.resource_tracker' 2>/dev/null; sleep 5
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  say "  gpu_clean used=${used}MiB"; [ "$used" -gt 4000 ] && { say "GPU NOT FREE -> ABORT GPU"; return 1; }
  return 0
}

gpu_job() {
  gpu_clean || return
  for m in base r3; do
    AD=""; [ $m = r3 ] && AD="--adapter $CK3"
    say "GPU think808 $m (main + 8 samples, temp 0.6, max 2048 tok, full raws)"
    $PY p0/src/vllm_probe.py --mode sample --data-root $D808 $AD --enable-thinking --full-raws \
        --main-temperature 0.6 --num-samples 8 --temperature 0.6 --top-p 0.95 --max-new-tokens 2048 \
        --limit 0 --chunk-size 128 --out output/coldstart/think808_$m.jsonl \
        --summary output/coldstart/think808_$m.summary.json >> logs/night2_vllm.log 2>&1 || say "  think808 $m FAILED"
    say "  think808_$m rows=$(wc -l < output/coldstart/think808_$m.jsonl)"
    gpu_clean || return
  done
  say "GPU DONE"
}
gpu_job &
GPID=$!

say "A: waiting for round-2 re-verify"
while pgrep -f 'v3_finals.jsonl|v3_semi.jsonl' > /dev/null; do sleep 30; done
for n in finals semi; do
  DR=data/finals; [ $n = semi ] && DR=data/semifinal
  $PY p0/src/judge/vpatch.py verify --data-root $DR --boxes $VP/fb2_${n}_base.jsonl \
      --out $VP/v3_$n.jsonl --model $MODEL --workers 4 --extra "$EXTRA" >> $LOG 2>&1
  $PY p0/src/judge/vpatch.py apply --base $VP/patched_$n.jsonl --verify $VP/v1_$n.jsonl \
      --new $VP/fb2_${n}_base.jsonl --verify2 $VP/v3_$n.jsonl --out $VP/patched2_$n.jsonl | tee -a $LOG
done
mkdir -p $VP/sub_V2
$PY p0/src/judge/vpatch.py sub --data-root data/semifinal --boxes $VP/patched2_semi.jsonl \
    --out $VP/sub_V2/submission.json | tee -a $LOG
(cd $VP/sub_V2 && rm -f ../submission_semi_sd_r3_e_ABvM_V2.zip && zip -q ../submission_semi_sd_r3_e_ABvM_V2.zip submission.json)
$PY - <<'EOF' | tee -a logs/night2.log
import json, zipfile
z = zipfile.ZipFile("output/vpatch/submission_semi_sd_r3_e_ABvM_V2.zip")
d = json.loads(z.read("submission.json").decode("utf-8"))
print(f"V2 zip entries={z.namelist()} queries={len(d)} all_bbox4={all(len(v['bbox']) == 4 for v in d.values())}")
EOF
say "A DONE"

say "B: waiting for init verify"
while pgrep -f 'v1_init.jsonl' > /dev/null; do sleep 60; done
$PY p0/src/judge/vpatch.py verify --data-root data/initial_round --boxes $VP/init_label_boxes.jsonl \
    --out $VP/v1_init.jsonl --model $MODEL --workers 6 --extra "$EXTRA" >> $LOG 2>&1
say "  v1_init rows=$(wc -l < $VP/v1_init.jsonl)"
python3 v7code/src/build_r4_train.py >> $LOG 2>&1 || say "  build r4_train FAILED"
say "B DONE (r4 training intentionally skipped)"

wait $GPID
say "ALL DONE"
