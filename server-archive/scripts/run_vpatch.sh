#!/bin/bash
set -u
cd /root/autodl-tmp/AIC_QWENVL
PY=runtime_vllm/bin/python
CK=models/qwen35-27b-sd-r3-all-r16/fold0/checkpoint-1045
MODEL=zai-org/GLM-5.3-Flash
EXTRA='{"thinking_budget":2048}'
LOG=logs/vpatch.log
mkdir -p output/vpatch logs
say() { echo "[$(date -Is)] $*" | tee -a $LOG; }
gpu_clean() {
  pkill -f 'VLLM::[E]ngineCore' 2>/dev/null; pkill -f vllm_probe 2>/dev/null; sleep 5
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  say "  gpu_clean used=${used}MiB"; [ "$used" -gt 4000 ] && { say "GPU NOT FREE -> ABORT"; exit 1; }
}

phase() {  # $1=name $2=data-root $3=base.jsonl $4=gt-or-empty
  N=$1; DR=$2; BASE=$3; GT=$4
  V1=output/vpatch/v1_$N.jsonl
  V2=output/vpatch/v2_$N.jsonl
  FB=output/vpatch/fb_${N}_r3.jsonl
  PATCH=output/vpatch/patched_$N.jsonl
  say "=== phase $N verify (GLM) ==="
  $PY p0/src/judge/vpatch.py verify --data-root $DR --boxes $BASE --out $V1 \
      --model $MODEL --workers 6 --extra "$EXTRA" >> $LOG 2>&1
  say "=== phase $N fbq ==="
  $PY p0/src/judge/vpatch.py fbq --data-root $DR --verify $V1 \
      --out $DR/queries/queries_vp_$N.json | tee -a $LOG
  gpu_clean
  say "=== phase $N redraw r3 ==="
  $PY p0/src/vllm_probe.py --mode sample --data-root $DR --queries queries/queries_vp_$N.json \
      --adapter $CK --limit 0 --out $FB --summary output/vpatch/fb_${N}_r3.summary.json \
      >> logs/vpatch_vllm.log 2>&1 || say "  redraw FAILED $N"
  gpu_clean
  say "=== phase $N reverify (GLM) ==="
  $PY p0/src/judge/vpatch.py verify --data-root $DR --boxes $FB --out $V2 \
      --model $MODEL --workers 6 --extra "$EXTRA" >> $LOG 2>&1
  say "=== phase $N apply ==="
  GTARG=""; [ -n "$GT" ] && GTARG="--gt $GT"
  $PY p0/src/judge/vpatch.py apply --base $BASE --verify $V1 --new $FB \
      --verify2 $V2 --out $PATCH $GTARG | tee -a $LOG
}

phase finals data/finals output/finals_v7/fused_finals_sd_r1_e_ABvM.jsonl ""
phase semi data/semifinal output/semi_v2/fused_semi_sd_r3_e_ABvM.jsonl ""

say "=== build semi submission ==="
mkdir -p output/vpatch/sub_V
$PY p0/src/judge/vpatch.py sub --data-root data/semifinal \
    --boxes output/vpatch/patched_semi.jsonl \
    --out output/vpatch/sub_V/submission.json | tee -a $LOG
cd output/vpatch/sub_V && zip -q ../submission_semi_sd_r3_e_ABvM_V.zip submission.json && cd /root/autodl-tmp/AIC_QWENVL
$PY - <<'EOF' | tee -a logs/vpatch.log
import json, zipfile
z = zipfile.ZipFile("output/vpatch/submission_semi_sd_r3_e_ABvM_V.zip")
d = json.loads(z.read("submission.json").decode("utf-8"))
ok = all(len(v["bbox"]) == 4 for v in d.values())
print(f"zip entries={z.namelist()} queries={len(d)} all_bbox4={ok}")
EOF
say "VPATCH DONE"
