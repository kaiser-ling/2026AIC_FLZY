#!/bin/bash
set -u
cd /root/autodl-tmp/AIC_QWENVL
PY=runtime_vllm/bin/python
ADAPTER=models/qwen35-27b-sd-r1-all-r16/fold0/checkpoint-815
mkdir -p output/sampling logs

run_one() {
  name=$1; dataroot=$2; out=$3
  echo "===== stage $name start $(date -Is) =====" >> logs/sampling_chain.log
  $PY p0/src/vllm_probe.py --mode sample --data-root "$dataroot" --adapter "$ADAPTER" --limit 0 --num-samples 8 --temperature 0.7 --top-p 0.95 --seed 1234 --out "$out" --summary "${out%.jsonl}.summary.json" >> "logs/sampling_$name.log" 2>&1
  rc=$?
  echo "===== stage $name exit=$rc $(date -Is) =====" >> logs/sampling_chain.log
  return $rc
}

run_one 808 data/external/rgbdt_training_dataset/rgbdt_training_dataset output/sampling/st_808_n8.jsonl && run_one finals data/finals output/sampling/st_finals_n8.jsonl && run_one semi data/semifinal output/sampling/st_semi_n8.jsonl
echo "chain finished rc=$? $(date -Is)" >> logs/sampling_chain.log
