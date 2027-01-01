#!/bin/bash
cd /root/autodl-tmp/AIC_QWENVL
mkdir -p output/r5
while pgrep -f "train_lora_qwen35.py.*sd-r5" > /dev/null; do sleep 60; done
sleep 10
CKPT=
echo "r5 final ckpt: " >> logs/r5_infer.log
pkill -f 'VLLM::EngineCore' 2>/dev/null; sleep 5
runtime_vllm/bin/python p0/src/vllm_probe.py --mode sample --data-root data/semifinal --adapter  --limit 0 --out output/r5/r5_semi_nothink.jsonl --summary output/r5/r5_semi_nothink.summary.json >> logs/r5_infer.log 2>&1
pkill -f 'VLLM::EngineCore' 2>/dev/null; sleep 5
runtime_vllm/bin/python p0/src/vllm_probe.py --mode sample --data-root data/finals --adapter  --limit 0 --out output/r5/r5_finals_nothink.jsonl --summary output/r5/r5_finals_nothink.summary.json >> logs/r5_infer.log 2>&1
echo "r5 infer DONE" >> logs/r5_infer.log
