#!/bin/bash
cd /root/autodl-tmp/AIC_QWENVL
mkdir -p output/r6k
while pgrep -f "train_lora_qwen35.py.*sd-r6k" > /dev/null; do sleep 120; done
sleep 10
CKPT=
echo "r6k final ckpt: " >> logs/r6k_infer.log
pkill -f 'VLLM::EngineCore' 2>/dev/null; sleep 5
runtime_vllm/bin/python p0/src/vllm_probe.py --mode sample --data-root data/semifinal --adapter  --limit 0 --out output/r6k/r6k_semi_nothink.jsonl --summary output/r6k/r6k_semi_nothink.summary.json >> logs/r6k_infer.log 2>&1
pkill -f 'VLLM::EngineCore' 2>/dev/null; sleep 5
runtime_vllm/bin/python p0/src/vllm_probe.py --mode sample --data-root data/finals --adapter  --limit 0 --out output/r6k/r6k_finals_nothink.jsonl --summary output/r6k/r6k_finals_nothink.summary.json >> logs/r6k_infer.log 2>&1
echo "r6k infer DONE" >> logs/r6k_infer.log
