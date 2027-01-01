#!/bin/bash
cd /root/autodl-tmp/AIC_QWENVL
mkdir -p output/r6k
CKPT=models/qwen35-27b-sd-r6k-all-r16/fold0/checkpoint-1070
echo "r6k ckpt: $CKPT" >> logs/r6k_infer.log
pkill -f 'VLLM::EngineCore' 2>/dev/null; sleep 5
runtime_vllm/bin/python p0/src/vllm_probe.py --mode sample --data-root data/semifinal --adapter $CKPT --limit 0 --out output/r6k/r6k_semi_nothink.jsonl --summary output/r6k/r6k_semi_nothink.summary.json >> logs/r6k_infer.log 2>&1
pkill -f 'VLLM::EngineCore' 2>/dev/null; sleep 5
runtime_vllm/bin/python p0/src/vllm_probe.py --mode sample --data-root data/finals --adapter $CKPT --limit 0 --out output/r6k/r6k_finals_nothink.jsonl --summary output/r6k/r6k_finals_nothink.summary.json >> logs/r6k_infer.log 2>&1
echo "r6k infer DONE" >> logs/r6k_infer.log
