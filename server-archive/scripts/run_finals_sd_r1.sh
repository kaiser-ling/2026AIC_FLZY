#!/bin/bash
cd /root/autodl-tmp/AIC_QWENVL
runtime35/bin/python p0/src/run_local_qwen35.py --data-root data/finals --queries queries/queries.json --prompt-variant rgbonly --adapter models/qwen35-27b-sd-r1-all-r16/fold0/checkpoint-815 --output output/local_qwen35_finals5690_sd_r1.jsonl >> logs/infer_finals_sd_r1.log 2>&1
echo "[$(date)] done rc=$?" >> logs/infer_finals_sd_r1.log
