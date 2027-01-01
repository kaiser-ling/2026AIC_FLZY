#!/bin/bash
cd /root/autodl-tmp/AIC_QWENVL
echo "[$(date)] start" >> logs/infer_finals_sd_r2.log
runtime35/bin/python p0/src/run_local_qwen35.py --data-root data/finals --queries queries/queries.json --prompt-variant rgbonly --adapter models/qwen35-27b-sd-r2-all-r16/fold0/checkpoint-900 --output output/local_qwen35_finals5690_sd_r2.jsonl >> logs/infer_finals_sd_r2.log 2>&1
echo "[$(date)] done rc=$?" >> logs/infer_finals_sd_r2.log
