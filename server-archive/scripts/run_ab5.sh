#!/bin/bash
cd /root/autodl-tmp/AIC_QWENVL
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[$(date)] crop st2 start" >> logs/ab5.log
runtime35/bin/python p0/src/two_stage.py --mode crop --data-root data/finals --stage1 output/fused_finals_sd_r2_e.jsonl --adapter models/qwen35-27b-sd-r2-all-r16/fold0/checkpoint-900 --area-thr 0.003 --output output/ab/crop_st2.jsonl > logs/ab_crop_st2.log 2>&1
echo "[$(date)] crop st2 done rc=$?; crop base2 start" >> logs/ab5.log
runtime35/bin/python p0/src/two_stage.py --mode crop --data-root data/finals --stage1 output/fused_finals_sd_r2_e.jsonl --area-thr 0.003 --output output/ab/crop_base2.jsonl > logs/ab_crop_base2.log 2>&1
echo "[$(date)] crop base2 done rc=$?; ab5 all done" >> logs/ab5.log
