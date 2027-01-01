#!/bin/bash
cd /root/autodl-tmp/AIC_QWENVL
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[$(date)] enum start" >> logs/ab.log
runtime35/bin/python p0/src/two_stage.py --mode enum --data-root data/finals --items data/finals/enum_items.json --output output/ab/enum_base.jsonl >> logs/ab_enum.log 2>&1
echo "[$(date)] enum done rc=$?; crop start" >> logs/ab.log
runtime35/bin/python p0/src/two_stage.py --mode crop --data-root data/finals --stage1 output/fused_finals_sd_r1_e_st_lf_pairvote.jsonl --adapter models/qwen35-27b-sd-r1-all-r16/fold0/checkpoint-815 --area-thr 0.003 --output output/ab/crop_st.jsonl >> logs/ab_crop.log 2>&1
echo "[$(date)] crop done rc=$?" >> logs/ab.log
