#!/bin/bash
cd /root/autodl-tmp/AIC_QWENVL
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while kill -0 2939 2>/dev/null; do sleep 30; done
echo "[$(date)] enum v1 finished; enum v2_new start" >> logs/ab.log
runtime35/bin/python p0/src/two_stage.py --mode enum --data-root data/finals --items data/finals/enum_items_v2_new.json --output output/ab/enum_base.jsonl >> logs/ab_enum2.log 2>&1
echo "[$(date)] enum v2_new done rc=$?; depth_rank; crop start" >> logs/ab.log
runtime35/bin/python p0/src/depth_rank.py output/ab/enum_base.jsonl data/finals >> logs/ab_depth.log 2>&1
runtime35/bin/python p0/src/two_stage.py --mode crop --data-root data/finals --stage1 output/fused_finals_sd_r1_e_st_lf_pairvote.jsonl --adapter models/qwen35-27b-sd-r1-all-r16/fold0/checkpoint-815 --area-thr 0.003 --output output/ab/crop_st.jsonl >> logs/ab_crop.log 2>&1
echo "[$(date)] crop done rc=$?; hint enum start" >> logs/ab.log
runtime35/bin/python p0/src/two_stage.py --mode enum --hint --min-count-ge 2 --data-root data/finals --items data/finals/enum_items_v2.json --output output/ab/enum_base_hint.jsonl >> logs/ab_enum_hint.log 2>&1
echo "[$(date)] hint enum done rc=$?" >> logs/ab.log
runtime35/bin/python p0/src/depth_rank.py output/ab/enum_base_hint.jsonl data/finals >> logs/ab_depth.log 2>&1
echo "[$(date)] all done" >> logs/ab.log
