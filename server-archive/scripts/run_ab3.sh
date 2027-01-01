#!/bin/bash
cd /root/autodl-tmp/AIC_QWENVL
echo "[$(date)] crop base start" >> logs/ab3.log
runtime35/bin/python p0/src/two_stage.py --mode crop --data-root data/finals --stage1 output/fused_finals_sd_r1_e_st_lf_pairvote.jsonl --area-thr 0.003 --output output/ab/crop_base.jsonl > logs/ab_crop_base.log 2>&1
echo "[$(date)] crop base done rc=$?" >> logs/ab3.log
