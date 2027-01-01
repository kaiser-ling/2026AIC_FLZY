#!/bin/bash
cd /root/autodl-tmp/AIC_QWENVL
while ! grep -q "r5r32 infer DONE" logs/r5r32_infer.log 2>/dev/null; do sleep 60; done
sleep 5
python3 p0/src/eval_ckpt.py models/qwen35-27b-sd-r5-all-r16/fold0/checkpoint-1070 output/r5/r5 >> logs/r5_infer.log 2>&1
echo "r5 late infer DONE" >> logs/r5_infer.log
