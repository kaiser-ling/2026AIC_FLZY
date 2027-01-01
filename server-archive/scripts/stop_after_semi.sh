#!/bin/bash
cd /root/autodl-tmp/AIC_QWENVL
while [ ! -f output/r6k/r6k_semi_nothink.summary.json ]; do sleep 60; done
sleep 10
screen -X -S r6eval quit 2>/dev/null
pkill -f vllm_probe 2>/dev/null
pkill -f 'VLLM::EngineCore' 2>/dev/null
echo "semi done, finals skipped $(date)" >> logs/r6k_infer.log
