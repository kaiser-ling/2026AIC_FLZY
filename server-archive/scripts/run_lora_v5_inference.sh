#!/bin/bash
cd /root/autodl-tmp/AIC_QWENVL/p0/src
export LORA_V5_PATH="/root/autodl-tmp/AIC_QWENVL/models/qwen3vl-8b-grounding-lora-v5/best"

/root/autodl-tmp/AIC_QWENVL/runtime/bin/python -c "
import sys
sys.path.insert(0, '/root/autodl-tmp/AIC_QWENVL/p0/src')
import os
os.environ['LORA_PATH'] = '/root/autodl-tmp/AIC_QWENVL/models/qwen3vl-8b-grounding-lora-v5/best'

# Monkey-patch the LORA_PATH before importing
import run_direct_lora
run_direct_lora.LORA_PATH = '/root/autodl-tmp/AIC_QWENVL/models/qwen3vl-8b-grounding-lora-v5/best'

import sys
sys.argv = ['run_direct_lora.py', '--output', '/root/autodl-tmp/AIC_QWENVL/p0/outputs/direct_lora_v5.jsonl', '--batch-size', '16']
run_direct_lora.main()
"

