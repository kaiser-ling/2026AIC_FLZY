#!/bin/bash
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HOME=/root/autodl-tmp/AIC_QWENVL/models/Qwen3-VL-32B-Instruct/.cache

cd /root/autodl-tmp/AIC_QWENVL/models/Qwen3-VL-32B-Instruct

# Remove incomplete files to let huggingface_hub re-download them properly
rm -f .cache/huggingface/download/*.incomplete

/root/autodl-tmp/AIC_QWENVL/env/bin/python -c "
from huggingface_hub import snapshot_download
import os

local_dir = '/root/autodl-tmp/AIC_QWENVL/models/Qwen3-VL-32B-Instruct'

snapshot_download(
    repo_id='Qwen/Qwen3-VL-32B-Instruct',
    local_dir=local_dir,
    resume_download=True,
    max_workers=4,
)
print('Download complete!')
" >> /root/autodl-tmp/AIC_QWENVL/logs/download_32b.log 2>&1

