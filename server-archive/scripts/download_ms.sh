#!/bin/bash

MODEL_DIR="/root/autodl-tmp/AIC_QWENVL/models/Qwen3-VL-32B-Instruct"
LOG="/root/autodl-tmp/AIC_QWENVL/logs/download_32b.log"

echo "[$(date)] Starting ModelScope download..." >> "$LOG"

/root/autodl-tmp/AIC_QWENVL/env/bin/python << 'PYEOF' >> "$LOG" 2>&1
import os
import sys
from modelscope.hub.snapshot_download import snapshot_download as ms_snapshot_download

model_dir = '/root/autodl-tmp/AIC_QWENVL/models/Qwen3-VL-32B-Instruct'

print(f"[INFO] Downloading Qwen3-VL-32B-Instruct from ModelScope to {model_dir}")
print(f"[INFO] Existing files will be skipped (resume mode)")

try:
    result = ms_snapshot_download(
        model_id='Qwen/Qwen3-VL-32B-Instruct',
        local_dir=model_dir,
    )
    print(f"[DONE] Download complete! Path: {result}")
except Exception as e:
    print(f"[ERROR] ModelScope download failed: {e}")
    import traceback
    traceback.print_exc()
PYEOF

echo "[$(date)] Script finished." >> "$LOG"

