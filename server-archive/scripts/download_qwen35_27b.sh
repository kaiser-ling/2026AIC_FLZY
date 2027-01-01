#!/bin/bash
LOG="/root/autodl-tmp/AIC_QWENVL/logs/download_qwen35_27b.log"
echo "[$(date)] Starting ModelScope download of Qwen/Qwen3.5-27B" >> "$LOG"
/root/autodl-tmp/AIC_QWENVL/env/bin/python << 'PYEOF' >> "$LOG" 2>&1
import traceback

from modelscope.hub.snapshot_download import snapshot_download as ms_snapshot_download

model_dir = '/root/autodl-tmp/AIC_QWENVL/models/Qwen3.5-27B'
print(f"[INFO] Downloading Qwen/Qwen3.5-27B from ModelScope to {model_dir}")
print("[INFO] Existing files will be skipped (resume mode)")
try:
    result = ms_snapshot_download(
        model_id='Qwen/Qwen3.5-27B',
        local_dir=model_dir,
    )
    print(f"[DONE] Download complete! Path: {result}")
except Exception as e:
    print(f"[ERROR] ModelScope download failed: {e}")
    traceback.print_exc()
PYEOF
echo "[$(date)] Script finished." >> "$LOG"
