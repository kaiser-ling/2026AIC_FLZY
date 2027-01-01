#!/bin/bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/autodl-tmp/AIC_QWENVL/models/Qwen3-VL-32B-Instruct/.cache

# Clear any lock files
rm -f /root/autodl-tmp/AIC_QWENVL/models/Qwen3-VL-32B-Instruct/.cache/huggingface/download/*.lock

echo "[$(date)] Starting download via hf-mirror.com..."

/root/autodl-tmp/AIC_QWENVL/env/bin/python << 'PYEOF'
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from huggingface_hub import snapshot_download

local_dir = '/root/autodl-tmp/AIC_QWENVL/models/Qwen3-VL-32B-Instruct'

try:
    result = snapshot_download(
        repo_id='Qwen/Qwen3-VL-32B-Instruct',
        local_dir=local_dir,
        max_workers=4,
    )
    print(f"[DONE] Download complete! Files at: {result}")
except Exception as e:
    print(f"[ERROR] Download failed: {e}")
    import traceback
    traceback.print_exc()
PYEOF

echo "[$(date)] Script finished."

