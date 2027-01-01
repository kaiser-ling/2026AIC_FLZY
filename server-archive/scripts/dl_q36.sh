cd /root/autodl-tmp/AIC_QWENVL
mkdir -p models/Qwen3.6-27B-FP8 logs
env/bin/python - <<'PYEOF' >> logs/download_q36.log 2>&1
import time
from modelscope.hub.snapshot_download import snapshot_download as ms_snapshot_download
t0 = time.time()
print(f"[INFO] start download Qwen/Qwen3.6-27B-FP8", flush=True)
try:
    result = ms_snapshot_download(
        model_id="Qwen/Qwen3.6-27B-FP8",
        local_dir="/root/autodl-tmp/AIC_QWENVL/models/Qwen3.6-27B-FP8",
    )
    print(f"[DONE] path={result} elapsed={time.time()-t0:.0f}s", flush=True)
except Exception as e:
    print(f"[ERROR] {type(e).__name__}: {e}", flush=True)
PYEOF
echo "[$(date)] download script exit" >> logs/download_q36.log
