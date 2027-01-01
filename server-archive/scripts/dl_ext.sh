#!/bin/bash
cd /root/autodl-tmp/AIC_QWENVL
mkdir -p data/ext_rl
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_ENABLE_HF_TRANSFER=0
PY=runtime35/bin/python
LOG=logs/dl_ext.log
echo "[$(date -Is)] start" >> $LOG
$PY - >> $LOG 2>&1 <<'EOF'
from huggingface_hub import snapshot_download
for repo, pat in [("sunzc-sunny/RefDrone", None), ("IDEA-Research/HumanRef", None), ("IDEA-Research/HumanRef-CoT-45k", None)]:
    try:
        p = snapshot_download(repo_id=repo, repo_type="dataset", local_dir=f"data/ext_rl/{repo.split('/')[1]}",
                              max_workers=8, allow_patterns=pat)
        print("OK", repo, p, flush=True)
    except Exception as e:
        print("FAIL", repo, repr(e)[:300], flush=True)
EOF
echo "[$(date -Is)] done" >> $LOG
du -sh data/ext_rl/* >> $LOG
