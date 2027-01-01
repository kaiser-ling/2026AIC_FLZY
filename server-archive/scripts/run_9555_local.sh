#!/bin/bash
set -x
echo "[Sat Sep 19 23:44:04 CST 2026] === 9555 fewshot fullres start ===" >> /root/autodl-tmp/AIC_QWENVL/logs/run_9555_local.log
/root/autodl-tmp/AIC_QWENVL/runtime35/bin/python /root/autodl-tmp/AIC_QWENVL/p0/src/run_local_qwen35.py --data-root /root/autodl-tmp/AIC_QWENVL/data/initial_round --queries queries/queries.json --prompt-variant fewshot_rgb --exemplar-queries /root/autodl-tmp/AIC_QWENVL/data/external/rgbdt_training_dataset/rgbdt_training_dataset/queries/queries.json --exemplar-fullres --output /root/autodl-tmp/AIC_QWENVL/output/local_qwen35_9555_fewshot_fullres.jsonl >> /root/autodl-tmp/AIC_QWENVL/logs/infer_9555_fewshot.log 2>&1
echo "[Sat Sep 19 23:44:04 CST 2026] === 9555 rgbonly start ===" >> /root/autodl-tmp/AIC_QWENVL/logs/run_9555_local.log
/root/autodl-tmp/AIC_QWENVL/runtime35/bin/python /root/autodl-tmp/AIC_QWENVL/p0/src/run_local_qwen35.py --data-root /root/autodl-tmp/AIC_QWENVL/data/initial_round --queries queries/queries.json --prompt-variant rgbonly --output /root/autodl-tmp/AIC_QWENVL/output/local_qwen35_9555_rgbonly.jsonl >> /root/autodl-tmp/AIC_QWENVL/logs/infer_9555_rgbonly.log 2>&1
echo "[Sat Sep 19 23:44:04 CST 2026] === all done ===" >> /root/autodl-tmp/AIC_QWENVL/logs/run_9555_local.log
