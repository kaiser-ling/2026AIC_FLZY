#!/bin/bash
TRAIN=/root/autodl-tmp/AIC_QWENVL/data/external/rgbdt_training_dataset/rgbdt_training_dataset
for N in 1 6 9; do
  echo "[Tue Sep 22 08:17:14 CST 2026] === fewshot N= start ===" >> /root/autodl-tmp/AIC_QWENVL/logs/fewshot_n.log
  /root/autodl-tmp/AIC_QWENVL/runtime35/bin/python /root/autodl-tmp/AIC_QWENVL/p0/src/run_local_qwen35.py     --data-root  --queries queries/queries.json     --prompt-variant fewshot_rgb --exemplar-queries /queries/queries.json     --exemplar-fullres --exemplar-count      --output /root/autodl-tmp/AIC_QWENVL/output/local_qwen35_808_fewshot_n.jsonl     >> /root/autodl-tmp/AIC_QWENVL/logs/infer_fewshot_n.log 2>&1
  echo "[Tue Sep 22 08:17:14 CST 2026] === fewshot N= done ===" >> /root/autodl-tmp/AIC_QWENVL/logs/fewshot_n.log
done
