#!/bin/bash
# V 补丁（大小脑协同）半决赛流程：GLM 初审 -> 文字反馈改写 query -> r3 学生 vLLM 重画 -> GLM 复审 -> 门控替换。
# 需环境变量 SILICONFLOW_API_KEY（逗号分隔可轮换）。在复现包根目录执行：bash code/scripts/vpatch_semi.sh
set -euo pipefail
PY=${VPY:-python}
DR=${DR:-data/semifinal}
BASE_BOXES=${BASE_BOXES:-数据与中间结果/fused_semi_sd_r3_e_ABvM.jsonl}
MODEL=zai-org/GLM-5.3-Flash
EXTRA='{"thinking_budget":2048}'
O=output/vpatch
mkdir -p $O
$PY code/vpatch.py verify --data-root $DR --boxes $BASE_BOXES --out $O/v1_semi.jsonl --model $MODEL --workers 6 --extra "$EXTRA"
$PY code/vpatch.py fbq --data-root $DR --verify $O/v1_semi.jsonl --out $DR/queries/queries_vp_semi.json
$PY code/vllm_probe.py --mode sample --data-root $DR --queries queries/queries_vp_semi.json \
  --adapter LoRA权重/sd_r3_ck1045 --limit 0 --out $O/fb_semi_r3.jsonl
pkill -f 'VLLM::[E]ngineCore' 2>/dev/null || true
$PY code/vpatch.py verify --data-root $DR --boxes $O/fb_semi_r3.jsonl --out $O/v2_semi.jsonl --model $MODEL --workers 6 --extra "$EXTRA"
$PY code/vpatch.py apply --base $BASE_BOXES --verify $O/v1_semi.jsonl --new $O/fb_semi_r3.jsonl \
  --verify2 $O/v2_semi.jsonl --out $O/patched_semi.jsonl
