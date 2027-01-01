#!/bin/bash
# 半决赛本地候选源的 vLLM 推理命令（产出 数据与中间结果/ 中对应 jsonl）。在复现包根目录执行：
#   bash code/scripts/infer_semi_vllm.sh [r3|r5|st|lf|q35|q36|think|all]
# vLLM 独立环境（vllm 0.32.0 / torch 2.13+cu130），每路结束后清理残留 EngineCore 进程释放显存。
set -uo pipefail
VPY=${VPY:-python}
BASE=${BASE:-models/Qwen3.5-27B}
Q36=${Q36:-models/Qwen3.6-27B-FP8}
DR=${DR:-data/semifinal}
L=LoRA权重
O=output/semi
mkdir -p $O
clean() { pkill -f 'VLLM::[E]ngineCore' 2>/dev/null; sleep 5; }
run() { $VPY code/vllm_probe.py --mode sample --data-root $DR --limit 0 "$@"; clean; }

job() {
  case "$1" in
    r3)    run --model-path $BASE --adapter $L/sd_r3_ck1045 --out $O/out_semi_sd_r3.jsonl ;;
    r5)    run --model-path $BASE --adapter $L/sd_r5_ck1070 --out $O/r5_semi_nothink.jsonl ;;
    st)    run --model-path $BASE --adapter $L/sd_r1_ck815 --num-samples 8 --temperature 0.7 --top-p 0.95 \
             --seed 1234 --out $O/st_semi_n8.jsonl ;;
    lf)    run --model-path $BASE --prompt-variant fewshot_rgb \
             --exemplar-queries 数据与中间结果/fewshot_exemplars/queries/queries.json --exemplar-count 3 \
             --exemplar-fullres --max-model-len 16384 --out $O/out_semi_fewshot.jsonl ;;
    q35)   run --model-path $BASE --main-temperature 0.0 --max-new-tokens 96 --chunk-size 512 \
             --out $O/semi_q35_base.jsonl ;;
    q36)   run --model-path $Q36 --main-temperature 0.0 --max-new-tokens 96 --chunk-size 512 \
             --out $O/semi_q36_base.jsonl ;;
    think) run --model-path $BASE --adapter $L/think_cs1_ck100 --enable-thinking --main-temperature 0.0 \
             --max-new-tokens 2048 --only-ids 数据与中间结果/hard_ids_semifinal.json --full-raws --chunk-size 512 \
             --out $O/cs1_semifinal_think.jsonl ;;
    *) echo "unknown: $1" >&2; return 1 ;;
  esac
}

if [ "${1:-all}" = all ]; then
  for j in r3 r5 st lf q35 q36 think; do job $j; done
else
  job "$1"
fi
