#!/bin/bash
# 各代 LoRA 学生的实际训练命令（与提交版本所用权重一致）。在复现包根目录执行：
#   bash code/scripts/train_lora.sh r1|r3|r5|cs1
# 目录约定（见 README「上游管线复现」）：
#   models/Qwen3.5-27B                  基座
#   data/external_808/                  有标注集（808 条，由开源 RGBDT500 处理得到，含 queries/queries.json）
#   data/{initial_round,finals,semifinal} 及 *_os 软链（过采样别名）
#   data/selfdistill/                   伪标签训练集（公开版未包含，见 README）
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
HFPY=${HFPY:-python}
BASE=${BASE:-models/Qwen3.5-27B}
D808=${D808:-data/external_808}
SD=data/selfdistill
COMMON="--model-path $BASE --lora-scope all_linear --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
  --learning-rate 1e-4 --warmup-steps 20 --examples-per-epoch 0 --grad-accum 8 \
  --pack-prob 1.0 --crop-prob 0.3 --sample-mode images --max-pixels 2088960 --eval-max-pixels 2088960 --eval-limit 0"

case "${1:?r1|r3|r5|cs1}" in
  r1)  # 第 1 代：初赛+复赛 lf/lr 双路一致（IoU>=0.7）伪标签，2 epoch -> checkpoint-815
    $HFPY code/train_lora_qwen35.py --data-root $D808 --holdout-all \
      --train-files $SD/r1_iou70.json --output-root models/qwen35-27b-sd-r1-all-r16 \
      $COMMON --epochs 2 --save-every 204 --eval-every 408 ;;
  r3)  # 第 2 代：三赛段 V7 管线高共识伪标签 18172 条（半决赛与补丁来源样本经 *_os 别名过采样，共 27578 条），1 epoch -> checkpoint-1045
    $HFPY code/train_lora_qwen35.py --data-root $D808 --cv-file $SD/cv5_808.json --fold 0 --n-folds 5 \
      --train-files $SD/r3_train.json --output-root models/qwen35-27b-sd-r3-all-r16 \
      $COMMON --epochs 1 --save-every 300 --eval-every 600 ;;
  r5)  # 第 3 代：半决赛 R7 规则选派输出 + 复赛 V3 + 初赛 r3（30554 条），1 epoch -> checkpoint-1070
    $HFPY code/train_lora_qwen35.py --data-root $D808 --cv-file $SD/cv5_808.json --fold 0 --n-folds 5 \
      --train-files $SD/r5_train.json --output-root models/qwen35-27b-sd-r5-all-r16 \
      $COMMON --epochs 1 --save-every 300 --eval-every 600 ;;
  cs1) # 慢思考冷启动：从 r3 续训，1202 条短思考链，1 epoch，提交使用 checkpoint-100
    $HFPY code/train_lora_qwen35.py --data-root $D808 --cv-file $SD/cv5_808.json --fold 0 --n-folds 5 \
      --model-path $BASE --output-root models/qwen35-27b-think-cs1 \
      --think-traces $SD/coldstart_think_v1.jsonl --init-adapter LoRA权重/sd_r3_ck1045 \
      --lora-scope all_linear --learning-rate 5e-5 --warmup-steps 10 --epochs 1 \
      --examples-per-epoch 0 --grad-accum 8 --max-pixels 2088960 --eval-max-pixels 2088960 --save-every 50 ;;
  *) echo "unknown: $1" >&2; exit 1 ;;
esac
