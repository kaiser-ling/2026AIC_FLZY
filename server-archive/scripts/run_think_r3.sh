#!/bin/bash
set -u
cd /root/autodl-tmp/AIC_QWENVL
LOG=logs/think_r3.log
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export AIC_BASE_MODEL=models/Qwen3.5-27B
VLLMPY=runtime_vllm/bin/python
HFPY=runtime35/bin/python
say() { echo "[$(date -Is)] $*" | tee -a $LOG; }
gpu_clean() {
  pkill -f 'VLLM::EngineCore' 2>/dev/null; pkill -f 'multiprocessing.resource_tracker' 2>/dev/null
  sleep 5
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  say "  gpu_clean used=${used}MiB"
  if [ "$used" -gt 4000 ]; then say "  GPU NOT FREE -> ABORT"; exit 1; fi
}

say "waiting for init chain"
while pgrep -f run_init_v7.sh > /dev/null; do sleep 60; done
if ! grep -q "STOP after r3_all" logs/init_v7.log; then say "init chain did not finish cleanly -> ABORT"; exit 1; fi
gpu_clean

say "THINK1 base thinking on finals hard set (temp 0.6, 1 answer)"
$VLLMPY p0/src/vllm_probe.py --mode sample --data-root data/finals --only-ids output/think/hard_ids.json --enable-thinking --main-temperature 0.6 --max-new-tokens 4096 --limit 0 --chunk-size 512 --out output/think/finals_hard_think.jsonl --summary output/think/finals_hard_think.summary.json >> logs/think.log 2>&1 || say '  THINK1 FAILED'
gpu_clean
say "THINK2 base thinking pass@9 on 300 subset (main + 8 samples)"
$VLLMPY p0/src/vllm_probe.py --mode sample --data-root data/finals --only-ids output/think/sub300_ids.json --enable-thinking --main-temperature 0.6 --num-samples 8 --temperature 0.6 --top-p 0.95 --max-new-tokens 4096 --limit 0 --chunk-size 300 --out output/think/finals_sub300_think_n8.jsonl --summary output/think/finals_sub300_think_n8.summary.json >> logs/think.log 2>&1 || say '  THINK2 FAILED'
gpu_clean
say "THINK3 base non-thinking reference on hard set (vLLM greedy)"
$VLLMPY p0/src/vllm_probe.py --mode sample --data-root data/finals --only-ids output/think/hard_ids.json --limit 0 --out output/think/finals_hard_nothink.jsonl --summary output/think/finals_hard_nothink.summary.json >> logs/think.log 2>&1 || say '  THINK3 FAILED'
gpu_clean

say "TRAIN build r3_train"
python3 v7code/src/build_r3_train.py >> $LOG 2>&1 || { say '  build r3_train FAILED -> ABORT'; exit 1; }
say "TRAIN r3 (from base, 808 fold0 646 train / 162 val, 1 epoch)"
$HFPY v7code/src/train_lora_qwen35.py --data-root data/external/rgbdt_training_dataset/rgbdt_training_dataset --cv-file data/selfdistill/cv5_808.json --fold 0 --n-folds 5 --model-path models/Qwen3.5-27B --train-files /root/autodl-tmp/AIC_QWENVL/data/selfdistill/r3_train.json --output-root models/qwen35-27b-sd-r3-all-r16 --lora-scope all_linear --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 --learning-rate 1e-4 --warmup-steps 20 --epochs 1 --examples-per-epoch 0 --grad-accum 8 --pack-prob 1.0 --crop-prob 0.3 --sample-mode images --max-pixels 2088960 --eval-max-pixels 2088960 --save-every 300 --eval-every 600 --eval-limit 0 >> logs/train_sd_r3_all_r16.log 2>&1 || say '  TRAIN FAILED'
say "ALL DONE"
