#!/bin/bash
cd /root/autodl-tmp/AIC_QWENVL
while ! grep -q "r5 infer DONE" logs/r5_infer.log 2>/dev/null; do sleep 60; done
sleep 5
echo "=== r5r32 train start ===" >> logs/train_sd_r5r32.log
runtime35/bin/python p0/src/train_lora_qwen35.py --data-root data/external/rgbdt_training_dataset/rgbdt_training_dataset --cv-file data/selfdistill/cv5_808.json --fold 0 --n-folds 5 --model-path models/Qwen3.5-27B --train-files data/selfdistill/r5_train.json --output-root models/qwen35-27b-sd-r5r32-all --lora-scope all_linear --lora-r 32 --lora-alpha 64 --lora-dropout 0.05 --learning-rate 1e-4 --warmup-steps 20 --epochs 1 --examples-per-epoch 0 --grad-accum 8 --pack-prob 1.0 --crop-prob 0.3 --sample-mode images --max-pixels 2088960 --eval-max-pixels 2088960 --save-every 300 --eval-every 600 --eval-limit 0 >> logs/train_sd_r5r32.log 2>&1
echo "=== r5r32 train DONE ===" >> logs/train_sd_r5r32.log
python3 p0/src/eval_r5r32.py >> logs/r5r32_infer.log 2>&1
echo "r5r32 infer DONE" >> logs/r5r32_infer.log
