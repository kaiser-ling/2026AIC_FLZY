#!/bin/bash
cd /root/autodl-tmp/AIC_QWENVL
echo "=== r6k distill train start ===" >> logs/train_sd_r6k.log
runtime35/bin/python p0/src/train_lora_qwen35.py --data-root data/external/rgbdt_training_dataset/rgbdt_training_dataset --cv-file data/selfdistill/cv5_808.json --fold 0 --n-folds 5 --model-path models/Qwen3.5-27B --train-files data/selfdistill/r6k_train.json --output-root models/qwen35-27b-sd-r6k-all-r16 --lora-scope all_linear --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 --learning-rate 1e-4 --warmup-steps 20 --epochs 1 --examples-per-epoch 0 --grad-accum 8 --pack-prob 1.0 --crop-prob 0.3 --sample-mode images --max-pixels 2088960 --eval-max-pixels 2088960 --save-every 300 --eval-every 600 --eval-limit 0 >> logs/train_sd_r6k.log 2>&1
echo "=== r6k train DONE ===" >> logs/train_sd_r6k.log
