#!/bin/bash
set -e

MODEL_DIR="/root/autodl-tmp/AIC_QWENVL/models/Qwen3-VL-32B-Instruct"
BASE_URL="https://hf-mirror.com/Qwen/Qwen3-VL-32B-Instruct/resolve/main"
LOG="/root/autodl-tmp/AIC_QWENVL/logs/download_32b.log"

# Clear stale cache
rm -f "$MODEL_DIR/.cache/huggingface/download/"*.lock
rm -f "$MODEL_DIR/.cache/huggingface/download/"*.incomplete

echo "[$(date)] Starting wget-based download..." >> "$LOG"

# Files to download (missing safetensors + other needed files)
FILES=(
    "model-00001-of-00014.safetensors"
    "model-00003-of-00014.safetensors"
    "model-00006-of-00014.safetensors"
    "model-00007-of-00014.safetensors"
    "model-00008-of-00014.safetensors"
    "model-00009-of-00014.safetensors"
    "model-00010-of-00014.safetensors"
    "model-00011-of-00014.safetensors"
    "model-00012-of-00014.safetensors"
    "model-00013-of-00014.safetensors"
    "model-00014-of-00014.safetensors"
    "model.safetensors.index.json"
    "tokenizer.json"
    "tokenizer_config.json"
    "preprocessor_config.json"
    "vocab.json"
    "video_preprocessor_config.json"
    "configuration.json"
)

cd "$MODEL_DIR"

for f in "${FILES[@]}"; do
    if [ -f "$f" ]; then
        echo "[$(date)] SKIP: $f already exists" >> "$LOG"
        continue
    fi
    echo "[$(date)] Downloading: $f" >> "$LOG"
    wget -c --tries=10 --timeout=60 --waitretry=5 -q --show-progress \
        "$BASE_URL/$f" -O "$f" >> "$LOG" 2>&1
    if [ $? -eq 0 ]; then
        echo "[$(date)] DONE: $f" >> "$LOG"
    else
        echo "[$(date)] FAILED: $f" >> "$LOG"
    fi
done

echo "[$(date)] All downloads finished!" >> "$LOG"

