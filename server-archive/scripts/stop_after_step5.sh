#!/bin/bash
# Stop run_overnight_semi.sh (pid 30679) as soon as it reaches STEP6 (user: only run through step 5).
cd /root/autodl-tmp/AIC_QWENVL
while kill -0 30679 2>/dev/null; do
  if grep -q "STEP6 train r3" logs/overnight_semi.log; then
    kill -TERM 30679 2>/dev/null
    pkill -TERM -f "v7code/src/train_lora_qwen35.py" 2>/dev/null
    sleep 20
    pkill -KILL -f "v7code/src/train_lora_qwen35.py" 2>/dev/null
    echo "[$(date -Is)] STOPPED after STEP5 by stop_after_step5.sh (user request)" >> logs/overnight_semi.log
    exit 0
  fi
  sleep 5
done
