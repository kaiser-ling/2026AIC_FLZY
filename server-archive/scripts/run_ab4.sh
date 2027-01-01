#!/bin/bash
cd /root/autodl-tmp/AIC_QWENVL
echo "[$(date)] ab4 waiting for crop base" >> logs/ab4.log
while pgrep -f "two_stage.py --mode crop" > /dev/null; do sleep 60; done
echo "[$(date)] modality runs start" >> logs/ab4.log
for cfg in "ir thermal" "rgb_ir thermal" "rgb_depth depth"; do
  set -- $cfg
  runtime35/bin/python p0/src/run_modality.py --data-root data/finals --mode $1 --select $2 --output output/ab/mod_${1}_base.jsonl > logs/mod_${1}_base.log 2>&1
  echo "[$(date)] mod $1 done rc=$?" >> logs/ab4.log
done
echo "[$(date)] ab4 all done" >> logs/ab4.log
