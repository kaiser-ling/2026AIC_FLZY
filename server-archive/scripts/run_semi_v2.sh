#!/bin/bash
set -u
cd /root/autodl-tmp/AIC_QWENVL
LOG=logs/semi_v2.log
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export AIC_BASE_MODEL=models/Qwen3.5-27B
VLLMPY=runtime_vllm/bin/python
HFPY=runtime35/bin/python
CK=models/qwen35-27b-sd-r3-all-r16/fold0/checkpoint-1045
DR=data/semifinal
O=output/semi_v2
mkdir -p $O/two_stage
ST=$O/out_semi_sd_r3.jsonl
LF=output/semi/out_semi_local27b_fewshot_fullres.jsonl
E=$O/fused_semi_sd_r3_e.jsonl
ITEMS=output/semi/enum_items.json
ENUM=output/semi/two_stage/enum_base.jsonl
MOD=output/semi/two_stage/mod_rgb_ir_base.jsonl
say() { echo "[$(date -Is)] $*" | tee -a $LOG; }
has() { [ -s "$1" ]; }
gpu_clean() {
  pkill -f 'VLLM::[E]ngineCore' 2>/dev/null; pkill -f 'multiprocessing.resource_[t]racker' 2>/dev/null
  sleep 5
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  say "  gpu_clean used=${used}MiB"
  if [ "$used" -gt 4000 ]; then say "  GPU NOT FREE -> ABORT"; exit 1; fi
}
say "waiting for r3 eval"
while pgrep -f 'run_r3_[e]val' > /dev/null; do sleep 30; done
gpu_clean
say "STEP1 r3 st on semifinal"
for attempt in 1 2; do
  n=$(wc -l < $ST 2>/dev/null || echo 0); [ "$n" -ge 5691 ] && break
  $VLLMPY p0/src/vllm_probe.py --mode sample --data-root $DR --adapter $CK --limit 0 --out $ST --summary $O/out_semi_sd_r3.summary.json >> logs/semi_v2_st.log 2>&1
  gpu_clean
done
n=$(wc -l < $ST 2>/dev/null || echo 0); [ "$n" -ge 5691 ] || { say "st incomplete -> ABORT"; exit 1; }
say "STEP2 fuse e (r3 + lf)"
$VLLMPY v7code/src/fuse_exclusive.py --queries $DR/queries/queries.json --pred st=$ST lf=$LF --base pairvote --vote-thr 0.3 --collide-thr 0.7 --output $E >> logs/semi_v2_apply.log 2>&1 || { say "fuse FAILED -> ABORT"; exit 1; }
say "STEP3 Bv crops (r3 student + base) on new e"
$HFPY v7code/src/two_stage.py --mode crop --stage1 $E --data-root $DR --model-path models/Qwen3.5-27B --adapter $CK --area-thr 0.003 --output $O/two_stage/crop_st.jsonl >> logs/semi_v2_abm.log 2>&1 || say '  crop_st FAILED'
$HFPY v7code/src/two_stage.py --mode crop --stage1 $E --data-root $DR --model-path models/Qwen3.5-27B --area-thr 0.003 --output $O/two_stage/crop_base.jsonl >> logs/semi_v2_abm.log 2>&1 || say '  crop_base FAILED'
say "STEP4 apply + zip"
$VLLMPY v7code/src/apply_ab.py --items $ITEMS --stage1 $E --enum $ENUM --crop $O/two_stage/crop_st.jsonl --crop2 $O/two_stage/crop_base.jsonl --vote-thr 0.5 --vote-mode mean --guard 0 --crop-rel all --out $O/fused_semi_sd_r3_e_ABv.jsonl >> logs/semi_v2_apply.log 2>&1 || say '  apply_ab FAILED'
$VLLMPY v7code/src/apply_modality.py --pred $O/fused_semi_sd_r3_e_ABv.jsonl --mod $MOD --routes $ST $LF --agree 0.3 --out $O/fused_semi_sd_r3_e_ABvM.jsonl >> logs/semi_v2_apply.log 2>&1 || say '  apply_modality FAILED'
$VLLMPY v7code/src/build_submission_api.py --data-root $DR --queries queries/queries.json --jsonl $O/fused_semi_sd_r3_e_ABvM.jsonl --output $O/submission_semi_sd_r3_e_ABvM.json --zip >> logs/semi_v2_apply.log 2>&1 || say '  zip FAILED'
$VLLMPY v7code/src/validate_submission.py $O/submission_semi_sd_r3_e_ABvM.json --data-root $DR >> logs/semi_v2_apply.log 2>&1 && say "  VALID" || say '  validate FAILED'
say "SEMI V2 DONE"
