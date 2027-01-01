#!/bin/bash
set -u
cd /root/autodl-tmp/AIC_QWENVL
LOG=logs/overnight_semi.log
mkdir -p output/semi/two_stage output/r3 logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export AIC_BASE_MODEL=models/Qwen3.5-27B
VLLMPY=runtime_vllm/bin/python
HFPY=runtime35/bin/python
ADAPTER=models/qwen35-27b-sd-r1-all-r16/fold0/checkpoint-815
ST=output/semi/out_semi_local27b_sd_r1.jsonl
LF=output/semi/out_semi_local27b_fewshot_fullres.jsonl
E=output/semi/fused_semi_sd_r1_e.jsonl
ABV=output/semi/fused_semi_sd_r1_e_ABv.jsonl
ABVM=output/semi/fused_semi_sd_r1_e_ABvM.jsonl
SAMP=output/sampling/st_semi_n8.jsonl
say() { echo "[$(date -Is)] $*" | tee -a $LOG; }
has() { [ -s "$1" ]; }

gpu_clean() {
  pkill -f 'VLLM::EngineCore' 2>/dev/null; pkill -f 'multiprocessing.resource_tracker' 2>/dev/null
  sleep 5
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  say "  gpu_clean used=${used}MiB"
  if [ "$used" -gt 4000 ]; then say "  GPU NOT FREE -> ABORT"; exit 1; fi
}
say "=== RESTART s1-5 (lf chunked vLLM) ==="
gpu_clean
say "STEP1 lf fewshot vLLM (chunked, resumable)"
for attempt in 1 2 3; do
  n=$(wc -l < $LF 2>/dev/null || echo 0)
  [ "$n" -ge 5691 ] && break
  $VLLMPY p0/src/vllm_probe.py --mode sample --data-root data/semifinal --prompt-variant fewshot_rgb --exemplar-queries v7code/exemplars/queries/queries.json --exemplar-count 3 --exemplar-fullres --max-model-len 16384 --chunk-size 256 --limit 0 --out $LF --summary output/semi/lf.summary.json >> logs/semi_lf_vllm2.log 2>&1
  gpu_clean
  say "  lf attempt $attempt rows=$(wc -l < $LF 2>/dev/null || echo 0)"
done
n=$(wc -l < $LF 2>/dev/null || echo 0)
if [ "$n" -lt 5691 ]; then say "  lf incomplete -> ABORT"; exit 1; fi
say "STEP2 fuse e"
EFILE=$E
if has $LF && has $ST; then
  $VLLMPY v7code/src/fuse_exclusive.py --queries data/semifinal/queries/queries.json --pred st=$ST lf=$LF --base pairvote --vote-thr 0.3 --collide-thr 0.7 --output $E >> logs/semi_fuse.log 2>&1 || say '  fuse FAILED'
else
  say "  lf or st missing -> e := st"
fi
if ! has $E; then EFILE=$ST; fi
say "  EFILE=$EFILE"

say "STEP3 A/Bv/M"
gpu_clean
python3 v7code/src/build_ab_items.py --queries data/semifinal/queries/queries.json --out output/semi/enum_items.json >> logs/semi_abm.log 2>&1 || say '  build_ab_items FAILED'
if has output/semi/enum_items.json; then
  $HFPY v7code/src/two_stage.py --mode enum --items output/semi/enum_items.json --data-root data/semifinal --model-path models/Qwen3.5-27B --output output/semi/two_stage/enum_base.jsonl >> logs/semi_abm.log 2>&1 || say '  two_stage enum FAILED'
fi
if has $EFILE; then
  $HFPY v7code/src/two_stage.py --mode crop --stage1 $EFILE --data-root data/semifinal --model-path models/Qwen3.5-27B --adapter $ADAPTER --area-thr 0.003 --output output/semi/two_stage/crop_st.jsonl >> logs/semi_abm.log 2>&1 || say '  crop_st FAILED'
  $HFPY v7code/src/two_stage.py --mode crop --stage1 $EFILE --data-root data/semifinal --model-path models/Qwen3.5-27B --area-thr 0.003 --output output/semi/two_stage/crop_base.jsonl >> logs/semi_abm.log 2>&1 || say '  crop_base FAILED'
fi
$HFPY v7code/src/run_modality.py --mode rgb_ir --select thermal --data-root data/semifinal --model-path models/Qwen3.5-27B --output output/semi/two_stage/mod_rgb_ir_base.jsonl >> logs/semi_abm.log 2>&1 || say '  run_modality FAILED'

say "STEP4 apply_ab + apply_modality + zip"
CROPARGS=$(python3 -c "import os;print(' '.join(f'--crop {p}' if i==0 else f'--crop2 {p}' for i,p in enumerate([f for f in [\"output/semi/two_stage/crop_st.jsonl\",\"output/semi/two_stage/crop_base.jsonl\"] if os.path.exists(f)])))" 2>/dev/null)
ENUMARG=$(python3 -c "import os;print('--enum output/semi/two_stage/enum_base.jsonl' if os.path.exists('output/semi/two_stage/enum_base.jsonl') else '')" 2>/dev/null)
ITEMARG=$(python3 -c "import os;print('--items output/semi/enum_items.json' if os.path.exists('output/semi/enum_items.json') else '')" 2>/dev/null)
if has $EFILE; then
  $VLLMPY v7code/src/apply_ab.py $ITEMARG --stage1 $EFILE $ENUMARG $CROPARGS --vote-thr 0.5 --vote-mode mean --guard 0 --crop-rel all --out $ABV >> logs/semi_apply.log 2>&1 || say '  apply_ab FAILED'
fi
ROUTES=$ST
has $LF && ROUTES="$ST $LF"
if has $ABV && has output/semi/two_stage/mod_rgb_ir_base.jsonl; then
  $VLLMPY v7code/src/apply_modality.py --pred $ABV --mod output/semi/two_stage/mod_rgb_ir_base.jsonl --routes $ROUTES --agree 0.3 --out $ABVM >> logs/semi_apply.log 2>&1 || say '  apply_modality FAILED'
elif has $ABV; then
  cp $ABV $ABVM
  say "  mod missing -> ABVM := ABv"
fi
if has $ABVM; then
  $VLLMPY v7code/src/build_submission_api.py --data-root data/semifinal --queries queries/queries.json --jsonl $ABVM --output output/semi/submission_semi_sd_r1_e_ABvM.json --zip >> logs/semi_apply.log 2>&1 && $VLLMPY v7code/src/validate_submission.py output/semi/submission_semi_sd_r1_e_ABvM.zip --data-root data/semifinal >> logs/semi_apply.log 2>&1 || say '  submission/validate FAILED'
fi

say "STEP5 build r3_semi"
FINAL=$(for f in $ABVM $E $ST; do [ -s "$f" ] && { echo $f; break; }; done)
say "  FINAL=$FINAL"
LFARG=""
n=$(wc -l < "$LF" 2>/dev/null || echo 0)
if [ "$n" -ge 5691 ]; then LFARG="--lf $LF"; fi
python3 v7code/src/build_sd_r3_semi.py --data-root data/semifinal --abvm $FINAL $LFARG --samples $SAMP --out data/selfdistill/r3_semi.json >> logs/overnight_semi.log 2>&1 || say '  build_sd_r3_semi FAILED'

say "STOP after STEP5 (by request)"
