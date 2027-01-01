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

say "STEP0 resume semi sampling"
for i in 1 2; do
  $VLLMPY p0/src/vllm_probe.py --mode sample --data-root data/semifinal --adapter $ADAPTER --limit 0 --num-samples 8 --temperature 0.7 --top-p 0.95 --seed 1234 --out $SAMP --summary output/sampling/st_semi_n8.summary.json >> logs/sampling_semi.log 2>&1
  n=$(wc -l < $SAMP 2>/dev/null || echo 0)
  say "  sampling attempt $i rows=$n"
  [ "$n" -ge 5691 ] && break
done

say "STEP1 lf fewshot vLLM"
n=$(wc -l < $LF 2>/dev/null || echo 0)
if [ "$n" -lt 5691 ]; then rm -f $LF;
  $VLLMPY p0/src/vllm_probe.py --mode sample --data-root data/semifinal --prompt-variant fewshot_rgb --exemplar-queries v7code/exemplars/queries/queries.json --exemplar-count 3 --exemplar-fullres --max-model-len 16384 --limit 0 --out $LF --summary output/semi/lf.summary.json >> logs/semi_lf_vllm.log 2>&1
fi
n=$(wc -l < $LF 2>/dev/null || echo 0)
if [ "$n" -lt 5691 ]; then rm -f $LF;
  say "  vllm lf failed/absent -> HF fallback"
  $HFPY v7code/src/run_local_qwen35.py --data-root data/semifinal --queries queries/queries.json --prompt-variant fewshot_rgb --exemplar-queries v7code/exemplars/queries/queries.json --exemplar-count 3 --exemplar-fullres --output $LF >> logs/semi_lf_hf.log 2>&1 || say '  HF lf FAILED'
fi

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

say "STEP6 train r3"
$HFPY v7code/src/train_lora_qwen35.py --data-root data/external/rgbdt_training_dataset/rgbdt_training_dataset --holdout-all --model-path models/Qwen3.5-27B --train-files data/selfdistill/r2_eab.json data/selfdistill/r3_semi.json --output-root models/qwen35-27b-sd-r3-all-r16 --lora-scope all_linear --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 --learning-rate 1e-4 --warmup-steps 20 --epochs 2 --examples-per-epoch 0 --grad-accum 8 --pack-prob 1.0 --crop-prob 0.3 --sample-mode images --max-pixels 2088960 --eval-max-pixels 2088960 --save-every 300 --eval-every 600 --eval-limit 0 >> logs/train_sd_r3_all_r16.log 2>&1 || say '  train FAILED'

say "STEP7 r3 inference"
CKPT=$(ls -d models/qwen35-27b-sd-r3-all-r16/fold0/checkpoint-* 2>/dev/null | sort -V | tail -1)
say "  ckpt=$CKPT"
if [ -n "$CKPT" ]; then
  $VLLMPY p0/src/vllm_probe.py --mode sample --data-root data/semifinal --adapter $CKPT --limit 0 --out output/r3/out_semi_sd_r3.jsonl --summary output/r3/out_semi_sd_r3.summary.json >> logs/r3_infer.log 2>&1 || say '  r3 semi infer FAILED'
  $VLLMPY p0/src/vllm_probe.py --mode sample --data-root data/finals --adapter $CKPT --limit 0 --out output/r3/out_finals_sd_r3.jsonl --summary output/r3/out_finals_sd_r3.summary.json >> logs/r3_infer.log 2>&1 || say '  r3 finals infer FAILED'
  $VLLMPY p0/src/vllm_probe.py --mode sample --data-root data/external/rgbdt_training_dataset/rgbdt_training_dataset --adapter $CKPT --limit 0 --out output/r3/out_808_sd_r3.jsonl --summary output/r3/out_808_sd_r3.summary.json >> logs/r3_infer.log 2>&1 || say '  r3 808 infer FAILED'
  has output/r3/out_808_sd_r3.jsonl && $VLLMPY v7code/src/evaluate_committee.py --gt data/external/rgbdt_training_dataset/rgbdt_training_dataset/queries/queries.json --pred r3=output/r3/out_808_sd_r3.jsonl >> logs/r3_infer.log 2>&1 || say '  r3 808 eval FAILED'
fi
say "ALL DONE"
