#!/bin/bash
set -u
cd /root/autodl-tmp/AIC_QWENVL
LOG=logs/init_v7.log
mkdir -p output/init/two_stage logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export AIC_BASE_MODEL=models/Qwen3.5-27B
VLLMPY=runtime_vllm/bin/python
HFPY=runtime35/bin/python
ADAPTER=models/qwen35-27b-sd-r1-all-r16/fold0/checkpoint-815
DR=data/initial_round
NQ=9555
SAMP=output/sampling/st_init_n8.jsonl
LF=output/local_qwen35_9555_fewshot_fullres.jsonl
E=output/init/fused_init_sd_r1_e.jsonl
ITEMS=output/init/enum_items.json
TS=output/init/two_stage
ABV=output/init/fused_init_sd_r1_e_ABv.jsonl
ABVM=output/init/fused_init_sd_r1_e_ABvM.jsonl
say() { echo "[$(date -Is)] $*" | tee -a $LOG; }
has() { [ -s "$1" ]; }
gpu_clean() {
  pkill -f 'VLLM::EngineCore' 2>/dev/null; pkill -f 'multiprocessing.resource_tracker' 2>/dev/null
  sleep 5
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  say "  gpu_clean used=${used}MiB"
  if [ "$used" -gt 4000 ]; then say "  GPU NOT FREE -> ABORT"; exit 1; fi
}

say "=== INIT V7 START ==="
gpu_clean
say "STEP0 st sampling (greedy + 8) on initial_round"
for attempt in 1 2 3; do
  n=$(wc -l < $SAMP 2>/dev/null || echo 0)
  [ "$n" -ge $NQ ] && break
  $VLLMPY p0/src/vllm_probe.py --mode sample --data-root $DR --adapter $ADAPTER --limit 0 --num-samples 8 --temperature 0.7 --top-p 0.95 --seed 1234 --chunk-size 256 --out $SAMP --summary output/sampling/st_init_n8.summary.json >> logs/sampling_init.log 2>&1
  gpu_clean
  say "  sampling attempt $attempt rows=$(wc -l < $SAMP 2>/dev/null || echo 0)"
done
n=$(wc -l < $SAMP 2>/dev/null || echo 0)
if [ "$n" -lt $NQ ]; then say "  sampling incomplete -> ABORT"; exit 1; fi

say "STEP1 fuse e (st greedy from samples + HF lf)"
$VLLMPY v7code/src/fuse_exclusive.py --queries $DR/queries/queries.json --pred st=$SAMP lf=$LF --base pairvote --vote-thr 0.3 --collide-thr 0.7 --output $E >> logs/init_fuse.log 2>&1 || { say '  fuse FAILED -> ABORT'; exit 1; }

say "STEP2 A/Bv/M"
gpu_clean
python3 v7code/src/build_ab_items.py --queries $DR/queries/queries.json --out $ITEMS >> logs/init_abm.log 2>&1 || say '  build_ab_items FAILED'
has $ITEMS && { $HFPY v7code/src/two_stage.py --mode enum --items $ITEMS --data-root $DR --model-path models/Qwen3.5-27B --output $TS/enum_base.jsonl >> logs/init_abm.log 2>&1 || say '  enum FAILED'; }
$HFPY v7code/src/two_stage.py --mode crop --stage1 $E --data-root $DR --model-path models/Qwen3.5-27B --adapter $ADAPTER --area-thr 0.003 --output $TS/crop_st.jsonl >> logs/init_abm.log 2>&1 || say '  crop_st FAILED'
$HFPY v7code/src/two_stage.py --mode crop --stage1 $E --data-root $DR --model-path models/Qwen3.5-27B --area-thr 0.003 --output $TS/crop_base.jsonl >> logs/init_abm.log 2>&1 || say '  crop_base FAILED'
$HFPY v7code/src/run_modality.py --mode rgb_ir --select thermal --data-root $DR --model-path models/Qwen3.5-27B --output $TS/mod_rgb_ir_base.jsonl >> logs/init_abm.log 2>&1 || say '  run_modality FAILED'

say "STEP3 apply_ab + apply_modality"
ARGS=""
has $ITEMS && has $TS/enum_base.jsonl && ARGS="--items $ITEMS --enum $TS/enum_base.jsonl"
has $TS/crop_st.jsonl && ARGS="$ARGS --crop $TS/crop_st.jsonl"
has $TS/crop_base.jsonl && ARGS="$ARGS --crop2 $TS/crop_base.jsonl"
$VLLMPY v7code/src/apply_ab.py --stage1 $E $ARGS --vote-thr 0.5 --vote-mode mean --guard 0 --crop-rel all --out $ABV >> logs/init_apply.log 2>&1 || say '  apply_ab FAILED'
if has $ABV && has $TS/mod_rgb_ir_base.jsonl; then
  $VLLMPY v7code/src/apply_modality.py --pred $ABV --mod $TS/mod_rgb_ir_base.jsonl --routes $SAMP $LF --agree 0.3 --out $ABVM >> logs/init_apply.log 2>&1 || say '  apply_modality FAILED'
elif has $ABV; then cp $ABV $ABVM; say "  mod missing -> ABVM := ABv"; fi

say "STEP4 build r3_init + merge r3_all"
FINAL=$(for f in $ABVM $ABV $E; do [ -s "$f" ] && { echo $f; break; }; done)
say "  FINAL=$FINAL"
python3 v7code/src/build_sd_r3_semi.py --data-root $DR --dataset I --dup 1 --abvm $FINAL --lf $LF --samples $SAMP --out data/selfdistill/r3_init.json >> $LOG 2>&1 || { say '  build r3_init FAILED'; exit 1; }
python3 - >> $LOG 2>&1 <<'EOF'
import json
out = {}
for f in ['data/selfdistill/r3_semi.json', 'data/selfdistill/r3_finals.json', 'data/selfdistill/r3_init.json']:
    d = json.load(open(f))
    assert not set(d) & set(out), f
    out.update(d)
    print(f, len(d))
json.dump(out, open('data/selfdistill/r3_all.json', 'w'), ensure_ascii=False, indent=1)
print('r3_all', len(out))
EOF
say "STOP after r3_all (no training)"
