#!/bin/bash
# A: V-patch round 2 (base redraw of flagged-but-not-replaced, GLM re-verify)
# B: GLM-verify initial-round pseudo-labels -> r4_train.json -> train r4 -> r4 finals inference
set -u
cd /root/autodl-tmp/AIC_QWENVL
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export AIC_BASE_MODEL=models/Qwen3.5-27B
PY=runtime_vllm/bin/python
HFPY=runtime35/bin/python
MODEL=zai-org/GLM-5.3-Flash
EXTRA='{"thinking_budget":2048}'
VP=output/vpatch
LOG=logs/ab_r4.log
mkdir -p $VP output/r4 logs
say() { echo "[$(date -Is)] $*" | tee -a $LOG; }
gpu_clean() {
  pkill -f 'VLLM::[E]ngineCore' 2>/dev/null; pkill -f 'multiprocessing.resource_tracker' 2>/dev/null; sleep 5
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  say "  gpu_clean used=${used}MiB"; [ "$used" -gt 4000 ] && { say "GPU NOT FREE -> ABORT"; exit 1; }
}

say "=== prep: round-2 query files + init label boxes ==="
$PY - <<'EOF' 2>&1 | tee -a logs/ab_r4.log
import json
VP = "output/vpatch"
def lj(p):
    return {(e := json.loads(l))["id"]: e for l in open(p, encoding="utf-8") if l.strip()}
for n, dr in (("finals", "data/finals"), ("semi", "data/semifinal")):
    v1, v2 = lj(f"{VP}/v1_{n}.jsonl"), lj(f"{VP}/v2_{n}.jsonl")
    q1 = json.load(open(f"{dr}/queries/queries_vp_{n}.json", encoding="utf-8"))
    ids = [q for q, r in v1.items() if r.get("verdict") == "NO" and v2.get(q, {}).get("verdict") != "YES" and q in q1]
    json.dump({q: q1[q] for q in ids}, open(f"{dr}/queries/queries_vp2_{n}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"round2 {n}: n={len(ids)}")
d = json.load(open("data/selfdistill/r3_init.json", encoding="utf-8"))
with open(f"{VP}/init_label_boxes.jsonl", "w") as f:
    for k, e in d.items():
        if "_dup" not in k:
            f.write(json.dumps({"id": e["source"]["orig_id"], "bbox": e["bbox"]}) + "\n")
print("init label boxes:", sum(1 for k in d if "_dup" not in k))
EOF

say "=== A: base redraw round 2 (GPU) ==="
gpu_clean
for n in finals semi; do
  DR=data/finals; [ $n = semi ] && DR=data/semifinal
  $PY p0/src/vllm_probe.py --mode sample --data-root $DR --queries queries/queries_vp2_$n.json \
      --limit 0 --out $VP/fb2_${n}_base.jsonl --summary $VP/fb2_${n}_base.summary.json \
      >> logs/ab_r4_vllm.log 2>&1 || say "  redraw2 FAILED $n"
  gpu_clean
  say "  fb2_$n rows=$(wc -l < $VP/fb2_${n}_base.jsonl)"
done

say "=== API: A re-verify (finals+semi) || B init verify ==="
$PY p0/src/judge/vpatch.py verify --data-root data/finals --boxes $VP/fb2_finals_base.jsonl \
    --out $VP/v3_finals.jsonl --model $MODEL --workers 2 --extra "$EXTRA" > logs/ab_v3_finals.log 2>&1 &
P1=$!
$PY p0/src/judge/vpatch.py verify --data-root data/semifinal --boxes $VP/fb2_semi_base.jsonl \
    --out $VP/v3_semi.jsonl --model $MODEL --workers 2 --extra "$EXTRA" > logs/ab_v3_semi.log 2>&1 &
P2=$!
$PY p0/src/judge/vpatch.py verify --data-root data/initial_round --boxes $VP/init_label_boxes.jsonl \
    --out $VP/v1_init.jsonl --model $MODEL --workers 6 --extra "$EXTRA" > logs/ab_v1_init.log 2>&1 &
P3=$!
wait $P1 $P2
say "  A re-verify done: v3_finals=$(wc -l < $VP/v3_finals.jsonl) v3_semi=$(wc -l < $VP/v3_semi.jsonl)"

say "=== A: apply round 2 + semi submission ==="
for n in finals semi; do
  $PY p0/src/judge/vpatch.py apply --base $VP/patched_$n.jsonl --verify $VP/v1_$n.jsonl \
      --new $VP/fb2_${n}_base.jsonl --verify2 $VP/v3_$n.jsonl --out $VP/patched2_$n.jsonl | tee -a $LOG
done
mkdir -p $VP/sub_V2
$PY p0/src/judge/vpatch.py sub --data-root data/semifinal --boxes $VP/patched2_semi.jsonl \
    --out $VP/sub_V2/submission.json | tee -a $LOG
(cd $VP/sub_V2 && rm -f ../submission_semi_sd_r3_e_ABvM_V2.zip && zip -q ../submission_semi_sd_r3_e_ABvM_V2.zip submission.json)
$PY - <<'EOF' | tee -a logs/ab_r4.log
import json, zipfile
z = zipfile.ZipFile("output/vpatch/submission_semi_sd_r3_e_ABvM_V2.zip")
d = json.loads(z.read("submission.json").decode("utf-8"))
print(f"V2 zip entries={z.namelist()} queries={len(d)} all_bbox4={all(len(v['bbox']) == 4 for v in d.values())}")
EOF
say "A DONE"

wait $P3
say "  B init verify done: v1_init=$(wc -l < $VP/v1_init.jsonl)"
$PY p0/src/judge/vpatch.py verify --data-root data/initial_round --boxes $VP/init_label_boxes.jsonl \
    --out $VP/v1_init.jsonl --model $MODEL --workers 6 --extra "$EXTRA" >> logs/ab_v1_init.log 2>&1
say "  B init verify after retry pass: v1_init=$(wc -l < $VP/v1_init.jsonl)"

say "=== B: build r4_train ==="
python3 v7code/src/build_r4_train.py >> $LOG 2>&1 || { say "build r4_train FAILED -> ABORT"; exit 1; }
tail -2 $LOG

say "=== B: train r4 (from base, same recipe as r3) ==="
gpu_clean
$HFPY v7code/src/train_lora_qwen35.py --data-root data/external/rgbdt_training_dataset/rgbdt_training_dataset \
    --cv-file data/selfdistill/cv5_808.json --fold 0 --n-folds 5 --model-path models/Qwen3.5-27B \
    --train-files /root/autodl-tmp/AIC_QWENVL/data/selfdistill/r4_train.json \
    --output-root models/qwen35-27b-sd-r4-all-r16 --lora-scope all_linear --lora-r 16 --lora-alpha 32 \
    --lora-dropout 0.05 --learning-rate 1e-4 --warmup-steps 20 --epochs 1 --examples-per-epoch 0 \
    --grad-accum 8 --pack-prob 1.0 --crop-prob 0.3 --sample-mode images --max-pixels 2088960 \
    --eval-max-pixels 2088960 --save-every 300 --eval-every 600 --eval-limit 0 \
    >> logs/train_sd_r4_all_r16.log 2>&1 || say "  TRAIN FAILED"
gpu_clean

CK=$(ls -d models/qwen35-27b-sd-r4-all-r16/fold0/checkpoint-* 2>/dev/null | sort -V | tail -1)
say "=== B: r4 finals inference ckpt=$CK ==="
if [ -n "$CK" ]; then
  $PY p0/src/vllm_probe.py --mode sample --data-root data/finals --adapter $CK --limit 0 \
      --out output/r4/finals_r4_final.jsonl --summary output/r4/finals_r4_final.summary.json \
      >> logs/ab_r4_vllm.log 2>&1 || say "  r4 finals infer FAILED"
  gpu_clean
  say "  finals_r4 rows=$(wc -l < output/r4/finals_r4_final.jsonl)"
fi
say "ALL DONE"
