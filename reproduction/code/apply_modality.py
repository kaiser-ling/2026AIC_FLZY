"""Route 2: overwrite selected queries with an IR/Depth-augmented re-grounding when it is
corroborated by at least one stage-1 route (st/lf)."""
import argparse, json
from evaluate_committee import iou, load_preds

ap = argparse.ArgumentParser()
ap.add_argument('--pred', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--mod', nargs='+', required=True, help='modality re-grounding jsonl(s), e.g. mod_rgb_ir_base.jsonl')
ap.add_argument('--routes', nargs='*', default=['out_finals_local27b_sd_r1.jsonl', 'out_finals_local27b_fewshot_fullres.jsonl'])
ap.add_argument('--agree', type=float, default=0.3, help='min IoU with any route to accept; <0 = always accept')
ap.add_argument('--skip-src', default='A', help='comma list of src tags never overwritten')
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.pred, encoding='utf-8') if l.strip()]
R = [load_preds(p) for p in a.routes]; skip = set(a.skip_src.split(','))
n = 0
for m in a.mod:
    D = load_preds(m)
    for r in rows:
        q = r['id']
        if q not in D or r.get('src', 'e') in skip: continue
        if a.agree >= 0 and not any(q in rr and iou(D[q], rr[q]) >= a.agree for rr in R): continue
        r['bbox'] = [round(x, 4) for x in D[q]]; r['src'] = 'M'; n += 1
print(f'M: {n} queries replaced')
with open(a.out, 'w', encoding='utf-8') as f:
    for r in rows: f.write(json.dumps(r) + '\n')
