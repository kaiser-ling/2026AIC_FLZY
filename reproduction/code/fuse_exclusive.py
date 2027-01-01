"""Multi-variant fusion + same-image mutual-exclusion constraint.

Different queries on the same image never share a target box. When fused boxes of
two queries on one image collide, re-assign from each query's candidate
clusters so boxes are pairwise disjoint while maximizing variant support.
"""
import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

from evaluate_committee import iou, load_preds


def wmean(boxes):
    return [sum(b[i] for b in boxes) / len(boxes) for i in range(4)]


def clusters_for(boxes, weights, thr):
    """Greedy IoU clustering. Returns list of (mean_box, support)."""
    used = [False] * len(boxes)
    out = []
    order = sorted(range(len(boxes)), key=lambda i: -weights[i])
    for i in order:
        if used[i]:
            continue
        members = [i]
        used[i] = True
        for j in order:
            if not used[j] and iou(boxes[i], boxes[j]) >= thr:
                members.append(j)
                used[j] = True
        out.append((wmean([boxes[m] for m in members]), sum(weights[m] for m in members)))
    out.sort(key=lambda t: -t[1])
    return out


def pairvote(boxes, leader_idx, thr):
    pairs = [(iou(boxes[i], boxes[j]), i, j)
             for i in range(len(boxes)) for j in range(i + 1, len(boxes))]
    mx, i, j = max(pairs)
    return wmean([boxes[i], boxes[j]]) if mx >= thr else boxes[leader_idx]


def resolve_group(qids, cands, collide_thr, max_cands):
    """Brute-force assignment maximizing total support with pairwise IoU < thr."""
    options = [c[:max_cands] for c in cands]
    best, best_score = None, -1.0
    for combo in itertools.product(*[range(len(o)) for o in options]):
        boxes = [options[k][ci][0] for k, ci in enumerate(combo)]
        ok = all(iou(boxes[a], boxes[b]) < collide_thr
                 for a in range(len(boxes)) for b in range(a + 1, len(boxes)))
        if not ok:
            continue
        score = sum(options[k][ci][1] for k, ci in enumerate(combo))
        if score > best_score:
            best_score, best = score, boxes
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", required=True, type=Path)
    parser.add_argument("--pred", nargs="+", required=True, help="name=path, first is leader")
    parser.add_argument("--weights", nargs="*", type=float, default=None)
    parser.add_argument("--vote-thr", type=float, default=0.5)
    parser.add_argument("--collide-thr", type=float, default=0.7)
    parser.add_argument("--max-cands", type=int, default=3)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--no-exclusive", action="store_true")
    parser.add_argument("--base", choices=["pairvote", "leader", "leader-refine"], default="pairvote",
                        help="leader: use leader box as-is; leader-refine: mean of variants agreeing with leader")
    args = parser.parse_args()

    queries = json.loads(args.queries.read_text(encoding="utf-8"))
    names = [s.split("=", 1)[0] for s in args.pred]
    preds = {s.split("=", 1)[0]: load_preds(s.split("=", 1)[1]) for s in args.pred}
    weights = args.weights or [1.0] * len(names)
    leader = names[0]
    has_gt = all("bbox" in r for r in queries.values())

    fused, cand_lists = {}, {}
    for qid in queries:
        avail = [(n, preds[n][qid], w) for n, w in zip(names, weights) if qid in preds[n]]
        if not avail:
            continue
        boxes = [b for _, b, _ in avail]
        ws = [w for _, _, w in avail]
        li = next((i for i, (n, _, _) in enumerate(avail) if n == leader), 0)
        if args.base == "leader":
            fused[qid] = boxes[li]
        elif args.base == "leader-refine":
            agree = [b for b in boxes if iou(b, boxes[li]) >= args.vote_thr]
            fused[qid] = wmean(agree)
        else:
            fused[qid] = pairvote(boxes, li, args.vote_thr) if len(boxes) > 1 else boxes[0]
        cl = clusters_for(boxes, ws, args.vote_thr)
        # ensure the base box is the first candidate so exclusivity only moves off it when forced
        cl = [(fused[qid], next((s for b, s in cl if iou(b, fused[qid]) >= args.vote_thr), 1.0))] + \
             [(b, s) for b, s in cl if iou(b, fused[qid]) < args.vote_thr]
        cand_lists[qid] = cl

    final = dict(fused)
    n_groups = n_changed = 0
    if not args.no_exclusive:
        by_img = defaultdict(list)
        for qid in fused:
            by_img[queries[qid]["visible"]].append(qid)
        for img, qids in by_img.items():
            if len(qids) < 2:
                continue
            # connected components of colliding queries
            adj = {q: set() for q in qids}
            for a, b in itertools.combinations(qids, 2):
                if iou(fused[a], fused[b]) >= args.collide_thr:
                    adj[a].add(b)
                    adj[b].add(a)
            seen = set()
            for q in qids:
                if q in seen or not adj[q]:
                    continue
                comp, stack = [], [q]
                while stack:
                    x = stack.pop()
                    if x in seen:
                        continue
                    seen.add(x)
                    comp.append(x)
                    stack.extend(adj[x] - seen)
                if len(comp) > 6:
                    continue
                n_groups += 1
                # candidates: fused box first (support = its cluster), then alternatives
                cands = []
                for c in comp:
                    cl = cand_lists[c]
                    cands.append(cl)
                resolved = resolve_group(comp, cands, args.collide_thr, args.max_cands)
                if resolved is None:
                    continue
                for c, box in zip(comp, resolved):
                    if iou(box, final[c]) < 0.9:
                        n_changed += 1
                    final[c] = box
        print(f"collision groups={n_groups} boxes changed={n_changed}")

    if has_gt:
        ids = list(final)
        for label, pick in [("fused(pairvote)", fused), ("fused+exclusive", final)]:
            acc = sum(iou(pick[q], queries[q]["bbox"]) >= 0.5 for q in ids) / len(ids)
            miou = sum(iou(pick[q], queries[q]["bbox"]) for q in ids) / len(ids)
            print(f"{label:18s} ACC={acc:.4f} mIoU={miou:.4f} n={len(ids)}")
        rescued = sum(1 for q in ids if iou(final[q], queries[q]["bbox"]) >= 0.5 > iou(fused[q], queries[q]["bbox"]))
        damaged = sum(1 for q in ids if iou(fused[q], queries[q]["bbox"]) >= 0.5 > iou(final[q], queries[q]["bbox"]))
        print(f"exclusive: rescued={rescued} damaged={damaged} net={rescued-damaged:+d}")

    if args.output:
        with args.output.open("w", encoding="utf-8") as f:
            for q, b in final.items():
                f.write(json.dumps({"id": q, "bbox": [round(v, 6) for v in b]}) + "\n")
        print(f"wrote {args.output} ({len(final)})")


if __name__ == "__main__":
    main()
