"""Build a self-distillation pseudo-label set from model predictions only.

For each dataset, keep queries where two independent model runs (e.g. lf =
few-shot, lr = rgb-only) agree with IoU >= --iou-thr; the pseudo bbox is the
mean of the two boxes (same as fuse_exclusive pairvote averaging). Output is a
queries.json-compatible dict (visible/infrared/depth/query/bbox) with absolute
image paths, so train_lora_qwen35.py can consume it via --train-files.

Input guard: every prediction file must be a model-output jsonl whose
records carry a "model" field.

Example:
  python build_selfdistill_set.py \
    --dataset F:data/finals:output/finals_fewshot.jsonl:output/finals_rgbonly.jsonl \
    --dataset I:data/initial_round:output/initial_fewshot.jsonl:output/initial_rgbonly.jsonl \
    --iou-thr 0.7 --output data/selfdistill/r1_iou70.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path

def iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_pred(path: Path) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "model" not in record:
                raise SystemExit(f"{path}: record {record.get('id')} lacks 'model' field; not a model output")
            box = record.get("bbox")
            if not box or len(box) != 4:
                continue
            box = [float(v) for v in box]
            if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
                continue
            out[record["id"]] = box
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", action="append", required=True,
                        help="PREFIX:DATA_ROOT:PRED_A:PRED_B[:PRED_C...]")
    parser.add_argument("--queries", default="queries/queries.json")
    parser.add_argument("--iou-thr", type=float, default=0.7)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    merged: dict[str, dict] = {}
    for spec in args.dataset:
        parts = spec.split(":")
        if len(parts) < 4:
            raise SystemExit(f"bad --dataset spec: {spec}")
        prefix, root = parts[0], Path(parts[1]).resolve()
        preds = [load_pred(Path(p)) for p in parts[2:]]
        queries = json.loads((root / args.queries).read_text(encoding="utf-8"))
        stats: Counter = Counter()
        images: set[str] = set()
        for record_id, raw in queries.items():
            stats["total"] += 1
            boxes = [pred.get(record_id) for pred in preds]
            if any(box is None for box in boxes):
                stats["missing_pred"] += 1
                continue
            min_iou = min(iou(boxes[i], boxes[j]) for i in range(len(boxes)) for j in range(i + 1, len(boxes)))
            if min_iou < args.iou_thr:
                stats["disagree"] += 1
                continue
            mean = [sum(box[k] for box in boxes) / len(boxes) for k in range(4)]
            if not (0 <= mean[0] < mean[2] <= 1 and 0 <= mean[1] < mean[3] <= 1):
                stats["degenerate"] += 1
                continue
            rgb = root / raw["visible"]
            if not rgb.is_file():
                stats["missing_image"] += 1
                continue
            new_id = f"{prefix}{record_id}"
            merged[new_id] = {
                "visible": str(rgb),
                "infrared": str(root / raw["infrared"]) if raw.get("infrared") else None,
                "depth": str(root / raw["depth"]) if raw.get("depth") else None,
                "query": raw["query"],
                "bbox": [round(v, 6) for v in mean],
                "source": {"dataset": prefix, "orig_id": record_id, "pair_iou": round(min_iou, 4),
                           "preds": parts[2:]},
            }
            images.add(str(rgb))
            stats["kept"] += 1
            area = (mean[2] - mean[0]) * (mean[3] - mean[1])
            stats["area_small<1%" if area < 0.01 else "area_mid" if area < 0.05 else "area_large"] += 1
        print(f"[{prefix}] root={root} images={len(images)} " + " ".join(f"{k}={v}" for k, v in sorted(stats.items())))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(merged, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(merged)} pseudo-labels over {len({v['visible'] for v in merged.values()})} images -> {args.output}")


if __name__ == "__main__":
    main()
