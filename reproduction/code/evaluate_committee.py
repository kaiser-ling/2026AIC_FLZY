"""Shared box utilities: IoU and prediction-file loading for multi-route fusion."""
import json
from pathlib import Path


def iou(a: list[float], b: list[float]) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_preds(path: str | Path) -> dict[str, list[float]]:
    """Read a prediction jsonl ({id, bbox, ...} per line) into {id: bbox}."""
    preds = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            if e.get("bbox") is not None:
                preds[e["id"]] = e["bbox"]
    return preds
