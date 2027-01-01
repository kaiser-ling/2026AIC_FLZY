"""Set-of-Mark judge: draw numbered candidate boxes, ask an API VLM which one matches.

Candidates per query come from existing route outputs (model predictions only).
API key(s): environment variable SILICONFLOW_API_KEY (comma-separated for rotation).

Usage:
  python som_judge.py build  --ids <ids.json> --src v7=a.jsonl r3=b.jsonl ... [--think t.jsonl] --out cands.json
  python som_judge.py judge  --root <dataset_root> --cands cands.json --model <name> --out judge_<tag>.jsonl [--limit N]
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont

KEYS = [k for k in os.environ.get("SILICONFLOW_API_KEY", "").split(",") if k]
API = "https://api.siliconflow.cn/v1/chat/completions"


def endpoint(model: str, idx: int) -> tuple[str, str]:
    if not KEYS:
        raise SystemExit("set SILICONFLOW_API_KEY")
    return API, KEYS[idx % len(KEYS)]


COLORS = ["#ff2d2d", "#2dff2d", "#2d8cff", "#ffd700", "#ff2dff", "#00ffff"]
FULL_W = 1600
CROP = 288


def load_jsonl(path: Path) -> dict[str, dict]:
    return {(e := json.loads(l))["id"]: e for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


def iou(a: list[float] | None, b: list[float] | None) -> float:
    if a is None or b is None:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def same_object(a: list[float], b: list[float]) -> bool:
    """Merge near-duplicates: IoU>=0.4, or centres closer than half the larger box side
    (tiny boxes jitter by a few pixels and fall below any IoU threshold)."""
    if iou(a, b) >= 0.4:
        return True
    side = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])
    dx = (a[0] + a[2] - b[0] - b[2]) / 2
    dy = (a[1] + a[3] - b[1] - b[3]) / 2
    return (dx * dx + dy * dy) ** 0.5 < 0.5 * side and iou(a, b) > 0.1


def build(ids_path: Path, src_specs: list[str], think_path: Path | None, out: Path,
          max_cands: int = 5, seed: int = 0) -> None:
    ids = json.loads(ids_path.read_text())
    sources = {name: load_jsonl(Path(p)) for name, p in (s.split("=", 1) for s in src_specs)}
    think = load_jsonl(think_path) if think_path else {}
    rng = random.Random(seed)
    result = {}
    for qid in ids:
        boxes: list[tuple[str, list[float]]] = []
        for name, d in sources.items():
            if d.get(qid, {}).get("bbox"):
                boxes.append((name, d[qid]["bbox"]))
        t = think.get(qid, {})
        for b in [t.get("bbox")] + list(t.get("samples") or []):
            if b:
                boxes.append(("think", b))
        clusters: list[dict] = []
        for name, b in boxes:
            for c in clusters:
                if same_object(c["box"], b):
                    c["members"].append(b)
                    c["src"].append(name)
                    break
            else:
                clusters.append({"box": b, "members": [b], "src": [name]})
        for c in clusters:
            c["box"] = [round(sum(m[k] for m in c["members"]) / len(c["members"]), 5) for k in range(4)]
            c["support"] = len(c["members"])
            del c["members"]
        clusters.sort(key=lambda c: ("v7" in c["src"], c["support"]), reverse=True)
        clusters = clusters[:max_cands]
        rng.shuffle(clusters)  # avoid position bias toward V7
        result[qid] = clusters
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    n = [len(v) for v in result.values()]
    print(f"queries={len(n)} mean_cands={sum(n) / len(n):.2f} single={sum(x == 1 for x in n)}")


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render(image_path: Path, cands: list[dict]) -> tuple[bytes, bytes]:
    """Return (full annotated JPEG, crop panel JPEG). Colour space: RGB throughout."""
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    full = img.copy()
    draw = ImageDraw.Draw(full)
    font = _font(max(22, w // 60))
    lw = max(3, w // 480)
    for i, c in enumerate(cands, 1):
        x1, y1, x2, y2 = c["box"][0] * w, c["box"][1] * h, c["box"][2] * w, c["box"][3] * h
        col = COLORS[(i - 1) % len(COLORS)]
        draw.rectangle([x1, y1, x2, y2], outline=col, width=lw)
        tx, ty = x1, y1 - font.size - 6 if y1 > font.size + 8 else y2 + 4
        draw.rectangle([tx, ty, tx + font.size * 1.1, ty + font.size + 4], fill="black")
        draw.text((tx + 4, ty), str(i), fill=col, font=font)
    scale = FULL_W / w
    full = full.resize((FULL_W, round(h * scale)), Image.BICUBIC)
    panel = Image.new("RGB", (CROP * len(cands), CROP + 36), "black")
    pd = ImageDraw.Draw(panel)
    small = _font(26)
    for i, c in enumerate(cands, 1):
        x1, y1, x2, y2 = c["box"][0] * w, c["box"][1] * h, c["box"][2] * w, c["box"][3] * h
        side = max(3 * max(x2 - x1, y2 - y1), 160)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        l, t = max(0, cx - side / 2), max(0, cy - side / 2)
        r, b = min(w, l + side), min(h, t + side)
        crop = img.crop((l, t, r, b))
        sx, sy = CROP / crop.width, CROP / crop.height
        crop = crop.resize((CROP, CROP), Image.BICUBIC)
        cd = ImageDraw.Draw(crop)
        cd.rectangle([(x1 - l) * sx, (y1 - t) * sy, (x2 - l) * sx, (y2 - t) * sy],
                     outline=COLORS[(i - 1) % len(COLORS)], width=3)
        panel.paste(crop, ((i - 1) * CROP, 36))
        pd.text(((i - 1) * CROP + 8, 4), f"#{i}", fill=COLORS[(i - 1) % len(COLORS)], font=small)

    def jpg(im: Image.Image) -> bytes:
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=90)
        return buf.getvalue()

    return jpg(full), jpg(panel)


PROMPT = (
    "Image 1 shows a photo with {n} numbered candidate boxes. Image 2 shows a zoomed view of each "
    "candidate (#1..#{n}), in the same colours.\n"
    "Referring expression: \"{query}\"\n"
    "Which numbered box is the object described by the expression? Check the object category, attributes "
    "and spatial relations carefully (count from the correct side for ordinal words). "
    "Answer with the single number only."
)

_lock = threading.Lock()
_counter = [0]


def call(model: str, query: str, n: int, full: bytes, panel: bytes, extra: dict) -> dict:
    content = [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(full).decode()}},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(panel).decode()}},
        {"type": "text", "text": PROMPT.format(n=n, query=query)},
    ]
    return call_messages(model, [{"role": "user", "content": content}], extra)


def call_messages(model: str, messages: list[dict], extra: dict) -> dict:
    """Streaming chat completion with key rotation and retries."""
    with _lock:
        url, key = endpoint(model, _counter[0])
        _counter[0] += 1
    body = {"model": model, "messages": messages,
            "max_tokens": 4096, "temperature": 0.0, "stream": True,
            "stream_options": {"include_usage": True}, **extra}
    err = ""
    for attempt in range(4):
        try:
            with requests.post(url, json=body, headers={"Authorization": f"Bearer {key}"},
                               timeout=(30, 120), stream=True) as r:
                if r.status_code == 429 or r.status_code >= 500:
                    err = f"http {r.status_code}"
                    time.sleep(5 * (attempt + 1))
                    continue
                if r.status_code != 200:
                    return {"error": f"http {r.status_code}: {r.text[:200]}"}
                text, reasoning, usage = [], [], None
                for line in r.iter_lines():
                    if not line or not line.startswith(b"data: ") or line == b"data: [DONE]":
                        continue
                    d = json.loads(line[6:])
                    usage = d.get("usage") or usage
                    for ch in d.get("choices") or []:
                        delta = ch.get("delta") or {}
                        text.append(delta.get("content") or "")
                        reasoning.append(delta.get("reasoning_content") or "")
                return {"choices": [{"message": {"content": "".join(text),
                                                 "reasoning_content": "".join(reasoning)}}],
                        "usage": usage}
        except (requests.RequestException, json.JSONDecodeError) as e:
            err = repr(e)[:200]
            time.sleep(5 * (attempt + 1))
    return {"error": err}


def judge(root: Path, cands_path: Path, model: str, out: Path, limit: int, workers: int, extra: dict) -> None:
    cands = json.loads(cands_path.read_text(encoding="utf-8"))
    queries = json.loads((root / "queries/queries.json").read_text(encoding="utf-8"))
    done = set(load_jsonl(out)) if out.exists() else set()
    todo = [q for q, c in cands.items() if len(c) > 1 and q not in done][: limit or None]
    print(f"todo={len(todo)} done={len(done)}", flush=True)

    def work(qid: str) -> dict:
        cs = cands[qid]
        full, panel = render(root / queries[qid]["visible"], cs)
        t0 = time.time()
        resp = call(model, queries[qid]["query"], len(cs), full, panel, extra)
        msg = (resp.get("choices") or [{}])[0].get("message", {})
        text = msg.get("content") or ""
        m = re.findall(r"\d+", text)
        pick = int(m[0]) if m and 1 <= int(m[0]) <= len(cs) else None
        return {"id": qid, "pick": pick, "answer": text[-200:], "usage": resp.get("usage"),
                "reasoning_len": len(msg.get("reasoning_content") or ""), "error": resp.get("error"),
                "sec": round(time.time() - t0, 1)}

    with out.open("a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(work, q) for q in todo]
        for k, fut in enumerate(as_completed(futs), 1):
            f.write(json.dumps(fut.result(), ensure_ascii=False) + "\n")
            f.flush()
            if k % 20 == 0:
                print(f"{k}/{len(todo)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "judge"])
    ap.add_argument("--root", type=Path, help="dataset root containing queries/ and Images/")
    ap.add_argument("--ids", type=Path)
    ap.add_argument("--src", nargs="*", default=[], help="candidate sources as name=path.jsonl")
    ap.add_argument("--think", type=Path, default=None)
    ap.add_argument("--cands", type=Path)
    ap.add_argument("--model")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--extra", default="{}", help="extra JSON fields for the request body")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.ids, a.src, a.think, a.out)
    else:
        judge(a.root, a.cands, a.model, a.out, a.limit, a.workers, json.loads(a.extra))


if __name__ == "__main__":
    main()
