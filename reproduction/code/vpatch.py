"""V-patch pipeline (remote): API verify -> fb queries -> [vllm redraw] -> re-verify -> gated apply.

  python vpatch.py verify --data-root data/finals --boxes fused.jsonl --out v1.jsonl \
      --model zai-org/GLM-5.3-Flash --workers 6 --extra '{"thinking_budget":2048}'
  python vpatch.py fbq    --data-root data/finals --verify v1.jsonl --out queries/queries_vp.json
  python vpatch.py apply  --base fused.jsonl --verify v1.jsonl --new fb_r3.jsonl \
      --verify2 v2.jsonl --out patched.jsonl
  python vpatch.py sub    --data-root data/semifinal --boxes patched.jsonl --out submission.json

API key(s): environment variable SILICONFLOW_API_KEY (comma-separated for rotation).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from PIL import Image, ImageDraw

API = "https://api.siliconflow.cn/v1/chat/completions"
KEYS = [k for k in os.environ.get("SILICONFLOW_API_KEY", "").split(",") if k]
FULL_W = 1600
VERIFY_PROMPT = (
    "Image 1 shows a photo with one red box; image 2 is a zoomed view of the box region.\n"
    "Referring expression: \"{query}\"\n"
    "Does the red box tightly enclose exactly the object described (right object, not a neighbour, "
    "not a part or a group unless described)? First line: YES or NO. If NO, second line: a short "
    "description (no coordinates) of where the correct target is relative to the red box and how "
    "to recognise it."
)

_lock = threading.Lock()
_counter = [0]


def load_jsonl(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {(e := json.loads(l))["id"]: e
            for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


def _jpeg(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode()


def render_one(path: Path, box: list[float]) -> tuple[str, str]:
    img = Image.open(path).convert("RGB")  # RGB colour space
    w, h = img.size
    x1, y1, x2, y2 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    full = img.copy()
    ImageDraw.Draw(full).rectangle([x1, y1, x2, y2], outline="#ff2d2d", width=max(3, w // 480))
    full = full.resize((FULL_W, round(h * FULL_W / w)), Image.BICUBIC)
    side = max(3 * max(x2 - x1, y2 - y1), 200)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    l, t = max(0, cx - side / 2), max(0, cy - side / 2)
    r, b = min(w, l + side), min(h, t + side)
    crop = img.crop((l, t, r, b))
    s = 448 / max(crop.width, crop.height)
    crop = crop.resize((round(crop.width * s), round(crop.height * s)), Image.BICUBIC)
    ImageDraw.Draw(crop).rectangle([(x1 - l) * s, (y1 - t) * s, (x2 - l) * s, (y2 - t) * s],
                                   outline="#ff2d2d", width=3)
    return _jpeg(full), _jpeg(crop)


def call_api(model: str, images: list[str], text: str, extra: dict) -> dict:
    if not KEYS:
        raise SystemExit("set SILICONFLOW_API_KEY")
    with _lock:
        key = KEYS[_counter[0] % len(KEYS)]
        _counter[0] += 1
    content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b}}
               for b in images]
    content.append({"type": "text", "text": text})
    body = {"model": model, "messages": [{"role": "user", "content": content}],
            "max_tokens": 4096, "temperature": 0.0, "stream": True,
            "stream_options": {"include_usage": True}, **extra}
    err = ""
    for attempt in range(4):
        try:
            with requests.post(API, json=body, headers={"Authorization": f"Bearer {key}"},
                               timeout=(30, 120), stream=True) as r:
                if r.status_code == 429 or r.status_code >= 500:
                    err = f"http {r.status_code}"
                    time.sleep(5 * (attempt + 1))
                    continue
                if r.status_code != 200:
                    return {"error": f"http {r.status_code}: {r.text[:200]}"}
                text_out = []
                for line in r.iter_lines():
                    if not line or not line.startswith(b"data: ") or line == b"data: [DONE]":
                        continue
                    d = json.loads(line[6:])
                    for ch in d.get("choices") or []:
                        text_out.append((ch.get("delta") or {}).get("content") or "")
                return {"text": "".join(text_out)}
        except (requests.RequestException, json.JSONDecodeError) as e:
            err = repr(e)[:200]
            time.sleep(5 * (attempt + 1))
    return {"error": err}


def verify(data_root: Path, boxes_path: Path, out: Path, model: str,
           workers: int, extra: dict) -> None:
    qs = json.loads((data_root / "queries/queries.json").read_text(encoding="utf-8"))
    boxes = {q: r["bbox"] for q, r in load_jsonl(boxes_path).items() if r.get("bbox")}
    done = {q for q, r in load_jsonl(out).items() if r.get("verdict")}  # failed rows are retried
    todo = [q for q in boxes if q in qs and q not in done]
    print(f"verify todo={len(todo)} done={len(done)}", flush=True)

    def work(qid: str) -> dict:
        full, crop = render_one(data_root / qs[qid]["visible"], boxes[qid])
        t0 = time.time()
        r = call_api(model, [full, crop], VERIFY_PROMPT.format(query=qs[qid]["query"]), extra)
        text = (r.get("text") or "").strip()
        first = text.splitlines()[0].upper() if text else ""
        verdict = "YES" if "YES" in first else "NO" if "NO" in first else None
        fb = " ".join(text.splitlines()[1:]).strip() if verdict == "NO" else ""
        return {"id": qid, "verdict": verdict, "feedback": fb[:600], "box": boxes[qid],
                "raw": text[-400:], "error": r.get("error"), "sec": round(time.time() - t0, 1)}

    with out.open("a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(work, q) for q in todo]
        for k, fut in enumerate(as_completed(futs), 1):
            f.write(json.dumps(fut.result(), ensure_ascii=False) + "\n")
            f.flush()
            if k % 100 == 0:
                print(f"{k}/{len(todo)}", flush=True)


def fbq(data_root: Path, verify_path: Path, out: Path) -> None:
    qs = json.loads((data_root / "queries/queries.json").read_text(encoding="utf-8"))
    rows = {q: r for q, r in load_jsonl(verify_path).items() if r.get("verdict") == "NO"}
    new = {}
    for qid, r in rows.items():
        rec = dict(qs[qid])
        fb = (r.get("feedback") or "").replace("\n", " ").strip()
        if fb:
            rec["query"] = f"{rec['query']} (Note: a previous answer was wrong. Correction: {fb})"
        new[qid] = rec
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(new, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"fbq wrote {out} n={len(new)}", flush=True)


def apply(base_path: Path, verify_path: Path, new_path: Path, verify2_path: Path, out: Path) -> None:
    base = load_jsonl(base_path)
    v1, v2, new = load_jsonl(verify_path), load_jsonl(verify2_path), load_jsonl(new_path)
    rep = flagged = 0
    with out.open("w", encoding="utf-8") as f:
        for qid, r in base.items():
            box, src = r["bbox"], r.get("src", "")
            if v1.get(qid, {}).get("verdict") == "NO":
                flagged += 1
                if qid in new and new[qid].get("bbox") and v2.get(qid, {}).get("verdict") == "YES":
                    box, src = new[qid]["bbox"], src + "+V"
                    rep += 1
            f.write(json.dumps({"id": qid, "bbox": box, "src": src}, ensure_ascii=False) + "\n")
    print(f"apply: n={len(base)} flagged={flagged} replaced={rep}", flush=True)


def sub(data_root: Path, boxes_path: Path, out: Path) -> None:
    qs = json.loads((data_root / "queries/queries.json").read_text(encoding="utf-8"))
    boxes = load_jsonl(boxes_path)
    sub_json = {}
    missing = 0
    for qid, rec in qs.items():
        b = boxes.get(qid, {}).get("bbox")
        if not b:
            missing += 1
            continue
        sub_json[qid] = {**rec, "bbox": [round(x, 5) for x in b]}
    out.write_text(json.dumps(sub_json, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"sub wrote {out} n={len(sub_json)} missing={missing}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["verify", "fbq", "apply", "sub"])
    ap.add_argument("--data-root", type=Path)
    ap.add_argument("--boxes", type=Path)
    ap.add_argument("--verify", type=Path)
    ap.add_argument("--verify2", type=Path)
    ap.add_argument("--base", type=Path)
    ap.add_argument("--new", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="zai-org/GLM-5.3-Flash")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--extra", default="{}")
    a = ap.parse_args()
    extra = json.loads(Path(a.extra[1:]).read_text() if a.extra.startswith("@") else a.extra)
    if a.cmd == "verify":
        verify(a.data_root, a.boxes, a.out, a.model, a.workers, extra)
    elif a.cmd == "fbq":
        fbq(a.data_root, a.verify, a.out)
    elif a.cmd == "apply":
        apply(a.base, a.verify, a.new, a.verify2, a.out)
    else:
        sub(a.data_root, a.boxes, a.out)


if __name__ == "__main__":
    main()
