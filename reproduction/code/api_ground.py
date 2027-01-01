"""Direct grounding with API VLMs (SiliconFlow): ask the model to output a box itself.

  python api_ground.py --root <dataset_root> --ids ids.json --model <name> --out out.jsonl [--extra JSON]

Output rows keep the raw 4 numbers plus image size; downstream normalisation adapts
to 0-1 / 0-1000 / pixel conventions.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

import som_judge as sj

PROMPT = (
    "Locate the single object described by the referring expression and output its bounding box.\n"
    "Referring expression: \"{query}\"\n"
    "Output format: [x1, y1, x2, y2] with coordinates normalized to 0-1000 "
    "(x1,y1 = top-left, x2,y2 = bottom-right). Output only the list."
)


def encode(path: Path) -> tuple[str, int, int]:
    img = Image.open(path).convert("RGB")  # RGB colour space
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode(), img.width, img.height


def call(model: str, b64: str, text: str, extra: dict) -> dict:
    content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
               {"type": "text", "text": text}]
    # reuse the streaming client from som_judge by passing a pre-built message
    return sj.call_messages(model, [{"role": "user", "content": content}], extra)


def parse(text: str) -> list[float] | None:
    m = re.findall(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", text)
    if not m:
        nums = re.findall(r"-?\d+(?:\.\d+)?", text)
        return [float(x) for x in nums[-4:]] if len(nums) >= 4 else None
    return [float(x) for x in m[-1]]


def run(ids_path: Path, model: str, out: Path, workers: int, extra: dict, root: Path) -> None:
    ids = json.loads(ids_path.read_text())
    queries = json.loads((root / "queries/queries.json").read_text(encoding="utf-8"))
    done = set(sj.load_jsonl(out)) if out.exists() else set()
    todo = [q for q in ids if q not in done]
    print(f"todo={len(todo)} done={len(done)}", flush=True)

    def work(qid: str) -> dict:
        b64, w, h = encode(root / queries[qid]["visible"])
        t0 = time.time()
        resp = call(model, b64, PROMPT.format(query=queries[qid]["query"]), extra)
        msg = (resp.get("choices") or [{}])[0].get("message", {})
        text = msg.get("content") or ""
        return {"id": qid, "raw4": parse(text), "w": w, "h": h, "answer": text[-300:],
                "usage": resp.get("usage"), "error": resp.get("error"), "sec": round(time.time() - t0, 1)}

    with out.open("a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(work, q) for q in todo]
        for k, fut in enumerate(as_completed(futs), 1):
            f.write(json.dumps(fut.result(), ensure_ascii=False) + "\n")
            f.flush()
            if k % 25 == 0:
                print(f"{k}/{len(todo)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="dataset root containing queries/ and Images/")
    ap.add_argument("--ids", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--extra", default="{}")
    a = ap.parse_args()
    run(a.ids, a.model, a.out, a.workers, json.loads(a.extra), a.root)


if __name__ == "__main__":
    main()
