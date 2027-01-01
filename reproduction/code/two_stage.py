"""Two-stage inference for finals: (A) enumerate all instances of a noun per image, (B) crop re-grounding of small stage-1 boxes.
Shares prompt/model handling with run_local_qwen35.py."""
import argparse, json, re, time
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from run_local_qwen35 import SYSTEM_PROMPT, RGBONLY_PROMPT, MAX_PIXELS, load_rgb, parse_bbox

ENUM_SYSTEM = (
    "You are a precise visual grounding model. Locate every instance of the object category described by the query, "
    "including small, distant, partially visible or occluded instances. "
    'Return only compact JSON in the form [{"bbox_2d":[x1,y1,x2,y2]}, ...] with one entry per instance. '
    "Coordinates must be integers normalized to 0-1000 relative to the image width and height. "
    "Do not output explanations, labels, markdown, or additional keys."
)
ENUM_PROMPT = 'Locate every "{noun}" in the image. Return the bounding boxes of all instances.'
BOX_RE = re.compile(r'"bbox_2d"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]')
REL_RE = re.compile(r"\b(left|right|next to|beside|behind|in front|between|above|below|near|closest|nearest|farthest|furthest|first|second|third|fourth|fifth|last|middle|center|top|bottom|front|back|foreground|background)\b", re.I)


def parse_all(text):
    boxes = []
    for m in BOX_RE.findall(text):
        v = [float(x) for x in m]
        if max(abs(x) for x in v) <= 1.5: b = v
        elif max(abs(x) for x in v) <= 1005: b = [x / 1000.0 for x in v]
        else: continue
        b = [min(1.0, max(0.0, x)) for x in b]
        if b[2] > b[0] and b[3] > b[1]: boxes.append([round(x, 6) for x in b])
    return boxes


def generate(model, processor, image, system, user, max_new_tokens):
    messages = [{"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": user}]}]
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True,
                                           return_tensors="pt", enable_thinking=False).to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def crop_rect(box, frac, min_ctx=2.5):
    bw, bh = box[2] - box[0], box[3] - box[1]
    f = max(frac, min_ctx * bw, min_ctx * bh)
    f = min(f, 1.0)
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    x1, y1 = cx - f / 2, cy - f / 2
    x1 = min(max(x1, 0.0), 1.0 - f); y1 = min(max(y1, 0.0), 1.0 - f)
    return [x1, y1, x1 + f, y1 + f]


def map_back(b, r):
    w, h = r[2] - r[0], r[3] - r[1]
    return [round(r[0] + b[0] * w, 6), round(r[1] + b[1] * h, 6), round(r[0] + b[2] * w, 6), round(r[1] + b[3] * h, 6)]


def load_model(args):
    processor = AutoProcessor.from_pretrained(args.model_path, max_pixels=args.max_pixels)
    ip = getattr(processor, "image_processor", None)
    if ip is not None and getattr(ip, "max_pixels", 0): ip.max_pixels = args.max_pixels
    model = AutoModelForImageTextToText.from_pretrained(args.model_path, dtype=torch.bfloat16, device_map="auto")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
        print(f"adapter={args.adapter} merged", flush=True)
    model.eval()
    return model, processor


def done_keys(path, field):
    if not path.is_file(): return set()
    return {json.loads(l)[field] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["enum", "crop"], required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--queries", default="queries/queries.json")
    ap.add_argument("--items", type=Path, help="enum: enum_items.json")
    ap.add_argument("--stage1", type=Path, help="crop: stage-1 jsonl (model output)")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model-path", default="models/Qwen3.5-27B")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--max-pixels", type=int, default=MAX_PIXELS)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--area-thr", type=float, default=0.003)
    ap.add_argument("--frac-rel", type=float, default=0.5)
    ap.add_argument("--frac-nonrel", type=float, default=0.34)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--hint", action="store_true", help="enum: append 'at least N instances' hint from item min_count")
    ap.add_argument("--min-count-ge", type=int, default=0, help="enum: only items with min_count >= this")
    args = ap.parse_args()
    queries = json.loads((args.data_root / args.queries).read_text(encoding="utf-8"))

    if args.mode == "enum":
        items = json.loads(args.items.read_text(encoding="utf-8"))
        done = done_keys(args.output, "key")
        todo = [it for it in items if it["key"] not in done and it.get("min_count", 1) >= args.min_count_ge]
    else:
        from evaluate_committee import load_preds
        stage1 = load_preds(args.stage1)
        done = done_keys(args.output, "id")
        todo = []
        for qid, b in stage1.items():
            if qid in done or qid not in queries: continue
            if (b[2] - b[0]) * (b[3] - b[1]) < args.area_thr: todo.append(qid)
    if args.limit: todo = todo[: args.limit]
    print(f"mode={args.mode} done={len(done)} todo={len(todo)}", flush=True)
    if not todo: return
    model, processor = load_model(args)
    t0 = time.time(); n = 0
    with args.output.open("a", encoding="utf-8") as out:
        for it in todo:
            try:
                if args.mode == "enum":
                    rec = {"visible": it["image"]}
                    image = load_rgb(rec, args.data_root)
                    prompt = ENUM_PROMPT.format(noun=it["noun"])
                    if args.hint and it.get("min_count", 1) >= 2:
                        prompt += f' There are at least {it["min_count"]} instances in the image; make sure to include small, distant or partially occluded ones.'
                    raw = generate(model, processor, image, ENUM_SYSTEM, prompt, args.max_new_tokens)
                    entry = {"key": it["key"], "image": it["image"], "noun": it["noun"], "boxes": parse_all(raw), "raw": raw[:3000]}
                else:
                    rec = queries[it]; b = stage1[it]
                    rel = bool(REL_RE.search(rec["query"]))
                    r = crop_rect(b, args.frac_rel if rel else args.frac_nonrel)
                    image = load_rgb(rec, args.data_root); W, H = image.size
                    crop = image.crop((int(r[0] * W), int(r[1] * H), int(r[2] * W), int(r[3] * H))).resize((W, H), Image.Resampling.BICUBIC)
                    raw = generate(model, processor, crop, SYSTEM_PROMPT, RGBONLY_PROMPT.format(query=rec["query"]), 96)
                    cb = parse_bbox(raw)
                    entry = {"id": it, "query": rec["query"], "stage1": b, "rel": rel, "crop": r,
                             "bbox": map_back(cb, r) if cb else None, "crop_bbox": cb, "raw": raw[:300]}
            except Exception as exc:  # noqa: BLE001
                entry = {("key" if args.mode == "enum" else "id"): it["key"] if args.mode == "enum" else it, "error": f"exc: {exc}"}
            out.write(json.dumps(entry, ensure_ascii=False) + "\n"); out.flush(); n += 1
            if n % 10 == 0: print(f"progress {n}/{len(todo)} rate={n / (time.time() - t0):.3f}/s", flush=True)
    print(f"DONE n={n} elapsed={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
