"""Re-ground a subset of finals queries with IR / Depth imagery (route 2).
Reads only queries.json + images; stage-1 model outputs may be passed for
--ids selection."""
import argparse, json, re, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from run_local_qwen35 import SYSTEM_PROMPT, MAX_PIXELS, LOWRES_MAX_W, LOWRES_MAX_H, UPSCALE_W, UPSCALE_H, parse_bbox
from two_stage import load_model

THERMAL = re.compile(r"\b(thermal|thermally|heat|heated|warm|warmer|warmest|hot|hottest|cold|colder|coldest|cool|cooler|glow|glowing|temperature|infrared)\b", re.I)
DEPTHW = re.compile(r"\b(closest|nearest|farthest|furthest|closer|farther|nearer|further|close to the camera|near the camera|far from the camera|depth|distance|distant)\b", re.I)

PROMPTS = {
    "ir": 'The image is a thermal infrared frame (brighter = warmer). Locate the target described by the query: "{query}"',
    "rgb_ir": 'The first image is the RGB frame, the second is the spatially aligned thermal infrared frame of the same scene (brighter = warmer). Locate the target in the RGB frame described by the query: "{query}"',
    "rgb_depth": 'The first image is the RGB frame, the second is the spatially aligned depth map of the same scene (brighter = closer to the camera). Locate the target in the RGB frame described by the query: "{query}"',
}


def to_rgb8(path):
    im = Image.open(path)
    arr = np.array(im)
    if arr.ndim == 3: arr = arr[..., :3]
    if arr.dtype != np.uint8:  # 16-bit depth: larger = farther, 0 = invalid; render brighter = closer
        a = arr.astype(np.float32); valid = a > 0
        lo, hi = (np.percentile(a[valid], 1), np.percentile(a[valid], 99)) if valid.any() else (0.0, 1.0)
        arr = np.clip((1.0 - (a - lo) / max(hi - lo, 1e-6)) * 255, 0, 255).astype(np.uint8)
        arr[~valid] = 0
    im = Image.fromarray(arr)
    return im.convert("RGB")


def load_pair(record, root, key):
    rgb = Image.open(root / record["visible"]).convert("RGB")
    aux = to_rgb8(root / record[key])
    if aux.size != rgb.size: aux = aux.resize(rgb.size, Image.Resampling.BICUBIC)
    w, h = rgb.size
    if w <= LOWRES_MAX_W or h <= LOWRES_MAX_H:
        rgb = rgb.resize((UPSCALE_W, UPSCALE_H), Image.Resampling.BICUBIC)
        aux = aux.resize((UPSCALE_W, UPSCALE_H), Image.Resampling.BICUBIC)
    return rgb, aux


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--queries", default="queries/queries.json")
    ap.add_argument("--mode", choices=list(PROMPTS), required=True)
    ap.add_argument("--select", choices=["thermal", "depth", "all"], default=None)
    ap.add_argument("--ids", type=Path, default=None, help="json list of query ids")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model-path", default="models/Qwen3.5-27B")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--max-pixels", type=int, default=MAX_PIXELS)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    Q = json.load(open(args.data_root / args.queries, encoding="utf-8"))
    if args.ids: ids = json.load(open(args.ids))
    else:
        pat = {"thermal": THERMAL, "depth": DEPTHW}.get(args.select)
        ids = [q for q, r in Q.items() if pat is None or pat.search(r["query"])]
    done = set()
    if args.output.is_file():
        done = {json.loads(l)["id"] for l in args.output.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [q for q in ids if q not in done]
    if args.limit: todo = todo[:args.limit]
    print(f"mode={args.mode} select={args.select} total={len(ids)} todo={len(todo)}", flush=True)
    model, processor = load_model(args)
    key = "infrared" if "ir" in args.mode else "depth"
    t0 = time.time()
    with open(args.output, "a", encoding="utf-8") as f:
        for i, q in enumerate(todo, 1):
            rec = Q[q]
            rgb, aux = load_pair(rec, args.data_root, key)
            content = [{"type": "image", "image": aux}] if args.mode == "ir" else [{"type": "image", "image": rgb}, {"type": "image", "image": aux}]
            content.append({"type": "text", "text": PROMPTS[args.mode].format(query=rec["query"])})
            messages = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]}, {"role": "user", "content": content}]
            inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", enable_thinking=False).to(model.device)
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            text = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            f.write(json.dumps({"id": q, "mode": args.mode, "bbox": parse_bbox(text), "raw": text[:200], "model": f"local/Qwen3.5-27B+{args.mode}" + (f"+{Path(args.adapter).name}" if args.adapter else "")}) + "\n"); f.flush()
            if i % 10 == 0: print(f"progress {i}/{len(todo)} rate={i/(time.time()-t0):.3f}/s", flush=True)
    print(f"DONE n={len(todo)} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
