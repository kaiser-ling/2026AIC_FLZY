"""Pure API inference for RGBT grounding via an OpenAI-compatible endpoint.

Sends RGB + infrared + rendered depth images with the FULL prompt variant,
parses {"bbox_2d":[x1,y1,x2,y2]} in 0-1000 coordinates and writes normalized
[0,1] predictions to JSONL plus a submission JSON.
"""
import argparse
import base64
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import requests

SYSTEM_PROMPT = (
    "You are a precise visual grounding model. Locate the single target described by the query. "
    'Return only compact JSON in the form {"bbox_2d":[x1,y1,x2,y2]}. '
    "Coordinates must be integers normalized to 0-1000 relative to the RGB image width and height. "
    "Do not output explanations, labels, markdown, or additional keys."
)
FULL_REAL_PROMPT = (
    "Picture 1 is RGB. Picture 2 is the aligned thermal infrared image. Picture 3 is the aligned depth image, "
    "where brighter valid pixels are nearer and black pixels are invalid. Use RGB as the primary appearance cue, "
    "infrared as supplementary thermal evidence, and depth as supplementary geometry. If the infrared or depth "
    "image is dark, noisy, or uninformative, rely on RGB alone. The scene may contain multiple similar objects. "
    "Select the unique one that matches the query's color, position, ordinal description, and relations to nearby "
    "objects; do not default to the largest or most salient one. The target may be very small or only partially "
    "visible; if partially visible, box only the visible region. When the query mentions text, signs, or displays, "
    "read the visible text to identify the correct one. "
    'Target query: "{query}"\nReturn the target box in the shared RGB coordinate system.'
)
MINIMAL_PROMPT = (
    "Picture 1 is RGB, Picture 2 is the aligned infrared image, Picture 3 is the aligned depth image "
    "(brighter means nearer, black means invalid). "
    'Query: "{query}"\nReturn the box of the queried object in the RGB image.'
)
RGBONLY_PROMPT = (
    'Locate the object in the image described by the query: "{query}"\n'
    "Return its bounding box."
)


def fewshot_messages(record, data_root, exemplars):
    """RGB-only few-shot: exemplar (image, query)->assistant(target box) pairs first.

    exemplars: list of (record, exemplar_data_root) — images come from the
    training dataset root, which may differ from the inference root.
    """
    messages = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]}]
    for rec, ex_root in exemplars:
        url = encode_bgr(imread_any(ex_root / rec["visible"], cv2.IMREAD_COLOR), ".jpg", 88)
        messages.append({"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": RGBONLY_PROMPT.format(query=rec["query"])},
        ]})
        box1000 = [round(v * 1000) for v in rec["bbox"]]
        messages.append({"role": "assistant", "content": [
            {"type": "text", "text": json.dumps({"bbox_2d": box1000})},
        ]})
    rgb = imread_any(data_root / record["visible"], cv2.IMREAD_COLOR)
    h, w = rgb.shape[:2]
    if w <= LOWRES_MAX_W or h <= LOWRES_MAX_H:
        rgb = cv2.resize(rgb, (UPSCALE_W, UPSCALE_H), interpolation=cv2.INTER_CUBIC)
    messages.append({"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": encode_bgr(rgb, ".jpg", 92)}},
        {"type": "text", "text": RGBONLY_PROMPT.format(query=record["query"])},
    ]})
    return messages

BBOX_PATTERN = re.compile(r'"bbox_2d"\s*:\s*\[([^\]]+)\]')
FALLBACK_BBOX_PATTERN = re.compile(
    r"[\[(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*"
    r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\])]"
)

DEPTH_MIN_MM = 300
DEPTH_MAX_MM = 19999
LOWRES_MAX_W = 640
LOWRES_MAX_H = 360
UPSCALE_W = 1920
UPSCALE_H = 1080


def imread_any(path, flags):
    """cv2.imread fails on non-ASCII Windows paths; decode from bytes instead."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, flags)
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    return image


def read_depth_mm(depth_path):
    depth = imread_any(depth_path, cv2.IMREAD_UNCHANGED)
    if depth.ndim == 3:
        depth = depth[..., 0]
    return depth.astype(np.float32)


def render_depth_gray(depth_mm):
    valid = (depth_mm >= DEPTH_MIN_MM) & (depth_mm <= DEPTH_MAX_MM)
    rendered = np.zeros(depth_mm.shape, dtype=np.uint8)
    if valid.any():
        low, high = np.percentile(depth_mm[valid], [2, 98])
        if high <= low:
            high = low + 1
        normalized = (np.clip(depth_mm, low, high) - low) / (high - low)
        rendered[valid] = np.rint(1 + (1.0 - normalized[valid]) * 254).astype(np.uint8)
    return rendered


def encode_bgr(image, ext, quality=90):
    ok, buf = cv2.imencode(ext, image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise OSError("imencode failed")
    mime = "image/jpeg" if ext == ".jpg" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf.tobytes()).decode()


def load_modalities(record, data_root, upsample_lowres=True):
    """Return (rgb_url, ir_url, depth_url); RGB may be upscaled to 1920x1080."""
    rgb = imread_any(data_root / record["visible"], cv2.IMREAD_COLOR)
    h, w = rgb.shape[:2]
    if upsample_lowres and (w <= LOWRES_MAX_W or h <= LOWRES_MAX_H):
        rgb = cv2.resize(rgb, (UPSCALE_W, UPSCALE_H), interpolation=cv2.INTER_CUBIC)
    rgb_url = encode_bgr(rgb, ".jpg", quality=92)

    ir = imread_any(data_root / record["infrared"], cv2.IMREAD_UNCHANGED)
    if ir.ndim == 3:
        ir = ir[..., 0]
    ir_url = "data:image/png;base64," + base64.b64encode(
        cv2.imencode(".png", ir)[1].tobytes()
    ).decode()

    depth_url = encode_bgr(render_depth_gray(read_depth_mm(data_root / record["depth"])), ".png")
    return rgb_url, ir_url, depth_url


def parse_bbox(text, width=None, height=None):
    """Return normalized [x1,y1,x2,y2] in [0,1] or None."""
    match = BBOX_PATTERN.search(text)
    if match:
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", match.group(1))]
    else:
        fallback = FALLBACK_BBOX_PATTERN.findall(text)
        nums = [float(x) for x in fallback[0]] if fallback else []
    if len(nums) != 4:
        return None
    x1, y1, x2, y2 = nums
    if max(abs(v) for v in nums) <= 1.5:  # already normalized
        box = nums
    elif max(abs(v) for v in nums) <= 1005:  # 0-1000 grid
        box = [v / 1000.0 for v in nums]
    elif width and height:  # pixel coords
        box = [x1 / width, y1 / height, x2 / width, y2 / height]
    else:
        return None
    box = [min(1.0, max(0.0, v)) for v in box]
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return [round(v, 6) for v in box]


def call_api(session, args, record, data_root):
    variant = getattr(args, "prompt_variant", "full")
    if variant == "fewshot_rgb":
        exemplars = getattr(args, "_exemplars", None)
        if exemplars is None:
            src = Path(getattr(args, "exemplar_queries", None) or (data_root / "queries/queries.json"))
            src_root = src.parent.parent if src.parent.name == "queries" else data_root
            queries = json.loads(src.read_text(encoding="utf-8"))
            exemplars = [(queries[k], src_root) for k in list(queries)[:3]]
            args._exemplars = exemplars
        messages = fewshot_messages(record, data_root, exemplars)
    else:
        rgb_url, ir_url, depth_url = load_modalities(record, data_root, args.upsample_lowres)
        if variant == "rgbonly":
            content = [
                {"type": "image_url", "image_url": {"url": rgb_url}},
                {"type": "text", "text": RGBONLY_PROMPT.format(query=record["query"])},
            ]
        else:
            prompt = MINIMAL_PROMPT if variant == "minimal" else FULL_REAL_PROMPT
            content = [
                {"type": "image_url", "image_url": {"url": rgb_url}},
                {"type": "image_url", "image_url": {"url": ir_url}},
                {"type": "image_url", "image_url": {"url": depth_url}},
                {"type": "text", "text": prompt.format(query=record["query"])},
            ]
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": content},
        ]
    payload = {
        "model": args.model,
        "messages": messages,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    if args.thinking != "default":
        payload["enable_thinking"] = args.thinking == "on"
    headers = {"Authorization": f"Bearer {args.api_key}", "Content-Type": "application/json"}
    last_err = None
    for attempt in range(args.retries):
        try:
            resp = session.post(
                f"{args.base_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=args.timeout,
            )
            if resp.status_code == 200:
                text = resp.json()["choices"][0]["message"]["content"]
                box = parse_bbox(text)
                if box is not None:
                    return box, text, None
                last_err = f"parse_fail: {text[:200]}"
            elif resp.status_code == 400 and "enable_thinking" in resp.text and "enable_thinking" in payload:
                payload.pop("enable_thinking")
                last_err = "http_400: enable_thinking unsupported, retrying without it"
                continue
            elif resp.status_code == 429:
                retry_after = resp.headers.get("Retry-After")
                wait = float(retry_after) if retry_after else min(15 * (attempt + 1), 90)
                last_err = f"http_429: rate limited (wait {wait:.0f}s)"
                time.sleep(wait)
                continue
            else:
                last_err = f"http_{resp.status_code}: {resp.text[:200]}"
        except Exception as exc:  # noqa: BLE001
            last_err = f"exc: {exc}"
        time.sleep(min(2 ** attempt * 2, 20))
    return None, None, last_err


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--queries", default="queries/queries.json")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default="qwen3-vl-plus")
    parser.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=6)
    parser.add_argument("--thinking", choices=["off", "on", "default"], default="off")
    parser.add_argument("--prompt-variant", choices=["full", "minimal", "rgbonly", "fewshot_rgb"], default="full")
    parser.add_argument("--exemplar-queries", type=Path, default=None,
                        help="queries.json containing exemplar boxes (defaults to data-root's own)")
    parser.add_argument("--no-upsample", dest="upsample_lowres", action="store_false")
    args = parser.parse_args()

    queries = json.loads((args.data_root / args.queries).read_text(encoding="utf-8"))
    items = list(queries.items())
    if args.sample:
        import random

        items = random.Random(args.seed).sample(items, min(args.sample, len(items)))
    else:
        items = items[args.start :]
        if args.limit:
            items = items[: args.limit]

    done = set()
    if args.output.is_file():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                if entry.get("bbox") is not None:
                    done.add(entry["id"])
    todo = [(k, v) for k, v in items if k not in done]
    print(f"total={len(items)} done={len(done)} todo={len(todo)} model={args.model}")

    session = requests.Session()
    t0 = time.time()
    ok = fail = 0
    with args.output.open("a", encoding="utf-8") as out, ThreadPoolExecutor(args.workers) as pool:
        futures = {
            pool.submit(call_api, session, args, record, args.data_root): qid
            for qid, record in todo
        }
        for fut in as_completed(futures):
            qid = futures[fut]
            try:
                box, raw, err = fut.result()
            except Exception as exc:  # noqa: BLE001
                box, raw, err = None, None, f"worker_exc: {exc}"
            entry = {"id": qid, "query": todo and queries[qid]["query"], "model": args.model}
            if box is not None:
                ok += 1
                entry.update(bbox=box, raw=raw[:500] if raw else "")
            else:
                fail += 1
                entry.update(bbox=None, error=err)
            out.write(json.dumps(entry, ensure_ascii=False) + "\n")
            out.flush()
            if (ok + fail) % 20 == 0:
                rate = (ok + fail) / max(time.time() - t0, 1e-6)
                print(f"progress ok={ok} fail={fail} rate={rate:.2f}/s", flush=True)
    print(f"DONE ok={ok} fail={fail} elapsed={time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
