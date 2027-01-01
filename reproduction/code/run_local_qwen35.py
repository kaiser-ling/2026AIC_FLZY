"""Local zero-shot RGB-only grounding inference with Qwen3.5-27B.

Runs the 808-record RGBDT training set through a locally hosted
Qwen/Qwen3.5-27B via HF Transformers, using the exact ``rgbonly`` prompt
variant from run_api_grounding.py (system + user text verbatim), parses
{"bbox_2d":[x1,y1,x2,y2]} in 0-1000 coordinates and writes normalized
[0,1] predictions to JSONL.
"""
import argparse
import json
import re
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

SYSTEM_PROMPT = (
    "You are a precise visual grounding model. Locate the single target described by the query. "
    'Return only compact JSON in the form {"bbox_2d":[x1,y1,x2,y2]}. '
    "Coordinates must be integers normalized to 0-1000 relative to the RGB image width and height. "
    "Do not output explanations, labels, markdown, or additional keys."
)
RGBONLY_PROMPT = (
    'Locate the object in the image described by the query: "{query}"\n'
    "Return its bounding box."
)

BBOX_PATTERN = re.compile(r'"bbox_2d"\s*:\s*\[([^\]]+)\]')
FALLBACK_BBOX_PATTERN = re.compile(
    r"[\[(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*"
    r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\])]"
)

LOWRES_MAX_W = 640
LOWRES_MAX_H = 360
UPSCALE_W = 1920
UPSCALE_H = 1080
MAX_PIXELS = 2088960  # accommodates a 1920x1080 frame without downscaling
EXEMPLAR_MAX_EDGE = 1280
MODEL_NAME = "local/Qwen3.5-27B"


def load_rgb(record: dict, data_root: Path,
             upscale_all: tuple[int, int] | None = None) -> Image.Image:
    """Return the RGB frame; upscale-all mode resizes every image to the
    target size, otherwise low-res frames go to 1920x1080."""
    image = Image.open(data_root / record["visible"]).convert("RGB")
    w, h = image.size
    if upscale_all is not None:
        return image.resize(upscale_all, Image.Resampling.BICUBIC)
    if w <= LOWRES_MAX_W or h <= LOWRES_MAX_H:
        image = image.resize((UPSCALE_W, UPSCALE_H), Image.Resampling.BICUBIC)
    return image


def load_exemplar_rgb(path: Path, cap: bool = True) -> Image.Image:
    """Exemplar image: no low-res upsample (matches the API version). With
    cap=True it is additionally resized to <=1280 longest edge to bound
    context length; cap=False keeps the original size like the API."""
    image = Image.open(path).convert("RGB")
    if cap:
        image.thumbnail(
            (EXEMPLAR_MAX_EDGE, EXEMPLAR_MAX_EDGE), Image.Resampling.BICUBIC)
    return image


def parse_bbox(text: str, width: float = None, height: float = None) -> list:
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


def build_messages(image: Image.Image, query: str,
                   exemplars: list[tuple[Image.Image, dict]] | None = None) -> list:
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
    ]
    for ex_image, ex_record in exemplars or []:
        messages.append({"role": "user", "content": [
            {"type": "image", "image": ex_image},
            {"type": "text", "text": RGBONLY_PROMPT.format(query=ex_record["query"])},
        ]})
        box1000 = [round(v * 1000) for v in ex_record["bbox"]]
        messages.append({"role": "assistant", "content": [
            {"type": "text", "text": json.dumps({"bbox_2d": box1000})},
        ]})
    messages.append({"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": RGBONLY_PROMPT.format(query=query)},
    ]})
    return messages


def generate_once(model, processor, record: dict, data_root: Path,
                  max_new_tokens: int,
                  exemplars: list[tuple[Image.Image, dict]] | None = None,
                  upscale_all: tuple[int, int] | None = None) -> str:
    image = load_rgb(record, data_root, upscale_all)
    messages = build_messages(image, record["query"], exemplars)
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    )
    inputs = inputs.to(model.device)
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    trimmed = generated[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--queries", default="queries/queries.json")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-path",
                        default="models/Qwen3.5-27B")
    parser.add_argument("--adapter", default=None,
                        help="optional LoRA adapter dir (self-distilled student) merged onto --model-path")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--max-pixels", type=int, default=MAX_PIXELS)
    parser.add_argument("--prompt-variant", choices=["rgbonly", "fewshot_rgb"],
                        default="rgbonly")
    parser.add_argument("--exemplar-queries", type=Path, default=None,
                        help="queries.json whose first N records act as exemplars")
    parser.add_argument("--exemplar-count", type=int, default=3)
    parser.add_argument("--exemplar-ids", type=Path, default=None,
                        help="JSON list of record ids; overrides first-N selection")
    parser.add_argument("--upscale-all-to", default=None,
                        help="e.g. 2560x1440: bicubic-resize every image to WxH")
    parser.add_argument("--exemplar-fullres", action="store_true",
                        help="do not cap exemplar images at 1280 edge")
    args = parser.parse_args()

    upscale_all = None
    if args.upscale_all_to:
        upscale_all = tuple(int(v) for v in args.upscale_all_to.lower().split("x"))
        if len(upscale_all) != 2:
            raise ValueError(f"bad --upscale-all-to: {args.upscale_all_to}")

    exemplars: list[tuple[Image.Image, dict]] = []
    if args.prompt_variant == "fewshot_rgb":
        if not args.exemplar_queries:
            raise ValueError("--prompt-variant fewshot_rgb requires --exemplar-queries")
        ex_queries = json.loads(
            args.exemplar_queries.read_text(encoding="utf-8"))
        ex_root = args.exemplar_queries.parent.parent
        if args.exemplar_ids:
            ex_ids = json.loads(args.exemplar_ids.read_text(encoding="utf-8"))
            ex_records = [ex_queries[i] for i in ex_ids[: args.exemplar_count]]
        else:
            ex_records = list(ex_queries.values())[: args.exemplar_count]
        for ex_record in ex_records:
            exemplars.append(
                (load_exemplar_rgb(ex_root / ex_record["visible"],
                                   cap=not args.exemplar_fullres),
                 ex_record))
        print(f"exemplars={len(exemplars)} sizes={[im.size for im, _ in exemplars]}",
              flush=True)
    model_name = f"{MODEL_NAME}/{args.prompt_variant}"
    if args.adapter:
        model_name += f"+{Path(args.adapter).parent.name}/{Path(args.adapter).name}"

    queries = json.loads((args.data_root / args.queries).read_text(encoding="utf-8"))
    items = list(queries.items())[args.start:]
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
    print(f"total={len(items)} done={len(done)} todo={len(todo)} model={model_name}", flush=True)
    if not todo:
        print("DONE ok=0 fail=0 elapsed=0s", flush=True)
        return

    processor = AutoProcessor.from_pretrained(args.model_path, max_pixels=args.max_pixels)
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is not None and getattr(image_processor, "max_pixels", 0):
        image_processor.max_pixels = args.max_pixels
    probe = load_rgb(todo[0][1], args.data_root, upscale_all)
    grid = processor.image_processor(images=[probe], return_tensors="pt")["image_grid_thw"][0]
    print(f"max_pixels={args.max_pixels} size={image_processor.size} "
          f"probe_image={probe.size} grid_thw={grid.tolist()}", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload()
        print(f"adapter={args.adapter} merged", flush=True)
    model.eval()
    print(f"device_map={getattr(model, 'hf_device_map', model.device)}", flush=True)

    t0 = time.time()
    ok = fail = 0
    with args.output.open("a", encoding="utf-8") as out:
        for qid, record in todo:
            try:
                raw = generate_once(model, processor, record, args.data_root,
                                    args.max_new_tokens, exemplars, upscale_all)
                box = parse_bbox(raw)
                err = None if box is not None else f"parse_fail: {raw[:200]}"
            except Exception as exc:  # noqa: BLE001
                raw, box, err = "", None, f"exc: {exc}"
            entry = {
                "id": qid,
                "query": record["query"],
                "model": model_name,
                "bbox": box,
                "raw": (raw or "")[:500],
            }
            if box is not None:
                ok += 1
            else:
                fail += 1
                entry["error"] = err
            out.write(json.dumps(entry, ensure_ascii=False) + "\n")
            out.flush()
            if (ok + fail) % 25 == 0:
                rate = (ok + fail) / max(time.time() - t0, 1e-6)
                print(f"progress ok={ok} fail={fail} rate={rate:.2f}/s", flush=True)
    print(f"DONE ok={ok} fail={fail} elapsed={time.time() - t0:.0f}s "
          f"peak_gib={torch.cuda.max_memory_allocated() / 1024 ** 3:.2f}",
          flush=True)


if __name__ == "__main__":
    main()
