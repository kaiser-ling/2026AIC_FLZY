"""RGB-only grounding LoRA training for Qwen3.5-27B with sequence-grouped 5-fold CV.

Input construction mirrors run_local_qwen35.py exactly: a single RGB image
(upscaled to 1920x1080 when low-res), the same SYSTEM_PROMPT/RGBONLY_PROMPT,
chat template with enable_thinking=False, and greedy evaluation. The training
target reuses the model's natural zero-shot response format:

    ```json
    [
        {"bbox_2d": [x1, y1, x2, y2], "label": "<query>"}
    ]
    ```

Only two augmentations: multi-query packing (all queries of one image as a
multi-turn conversation) and a target-containing random crop (skipped for queries
with relational/positional words). No horizontal flip.
"""
import argparse
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from PIL import Image
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    get_cosine_schedule_with_warmup,
)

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
RELATIONAL_PATTERN = re.compile(
    r"\b(left|right|closest|farthest|nearest|farther|closer|near|far|first|second|third|"
    r"last|front|behind|between|next to|beside|above|below|top|bottom|middle|center|"
    r"corner|edge|distance|camera)\b",
    re.IGNORECASE,
)

LOWRES_MAX_W = 640
LOWRES_MAX_H = 360
UPSCALE_W = 1920
UPSCALE_H = 1080
MAX_PIXELS = 2088960  # accommodates a 1920x1080 frame without downscaling
FALLBACK_MAX_PIXELS = 1605632  # OOM contingency, ~1512x1062
AREA_SAMPLING_RATIOS = (0.45, 0.35, 0.20)  # small <1%, medium 1-5%, large >=5%
PACK_PROB = 0.5
CROP_PROB = 0.3
CROP_AREA_MIN = 0.5
CROP_MARGIN = 0.05
LORA_TARGET_REGEX = (
    r".*language_model\.layers\.(3[2-9]|[45][0-9]|6[0-3])\."
    r"(self_attn\.(q|k|v)_proj|linear_attn\.in_proj_qkv)$"
)
EXPECTED_LORA_MODULES = 48  # 8 self_attn x (q,k,v) + 24 linear_attn x in_proj_qkv
LORA_ALL_LINEAR_REGEX = (
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate|up|down)_proj)$"
)
LORA_SCOPES = {
    # 16 full-attn layers x (q,k,v,o) + 48 linear-attn layers x (qkv,z,out) + 64 x (gate,up,down)
    "all_linear": (LORA_ALL_LINEAR_REGEX, 16 * 4 + 48 * 3 + 64 * 3),
    "top32_qkv": (LORA_TARGET_REGEX, EXPECTED_LORA_MODULES),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--queries", default="queries/queries.json")
    parser.add_argument("--model-path",
                        default="models/Qwen3.5-27B")
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--cv-file", type=Path, default=None)
    parser.add_argument("--holdout-all", action="store_true",
                        help="every --data-root record is validation; training comes from --train-files")
    parser.add_argument("--train-files", nargs="*", type=Path, default=[],
                        help="extra queries.json-format files (absolute image paths) added to training, "
                             "e.g. model-generated pseudo-labels from build_selfdistill_set.py")
    parser.add_argument("--lora-scope", choices=sorted(LORA_SCOPES), default="top32_qkv")
    parser.add_argument("--sample-mode", choices=["stratified", "images"], default="stratified",
                        help="images = each epoch visits every training image once (shuffled)")
    parser.add_argument("--eval-every", type=int, default=0,
                        help="run val predictions every N steps (0 = at every save)")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--examples-per-epoch", type=int, default=720,
                        help="0 = auto (train images in --sample-mode images, else train records)")
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=0, help="0 = full schedule")
    parser.add_argument("--eval-limit", type=int, default=0, help="0 = full val set")
    parser.add_argument("--max-pixels", type=int, default=MAX_PIXELS,
                        help="training-time image budget; 1605632 if OOM at 2088960")
    parser.add_argument("--eval-max-pixels", type=int, default=MAX_PIXELS,
                        help="val-time image budget, kept at run_local_qwen35 default")
    parser.add_argument("--pack-prob", type=float, default=PACK_PROB)
    parser.add_argument("--crop-prob", type=float, default=CROP_PROB)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--save-every", type=int, default=90)
    parser.add_argument("--eval-max-new-tokens", type=int, default=96)
    parser.add_argument("--eval-only", action="store_true",
                        help="skip training; load --adapter and run val predictions")
    parser.add_argument("--adapter", default="",
                        help="adapter checkpoint dir for --eval-only")
    parser.add_argument("--think-traces", type=Path, default=None,
                        help="JSONL of {id,query,reasoning,answer,source}: train single-turn "
                             "thinking traces instead of GT targets; forces pack/crop off "
                             "and disables train-time eval")
    parser.add_argument("--init-adapter", default="",
                        help="existing LoRA adapter dir to continue training from")
    parser.add_argument("--eval-name", default="",
                        help="output filename inside the fold dir for --eval-only")
    return parser.parse_args()


def load_records(root: Path, queries: str) -> dict[str, dict[str, Any]]:
    payload = json.loads((root / queries).read_text(encoding="utf-8"))
    records: dict[str, dict[str, Any]] = {}
    for record_id, raw in payload.items():
        bbox = [float(value) for value in raw["bbox"]]
        if len(bbox) != 4 or not (0 <= bbox[0] < bbox[2] <= 1 and 0 <= bbox[1] < bbox[3] <= 1):
            continue
        rgb_path = root / raw["visible"]
        if not rgb_path.is_file():
            continue
        records[record_id] = {
            "id": record_id,
            "sequence_id": record_id.split("_")[0],
            "rgb_path": rgb_path,
            "query": str(raw["query"]),
            "bbox": bbox,
        }
    return records


def load_or_create_cv(
    records: dict[str, dict[str, Any]],
    cv_path: Path,
    n_folds: int,
    seed: int,
) -> dict[str, list[str]]:
    if cv_path.is_file():
        folds = json.loads(cv_path.read_text(encoding="utf-8"))
        groups = sorted({record["sequence_id"] for record in records.values()})
        assigned = {seq for seqs in folds.values() for seq in seqs}
        if set(groups) != assigned:
            raise ValueError("CV file does not partition the dataset sequences")
        return {key: list(value) for key, value in sorted(folds.items())}
    groups = sorted({record["sequence_id"] for record in records.values()})
    rng = random.Random(seed)
    rng.shuffle(groups)
    chunk = math.ceil(len(groups) / n_folds)
    folds = {
        f"fold_{index}": groups[index * chunk : (index + 1) * chunk]
        for index in range(n_folds)
    }
    cv_path.parent.mkdir(parents=True, exist_ok=True)
    cv_path.write_text(json.dumps(folds, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return folds


def bbox_to_1000(bbox: list[float]) -> list[int]:
    return [round(min(1.0, max(0.0, value)) * 1000) for value in bbox]


def format_response(query: str, bbox: list[float]) -> str:
    """Assistant target text in the model's natural zero-shot format."""
    values = ", ".join(str(value) for value in bbox_to_1000(bbox))
    return (
        '```json\n[\n\t{"bbox_2d": [' + values + '], "label": "' + query + '"}\n]\n```'
    )


def target_area(record: dict[str, Any]) -> float:
    bbox = record["bbox"]
    return (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])


def area_bucket(record: dict[str, Any]) -> int:
    area = target_area(record)
    return 0 if area < 0.01 else 1 if area < 0.05 else 2


def robust_choice(
    record_ids: list[str],
    records: dict[str, dict[str, Any]],
    rng: random.Random,
) -> str:
    """Area-stratified, then sequence-, image-, query-balanced draw (v7 logic)."""
    buckets = [
        [record_id for record_id in record_ids if area_bucket(records[record_id]) == index]
        for index in range(3)
    ]
    available = [index for index, bucket in enumerate(buckets) if bucket]
    bucket = buckets[rng.choices(available, weights=[AREA_SAMPLING_RATIOS[i] for i in available], k=1)[0]]
    sequence_groups: dict[str, list[str]] = {}
    for record_id in bucket:
        sequence_groups.setdefault(records[record_id]["sequence_id"], []).append(record_id)
    candidates = sequence_groups[rng.choice(sorted(sequence_groups))]
    image_groups: dict[str, list[str]] = {}
    for record_id in candidates:
        image_groups.setdefault(str(records[record_id]["rgb_path"]), []).append(record_id)
    candidates = image_groups[rng.choice(sorted(image_groups))]
    return rng.choice(candidates)


def load_rgb_raw(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB").copy()


def upsample_if_lowres(image: Image.Image) -> Image.Image:
    w, h = image.size
    if w <= LOWRES_MAX_W or h <= LOWRES_MAX_H:
        return image.resize((UPSCALE_W, UPSCALE_H), Image.BICUBIC)
    return image


def try_crop(
    image: Image.Image,
    boxes: list[list[float]],
    rng: random.Random,
) -> tuple[Image.Image, list[list[float]]] | None:
    """Random crop containing all GT boxes with >=5% window margin, or None."""
    width, height = image.size
    ux1 = min(box[0] for box in boxes)
    uy1 = min(box[1] for box in boxes)
    ux2 = max(box[2] for box in boxes)
    uy2 = max(box[3] for box in boxes)
    box_w = (ux2 - ux1) * width
    box_h = (uy2 - uy1) * height
    r_min = max(box_w / ((1 - 2 * CROP_MARGIN) * width),
                box_h / ((1 - 2 * CROP_MARGIN) * height)) ** 2
    r_lo = max(CROP_AREA_MIN, r_min)
    if r_lo > 1.0:
        return None
    ratio = rng.uniform(r_lo, 1.0)
    win_w = max(1, round(width * math.sqrt(ratio)))
    win_h = max(1, round(height * math.sqrt(ratio)))
    x_lo = max(0.0, ux2 * width - (1 - CROP_MARGIN) * win_w)
    x_hi = min(width - win_w, ux1 * width - CROP_MARGIN * win_w)
    y_lo = max(0.0, uy2 * height - (1 - CROP_MARGIN) * win_h)
    y_hi = min(height - win_h, uy1 * height - CROP_MARGIN * win_h)
    if x_hi < x_lo or y_hi < y_lo:
        return None
    wx = rng.uniform(x_lo, x_hi) if x_hi > x_lo else x_lo
    wy = rng.uniform(y_lo, y_hi) if y_hi > y_lo else y_lo
    cropped = image.crop((round(wx), round(wy), round(wx + win_w), round(wy + win_h)))
    new_boxes = [
        [
            min(1.0, max(0.0, (box[0] * width - wx) / win_w)),
            min(1.0, max(0.0, (box[1] * height - wy) / win_h)),
            min(1.0, max(0.0, (box[2] * width - wx) / win_w)),
            min(1.0, max(0.0, (box[3] * height - wy) / win_h)),
        ]
        for box in boxes
    ]
    if any(box[2] - box[0] <= 0 or box[3] - box[1] <= 0 for box in new_boxes):
        return None
    return cropped, new_boxes


def build_train_messages(
    image: Image.Image,
    turns: list[tuple[str, list[float]]],
) -> list[dict[str, Any]]:
    """turns: ordered list of (query, bbox); the image sits in the first user turn."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
    ]
    for index, (query, bbox) in enumerate(turns):
        content: list[dict[str, Any]] = []
        if index == 0:
            content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": RGBONLY_PROMPT.format(query=query)})
        messages.append({"role": "user", "content": content})
        messages.append({
            "role": "assistant",
            "content": [{"type": "text", "text": format_response(query, bbox)}],
        })
    return messages


def assistant_spans(
    input_ids: list[int],
    header_ids: list[int],
    im_end_id: int,
) -> list[tuple[int, int]]:
    """(start, end_exclusive) spans covering assistant content + <|im_end|>."""
    spans: list[tuple[int, int]] = []
    cursor = 0
    header_len = len(header_ids)
    while cursor <= len(input_ids) - header_len:
        if input_ids[cursor : cursor + header_len] != header_ids:
            cursor += 1
            continue
        start = cursor + header_len
        try:
            end = input_ids.index(im_end_id, start)
        except ValueError:
            break
        spans.append((start, end + 1))
        cursor = end + 1
    return spans


def prepare_training_inputs(
    processor: Any,
    image: Image.Image,
    turns: list[tuple[str, list[float]]],
    header_ids: list[int],
    im_end_id: int,
    device: torch.device,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    """Inputs plus (kept_positions, kept_targets) for loss on assistant tokens only.

    kept_positions are the logit indices that predict each assistant token
    (position j predicts input_ids[j+1]), so logits are only materialised at
    those positions instead of the full ~248k-vocab sequence.
    """
    messages = build_train_messages(image, turns)
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    )
    ids = inputs["input_ids"][0].tolist()
    spans = assistant_spans(ids, header_ids, im_end_id)
    if len(spans) != len(turns):
        raise ValueError(f"assistant span count {len(spans)} != turns {len(turns)}")
    positions = [index for start, end in spans for index in range(start - 1, end - 1)]
    kept_cpu = torch.tensor(positions, dtype=torch.long)
    targets = inputs["input_ids"][0, kept_cpu + 1].to(device)
    kept = kept_cpu.to(device)
    batch = {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in inputs.items()
    }
    return batch, kept, targets


def prepare_think_inputs(
    processor: Any,
    image: Image.Image,
    trace: dict[str, Any],
    im_end_id: int,
    device: torch.device,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    """Single-turn thinking trace. The prompt is rendered exactly like the vLLM
    enable_thinking inference prompt (add_generation_prompt=True), and the
    completion is tokenized separately and concatenated, so the prefix is
    identical to inference by construction and loss covers every completion
    token: reasoning + \\n</think>\\n\\n + answer + <|im_end|>."""
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": RGBONLY_PROMPT.format(query=trace["query"])},
        ]},
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=True,
    )
    prompt_len = inputs["input_ids"].shape[1]
    completion = (
        trace["reasoning"].strip() + "\n</think>\n\n" + trace["answer"].strip()
    )
    suffix_ids = processor.tokenizer(
        completion, add_special_tokens=False)["input_ids"] + [im_end_id]
    input_ids = torch.cat(
        [inputs["input_ids"][0], torch.tensor(suffix_ids, dtype=torch.long)])
    inputs["input_ids"] = input_ids.unsqueeze(0)
    for key, value in inputs.items():
        # extend per-token fields (attention_mask->1, mm_token_type_ids->0=text)
        if isinstance(value, torch.Tensor) and value.shape[:1] == (1,) \
                and value.shape[1:] == (prompt_len,):
            pad_value = 1 if key == "attention_mask" else 0
            pad = torch.full(
                (1, len(suffix_ids)), pad_value, dtype=value.dtype)
            inputs[key] = torch.cat([value, pad], dim=1)
    positions = list(range(prompt_len - 1, input_ids.shape[0] - 1))
    kept_cpu = torch.tensor(positions, dtype=torch.long)
    targets = inputs["input_ids"][0, kept_cpu + 1].to(device)
    kept = kept_cpu.to(device)
    batch = {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in inputs.items()
    }
    return batch, kept, targets


def parse_bbox(text: str) -> list[float] | None:
    match = BBOX_PATTERN.search(text)
    if match:
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", match.group(1))]
    else:
        fallback = FALLBACK_BBOX_PATTERN.findall(text)
        nums = [float(x) for x in fallback[0]] if fallback else []
    if len(nums) != 4:
        return None
    if max(abs(v) for v in nums) <= 1.5:
        box = nums
    elif max(abs(v) for v in nums) <= 1005:
        box = [v / 1000.0 for v in nums]
    else:
        return None
    box = [min(1.0, max(0.0, v)) for v in box]
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return [round(v, 6) for v in box]


def predict_record(
    model: Any,
    processor: Any,
    record: dict[str, Any],
    max_new_tokens: int,
) -> tuple[list[float] | None, str]:
    image = upsample_if_lowres(load_rgb_raw(record["rgb_path"]))
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": RGBONLY_PROMPT.format(query=record["query"])},
        ]},
    ]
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
            use_cache=True,
        )
    trimmed = generated[:, inputs["input_ids"].shape[1]:]
    raw = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
    return parse_bbox(raw), raw


def box_iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def run_val_predictions(
    model: Any,
    processor: Any,
    records: dict[str, dict[str, Any]],
    val_ids: list[str],
    output_path: Path,
    max_new_tokens: int,
    eval_limit: int,
    log_handle: Any,
) -> tuple[int, int]:
    model.eval()
    selected = val_ids[: eval_limit] if eval_limit > 0 else val_ids
    ok = fail = hit = 0
    started = time.time()
    with output_path.open("w", encoding="utf-8") as out:
        for record_id in selected:
            record = records[record_id]
            try:
                box, raw = predict_record(model, processor, record, max_new_tokens)
            except Exception as exc:  # noqa: BLE001
                box, raw = None, f"exc: {exc}"
            iou_value = box_iou(box, record["bbox"]) if box is not None else 0.0
            if box is not None:
                ok += 1
            else:
                fail += 1
            if iou_value >= 0.5:
                hit += 1
            out.write(json.dumps({
                "id": record_id,
                "query": record["query"],
                "bbox": box,
                "iou": round(iou_value, 4),
                "raw": (raw or "")[:500],
            }, ensure_ascii=False) + "\n")
            out.flush()
    model.train()
    log(
        f"val_pred path={output_path.name} n={len(selected)} ok={ok} fail={fail} "
        f"acc50={hit / max(len(selected), 1):.4f} elapsed={time.time() - started:.0f}s",
        log_handle,
    )
    return ok, fail


def log(message: str, handle: Any) -> None:
    print(message, flush=True)
    handle.write(message + "\n")
    handle.flush()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_dir = args.output_root / f"fold{args.fold}"
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_records(args.data_root, args.queries)
    if args.holdout_all:
        val_groups = {record["sequence_id"] for record in records.values()}
        train_ids: list[str] = []
        val_ids = list(records)
    else:
        if args.cv_file is None:
            raise ValueError("--cv-file is required unless --holdout-all")
        folds = load_or_create_cv(records, args.cv_file, args.n_folds, args.seed)
        fold_key = f"fold_{args.fold}"
        if fold_key not in folds:
            raise ValueError(f"fold {args.fold} missing from {args.cv_file}")
        val_groups = set(folds[fold_key])
        train_ids = [
            record_id for record_id, record in records.items()
            if record["sequence_id"] not in val_groups
        ]
        val_ids = [
            record_id for record_id, record in records.items()
            if record["sequence_id"] in val_groups
        ]
    extra_counts: list[str] = []
    for train_file in args.train_files:
        extra = load_records(train_file.parent, train_file.name)
        overlap = set(extra) & set(records)
        if overlap:
            raise ValueError(f"{train_file}: {len(overlap)} ids collide with --data-root records")
        val_paths = {str(records[i]["rgb_path"]) for i in val_ids}
        leaked = [i for i, r in extra.items() if str(r["rgb_path"]) in val_paths]
        if leaked:
            raise ValueError(f"{train_file}: {len(leaked)} records share images with validation")
        records.update(extra)
        train_ids.extend(extra)
        extra_counts.append(f"{train_file.name}={len(extra)}")
    image_groups: dict[str, list[str]] = {}
    for record_id in train_ids:
        image_groups.setdefault(str(records[record_id]["rgb_path"]), []).append(record_id)

    think_traces: list[dict[str, Any]] | None = None
    if args.think_traces is not None:
        think_traces = [
            json.loads(line)
            for line in args.think_traces.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        unknown = [t["id"] for t in think_traces if t["id"] not in records]
        if unknown:
            raise ValueError(f"--think-traces: {len(unknown)} ids missing from --data-root")
        leaked = [
            t["id"] for t in think_traces
            if records[t["id"]]["sequence_id"] in val_groups
        ]
        if leaked:
            raise ValueError(f"--think-traces: {len(leaked)} traces use validation ids")
        args.pack_prob = 0.0
        args.crop_prob = 0.0

    log_path = output_dir / "train.log"
    with log_path.open("a", encoding="utf-8", buffering=1) as log_handle:
        log(f"fold={args.fold} cv_file={args.cv_file} holdout_all={args.holdout_all} "
            f"val_groups={len(val_groups)} train_files=[{' '.join(extra_counts)}]", log_handle)
        log(f"records={len(records)} train={len(train_ids)} train_images={len(image_groups)} "
            f"val={len(val_ids)} think_traces={len(think_traces) if think_traces else 0}",
            log_handle)
        if args.eval_only:
            eval_processor = AutoProcessor.from_pretrained(
                args.model_path, max_pixels=args.eval_max_pixels, local_files_only=True
            )
            model = AutoModelForImageTextToText.from_pretrained(
                args.model_path,
                dtype=torch.bfloat16,
                device_map="cuda",
                local_files_only=True,
            )
            model = PeftModel.from_pretrained(model, args.adapter)
            model.eval()
            if args.eval_name:
                out_name = args.eval_name
            else:
                step_name = Path(args.adapter).name.replace("checkpoint-", "step")
                out_name = f"val_pred_{step_name}_mp{args.eval_max_pixels}.jsonl"
            pred_path = output_dir / out_name
            log(
                f"eval_only adapter={args.adapter} out={out_name} "
                f"eval_max_pixels={args.eval_max_pixels}",
                log_handle,
            )
            run_val_predictions(
                model, eval_processor, records, val_ids, pred_path,
                args.eval_max_new_tokens, args.eval_limit, log_handle,
            )
            return
        processor = AutoProcessor.from_pretrained(
            args.model_path, max_pixels=args.max_pixels, local_files_only=True
        )
        eval_processor = processor
        if args.eval_max_pixels != args.max_pixels:
            eval_processor = AutoProcessor.from_pretrained(
                args.model_path, max_pixels=args.eval_max_pixels, local_files_only=True
            )
        model = AutoModelForImageTextToText.from_pretrained(
            args.model_path,
            dtype=torch.bfloat16,
            device_map="cuda",
            local_files_only=True,
        )
        tokenizer = processor.tokenizer
        im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        header_ids = [im_start_id] + tokenizer("assistant\n", add_special_tokens=False)["input_ids"]

        lora_regex, expected_modules = LORA_SCOPES[args.lora_scope]
        pattern = re.compile(lora_regex)
        available = dict(model.named_modules())
        targets = sorted(name for name in available if pattern.fullmatch(name))
        leaked = [name for name in targets if "mtp" in name or "visual" in name]
        assert not leaked, f"LoRA targets leaked into mtp/visual: {leaked}"
        if args.init_adapter:
            model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        else:
            if len(targets) != expected_modules:
                raise ValueError(
                    f"expected {expected_modules} LoRA targets, got {len(targets)}: {targets[:10]}")
            lora_config = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                target_modules=lora_regex,
                task_type=TaskType.CAUSAL_LM,
                bias="none",
            )
            model = get_peft_model(model, lora_config)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        # from_pretrained returns an eval-mode model; GradientCheckpointingLayer only
        # checkpoints when self.training, so without this the whole graph is kept.
        model.train()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        if hasattr(getattr(model.config, "text_config", None), "use_cache"):
            model.config.text_config.use_cache = False
        model.print_trainable_parameters()
        trainable = [p for p in model.parameters() if p.requires_grad]
        trainable_count = sum(p.numel() for p in trainable)
        log(
            f"lora_scope={args.lora_scope} init_adapter={args.init_adapter or '-'} "
            f"lora_r={args.lora_r} lora_alpha={args.lora_alpha} "
            f"lora_targets={len(targets)} trainable_params={trainable_count} "
            f"first_targets={targets[:4]} last_targets={targets[-4:]}",
            log_handle,
        )

        examples_per_epoch = args.examples_per_epoch
        if examples_per_epoch <= 0:
            if think_traces is not None:
                examples_per_epoch = len(think_traces)
            else:
                examples_per_epoch = (
                    len(image_groups) if args.sample_mode == "images" else len(train_ids))
        steps_per_epoch = math.ceil(examples_per_epoch / args.grad_accum)
        total_steps = steps_per_epoch * args.epochs
        if args.max_steps > 0:
            total_steps = min(total_steps, args.max_steps)
        optimizer = torch.optim.AdamW(
            trainable, lr=args.learning_rate, weight_decay=0.0, betas=(0.9, 0.95)
        )
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=total_steps
        )
        log(
            f"examples_per_epoch={examples_per_epoch} steps_per_epoch={steps_per_epoch} "
            f"total_steps={total_steps} lr={args.learning_rate} warmup={args.warmup_steps} "
            f"pack_prob={args.pack_prob} crop_prob={args.crop_prob} max_pixels={args.max_pixels} "
            f"sample_mode={args.sample_mode} epochs={args.epochs} grad_accum={args.grad_accum}",
            log_handle,
        )

        optimizer.zero_grad(set_to_none=True)
        global_step = 0
        micro = 0
        acc_loss = 0.0
        skipped = packed = cropped = 0
        last_eval_step = -1
        started = time.time()

        def save_and_eval(do_eval: bool = True) -> None:
            checkpoint = output_dir / f"checkpoint-{global_step}"
            model.save_pretrained(checkpoint)
            processor.save_pretrained(checkpoint)
            if not do_eval or think_traces is not None:
                return
            pred_path = output_dir / f"val_pred_step{global_step}.jsonl"
            torch.cuda.empty_cache()
            run_val_predictions(
                model, eval_processor, records, val_ids, pred_path,
                args.eval_max_new_tokens, args.eval_limit, log_handle,
            )

        stop = False
        for epoch in range(args.epochs):
            rng = random.Random(args.seed * 1000 + args.fold * 100 + epoch)
            if think_traces is not None:
                epoch_items: list[Any] = think_traces[:]
                rng.shuffle(epoch_items)
                epoch_items = epoch_items[:examples_per_epoch]
            elif args.sample_mode == "images":
                anchors = sorted(image_groups)
                epoch_items = []
                while len(epoch_items) < examples_per_epoch:
                    rng.shuffle(anchors)
                    epoch_items.extend(image_groups[path][0] for path in anchors)
                epoch_items = epoch_items[:examples_per_epoch]
            else:
                epoch_items = [robust_choice(train_ids, records, rng) for _ in range(examples_per_epoch)]
            if think_traces is not None:
                log(f"epoch={epoch + 1} think_traces={len(epoch_items)}", log_handle)
            else:
                log(
                    f"epoch={epoch + 1} sampled={len(epoch_items)} "
                    f"area_counts={[sum(area_bucket(records[i]) == b for i in epoch_items) for b in range(3)]}",
                    log_handle,
                )
            for anchor_item in epoch_items:
                if think_traces is not None:
                    anchor = records[anchor_item["id"]]
                else:
                    anchor = records[anchor_item]
                    members = image_groups.get(str(anchor["rgb_path"]), [anchor_item])
                    if rng.random() < args.pack_prob and len(members) > 1:
                        turn_ids = members[:]
                        rng.shuffle(turn_ids)
                        packed += 1
                    else:
                        turn_ids = [anchor_item]
                try:
                    image = load_rgb_raw(anchor["rgb_path"])
                    if think_traces is not None:
                        image = upsample_if_lowres(image)
                        inputs, kept, targets = prepare_think_inputs(
                            processor, image, anchor_item,
                            im_end_id, model.device,
                        )
                    else:
                        turns = [(records[i]["query"], list(records[i]["bbox"])) for i in turn_ids]
                        if rng.random() < args.crop_prob and all(
                            not RELATIONAL_PATTERN.search(query) for query, _ in turns
                        ):
                            result = try_crop(image, [box for _, box in turns], rng)
                            if result is not None:
                                image, new_boxes = result
                                turns = [(q, b) for (q, _), b in zip(turns, new_boxes)]
                                cropped += 1
                        image = upsample_if_lowres(image)
                        inputs, kept, targets = prepare_training_inputs(
                            processor, image, turns,
                            header_ids, im_end_id, model.device,
                        )
                    outputs = model(**inputs, logits_to_keep=kept)
                    loss = F.cross_entropy(
                        outputs.logits.float().view(-1, outputs.logits.size(-1)),
                        targets.view(-1),
                    )
                    (loss / args.grad_accum).backward()
                    if micro == 0:
                        gradient_max = max(
                            (float(p.grad.abs().max()) for p in trainable if p.grad is not None),
                            default=0.0,
                        )
                        if gradient_max <= 0:
                            raise RuntimeError("adapter received no gradient")
                        log(f"first_gradient_max={gradient_max:.6e}", log_handle)
                    acc_loss += float(loss.detach())
                    micro += 1
                except Exception as error:  # noqa: BLE001
                    skipped += 1
                    if skipped <= 10:
                        log(f"skip={type(error).__name__}:{str(error)[:200]}", log_handle)
                    # An OOM inside backward() leaves the autograd graph alive via
                    # the loop-scope tensors below; drop them and any partial grads
                    # so later examples can allocate again.
                    outputs = loss = None
                    inputs = kept = targets = None
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    continue
                if micro % args.grad_accum != 0:
                    continue
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 10 == 0:
                    elapsed = time.time() - started
                    log(
                        f"step={global_step}/{total_steps} "
                        f"loss={acc_loss / max(micro, 1):.4f} "
                        f"lr={scheduler.get_last_lr()[0]:.3e} examples={micro} "
                        f"skipped={skipped} packed={packed} cropped={cropped} "
                        f"ex_per_s={micro / max(elapsed, 1):.3f} "
                        f"memory_gib={torch.cuda.max_memory_allocated() / 1024 ** 3:.2f}",
                        log_handle,
                    )
                if global_step % args.save_every == 0:
                    do_eval = args.eval_every <= 0 or global_step % args.eval_every == 0
                    save_and_eval(do_eval)
                    if do_eval:
                        last_eval_step = global_step
                if global_step >= total_steps:
                    stop = True
                    break
            if stop:
                break
        if last_eval_step != global_step:
            save_and_eval()
        log(
            f"done steps={global_step} examples={micro} skipped={skipped} "
            f"packed={packed} cropped={cropped} elapsed={time.time() - started:.0f}s "
            f"peak_gib={torch.cuda.max_memory_allocated() / 1024 ** 3:.2f}",
            log_handle,
        )


if __name__ == "__main__":
    main()
