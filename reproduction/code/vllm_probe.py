"""vLLM offline-inference probe for local Qwen3.5-27B.

Reuses the prompt/parse helpers from run_local_qwen35.py verbatim so the
token stream matches the HF reference pipeline. Modes:

  smoke  : run the first --limit finals queries, dump raw text
  align  : run the first --limit finals queries, compare normalized bboxes
           vs an HF reference jsonl (IoU>=0.9 counts as agreement)
  sample : throughput probe, first --limit queries with n=8 sampling

--num-samples N>0 adds, per query, a second sampled request (n=N) issued in
the same LLM instance alongside a greedy request identical to the legacy
one. Rows gain samples/sample_raws/sample_params fields and are appended
per chunk; rerunning skips ids already present in --out (resume).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from run_local_qwen35 import (  # noqa: E402
    MAX_PIXELS,
    MODEL_NAME,
    build_messages,
    load_exemplar_rgb,
    load_rgb,
    parse_bbox,
)
from parsing import validate_bbox  # noqa: E402

DEFAULT_MODEL = "models/Qwen3.5-27B"
DEFAULT_DATA = "data/semifinal"


def iou(a: list, b: list) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1])
    ub = (b[2] - b[0]) * (b[3] - b[1])
    union = ua + ub - inter
    return inter / union if union > 0 else 0.0


def gpu_mem_gib() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True)
        return float(out.strip().splitlines()[0]) / 1024.0
    except Exception:
        return -1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "align", "sample"], required=True)
    ap.add_argument("--model-path", default=DEFAULT_MODEL)
    ap.add_argument("--data-root", type=Path, default=Path(DEFAULT_DATA))
    ap.add_argument("--queries", default="queries/queries.json")
    ap.add_argument("--prompt-variant", choices=["rgbonly", "fewshot_rgb"],
                    default="rgbonly")
    ap.add_argument("--exemplar-queries", type=Path, default=None,
                    help="queries.json whose first N records act as exemplars")
    ap.add_argument("--exemplar-count", type=int, default=3)
    ap.add_argument("--exemplar-ids", type=Path, default=None,
                    help="JSON list of record ids; overrides first-N selection")
    ap.add_argument("--exemplar-fullres", action="store_true",
                    help="do not cap exemplar images at 1280 edge")
    ap.add_argument("--adapter", default=None,
                    help="LoRA adapter dir; enables enable_lora")
    ap.add_argument("--max-lora-rank", type=int, default=16)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--max-model-len", type=int, default=12288)
    ap.add_argument("--max-pixels", type=int, default=MAX_PIXELS)
    ap.add_argument("--gpu-frac", type=float, default=0.85)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=None,
                    help="explicit value wins; defaults to 0.7 for "
                         "--num-samples requests, 0.0 otherwise")
    ap.add_argument("--top-p", type=float, default=None,
                    help="explicit value wins; defaults to 0.95 for "
                         "--num-samples requests, 1.0 otherwise")
    ap.add_argument("--seed", type=int, default=1234,
                    help="seed for --num-samples requests")
    ap.add_argument("--num-samples", type=int, default=0,
                    help=">0 adds a sampled request (n=N) per query next to "
                         "the greedy one; chunked resumable output")
    ap.add_argument("--chunk-size", type=int, default=256,
                    help="queries per generation round when --num-samples>0")
    ap.add_argument("--reference", type=Path, default=None,
                    help="HF reference jsonl for align mode")
    ap.add_argument("--only-ids", type=Path, default=None,
                    help="JSON list of query ids to run (retry mode)")
    ap.add_argument("--full-raws", action="store_true",
                    help="store untruncated main/sample texts (cold-start traces)")
    ap.add_argument("--enable-thinking", action="store_true",
                    help="Qwen3.5 thinking mode; bbox parsed after </think>")
    ap.add_argument("--main-temperature", type=float, default=0.0,
                    help="temperature of the main (non-sample) answer; 0 = greedy")
    ap.add_argument("--top-k", type=int, default=-1, help="-1 = disabled")
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--summary", type=Path, default=None)
    args = ap.parse_args()

    import torch  # noqa: E402
    from vllm import LLM, SamplingParams  # noqa: E402
    from vllm.lora.request import LoRARequest  # noqa: E402

    queries = json.loads(
        (args.data_root / args.queries).read_text(encoding="utf-8"))
    items = list(queries.items())
    if args.only_ids:
        keep = set(json.loads(args.only_ids.read_text(encoding="utf-8")))
        items = [(k, v) for k, v in items if k in keep]
    if args.limit:
        items = items[: args.limit]
    print(f"mode={args.mode} items={len(items)} adapter={args.adapter}",
          flush=True)

    ref_bbox = {}
    if args.reference is not None:
        for line in args.reference.read_text(encoding="utf-8").splitlines():
            if line.strip():
                e = json.loads(line)
                ref_bbox[e["id"]] = e.get("bbox")

    done_ids = set()
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["id"])
        if done_ids:
            items = [(k, v) for k, v in items if k not in done_ids]
            print(f"resume: skip {len(done_ids)} done ids, "
                  f"{len(items)} remaining", flush=True)

    exemplars = []
    if args.prompt_variant == "fewshot_rgb":
        if not args.exemplar_queries:
            raise ValueError(
                "--prompt-variant fewshot_rgb requires --exemplar-queries")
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
        print(f"exemplars={len(exemplars)} "
              f"sizes={[im.size for im, _ in exemplars]}", flush=True)

    llm_kwargs = dict(
        model=args.model_path,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_frac,
        limit_mm_per_prompt={"image": 1 + len(exemplars)},
        max_num_seqs=args.max_num_seqs,
        mm_processor_kwargs={"max_pixels": args.max_pixels},
        enforce_eager=False,
    )
    lora_request = None
    if args.adapter:
        llm_kwargs.update(enable_lora=True, max_lora_rank=args.max_lora_rank,
                          max_loras=1)
        lora_request = LoRARequest("sd_r1", 1, args.adapter)
    t_init = time.time()
    llm = LLM(**llm_kwargs)
    print(f"llm_init_s={time.time() - t_init:.0f} mem_gib={gpu_mem_gib():.1f}",
          flush=True)

    model_name = f"vllm/{MODEL_NAME}/{args.prompt_variant}"
    if args.adapter:
        model_name += f"+{Path(args.adapter).parent.name}/{Path(args.adapter).name}"

    legacy_temperature = args.temperature if args.temperature is not None else 0.0
    legacy_top_p = args.top_p if args.top_p is not None else 1.0
    sampling = SamplingParams(
        n=args.n,
        temperature=legacy_temperature,
        top_p=legacy_top_p,
        max_tokens=args.max_new_tokens,
    )
    sample_temperature = args.temperature if args.temperature is not None else 0.7
    sample_top_p = args.top_p if args.top_p is not None else 0.95
    greedy_params = SamplingParams(
        n=1, temperature=args.main_temperature,
        top_p=1.0 if args.main_temperature == 0 else 0.95,
        seed=args.seed if args.main_temperature > 0 else None,
        top_k=args.top_k if args.main_temperature > 0 else -1,
        presence_penalty=args.presence_penalty,
        max_tokens=args.max_new_tokens,
    )
    sample_params = None
    if args.num_samples > 0:
        sample_params = SamplingParams(
            n=args.num_samples,
            temperature=sample_temperature,
            top_p=sample_top_p,
            seed=args.seed,
            top_k=args.top_k,
            presence_penalty=args.presence_penalty,
            max_tokens=args.max_new_tokens,
        )

    def to_vllm_messages(msgs: list) -> list:
        out = []
        for m in msgs:
            parts = []
            for p in m["content"]:
                if p["type"] == "image":
                    parts.append({"type": "image_pil",
                                  "image_pil": p["image"]})
                else:
                    parts.append(p)
            out.append({"role": m["role"], "content": parts})
        return out

    def answer_part(text: str) -> str:
        if not args.enable_thinking:
            return text
        if "</think>" in text:
            return text.split("</think>")[-1]
        return text if len(text) < 400 else ""

    def parse_sample(text: str) -> list:
        box = parse_bbox(answer_part(text))
        return box if box is not None and validate_bbox(box) else None

    ok = fail = agree = sample_null = compared = 0
    low_iou = []
    rows = []
    rows_written = 0
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    if True:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fout = args.out.open("a", encoding="utf-8")
        try:
            for ci in range(0, len(items), args.chunk_size):
                chunk = items[ci:ci + args.chunk_size]
                messages_batch = []
                for qid, record in chunk:
                    image = load_rgb(record, args.data_root)
                    messages_batch.append(
                        to_vllm_messages(
                            build_messages(image, record["query"],
                                           exemplars)))
                if sample_params is None:
                    reqs, params = messages_batch, [greedy_params] * len(chunk)
                else:
                    reqs = messages_batch + messages_batch
                    params = ([greedy_params] * len(chunk)
                              + [sample_params] * len(chunk))
                outputs = llm.chat(
                    reqs,
                    params,
                    lora_request=lora_request,
                    chat_template_kwargs={"enable_thinking": args.enable_thinking},
                )
                greedy_outs = outputs[: len(chunk)]
                sample_outs = (outputs[len(chunk):] if sample_params is not None
                               else [None] * len(chunk))
                for (qid, record), g_out, s_out in zip(
                        chunk, greedy_outs, sample_outs):
                    raw = g_out.outputs[0].text
                    box = parse_bbox(answer_part(raw))
                    entry = {
                        "id": qid,
                        "query": record["query"],
                        "model": model_name,
                        "bbox": box,
                        "raw": raw if args.full_raws else (raw[-800:] if args.enable_thinking else raw[:500]),
                    }
                    if s_out is not None:
                        texts = [o.text for o in s_out.outputs]
                        entry["samples"] = [parse_sample(t) for t in texts]
                        entry["sample_raws"] = [t if args.full_raws else t[:300] for t in texts]
                        entry["sample_params"] = {
                            "n": args.num_samples,
                            "temperature": sample_temperature,
                            "top_p": sample_top_p,
                            "seed": args.seed,
                        }
                        sample_null += sum(
                            1 for b in entry["samples"] if b is None)
                    if box is None:
                        fail += 1
                        entry["error"] = f"parse_fail: {raw[:200]}"
                    else:
                        ok += 1
                    if args.mode == "align" and qid in ref_bbox:
                        rb = ref_bbox[qid]
                        if box is None or rb is None:
                            entry["iou"] = None
                        else:
                            v = round(iou(box, rb), 4)
                            entry["iou"] = v
                            if v >= 0.9:
                                agree += 1
                            elif v < 0.5:
                                low_iou.append({"id": qid, "iou": v})
                            compared += 1
                    fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
                fout.flush()
                rows_written += len(chunk)
                done = len(done_ids) + rows_written
                total = len(done_ids) + len(items)
                rate = rows_written / max(time.time() - t0, 1e-6)
                print(f"progress {done}/{total} "
                      f"rate={rate:.3f}/s elapsed={time.time() - t0:.0f}s",
                      flush=True)
        finally:
            fout.close()
        elapsed = time.time() - t0
        peak_gib = torch.cuda.max_memory_allocated() / 1024 ** 3
        print(f"gen elapsed={elapsed:.1f}s rate={rows_written / max(elapsed, 1e-6):.3f}/s "
              f"peak_gib={peak_gib:.1f} nvidia_smi_gib={gpu_mem_gib():.1f}",
              flush=True)
    else:
        messages_batch = []
        for qid, record in items:
            image = load_rgb(record, args.data_root)
            messages_batch.append(
                to_vllm_messages(build_messages(image, record["query"],
                                                exemplars)))

        outputs = llm.chat(
            messages_batch,
            sampling,
            lora_request=lora_request,
            chat_template_kwargs={"enable_thinking": args.enable_thinking},
        )
        elapsed = time.time() - t0
        peak_gib = torch.cuda.max_memory_allocated() / 1024 ** 3
        rate = len(items) / max(elapsed, 1e-6)
        print(f"gen elapsed={elapsed:.1f}s rate={rate:.3f}/s "
              f"peak_gib={peak_gib:.1f} nvidia_smi_gib={gpu_mem_gib():.1f}",
              flush=True)

        for (qid, record), out in zip(items, outputs):
            texts = [o.text for o in out.outputs]
            raw = texts[0]
            box = parse_bbox(answer_part(raw))
            entry = {
                "id": qid,
                "query": record["query"],
                "model": model_name,
                "bbox": box,
                "raw": raw if args.full_raws else (raw[-800:] if args.enable_thinking else raw[:500]),
            }
            if args.n > 1:
                entry["samples"] = [t[:300] for t in texts]
            if box is None:
                fail += 1
                entry["error"] = f"parse_fail: {raw[:200]}"
            else:
                ok += 1
            if args.mode == "align" and qid in ref_bbox:
                rb = ref_bbox[qid]
                if box is None or rb is None:
                    entry["iou"] = None
                else:
                    v = round(iou(box, rb), 4)
                    entry["iou"] = v
                    if v >= 0.9:
                        agree += 1
                    elif v < 0.5:
                        low_iou.append({"id": qid, "iou": v})
                    compared += 1
            rows.append(entry)

        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as f:
            for e in rows:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        rows_written = len(rows)

    total_items = len(done_ids) + len(items)
    summary = {
        "mode": args.mode,
        "model": model_name,
        "items": total_items,
        "ok": ok,
        "fail": fail,
        "elapsed_s": round(elapsed, 1),
        "rate_per_s": round(rows_written / max(elapsed, 1e-6), 3)
        if args.num_samples > 0 else round(rate, 3),
        "peak_gib_torch": round(peak_gib, 2),
        "mem_gib_nvidia_smi": gpu_mem_gib(),
        "sampling": {
            "n": args.n, "temperature": legacy_temperature,
            "top_p": legacy_top_p, "max_tokens": args.max_new_tokens,
        },
    }
    if args.num_samples > 0:
        summary["sampling"] = {
            "n": 1, "temperature": 0.0,
            "top_p": 1.0, "max_tokens": args.max_new_tokens,
        }
        summary["num_samples"] = args.num_samples
        summary["sample_params"] = {
            "n": args.num_samples,
            "temperature": sample_temperature,
            "top_p": sample_top_p,
            "seed": args.seed,
            "max_tokens": args.max_new_tokens,
        }
        summary["sample_null"] = sample_null
        summary["resumed_skipped"] = len(done_ids)
        summary["written"] = rows_written
    if args.mode == "align":
        summary["compared"] = compared
        summary["agree_iou_ge_0.9"] = agree
        summary["agree_rate"] = round(agree / compared, 4) if compared else None
        summary["low_iou_lt_0.5"] = low_iou
    if args.summary is not None:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                encoding="utf-8")
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
