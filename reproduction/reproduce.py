"""Semifinal submission reproduction (fuse mode, no GPU / no API).

Reads the shipped intermediate files under 数据与中间结果/, recomputes the
routing features, applies the ordered rule table in rules_semi.json
(gen=base rules first, then gen=ext rules; later rules override),
and writes 结果文件/submission.json.

Usage:  python reproduce.py             # full submission (all rules)
        python reproduce.py --base-only  # base rules only (R7K4)
"""
from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MID = HERE / "数据与中间结果"
OUT = HERE / "结果文件"

REL = re.compile(r"\b(left|right|closest|farthest|nearest|between|next to|beside|behind|front|above|below|"
                 r"leftmost|rightmost|middle|top|bottom)\b", re.I)
PEERS = ("r3", "lf", "q36", "q35", "V7", "st_vote")


def load_jsonl(p: Path) -> dict[str, dict]:
    return {(e := json.loads(l))["id"]: e for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}


def iou(a, b) -> float:
    if a is None or b is None:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    if ix <= 0 or iy <= 0:
        return 0.0
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def agree(a, b) -> bool:
    return a is not None and b is not None and iou(a, b) >= 0.5


def norm_box(raw, w, h):
    if raw is None or len(raw) != 4:
        return None
    if max(raw) <= 1.0:
        box = list(raw)
    elif max(raw) <= 1000:
        box = [v / 1000 for v in raw]
    elif w and h:
        box = [raw[0] / w, raw[1] / h, raw[2] / w, raw[3] / h]
    else:
        return None
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return [min(max(v, 0.0), 1.0) for v in box]


def vote(cands):
    cands = [c for c in cands if c]
    if not cands:
        return None
    sup = [sum(agree(c, o) for o in cands) for c in cands]
    return cands[max(range(len(cands)), key=lambda k: sup[k])]


def build_state() -> dict:
    """Load all shipped intermediates and compute per-query routing features."""
    qfile = MID / "queries.json"
    if not qfile.exists():
        sys.exit(f"missing {qfile}: copy the official semifinal queries/queries.json here first")
    queries = json.loads(qfile.read_text(encoding="utf-8"))
    enum_ids = set(json.loads((MID / "hard_meta_semifinal.json").read_text(encoding="utf-8"))["enum"])
    pipe = load_jsonl(MID / "fused_semi_sd_r3_e_ABvM.jsonl")
    glm1 = {q: r.get("verdict") for q, r in load_jsonl(MID / "v1_semi.jsonl").items()}
    glm2 = {q: r.get("verdict") for q, r in load_jsonl(MID / "v2_semi.jsonl").items()}
    th = load_jsonl(MID / "cs1_semifinal_think.jsonl")
    st = load_jsonl(MID / "st_semi_n8.jsonl")
    kimi = {q: b for q, r in load_jsonl(MID / "sg_Kimi-K2.6.jsonl").items()
            if (b := norm_box(r.get("raw4"), r.get("w"), r.get("h")))}

    S = {
        "V3": {q: r["bbox"] for q, r in load_jsonl(MID / "patched_semi.jsonl").items()},
        "V7": {q: r["bbox"] for q, r in load_jsonl(MID / "fused_semi_sd_r1_e_ABvM.jsonl").items()},
        "r3": {q: r["bbox"] for q, r in load_jsonl(MID / "out_semi_sd_r3.jsonl").items()},
        "r5": {q: r["bbox"] for q, r in load_jsonl(MID / "r5_semi_nothink.jsonl").items()},
        "lf": {q: r["bbox"] for q, r in load_jsonl(MID / "out_semi_fewshot.jsonl").items()},
        "q36": {q: r["bbox"] for q, r in load_jsonl(MID / "semi_q36_base.jsonl").items()},
        "q35": {q: r["bbox"] for q, r in load_jsonl(MID / "semi_q35_base.jsonl").items()},
        "V2": {q: r["bbox"] for q, r in load_jsonl(MID / "patched2_semi.jsonl").items()},
        "redraw": {q: r["bbox"] for q, r in load_jsonl(MID / "fb_semi_r3.jsonl").items()},
        "think": {q: r.get("bbox") for q, r in th.items()
                  if r.get("think_closed", "</think>" in (r.get("raw") or ""))},
        "st_vote": {q: vote([r.get("bbox")] + r.get("samples", [])) for q, r in st.items()},
        "kimi": kimi,
    }
    ALL = sorted(queries)
    S["vote6"] = {q: vote([S[k].get(q) for k in ("V3", "r3", "lf", "q36", "q35", "V7")]) for q in ALL}

    def feat(q: str) -> dict[str, str]:
        v3 = S["V3"][q]
        a = (v3[2] - v3[0]) * (v3[3] - v3[1]) if v3 else 0.0
        sup = sum(agree(S[k].get(q), v3) for k in PEERS)
        kb = kimi.get(q)
        kd = sum(agree(S[k].get(q), kb) for k in PEERS) - sup if kb else None
        qt = queries[q]["query"] if isinstance(queries[q], dict) else queries[q]
        return {"qtype": "ordinal" if q in enum_ids else "relational" if REL.search(qt) else "plain",
                "size": "tiny" if a < 0.001 else "small" if a < 0.005 else "mid" if a < 0.03 else "large",
                "patch": pipe[q].get("src", "e"),
                "glm1": glm1.get(q) or "na",
                "glm2": glm2.get(q) or "na",
                "support": "0-2" if sup <= 2 else "3-4" if sup <= 4 else "5-6",
                "think_done": "yes" if S["think"].get(q) else "no",
                "kdiff": "na" if kd is None else "neg" if kd < 0 else "0" if kd == 0
                         else "1" if kd == 1 else "2plus",
                "sup_n": sup,
                "kdiff_n": kd if kd is not None else -99}

    return {"S": S, "ALL": ALL, "queries": queries, "kimi": kimi,
            "F": {q: feat(q) for q in ALL}}


def apply_rules(state: dict, ext: bool = True) -> tuple[dict, int]:
    """Single ordered rule list: gen=base rules apply first on fixed features
    (later overrides), gen=ext rules follow on router_x computed once per
    query against the post-base answer (mutually exclusive)."""
    obj = json.loads((HERE / "rules_semi.json").read_text(encoding="utf-8"))
    rules, feats = obj["rules"], obj["features"]
    cur = dict(state["S"]["V3"])
    xs: dict | None = None
    n_ext = 0
    for r in rules:
        is_e = r.get("gen") == "ext"
        if is_e and not ext:
            continue
        if is_e and xs is None:
            xs = {q: dict(zip(feats, router_x(state, q, cur, feats)))
                  for q in state["ALL"]}
        for q in state["ALL"]:
            if is_e:
                ok = all(OPS[op](xs[q][f], t) for f, op, t in r["cond"])
            else:
                ok = all(OPS[op](state["F"][q][f], t) for f, op, t in r["cond"])
            if ok and state["S"][r["src"]].get(q):
                cur[q] = state["S"][r["src"]][q]
                n_ext += is_e
    return cur, n_ext


CAT = {"na": 0, "YES": 1, "NO": 2, "e": 0, "A": 1, "B": 2, "M": 3, "V": 4,
       "ordinal": 0, "relational": 1, "plain": 2,
       "tiny": 0, "small": 1, "mid": 2, "large": 3,
       "0-2": 0, "3-4": 1, "5-6": 2, "no": 0, "yes": 1, "neg": 0, "0": 1, "1": 2, "2plus": 3}


def router_x(state: dict, q: str, cur: dict, feat_names: list[str]) -> list[float]:
    f, S, kb = state["F"][q], state["S"], state["kimi"].get(q)
    cb = cur[q] or [0, 0, 0, 0]
    vals = {
        "cx1": cb[0], "cy1": cb[1], "cx2": cb[2], "cy2": cb[3],
        "carea": max(0.0, (cb[2] - cb[0]) * (cb[3] - cb[1])),
        "kx1": kb[0] if kb else -1, "ky1": kb[1] if kb else -1,
        "kx2": kb[2] if kb else -1, "ky2": kb[3] if kb else -1,
        "iou_ck": iou(cb, kb),
        "sup_n": f["sup_n"], "kdiff_n": f["kdiff_n"],
        "glm1": CAT[f["glm1"]], "glm2": CAT[f["glm2"]],
        "patch": CAT[f["patch"]], "qtype": CAT[f["qtype"]],
        "size": CAT[f["size"]], "support": CAT[f["support"]],
        "think_done": CAT[f["think_done"]], "kdiff": CAT[f["kdiff"]],
        "peer_r3": float(agree(S["r3"].get(q), cb)),
        "peer_lf": float(agree(S["lf"].get(q), cb)),
        "peer_q36": float(agree(S["q36"].get(q), cb)),
        "peer_q35": float(agree(S["q35"].get(q), cb)),
        "peer_V7": float(agree(S["V7"].get(q), cb)),
        "peer_stv": float(agree(S["st_vote"].get(q), cb)),
        "peer_k_r3": float(agree(S["r3"].get(q), kb)),
        "peer_k_lf": float(agree(S["lf"].get(q), kb)),
        "peer_k_q36": float(agree(S["q36"].get(q), kb)),
        "peer_k_q35": float(agree(S["q35"].get(q), kb)),
        "peer_k_V7": float(agree(S["V7"].get(q), kb)),
        "peer_k_stv": float(agree(S["st_vote"].get(q), kb)),
        **{f"si_{s}": iou(cb, S[s].get(q)) if S[s].get(q) else -1.0
           for s in ("V7", "r3", "r5", "lf", "q36", "q35", "V2", "redraw",
                     "think", "st_vote", "vote6")},
    }
    return [vals[n] for n in feat_names]


OPS = {"<=": lambda a, b: a <= b, ">": lambda a, b: a > b,
       "==": lambda a, b: a == b}


def main() -> None:
    base_only = "--base-only" in sys.argv

    state = build_state()
    ALL, F, kimi = state["ALL"], state["F"], state["kimi"]
    cur, n_routed = apply_rules(state, ext=not base_only)

    sub = {q: {"bbox": [round(v, 4) for v in cur[q]]} for q in ALL}
    assert len(sub) == len(ALL)
    assert all(len(e["bbox"]) == 4 and all(0 <= v <= 1 for v in e["bbox"]) for e in sub.values())
    OUT.mkdir(exist_ok=True)
    (OUT / "submission.json").write_text(json.dumps(sub, ensure_ascii=False))
    with zipfile.ZipFile(OUT / "submission.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("submission.json", json.dumps(sub, ensure_ascii=False))
    print(f"wrote {OUT/'submission.json'} ({len(sub)} ids, ext_picks={n_routed})")


if __name__ == "__main__":
    main()
