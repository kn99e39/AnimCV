"""W161 gate G0.5: label adjudication sheets (declaration relation_labels.adjudication).

    python w161_adjudicate.py sheets --set trainval   -> W/adjudication/trainval/sheet_XX.jpg + items.json
    python w161_adjudicate.py sheets --set test_u     -> W/adjudication/test_u/...   (labels only, no model output)
    python w161_adjudicate.py score  --set trainval --verdicts verdicts.json  -> W/gates/G0.5_<set>.json

Sampling (seed 161): positives = runs of the primary active label on valid frames (one event = one run of one class),
drawn uniformly over events; hard negatives = runs of the hard-negative flag, drawn uniformly over runs.  Each tile shows
the event's middle frame cropped around the subject, hand-region samples (yellow) and reference-region samples (cyan).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w161_common as C  # noqa: E402
import w161_labels as L  # noqa: E402
from w161_perceive import image_path, P  # noqa: E402

OUT = C.W / "adjudication"
SETS = {"trainval": (("train", None), ("validation", None), 40, 20), "test_u": (("test", C.TEST_U), None, 30, 15)}


def collect(pairs):
    pos, neg = [], []
    for split, only in pairs:
        for f in sorted((C.W / "gt/3dpw" / split).glob("*.npz")):
            seq, k = f.stem.split("__a")
            if only is not None and seq not in only:
                continue
            z = np.load(f)
            v = z["valid"]
            A = z["active_primary"] & v[:, None]
            for ci, c in enumerate(C.CLASSES):
                for s, e in L.runs(A[:, ci]):
                    pos.append({"split": split, "seq": seq, "actor": int(k), "cls": c, "start": int(s), "end": int(e),
                                "frame": int((s + e - 1) // 2), "d_cm": float(z["dist"][(s + e - 1) // 2, ci] * 100)})
            Hn = z["hard_neg"] & v[:, None]
            for ci, c in enumerate(C.CLASSES):
                for s, e in L.runs(Hn[:, ci]):
                    neg.append({"split": split, "seq": seq, "actor": int(k), "cls": c, "start": int(s), "end": int(e),
                                "frame": int((s + e - 1) // 2), "d_cm": float(z["dist"][(s + e - 1) // 2, ci] * 100)})
    return pos, neg


def tile(item, samples, size=420):
    import cv2
    split, seq, k, f = item["split"], item["seq"], item["actor"], item["frame"]
    s = C.load_3dpw(split, seq)
    g0 = C.actor_gt(s, k)
    body = C.Body(g0["gender"])
    gt = C.actor_gt(s, k, body)
    h, r = item["cls"].split(":")
    rg = C.ref_region(r, h, None)
    hv, rv = samples[f"hand_{h}"], samples[rg]
    sl = slice(f, f + 1)
    V = body.forward(gt["R"][sl], gt["betas"], gt["trans_c"][sl], verts=np.concatenate([hv, rv]))["verts"][0]
    uv = C.project(gt["K"], V)
    gb = np.load(P / "gt" / split / f"{seq}__a{k}.npz")["box_mesh"][f]
    im = cv2.imread(str(image_path(seq, f)))
    c, half = (gb[:2] + gb[2:]) / 2, (gb[2:] - gb[:2]).max() * 0.6
    x0, y0 = int(c[0] - half), int(c[1] - half)
    M = np.array([[size / (2 * half), 0, -x0 * size / (2 * half)], [0, size / (2 * half), -y0 * size / (2 * half)]])
    t = cv2.warpAffine(im, M, (size, size), borderValue=(40, 40, 40))
    q = uv @ M[:, :2].T + M[:, 2]
    for i, (x, y) in enumerate(q):
        col = (0, 230, 255) if i < len(hv) else (255, 220, 0)
        cv2.circle(t, (int(x), int(y)), 1, col, -1)
    return t


def cmd_sheets(a):
    import cv2
    spec = SETS[a.set]
    pairs = [p for p in spec[:2] if p is not None]
    npos, nneg = spec[2], spec[3]
    pos, neg = collect(pairs)
    rng = np.random.default_rng(161 if a.set == "trainval" else 1610)
    sp = [pos[i] | {"kind": "positive"} for i in rng.choice(len(pos), npos, replace=False)]
    sn = [neg[i] | {"kind": "hard_negative"} for i in rng.choice(len(neg), nneg, replace=False)]
    items = sp + sn
    order = rng.permutation(len(items))                                   # blind the kind on the sheets
    items = [items[i] | {"id": n} for n, i in enumerate(order)]
    samples, _ = L.load_regions()
    out = OUT / a.set
    out.mkdir(parents=True, exist_ok=True)
    per = 12
    for si in range(0, len(items), per):
        tiles = []
        for it in items[si:si + per]:
            t = tile(it, samples)
            cv2.putText(t, f"#{it['id']} {it['cls']}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            tiles.append(t)
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles), 4)]
        cv2.imwrite(str(out / f"sheet_{si // per:02d}.jpg"), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
    (out / "items.json").write_text(json.dumps({"population": {"positives": len(pos), "hard_negatives": len(neg)}, "items": items}, indent=1))
    print(len(pos), len(neg), len(items))


def cmd_score(a):
    items = json.loads((OUT / a.set / "items.json").read_text())["items"]
    ver = json.loads(Path(a.verdicts).read_text())                         # {id: true (deliberate at/on ref) / false}
    pos = [it for it in items if it["kind"] == "positive"]
    neg = [it for it in items if it["kind"] == "hard_negative"]
    tp = sum(bool(ver[str(it["id"])]) for it in pos)
    fn_neg = sum(bool(ver[str(it["id"])]) for it in neg)
    res = {"set": a.set, "positives": len(pos), "positives_agreed": tp, "precision": tp / max(len(pos), 1),
           "hard_negatives": len(neg), "hard_negatives_judged_deliberate": fn_neg,
           "per_class": {c: [sum(bool(ver[str(it['id'])]) for it in pos if it["cls"] == c), sum(it["cls"] == c for it in pos)]
                         for c in sorted({it["cls"] for it in pos})},
           "G0.5_pass": tp / max(len(pos), 1) >= 0.70 if a.set == "trainval" else None}
    (C.W / "gates").mkdir(parents=True, exist_ok=True)
    (C.W / "gates" / f"G0.5_{a.set}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sheets")
    p.add_argument("--set", required=True, choices=SETS)
    p = sub.add_parser("score")
    p.add_argument("--set", required=True, choices=SETS)
    p.add_argument("--verdicts", required=True)
    a = ap.parse_args()
    {"sheets": cmd_sheets, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
