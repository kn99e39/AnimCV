"""W148 review sheets (private; user_eval only): A-condition crop with reference 2D skeleton and the frozen VLM's own 2D
skeleton, plus reference vs VLM orientation fields and a few pair relations.  Examples are chosen by a fixed rule from
the analysed outcomes (best / median / worst SK2D PCK per population, multi-person identity failures, mirror cases).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import w148_contract as C

BONES = [(c, p) for c, p in C.PARENT.items()]


def draw_skel(img, uv1000, ok, color_l, color_r, color_c, r=4):
    import cv2
    s = img.shape[0] / 1000.0
    for c, p in BONES:
        if ok[c] and ok[p]:
            col = color_l if c in C.LEFT else (color_r if c in C.RIGHT else color_c)
            cv2.line(img, tuple(int(x * s) for x in uv1000[p]), tuple(int(x * s) for x in uv1000[c]), col, 2)
    for k in range(17):
        if ok[k]:
            col = color_l if k in C.LEFT else (color_r if k in C.RIGHT else color_c)
            cv2.circle(img, tuple(int(x * s) for x in uv1000[k]), r, col, -1)


def sheet(dataset, R, resp_by, items_by, title):
    import cv2
    img = cv2.imread(str(dataset / "images" / R["image_A"]))
    ref = img.copy()
    draw_skel(ref, np.asarray(R["uv1000"]), R["in_crop"], (0, 200, 0), (0, 120, 0), (0, 255, 0))
    vlm = img.copy()
    it = items_by.get((R["tid"], "A", "SK2D"))
    if it and it["item"] in resp_by:
        j = resp_by[it["item"]]["parsed"]["joints"]
        uv = np.array([j[n][:2] if j[n] is not None else [np.nan, np.nan] for n in C.NAMES], float)
        draw_skel(vlm, uv, np.isfinite(uv).all(1), (0, 0, 255), (255, 80, 0), (0, 200, 255))
    panel = np.full((512, 560, 3), 255, np.uint8)
    y = 24

    def put(t, col=(0, 0, 0)):
        nonlocal y
        cv2.putText(panel, t[:70], (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)
        y += 19
    put(title, (120, 0, 0))
    put(f"{R['pop']} {R['sequence']} actor {R['actor']} frame {R['frame']}  tags: {','.join(R['tags'][:4])}")
    put("ORI field: reference | VLM (A)")
    oi = items_by.get((R["tid"], "A", "ORI"))
    f = resp_by[oi["item"]]["parsed"]["fields"] if oi and oi["item"] in resp_by else {}
    for k in C.ORI_FIELDS:
        rv, pv = R["ori"].get(k), f.get(k)
        col = (0, 140, 0) if (rv not in (None, "UNAVAILABLE") and rv == pv) else ((0, 0, 200) if rv not in (None, "UNAVAILABLE") else (120, 120, 120))
        put(f"  {k}: {rv} | {pv}", col)
    ri = items_by.get((R["tid"], "A", "REL"))
    if ri and ri["item"] in resp_by:
        put("pair (A vs B): ref H V Z | VLM")
        ans = resp_by[ri["item"]]["parsed"]["answers"]
        for q, a in list(zip(R["plan"]["queries"], ans))[:7]:
            rr = R["rel"][f"{min(q['a'], q['b'])}-{max(q['a'], q['b'])}"]
            if rr == "UNAVAILABLE":
                continue
            rr = rr if q["a"] < q["b"] else C.invert(rr)
            put(f"  {C.NAMES[q['a']]} vs {C.NAMES[q['b']]}: {rr['H'] or '-'} {rr['V'] or '-'} {rr['Z'] or '-'} | {a['H']} {a['V']} {a['Z']}")
    cv2.putText(ref, "reference (green)", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(vlm, "VLM 2D (red=left, blue=right)", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return np.hstack([ref, vlm, panel])


def main():
    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--responses", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    man = json.loads((args.dataset / "manifest.json").read_text())
    refs = json.loads((args.dataset / "references.json").read_text())
    resp_by = {json.loads(l)["item"]: json.loads(l) for l in args.responses.read_text().splitlines() if l.strip()}
    items_by = {(i["tid"], i["condition"], i["readout"]): i for i in man["items"] if i.get("variant") is None}
    score = {}
    for (tid, cond, ro), it in items_by.items():
        if cond == "A" and ro == "SK2D" and it["item"] in resp_by:
            R = refs[tid]
            j = resp_by[it["item"]]["parsed"]["joints"]
            e = [np.linalg.norm(np.asarray(j[C.NAMES[k]][:2]) - np.asarray(R["uv1000"][k])) / R["extent1000"] < 0.1
                 for k in range(17) if R["in_crop"][k] and R["available"][k] and j[C.NAMES[k]] is not None]
            score[tid] = float(np.mean(e)) if e else 0.0
    args.out.mkdir(parents=True, exist_ok=True)
    index = []
    for pop in ("NEW", "HDHP", "DEV"):
        tids = sorted([t for t in score if refs[t]["pop"] == pop], key=lambda t: (score[t], t))
        if not tids:
            continue
        picks = {"worst": tids[:2], "median": tids[len(tids) // 2 - 1:len(tids) // 2 + 1], "best": tids[-2:]}
        multi = [t for t in tids if refs[t].get("others_uv1000")][:2]
        if multi:
            picks["multi_person"] = multi
        for kind, ts in picks.items():
            for t in ts:
                name = f"{len(index):02d}_{pop}_{kind}.png"
                cv2.imwrite(str(args.out / name), sheet(args.dataset, refs[t], resp_by, items_by,
                                                        f"{pop} {kind}: SK2D PCK@0.10 = {score[t]:.2f}"))
                index.append({"file": name, "pop": pop, "kind": kind, "tid": t, "sequence": refs[t]["sequence"],
                              "frame": refs[t]["frame"], "sk2d_pck@0.10": score[t]})
    (args.out / "index.json").write_text(json.dumps(index, indent=1))
    print(len(index))


if __name__ == "__main__":
    main()
