"""W147 review sheets: positive, negative and ambiguous pair examples (source strip + both candidates + decisions).

mode list    -> print the image names needed (to fetch from the server)
mode compose -> write PNG sheets + index.json under --out
Examples are chosen by a fixed rule (seeded), not by inspecting which look good.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import w147_core as wc


def pick(fams, items, seed=147):
    by_id = {it["item"]: it for it in items}
    rng = np.random.default_rng(seed)
    frozen = [f for f in fams if f["run"] == "frozen" and f["condition"] in ("C_source_candidates", "D_source_swap")
              and by_id[f["items"][0][0]]["split"] == "TEST"]
    adapted = {(f["segment"], f["kind"], f["condition"], tuple(f["pair_sources"] or ()), f["items"][0][0]): f for f in fams if f["run"] == "adapted"}
    groups = defaultdict(list)
    for f in frozen:
        outcome = "ambiguous" if f["correct"] == wc.UNDET else ("correct" if f["decision"] == f["correct"] else "wrong")
        groups[(f["condition"], f["kind"], outcome)].append(f)
    chosen = []
    for key in sorted(groups):
        g = groups[key]
        for i in rng.permutation(len(g))[:2]:
            f = g[i]
            a = adapted.get((f["segment"], f["kind"], f["condition"], tuple(f["pair_sources"] or ()), f["items"][0][0]))
            chosen.append((key, f, a))
    return chosen, by_id


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("list", "compose"))
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--families", type=Path, required=True)
    ap.add_argument("--images", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    m = json.loads(args.manifest.read_text())
    fams = json.loads(args.families.read_text())
    chosen, by_id = pick(fams, m["items"])
    if args.mode == "list":
        print("\n".join(sorted({n for _, f, _ in chosen for n in by_id[f["items"][0][0]]["images"]})))
        return
    import cv2
    args.out.mkdir(parents=True, exist_ok=True)
    index = []
    for n, (key, f, a) in enumerate(chosen):
        it = by_id[f["items"][0][0]]
        imgs = [cv2.imread(str(args.images / name)) for name in it["images"]]
        W = 960
        rows = []
        labels = ["SOURCE VIDEO (6 frames, 0.5 s apart)", "CANDIDATE X", "CANDIDATE Y"]
        for lab, im in zip(labels, imgs):
            im = cv2.resize(im, (W, int(im.shape[0] * W / im.shape[1])), interpolation=cv2.INTER_AREA)
            band = np.full((26, W, 3), 40, np.uint8)
            cv2.putText(band, lab, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
            rows += [band, im]
        cx = {"a": "X" if it["x_is"] == "a" else "Y", "b": "Y" if it["x_is"] == "a" else "X"}
        truth = "UNDETERMINED" if f["correct"] == wc.UNDET else cx[f["correct"]]
        def dec(fam):
            if fam is None:
                return "-"
            d = fam["decision"]
            return cx.get(d, d.upper())
        lines = [f"{f['condition']} | kind={f['kind']}" + (f" | sources={'/'.join(f['pair_sources'])}" if f["pair_sources"] else ""),
                 f"reference answer: {truth} | frozen decision: {dec(f)} (answers {[x[1] for x in f['items']]}) | adapted decision: {dec(a)}"]
        head = np.full((54, W, 3), 15, np.uint8)
        for k, line in enumerate(lines):
            cv2.putText(head, line, (8, 20 + 24 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 230, 255), 1, cv2.LINE_AA)
        sheet = np.vstack([head] + rows)
        name = f"{n:02d}_{key[0].split('_')[0]}_{key[1]}_{key[2]}.png"
        cv2.imwrite(str(args.out / name), sheet)
        index.append({"file": name, "condition": key[0], "kind": key[1], "frozen_outcome": key[2], "sequence": f["sequence"],
                      "segment": f["segment"], "reference_answer": truth, "frozen": dec(f), "adapted": dec(a)})
    (args.out / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    print(len(index))


if __name__ == "__main__":
    main()
