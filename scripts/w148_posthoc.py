"""W148 post-hoc exploratory readout diagnostics (written AFTER the official outcomes were inspected).

These diagnostics only describe the frozen model's raw outputs.  They do not change any declared metric, threshold,
parser, prompt, population or H1-H4 judgment, and they must be reported as post-hoc exploratory.

* REL letter-slot usage: which letters the model wrote in the H and Z slots of its 3-letter pair codes.
* REL answer diversity: distinct answer strings / answers per response (1.0 = every pair answered differently).
* SK3D per-axis agreement: Pearson correlation of the model's root-relative 3D (after the declared view->canonical
  conversion) with the reference, per canonical axis; plus the share of outputs with the ankles above the pelvis.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import w148_contract as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--responses", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    man = {i["item"]: i for i in json.loads((args.dataset / "manifest.json").read_text())["items"]}
    refs = json.loads((args.dataset / "references.json").read_text())
    resp = [json.loads(line) for line in args.responses.read_text().splitlines() if line.strip()]

    slot_h, slot_z, codes = Counter(), Counter(), Counter()
    diversity = defaultdict(list)
    for r in resp:
        m = man[r["item"]]
        if m["readout"] != "REL":
            continue
        o = C._json_obj(r["raw_text"]) or {}
        vals = [v.strip().upper() for v in o.values() if isinstance(v, str)]
        for v in vals:
            if len(v) == 3:
                slot_h[v[0]] += 1
                slot_z[v[2]] += 1
            codes[v] += 1
        if vals:
            diversity[m["condition"]].append(len(set(vals)) / len(vals))
    n_codes = sum(codes.values())

    P, G, ankles_up, n3 = [], [], 0, 0
    for r in resp:
        m = man[r["item"]]
        if m["condition"] != "A" or m["readout"] != "SK3D":
            continue
        p = r["parsed"]["joints"]
        if any(p[n] is None for n in C.NAMES):
            continue
        R = refs[m["tid"]]
        pc = C.view_to_canon(np.array([p[n] for n in C.NAMES], float) / 100.0)
        pc = pc - pc[0]
        g = np.asarray(R["j_cam"]) - np.asarray(R["j_cam"])[0]
        av = np.asarray(R["available"]) & np.isfinite(g).all(1)
        P.append(pc[av])
        G.append(g[av])
        n3 += 1
        ankles_up += int(pc[C.NAMES.index("l_ankle")][2] > 0 and pc[C.NAMES.index("r_ankle")][2] > 0)
    P, G = np.concatenate(P), np.concatenate(G)

    out = {
        "label": "POST-HOC EXPLORATORY (computed after official outcome inspection; not used by any judgment)",
        "rel_slot_letters": {
            "n_three_letter_codes": int(sum(slot_z.values())),
            "H_slot": dict(slot_h.most_common()),
            "Z_slot": dict(slot_z.most_common()),
            "Z_slot_out_of_vocabulary_share": float(sum(v for k, v in slot_z.items() if k not in "NF?") / max(1, sum(slot_z.values()))),
        },
        "rel_top_codes": {k: v for k, v in codes.most_common(10)},
        "rel_top_code_share": float(codes.most_common(1)[0][1] / max(1, n_codes)),
        "rel_distinct_answer_share_by_condition": {k: float(np.mean(v)) for k, v in sorted(diversity.items())},
        "sk3d_A_axis_correlation": {ax: float(np.corrcoef(P[:, i], G[:, i])[0, 1]) for i, ax in enumerate(("X_right", "Y_depth", "Z_up"))},
        "sk3d_A_both_ankles_above_pelvis_share": ankles_up / max(1, n3),
        "sk3d_A_outputs": n3,
    }
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
