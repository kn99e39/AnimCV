"""W148 Phase 2: information-preservation audit of the actual model input (no model output is read).

For every evaluation target: what the 512 px crop / 16x16 visual-token grid preserves (joints inside the crop, bilateral
joints sharing one 32 px token cell, the joint separation in tokens, other people inside the crop), how many reference
relations are determinate under the declared tolerances, the B-sequence crop scale relative to the A crop, and the
historical W147 representation for comparison.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import w148_contract as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    refs = json.loads((args.dataset / "references.json").read_text())
    out = {}
    for pop in ("NEW", "HDHP", "DEV"):
        R = [r for r in refs.values() if r["pop"] == pop]
        inc, same_cell, sep, others, det, bscale, oridet = [], defaultdict(list), [], [], defaultdict(list), [], defaultdict(list)
        for r in R:
            av = np.asarray(r["available"])
            ok = np.asarray(r["in_crop"])
            inc += list(ok[av])
            uv = np.asarray(r["uv1000"])
            for k in sorted(C.LEFT):
                s = C.SWAP[k]
                if ok[k] and ok[s]:
                    same_cell[C.NAMES[k][2:]].append(r["token_cells"][k] == r["token_cells"][s])
            d = [np.linalg.norm(uv[a] - uv[b]) / 62.5 for a, b in C.PAIRS if ok[a] and ok[b]]
            sep.append(float(np.median(d)) if d else np.nan)
            others.append(any(np.mean([(0 <= x <= 1000) and (0 <= y <= 1000) for x, y in o if np.isfinite(x)]) >= 0.5
                              for o in r.get("others_uv1000", [])))
            for v in r["rel"].values():
                if isinstance(v, dict):
                    for ax in ("H", "V", "Z"):
                        det[ax].append(v[ax] is not None)
            for k, v in r["ori"].items():
                oridet[k].append(v not in (None, "UNAVAILABLE"))
            if "b_crop" in r:
                bscale.append(r["b_crop"][2] / r["crop"][2])
        out[pop] = {"targets": len(R), "sequences": len({r["sequence"] for r in R}),
                    "joints_inside_crop": float(np.mean(inc)),
                    "bilateral_same_token_cell": {k: float(np.mean(v)) for k, v in same_cell.items()},
                    "median_pair_separation_tokens": float(np.nanmedian(sep)),
                    "crops_with_another_person": float(np.mean(others)),
                    "relation_determinate_fraction": {ax: float(np.mean(v)) for ax, v in det.items()},
                    "orientation_determinate_fraction": {k: float(np.mean(v)) for k, v in oridet.items()},
                    "b_crop_scale_vs_a_median": float(np.median(bscale)) if bscale else None,
                    "person_extent_in_crop_median_0_1000": float(np.median([r["extent1000"] for r in R]))}
    out["model_input"] = {"crop_px": 512, "visual_tokens": 256, "token_px": 32,
                          "sequence": "5 frames x 256 tokens, 0.2 s apart (native 30 fps -> every 6th frame), fixed union crop",
                          "w147_reference": "6 source panels of 192 px in a 1152x192 strip -> 6x6 = 36 tokens per frame (0.5 s apart); "
                                            "candidate renders 960x320 -> 20x60 patches -> 300 tokens for 12 orthographic panels",
                          "explicit_in_prompt": ["anatomical left/right convention", "camera-view 3D axes and depth sign",
                                                 "target = person in the centre (runtime box)", "frame order and spacing"],
                          "not_in_input": ["camera intrinsics", "root translation (A, C; visible in B only as image motion)",
                                           "gravity direction (except D, which is levelled)", "native frame rate"]}
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
