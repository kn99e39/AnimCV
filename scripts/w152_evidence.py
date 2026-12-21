"""W152 evidence: aggregate-only result JSON from the private run copies in ``result/w152/`` (local, gitignored).

Inputs (copied from vislab70; aggregate JSON only): analysis.json, integrity.json, stage0.json, train_{B,C,D}.json,
eval_{B,C,D}*.json, gpu_jobs.jsonl, wham_manifest.json, index_main.json, index_hist.json.
Output: examples/experimental_body_frame/w152_result.json (no per-frame arrays, no images, no reference values).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DECL = ROOT / "examples/experimental_body_frame/w152_declaration.json"
OUT = ROOT / "examples/experimental_body_frame/w152_result.json"


def sha_lf(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load(d, name):
    p = Path(d) / name
    return json.loads(p.read_text()) if p.exists() else None


def pop_counts(index, roles):
    out = {}
    for r in roles:
        ps = [p for p in index["pairs"] if p["role"] == r and p["samples"] > 0]
        out[r] = {"pairs": len(ps), "clips": len({p["clip_id"] for p in ps}), "sequences": sorted({p["sequence"] for p in ps}),
                  "samples": int(sum(p["samples"] for p in ps))}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default=str(ROOT / "result/w152"))
    a = ap.parse_args()
    d = Path(a.run)
    an, integ, s0 = load(d, "analysis.json"), load(d, "integrity.json"), load(d, "stage0.json")
    tr = {k: load(d, f"train_{k}.json") for k in "BCD"}
    jobs = [json.loads(x) for x in (d / "gpu_jobs.jsonl").read_text().splitlines() if x.strip()]
    wm = load(d, "wham_manifest.json")
    im, ih = load(d, "index_main.json"), load(d, "index_hist.json")
    g = an["gates"]
    res = {
        "schema": "animcv_w152_result_v1",
        "declaration_sha256_lf": sha_lf(DECL),
        "declaration_sha256_raw": hashlib.sha256(DECL.read_bytes()).hexdigest(),
        "machine": "vislab70 RTX 3080 Ti (device 1) only",
        "populations": {**pop_counts(im, ("TRAIN_ADAPT", "VAL_SELECT", "EVAL_FRESH")), **pop_counts(ih, ("HIST_DEV",)),
                        "wham_clips": {k: v["status"] for k, v in wm["clips"].items()}, "wham_not_run": wm["not_run"],
                        "skipped_in_build": im.get("skipped", [])},
        "budget": {"gpu_seconds_ceiling": 7200, "gpu_seconds_used": round(sum(j["seconds"] for j in jobs), 1),
                   "jobs": [{k: j[k] for k in ("label", "seconds", "rc")} for j in jobs],
                   "wham_cumulative_inference_s": wm["cumulative_wham_s"]},
        "stage0": {k: s0[k] for k in ("tokens", "trainable_params", "selected", "timing", "gradient_norms", "dependence", "frozen_unchanged",
                                       "text_embedding_rms_median", "after_load", "memory_final")},
        "training": {k: {x: v[x] for x in ("steps", "batch", "lr", "layers", "trainable_params", "train_samples", "val_samples",
                                             "checkpoint_val_error_deg", "selected_step", "selected_val_error_deg", "wall_s", "memory")}
                     | ({"frozen_unchanged": v.get("frozen_unchanged")} if k == "D" else {}) for k, v in tr.items()},
        "integrity": integ,
        "analysis": an,
        "gates": {k: v["pass"] for k, v in g.items() if k.startswith("G")},
        "hypotheses": {"H1": g["hypotheses"]["H1_geometry_grounding"], "H2": g["hypotheses"]["H2_cross_modal_correspondence"],
                       "H3": g["hypotheses"]["H3_source_conditioned_adaptation"], "H4": g["hypotheses"]["H4_reconstruction_utility"]},
        "restricted_material_committed": False,
        "private_locations": {"vislab70": "/ssd/nd/animcv-w152 (paired arrays, crops, predictions, checkpoints)", "local": "result/w152 (aggregate copies)"},
    }
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"gates": res["gates"], "hypotheses": res["hypotheses"], "gpu_s": res["budget"]["gpu_seconds_used"]}, indent=1))


if __name__ == "__main__":
    main()
