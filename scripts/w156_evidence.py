"""W156 committed evidence: aggregate-only result JSON from the private run summaries (local, no per-item data).

Inputs (copied from vislab70 into the gitignored result/w156/): census_trainval.json, census_test.json, analysis.json,
extract_*.json, train_*.json, native.json, gpu_jobs.jsonl, crops512_summary.json, declaration_freeze.txt, stage2.json,
repredict.json, analysis_trainmode_heads.json (first-run Stage-1 analysis, head dropout active); W151 referenced
aggregates from result/w151/referenced/referenced.json (historical, read only).
Output: examples/experimental_body_frame/w156_result.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DECL = [ROOT / "examples/experimental_body_frame/w156_declaration_stage0.json", ROOT / "examples/experimental_body_frame/w156_declaration_stage1.json"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def r4(x):
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: r4(v) for k, v in x.items()}
    if isinstance(x, list):
        return [r4(v) for v in x]
    return x


def J(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def census_summary(c):
    if c is None:
        return None
    out = {k: c[k] for k in ("roles", "rule", "not_evaluated", "band") if k in c}
    for g, v in c.items():
        if isinstance(v, dict) and "distribution" in v:
            d = dict(v["distribution"])
            out[g] = {"pairs": v["pairs"], "distribution": d, "attribution": v["attribution"], "families": v["families"],
                      "frame_level": v["frame_level"]}
    if "selection" in c:
        out["selection"] = c["selection"]
    if "prior_labels" in c:
        out["prior_labels"] = c["prior_labels"]
    return out


def corrections(s):
    """First Stage-1 run: decoder-head predictions were written with head dropout active (fit() left the net in train
    mode after the train-accuracy call).  Checkpoint selection was unaffected (it ran in eval mode).  The heads were
    re-predicted in eval mode without retraining; the train-mode headline numbers are kept here for the record."""
    old, rp = J(s / "analysis_trainmode_heads.json"), J(s / "repredict.json")
    if old is None:
        return None
    heads = ("O_A", "O_B24", "O_C24", "O_A512p", "O_B24_512")
    return {"repredict": rp, "train_mode_verdicts": old["verdicts"],
            "train_mode_extraction": {c: {sp: {k: old["extraction"][c][sp][k] for k in ("yaw_upper_bin", "front_back", "yaw_upper_median_err")}
                                          for sp in ("VAL", "TEST")} for c in heads if c in old["extraction"]},
            "train_mode_mirror": old.get("mirror"),
            "note": "analysis.json (stage1) holds the corrected eval-mode results; nothing was retrained or re-selected"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=str(ROOT / "result/w156"))
    ap.add_argument("--out", default=str(ROOT / "examples/experimental_body_frame/w156_result.json"))
    a = ap.parse_args()
    s = Path(a.src)
    jobs = [json.loads(l) for l in (s / "gpu_jobs.jsonl").read_text().splitlines() if l.strip()]
    freeze = (s / "declaration_freeze.txt").read_text().splitlines()
    trains = {p.name: {k: v for k, v in J(p).items() if k != "log"} for p in sorted(s.glob("train_*.json"))}
    w151 = J(ROOT / "result/w151/referenced/referenced.json")
    ret = None
    if w151:
        A = w151["pooled"]["all"]
        ret = {"rows": A["final/A/E_pn"]["n"], "note": "W151 referenced 3DPW TEST rows (historical); pelvis->neck direction error (deg)",
               **{k: {q: A[k][q] for q in ("median", "p90", "p99")} for k in ("wham/A/E_pn", "wham/B/E_pn", "reference/A/E_pn", "reference/B/E_pn",
                                                                             "final/A/E_pn", "final/B/E_pn", "final/wham_smpl/E_pn",
                                                                             "wham/A/pelvis_to_wrist_l", "wham/B/pelvis_to_wrist_l")}}
    out = {
        "schema": "animcv.w156.result.v1",
        "batch": "W156 reconstruction error-grounded semantic understanding (F2 orientation; Qwen3-VL-8B native / latent / vision)",
        "branch": "Dual_Stage_Generator",
        "declarations": [{"path": str(p.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(p),
                          "frozen_sha256": freeze[i].split()[2] if i < len(freeze) else None, "frozen_line": freeze[i] if i < len(freeze) else None}
                         for i, p in enumerate(DECL)],
        "gpu": {"device": "vislab70 RTX 3080 Ti (device 1)", "jobs": [{k: j.get(k) for k in ("label", "seconds", "rc", "note")} for j in jobs],
                "total_seconds": float(sum(j["seconds"] for j in jobs)), "ceiling_seconds": 7200},
        "stage0": {"trainval": census_summary(J(s / "census_trainval.json")), "test": census_summary(J(s / "census_test.json")),
                   "retargeting_W151": ret},
        "extraction": {p.stem: J(p) for p in sorted(s.glob("extract_*.json"))},
        "crops512": J(s / "crops512_summary.json"),
        "training": trains,
        "native_scoring": J(s / "native.json"),
        "stage1": J(s / "analysis.json"),
        "stage2": ({k: v for k, v in J(s / "stage2.json").items() if k != "log"} | {"log_every_25": J(s / "stage2.json")["log"]}
                   if J(s / "stage2.json") else None),
        "correction_stage1_head_dropout": corrections(s),
        "privacy": "aggregate metrics only; crops, features, predictions, native scores, decoder / LoRA weights stay private on vislab70",
    }
    Path(a.out).write_text(json.dumps(r4(out), indent=1, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    print("wrote", a.out, (out["stage1"] or {}).get("verdicts"))


if __name__ == "__main__":
    main()
