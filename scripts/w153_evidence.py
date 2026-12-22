"""W153 committed evidence: aggregate-only result JSON from the private run summaries (local, no arrays).

Inputs (copied from vislab70 into the gitignored result/w153/): analysis.json, readout.json, gate.json, stage0.json,
census.json, cache.json, gpu_jobs.jsonl, optional lora.json.  Output: examples/experimental_body_frame/w153_result.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DECL = ROOT / "examples/experimental_body_frame/w153_declaration.json"
BIN = ("depth", "h", "v", "front")
REG = ("uv", "dist", "bone_dir", "flex")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def r3(x):
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: r3(v) for k, v in x.items()}
    if isinstance(x, list):
        return [r3(v) for v in x]
    return x


def static_summary(b):
    rep, iv = b["report"], b["interventions"]
    out = {"rows": rep["rows"]}
    for f in BIN:
        out[f] = {"ba": rep[f]["ba"], "acc": rep[f]["acc"], "prior_majority_acc": rep[f]["prior_majority_acc"], "ece": rep[f]["ece"],
                  "sequences_above_0.5": rep[f]["sequences_above_0.5"], "per_sequence_ba": {k: v["ba"] for k, v in rep[f]["per_sequence"].items()},
                  "above_prior": rep[f]["above_prior"], "same_actor_follow": iv["same_actor_swap"][f]["follow_rate"],
                  "prior_follow": iv["same_actor_swap"][f]["prior_follow_rate"], "prediction_changed": iv["same_actor_swap"][f]["prediction_changed"],
                  "different_sequence_ba": iv["different_sequence"][f]["ba_vs_own_labels"]["value"],
                  "blank_agrees_with_prior": iv.get("blank", {}).get(f, {}).get("agrees_with_prior_majority"),
                  "grounded": b["grounded"][f]}
        bd = rep[f].get("breakdowns", {})
        if "strata" in bd:
            out[f]["strata"] = {k: {"instances": v["instances"], "ba": (v.get("ba") or {}).get("value"), "acc": (v.get("acc") or {}).get("value"),
                                    "prior_acc": v.get("prior_majority_acc"), "acc_minus_prior": v.get("acc_minus_prior")} for k, v in bd["strata"].items()}
        if "pair_category" in bd:
            out[f]["pair_category"] = bd["pair_category"]
            out[f]["lr_pairs"] = bd["lr_pairs"]
        if "per_region_child" in bd:
            out[f]["per_region"] = bd["per_region_child"]
    for f in REG:
        out[f] = {"error": rep[f]["error"], "prior_error": rep[f]["prior_error"]["value"], "ratio_to_prior": rep[f]["ratio_to_prior"],
                  "above_prior": rep[f]["above_prior"], "swap_minus_matched": iv["same_actor_swap"][f]["swap_minus_matched_error"],
                  "different_sequence_minus_matched": iv["different_sequence"][f]["minus_matched"]["value"],
                  "blank": iv.get("blank", {}).get(f), "grounded": b["grounded"][f], "unit": rep[f]["unit"]}
    if "complementarity" in b:
        out["complementarity"] = b["complementarity"]
    if "pose_consistency" in b:
        out["pose_consistency"] = b["pose_consistency"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default=str(ROOT / "result/w153"))
    ap.add_argument("--out", default=str(ROOT / "examples/experimental_body_frame/w153_result.json"))
    a = ap.parse_args()
    run = Path(a.run)
    J = lambda n: json.loads((run / n).read_text())  # noqa: E731
    an, ro, gate, st0, cen, cache = J("analysis.json"), J("readout.json"), J("gate.json"), J("stage0.json"), J("census.json"), J("cache.json")
    lora = J("lora.json") if (run / "lora.json").exists() else None
    jobs = [json.loads(l) for l in (run / "gpu_jobs.jsonl").read_text().splitlines() if l.strip()]
    res = {
        "schema": "animcv_w153_result_v1", "batch": "W153", "branch": "Dual_Stage_Generator",
        "declaration": {"path": str(DECL.relative_to(ROOT)).replace("\\", "/"), "sha256_lf": sha(DECL)},
        "gpu": {"device": "vislab70 RTX 3080 Ti (device 1)", "jobs": [{"label": j["label"], "seconds": round(j["seconds"], 1), "rc": j["rc"]} for j in jobs],
                "total_s": round(sum(j["seconds"] for j in jobs), 1), "ceiling_s": 7200},
        "integrity": an["integrity"],
        "census": cen,
        "stage0": {k: st0[k] for k in st0 if k not in ("memory_cache",)},
        "cache": cache,
        "readout": {k: v for k, v in ro.items() if k not in ("log",)},
        "stage2_gate": gate,
        "lora": None if lora is None else {k: v for k, v in lora.items() if k not in ("log",)},
        "verdicts": an["verdicts"],
    }
    for role in ("EVAL_FRESH", "VAL_SELECT", "HIST_DEV"):
        blk = an[role]
        r = {"static": {k: static_summary(v) for k, v in blk["static"].items()}, "temporal": blk.get("temporal", {})}
        for k in ("vlm_vs_vision", "adaptation"):
            if k in blk:
                r[k] = blk[k]
        res[role] = r
    Path(a.out).write_text(json.dumps(r3(res), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", a.out, "verdicts", {k: v["verdict"] for k, v in res["verdicts"].items()})


if __name__ == "__main__":
    main()
