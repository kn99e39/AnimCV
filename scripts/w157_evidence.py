"""W157 aggregate evidence (local): result/w157/{census_trainval,census_test,integrity}.json + declaration_freeze.txt
-> examples/experimental_body_frame/w157_result.json.  Aggregates only (no per-frame rows, no episode lists)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "result/w157"
OUT = ROOT / "examples/experimental_body_frame/w157_result.json"
DECL = ROOT / "examples/experimental_body_frame/w157_declaration_stage0.json"


def fam_summary(f):
    keep = ("units", "erroneous_units", "normal_units", "erroneous_rate", "episodes", "episode_sequences", "episode_class",
            "unit_class", "temporal_only_episodes", "temporal_only_episodes_by_class", "corrective_temporal_oracle",
            "observability_profile", "condition_A", "ci")
    out = {k: f[k] for k in keep if k in f}
    for o in ("oracle_center", "oracle_temporal", "oracle_unrestricted"):
        out[o] = {k: f[o][k] for k in ("precision", "precision_vs_normal", "recall", "fp_rate", "flagged", "episodes_caught",
                                         "episode_catch", "episodes_caught_by_class")}
    return out


def error_rate_by_class(g):
    """Limb units: erroneous rate per temporal-observability class (erroneous units / all units of the class)."""
    f = g["families"]["R_relation"]
    allc, errc = f["observability_profile"]["all_units"], f["unit_class"]
    return {c: {"units": allc[c], "erroneous": errc.get(c, 0), "rate": errc.get(c, 0) / allc[c]} for c in sorted(allc)}


def group_summary(g):
    return {"distribution": g["distribution"], "limb_error_rate_by_class": error_rate_by_class(g),
            "families": {k: fam_summary(v) for k, v in g["families"].items()}}


def main():
    tv = json.loads((RES / "census_trainval.json").read_text())
    te = json.loads((RES / "census_test.json").read_text())
    integ = json.loads((RES / "integrity.json").read_text())
    freeze = [l.split() for l in (RES / "declaration_freeze.txt").read_text().splitlines() if l.strip()]
    decl_sha = hashlib.sha256(DECL.read_bytes()).hexdigest()
    review = RES / "review_index.json"
    res = {
        "schema": "animcv.w157.result.v1",
        "batch": "157 Error-Rich Temporal Evidence and Semantic Encoder Feasibility",
        "declaration": {"file": DECL.name, "sha256": decl_sha, "freeze_log": [{"tag": a, "sha256": b, "utc": c} for a, b, c in freeze],
                        "final_matches_last_freeze": decl_sha == freeze[-1][1], "amendments": len(json.loads(DECL.read_text())["amendments"])},
        "compute": {"gpu_s": 0, "gpu_cap_s": 7200, "machine": "vislab70 CPU (WHAM env); RTX 3080 Ti (device 1) authorized but not needed",
                    "not_used": ["RTX 3090 (device 0)", "LabServer63"], "downloads": "none"},
        "integrity": {"checks": integ["checks"], "bank_vs_tracks": integ["bank_vs_tracks"], "hmr_rows_vs_bank": integ["hmr_rows_vs_bank"],
                      "w152_ref_vs_tracks_max_joint_m": integ["w152_ref_vs_tracks_max_joint_m"],
                      "reference_projection_vs_detection": integ["reference_projection_vs_detection"],
                      "3dhp": {k: v["pinhole_fit"] | {"valid_rows": v["valid_rows"], "frames": v["frames"]} for k, v in integ["3dhp"].items()},
                      "3dpw_sequences": len(integ["3dpw"])},
        "selection": tv["selection"],
        "stage1": "NOT RUN (declared stop: no family eligible on TRAIN/VAL)",
        "stage2": "NOT RUN (Stage-1 conditions not reached)",
        "condition_A_tau": tv["condition_A_tau"],
        "trainval": {k: group_summary(v) for k, v in tv.items() if isinstance(v, dict) and "families" in v},
        "test_descriptive": {k: group_summary(v) for k, v in te.items() if isinstance(v, dict) and "families" in v},
        "episode_counts": {part: {"families": sorted({e["family"] for e in r["episodes_list"]}), "episodes": len(r["episodes_list"])}
                           for part, r in (("trainval", tv), ("test", te))},
    }
    if review.exists():
        idx = json.loads(review.read_text())
        res["visual_review"] = {"sheets": len(idx), "by_class": {}, "location": "user_eval/W157_temporal_observability (private)"}
        for e in idx:
            k = f"{e['family']}|{e['class']}"
            res["visual_review"]["by_class"][k] = res["visual_review"]["by_class"].get(k, 0) + 1
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(OUT, OUT.stat().st_size)


if __name__ == "__main__":
    main()
