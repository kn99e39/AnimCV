#!/usr/bin/env python3
"""W161 committed evidence: aggregates only, hash-linked to the declaration.
    python scripts/w161_evidence.py   (reads result/w161, writes examples/experimental_body_frame/w161_result.json)"""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "result/w161"
DECL = ROOT / "examples/experimental_body_frame/w161_declaration.json"
OUT = ROOT / "examples/experimental_body_frame/w161_result.json"
DROP = {"per_sequence", "intervals", "per_sequence_hand_error_cm_by_condition"}

STATUS = {
    "H_A_subject_grounding": ("Partially Supported", "identity-correct evidence coverage above WHAM_longest and swap follow rate >= 0.90, but overlap-frame hand error is higher than WHAM_oracle_assoc"),
    "H_B_relations": ("Not Supported", "macro AP of FULL is not above M0, the label function on WHAM, or the label function on its own output"),
    "H_C_temporal": ("Partially Supported", "better than slerp / hold at 45-frame gaps and at the end of all gaps; never better than the evidence-free M0; phases inside gaps not recovered"),
    "H_D_semantic_link": ("Partially Supported", "capped by declaration; GT and swapped R move the hand in the expected direction, zero R does not"),
    "H_E_utility_causality": ("Not Supported", "evidence (NOR - M0) and relation feeding (FULL - NOR) do not lower the hand error; evidence raises it on all frames"),
    "H_F_animation": ("Supported", "declared TEST_U rule met; exploratory: the evidence-free M0 gives the same gain; not repeated on the inspected TEST_I sequences"),
}


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k not in DROP}
    if isinstance(o, list):
        return [strip(v) for v in o]
    if isinstance(o, float):
        return None if not np.isfinite(o) else round(o, 4)
    return o


def probes():
    p = json.loads((R / "results/probes_test.json").read_text())
    out = {}
    for key in ("real_pairs", "amass_pairs"):
        arms = {}
        for arm in ("hold", "M0", "NOR", "FULL"):
            v = np.array([np.mean([x for n, x in r["arms"].items() if n.startswith(arm)], 0) for r in p[key]])
            arms[arm] = {"follow_rate": float(v[:, 0].mean()), "joint_error_cm": float(v[:, 1].mean())}
        out[key] = {"n_pairs": len(p[key]), "arms": arms}
    b = p["betas_rescale"]
    out["betas_rescale_hand_error_cm"] = {str(s): {a: float(np.mean([np.mean([v for n, v in x["arms"].items() if n.startswith(a)]) for x in b if x["beta0"] == s]))
                                                   for a in ("init", "M0", "NOR", "FULL")} for s in sorted({x["beta0"] for x in b})}
    return out


def main():
    L = lambda n: json.loads((R / n).read_text())  # noqa: E731
    pilot = {}
    for line in (R / "pilot/evuse_amass.out").read_text().splitlines():
        name, body = line.split(" ", 1)
        pilot[Path(name).stem] = json.loads(body)["evidence_gain_cm"]
    e2 = L("results/test_endpoints2.json")
    out = {"schema": "animcv_w161_result_v1",
           "declaration": {"path": str(DECL.relative_to(ROOT)).replace("\\", "/"), "sha256": hashlib.sha256(DECL.read_bytes().replace(b"\r\n", b"\n")).hexdigest()},
           "hypothesis_status": {k: {"status": s, "basis": b} for k, (s, b) in STATUS.items()},
           "TEST_U_metrics": strip(L("results/test_metrics.json")), "TEST_I_metrics": strip(L("results/test_metrics_TEST_I.json")),
           "relations_interventions_attribution": strip(L("results/test_endpoints.json")),
           "subject_gaps_interface": {**strip({k: v for k, v in e2.items() if k != "C1"}),
                                      "C1": {g: strip(v) for g, v in e2["C1"].items()}, "C1_per_seed": strip(L("results/test_gap_per_seed.json"))},
           "census_pairs_events": strip(L("results/test_endpoints3.json")), "probes": strip(probes()),
           "label_variants": {v: {"macro_AP": {k: round(x["macro_AP"], 4) for k, x in L(f"results/labels_{v}/test_endpoints.json")["B1_macro_AP"].items()},
                                  "FULL_minus": strip(L(f"results/labels_{v}/test_endpoints.json")["B1_FULL_minus"]),
                                  "active_hand_error": {k: strip(L(f"results/labels_{v}/test_metrics.json")[k]["active"]) for k in ("E1_NOR_minus_M0", "E2_FULL_minus_NOR", "E3_FULL_minus_WHAM_stitched")}}
                              for v in ("strict", "loose")},
           "pilot_evidence_gain_cm": strip(pilot), "rig": strip(L("rig/summary.json")), "rig_exploratory_M0_in_place_of_FULL": strip(L("rig_m0/summary.json")),
           "secondary_12_clips": strip({k: v for k, v in L("rig/secondary_12clips.json").items() if k != "clips"})}
    if (R / "rig/check.json").exists():
        c = L("rig/check.json")
        out["blender_check"] = {"actions": len(c), "bone_vector_max_dev_m": max(x["bone_vector_max_dev_m"] for x in c.values()), "V6_all_pass": all(x["V6_pass"] for x in c.values()),
                                "edge_strain_p99_max": {r: max(x["edge_strain_p99_max"] for k, x in c.items() if k.endswith(r)) for r in ("FULL_A0", "FULL_A1L")},
                                "reimport": {k: x["reimport"] for k, x in c.items() if "reimport" in x}}
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(OUT, OUT.stat().st_size)


if __name__ == "__main__":
    main()
