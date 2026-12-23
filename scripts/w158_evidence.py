"""W158 evidence: aggregate-only result JSON + declared verdicts (local; reads result/w158 copied from vislab70).

  python scripts/w158_evidence.py  -> examples/experimental_body_frame/w158_result.json
No 3DPW-derived per-row arrays, predictions or weights are written.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "result/w158"
OUT = ROOT / "examples/experimental_body_frame/w158_result.json"
DECL = ROOT / "examples/experimental_body_frame/w158_declaration.json"


def j(name, default=None):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else default


def sig_lt0(c):
    return c is not None and c["ci95"][1] < 0


def preservation(m):
    n = m["correction"]["normal_units"]
    rows = m["rows_vs_A0"]
    checks = {"new_major_ge30": n["new_major_ge30"], "new_major_ok": n["new_major_ge30"] <= 0.01,
              "worsened_10deg": n["worsened_10deg"], "worsened_10deg_ok": n["worsened_10deg"] <= 0.03,
              "rows_worsened_5mm": rows["worsened_5mm"], "rows_improved_5mm": rows["improved_5mm"],
              "rows_ok": rows["worsened_5mm"] <= rows["improved_5mm"]}
    checks["holds"] = checks["new_major_ok"] and checks["worsened_10deg_ok"] and checks["rows_ok"]
    return checks


def q_total(comp, meth):
    c = comp["mpjpe_mm"]
    pres = preservation(meth)
    big = c["diff"] <= -3.0
    limb = sig_lt0(comp["limb_err_deg"])
    if not sig_lt0(c):
        v = "not supported"
    elif big and limb and pres["holds"]:
        v = "success"
    else:
        v = "partial"
    return {"verdict": v, "mpjpe": c, "limb_err": comp["limb_err_deg"], "preservation": pres, "meets_3mm": big}


def q_smooth(comp, mb, ma):
    c = comp["mpjpe_mm"]
    fast_ok = comp["fast_rows_mpjpe_mm"]["ci95"][1] < 0.5
    path_ok = abs(mb["path_ratio"] - 1) < abs(ma["path_ratio"] - 1)
    if not sig_lt0(c):
        v = "not supported"
    elif c["diff"] <= -1.5 and fast_ok and path_ok:
        v = "success"
    else:
        v = "partial"
    return {"verdict": v, "mpjpe": c, "fast_rows": comp["fast_rows_mpjpe_mm"], "fast_ok": fast_ok,
            "path_ratio": {"B": mb["path_ratio"], "A1*": ma["path_ratio"], "closer_to_1": path_ok}}


def q_correct(m):
    e = m["correction"]["erroneous_units"]
    ep = m["correction"].get("episodes", {})
    if e["mean_delta_deg"] <= -5 and e["fixed_lt30"] >= 0.15 and ep.get("corrected_mean_lt30", 0) >= 0.15:
        v = "success"
    elif e["mean_delta_deg"] < 0 and e["fixed_lt30"] >= 0.05:
        v = "partial"
    else:
        v = "not supported"
    return {"verdict": v, "erroneous_units": e, "episodes": ep}


def q_visual(P, x):
    comps = P["comparisons"]
    if f"{x} - B" not in comps:
        return {"verdict": "inconclusive (not run)"}
    c = comps[f"{x} - B"]["mpjpe_mm"]
    wr = comps.get(f"{x} - {x}:feat_wrong_frame", {}).get("mpjpe_mm")
    rm = comps.get(f"{x} - {x}:feat_removed", {}).get("mpjpe_mm")
    cf_wrong = wr is not None and wr["diff"] <= -1.0 and wr["ci95"][1] < 0
    cf_removed = sig_lt0(rm)
    if not sig_lt0(c):
        v = "not supported"
    elif c["diff"] <= -1.5 and cf_wrong and cf_removed:
        v = "success"
    else:
        v = "partial"
    return {"verdict": v, "minus_B": c, "matched_minus_wrong_frame": wr, "matched_minus_removed": rm,
            "counterfactual_wrong_ok": cf_wrong, "counterfactual_removed_ok": cf_removed}


def main():
    ev = j("eval.json")
    sel = j("a1_select.json")
    rep = {"schema": "animcv_exp_w158_result_v1", "declaration_sha256": hashlib.sha256(DECL.read_bytes()).hexdigest(),
           "declaration_freeze_log": (R / "declaration_freeze.txt").read_text().strip().splitlines(),
           "stage0": {"contract": j("stage0_contract.json"), "amass_full": j("stage0_amass_full.json"), "population": j("stage0_population.json")},
           "smoke_gate_step2000": j("smoke.json"), "smoke_gate_final": j("smoke_final.json"), "synthetic_eval": j("synth_eval.json"),
           "selection": {k: j(f"select_{k}.json") for k in ("B", "C", "D")}, "a1_select": sel,
           "feature_extraction": j("feat_extract.json"), "feature_smoke": j("feat_smoke_extract.json"),
           "post_hoc_diagnostics": {"note": "added after results; never used for verdicts",
                                    "B_scratch": "same fine-tune from identity init (no geometry pretraining); in evaluation.populations as B_scratch",
                                    "conf_unknown": "inference with every detector confidence marked unknown; in evaluation as <model>:conf_unknown",
                                    "signed_hinge_bias": j("bias_diagnostic.json"), "constant_hinge_bias_correction": j("biasfix_diagnostic.json")},
           "review_index": j("review_index.json")}
    gj = [json.loads(x) for x in (R / "gpu_jobs.jsonl").read_text().splitlines() if x.strip()] if (R / "gpu_jobs.jsonl").exists() else []
    rep["gpu"] = {"jobs": gj, "total_s": sum(x["seconds"] for x in gj), "cap_s": 7200}
    if ev:
        rep["evaluation"] = ev
        P = ev["populations"]["P_H/TEST"]
        a1s = min(("A1", "A1c"), key=lambda k: sel[k]["val_select_mpjpe_by_sigma"][str(sel[k]["sigma_s"])])
        M, Cm = P["methods"], P["comparisons"]
        v = {"A1_star": a1s}
        if "B" in M:
            v["Q1_completion_total_B_minus_A0"] = q_total(Cm["B - A0"], M["B"])
            v["Q2_learned_beyond_smoothing_B_minus_A1star"] = q_smooth(Cm[f"B - {a1s}"], M["B"], M[a1s])
            v["Q3_actual_error_correction_B"] = q_correct(M["B"])
            cc = Cm.get("B - B:centre_only")
            v["Q8_temporal_context_use"] = {"B_minus_centre_only": cc, "used": bool(cc and cc["mpjpe_mm"]["diff"] <= -1.0 and cc["mpjpe_mm"]["ci95"][1] < 0),
                                            "B_minus_duplicate": Cm.get("B - B:duplicate"), "B_minus_shuffle": Cm.get("B - B:shuffle")}
        if "B_syn" in M:
            v["Q4_synthetic_to_real_B_syn_minus_A0"] = q_total(Cm["B_syn - A0"], M["B_syn"])
            v["Q4_actual_error_correction_B_syn"] = q_correct(M["B_syn"])
        v["Q5_vision_C_minus_B"] = q_visual(P, "C")
        v["Q6_vlm_D_minus_B"] = q_visual(P, "D")
        dc = Cm.get("D - C")
        if dc:
            d = dc["mpjpe_mm"]
            v["Q7_D_minus_C"] = {"mpjpe": d, "reading": "LM path better" if d["diff"] <= -1.0 and d["ci95"][1] < 0 else
                                 "vision better" if d["diff"] >= 1.0 and d["ci95"][0] > 0 else "unresolved"}
        rep["verdicts"] = v
    OUT.write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(rep.get("verdicts", {}), indent=1, ensure_ascii=False)[:6000])


if __name__ == "__main__":
    main()
