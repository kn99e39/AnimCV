"""W151 evidence: aggregate the frozen-declaration measurements into examples/experimental_body_frame/w151_result.json
(aggregate numbers only; no per-frame arrays, SMPL-derived arrays or 3DPW-derived per-frame data) and grade H1-H4
exactly as declared in w151_declaration.json."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

R = ROOT / "result/w151"
DECL = ROOT / "examples/experimental_body_frame/w151_declaration.json"
OUT = ROOT / "examples/experimental_body_frame/w151_result.json"
DEV = ("s1", "fresh", "c02", "c03", "c05", "c06")


def j(p):
    return json.loads((R / p).read_text())


def med(x):
    return x["median"]


def main():
    import w151_chain as W
    decl_sha = hashlib.sha256(DECL.read_bytes()).hexdigest()
    auth, ctl, dev, ref, be, ed = j("authenticate.json"), j("controls.json"), j("dev.json"), j("referenced/referenced.json"), j("blender_eval.json"), j("edit/edit.json")
    rend = j("render/render_execution.json")
    for name, rep in (("controls", ctl), ("dev", dev), ("referenced", ref), ("blender_eval", be)):
        if rep["declaration_sha256"] != decl_sha:
            raise SystemExit(f"STOP: {name} was not produced under the frozen declaration")
    P = dev["populations"]
    rp = ref["pooled"]
    # ---------------------------------------------------------------------------------------------------- H1 ---
    h1 = {"a": {"value": ctl["root_invariance_max_deg"], "pass": max(ctl["root_invariance_max_deg"].values()) <= 1e-9},
          "b": {"reference_input_A_median": med(rp["all"]["reference/A/E_pn"]), "wham_input_A_median": med(rp["all"]["wham/A/E_pn"]),
                "ratio": med(rp["all"]["reference/A/E_pn"]) / med(rp["all"]["wham/A/E_pn"])},
          "c": {k: ctl["controls"][f"straight_spine/{k}"]["baseline"]["E_pn"] for k in ("arc_30", "arc_60")},
          "d": {n: P[n]["A_python_reproduces_w150_attribution_deg"] for n in DEV}}
    h1["b"]["pass"] = h1["b"]["ratio"] >= 0.5
    h1["c"] = {"values": h1["c"], "pass": min(h1["c"].values()) >= 1.0}
    h1["d"] = {"values": h1["d"], "pass": all(h1["d"][n] <= 0.2 for n in DEV if n != "s1"),
               "note": "s1 attribution used W149 rest 'none' (reported, not gated)"}
    h1["supported"] = all(h1[k]["pass"] for k in "abcd")
    # ---------------------------------------------------------------------------------------------------- H2 ---
    dp = dev["pooled"]
    wins = {n: med(P[n]["B"]["E_pn"]) < med(P[n]["A"]["E_pn"]) for n in DEV}
    h2 = {"a": {"A": med(dp["A"]["E_pn"]), "B": med(dp["B"]["E_pn"]), "ratio": med(dp["B"]["E_pn"]) / med(dp["A"]["E_pn"])},
          "b": {"dev_B_better": wins, "heldout_wham": {"A": med(rp["heldout"]["wham/A/E_pn"]), "B": med(rp["heldout"]["wham/B/E_pn"])}},
          "c": {inp: {"A": med(rp["all"][f"{inp}/A/E_pn"]), "B": med(rp["all"][f"{inp}/B/E_pn"]),
                      "ratio": med(rp["all"][f"{inp}/B/E_pn"]) / med(rp["all"][f"{inp}/A/E_pn"])} for inp in ("wham", "reference")},
          "d": {"A": med(dp["A"]["E_shape"]), "B": med(dp["B"]["E_shape"]), "ratio": med(dp["B"]["E_shape"]) / med(dp["A"]["E_shape"])}}
    h2["a"]["pass"] = h2["a"]["ratio"] <= 0.5
    h2["b"]["pass"] = sum(wins.values()) >= 5 and h2["b"]["heldout_wham"]["B"] < h2["b"]["heldout_wham"]["A"]
    h2["c"]["pass"] = all(h2["c"][i]["ratio"] <= 0.5 for i in ("wham", "reference"))
    h2["d"]["pass"] = h2["d"]["ratio"] <= 0.5
    h2["supported"] = all(h2[k]["pass"] for k in "abcd")
    h2["tails_dev_pooled"] = {c: {m: dp[c][m] for m in ("E_pn", "E_shape")} for c in ("A", "B")}
    h2["per_population_dev"] = {n: {c: {m: P[n][c][m] for m in ("E_pn", "E_shape", "E_land_spine1", "E_land_spine2", "E_land_spine3")}
                                    for c in ("A", "B")} for n in DEV}
    h2["referenced_pooled"] = rp
    h2["final_reference_relative_note"] = ("final/*: rig chain driven by WHAM vs 3DPW reference SMPL chain (camera frame); "
                                           "final/wham_smpl: WHAM's own SMPL chain vs reference (no retargeting) = context floor; not gated")
    # ---------------------------------------------------------------------------------------------------- H3 ---
    bp = be["populations"]
    twist = {k: {"monotone": v["candidate_twist_monotone"], "terminal_err_deg": v["candidate_terminal_equals_source_deg"],
                 "profile": v["candidate_twist_profile_deg"], "baseline_profile": v["baseline_twist_profile_deg"]}
             for k, v in ctl["controls"].items() if k.endswith("/twist_45")}
    h3 = {"a": {"pass": all(P[n]["object_identical"] for n in DEV)},
          "b": {"python_max": max(P[n]["nonspine_channel_max_abs"] for n in DEV), "blender_stored_max": max(bp[n]["nonspine_stored_keys_A_vs_B_max_abs"] for n in DEV)},
          "c": {"max_deg": max(P[n]["B"][f"anchor_{b}_deg"]["max"] for n in DEV for b in ("spine_05", "neck_01", "neck_02"))},
          "d": {"python_max_deg": max(P[n]["chord_contract_max_deg"] for n in DEV), "blender_max_deg": max(bp[n]["B"]["chord_contract_blender_max_deg"] for n in DEV)},
          "e": {"controls": twist},
          "f": {"violations": {n: P[n]["temporal"]["B_violations_gt_source_plus_1deg"] for n in DEV},
                "baseline_violations": {n: P[n]["temporal"]["A_violations_gt_source_plus_1deg"] for n in DEV},
                "steps": {n: P[n]["temporal"] for n in DEV}},
          "g": {"blender_bone_length_max_change_m": max(bp[n]["B"]["bone_length_max_change_m"] for n in DEV),
                "blender_vs_python_fk_max_m": max(bp[n]["B_blender_vs_python_fk_m"] for n in DEV)},
          "h": {"nonspine_native_recovered_from_B_keys_max_deg": max(bp[n]["nonspine_native_recovered_from_B_keys_max_deg"] for n in DEV)}}
    h3["b"]["pass"] = h3["b"]["python_max"] <= 1e-9 and h3["b"]["blender_stored_max"] <= 1e-6
    h3["c"]["pass"] = h3["c"]["max_deg"] <= 1e-6
    h3["d"]["pass"] = h3["d"]["python_max_deg"] <= 1e-6 and h3["d"]["blender_max_deg"] <= 1e-3
    h3["e"]["pass"] = all(v["monotone"] and v["terminal_err_deg"] <= 1e-6 for v in twist.values())
    h3["f"]["pass"] = sum(h3["f"]["violations"].values()) == 0
    h3["g"]["pass"] = h3["g"]["blender_bone_length_max_change_m"] <= 1e-5 and h3["g"]["blender_vs_python_fk_max_m"] <= 1e-5
    h3["h"]["pass"] = h3["h"]["nonspine_native_recovered_from_B_keys_max_deg"] <= 1e-3
    h3["supported"] = all(h3[k]["pass"] for k in "abcdefgh")
    h3["reported_relations_dev"] = {n: {c: {k: P[n][c][k] for k in P[n][c] if k.startswith("pelvis_to")} for c in ("A", "B")} for n in DEV}
    h3["reported_twist_local_abs_deg"] = {n: P[n]["twist_local_abs_deg"] for n in DEV}
    h3["reported_nonspine_armature_rotation_vs_W150_W_max_deg"] = {n: P[n]["nonspine_armature_rotation_vs_W150_W_max_deg"] for n in DEV}
    h3["thorax_interval_inside_last_segment_frames"] = {n: [P[n]["thorax_inside_last_segment_frames"], P[n]["frames"]] for n in DEV}
    # ---------------------------------------------------------------------------------------------------- H4 ---
    def action_ok(b, T):
        return (b["fcurves"] == 88 and b["interpolation"] == {"CONSTANT": 88} and b["non_integer_keys"] == 0 and not b["location_keyed"]
                and b["frame_mapping_complete"] and len(b["actions_in_file"]) == 1 and b["ownership"]["objects_with_animation"] == ["root"]
                and b["ownership"]["object_level_paths"] == ["rotation_quaternion"] and b["ownership"]["pose_bone_paths"] == 21)
    bwins = {n: med(bp[n]["B"]["E_pn"]) < med(bp[n]["A"]["E_pn"]) for n in DEV}
    rendered = {}
    for n in DEV:
        for t in ("A", "B"):
            rendered[f"{n}_{t}"] = len(list((R / "render" / f"{n}_{t}").glob("*.png")))
    h4 = {"a": {n: {"frames": bp[n]["frames"], "ok": action_ok(bp[n]["B"], bp[n]["frames"]), "blend_sha256": bp[n]["B_blend_sha256"]} for n in DEV},
          "b": {"A": med(be["pooled_E_pn"]["A"]), "B": med(be["pooled_E_pn"]["B"]), "ratio": med(be["pooled_E_pn"]["B"]) / med(be["pooled_E_pn"]["A"]),
                "B_better": bwins, "per_motion": {n: {"A": bp[n]["A"]["E_pn"], "B": bp[n]["B"]["E_pn"], "A_E_shape": bp[n]["A"]["E_shape"],
                                                      "B_E_shape": bp[n]["B"]["E_shape"]} for n in DEV}},
          "c": {"edited": ed["edited"], "undo": ed["undo"], "restored_digest_equal": ed["restored"]["digest_equals_original"],
                "fresh_readback_digest_equal": ed["restored_fresh_readback"]["value_digest_equal"], "original_unchanged": ed["original_blend_unchanged"]},
          "d": {"rendered_png": rendered, "frames_per_motion": {n: v["frames"] for n, v in rend["actions"].items()}, "protected_unchanged": rend["protected_unchanged"]}}
    h4["a"]["pass"] = all(v["ok"] for v in h4["a"].values() if isinstance(v, dict))
    h4["b"]["pass"] = h4["b"]["ratio"] <= 0.5 and sum(bwins.values()) >= 5
    h4["c"]["pass"] = h4["c"]["restored_digest_equal"] and h4["c"]["fresh_readback_digest_equal"] and h4["c"]["original_unchanged"]
    h4["d"]["pass"] = (rend["protected_unchanged"] and all(rendered[f"{n}_A"] == rendered[f"{n}_B"] == 3 * rend["actions"][n]["frames"] for n in DEV))
    h4["supported"] = all(h4[k]["pass"] for k in "abcd")
    h4["human_acceptance"] = "separate judgment (user_eval/W151_chain_spine); not claimed"
    prot = W.protected()
    res = {"schema": "animcv_w151_result_v1", "declaration_sha256": decl_sha, "authenticated": auth["authenticated"],
           "protected_unchanged_at_evidence": prot["declared_equal"], "protected_mismatch": prot["mismatch"],
           "synthetic_controls": {k: {"A_E_pn": v["baseline"]["E_pn"], "B_E_pn": v["candidate"]["E_pn"], "A_E_shape": v["baseline"]["E_shape"],
                                      "B_E_shape": v["candidate"]["E_shape"]} for k, v in ctl["controls"].items()},
           "heldout_selection": ref["heldout_selection"],
           "referenced_rows": {p: sum(t["rows"] for t in v["tracks"].values()) for p, v in ref["populations"].items()},
           "H1_mechanism": h1, "H2_chain_fidelity": h2, "H3_anatomical_preservation": h3, "H4_actual_animation": h4,
           "verdicts": {"H1": "SUPPORTED" if h1["supported"] else "NOT SUPPORTED", "H2": "SUPPORTED" if h2["supported"] else "NOT SUPPORTED",
                        "H3": "SUPPORTED" if h3["supported"] else "NOT SUPPORTED", "H4": "SUPPORTED" if h4["supported"] else "NOT SUPPORTED"}}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["verdicts"]), "protected", res["protected_unchanged_at_evidence"])
    for h, d in (("H1", h1), ("H2", h2), ("H3", h3), ("H4", h4)):
        print(h, {k: d[k]["pass"] for k in d if isinstance(d[k], dict) and "pass" in d[k]})


if __name__ == "__main__":
    main()
