"""W150 evidence: aggregate the private run artefacts (result/w150) into the committed, aggregate-only
``examples/experimental_body_frame/w150_result.json`` and judge H1-H4 against the FROZEN declaration.

No per-frame reference data, model outputs or licensed-model-derived arrays are written; only scalars / summaries.
Run:  PYTHONPATH="src;scripts" python scripts/w150_evidence.py [--tests-file result/w150/pytest_w150.txt]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "result/w150"
DECL = ROOT / "examples/experimental_body_frame/w150_declaration.json"
DECL_SHA = "04d15eafd0eca17d7b7c6a09852d3164f638a604e5fd3556841571068471b161"
RESULT = ROOT / "examples/experimental_body_frame/w150_result.json"
GROUP_B = ["c02_downtown_rampAndStairs_00", "c03_downtown_runForBus_00", "c05_downtown_sitOnStairs_00", "c06_downtown_walking_00"]
SPAN_ACTION = {"c02_downtown_rampAndStairs_00": "c02_full", "c03_downtown_runForBus_00": "c03_full",
               "c05_downtown_sitOnStairs_00": "c05_full", "c06_downtown_walking_00": "c06_full"}
ELBOWS, KNEES = ("left_elbow", "right_elbow"), ("left_knee", "right_knee")


def j(p):
    return json.loads((OUT / p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rnd(x, n=4):
    if isinstance(x, float):
        return float(f"{x:.{n}g}")
    if isinstance(x, dict):
        return {k: rnd(v, n) for k, v in x.items()}
    if isinstance(x, list):
        return [rnd(v, n) for v in x]
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tests-file", default=str(OUT / "pytest_w150.txt"))
    a = ap.parse_args()
    if sha(DECL) != DECL_SHA:
        raise SystemExit("STOP: declaration changed after freeze")
    decl = json.loads(DECL.read_text())
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    gA, ctl, acts, edit, attr = j("groupA/groupA.json"), j("control/control.json"), j("actions/actions.json"), j("edit/edit.json"), j("attribution.json")
    gB, fe = j("groupB/groupB.json"), j("fresh_eval/fresh_eval.json")
    rec = j("states/fresh/reconstruct.json")
    ex = j("states/fresh/execution.json")
    rend = json.loads(next((OUT / "render").glob("render_execution_*.json")).read_text())

    # ---------------------------------------------------------------- Group A
    A = {s: {k: gA[s][k] for k in ("value_max_abs_diff_vs_W149", "blender_world_max_diff_vs_W149_m", "value_digest_equal_W149", "data_paths_equal",
                                   "channels_equal", "frames_equal", "frames", "blender_vs_python_fk_m", "ownership")} for s in ("matched", "full")}
    A_ok = all(A[s]["value_max_abs_diff_vs_W149"] <= 1e-12 and A[s]["blender_world_max_diff_vs_W149_m"] <= 1e-9 and A[s]["value_digest_equal_W149"]
               and A[s]["data_paths_equal"] and A[s]["channels_equal"] and A[s]["frames_equal"] for s in A) and gA["state_validate"]

    # ---------------------------------------------------------------- Group B / fresh metrics
    def track_summary(t):
        e = t["eval"]
        return {"rows": t["rows"], "all_finite": e["full"]["all_finite"] and e["matched"]["all_finite"],
                "fidelity_w_max_deg": max(e[s]["fidelity_w_max_deg"] for s in ("full", "matched")),
                "fidelity_g_max_deg": max(e[s]["fidelity_g_max_deg"] for s in ("full", "matched")),
                "reversibility_max_deg": max(e[s]["reversibility_max_deg"] for s in ("full", "matched")),
                "pooled_limbs_C_w_vs_C_g_full_median_deg": e["full"]["pooled_limbs_C_w_vs_C_g"],
                "per_bone_C_w_vs_C_g_full_median_deg": {b: v["C_w_vs_C_g"]["full_median"] for b, v in e["full"]["bones"].items()},
                "hinge_off_max_deg": {k: v["off_hinge_max_deg"] for k, v in t["hinge_on_reference"].items()},
                "B_vs_C_matched_full_median_deg": {b: {"B": v["B_w_full_median"], "C": v["C_w_full_median"]}
                                                   for b, v in t["B_comparison_matched"].items() if isinstance(v, dict)},
                "reconstruction_context": t["reconstruction_context"]}

    B = {}
    for cid in GROUP_B:
        c = gB["clips"][cid]
        B[cid] = {"sequence": c["sequence"], "rows": c["rows"], "action_span": {k: c["action_span"][k] for k in ("track", "actor", "frames", "count")},
                  "tracks": {k: track_summary(t) for k, t in c["tracks"].items()},
                  "consolidation_vs_W149_transfer_max_abs": max(t["consolidation_vs_W149_transfer_max_abs"] if not isinstance(t["consolidation_vs_W149_transfer_max_abs"], dict)
                                                                else max(t["consolidation_vs_W149_transfer_max_abs"].values()) for t in c["tracks"].values()),
                  "polar_vs_none_channel_max_deg": max(t["polar_vs_none_channel_max_deg"] if not isinstance(t["polar_vs_none_channel_max_deg"], dict)
                                                       else max(t["polar_vs_none_channel_max_deg"].values()) for t in c["tracks"].values())}
    fresh = {"association": fe["association"], "selected_track": fe["selected_track"],
             "all_finite": fe["eval"]["full"]["all_finite"] and fe["eval"]["matched"]["all_finite"],
             "fidelity_w_max_deg": max(fe["eval"][s]["fidelity_w_max_deg"] for s in ("full", "matched")),
             "fidelity_g_max_deg": max(fe["eval"][s]["fidelity_g_max_deg"] for s in ("full", "matched")),
             "reversibility_max_deg": max(fe["eval"][s]["reversibility_max_deg"] for s in ("full", "matched")),
             "pooled_limbs_C_w_vs_C_g_full_median_deg": fe["eval"]["full"]["pooled_limbs_C_w_vs_C_g"],
             "per_bone_C_w_vs_C_g_full": {b: {"median": v["C_w_vs_C_g"]["full_median"], "p90": v["C_w_vs_C_g"]["full_p90"],
                                              "direction_median": v["C_w_vs_C_g"]["direction_median"], "twist_abs_median": v["C_w_vs_C_g"]["twist_abs_median"]}
                                          for b, v in fe["eval"]["full"]["bones"].items()},
             "hinge_off_max_deg": {k: v["off_hinge_max_deg"] for k, v in fe["hinge_on_reference"].items()},
             "B_vs_C_matched_full_median_deg": {b: {"B": v["B_w_full_median"], "C": v["C_w_full_median"]}
                                                for b, v in fe["B_comparison_matched"].items() if isinstance(v, dict)},
             "reconstruction_context": fe["reconstruction_context"]}

    # ---------------------------------------------------------------- H3 checks (full scope, every Group B clip + fresh)
    rows = [t for cid in GROUP_B for t in B[cid]["tracks"].values()] + [fresh]
    span_actions = [SPAN_ACTION[c] for c in GROUP_B] + ["fresh_full"]
    elbow = max(r["hinge_off_max_deg"][k] for r in rows for k in ELBOWS)
    knee = max(r["hinge_off_max_deg"][k] for r in rows for k in KNEES)
    H3c = {"all_finite": all(r["all_finite"] for r in rows),
           "C_w_dir_vs_native_le_0.1": max(max(r["fidelity_w_max_deg"] for r in rows), max(acts[n]["fidelity_max_deg"] for n in span_actions)) <= 0.1,
           "C_g_dir_vs_reference_le_0.1": max(r["fidelity_g_max_deg"] for r in rows) <= 0.1,
           "recovered_from_blender_keys_le_1e-2": max(acts[n]["native_recovered_from_blender_keys_max_deg"] for n in span_actions) <= 1e-2,
           "blender_vs_python_le_1e-5_m": max(acts[n]["blender_vs_python_fk_m"] for n in span_actions) <= 1e-5,
           "bone_length_le_1e-6_m": max(acts[n]["bone_length_max_change_m"] for n in span_actions) <= 1e-6,
           "elbow_off_hinge_le_0.01": elbow <= 0.01}
    H3v = {"elbow_off_hinge_max_deg": elbow, "knee_off_hinge_max_deg": knee,
           "C_w_dir_max_deg": max(max(r["fidelity_w_max_deg"] for r in rows), max(acts[n]["fidelity_max_deg"] for n in span_actions)),
           "C_g_dir_max_deg": max(r["fidelity_g_max_deg"] for r in rows),
           "recovered_max_deg": max(acts[n]["native_recovered_from_blender_keys_max_deg"] for n in span_actions),
           "blender_vs_python_max_m": max(acts[n]["blender_vs_python_fk_m"] for n in span_actions),
           "bone_length_max_m": max(acts[n]["bone_length_max_change_m"] for n in span_actions)}

    # ---------------------------------------------------------------- H2
    fa = acts["fresh_full"]
    state_sha = sha(OUT / "states/fresh/state.npz")
    H2c = {"genuine_inference_fresh_video": ex["video_sha256"] == rec_video(rec) and ex["video_frames"] == 450,
           "pinned_weights_loaded": set(ex["loaded"]) == set(ex["weights"]) and len(ex["weights"]) == 4,
           "load_audit_complete": all(not x["missing_required"] for x in ex["learned_state_audits"]),
           "native_output_hashed": bool(json.loads((OUT / "states/fresh/native_output.json").read_text())["files"]),
           "state_validated_and_bound": state_sha == rec["state_arrays_sha256"] and rec["numerical_validity"]["all_finite"],
           "action_all_subject_frames": fa["frames"] == 450 and fa["frame_mapping_complete"],
           "readback_vs_python_le_1e-5_m": fa["blender_vs_python_fk_m"] <= 1e-5,
           "provenance_and_unavailable_recorded": len(fa["provenance_unavailable_fields"]) == 6}

    # ---------------------------------------------------------------- H4
    own_ok = all(len(acts[n]["actions_in_file"]) == 1 and acts[n]["ownership"] for n in ("fresh_full", "fresh_matched", *SPAN_ACTION.values()))
    H4c = {"a_single_ownership_frame_mapping_constant_integer_no_location": own_ok and all(
               acts[n]["frame_mapping_complete"] and acts[n]["non_integer_keys"] == 0 and not acts[n]["location_keyed"]
               and set(acts[n]["interpolation"]) == {"CONSTANT"} for n in ("fresh_full", "fresh_matched", *SPAN_ACTION.values())),
           "b_bounded_edit_and_exact_restoration": edit["edited"]["frames_with_fk_change"] == [edit["frame"]] and edit["restored"]["digest_equals_original"]
           and edit["restored"]["fk_max_diff_vs_original_m"] == 0.0 and edit["restored_fresh_readback"]["value_digest_equal"] and edit["original_blend_unchanged"],
           "c_protected_files_unchanged": all(x["protected_unchanged"] for x in (gA, ctl, acts, edit, attr, rend)),
           "d_downstream_inventory_documented": "worklog section 13 (documentation only; no downstream module modified)"}

    res = {
        "schema": "animcv_w150_result_v1", "declaration_sha256": DECL_SHA, "repository_head_at_evidence": head,
        "preserved_judgments": decl["preserved_judgments"],
        "group_A_s1_replay": A, "group_A_criteria_hold": A_ok,
        "numerical_control": {"rest": ctl["rest"], "matched": ctl["matched"], "full": ctl["full"], "adoption_gate": ctl["adoption_gate"],
                              "adopt_polar_default": ctl["adopt_polar_default"], "W149_original_contract": ctl["W149_original_contract"]},
        "fresh_reconstruction": {"command": "python -m hmr_native reconstruct --video <fresh.mkv> --backend wham --device cuda --out <run>",
                                 "video_sha256": ex["video_sha256"], "frames": ex["video_frames"], "fps": ex["video_fps"], "device": ex["device"],
                                 "seconds": ex["seconds"], "peak_cuda_gb": ex["peak_cuda_allocated_bytes"] / 1e9, "weights": ex["weights"],
                                 "load_audits": [{k: x[k] for k in ("name", "required", "missing_required")} for x in ex["learned_state_audits"]],
                                 "native_tracks": fe["native_tracks"], "subject": rec["subject"], "state_arrays_sha256": rec["state_arrays_sha256"],
                                 "numerical_validity": rec["numerical_validity"], "unavailable_fields": rec["unsupported_or_unavailable_fields"]},
        "group_B": B, "group_C_fresh_eval": fresh,
        "actions": {n: {k: acts[n][k] for k in ("scope", "frames", "source_frames", "fcurves", "interpolation", "location_keyed", "blender_vs_python_fk_m",
                                                "bone_length_max_change_m", "fidelity_max_deg", "native_recovered_from_blender_keys_max_deg", "rest_projection")}
                    for n in acts if isinstance(acts[n], dict) and "scope" in acts[n]},
        "editability": {"edit": {k: edit["edited"][k] for k in ("keyframe_insert", "digest_changed", "frames_with_fk_change", "max_fk_change_m")},
                        "undo_operator": edit["undo"], "restored": edit["restored"], "restored_fresh_readback": edit["restored_fresh_readback"],
                        "original_blend_unchanged": edit["original_blend_unchanged"]},
        "attribution": {"world_map": attr["world_map"], "A_angle_deg": attr["A_angle_deg"], "per_bone_driven_max_deg": attr["per_bone_driven_max_deg"],
                        "transfer_composite_chain_deg": attr["transfer"], "reconstruction_fresh_native_vs_reference_deg": attr["reconstruction_fresh_native_vs_reference"]},
        "renders": {n: {"frames": v["frames"], "rendered": v["rendered"]} for n, v in rend["actions"].items()},
        "H3_checks": H3c, "H3_values": H3v, "H2_checks": H2c, "H4_checks": H4c,
    }
    tests = Path(a.tests_file)
    tests_ok = tests.exists() and " passed" in tests.read_text() and " failed" not in tests.read_text()
    res["focused_tests"] = {"file": tests.name, "all_passed": tests_ok, "summary": tests.read_text().strip().splitlines()[-1] if tests.exists() else "NOT RUN"}
    res["judgments"] = {
        "H1_consolidation": "SUPPORTED" if (A_ok and tests_ok) else "NOT SUPPORTED as declared",
        "H2_end_to_end": "SUPPORTED" if all(H2c.values()) else "NOT SUPPORTED as declared",
        "H3_generalization": "SUPPORTED" if all(H3c.values()) else "NOT SUPPORTED as declared (failed: " + ", ".join(k for k, v in H3c.items() if not v) + ")",
        "H4_downstream": "SUPPORTED" if all(v is True or isinstance(v, str) for v in H4c.values()) else "NOT SUPPORTED as declared",
    }
    RESULT.write_text(json.dumps(rnd(res), indent=1) + "\n")
    print(json.dumps({"judgments": res["judgments"], "H3_values": rnd(H3v), "H2": H2c, "H4": H4c, "H3": H3c}, indent=1))


def rec_video(rec):
    return json.loads((OUT / "states/fresh/state.json").read_text())["source"]["video_sha256"]


if __name__ == "__main__":
    main()
