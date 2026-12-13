"""W146B Phase 7: one isolated experimental WHAM-derived Animation Base (Action B) on the exact W126 BaseRig.

A is the authenticated W126 original Animation Base (``baseline.blend``), produced by the frozen W105 GT-free S0
FIXED-slot adapter (``w121_independent_transfer.fixed_slot``): W93 torso frames of the S0 joints give the parent
(Object = rest x Rp, spine_01 = Rp^T Rt) and the legs / left arm are measured *relative to that parent*.

B uses the same adapter computation with only the anatomical inputs replaced by the frozen W146A WHAM S1 state:
  * joints : WHAM pelvis-relative canonical 17 joints (SMPL FK, W93 order)
  * Rp     : WHAM SMPL root rotation in the W98 canonical body convention (NOT the shared trunk-up S0 decoder)
  * Rt     : W98 thorax torso_frames(WHAM joints)[0]
Every dependent local (spine_01, thighs, calves, left upper/lower arm) is recomputed by the unchanged W102/W105
functions against the new parent, so B is not an Object/spine substitution into A.  The driven-channel scope is
identical to A (Object rotation, spine_01, legs, left arm); the right arm, upper spine, neck/head, hands and feet stay
at rest as in A.  Object location is not keyed: WHAM camera-relative translation is NOT used (placement convention of A
preserved: the character rotates in place at the origin).

Modes:
  prepare   reproduce A's channel values from the frozen S0 cache (must equal baseline_state_for_blender.json) and
            build B; write states/provenance under --out
  blender   fresh-process build + independent readback of B, and a fresh read-only readback of the original A
  analyze   rig/rest identity, frame mapping, transfer, Python FK vs Blender, bone lengths, driven scope,
            world-space pelvis/shoulder behaviour, A/W126V preservation
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

W126 = Path("C:/Users/dna10/animcv-w126/runs/S1_replay")
PINS = {
    "s0_cache": "7988bf4da320d4def763c81b9d9210905f70b7854e54d71974482392c2510f51",
    "wham_state": "0ab5338b29e4df5088dfc71702f8015ce8ffe0c7fb02b722e5769f1839f15bd3",
    "baseline_blend": "0803ab2bf31210fbb729bc81b76931729fdc3e12cce27b9507a5b8caf1d12402",
    "baseline_sidecar": "e2aa9fd616c0685d275531802a1057215b5e09deced95d2234c1e1f46b8ddfdf",
    "input_manifest": "2b191a2a21289be7f4fad7bfe88e1e364126bad2279d8af778da02ad2068cea2",
    "rest_json": "1dcdc8268777bd433d1b73d56acef9a3f67b30f16456a80618d76fb6e70f9358",
    "rig_fbx": "c2947ba7f0d088aa47dbf0e04729a991699f24c649acce252b7b902740bb61d7",
}
REST_DIGEST = "8519d243fc823a54b442c8f4487f2655a4c3e1b56f0cf7b07c73bfffb319e10c"
SEGMENT = (79, 318)
OFFSET = 78
REST_JSON = ROOT / "examples/e2e_demo/baserig_blender_rest.json"
RIG_FBX = ROOT / "examples/skinned_mannequin/BaseRig_Skinned.fbx"
STAGE = ROOT / "src/blender/experimental_action_stage.py"
BLENDER = "C:/Program Files/Blender Foundation/Blender 5.1/blender.exe"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def protected_files():
    """W126 original A and the accepted W126V Actions plus their sidecars: must be byte-identical before and after."""
    files = sorted([*(W126 / "baseline").glob("*"), *(W126 / "accepted").glob("*.blend"), W126 / "manifest/input_manifest.json"])
    return {str(p.relative_to(W126)).replace("\\", "/"): sha(p) for p in files if p.is_file()}


def slot(j, Rp, Rt, rc):
    """The W121 ``fixed_slot`` body with the parent supplied explicitly (A: W93 torso frames of j; B: WHAM)."""
    import w105_rig_utility as W5
    from w102_rig_review import arm_export
    j = np.asarray(j, float)
    j = j - j[0]
    pose = W5.rig_measure(j, Rp, Rt, rc)
    if pose is None:
        return None
    arm = arm_export(j[12] - j[11], j[13] - j[11], Rp, Rt, rc)
    fr = {"object_rotation_xyzw": {"FIXED": pose["export"]["object"]}, "extra_bone_locals_xyzw": {"FIXED": dict(pose["export"]["bones"])},
          "modes": {}, "fk_points_armature": {"FIXED": pose["export"]["points"]}, "forward_cam": {"FIXED": pose["export"]["forward"]}}
    if arm is None:
        return None
    fr["modes"]["FIXED"] = arm
    fr["parent"] = {"FIXED": {"Rp": np.asarray(Rp).tolist(), "Rt": np.asarray(Rt).tolist()}}
    return fr


def prepare(args):
    import w116_semantic_pin_base as S
    import w116_semantic_pin_contract as C
    import w121_independent_transfer as W121
    from motion.torso_frame import torso_frames
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    for key, path in (("s0_cache", W126 / "perception/m1s0/observations_predictions.npz"), ("wham_state", args.wham_state),
                      ("rest_json", REST_JSON), ("rig_fbx", RIG_FBX), ("baseline_blend", W126 / "baseline/baseline.blend"),
                      ("input_manifest", W126 / "manifest/input_manifest.json")):
        if sha(path) != PINS[key]:
            raise SystemExit(f"STOP: identity of {key} ({path})")
    rc = W121.rig_ctx()
    if rc["rest"].digest() != REST_DIGEST:
        raise SystemExit("STOP: BaseRig rest snapshot differs from W126")
    z = np.load(W126 / "perception/m1s0/observations_predictions.npz")
    w = np.load(args.wham_state)
    frames = list(range(SEGMENT[0], SEGMENT[1] + 1))
    if not (np.array_equal(w["source_frame"], frames) and np.array_equal(w["action_frame"], np.asarray(frames) - OFFSET)):
        raise SystemExit("STOP: WHAM state does not cover source 79-318 = Action 1-240")
    # A reproduction through the unchanged W121 adapter
    cases_a = []
    for i in frames:
        fr = W121.fixed_slot(z["predictions"][i], rc)
        if fr is None or "FIXED" not in fr["modes"]:
            raise SystemExit(f"STOP: A adapter unsupported at source {i}")
        cases_a.append(fr)
    vals_a = W121.state_values_from_cases(cases_a)
    base = json.loads((W126 / "baseline/baseline_state_for_blender.json").read_text())["states"]["baseline"]
    a_diff = max(float(np.abs(np.asarray(vals_a[c]) - np.asarray(base["values"][c])).max()) for c in base["channels"])
    if base["frames"] != frames or list(base["channels"]) != list(C.REAL_CH) or a_diff != 0.0:
        raise SystemExit(f"STOP: the frozen adapter no longer reproduces A exactly (max diff {a_diff})")
    # B: identical adapter, WHAM parent and joints
    cases_b, parent_check = [], []
    for k, i in enumerate(frames):
        jw = np.asarray(w["joints17_pelvis_relative_m"][k], float)
        Rp, Rt = np.asarray(w["pelvis"][k], float), np.asarray(w["thorax"][k], float)
        if not (w["pelvis_valid"][k] and w["thorax_valid"][k]):
            raise SystemExit(f"STOP: WHAM state invalid at Action {k + 1}")
        Rt_check = torso_frames(jw - jw[0])[0]
        parent_check.append(float(np.abs(Rt_check - Rt).max()))
        fr = slot(jw, Rp, Rt, rc)
        if fr is None:
            raise SystemExit(f"STOP: B rig contract unavailable at Action {k + 1} (frames are never filled)")
        cases_b.append(fr)
    vals_b = W121.state_values_from_cases(cases_b)
    src = {"kind": "W146B_EXPERIMENTAL_WHAM_ACTION_B", "wham_state_sha256": PINS["wham_state"],
           "input_manifest_sha256": PINS["input_manifest"], "segment_source_frames": list(SEGMENT),
           "parent": "WHAM SMPL root (W98 canonical) + W98 thorax of WHAM joints", "rig_identity": "W105 BaseRig_Skinned (W126 rig)",
           "translation": "not keyed (A placement convention preserved)"}
    vB = S.make_state(None, "BaseRig", frames, C.REAL_CH, vals_b, {"kind": "W146B_ISOLATED_CANDIDATE_NOT_A_HISTORICAL_EDIT"}, src)
    C.states_file(out / "action_b_state_for_blender.json", {"action_b": vB}, "w105")
    prov = {"slice": "animcv_w146b_action_b", "status": "EXPERIMENTAL", "role": "isolated WHAM-derived Animation Base B (not an edit of A or W126V)",
            "state_id": vB["state_id"], "segment_source_frames": list(SEGMENT), "frame_rule": "Blender frame = source frame - 79 + 1 = Action frame",
            "scene_fps": 30.0, "wham_state_sha256": PINS["wham_state"]}
    (out / "action_b_provenance.json").write_text(json.dumps(prov, indent=1))
    np.savez(out / "parents.npz", A_Rp=[c["parent"]["FIXED"]["Rp"] for c in cases_a], A_Rt=[c["parent"]["FIXED"]["Rt"] for c in cases_a],
             B_Rp=[c["parent"]["FIXED"]["Rp"] for c in cases_b], B_Rt=[c["parent"]["FIXED"]["Rt"] for c in cases_b])
    rep = {"schema": "animcv_w146b_action_b_prepare_v1", "A_reproduction_max_abs_difference": a_diff, "A_state_id": base["state_id"],
           "B_state_id": vB["state_id"], "channels": list(C.REAL_CH), "frames": len(frames),
           "wham_thorax_recomputed_max_abs_difference": max(parent_check), "protected_before": protected_files(),
           "rest_snapshot_digest": rc["rest"].digest(), "alignment_xyzw": list(map(float, rc["alignment"]))}
    (out / "prepare.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "protected_before"}))


def run_blender(mode, log, **kw):
    argv = [BLENDER, "-b", "-t", "2", "--python-exit-code", "1", "-P", str(STAGE), "--", mode]
    for k, v in kw.items():
        argv += ["--" + k.replace("_", "-"), str(v)]
    r = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    Path(log).write_text(" ".join(argv) + "\n" + r.stdout + "\n" + r.stderr, encoding="utf-8")
    if r.returncode != 0:
        raise SystemExit(f"STOP: Blender {mode} exited {r.returncode}; see {log}")
    return argv


def blender(args):
    out = args.out
    before = protected_files()
    prep = json.loads((out / "prepare.json").read_text())
    if before != prep["protected_before"]:
        raise SystemExit("STOP: protected W126 files changed since prepare")
    b = json.loads((out / "action_b_state_for_blender.json").read_text())["states"]["action_b"]
    execs = []
    execs.append(run_blender("build_blend", out / "action_b_build.log", rig=RIG_FBX, rest=REST_JSON, states=out / "action_b_state_for_blender.json",
                             state_name="action_b", action_name=f"AnimCV_EXP W146B B {b['state_id'][:12]}", out_blend=out / "action_b.blend",
                             provenance=out / "action_b_provenance.json", report=out / "action_b_build.json", fps=30))
    execs.append(run_blender("readback", out / "action_b_readback.log", blend=out / "action_b.blend", report=out / "action_b_readback.json",
                             subframes="0.25,0.5,0.75"))
    execs.append(run_blender("readback", out / "action_a_readback.log", blend=W126 / "baseline/baseline.blend", report=out / "action_a_readback.json",
                             subframes="0.25,0.5,0.75"))
    after = protected_files()
    (out / "blender_execution.json").write_text(json.dumps({"argv": execs, "protected_unchanged": before == after,
                                                            "protected_after": after}, indent=1))
    if before != after:
        raise SystemExit("STOP: a protected W126 file changed during Blender evaluation")
    print("blender OK")


def analyze(args):
    import w116_semantic_pin_base as S
    import w116_semantic_pin_contract as C
    out = args.out
    bb, brb = json.loads((out / "action_b_build.json").read_text()), json.loads((out / "action_b_readback.json").read_text())
    arb = json.loads((out / "action_a_readback.json").read_text())
    a_build = json.loads((W126 / "baseline/baseline_build.json").read_text())
    a_hist_rb = json.loads((W126 / "baseline/baseline_readback.json").read_text())
    st_b = json.loads((out / "action_b_state_for_blender.json").read_text())["states"]["action_b"]
    st_a = json.loads((W126 / "baseline/baseline_state_for_blender.json").read_text())["states"]["baseline"]
    rep = {"schema": "animcv_w146b_action_b_analysis_v1"}
    rep["rig_identity"] = {"B_rest_snapshot_digest": bb["rig"]["rest_snapshot_digest"], "A_rest_snapshot_digest": a_build["rig"]["rest_snapshot_digest"],
                           "same_rest": bb["rest"] == a_build["rest"], "B_rest_rotation_wxyz": bb["rig"]["rest_rotation_wxyz"],
                           "B_scale": bb["rig"]["scale"], "A_scale": a_build["rig"]["scale"], "bones_equal": bb["bones"] == a_build["bones"]}
    rep["blend_identity"] = {"B_build_equals_readback": bb["blend_sha256"] == brb["blend_sha256"] and bb["value_digest"] == brb["value_digest"],
                             "B_readback_equals_in_process": [{k: f[k] for k in ("world", "matrix_world", "stored_wxyz")} for f in brb["frames"]]
                             == [{k: f[k] for k in ("world", "matrix_world", "stored_wxyz")} for f in bb["in_process_frames"]],
                             "A_fresh_readback_equals_historical": [f["world"] for f in arb["frames"]] == [f["world"] for f in a_hist_rb["frames"]],
                             "A_value_digest_equal": arb["value_digest"] == a_hist_rb["value_digest"]}
    rep["frame_mapping"] = {"B_frames": len(brb["frames"]), "scene": bb["scene"], "fcurves": len(bb["fcurve_census"]["fcurves"]),
                            "key_ranges": sorted({(f["first"], f["last"], f["keys"]) for f in bb["fcurve_census"]["fcurves"]}),
                            "interpolation": sorted({i for f in bb["fcurve_census"]["fcurves"] for i in f["interpolation"]}),
                            "non_integer_keys": sum(f["non_integer_key_times"] for f in bb["fcurve_census"]["fcurves"]),
                            "data_paths_equal_A": sorted({f["data_path"] for f in bb["fcurve_census"]["fcurves"]}) == sorted({f["data_path"] for f in a_build["fcurve_census"]["fcurves"]})}
    # Python FK model vs Blender (independent full rest-relative FK)
    rig = C.rig_from(REST_JSON, bb["rig"])
    worst = 0.0
    for i, f in enumerate([fr for fr in brb["frames"] if float(fr.get("subframe", 0.0)) == 0.0][:240]):
        fk = rig.fk(S.frame_vals(st_b, i))
        for bn, hp in f["world"].items():
            for p in ("head", "tail"):
                worst = max(worst, float(np.linalg.norm(rig.world(fk, bn, p) - np.asarray(hp[p]))))
    rep["python_fk_vs_blender_max_m"] = worst
    # bone lengths and world pelvis/shoulder behaviour
    def integer_frames(rb):
        return [f for f in rb["frames"] if float(f.get("subframe", 0.0)) == 0.0]
    fa, fb = integer_frames(arb), integer_frames(brb)
    bones = sorted(fb[0]["world"])
    def blen(f, bn):
        return float(np.linalg.norm(np.asarray(f["world"][bn]["tail"]) - np.asarray(f["world"][bn]["head"])))
    rest_len = {bn: blen(fa[0], bn) for bn in bones}
    rep["bone_length_max_abs_change_m"] = {"A": max(abs(blen(f, bn) - rest_len[bn]) for f in fa for bn in bones),
                                           "B": max(abs(blen(f, bn) - rest_len[bn]) for f in fb for bn in bones)}
    def mw(f):
        return np.asarray(f["matrix_world"], float)[:3, :3]
    def geo(R1, R2):
        c = np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1)
        return float(np.degrees(np.arccos(c)))
    def norm(M):
        u, _, vt = np.linalg.svd(M)
        return u @ vt
    steps = {}
    for name, fr in (("A", fa), ("B", fb)):
        Ro = [norm(mw(f)) for f in fr]
        steps[name] = {"object_step_deg": [geo(Ro[k], Ro[k + 1]) for k in range(len(Ro) - 1)]}
        for bn in ("upperarm_l", "upperarm_r", "thigh_l", "thigh_r", "spine_01"):
            if bn in fr[0]["world"]:
                h = np.asarray([f["world"][bn]["head"] for f in fr])
                steps[name][f"{bn}_head_step_m"] = np.linalg.norm(np.diff(h, axis=0), axis=1).tolist()
    def st(v):
        v = np.asarray(v, float)
        return {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max()), "argmax_action_edge": [int(v.argmax()) + 1, int(v.argmax()) + 2]}
    rep["world_behaviour"] = {n: {k: st(v) for k, v in s.items()} for n, s in steps.items()}
    rep["A_vs_B_object_geodesic_deg"] = st([geo(norm(mw(x)), norm(mw(y))) for x, y in zip(fa, fb)])
    rep["driven_scope"] = {"A_channels": st_a["channels"], "B_channels": st_b["channels"], "equal": st_a["channels"] == st_b["channels"],
                           "object_location_keyed": any("location" in f["data_path"] for f in bb["fcurve_census"]["fcurves"])}
    # legitimate motion preservation: B arm/leg world directions follow WHAM joints (canonical -> armature by rest alignment)
    rep["protected_unchanged"] = json.loads((out / "blender_execution.json").read_text())["protected_unchanged"]
    np.savez(out / "world_series.npz", **{f"{n}_{k}": np.asarray(v) for n, s in steps.items() for k, v in s.items()},
             A_object=np.asarray([norm(mw(f)) for f in fa]), B_object=np.asarray([norm(mw(f)) for f in fb]),
             A_heads=np.asarray([[fa[i]["world"][bn]["head"] for bn in bones] for i in range(len(fa))]),
             B_heads=np.asarray([[fb[i]["world"][bn]["head"] for bn in bones] for i in range(len(fb))]), bones=np.asarray(bones))
    (out / "analysis.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("world_behaviour",)}, default=float)[:3000])
    print(json.dumps(rep["world_behaviour"], default=float)[:3000])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "blender", "analyze"))
    parser.add_argument("--wham-state", type=Path, default=ROOT / "result/w146b/inputs/track-0.npz")
    parser.add_argument("--out", type=Path, default=ROOT / "result/w146b/action_b")
    args = parser.parse_args()
    {"prepare": prepare, "blender": blender, "analyze": analyze}[args.mode](args)


if __name__ == "__main__":
    main()
