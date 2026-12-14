"""W149 Phase 4-5: controlled actual-rig A/B/C on S1 (local; Blender 5.1).

A  = W126 original S0-derived Animation Base (baseline.blend; read-only)
B  = W146B WHAM joint-derived Animation Base (action_b.blend; read-only)
C  = W149 rotation-aware transfer of WHAM's native SMPL rotations, MATCHED scope (same channels as A and B)
C_full = supplementary full-body demonstration (19 driven bones), reported separately, never used for B vs C

Source frames 79-318 = Action frames 1-240 at 30 fps.  New files are written under result/w149/s1 (refusing to
overwrite).  Protected historical files are hashed before and after every Blender call.

Modes: prepare | blender | analyze | render | compose
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import w149_state as HS  # noqa: E402
import w149_transfer as TR  # noqa: E402

OUT = ROOT / "result/w149/s1"
REND = ROOT / "result/w149/render"
W126 = Path("C:/Users/dna10/animcv-w126/runs/S1_replay")
W146B = ROOT / "result/w146b"
RIG_FBX = ROOT / "examples/skinned_mannequin/BaseRig_Skinned.fbx"
STAGE = ROOT / "src/blender/experimental_action_stage.py"
BLENDER = "C:/Program Files/Blender Foundation/Blender 5.1/blender.exe"
DECL = ROOT / "examples/experimental_body_frame/w149_declaration.json"
SEGMENT, OFFSET = (79, 318), 78
W144_EVENTS = {"170->171": (170, 171), "176->177": (176, 177), "22->23": (22, 23), "26->27": (26, 27)}
LIMBS = ["thigh_l", "calf_l", "thigh_r", "calf_r", "upperarm_l", "lowerarm_l"]
DRIVEN = ["spine_01"] + LIMBS


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def protected():
    d = json.loads(DECL.read_text())["protected_unchanged_sha256"]
    paths = {"W126 baseline.blend (A)": W126 / "baseline/baseline.blend", "W126 input_manifest.json": W126 / "manifest/input_manifest.json",
             "W126 S0 cache": W126 / "perception/m1s0/observations_predictions.npz",
             "W146B action_b.blend (B)": W146B / "action_b/action_b.blend",
             "W146B action_b_state_for_blender.json": W146B / "action_b/action_b_state_for_blender.json",
             "W146B action_a_readback.json": W146B / "action_b/action_a_readback.json",
             "W146B action_b_readback.json": W146B / "action_b/action_b_readback.json",
             "W146B WHAM state track-0.npz": W146B / "inputs/track-0.npz"}
    now = {k: sha(p) for k, p in paths.items()}
    extra = {str(p.relative_to(W126)).replace("\\", "/"): sha(p) for p in sorted([*(W126 / "baseline").glob("*"), *(W126 / "accepted").glob("*.blend")]) if p.is_file()}
    return {"declared_equal": now == d, "declared": now, "w126_all": extra}


def load_state():
    rep = json.loads((OUT / "s1_adapter_report.json").read_text())
    meta, arr = HS.load(OUT / "s1_state")
    if meta["arrays_sha256"] != rep["state_arrays_sha256"]:
        raise SystemExit("STOP: S1 state identity")
    if not (np.array_equal(arr["source_frame"], np.arange(SEGMENT[0], SEGMENT[1] + 1))):
        raise SystemExit("STOP: S1 state does not cover source 79-318")
    return meta, arr


def hist_state(path, name):
    return json.loads(Path(path).read_text())["states"][name]


# ------------------------------------------------------------------------------------------------------ prepare ---
def cmd_prepare(a):
    import w116_semantic_pin_base as S
    import w116_semantic_pin_contract as C
    meta, arr = load_state()
    rig = TR.load_rig()
    al, A = TR.rig_alignment()
    prep_b = json.loads((W146B / "action_b/prepare.json").read_text())
    rep = {"schema": "animcv_w149_s1_prepare_v1", "protected_before": protected(),
           "alignment_xyzw": al.tolist(), "alignment_equals_W146B": bool(np.allclose(al, prep_b["alignment_xyzw"], atol=1e-12)),
           "rest_json_sha256": sha(TR.REST_JSON), "state_arrays_sha256": meta["arrays_sha256"]}
    if not rep["protected_before"]["declared_equal"] or not rep["alignment_equals_W146B"]:
        raise SystemExit("STOP: protected identity or rig alignment differs")
    if list(TR.MATCHED_CHANNELS) != list(C.REAL_CH):
        raise SystemExit("STOP: matched channel scope differs from A/B")
    frames = list(range(SEGMENT[0], SEGMENT[1] + 1))
    states = {}
    for name, mapping in (("action_c", TR.MATCHED), ("action_c_full", TR.FULL)):
        vals, diag = TR.transfer(arr, rig, A, mapping)
        chans = ["__object__"] + list(mapping)
        src = {"kind": "W149_ROTATION_AWARE_" + ("MATCHED" if name == "action_c" else "FULL_SUPPLEMENTARY"),
               "state_arrays_sha256": meta["arrays_sha256"], "segment_source_frames": list(SEGMENT),
               "transfer": "scripts/w149_transfer.py transfer (native SMPL rotations; two-vector rest correspondence)",
               "translation": "not keyed (nominal WHAM camera translation is not verified world motion)"}
        st = S.make_state(None, "BaseRig", frames, chans, {c: np.asarray(vals[c]) for c in chans},
                          {"kind": "W149_ISOLATED_CANDIDATE_NOT_A_HISTORICAL_EDIT"}, src)
        states[name] = st
        C.states_file(OUT / f"{name}_state_for_blender.json", {name: st}, "w105")
        prov = {"slice": f"animcv_w149_{name}", "status": "EXPERIMENTAL", "state_id": st["state_id"], "segment_source_frames": list(SEGMENT),
                "frame_rule": "Blender frame = source frame - 79 + 1 = Action frame", "scene_fps": 30.0,
                "state_arrays_sha256": meta["arrays_sha256"]}
        (OUT / f"{name}_provenance.json").write_text(json.dumps(prov, indent=1))
        np.savez(OUT / f"{name}_diag.npz", **{f"W_{b}": diag["W"][b] for b in mapping}, **{f"basis_{b}": diag["basis"][b] for b in mapping},
                 **{f"D_{b}": diag["D"][b] for b in mapping})
        rep[name] = {"state_id": st["state_id"], "channels": chans}
    (OUT / "prepare.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "protected_before"}, indent=1))


def run_blender(mode, log, **kw):
    argv = [BLENDER, "-b", "-t", "2", "--python-exit-code", "1", "-P", str(STAGE), "--", mode]
    for k, v in kw.items():
        argv += ["--" + k.replace("_", "-"), str(v)]
    r = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    Path(log).write_text(" ".join(argv) + "\n" + r.stdout[-20000:] + "\n" + r.stderr[-20000:], encoding="utf-8")
    if r.returncode != 0:
        raise SystemExit(f"STOP: Blender {mode} exited {r.returncode}; see {log}")
    return argv


def cmd_blender(a):
    prep = json.loads((OUT / "prepare.json").read_text())
    before = protected()
    if before != prep["protected_before"]:
        raise SystemExit("STOP: protected files changed since prepare")
    execs = []
    for name in ("action_c", "action_c_full"):
        sid = prep[name]["state_id"]
        execs.append(run_blender("build_blend", OUT / f"{name}_build.log", rig=RIG_FBX, rest=TR.REST_JSON,
                                 states=OUT / f"{name}_state_for_blender.json", state_name=name,
                                 action_name=f"AnimCV_EXP W149 {'C' if name == 'action_c' else 'C_full'} {sid[:12]}",
                                 out_blend=OUT / f"{name}.blend", provenance=OUT / f"{name}_provenance.json",
                                 report=OUT / f"{name}_build.json", fps=30))
        execs.append(run_blender("readback", OUT / f"{name}_readback.log", blend=OUT / f"{name}.blend",
                                 report=OUT / f"{name}_readback.json", subframes="0.25,0.5,0.75"))
    # fresh read-only readbacks of the historical A and B (preservation)
    execs.append(run_blender("readback", OUT / "action_b_fresh_readback.log", blend=W146B / "action_b/action_b.blend",
                             report=OUT / "action_b_fresh_readback.json", subframes="0.25,0.5,0.75"))
    execs.append(run_blender("readback", OUT / "action_a_fresh_readback.log", blend=W126 / "baseline/baseline.blend",
                             report=OUT / "action_a_fresh_readback.json", subframes="0.25,0.5,0.75"))
    after = protected()
    (OUT / "blender_execution.json").write_text(json.dumps({"argv": execs, "protected_unchanged": before == after,
                                                            "protected_after": after}, indent=1))
    if before != after:
        raise SystemExit("STOP: a protected file changed during Blender evaluation")
    print("blender OK")


# ------------------------------------------------------------------------------------------------------ analyze ---
def ints(rb):
    return [f for f in rb["frames"] if float(f.get("subframe", 0.0)) == 0.0]


def mw(f):
    return np.asarray(f["matrix_world"], float)


def ortho(M):
    u, _, vt = np.linalg.svd(M[:3, :3])
    return u @ vt


def stats(v):
    v = np.asarray(v, float)
    return {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max())}


def basis_from_state(st, chans):
    return {c: TR.xyzw_to_matrix(np.asarray(st["values"][c], float)) for c in chans if c != "__object__"}


def corr(x, y):
    x, y = x - x.mean(0), y - y.mean(0)
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))


def cmd_analyze(a):
    import w116_semantic_pin_base as S
    import w116_semantic_pin_contract as C
    meta, arr = load_state()
    rig = TR.load_rig()
    _, A = TR.rig_alignment()
    rep = {"schema": "animcv_w149_s1_analysis_v1"}
    st = {"A": hist_state(W126 / "baseline/baseline_state_for_blender.json", "baseline"),
          "B": hist_state(W146B / "action_b/action_b_state_for_blender.json", "action_b"),
          "C": hist_state(OUT / "action_c_state_for_blender.json", "action_c"),
          "C_full": hist_state(OUT / "action_c_full_state_for_blender.json", "action_c_full")}
    rb = {"A": json.loads((OUT / "action_a_fresh_readback.json").read_text()), "B": json.loads((OUT / "action_b_fresh_readback.json").read_text()),
          "C": json.loads((OUT / "action_c_readback.json").read_text()), "C_full": json.loads((OUT / "action_c_full_readback.json").read_text())}
    bld = {n: json.loads((OUT / f"action_{k}_build.json").read_text()) for n, k in (("C", "c"), ("C_full", "c_full"))}
    hist_b = json.loads((W146B / "action_b/action_b_readback.json").read_text())
    hist_a = json.loads((W146B / "action_b/action_a_readback.json").read_text())
    T = 240
    # ---------------- Level 1: numerical contracts --------------------------------------------------------------
    L1 = {}
    for n, mapping in (("C", TR.MATCHED), ("C_full", TR.FULL)):
        z = np.load(OUT / f"action_{'c' if n == 'C' else 'c_full'}_diag.npz")
        basis = basis_from_state(st[n], st[n]["channels"])
        P, H, Tl = TR.armature_fk(rig, basis)
        fk_w = max(float(np.abs(P[b] - z[f"W_{b}"]).max()) for b in mapping)
        # Blender readback vs Python armature FK (object matrix_world applied)
        fr = ints(rb[n])
        worst, worst_dir = 0.0, 0.0
        for i, f in enumerate(fr):
            M = mw(f)
            for b, hp in f["world"].items():
                if b not in H:
                    continue
                hw = M[:3, :3] @ H[b][i] + M[:3, 3]
                tw = M[:3, :3] @ Tl[b][i] + M[:3, 3]
                worst = max(worst, float(np.linalg.norm(hw - hp["head"])), float(np.linalg.norm(tw - hp["tail"])))
        # independent W116 Rig FK vs Blender
        rig16 = C.rig_from(TR.REST_JSON, bld[n]["rig"])
        w16 = 0.0
        for i, f in enumerate(fr):
            fk = rig16.fk(S.frame_vals(st[n], i))
            for b, hp in f["world"].items():
                for p in ("head", "tail"):
                    w16 = max(w16, float(np.linalg.norm(rig16.world(fk, b, p) - np.asarray(hp[p]))))
        stored = max(float(np.abs(np.asarray([f["stored_wxyz"][c] for f in fr]) - np.asarray(st[n]["values"][c])[:, [3, 0, 1, 2]]).max())
                     for c in st[n]["channels"] if c != "__object__")
        rest_len = {b: float(np.linalg.norm(np.asarray(fr[0]["world"][b]["tail"]) - np.asarray(fr[0]["world"][b]["head"]))) for b in fr[0]["world"]}
        blen = max(abs(float(np.linalg.norm(np.asarray(f["world"][b]["tail"]) - np.asarray(f["world"][b]["head"]))) - rest_len[b])
                   for f in fr for b in f["world"])
        L1[n] = {"python_fk_reproduces_desired_W_max_abs": fk_w, "blender_vs_python_armature_fk_max_m": worst,
                 "blender_vs_w116_rig_fk_max_m": w16, "stored_quaternion_vs_state_max_abs_(sign_free)": stored,
                 "bone_length_max_abs_change_m": blen,
                 "build_equals_readback": bld[n]["blend_sha256"] == rb[n]["blend_sha256"] and bld[n]["value_digest"] == rb[n]["value_digest"],
                 "frames": len(fr), "scene": rb[n]["scene"], "fcurves": rb[n]["fcurve_census"]["n_fcurves"],
                 "interpolation": rb[n]["fcurve_census"]["interpolation_census_curves"],
                 "key_range": [rb[n]["fcurve_census"]["key_frame_min"], rb[n]["fcurve_census"]["key_frame_max"]],
                 "non_integer_keys": sum(c["non_integer_key_times"] for c in rb[n]["fcurve_census"]["fcurves"]),
                 "object_location_keyed": any("location" in c["data_path"] for c in rb[n]["fcurve_census"]["fcurves"]),
                 "actions_in_file": rb[n]["actions_in_file"], "ownership": rb[n]["ownership"]}
    paths = {n: sorted({c["data_path"] for c in rb[n]["fcurve_census"]["fcurves"]}) for n in ("A", "B", "C")}
    L1["C_data_paths_equal_B"] = paths["C"] == paths["B"]
    L1["C_data_paths_equal_A"] = paths["C"] == paths["A"]
    L1["frame_mapping"] = {"action_frames": [1, 240], "source_frames": list(SEGMENT), "rule": "source = Action + 78",
                           "state_frames_equal": st["C"]["frames"] == list(range(SEGMENT[0], SEGMENT[1] + 1))}
    L1["historical_preservation"] = {
        "B_fresh_readback_equals_W146B": [f["world"] for f in rb["B"]["frames"]] == [f["world"] for f in hist_b["frames"]]
        and rb["B"]["value_digest"] == hist_b["value_digest"],
        "A_fresh_readback_equals_W146B_A_readback": [f["world"] for f in rb["A"]["frames"]] == [f["world"] for f in hist_a["frames"]]
        and rb["A"]["value_digest"] == hist_a["value_digest"],
        "protected": json.loads((OUT / "blender_execution.json").read_text())["protected_unchanged"]}
    rep["level1"] = L1
    # ---------------- Level 2 (S1 source fidelity: C vs WHAM native) --------------------------------------------
    Q = TR.native_pelvis_relative(arr, A)
    G0 = arr["global_rotation_cv"][:, 0]
    J = arr["joints24_camera_cv_m"]
    M = A @ HS.SMPL_BODY.T
    fid = {}
    for n, mapping in (("C", TR.MATCHED), ("C_full", TR.FULL)):
        P, _, _ = TR.armature_fk(rig, basis_from_state(st[n], st[n]["channels"]))
        per = {}
        for b, (k, child) in mapping.items():
            if child is None:
                continue
            d = np.einsum("ij,tkj,tk->ti", M, G0, J[:, child] - J[:, k])  # pelvis-relative WHAM segment, armature axes
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            per[b] = float(np.degrees(np.arccos(np.clip(np.einsum("ti,ti->t", P[b][:, :, 1], d), -1, 1))).max())
        # reversibility: recover native Q_k from the KEYED channels (Blender-stored values) and the declared D
        z = np.load(OUT / f"action_{'c' if n == 'C' else 'c_full'}_diag.npz")
        fr = ints(rb[n])
        stored_basis = {c: TR.xyzw_to_matrix(np.asarray([np.asarray(f["stored_wxyz"][c])[[1, 2, 3, 0]] for f in fr]))
                        for c in st[n]["channels"] if c != "__object__"}
        Pst, _, _ = TR.armature_fk(rig, stored_basis)
        rec = max(float(HS.geodesic_deg(Pst[b] @ np.swapaxes(rig["bones"][b]["R"], -1, -2) @ np.swapaxes(z[f"D_{b}"], -1, -2), Q[:, k]).max())
                  for b, (k, _) in mapping.items())
        fid[n] = {"bone_direction_vs_wham_segment_max_deg": per, "max_deg": max(per.values()),
                  "native_rotation_recovered_from_blender_keys_max_deg": rec}
    obj_c = np.asarray(st["C"]["values"]["__object__"])
    obj_b = np.asarray(st["B"]["values"]["__object__"])
    fid["object_C_equals_B_min_abs_dot"] = float(np.abs(np.einsum("ti,ti->t", obj_c, obj_b)).min())
    obj_geo = [HS.geodesic_deg(ortho(mw(x)), ortho(mw(y))) for x, y in zip(ints(rb["B"]), ints(rb["C"]))]
    fid["object_C_vs_B_blender_geodesic_max_deg"] = float(np.max(obj_geo))
    rep["level2_source_fidelity"] = fid
    # ---------------- Level 3: A/B/C behaviour -------------------------------------------------------------------
    P = {n: TR.armature_fk(rig, basis_from_state(st[n], TR.MATCHED_CHANNELS))[0] for n in ("A", "B", "C")}
    L3 = {"B_vs_C": {}, "A_vs_C": {}}
    for ref in ("B", "A"):
        for b in DRIVEN:
            d, tw, full = TR.swing_twist(P[ref][b], P["C"][b])
            L3[f"{ref}_vs_C"][b] = {"direction": stats(d), "twist_signed_median": float(np.median(tw)), "twist_abs": stats(np.abs(tw)),
                                    "full": stats(full), "articulation_correlation": corr(P[ref][b][:, :, 1], P["C"][b][:, :, 1])}
    L3["B_vs_C_articulation_correlation_median"] = float(np.median([L3["B_vs_C"][b]["articulation_correlation"] for b in DRIVEN]))
    steps = {}
    for n in ("A", "B", "C"):
        bas = basis_from_state(st[n], TR.MATCHED_CHANNELS)
        loc = {c: HS.geodesic_deg(bas[c][:-1], bas[c][1:]) for c in bas}
        obj = TR.xyzw_to_matrix(np.asarray(st[n]["values"]["__object__"]))
        loc["__object__"] = HS.geodesic_deg(obj[:-1], obj[1:])
        steps[n] = {"local_steps_over_30deg": {c: int((v > 30).sum()) for c, v in loc.items()},
                    "local_steps_over_30deg_total": int(sum((v > 30).sum() for v in loc.values())),
                    "max_local_step_deg": {c: float(v.max()) for c, v in loc.items()}}
        fr = ints(rb[n])
        sh = np.asarray([f["world"]["upperarm_l"]["head"] for f in fr])
        hs = np.linalg.norm(np.diff(sh, axis=0), axis=1)
        wr = np.asarray([f["world"]["hand_l"]["head"] for f in fr])
        ws = np.linalg.norm(np.diff(wr, axis=0), axis=1)
        steps[n]["left_shoulder_head_step_m"] = stats(hs)
        steps[n]["left_wrist_step_m"] = stats(ws)
        steps[n]["W144_events"] = {e: {"left_shoulder_step_m": float(hs[lo - 1]), "left_wrist_step_m": float(ws[lo - 1])}
                                   for e, (lo, hi) in W144_EVENTS.items()}
    L3["steps"] = steps
    L3["twist_series"] = "result/w149/s1/abc_series.npz (private)"
    np.savez(OUT / "abc_series.npz", **{f"{n}_{b}": P[n][b] for n in P for b in DRIVEN})
    rep["level3_actual_rig"] = L3
    # ---------------- supplementary full-body (separate) --------------------------------------------------------
    rep["supplementary_C_full"] = {"driven_bones": list(TR.FULL), "unsupported": TR.UNSUPPORTED, "level1": L1["C_full"],
                                   "source_fidelity": fid["C_full"]}
    after = protected()
    rep["protected_after_analysis"] = after["declared_equal"]
    (OUT / "analysis.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float)[:9000])


# ------------------------------------------------------------------------------------------------------ render ---
def cmd_render(a):
    REND.mkdir(parents=True, exist_ok=True)
    jobs = REND / "jobs.json"
    shutil.copyfile(W146B / "render/jobs.json", jobs)   # identical views/size/frames to the historical A and B renders
    before = protected()
    argv = []
    for name, blend in (("C", OUT / "action_c.blend"), ("C_full", OUT / "action_c_full.blend")):
        cmd = [BLENDER, "-b", "-t", "4", "--python-exit-code", "1", "-P", str(STAGE), "--", "render", "--blend", str(blend),
               "--jobs", str(jobs), "--out-dir", str(REND / name)]
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        (REND / f"render_{name}.log").write_text(" ".join(cmd) + "\n" + r.stdout[-5000:] + "\n" + r.stderr[-5000:], encoding="utf-8")
        if r.returncode != 0:
            raise SystemExit(f"STOP: render {name} failed")
        argv.append(cmd)
    after = protected()
    (REND / "render_execution.json").write_text(json.dumps({"argv": argv, "protected_unchanged": before == after,
                                                            "A_B_renders_reused_from": "result/w146b/render/{A,B} (same jobs.json)"}, indent=1))
    if before != after:
        raise SystemExit("STOP: protected file changed during rendering")


def cmd_compose(a):
    import cv2
    import w146b_animation_evidence as EV
    frames = EV.source_frames()
    if len(frames) != 1631:
        raise SystemExit("STOP: source frame count")
    dirs = {"A": W146B / "render/A", "B": W146B / "render/B", "C": REND / "C", "C_full": REND / "C_full"}
    tags = {"A": ("A W126 S0", (120, 200, 255)), "B": ("B W146B WHAM joints", (140, 255, 140)),
            "C": ("C W149 native rotations", (255, 200, 120)), "C_full": ("C_full supplementary", (200, 160, 255))}
    H = EV.SIZE

    def tile(act):
        src = frames[act + OFFSET]
        s = cv2.resize(src, (int(round(src.shape[1] * H / src.shape[0])), H), interpolation=cv2.INTER_AREA)
        EV.label(s, f"source {act + OFFSET} / Action {act}")
        top, bot = [s], [EV.label(np.zeros_like(s), "matched scope: A / B / C   |   bottom: side views + C_full")]
        for n in ("A", "B", "C"):
            top.append(EV.label(cv2.imread(str(dirs[n] / f"front_f{act:04d}.png")), f"{tags[n][0]} - front", tags[n][1]))
            bot.append(EV.label(cv2.imread(str(dirs[n] / f"side_f{act:04d}.png")), f"{tags[n][0]} - side", tags[n][1]))
        top.append(EV.label(cv2.imread(str(dirs["C_full"] / f"front_f{act:04d}.png")), f"{tags['C_full'][0]} - front", tags["C_full"][1]))
        bot.append(EV.label(cv2.imread(str(dirs["C_full"] / f"side_f{act:04d}.png")), f"{tags['C_full'][0]} - side", tags["C_full"][1]))
        return np.concatenate([np.concatenate(top, 1), np.concatenate(bot, 1)], 0)

    first = tile(1)
    scale = 0.6
    size = (int(first.shape[1] * scale) // 2 * 2, int(first.shape[0] * scale) // 2 * 2)
    video = REND / "w149_s1_source_A_B_C_30fps.mp4"
    wr = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, size)
    for act in range(1, 241):
        wr.write(cv2.resize(tile(act), size, interpolation=cv2.INTER_AREA))
    wr.release()
    sheets = []
    for title, (lo, hi) in [(f"W144 {k}", v) for k, v in W144_EVENTS.items()] + [(f"window {lo}-{hi}", (lo, hi)) for lo, hi in EV.WINDOWS]:
        acts = sorted({max(1, lo - 1), lo, hi, min(240, hi + 1)} | ({(lo + hi) // 2} if hi - lo > 2 else set()))
        sheet = np.concatenate([tile(x)[:H] for x in acts], 0)  # front row only per Action
        sheet = cv2.resize(sheet, (int(sheet.shape[1] * 0.5), int(sheet.shape[0] * 0.5)), interpolation=cv2.INTER_AREA)
        name = REND / ("sheet_" + title.replace(" ", "_").replace("->", "to") + ".jpg")
        cv2.imwrite(str(name), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        sheets.append({"title": title, "actions": acts, "file": name.name})
    plot_twist(REND / "twist_B_vs_C.png")
    (REND / "animation_evidence.json").write_text(json.dumps({"schema": "animcv_w149_animation_evidence_v1", "video": video.name,
                                                              "frames": 240, "fps": 30.0, "size": list(size), "sheets": sheets,
                                                              "note": "diagnostic orthographic Blender views (same jobs as W146B); not source-camera reprojections"}, indent=1))
    print(video, len(sheets))


def plot_twist(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = np.load(OUT / "abc_series.npz")
    x = np.arange(1, 241)
    fig, ax = plt.subplots(len(DRIVEN), 2, figsize=(15, 2.0 * len(DRIVEN)), sharex=True)
    for i, b in enumerate(DRIVEN):
        for ref, c in (("B", "#1f77b4"), ("A", "#d62728")):
            d, tw, _ = TR.swing_twist(z[f"{ref}_{b}"], z[f"C_{b}"])
            ax[i, 0].plot(x, d, color=c, lw=1, label=f"{ref} vs C")
            ax[i, 1].plot(x, tw, color=c, lw=1, label=f"{ref} vs C")
        ax[i, 0].set_ylabel(b, fontsize=8)
        for j in (0, 1):
            ax[i, j].grid(alpha=0.3)
            for lo, hi in ((170, 171), (176, 177)):
                ax[i, j].axvspan(lo - 0.5, hi + 0.5, color="#999999", alpha=0.3)
    ax[0, 0].set_title("bone-axis direction difference (deg)")
    ax[0, 1].set_title("signed twist about the bone axis (deg)")
    ax[0, 1].legend(loc="upper right", fontsize=7)
    ax[-1, 0].set_xlabel("Action frame")
    ax[-1, 1].set_xlabel("Action frame")
    fig.suptitle("W149 S1: armature-space pelvis-relative bone rotation differences vs C (no S1 anatomical reference)")
    fig.tight_layout()
    fig.savefig(path, dpi=100)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "blender", "analyze", "render", "compose"))
    a = p.parse_args()
    {"prepare": cmd_prepare, "blender": cmd_blender, "analyze": cmd_analyze, "render": cmd_render, "compose": cmd_compose}[a.mode](a)


if __name__ == "__main__":
    main()
