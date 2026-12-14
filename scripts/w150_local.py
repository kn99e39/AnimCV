"""W150 local instruments (CPU numpy + local Blender 5.1).

  replay    Group A: the frozen W149 S1 state (W146A/B WHAM) through the consolidated src/hmr_native path; channel values
            vs W149 C / C_full; consolidated Actions built and read back; world positions vs the W149 readbacks
  control   Phase 3: rest_projection none vs polar on identical S1 motion and rig geometry (+ polar Blender Actions)
  analyze-actions  audit the Blender Actions built by `python -m hmr_native animate` (Group B clips, fresh clip)
  edit      Phase 7 editability: bounded keyframe edit on a DISPOSABLE copy, then restoration (Blender)
  render    diagnostic renders (front / side / oblique) of selected Actions and frames
  compose   private review tiles (source | native vs reference skeleton | rig views) for user_eval
  attribution  reconstruction vs transfer attribution on Blender-read-back composite chains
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
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from hmr_native import action as AC  # noqa: E402
from hmr_native import state as S  # noqa: E402
from hmr_native import transfer as TR  # noqa: E402
from hmr_native.profiles import SCOPES  # noqa: E402
from hmr_native.rotation import geodesic_deg, orthonormal_error, polar_so3, vector_angle_deg, xyzw_to_matrix  # noqa: E402
from hmr_native.skeleton import SMPL24  # noqa: E402

DECL = ROOT / "examples/experimental_body_frame/w150_declaration.json"
W149 = ROOT / "result/w149/s1"
OUT = ROOT / "result/w150"
W126 = Path("C:/Users/dna10/animcv-w126/runs/S1_replay")
BLENDER = AC.DEFAULT_BLENDER


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def protected():
    d = json.loads(DECL.read_text())["protected_unchanged_sha256"]
    paths = {"W126 baseline.blend (A)": W126 / "baseline/baseline.blend", "W126 input_manifest.json": W126 / "manifest/input_manifest.json",
             "W126 S0 cache": W126 / "perception/m1s0/observations_predictions.npz", "W146B action_b.blend (B)": ROOT / "result/w146b/action_b/action_b.blend",
             "W146B WHAM state track-0.npz": ROOT / "result/w146b/inputs/track-0.npz", "BaseRig rest json": TR.BASERIG_REST_JSON,
             "BaseRig fbx": TR.BASERIG_FBX, "W149 C blend": W149 / "action_c.blend", "W149 C_full blend": W149 / "action_c_full.blend",
             "W149 S1 state npz": W149 / "s1_state.npz"}
    now = {k: sha(p) for k, p in paths.items()}
    w126 = {str(p.relative_to(W126)).replace("\\", "/"): sha(p) for p in sorted([*(W126 / "baseline").glob("*"), *(W126 / "accepted").glob("*.blend")]) if p.is_file()}
    return {"declared_equal": now == d, "mismatch": [k for k in d if now.get(k) != d[k]], "w126_all": w126}


def w149_state_as_common():
    """Historical W149 experimental state -> common Human Motion State (no recomputation; same arrays)."""
    meta, = [json.loads((W149 / "s1_state.json").read_text())]
    if sha(W149 / "s1_state.npz") != meta["arrays_sha256"]:
        raise SystemExit("STOP: W149 S1 state identity")
    z = np.load(W149 / "s1_state.npz")
    fs = {"source_frame": S.field_status(True, "IDENTITY", "source video SHA-256 + frame"),
          "root_orientation": S.field_status(True, "INFERRED_BY_MODEL", frame="camera_cv"),
          "local_rotation": S.field_status(True, "INFERRED_BY_MODEL"), "global_rotation": S.field_status(True, "DERIVED"),
          "joints": S.field_status(True, "DERIVED", "native SMPL FK"), "rest_offsets": S.field_status(True, "DERIVED"),
          "translation": S.field_status(True, "NOMINAL", "NOT world root motion", frame="camera_cv")}
    st = S.build(skeleton=SMPL24, source=meta["source"], subject=meta["subject"], fps=meta["fps"], frames=z["source_frame"],
                 root=z["root_orientation_cv"], local=z["local_rotation"], joints=z["joints24_camera_cv_m"], rest_offsets=z["rest_offsets_m"],
                 translation=z["nominal_camera_translation_cv_m"], coordinates={"root": "WHAM camera OpenCV", "joints": "WHAM camera OpenCV"},
                 field_status_=fs, provenance={"backend": "wham", "replay_of": "W149 S1 state", "w149_arrays_sha256": meta["arrays_sha256"]})
    st.meta["arrays_sha256"] = "in-memory replay of " + meta["arrays_sha256"]
    return st, z


def hist_values(name):
    return json.loads((W149 / f"{name}_state_for_blender.json").read_text())["states"][name]


def ints(rb):
    return [f for f in rb["frames"] if float(f.get("subframe", 0.0)) == 0.0]


# ------------------------------------------------------------------------------------------------- Group A ---
def cmd_replay(a):
    out = OUT / "groupA"
    out.mkdir(parents=True, exist_ok=False)
    before = protected()
    if not before["declared_equal"]:
        raise SystemExit(f"STOP: protected mismatch {before['mismatch']}")
    st, z = w149_state_as_common()
    st.validate()
    rig = TR.load_rig(TR.BASERIG_REST_JSON, "none")
    al, A = TR.rig_alignment()
    rep = {"schema": "animcv_w150_groupA_replay_v1", "state_validate": True, "native_fk_max_m": st.meta["numerical_validity"]["native_fk_reproduces_joints_max_m"]}
    for scope, hist in (("matched", "action_c"), ("full", "action_c_full")):
        prof = SCOPES[scope]
        res = TR.transfer(st, rig, A, prof)
        h = hist_values(hist)
        diff = max(float(np.abs(np.asarray(res.values[c]) - np.asarray(h["values"][c])).max()) for c in h["channels"])
        anim = AC.animation_state(st.arrays["source_frame"], prof.channels, res.values, "BaseRig",
                                  {"kind": "W150_GROUP_A_REPLAY", "profile": prof.profile_id}, {"kind": "W150_REPLAY_NOT_A_HISTORICAL_EDIT"})
        built = AC.build_action(out, f"replay_{scope}", anim, {"slice": "w150_groupA", "profile": prof.profile_id}, TR.BASERIG_FBX, TR.BASERIG_REST_JSON, BLENDER)
        rb_new = json.loads((out / f"replay_{scope}_readback.json").read_text())
        rb_old = json.loads((W149 / f"{hist}_readback.json").read_text())
        fn, fo = ints(rb_new), ints(rb_old)
        wdiff = max(float(np.linalg.norm(np.asarray(x["world"][b][p]) - np.asarray(y["world"][b][p]))) for x, y in zip(fn, fo) for b in x["world"] for p in ("head", "tail"))
        paths_new = sorted({c["data_path"] for c in rb_new["fcurve_census"]["fcurves"]})
        paths_old = sorted({c["data_path"] for c in rb_old["fcurve_census"]["fcurves"]})
        rep[scope] = {"channels_equal": prof.channels == h["channels"], "frames_equal": anim["frames"] == h["frames"],
                      "value_max_abs_diff_vs_W149": diff, "blender_world_max_diff_vs_W149_m": wdiff,
                      "value_digest_equal_W149": rb_new["value_digest"] == rb_old["value_digest"], "data_paths_equal": paths_new == paths_old,
                      "ownership": rb_new["ownership"], "frames": len(fn), "blender_vs_python_fk_m": AC.blender_vs_python(out / f"replay_{scope}_readback.json", rig, res.values),
                      "state_id": anim["state_id"], "W149_state_id": h["state_id"]}
    rep["protected_unchanged"] = protected() == before
    (out / "groupA.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float)[:4000])


# ------------------------------------------------------------------------------------------------- Phase 3 ---
def depth(rig, b):
    d = 0
    while rig.bones[b]["parent"] is not None:
        b = rig.bones[b]["parent"]
        d += 1
    return d


def cmd_control(a):
    out = OUT / "control"
    out.mkdir(parents=True, exist_ok=False)
    before = protected()
    st, _ = w149_state_as_common()
    al, A = TR.rig_alignment()
    rigs = {p: TR.load_rig(TR.BASERIG_REST_JSON, p) for p in ("none", "polar")}
    rep = {"schema": "animcv_w150_numerical_control_v1", "tolerance": 1e-6, "rest": {}}
    rest_change = {b: float(geodesic_deg(rigs["none"].bones[b]["R"], rigs["polar"].bones[b]["R"])) for b in rigs["none"].bones}
    rep["rest"] = {"orthonormality_error_none": max(orthonormal_error(b["R"])[0] for b in rigs["none"].bones.values()),
                   "orthonormality_error_polar": max(orthonormal_error(b["R"])[0] for b in rigs["polar"].bones.values()),
                   "max_rest_frame_change_deg": max(rest_change.values()), "column_y_change_deg_max":
                   max(float(vector_angle_deg(rigs["none"].bones[b]["R"][:, 1], rigs["polar"].bones[b]["R"][:, 1])) for b in rigs["none"].bones)}
    res = {}
    for scope in ("matched", "full"):
        prof = SCOPES[scope]
        rep[scope] = {}
        for p, rig in rigs.items():
            r = TR.transfer(st, rig, A, prof)
            res[(scope, p)] = r
            P, _, _ = TR.armature_fk(rig, {c: xyzw_to_matrix(np.asarray(r.values[c])) for c in prof.channels if c != "__object__"}, T=st.frames)
            per = {b: float(np.abs(P[b] - r.W[b]).max()) for b, _, _ in prof.bones}
            Pb, _, _ = TR.armature_fk(rig, r.basis, T=st.frames)
            per_basis = {b: float(np.abs(Pb[b] - r.W[b]).max()) for b, _, _ in prof.bones}
            rep[scope][p] = {"reproduction_max_abs": max(per.values()), "reproduction_from_unrounded_basis_max_abs": max(per_basis.values()),
                             "per_bone": per, "by_depth": {str(d): max(v for b, v in per.items() if depth(rig, b) == d)
                                                           for d in sorted({depth(rig, b) for b in per})}}
        rep[scope]["channel_change_none_to_polar_deg_max"] = max(float(geodesic_deg(xyzw_to_matrix(np.asarray(res[(scope, 'none')].values[c])),
                                                                                    xyzw_to_matrix(np.asarray(res[(scope, 'polar')].values[c]))).max()) for c in prof.channels)
        # actual Blender correspondence of the polar variant
        anim = AC.animation_state(st.arrays["source_frame"], prof.channels, res[(scope, "polar")].values, "BaseRig",
                                  {"kind": "W150_NUMERICAL_CONTROL_POLAR", "profile": prof.profile_id}, {"kind": "W150_CONTROL"})
        AC.build_action(out, f"polar_{scope}", anim, {"slice": "w150_control", "rest_projection": "polar"}, TR.BASERIG_FBX, TR.BASERIG_REST_JSON, BLENDER)
        rep[scope]["polar_blender_vs_python_fk_m"] = AC.blender_vs_python(out / f"polar_{scope}_readback.json", rigs["polar"], res[(scope, "polar")].values)
        rep[scope]["none_blender_vs_python_fk_m_W149"] = AC.blender_vs_python(W149 / f"{'action_c' if scope == 'matched' else 'action_c_full'}_readback.json",
                                                                               rigs["none"], res[(scope, "none")].values)
        fn = ints(json.loads((out / f"polar_{scope}_readback.json").read_text()))
        fo = ints(json.loads((W149 / f"{'action_c' if scope == 'matched' else 'action_c_full'}_readback.json").read_text()))
        rep[scope]["blender_world_change_none_to_polar_m"] = max(float(np.linalg.norm(np.asarray(x["world"][b][q]) - np.asarray(y["world"][b][q])))
                                                                 for x, y in zip(fn, fo) for b in x["world"] for q in ("head", "tail"))
    gate = {"polar_reproduction_le_1e-6": max(rep[s]["polar"]["reproduction_max_abs"] for s in ("matched", "full")) <= 1e-6,
            "polar_blender_le_1e-5_m": max(rep[s]["polar_blender_vs_python_fk_m"] for s in ("matched", "full")) <= 1e-5,
            "rest_change_le_1e-4_deg": rep["rest"]["max_rest_frame_change_deg"] <= 1e-4}
    rep["adoption_gate"] = gate
    rep["adopt_polar_default"] = all(gate.values())
    rep["W149_original_contract"] = {"none_matched": rep["matched"]["none"]["reproduction_max_abs"], "none_full": rep["full"]["none"]["reproduction_max_abs"],
                                     "still_unmet_with_none": rep["matched"]["none"]["reproduction_max_abs"] > 1e-6}
    rep["protected_unchanged"] = protected() == before
    (out / "control.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("matched", "full")}, indent=1, default=float))
    for s in ("matched", "full"):
        print(s, {p: (rep[s][p]["reproduction_max_abs"], rep[s][p]["reproduction_from_unrounded_basis_max_abs"], rep[s][p]["by_depth"]) for p in ("none", "polar")},
              rep[s]["channel_change_none_to_polar_deg_max"], rep[s]["polar_blender_vs_python_fk_m"], rep[s]["none_blender_vs_python_fk_m_W149"], rep[s]["blender_world_change_none_to_polar_m"])


ACTIONS = {"fresh_full": ("fresh", "full"), "fresh_matched": ("fresh", "matched"), "c02_full": ("c02_downtown_rampAndStairs_00", "full"),
           "c03_full": ("c03_downtown_runForBus_00", "full"), "c05_full": ("c05_downtown_sitOnStairs_00", "full"),
           "c06_full": ("c06_downtown_walking_00", "full")}


def cmd_analyze_actions(a):
    """Per Action built by ``python -m hmr_native animate``: ownership, frame mapping, keys, bone lengths, Blender FK,
    source fidelity (rig bone axis vs native segment) and native rotations recovered from Blender-STORED keys."""
    before = protected()
    al, A = TR.rig_alignment()
    rig = TR.load_rig(TR.BASERIG_REST_JSON, "polar")
    rep = {"schema": "animcv_w150_actions_v1"}
    for name, (sdir, scope) in ACTIONS.items():
        d = OUT / "actions" / name
        an = json.loads((d / "animate.json").read_text())
        st = S.load(OUT / "states" / sdir)
        prof = SCOPES[scope]
        rb = json.loads((d / f"{name}_readback.json").read_text())
        fr = ints(rb)
        stored = {c: xyzw_to_matrix(np.asarray([np.asarray(f["stored_wxyz"][c])[[1, 2, 3, 0]] for f in fr])) for c in prof.channels if c != "__object__"}
        P, _, _ = TR.armature_fk(rig, stored, T=len(fr))
        res = TR.transfer(st, rig, A, prof)
        rec = max(float(geodesic_deg(P[b] @ rig.bones[b]["R"].T @ np.swapaxes(res.D[b], -1, -2), res.Q[:, SMPL24.index(j)]).max()) for b, j, _ in prof.bones)
        M = A @ TR.BODY_AXES["smpl24_v1"].T
        G0, J = st.arrays["global_rotation"][:, 0], st.arrays["joints"]
        fid = {}
        for b, j, c in prof.bones:
            if c is not None:
                seg = np.einsum("ij,tkj,tk->ti", M, G0, J[:, SMPL24.index(c)] - J[:, SMPL24.index(j)])
                fid[b] = float(vector_angle_deg(P[b][:, :, 1], seg).max())
        L0 = {b: float(np.linalg.norm(np.asarray(fr[0]["world"][b]["tail"]) - np.asarray(fr[0]["world"][b]["head"]))) for b in fr[0]["world"]}
        blen = max(abs(float(np.linalg.norm(np.asarray(f["world"][b]["tail"]) - np.asarray(f["world"][b]["head"]))) - L0[b]) for f in fr for b in f["world"])
        census = rb["fcurve_census"]
        rep[name] = {"state": sdir, "scope": scope, "frames": len(fr), "state_frames": st.frames,
                     "source_frames": [int(st.arrays["source_frame"][0]), int(st.arrays["source_frame"][-1])],
                     "frame_mapping_complete": len(fr) == st.frames and census["key_frame_min"] == 1 and census["key_frame_max"] == st.frames,
                     "fcurves": census["n_fcurves"], "interpolation": census["interpolation_census_curves"],
                     "non_integer_keys": sum(c["non_integer_key_times"] for c in census["fcurves"]),
                     "location_keyed": any("location" in c["data_path"] for c in census["fcurves"]), "ownership": rb["ownership"],
                     "actions_in_file": rb["actions_in_file"], "build_equals_readback": an["action"]["build_equals_readback"],
                     "blender_vs_python_fk_m": an["blender_vs_python_fk_max_m"], "bone_length_max_change_m": blen,
                     "fidelity_max_deg": max(fid.values()), "fidelity_per_bone": fid, "native_recovered_from_blender_keys_max_deg": rec,
                     "provenance_unavailable_fields": an["provenance"]["unavailable_state_fields"], "rest_projection": an["rest_projection"]}
        print(name, {k: rep[name][k] for k in ("frames", "frame_mapping_complete", "fcurves", "interpolation", "location_keyed", "blender_vs_python_fk_m",
                                               "bone_length_max_change_m", "fidelity_max_deg", "native_recovered_from_blender_keys_max_deg")})
    rep["protected_unchanged"] = protected() == before
    (OUT / "actions" / "actions.json").write_text(json.dumps(rep, indent=1, default=float))


def cmd_edit(a):
    """Editability on a DISPOSABLE copy of the fresh full-body Action (the original .blend is hashed before/after)."""
    src = OUT / "actions/fresh_full/fresh_full.blend"
    d = OUT / "edit"
    d.mkdir(parents=True, exist_ok=False)
    h0 = sha(src)
    before = protected()
    dst = d / "fresh_full_disposable.blend"
    shutil.copyfile(src, dst)
    argv = [BLENDER, "-b", "--python-exit-code", "1", "-P", str(ROOT / "scripts/w150_blender_edit.py"), "--", "--blend", str(dst),
            "--report", str(d / "edit.json"), "--bone", "lowerarm_l", "--frame", "100", "--degrees", "20"]
    r = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (d / "edit.log").write_text(r.stdout[-20000:] + r.stderr[-20000:], encoding="utf-8")
    if r.returncode != 0:
        raise SystemExit("edit check failed; see edit.log")
    rep = json.loads((d / "edit.json").read_text())
    rep["original_blend_unchanged"] = sha(src) == h0
    rep["protected_unchanged"] = protected() == before
    # fresh-process readback of the restored copy must equal the original Action's readback digest
    AC.run_blender("readback", d / "restored_readback.log", BLENDER, blend=rep["restored_copy"], report=d / "restored_readback.json", subframes="")
    rb_new = json.loads((d / "restored_readback.json").read_text())
    rb_old = json.loads((OUT / "actions/fresh_full/fresh_full_readback.json").read_text())
    rep["restored_fresh_readback"] = {"value_digest_equal": rb_new["value_digest"] == rb_old["value_digest"],
                                      "world_max_diff_m": max(float(np.linalg.norm(np.asarray(x["world"][b][q]) - np.asarray(y["world"][b][q])))
                                                              for x, y in zip(ints(rb_new), ints(rb_old)) for b in x["world"] for q in ("head", "tail"))}
    (d / "edit.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("edited", "undo", "restored", "original_blend_unchanged", "restored_fresh_readback")}, indent=1))


RENDER = {"fresh_full": "fresh", "fresh_matched": "fresh", "c02_full": "c02_downtown_rampAndStairs_00", "c03_full": "c03_downtown_runForBus_00",
          "c05_full": "c05_downtown_sitOnStairs_00", "c06_full": "c06_downtown_walking_00"}


NON_DEFORM = ("center_of_mass", "interaction")  # BaseRig helper bones (not skinned); excluded from framing


def render_frames(name):
    """Blender frames to render: fresh = every 2nd source frame of the whole clip; Group B = the review window
    (prospective centred 60 frames, see w150_remote.review_window), every 2nd frame."""
    rv = json.loads((OUT / "review/review.json").read_text())["jobs"][RENDER[name]]
    prov = json.loads((OUT / "actions" / name / f"{name}_provenance.json").read_text())
    first = int(prov["source_frames"][0])
    lo, hi = rv["frames"]
    return [(f, f - first + 1) for f in range(lo, hi + 1) if f % 2 == 0]


def cmd_render(a):
    """Front / side / oblique orthographic views; framing from the world bounds of the rendered frames (whole body,
    mesh head, hands and feet inside the frame: deforming-bone bounds x 1.15 + 0.4 m; the mesh extends ~0.15 m past the bone tips)."""
    d = OUT / "render"
    d.mkdir(parents=True, exist_ok=True)
    before = protected()
    log = {"schema": "animcv_w150_render_v1", "actions": {}}
    for name in a.actions.split(","):
        fr = render_frames(name)
        rb = json.loads((OUT / "actions" / name / f"{name}_readback.json").read_text())
        world = {int(f["blender_frame"]): f["world"] for f in ints(rb)}
        P = np.array([world[b][bone][q] for _, b in fr for bone in world[b] if bone not in NON_DEFORM for q in ("head", "tail")])
        lo, hi = P.min(0), P.max(0)
        c = ((lo + hi) / 2).tolist()
        ext = hi - lo
        views = [{"name": "front", "ortho_scale": float(max(ext[0], ext[2]) * 1.15 + 0.4), "centre": c, "offset": [0.0, -6.0, 0.0]},
                 {"name": "side", "ortho_scale": float(max(ext[1], ext[2]) * 1.15 + 0.4), "centre": c, "offset": [6.0, 0.0, 0.0]},
                 {"name": "oblique", "ortho_scale": float(np.linalg.norm(ext) + 0.4), "centre": c, "offset": [4.0, -4.0, 2.5]}]
        jobs = d / f"jobs_{name}.json"
        jobs.write_text(json.dumps({"size": 400, "views": views, "frames": [{"blender_frame": b} for _, b in fr]}))
        out = d / name
        if out.exists():
            raise SystemExit(f"STOP: {out} exists")
        cmd = [BLENDER, "-b", "-t", "4", "--python-exit-code", "1", "-P", str(ROOT / "src/blender/experimental_action_stage.py"), "--", "render",
               "--blend", str(OUT / "actions" / name / f"{name}.blend"), "--jobs", str(jobs), "--out-dir", str(out)]
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        (d / f"render_{name}.log").write_text(" ".join(cmd) + "\n" + r.stdout[-5000:] + "\n" + r.stderr[-5000:], encoding="utf-8")
        if r.returncode != 0:
            raise SystemExit(f"STOP: render {name} failed")
        log["actions"][name] = {"frames": len(fr), "views": views, "world_bounds": [lo.tolist(), hi.tolist()],
                                "rendered": json.loads((out / "render_report.json").read_text())["rendered"]}
        print(name, log["actions"][name]["rendered"])
    log["protected_unchanged"] = protected() == before
    (d / f"render_execution_{a.actions.replace(',', '_')}.json").write_text(json.dumps(log, indent=1))


def cmd_compose(a):
    """Review tiles: source frame | native WHAM vs 3DPW reference skeleton | rig front / side / oblique.
    Fresh: whole clip video (both scopes) + sheets; Group B: window video per clip.  PRIVATE (user_eval only)."""
    import cv2
    d = OUT / "render"
    rv = OUT / "review"
    H = 360

    def lab(im, text, col=(255, 255, 255)):
        cv2.rectangle(im, (0, 0), (im.shape[1], 22), (0, 0, 0), -1)
        cv2.putText(im, text, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        return im

    def fit(im, h=H):
        return cv2.resize(im, (int(round(im.shape[1] * h / im.shape[0])), h), interpolation=cv2.INTER_AREA)

    def tile(names, f, b):
        key = RENDER[names[0]]
        src = lab(fit(cv2.imread(str(rv / key / "source" / f"src_{f:04d}.jpg"))), f"source frame {f}")
        sk = (OUT / "fresh_eval/skeleton_frames" if key == "fresh" else rv / key / "skeleton_frames") / f"skel_{f:04d}.png"
        row = [src, lab(fit(cv2.imread(str(sk))), "red WHAM native / green 3DPW ref (pelvis-centred)")]
        rows = []
        for n in names:
            r = list(row) if not rows else [np.zeros_like(row[0]), np.zeros_like(row[1])]
            for v in ("front", "side", "oblique"):
                r.append(lab(fit(cv2.imread(str(d / n / f"{v}_f{b:04d}.png"))), f"{n} rig {v} (Action frame {b}; rotation-only)", (255, 200, 120)))
            rows.append(np.concatenate(r, 1))
        return np.concatenate(rows, 0)

    rep = {"schema": "animcv_w150_compose_v1", "note": "diagnostic orthographic Blender views; the rig has no root translation "
           "(rotation-only placement); skeleton panels are pelvis-centred camera-relative", "videos": {}, "sheets": {}}
    out = d / "compose"
    out.mkdir(exist_ok=True)
    groups = {"fresh": ["fresh_full", "fresh_matched"], **{RENDER[n]: [n] for n in ("c02_full", "c03_full", "c05_full", "c06_full")}}
    for key, names in groups.items():
        fr = render_frames(names[0])
        t0 = tile(names, *fr[0])
        size = (t0.shape[1] // 2 * 2, t0.shape[0] // 2 * 2)
        vid = out / f"w150_{key}_review_15fps.mp4"
        wr = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, size)
        for f, b in fr:
            wr.write(cv2.resize(tile(names, f, b), size))
        wr.release()
        rep["videos"][key] = {"file": vid.name, "frames": len(fr), "source_frames": [fr[0][0], fr[-1][0]], "actions": names,
                              "fps_note": "every 2nd source frame at 15 fps = real time"}
        pick = [fr[int(round(i * (len(fr) - 1) / 5))] for i in range(6)]
        sheet = np.concatenate([tile(names[:1], f, b) for f, b in pick], 0)
        sheet = cv2.resize(sheet, (sheet.shape[1] // 2, sheet.shape[0] // 2), interpolation=cv2.INTER_AREA)
        sp = out / f"w150_{key}_sheet.jpg"
        cv2.imwrite(str(sp), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        rep["sheets"][key] = {"file": sp.name, "source_frames": [f for f, _ in pick]}
        print(key, vid.name, len(fr))
    (out / "compose.json").write_text(json.dumps(rep, indent=1))


COMPOSITES = {  # name: (rig start bone head, rig end (bone, head|tail), SMPL start joint, SMPL end joint)
    "trunk": ("spine_01", ("neck_01", "head"), "spine1", "neck"),
    "trunk_from_pelvis": ("spine_01", ("neck_01", "head"), "pelvis", "neck"),
    "shoulder_line": ("clavicle_r", ("clavicle_l", "head"), "right_collar", "left_collar"),
    "arm_l": ("upperarm_l", ("hand_l", "head"), "left_shoulder", "left_wrist"),
    "arm_r": ("upperarm_r", ("hand_r", "head"), "right_shoulder", "right_wrist"),
    "leg_l": ("thigh_l", ("foot_l", "head"), "left_hip", "left_ankle"),
    "leg_r": ("thigh_r", ("foot_r", "head"), "right_hip", "right_ankle"),
    "hip_line": ("thigh_r", ("thigh_l", "head"), "right_hip", "left_hip"),
    "pelvis_to_wrist_l": ("spine_01", ("hand_l", "head"), "pelvis", "left_wrist"),
    "pelvis_to_wrist_r": ("spine_01", ("hand_r", "head"), "pelvis", "right_wrist"),
}


def stats(x):
    x = np.asarray(x, float)
    return {"median": float(np.median(x)), "p90": float(np.percentile(x, 90)), "max": float(x.max())}


def cmd_attribution(a):
    """Reconstruction vs transfer attribution on Blender-READ-BACK world positions.
    Transfer side: composite chain directions of the rig (Blender world) vs the same native SMPL chains mapped by the
    exact world map of the transfer (world = A . CV_TO_CANON . camera; verified per driven bone) -> residual caused by the
    target rig (proportions, undriven spine_02/04, matched-scope rest bones, hip / shoulder rest geometry).
    Reconstruction side (fresh only, 3DPW reference): the same chains, native WHAM vs reference, camera frame."""
    al, A = TR.rig_alignment()
    M = A @ TR.CV_TO_CANON
    before = protected()
    rep = {"schema": "animcv_w150_attribution_v1", "world_map": "Blender world = A . CV_TO_CANON . camera (A = BaseRig alignment)",
           "A_angle_deg": float(np.degrees(np.arccos(np.clip((np.trace(A) - 1) / 2, -1, 1)))), "transfer": {}, "per_bone_driven_max_deg": {}}
    s1, _ = w149_state_as_common()
    jobs = {**{n: (S.load(OUT / "states" / ACTIONS[n][0]), OUT / "actions" / n / f"{n}_readback.json") for n in ACTIONS},
            "S1_W149_C_full": (s1, W149 / "action_c_full_readback.json"), "S1_W149_C": (s1, W149 / "action_c_readback.json")}
    for name, (st, rbp) in jobs.items():
        fr = ints(json.loads(Path(rbp).read_text()))
        if len(fr) != st.frames:
            raise SystemExit(f"STOP: frame count {name}")
        J = st.arrays["joints"]
        out = {}
        for c, (b0, (b1, end), j0, j1) in COMPOSITES.items():
            w = np.array([np.asarray(f["world"][b1][end]) - np.asarray(f["world"][b0]["head"]) for f in fr])
            n = (M @ (J[:, SMPL24.index(j1)] - J[:, SMPL24.index(j0)]).T).T
            out[c] = stats(vector_angle_deg(w, n))
        scope = "matched" if name in ("fresh_matched", "S1_W149_C") else "full"
        drv = {}
        for b, j, c in SCOPES[scope].bones:
            if c is not None:
                w = np.array([np.asarray(f["world"][b]["tail"]) - np.asarray(f["world"][b]["head"]) for f in fr])
                drv[b] = float(vector_angle_deg(w, (M @ (J[:, SMPL24.index(c)] - J[:, SMPL24.index(j)]).T).T).max())
        rep["transfer"][name] = out
        rep["per_bone_driven_max_deg"][name] = max(drv.values())
        print(name, {k: round(v["median"], 1) for k, v in out.items()}, "driven max", max(drv.values()))
    z = np.load(OUT / "fresh_eval/skeletons.npz")
    rc = {}
    for c, (_, _, j0, j1) in COMPOSITES.items():
        rc[c] = stats(vector_angle_deg(z["native"][:, SMPL24.index(j1)] - z["native"][:, SMPL24.index(j0)],
                                       z["reference"][:, SMPL24.index(j1)] - z["reference"][:, SMPL24.index(j0)]))
    rep["reconstruction_fresh_native_vs_reference"] = rc
    print("reconstruction fresh", {k: round(v["median"], 1) for k, v in rc.items()})
    rep["protected_unchanged"] = protected() == before
    (OUT / "attribution.json").write_text(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("replay", "control", "analyze-actions", "edit", "render", "compose", "attribution"))
    ap.add_argument("--actions", default=",".join(RENDER))
    a = ap.parse_args()
    {"replay": cmd_replay, "control": cmd_control, "analyze-actions": cmd_analyze_actions, "edit": cmd_edit, "render": cmd_render,
     "compose": cmd_compose, "attribution": cmd_attribution}[a.mode](a)


if __name__ == "__main__":
    main()
