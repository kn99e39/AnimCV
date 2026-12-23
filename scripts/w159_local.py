"""W159 local pipeline (Windows, Blender 5.1).  Inputs: the states built on vislab70 (``result/w159/states``, private).

  transfer   every clip x group: hmr_native chain_transfer('full_chain', polar) -> channel values + Python rig FK;
             rig-level metrics (secondary + tertiary) -> result/w159/rig_metrics.json            (CPU, no Blender)
  smoke      Stage 0 on one Action: build on BaseRig_Skinned, inspect, export (existing + skinned), re-import both,
             bind the animation-only FBX to the skinned asset; tolerances from the declaration            (Blender)
  build      Blender Actions for every clip x group (keyed states + display-interpolated states)            (Blender)
  check      inspect every Action (bone readback vs Python FK, mesh strain) + export / re-import of the review set
  render     Workbench views per clip x group (source camera, side, 3/4)                                    (Blender)
  compose    side-by-side MP4 (source crop | A | B | C | D) per clip and view + contact sheets               (CPU)

Every Blender call is preceded by a local GPU idle check (ReST-GI has priority; never concurrent).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from hmr_native import action as AC  # noqa: E402
from hmr_native import state as S  # noqa: E402
from hmr_native import transfer as TR  # noqa: E402
from hmr_native.chain import CHAIN_SCOPES, chain_transfer  # noqa: E402
from hmr_native.rotation import matrix_to_rotvec, swing_twist, xyzw_to_matrix  # noqa: E402

import w159_core as K  # noqa: E402

OUT = ROOT / "result/w159"
BLENDER = "C:/Program Files/Blender Foundation/Blender 5.1/blender.exe"
BL = ROOT / "scripts/w159_blender.py"
PROFILE = CHAIN_SCOPES["full_chain"]
LIMBS = ("thigh_l", "calf_l", "thigh_r", "calf_r", "upperarm_l", "lowerarm_l", "upperarm_r", "lowerarm_r")
HINGES = (("upperarm_l", "lowerarm_l"), ("upperarm_r", "lowerarm_r"), ("thigh_l", "calf_l"), ("thigh_r", "calf_r"))
EFFECTORS = ("hand_l", "hand_r", "foot_l", "foot_r")
GROUPS_KEYED = ("A6", "B6", "D6", "C6", "C30", "G6", "G30")
GROUPS_DISPLAY = ("Ai", "Bi", "Di", "C30")
DISC_DEG_S = 1000.0


def gpu_idle(max_used_mib=4000, max_util=10):   # desktop baseline ~2.8 GB; ReST-GI runs use ~9.5 GB
    """Local RTX 5080 idle check (memory and utilisation); returns (idle, reading)."""
    rd = []
    for i in range(3):            # median of 3 samples 1.5 s apart (a just-finished own render leaves a short tail)
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True)
        rd.append(tuple(int(x) for x in r.stdout.strip().split(",")))
        if i < 2:
            time.sleep(1.5)
    used, util = sorted(x[0] for x in rd)[1], sorted(x[1] for x in rd)[1]
    return used <= max_used_mib and util <= max_util, {"used_mib": used, "util": util, "samples": rd}


def blender(mode, log, **kw):
    idle, rd = gpu_idle()
    if not idle:
        raise SystemExit(f"STOP: local GPU not idle {rd}; ReST-GI has priority (agree a slot before using Blender)")
    argv = [BLENDER, "-b", "-t", "4", "--python-exit-code", "1", "-P", str(BL), "--", mode]
    for k, v in kw.items():
        argv += ["--" + k.replace("_", "-"), str(v)]
    t0 = time.time()
    r = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    Path(log).write_text(" ".join(argv) + "\n" + r.stdout[-20000:] + "\n" + r.stderr[-20000:], encoding="utf-8")
    if r.returncode != 0:
        raise RuntimeError(f"Blender {mode} exited {r.returncode}; see {log}")
    with open(OUT / "blender_jobs.jsonl", "a") as f:
        f.write(json.dumps({"mode": mode, "seconds": time.time() - t0, "gpu_before": rd, "log": str(log)}) + "\n")


def clips():
    return json.loads((OUT / "plan.json").read_text())["clips"]


def load(cid, g):
    d = OUT / "states" / cid / g
    return S.load(d) if (d / "state.json").exists() else None


# ------------------------------------------------------------------------------------------------- transfer ---
def rig_pose(st, rig, A):
    res = chain_transfer(st, rig, A, PROFILE)
    basis = {c: xyzw_to_matrix(np.asarray(res.values[c])) for c in PROFILE.channels if c != "__object__"}
    P, H, Tl = TR.armature_fk(rig, basis, T=st.frames)
    obj = xyzw_to_matrix(np.asarray(res.values["__object__"]))
    return res, basis, P, H, Tl, obj


def world(obj, X):
    """Armature-space points (T,3) -> pelvis-anchored camera-relative space via the Object rotation (no translation)."""
    return np.einsum("tij,tj->ti", obj, X)


def rig_metrics(st, rig, A, ref=None):
    res, basis, P, H, Tl, obj = rig_pose(st, rig, A)
    t = st.arrays["source_time_s"]
    out = {"frames": st.frames}
    # bone directions in the camera-relative frame (object rotation applied)
    D = {b: world(obj, Tl[b] - H[b]) for b in LIMBS}
    sp = np.concatenate([K.angular_speed_deg_s(obj[:, None] @ P[b][:, None], t)[:, 0] for b in LIMBS]) if st.frames > 1 else np.zeros(1)
    out["limb_angular_speed_deg_s"] = {"p50": float(np.median(sp)), "p95": float(np.percentile(sp, 95)), "max": float(sp.max()),
                                       "steps_gt_1000": int((sp > DISC_DEG_S).sum()), "steps": int(sp.size)}
    if st.frames > 2:
        dt = np.diff(t)
        jerk = []
        for b in LIMBS:
            Rw = obj @ P[b]
            w = matrix_to_rotvec(np.swapaxes(Rw[:-1], -1, -2) @ Rw[1:]) / dt[:, None]
            jerk.append(np.linalg.norm(np.diff(w, axis=0), axis=-1) / (0.5 * (dt[1:] + dt[:-1])))
        out["limb_angular_accel_deg_s2_mean"] = float(np.degrees(np.mean(np.concatenate(jerk))))
    # elbow / knee: interior angle, hyperextension, off-hinge rotation of the distal local basis
    hyp, off = [], []
    for prox, dist in HINGES:
        u, v = Tl[prox] - H[prox], Tl[dist] - H[dist]
        cosang = np.einsum("ti,ti->t", u, v) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
        bend = np.degrees(np.arccos(np.clip(cosang, -1, 1)))          # 0 = straight
        n_rest = np.cross(rig.bones[prox]["R"][:, 1], rig.bones[dist]["R"][:, 1])
        n_post = np.einsum("tij,j->ti", P[prox] @ rig.bones[prox]["R"].T, n_rest)
        side = np.einsum("ti,ti->t", np.cross(u, v), n_post)
        hyp.append(((side < 0) & (bend > 5)).mean())
        _, tw, _ = swing_twist(np.broadcast_to(np.eye(3), basis[dist].shape), basis[dist])
        off.append(np.abs(tw))
    out["hyperextension_row_frac"] = float(np.mean(hyp))
    tw_all = np.concatenate(off)
    out["distal_axial_twist_deg"] = {"p50": float(np.median(tw_all)), "p95": float(np.percentile(tw_all, 95)),
                                     "rows_gt_90": int((tw_all > 90).sum())}
    tw_ua = np.concatenate([np.abs(swing_twist(np.broadcast_to(np.eye(3), basis[b].shape), basis[b])[1]) for b in ("upperarm_l", "upperarm_r", "thigh_l", "thigh_r")])
    out["proximal_axial_twist_deg"] = {"p50": float(np.median(tw_ua)), "p95": float(np.percentile(tw_ua, 95)), "rows_gt_90": int((tw_ua > 90).sum())}
    # bone lengths on the rig (rotation only -> constant by construction; measured)
    out["rig_bone_length_max_dev_m"] = float(max(np.abs(np.linalg.norm(Tl[b] - H[b], axis=-1) - rig.bones[b]["len"]).max() for b in rig.bones) * 0.01)
    E = {e: world(obj, H[e] - H["spine_01"]) for e in EFFECTORS}
    out["_E"], out["_D"], out["_frames"] = E, D, st.arrays["source_frame"]
    out["_obj"] = obj
    out["_thorax"] = obj @ P["spine_05"]
    return out, res


def compare(m, ref):
    """Tertiary GT diagnostics of group metrics ``m`` against the reference rig ``ref`` on common frames."""
    fa, fr = m["_frames"], ref["_frames"]
    common, ia, ir = np.intersect1d(fa, fr, return_indices=True)
    if len(common) < 3:
        return {"rows": int(len(common))}
    ang = np.stack([vec_angle(m["_D"][b][ia], ref["_D"][b][ir]) for b in LIMBS], 1)
    pr = {e: K.path_ratio(m["_E"][e][ia], ref["_E"][e][ir]) for e in EFFECTORS}
    from hmr_native.rotation import geodesic_deg
    root_err = geodesic_deg(m["_obj"][ia], ref["_obj"][ir])
    thor_err = geodesic_deg(m["_thorax"][ia], ref["_thorax"][ir])
    return {"rows": int(len(common)), "limb_dir_err_deg_mean": float(ang.mean()), "limb_dir_err_deg_by_bone": {b: float(ang[:, i].mean()) for i, b in enumerate(LIMBS)},
            "limb_rows_err_gt_30": float((ang > 30).mean()), "effector_path_ratio_vs_ref": pr,
            "effector_path_ratio_mean": float(np.mean(list(pr.values()))), "root_orientation_err_deg_mean": float(root_err.mean()),
            "root_orientation_rows_err_gt_45": float((root_err > 45).mean()), "thorax_orientation_err_deg_mean": float(thor_err.mean()),
            "_ang": ang, "_frames": common, "_root": root_err}


def state_limb_err(st, g):
    """State-level (native SMPL joints) limb-segment direction error vs the reference at common rows, mean of 8 limbs."""
    fa, fg = st.arrays["source_frame"], g.arrays["source_frame"]
    _, ia, ig = np.intersect1d(fa, fg, return_indices=True)
    J, Jg = st.arrays["joints"][ia], g.arrays["joints"][ig]
    return np.mean([vec_angle(J[:, c] - J[:, k], Jg[:, c] - Jg[:, k]) for k, c in K.LIMB_JOINTS.values()], 0)


def vec_angle(a, b):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.einsum("ti,ti->t", a, b)))


def boot(per_clip, n=2000, seed=159):
    """Clip-cluster bootstrap of the mean of per-row differences; per_clip: list of (n_i,) arrays."""
    rng = np.random.default_rng(seed)
    means = np.array([x.mean() for x in per_clip])
    w = np.array([len(x) for x in per_clip], float)
    est = float((means * w).sum() / w.sum())
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(per_clip), len(per_clip))
        bs.append((means[i] * w[i]).sum() / w[i].sum())
    return {"diff": est, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "clusters": len(per_clip)}


def cmd_transfer(a):
    rig = TR.load_rig(TR.BASERIG_REST_JSON, "polar")
    _, A = TR.rig_alignment()
    rep = {"schema": "animcv_w159_rig_metrics_v1", "profile": PROFILE.profile_id, "rest_projection": "polar", "clips": {}}
    pooled = {"B_minus_A_root": [], "C6_minus_A_root": [], "B_minus_A_rig": [], "B_minus_A_state": [], "D_minus_A_rig": [], "C6_minus_A_rig": [], "B_minus_D_rig": []}
    for c in clips():
        cid = c["clip_id"]
        cr, mets = {}, {}
        for g in GROUPS_KEYED + ("Ai", "Bi", "Di"):
            st = load(cid, g)
            if st is None:
                cr[g] = "NOT_RUN"
                continue
            m, res = rig_metrics(st, rig, A)
            mets[g] = m
            vals = {ch: np.asarray(v).tolist() for ch, v in res.values.items()}
            np.savez_compressed(OUT / "states" / cid / g / "rig_values.npz", **{ch.replace("__", "OBJ"): np.asarray(v) for ch, v in res.values.items()})
            cr[g] = {k: v for k, v in m.items() if not k.startswith("_")}
        for g in ("A6", "B6", "D6", "C6", "C30", "Ai", "Bi", "Di"):
            ref = mets.get("G6" if g.endswith("6") else "G30") if g in ("A6", "B6", "D6", "C6") else mets.get("G30")
            if g in mets and ref is not None:
                cr[g]["vs_reference"] = {k: v for k, v in compare(mets[g], ref).items() if not k.startswith("_")}
        # paired per-row differences at the HMR rows (rig level) and amplitude of B vs A
        if all(g in mets for g in ("A6", "B6", "G6")):
            ca, cb = compare(mets["A6"], mets["G6"]), compare(mets["B6"], mets["G6"])
            pooled["B_minus_A_rig"].append((cb["_ang"] - ca["_ang"]).mean(1))
            pooled["B_minus_A_root"].append(cb["_root"] - ca["_root"])
            if "D6" in mets:
                cd = compare(mets["D6"], mets["G6"])
                pooled["D_minus_A_rig"].append((cd["_ang"] - ca["_ang"]).mean(1))
                pooled["B_minus_D_rig"].append((cb["_ang"] - cd["_ang"]).mean(1))
            if "C6" in mets:
                c6 = compare(mets["C6"], mets["G6"])
                fa = {int(f): i for i, f in enumerate(ca["_frames"])}
                sel = [(fa[int(f)], i) for i, f in enumerate(c6["_frames"]) if int(f) in fa]
                if sel:
                    ia, ic = zip(*sel)
                    pooled["C6_minus_A_rig"].append((c6["_ang"][list(ic)] - ca["_ang"][list(ia)]).mean(1))
                    pooled["C6_minus_A_root"].append(c6["_root"][list(ic)] - ca["_root"][list(ia)])
            pooled["B_minus_A_state"].append(state_limb_err(load(cid, "B6"), load(cid, "G6")) - state_limb_err(load(cid, "A6"), load(cid, "G6")))
            cr["B_vs_A_rig_bone_angle_deg"] = float(np.mean([vec_angle(mets["B6"]["_D"][b], mets["A6"]["_D"][b]).mean() for b in LIMBS]))
            cr["B_vs_A_effector_path_ratio"] = float(np.mean([K.path_ratio(mets["B6"]["_E"][e], mets["A6"]["_E"][e]) for e in EFFECTORS]))
        rep["clips"][cid] = cr
        print(cid, {g: (round(cr[g]["vs_reference"]["limb_dir_err_deg_mean"], 2) if isinstance(cr[g], dict) and "vs_reference" in cr[g] else None)
                    for g in ("A6", "B6", "D6", "C6", "C30")}, flush=True)
    rep["pooled"] = {k: boot(v) for k, v in pooled.items() if v}
    sd = rep["pooled"].get("B_minus_A_state", {}).get("diff")
    rd = rep["pooled"].get("B_minus_A_rig", {}).get("diff")
    rep["retained_fraction"] = float(rd / sd) if sd else None
    (OUT / "rig_metrics.json").write_text(json.dumps(rep, indent=1, default=float) + "\n")
    print(json.dumps(rep["pooled"], indent=1))


# ------------------------------------------------------------------------------------------------- Blender -----
def action_files(cid, g, rig=None, A=None):
    """Write the W116 Animation State file + provenance for one clip x group; returns (states_json, provenance, frames)."""
    d = OUT / "actions" / cid
    d.mkdir(parents=True, exist_ok=True)
    st = load(cid, g)
    v = np.load(OUT / "states" / cid / g / "rig_values.npz")
    values = {("__object__" if k == "OBJobjectOBJ" else k): v[k] for k in v.files}
    src = {"kind": "W159", "group": g, "clip": cid, "state_arrays_sha256": st.meta["arrays_sha256"], "profile": PROFILE.profile_id,
           "translation": "not keyed (contract)"}
    anim = AC.animation_state(st.arrays["source_frame"], PROFILE.channels, values, "BaseRig", src, {"kind": "W159_COMPARISON_GROUP"})
    sj = d / f"{g}_state_for_blender.json"
    if not sj.exists():
        AC.write_states_file(sj, g, anim)
    pv = d / f"{g}_provenance.json"
    pv.write_text(json.dumps({"w159": src, "frame_rule": "Blender frame = native frame - first + 1", "first_native_frame":
                              int(st.arrays["source_frame"][0]), "keys": st.frames,
                              "display_interpolated": g.endswith("i")}, indent=1))
    return sj, pv, st.arrays["source_frame"]


def build_one(cid, g):
    d = OUT / "actions" / cid
    blend = d / f"{g}.blend"
    if blend.exists():
        return blend
    sj, pv, _ = action_files(cid, g)
    blender("build", d / f"{g}_build.log", rig=TR.BASERIG_FBX, rest=TR.BASERIG_REST_JSON, states=sj, state_name=g,
            action_name=f"W159 {cid} {g}", out_blend=blend, provenance=pv, report=d / f"{g}_build.json", fps=30)
    return blend


def python_fk_world(cid, g, frames_native):
    """Python armature FK of the keyed channel values at the given native frames, placed by the build's rest binding."""
    rig = TR.load_rig(TR.BASERIG_REST_JSON, "polar")
    st = load(cid, g)
    v = np.load(OUT / "states" / cid / g / "rig_values.npz")
    idx = {int(f): i for i, f in enumerate(st.arrays["source_frame"])}
    sel = [idx[int(f)] for f in frames_native]
    basis = {k: xyzw_to_matrix(v[k][sel]) for k in v.files if k != "OBJobjectOBJ"}
    P, H, Tl = TR.armature_fk(rig, basis, T=len(sel))
    return H, Tl, xyzw_to_matrix(v["OBJobjectOBJ"][sel])


def cmd_smoke(a):
    """Stage 0 on clip k01 group A6 (keyed, sparse 6 fps)."""
    cid, g = clips()[1]["clip_id"], "A6"
    d = OUT / "stage0"
    d.mkdir(parents=True, exist_ok=True)
    blend = build_one(cid, g)
    st = load(cid, g)
    fr = st.arrays["source_frame"]
    bframes = [int(f - fr[0] + 1) for f in fr]
    (d / "frames.json").write_text(json.dumps(bframes))
    blender("inspect", d / "inspect.log", blend=blend, frames=d / "frames.json", out_npz=d / "inspect.npz", report=d / "inspect.json", vertices="1")
    fa, fs = d / "anim_only.fbx", d / "skinned.fbx"
    if not fa.exists():
        blender("export", d / "export.log", blend=blend, fbx_anim=fa, fbx_skinned=fs, report=d / "export.json")
    blender("reimport", d / "reimport_skinned.log", fbx=fs, frames=d / "frames.json", out_npz=d / "re_skinned.npz", report=d / "re_skinned.json", vertices="1")
    blender("reimport", d / "reimport_bound.log", fbx=fa, bind_to=TR.BASERIG_FBX, frames=d / "frames.json", out_npz=d / "re_bound.npz",
            report=d / "re_bound.json", vertices="1", naive_npz=d / "re_bound_naive.npz")
    # attribution (not a fix of the existing exporter): the same export with curve simplification disabled
    fa0, fs0 = d / "anim_only_simplify0.fbx", d / "skinned_simplify0.fbx"
    if not fa0.exists():
        blender("export", d / "export_s0.log", blend=blend, fbx_anim=fa0, fbx_skinned=fs0, report=d / "export_s0.json", simplify="0")
    blender("reimport", d / "reimport_skinned_s0.log", fbx=fs0, frames=d / "frames.json", out_npz=d / "re_skinned_s0.npz",
            report=d / "re_skinned_s0.json", vertices="1")
    blender("reimport", d / "reimport_bound_s0.log", fbx=fa0, bind_to=TR.BASERIG_FBX, frames=d / "frames.json", out_npz=d / "re_bound_s0.npz",
            report=d / "re_bound_s0.json", vertices="1")
    I = np.load(d / "inspect.npz")
    rep = {"schema": "animcv_w159_stage0_v1", "clip": cid, "group": g, "keys": int(len(fr)),
           "build": json.loads((OUT / "actions" / cid / f"{g}_build.json").read_text()),
           "inspect": {k: v for k, v in json.loads((d / "inspect.json").read_text()).items() if k != "mesh"}}
    # Blender vs Python FK (armature space -> world through the readback of the rest bone positions)
    ins = json.loads((d / "inspect.json").read_text())
    rep["mesh_strain_p99_max"] = float(max(m["edge_strain_p99"] for m in ins["mesh"]))
    for name in ("re_skinned", "re_bound", "re_skinned_s0", "re_bound_s0"):
        R = np.load(d / f"{name}.npz")
        rj = json.loads((d / f"{name}.json").read_text())
        common = [b for b in rj["bones"] if b in ins["bones"]]
        ia = [ins["bones"].index(b) for b in common]
        ib = [rj["bones"].index(b) for b in common]
        rep[name] = {"bones_compared": len(common), "bone_head_max_dev_m": float(np.abs(R["head"][:, ib] - I["head"][:, ia]).max()),
                     "bone_tail_max_dev_m": float(np.abs(R["tail"][:, ib] - I["tail"][:, ia]).max()),
                     "vertex_max_dev_m": float(np.abs(R["vertices"] - I["vertices"]).max()) if "vertices" in R.files and "vertices" in I.files and R["vertices"].shape == I["vertices"].shape else None,
                     "fps": rj["fps"], "frame_range": rj["frame_range"], "meshes": rj["meshes"], "vertex_groups": rj["vertex_groups"],
                     "action": rj["action"], **{k: rj[k] for k in ("bind_method", "imported_armature_bones", "target_bones_missing_in_animation",
                                                                    "rest_matrix_max_dev_m") if k in rj}}
    Nv = np.load(d / "re_bound_naive.npz")
    nb = list(Nv["bones"])
    common = [b for b in nb if b in ins["bones"]]
    rep["re_bound"]["naive_action_assignment_bone_head_max_dev_m"] = float(np.abs(Nv["head"][:, [nb.index(b) for b in common]] - I["head"][:, [ins["bones"].index(b) for b in common]]).max())
    rep["export"] = json.loads((d / "export.json").read_text())
    # Blender readback vs Python FK of the keyed values (bone vectors, rotation-invariant to the world placement)
    H, Tl, obj = python_fk_world(cid, g, fr)
    bones = ins["bones"]
    dev = 0.0
    rq = np.asarray(rep["build"]["rig"]["rest_rotation_wxyz"])
    from hmr_native.rotation import xyzw_to_matrix as q2m
    Rq = q2m(np.array([rq[1], rq[2], rq[3], rq[0]])[None])[0]
    sc = float(rep["build"]["rig"]["scale"][0])
    for j, b in enumerate(bones):
        if b in H:
            vb = I["tail"][:, j] - I["head"][:, j]
            vp = np.einsum("ij,tjk,tk->ti", Rq, obj, Tl[b] - H[b]) * sc
            dev = max(dev, float(np.abs(vb - vp).max()))
    rep["blender_vs_python_bone_vector_max_m"] = dev
    tol = {"blender_vs_python": 1e-4, "reimport_bone": 1e-3}
    rep["pass"] = {"blender_vs_python": dev <= tol["blender_vs_python"],
                   "reimport_skinned": rep["re_skinned"]["bone_head_max_dev_m"] <= tol["reimport_bone"] and rep["re_skinned"]["bone_tail_max_dev_m"] <= tol["reimport_bone"] and bool(rep["re_skinned"]["meshes"]),
                   "reimport_bound": rep["re_bound"]["bone_head_max_dev_m"] <= tol["reimport_bone"] and rep["re_bound"]["bone_tail_max_dev_m"] <= tol["reimport_bone"] and bool(rep["re_bound"]["meshes"])}
    (d / "stage0.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps({k: rep[k] for k in ("pass", "blender_vs_python_bone_vector_max_m", "mesh_strain_p99_max")}, indent=1),
          json.dumps({k: {kk: vv for kk, vv in rep[k].items() if kk.endswith("_m")} for k in ("re_skinned", "re_bound", "re_skinned_s0", "re_bound_s0")}, indent=1))


# ------------------------------------------------------------------------------------------------- render ------
PANELS = (("Ai", "A  HMR 2.0b"), ("Bi", "B  HMR 2.0b + W158-B"), ("C30", "C  WHAM native"), ("Di", "D  HMR 2.0b + A1 smoothing"))
SIZE = 480


def views(cid, rq_wxyz, centre):
    """Camera views in world space: the 3DPW source camera direction (via the rig alignment and the rest binding),
    its side (+90 deg about up) and a 3/4 perspective (45 deg, 20 deg elevation).  The character is not translated."""
    from hmr_native.rotation import xyzw_to_matrix as q2m
    _, A = TR.rig_alignment()
    w, x, y, z = rq_wxyz
    Rq = q2m(np.array([[x, y, z, w]]))[0]
    fwd = Rq @ A @ np.array([0.0, 1.0, 0.0])          # canonical camera forward (CV +z)
    up = Rq @ A @ np.array([0.0, 0.0, 1.0])           # canonical camera up (CV -y)
    fwd, up = fwd / np.linalg.norm(fwd), up / np.linalg.norm(up)

    def rot(v, ang):
        a = np.radians(ang)
        return v * np.cos(a) + np.cross(up, v) * np.sin(a) + up * (up @ v) * (1 - np.cos(a))
    q34 = rot(fwd, 45.0)
    q34 = q34 * np.cos(np.radians(20)) - up * np.sin(np.radians(20))
    out = [{"name": "src", "direction": fwd.tolist(), "up": up.tolist(), "centre": centre, "distance": 5.2}]
    if cid != clips()[0]["clip_id"]:
        out += [{"name": "side", "direction": rot(fwd, 90.0).tolist(), "up": up.tolist(), "centre": centre, "distance": 5.2},
                {"name": "q34", "direction": (q34 / np.linalg.norm(q34)).tolist(), "up": up.tolist(), "centre": centre, "distance": 5.2}]
    return out


DIAG_CLIPS = (1, 7, 8)     # GT reference rig (G30) rendered ONLY for a separate diagnostic video (never in primary videos)


def _groups(ci):
    return list(GROUPS_DISPLAY) + (["A6", "B6"] if ci == 1 else []) + (["G30"] if ci in DIAG_CLIPS else [])


def cmd_build(a):
    for ci, c in enumerate(clips()):
        for g in _groups(ci):
            if load(c["clip_id"], g) is not None:
                build_one(c["clip_id"], g)
                print("built", c["clip_id"], g, flush=True)


def cmd_render(a):
    only = set(a.clips.split(",")) if a.clips else None
    for ci, c in enumerate(clips()):
        cid = c["clip_id"]
        if only and cid not in only:
            continue
        for g in _groups(ci):
            st = load(cid, g)
            if st is None:
                continue
            d = OUT / "render" / cid / g
            if (d / "render_report.json").exists():
                continue
            if d.exists():
                import shutil
                shutil.rmtree(d)
            b = json.loads((OUT / "actions" / cid / f"{g}_build.json").read_text())
            rig = b["rig"]
            centre = [0.0, 0.0, 0.95]
            fr = st.arrays["source_frame"]
            vs = views(cid, rig["rest_rotation_wxyz"], centre)
            jobs = {"size": SIZE, "lens": 50, "grid_location": [0.0, 0.0, 0.0],
                    "views": vs[:1] if g == "G30" else vs,
                    "frames": [int(f - fr[0] + 1) for f in range(int(fr[0]), int(fr[-1]) + 1)]}
            jp = OUT / "actions" / cid / f"{g}_render_jobs.json"
            jp.write_text(json.dumps(jobs))
            blender("render", OUT / "actions" / cid / f"{g}_render.log", blend=OUT / "actions" / cid / f"{g}.blend", jobs=jp, out_dir=d)
            print("rendered", cid, g, flush=True)


DIAG_GT_PANELS = (("G30", "GT reference rig (DIAGNOSTIC)"),) + PANELS
STEPPED_PANELS = (("A6", "A  6 fps keys, STEPPED"), ("B6", "B  6 fps keys, STEPPED"), ("Ai", "A  slerp display"), ("Bi", "B  slerp display"))
RATE = {"C30": "30 fps keys", "G30": "3DPW reference, 30 fps", "A6": "constant between keys", "B6": "constant between keys"}


def _video(cid, lo, hi, view, panels, path, title):
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 18)
    small = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 14)
    cover, present, held = {}, {}, {}
    for g, _ in panels:
        st = load(cid, g)
        cover[g] = (int(st.arrays["source_frame"][0]), int(st.arrays["source_frame"][-1])) if st is not None else None
        if st is None:
            continue
        # stepped groups are SHOWN between keys (CONSTANT hold is the point of that diagnostic)
        present[g] = set(range(cover[g][0], cover[g][1] + 1)) if g in ("A6", "B6") else set(int(f) for f in st.arrays["source_frame"])
        if g.endswith("i"):                       # recompute the declared display flags from the keyed state
            kf = load(cid, g[0] + "6").arrays["source_frame"]
            out = np.arange(cover[g][0], cover[g][1] + 1)
            _, fl = K.slerp_resample(kf, np.broadcast_to(np.eye(3), (len(kf), 3, 3)), out, 15)
            held[g] = set(int(f) for f, x in zip(out, fl) if x == 2)
    W_, H_ = SIZE * (len(panels) + 1), SIZE + 64
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), 30.0, (W_, H_))
    if not vw.isOpened():
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W_, H_))
    missing = 0
    for f in range(lo, hi + 1):
        canvas = Image.new("RGB", (W_, H_), (24, 24, 26))
        dr = ImageDraw.Draw(canvas)
        crop = OUT / "crops" / cid / f"f{f:05d}.jpg"
        if crop.exists():
            canvas.paste(Image.open(crop).resize((SIZE, SIZE)), (0, 56))
        dr.text((8, 4), "Source (3DPW, 30 fps)", font=font, fill=(255, 255, 255))
        for k, (g, label) in enumerate(panels, start=1):
            x0 = SIZE * k
            cv_ = cover[g]
            dr.text((x0 + 8, 4), label, font=font, fill=(255, 255, 255))
            dr.text((x0 + 8, 30), RATE.get(g, "6 fps keys, slerp display"), font=small, fill=(180, 180, 180))
            if cv_ is None or f not in present[g]:
                msg = "NOT RUN" if cv_ is None else ("NO DATA (track gap)" if cv_[0] <= f <= cv_[1] else "NO DATA")
                dr.text((x0 + SIZE // 2 - 70, SIZE // 2 + 40), msg, font=font, fill=(200, 120, 120))
                continue
            if f in held.get(g, ()):
                dr.text((x0 + SIZE - 190, 30), "HELD (key gap > 0.5 s)", font=small, fill=(230, 170, 90))
            png = OUT / "render" / cid / g / f"{view}_{f - cv_[0] + 1:05d}.png"
            if png.exists():
                canvas.paste(Image.open(png).convert("RGB"), (x0, 56))
            else:
                missing += 1
        dr.text((8, H_ - 26), f"{title}   {cid}  view={view}  native frame {f}  t={f / 30:.2f}s  (30 fps playback = real time)",
                font=small, fill=(230, 230, 230))
        vw.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
    vw.release()
    if missing:
        raise RuntimeError(f"{path.name}: {missing} expected renders missing")
    print("video", path.name, flush=True)


def cmd_compose(a):
    vdir = OUT / "videos"
    vdir.mkdir(exist_ok=True)
    for ci, c in enumerate(clips()):
        cid = c["clip_id"]
        lo, hi = c["interval"]
        vnames = [v["name"] for v in json.loads((OUT / "actions" / cid / "Ai_render_jobs.json").read_text())["views"]]
        todo = [(v, PANELS, vdir / f"{cid}_{v}.mp4", "PRIMARY") for v in vnames]
        if ci in DIAG_CLIPS:
            todo.append(("src", DIAG_GT_PANELS, vdir / "diagnostics" / f"{cid}_src_GT_DIAGNOSTIC.mp4", "DIAGNOSTIC (GT)"))
        if ci == 1:
            todo.append(("src", STEPPED_PANELS, vdir / "diagnostics" / f"{cid}_src_STEPPED_vs_SLERP.mp4", "DIAGNOSTIC (sampling)"))
        for view, panels, path, title in todo:
            path.parent.mkdir(exist_ok=True)
            if not path.exists():
                _video(cid, lo, hi, view, panels, path, title)


REVIEW_SET = (0, 1, 4, 8, 10)        # clip indices whose animations are exported as downloadable assets (declared below)


def _cmp_npz(a_npz, b_npz, a_bones, b_bones):
    A_, B_ = np.load(a_npz), np.load(b_npz)
    common = [b for b in b_bones if b in a_bones]
    ia, ib = [a_bones.index(b) for b in common], [b_bones.index(b) for b in common]
    out = {"bones_compared": len(common), "bone_head_max_dev_m": float(np.abs(B_["head"][:, ib] - A_["head"][:, ia]).max()),
           "bone_tail_max_dev_m": float(np.abs(B_["tail"][:, ib] - A_["tail"][:, ia]).max())}
    if "vertices" in A_.files and "vertices" in B_.files and A_["vertices"].shape == B_["vertices"].shape:
        out["vertex_max_dev_m"] = float(np.abs(A_["vertices"] - B_["vertices"]).max())
    return out


def cmd_check(a):
    """Rig integrity on the real Skeletal Mesh for every clip x displayed group (and the stepped k01 diagnostics):
    evaluated-skin edge strain / collapsed triangles over EVERY displayed frame; for the review set additionally the
    export (existing armature-only exporter + skinned FBX) -> stock re-import -> bone + vertex deviation."""
    only = set(a.clips.split(",")) if a.clips else None
    res_p = OUT / "check.json"
    res = json.loads(res_p.read_text()) if res_p.exists() else {}
    for ci, c in enumerate(clips()):
        cid = c["clip_id"]
        if only and cid not in only:
            continue
        groups = list(GROUPS_DISPLAY) + (["A6", "B6"] if ci == 1 else []) + (["G30"] if ci in DIAG_CLIPS else [])
        for g in groups:
            key = f"{cid}/{g}"
            if key in res or load(cid, g) is None:
                continue
            d = OUT / "check" / cid / g
            d.mkdir(parents=True, exist_ok=True)
            st = load(cid, g)
            fr = st.arrays["source_frame"]
            frames = [int(f - fr[0] + 1) for f in fr]          # every keyed frame (= every displayed frame for i/C30)
            (d / "frames.json").write_text(json.dumps(frames))
            blend = OUT / "actions" / cid / f"{g}.blend"
            want_v = "1" if ci in REVIEW_SET else "0"
            t0 = time.time()
            blender("inspect", d / "inspect.log", blend=blend, frames=d / "frames.json", out_npz=d / "inspect.npz", report=d / "inspect.json", vertices=want_v)
            ins = json.loads((d / "inspect.json").read_text())
            m = ins["mesh"]
            r = {"frames": len(frames), "edge_strain_p99_max": float(max(x["edge_strain_p99"] for x in m)),
                 "edge_strain_max": float(max(x["edge_strain_max"] for x in m)),
                 "frames_with_edges_strain_gt_0.3": int(sum(x["edges_strain_gt_0.3"] > 0 for x in m)),
                 "frames_with_tri_area_ratio_lt_0.25": int(sum(x["tri_area_ratio_lt_0.25"] > 0 for x in m)),
                 "frames_with_tri_area_ratio_gt_4": int(sum(x["tri_area_ratio_gt_4"] > 0 for x in m)),
                 "inspect_s": time.time() - t0}
            if ci in REVIEW_SET and g in GROUPS_DISPLAY:
                adir = OUT / "assets" / cid
                adir.mkdir(parents=True, exist_ok=True)
                fa, fs = adir / f"{g}_anim_only.fbx", adir / f"{g}_skinned.fbx"
                if not fs.exists():
                    blender("export", d / "export.log", blend=blend, fbx_anim=fa, fbx_skinned=fs, report=d / "export.json")
                blender("reimport", d / "re_skinned.log", fbx=fs, frames=d / "frames.json", out_npz=d / "re_skinned.npz",
                        report=d / "re_skinned.json", vertices="1")
                blender("reimport", d / "re_bound.log", fbx=fa, bind_to=TR.BASERIG_FBX, frames=d / "frames.json",
                        out_npz=d / "re_bound.npz", report=d / "re_bound.json", vertices="1")
                fa0, fs0 = adir / f"{g}_anim_only_simplify0.fbx", adir / f"{g}_skinned_simplify0.fbx"
                if not fs0.exists():
                    blender("export", d / "export_s0.log", blend=blend, fbx_anim=fa0, fbx_skinned=fs0, report=d / "export_s0.json", simplify="0")
                blender("reimport", d / "re_skinned_s0.log", fbx=fs0, frames=d / "frames.json", out_npz=d / "re_skinned_s0.npz",
                        report=d / "re_skinned_s0.json", vertices="1")
                for name in ("re_skinned", "re_bound", "re_skinned_s0"):
                    rj = json.loads((d / f"{name}.json").read_text())
                    r[name] = dict(_cmp_npz(d / "inspect.npz", d / f"{name}.npz", ins["bones"], rj["bones"]),
                                   fps=rj["fps"], frame_range=rj["frame_range"], meshes=rj["meshes"])
                r["export"] = json.loads((d / "export.json").read_text())
            res[key] = r
            res_p.write_text(json.dumps(res, indent=1))
            print("checked", key, {k: v for k, v in r.items() if not isinstance(v, dict)}, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("transfer", "smoke", "build", "render", "compose", "check"))
    ap.add_argument("--clips", default="")
    a = ap.parse_args()
    {"transfer": cmd_transfer, "smoke": cmd_smoke, "build": cmd_build, "render": cmd_render, "compose": cmd_compose,
     "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
