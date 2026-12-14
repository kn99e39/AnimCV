"""W150 server instruments (vislab70 CPU; licensed SMPL model and 3DPW never leave the server).

  groupb   Group B: prospectively chosen W146B clips (frozen WHAM; no inference).  Consolidated WHAM adapter
           (hmr_native.backends.wham.track_to_state) -> state; 3DPW reference -> state; full + matched transfer of
           both; source fidelity, reference accuracy, reversibility, elbow hinge on reference motion, consolidation
           identity vs scripts/w149_transfer, B (W146B adapter) comparison; one contiguous WHAM-span state per clip
           for local Blender Actions.  Aggregate JSON + private per-row arrays.
  fresh    Group C evaluation AFTER the fresh `python -m hmr_native reconstruct`: evaluation-only association of
           the pipeline's subject to 3DPW actor 0, same metrics as Group B, reconstruction context (MPJPE /
           PA-MPJPE) and diagnostic skeleton renders (native WHAM vs reference) for review.
  review   private review material (user_eval only): downscaled source frames + Group B window skeletons.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]

from hmr_native import state as S  # noqa: E402
from hmr_native import transfer as TR  # noqa: E402
from hmr_native.backends.wham import WhamBackend  # noqa: E402
from hmr_native.profiles import SCOPES  # noqa: E402
from hmr_native.rotation import geodesic_deg, matrix_to_quat_wxyz, rotvec_to_matrix, swing_twist, vector_angle_deg, xyzw_to_matrix  # noqa: E402
from hmr_native.skeleton import SMPL24, rest_offsets_from_joints  # noqa: E402

W146A = Path("/home/nd/animcv-w146a.AH3KSpVl")
W146B = Path("/ssd/nd/animcv-w146b.BUyoeMHV")
RAW = Path("/ssd/nd/animcv-data/datasets/3dpw")
SMPL_PATH = W146A / "inbox/basicModel_neutral_lbs_10_207_0_v1.0.0.pkl"
DECL_SHA = "04d15eafd0eca17d7b7c6a09852d3164f638a604e5fd3556841571068471b161"
GROUP_B = ["c02_downtown_rampAndStairs_00", "c03_downtown_runForBus_00", "c05_downtown_sitOnStairs_00", "c06_downtown_walking_00"]
LIMBS = ["thigh_l", "calf_l", "thigh_r", "calf_r", "upperarm_l", "lowerarm_l", "upperarm_r", "lowerarm_r"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def model():
    from smplx import SMPL
    if sha(SMPL_PATH) != "98e65c74ad9b998783132f00880d1025a8d64b158e040e6ef13a557e5098bc42":
        raise SystemExit("STOP: SMPL identity")
    return SMPL(str(SMPL_PATH), gender="neutral", create_transl=False).eval()


def reference_state(raw, ref, actor, frames):
    """3DPW reference (official IMU+video fitted SMPL) for the given native frames -> common state (camera axes)."""
    frames = np.asarray(frames, int)
    A_ = ref.actors[actor]
    pose = np.asarray(raw["poses"][actor], float)[frames]
    L = rotvec_to_matrix(pose.reshape(-1, 24, 3))
    Rwc = A_["Rwc"][frames]
    root = Rwc @ L[:, 0]
    jw = np.asarray(raw["jointPositions"][actor], float).reshape(-1, 24, 3)[frames]
    Gw = np.zeros((len(frames), 24, 3, 3))
    Gw[:, 0] = L[:, 0]
    for k in range(1, 24):
        Gw[:, k] = Gw[:, SMPL24.parents[k]] @ L[:, k]
    off = rest_offsets_from_joints(SMPL24.parents, Gw, jw)
    jcv = A_["jcv"][frames]
    fs = {k: S.field_status(True, "OBSERVED", "3DPW official reference (IMU + video fitted SMPL); EVALUATION ONLY")
          for k in ("root_orientation", "local_rotation", "joints", "translation")}
    fs["global_rotation"] = S.field_status(True, "DERIVED")
    fs["rest_offsets"] = S.field_status(True, "DERIVED", "from reference rotations + joints (gender-specific SMPL)")
    return S.build(skeleton=SMPL24, source={"dataset": "3DPW TEST", "sequence": raw["sequence"]}, subject={"actor": int(actor)}, fps=30.0,
                   frames=frames, root=root, local=L[:, 1:], joints=jcv, rest_offsets=off, translation=jcv[:, 0],
                   coordinates={"root": "3DPW camera, OpenCV axes", "joints": "3DPW camera, OpenCV axes"}, field_status_=fs,
                   provenance={"reference": "3DPW", "use": "evaluation only"})


def poses(st, rig, A, prof):
    res = TR.transfer(st, rig, A, prof, continuity=False)
    basis = {c: xyzw_to_matrix(np.asarray(res.values[c])) for c in prof.channels if c != "__object__"}
    P, _, _ = TR.armature_fk(rig, basis, T=st.frames)
    return res, P


def segment_dirs(st, A, prof):
    """Pelvis-relative native segment directions (armature axes) from the state's own joints."""
    M = A @ TR.BODY_AXES["smpl24_v1"].T
    G0 = st.arrays["global_rotation"][:, 0]
    J = st.arrays["joints"]
    out = {}
    for b, j, c in prof.bones:
        if c is None:
            continue
        k, ch = SMPL24.index(j), SMPL24.index(c)
        out[b] = np.einsum("ij,tkj,tk->ti", M, G0, J[:, ch] - J[:, k])
    return out


def hinge_on_reference(st_g, rig, A):
    """Hinge component of the REFERENCE elbow/knee motion (angle about the native hinge axis) re-applied as a pure hinge:
    off-axis angle of the rig distal-bone rotation vs the rig's posed hinge (per row)."""
    prof = SCOPES["full"]
    out = {}
    for joint, prox, dist in (("left_elbow", "upperarm_l", "lowerarm_l"), ("right_elbow", "upperarm_r", "lowerarm_r"),
                              ("left_knee", "thigh_l", "calf_l"), ("right_knee", "thigh_r", "calf_r")):
        k = SMPL24.index(joint)
        h = np.asarray(SMPL24.hinge_axis(joint))
        q = matrix_to_quat_wxyz(st_g.arrays["local_rotation"][:, k - 1])
        theta = 2 * np.arctan2(q[:, 1:] @ h, q[:, 0])
        offs = []
        variants = []
        for th in (theta, np.full_like(theta, np.radians(1.0))):
            a = {kk: v.copy() for kk, v in st_g.arrays.items()}
            a["local_rotation"][:, k - 1] = rotvec_to_matrix(h[None] * th[:, None])
            st = S.HumanMotionState(st_g.meta, a)
            st.arrays["global_rotation"] = S.globals_from_locals(SMPL24.parents, a["root_orientation"], a["local_rotation"])
            variants.append(poses(st, rig, A, prof)[1])
        P1, P0 = variants
        E = P1[dist] @ np.linalg.inv(P0[dist])
        from hmr_native.rotation import matrix_to_rotvec
        rv = matrix_to_rotvec(E)
        n_rig = np.cross(rig.bones[prox]["R"][:, 1], rig.bones[dist]["R"][:, 1])
        n_posed = P1[prox] @ np.linalg.inv(rig.bones[prox]["R"]) @ n_rig
        big = np.abs(np.degrees(theta) - 1.0) > 5.0
        ang = vector_angle_deg(rv[big], n_posed[big])
        ang = np.minimum(ang, 180 - ang)
        out[joint] = {"rows": int(big.sum()), "off_hinge_max_deg": float(ang.max()) if big.any() else None,
                      "off_hinge_median_deg": float(np.median(ang)) if big.any() else None,
                      "reference_hinge_angle_deg_range": [float(np.degrees(theta).min()), float(np.degrees(theta).max())]}
    return out


def evaluate(st_w, st_g, rig, A, clusters=None):
    rep, arrays = {}, {}
    for scope in ("full", "matched"):
        prof = SCOPES[scope]
        rw, Pw = poses(st_w, rig, A, prof)
        rg, Pg = poses(st_g, rig, A, prof)
        dw, dg = segment_dirs(st_w, A, prof), segment_dirs(st_g, A, prof)
        bones = {}
        for b, _, _ in prof.bones:
            d, tw, full = swing_twist(Pg[b], Pw[b])
            e = {"C_w_vs_C_g": {"direction_median": float(np.median(d)), "direction_p90": float(np.percentile(d, 90)),
                                "twist_abs_median": float(np.median(np.abs(tw))), "full_median": float(np.median(full)),
                                "full_p90": float(np.percentile(full, 90))}}
            if b in dw:
                e["fidelity_w_max_deg"] = float(vector_angle_deg(Pw[b][:, :, 1], dw[b]).max())
                e["fidelity_g_max_deg"] = float(vector_angle_deg(Pg[b][:, :, 1], dg[b]).max())
            bones[b] = e
            arrays[f"{scope}_{b}_full"] = full
            arrays[f"{scope}_{b}_dir"] = d
            arrays[f"{scope}_{b}_twist"] = tw
        rec = []
        for st, r in ((st_w, rw), (st_g, rg)):
            Q = r.Q
            got = TR.recover_native(r, rig, prof, st)
            rec.append(max(float(geodesic_deg(got[b], Q[:, SMPL24.index(j)]).max()) for b, j, _ in prof.bones))
        rep[scope] = {"bones": bones, "all_finite": bool(all(np.isfinite(np.asarray(v)).all() for r in (rw, rg) for v in r.values.values())),
                      "fidelity_w_max_deg": max(e.get("fidelity_w_max_deg", 0) for e in bones.values()),
                      "fidelity_g_max_deg": max(e.get("fidelity_g_max_deg", 0) for e in bones.values()),
                      "reversibility_max_deg": max(rec)}
        if scope == "full":
            limb = [b for b in LIMBS if b in bones]
            rep[scope]["pooled_limbs_C_w_vs_C_g"] = {k: float(np.median(np.concatenate([arrays[f"full_{b}_{k}"] if k != "twist" else np.abs(arrays[f"full_{b}_twist"]) for b in limb])))
                                                     for k in ("full", "dir", "twist")}
            rep[scope]["values_w"] = rw.values
    return rep, arrays


def consolidation_identity(st, rig_none, A):
    """Consolidated transfer (rest none) vs the W149 experimental transfer on the same native state."""
    import w149_transfer as W149
    old_state = {"global_rotation_cv": st.arrays["global_rotation"], "root_orientation_cv": st.arrays["root_orientation"],
                 "rest_offsets_m": st.arrays["rest_offsets"]}
    old_rig = W149.load_rig()
    out = {}
    for scope, mapping in (("matched", W149.MATCHED), ("full", W149.FULL)):
        v_old, _ = W149.transfer(old_state, old_rig, A, mapping)
        new = TR.transfer(st, rig_none, A, SCOPES[scope])
        out[scope] = max(float(np.abs(np.asarray(new.values[c]) - np.asarray(v_old[c])).max()) for c in v_old)
    return out


def b_values_rows(st_w):
    """Historical W146B joint-derived adapter (matched channels) on the WHAM rows, for comparison only."""
    import w121_independent_transfer as W121
    import w149_native as N
    from motion.torso_frame import torso_frames
    rc = W121.rig_ctx()
    j17 = S_canon17(st_w.arrays["joints"])
    Rp = TR.CV_TO_CANON @ st_w.arrays["root_orientation"] @ TR.BODY_AXES["smpl24_v1"]
    vals, ok = [], []
    for k in range(st_w.frames):
        Rt = torso_frames(j17[k])[0]
        v = N.b_values(j17[k], Rp[k], Rt, rc) if Rt is not None else None
        ok.append(v is not None)
        vals.append([np.asarray(v[c], float) for c in SCOPES["matched"].channels] if v is not None else [np.full(4, np.nan)] * 8)
    return np.asarray(vals), np.asarray(ok)


SMPL24_TO_17 = (0, 1, 4, 7, 2, 5, 8, 3, 9, 12, 15, 16, 18, 20, 17, 19, 21)


def S_canon17(j24):
    j = np.asarray(j24, float)[..., SMPL24_TO_17, :] @ TR.CV_TO_CANON.T
    return j - j[..., :1, :]


def b_comparison(st_w, st_g, rig, A):
    vals, ok = b_values_rows(st_w)
    prof = SCOPES["matched"]
    basis = {c: xyzw_to_matrix(vals[ok][:, i]) for i, c in enumerate(prof.channels) if c != "__object__"}
    Pb, _, _ = TR.armature_fk(rig, basis, T=int(ok.sum()))
    _, Pg = poses(st_g.subset(st_g.arrays["source_frame"][ok]), rig, A, prof)
    _, Pw = poses(st_w.subset(st_w.arrays["source_frame"][ok]), rig, A, prof)
    out = {"rows_supported": int(ok.sum()), "rows_total": int(len(ok))}
    for b in ("thigh_l", "calf_l", "thigh_r", "calf_r", "upperarm_l", "lowerarm_l"):
        out[b] = {"B_w_full_median": float(np.median(swing_twist(Pg[b], Pb[b])[2])), "C_w_full_median": float(np.median(swing_twist(Pg[b], Pw[b])[2])),
                  "B_w_twist_abs_median": float(np.median(np.abs(swing_twist(Pg[b], Pb[b])[1]))),
                  "C_w_twist_abs_median": float(np.median(np.abs(swing_twist(Pg[b], Pw[b])[1])))}
    return out


def mpjpe(st_w, st_g):
    import w146b_core as core
    jw, jg = st_w.arrays["joints"], st_g.arrays["joints"]
    m = np.linalg.norm((jw - jw[:, :1]) - (jg - jg[:, :1]), axis=-1).mean(1) * 1000
    pa = np.array([core.pa_mpjpe_mm(a, b) for a, b in zip(jw, jg)])
    return {"mpjpe_pelvis_aligned_mm_median": float(np.median(m)), "pa_mpjpe_mm_median": float(np.median(pa))}


# ------------------------------------------------------------------------------------------------------ groupb ---
def cmd_groupb(a):
    import joblib
    import w146b_core as core
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    rows = json.loads((W146B / "phase4/rows.json").read_text())
    pop = {c["clip_id"]: c for c in json.loads((W146B / "phase2/w146b_population.json").read_text())["clips"]}
    smpl = model()
    rig, rig_none = TR.load_rig(TR.BASERIG_REST_JSON, "polar"), TR.load_rig(TR.BASERIG_REST_JSON, "none")
    al, A = TR.rig_alignment()
    rep = {"schema": "animcv_w150_groupB_v1", "declaration_sha256": DECL_SHA, "rest_projection": "polar", "clips": {}}
    for cid in GROUP_B:
        clip = pop[cid]
        sel = [r for r in rows if r["clip_id"] == cid and r["reference_valid"] and r.get("wham_track") is not None]
        raw = pickle.load(open(RAW / "sequenceFiles/test" / f"{clip['sequence']}.pkl", "rb"), encoding="latin1")
        ref = core.Reference3DPW(RAW / "sequenceFiles/test" / f"{clip['sequence']}.pkl")
        wout = joblib.load(W146B / "phase3/run" / cid / cid / "wham_output.pkl")
        first = clip["input_frames"][0]
        crep, per_arrays = {"rows": len(sel), "sequence": clip["sequence"], "tracks": {}}, {}
        by = {}
        for r in sel:
            by.setdefault((int(r["sequence_id"].split("actor")[-1]), int(r["wham_track"])), []).append(int(r["frame"]))
        for (actor, tid), frames in sorted(by.items()):
            frames = sorted(frames)
            st_w = WhamBackend.track_to_state(wout[tid], smpl, frames=frames, frame_offset=first, source={"clip": cid},
                                              subject={"upstream_track_id": tid}, provenance={"backend": "wham", "frozen": "W146B phase3"})
            st_w.validate()
            fr = st_w.arrays["source_frame"]
            st_g = reference_state(raw, ref, actor, fr)
            ev, arr = evaluate(st_w, st_g, rig, A)
            key = f"actor{actor}_track{tid}"
            ev["full"].pop("values_w")
            crep["tracks"][key] = {"rows": int(len(fr)), "eval": ev, "hinge_on_reference": hinge_on_reference(st_g, rig, A),
                                   "consolidation_vs_W149_transfer_max_abs": consolidation_identity(st_w, rig_none, A),
                                   "polar_vs_none_channel_max_deg": max(float(geodesic_deg(xyzw_to_matrix(np.asarray(TR.transfer(st_w, rig, A, SCOPES['full']).values[c])),
                                                                                           xyzw_to_matrix(np.asarray(TR.transfer(st_w, rig_none, A, SCOPES['full']).values[c]))).max())
                                                                        for c in SCOPES["full"].channels),
                                   "B_comparison_matched": b_comparison(st_w, st_g, rig, A), "reconstruction_context": mpjpe(st_w, st_g),
                                   "native_fk_max_m": st_w.meta["numerical_validity"]["native_fk_reproduces_joints_max_m"]}
            per_arrays.update({f"{key}/{k}": v for k, v in arr.items()})
            per_arrays[f"{key}/frames"] = fr
        # contiguous WHAM span for the clip's main (most rows) track -> state for a local Blender Action
        (actor, tid), frames = max(by.items(), key=lambda kv: len(kv[1]))
        span = list(range(min(frames), max(frames) + 1))
        st_span = WhamBackend.track_to_state(wout[tid], smpl, frames=span, frame_offset=first, out_dir=out / cid / "state",
                                             source={"dataset": "3DPW TEST", "sequence": clip["sequence"], "clip": cid,
                                                     "frozen_wham": "W146B phase3"},
                                             subject={"upstream_track_id": tid, "evaluation_actor": actor},
                                             provenance={"backend": "wham", "frozen": "W146B phase3 (no new inference)",
                                                         "pkl_sha256": sha(W146B / "phase3/run" / cid / cid / "wham_output.pkl")})
        crep["action_span"] = {"track": tid, "actor": actor, "frames": [span[0], span[-1]], "count": st_span.frames,
                               "state_arrays_sha256": S.save(st_span, out / cid / "state")}
        np.savez(out / cid / "rows.npz", **{k.replace("/", "__"): v for k, v in per_arrays.items()})
        rep["clips"][cid] = crep
        print(cid, len(sel), flush=True)
    (out / "groupB.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(summary(rep), indent=1))


def summary(rep):
    s = {}
    for cid, c in rep["clips"].items():
        for k, t in c["tracks"].items():
            s[f"{cid}/{k}"] = {"rows": t["rows"], "fid_w": t["eval"]["full"]["fidelity_w_max_deg"], "fid_g": t["eval"]["full"]["fidelity_g_max_deg"],
                               "rev": t["eval"]["full"]["reversibility_max_deg"], "pooled": t["eval"]["full"]["pooled_limbs_C_w_vs_C_g"],
                               "cons": t["consolidation_vs_W149_transfer_max_abs"], "hinge": {j: v["off_hinge_max_deg"] for j, v in t["hinge_on_reference"].items()}}
    return s


# ------------------------------------------------------------------------------------------------------ fresh ---
def cmd_fresh(a):
    import joblib
    import w146b_core as core
    import w146b_evaluate as EV
    run = Path(a.run)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    rec = json.loads((run / "reconstruct.json").read_text())
    st = S.load(run / "state")
    native = json.loads((run / "native/native_output.json").read_text())
    seq = "outdoors_fencing_01"
    raw = pickle.load(open(RAW / "sequenceFiles/test" / f"{seq}.pkl", "rb"), encoding="latin1")
    ref = core.Reference3DPW(RAW / "sequenceFiles/test" / f"{seq}.pkl")
    trk = joblib.load(Path(native["directory"]) / native["provenance"]["pkl"].replace("wham_output.pkl", "tracking_results.pth"))
    keypoints = {int(t): dict(zip(np.asarray(v["frame_id"], int).tolist(), np.asarray(v["keypoints"], float))) for t, v in trk.items()}
    clip = {"scored_interval": [0, 449], "rows": [{"actor": 0}]}
    assoc = EV.associate(ref, clip, keypoints)[0]
    tid = st.meta["subject"]["upstream_track_id"]
    frames = st.arrays["source_frame"]
    matched = np.array([assoc.get(int(f)) == tid for f in frames])
    valid = np.array([bool(ref.actors[0]["valid"][int(f)]) for f in frames])
    keep = frames[matched & valid]
    rep = {"schema": "animcv_w150_fresh_eval_v1", "declaration_sha256": DECL_SHA, "reconstruct": rec,
           "native_tracks": native["tracks"], "selected_track": tid,
           "association": {"state_frames": int(len(frames)), "reference_valid": int(valid.sum()), "associated_to_actor0": int(matched.sum()),
                           "evaluated": int(len(keep)), "other_tracks_assigned": sorted({v for v in assoc.values() if v is not None and v != tid})}}
    if len(keep):
        st_w = st.subset(keep)
        st_g = reference_state(raw, ref, 0, keep)
        rig = TR.load_rig(TR.BASERIG_REST_JSON, "polar")
        al, A = TR.rig_alignment()
        ev, arr = evaluate(st_w, st_g, rig, A)
        ev["full"].pop("values_w")
        rep["eval"] = ev
        rep["hinge_on_reference"] = hinge_on_reference(st_g, rig, A)
        rep["B_comparison_matched"] = b_comparison(st_w, st_g, rig, A)
        rep["reconstruction_context"] = mpjpe(st_w, st_g)
        np.savez(out / "rows.npz", frames=keep, **arr)
        np.savez(out / "skeletons.npz", frames=keep, native=st_w.arrays["joints"], reference=st_g.arrays["joints"])
        render_skeletons(out, keep, st_w.arrays["joints"], st_g.arrays["joints"])
    (out / "fresh_eval.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("eval", "reconstruct")}, indent=1, default=float))
    if "eval" in rep:
        print(json.dumps({s: {k: rep["eval"][s][k] for k in rep["eval"][s] if k != "bones"} for s in rep["eval"]}, indent=1, default=float))


EDGES = [(k, p) for k, p in enumerate(SMPL24.parents) if p >= 0]


def render_skeletons(out, frames, native, reference):
    """Diagnostic: pelvis-centred camera-view (x right, -y up) and side (z depth) orthographic stick figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = out / "skeleton_frames"
    d.mkdir()
    for i, f in enumerate(frames):
        if f % 2:
            continue
        fig, ax = plt.subplots(1, 2, figsize=(6.4, 4.0))
        for J, c, lab in ((reference[i], "#2ca02c", "3DPW reference"), (native[i], "#d62728", "WHAM native")):
            J = J - J[0]
            for k, p in EDGES:
                ax[0].plot([J[k, 0], J[p, 0]], [-J[k, 1], -J[p, 1]], color=c, lw=2)
                ax[1].plot([J[k, 2], J[p, 2]], [-J[k, 1], -J[p, 1]], color=c, lw=2)
            ax[0].plot([], [], color=c, label=lab)
        for x, t in zip(ax, ("camera view (x right, up)", "side (depth right, up)")):
            x.set_xlim(-1.2, 1.2)
            x.set_ylim(-1.3, 1.1)
            x.set_aspect("equal")
            x.set_title(t, fontsize=8)
            x.grid(alpha=0.3)
        ax[0].legend(fontsize=7, loc="lower left")
        fig.suptitle(f"source frame {int(f)} - pelvis-centred, camera-relative (no world placement)", fontsize=8)
        fig.tight_layout()
        fig.savefig(d / f"skel_{int(f):04d}.png", dpi=80)
        plt.close(fig)


def review_window(first, last, n=60):
    """Prospective rule: the centred n-frame window of the Action span, starting on an even source frame."""
    lo = first + max(0, (last - first + 1 - n) // 2)
    lo += lo % 2
    return lo, min(last, lo + n - 1)


def cmd_review(a):
    """Private review material for user_eval only: downscaled source frames (every 2nd frame) for the fresh clip and
    the Group B review windows, plus native WHAM vs 3DPW reference skeletons for the Group B windows."""
    import cv2
    import w146b_core as core
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    gb = json.loads((Path(a.run) / "groupB.json").read_text())
    jobs = {"fresh": ("outdoors_fencing_01", 0, 449, None)}
    for cid in GROUP_B:
        sp = gb["clips"][cid]["action_span"]
        lo, hi = review_window(*sp["frames"])
        jobs[cid] = (gb["clips"][cid]["sequence"], lo, hi, sp)
    rep = {"schema": "animcv_w150_review_v1", "rule": "fresh: all frames; Group B: centred 60-frame window; every 2nd frame", "jobs": {}}
    for name, (seq, lo, hi, sp) in jobs.items():
        d = out / name / "source"
        d.mkdir(parents=True)
        frames = [f for f in range(lo, hi + 1) if f % 2 == 0]
        for f in frames:
            im = cv2.imread(str(RAW / "imageFiles" / seq / f"image_{f:05d}.jpg"))
            h = 360
            cv2.imwrite(str(d / f"src_{f:04d}.jpg"), cv2.resize(im, (int(round(im.shape[1] * h / im.shape[0])), h), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
        rep["jobs"][name] = {"sequence": seq, "frames": [lo, hi], "rendered_every": 2}
        if sp is None:
            continue
        st = S.load(Path(a.run) / name / "state")
        sf = st.arrays["source_frame"]
        sel = np.isin(sf, np.arange(lo, hi + 1))
        ref = core.Reference3DPW(RAW / "sequenceFiles/test" / f"{seq}.pkl")
        A_ = ref.actors[int(sp["actor"])]
        fr = sf[sel]
        refj = np.where(A_["valid"][fr][:, None, None], A_["jcv"][fr], np.nan)
        render_skeletons(out / name, fr, st.arrays["joints"][sel], refj)
        rep["jobs"][name].update({"actor": int(sp["actor"]), "track": int(sp["track"]), "reference_valid": int(A_["valid"][fr].sum()),
                                  "action_frames": [int(lo - sp["frames"][0] + 1), int(hi - sp["frames"][0] + 1)]})
    (out / "review.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("groupb", "fresh", "review"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--run")
    a = ap.parse_args()
    {"groupb": cmd_groupb, "fresh": cmd_fresh, "review": cmd_review}[a.mode](a)


if __name__ == "__main__":
    main()
