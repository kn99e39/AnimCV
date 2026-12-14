"""W149 private-server instruments (vislab70 CPU; licensed SMPL model and 3DPW stay on the server).

Modes
  s1   Adapt the frozen W146A authentic-S1 WHAM output (track 0, source 79-318) into the experimental Human Motion State.
       Authenticate it against the pinned W146A/B human state (0ab5338b...), verify native SMPL FK, rotation round
       trips and the field inventory.  Writes the state (private) + an aggregate report.
  ref  Referenced transfer evidence on the prospective W146B 3DPW TEST population (all reference-valid rows with an
       associated WHAM track).  Per row four rig poses in the matched scope:
         B_w  historical joint-derived adapter (W146B ``slot``) on WHAM joints / WHAM root / W98 thorax of WHAM joints
         C_w  W149 rotation-aware transfer of WHAM's native rotations
         B_g  the same historical adapter on the 3DPW reference joints / root            (pathway loss with exact input)
         C_g  W149 transfer of the 3DPW reference native rotations                        (rig-space reference)
       Errors are measured on armature-space, pelvis-relative bone rotations (object excluded; B and C share the object).
       Writes per-row arrays (private) and an aggregate report.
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

import w149_state as HS  # noqa: E402
import w149_transfer as TR  # noqa: E402

W146A = Path("/home/nd/animcv-w146a.AH3KSpVl")
W146B = Path("/ssd/nd/animcv-w146b.BUyoeMHV")
PINS = {"smpl": HS.SMPL_MODEL_SHA256,
        "w146a_execution": "cef59a3b3ef4ab02dde6827cf3699cbe401d156090251e8f8efd50f38bfceca3",
        "w146b_wham_state": "0ab5338b29e4df5088dfc71702f8015ce8ffe0c7fb02b722e5769f1839f15bd3",
        "source_video": "de8feb9d515daa2bfaeed7167fdcc62028dd3f6450872c4fd81f8fb03dd6359c"}
SOURCE_INTERVAL = np.arange(79, 319)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def smpl_model(path):
    from smplx import SMPL
    if sha(path) != PINS["smpl"]:
        raise SystemExit("STOP: SMPL model identity")
    return SMPL(str(path), gender="neutral", create_transl=False).eval()


# ---------------------------------------------------------------------------------------------------------- s1 ---
def cmd_s1(a):
    import joblib
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    exe_dir = W146A / "authentic-s1"
    if sha(exe_dir / "execution.json") != PINS["w146a_execution"]:
        raise SystemExit("STOP: W146A execution record identity")
    exe = json.loads((exe_dir / "execution.json").read_text())
    pkl = exe_dir / "S1" / "wham_output.pkl"
    tracks = joblib.load(pkl)
    track = tracks[0]
    model = smpl_model(a.smpl)
    prov = {"wham_output_sha256": sha(pkl), "w146a_execution_sha256": PINS["w146a_execution"], "source_sha256": exe["source_sha256"],
            "camera_condition": exe["camera"], "checkpoints": {k: (v.get("sha256") if isinstance(v, dict) else v) for k, v in exe["files"].items()},
            "adapter": "scripts/w149_state.py from_wham_track (1:1 axis-angle -> matrix; native SMPL FK)", "upstream_track_id": 0}
    meta, arr = HS.from_wham_track(track, model, SOURCE_INTERVAL, source={"video_sha256": exe["source_sha256"],
                                   "interval_source_frames": [79, 318], "action_frames": [1, 240], "action_rule": "action = source - 78"},
                                   subject={"upstream_track_id": 0, "identity": "TRACK_CONTINUITY_UNVERIFIED"}, fps=30.0, provenance=prov)
    rep = {"schema": "animcv_w149_s1_adapter_v1", "provenance": prov, "inventory": HS.inventory(track.keys())}
    # 1. authentication against the pinned W146A/B human state
    pin = W146A / "human-state-review" / "track-0.npz"
    rep["pinned_state_sha256_ok"] = sha(pin) == PINS["w146b_wham_state"]
    w = np.load(pin)
    rep["authentication"] = {
        "source_frames_equal": bool(np.array_equal(w["source_frame"], arr["source_frame"])),
        "local_rotation_max_abs": float(np.abs(w["body_local_rotation_smpl"] - arr["local_rotation"]).max()),
        "pelvis_w98_max_abs": float(np.abs(w["pelvis"] - HS.body_frame_canonical(arr["root_orientation_cv"])).max()),
        "betas_max_abs": float(np.abs(w["shape_betas"] - arr["shape_betas"]).max()),
        "joints17_max_abs_m": float(np.abs(w["joints17_pelvis_relative_m"] - HS.canonical_joints17(arr["joints24_camera_cv_m"])).max()),
        "translation_max_abs_m": float(np.abs(w["nominal_camera_translation_m"] - arr["nominal_camera_translation_cv_m"] @ HS.CV_TO_CANON.T).max())}
    # 2. native FK: state rotations + shaped rest skeleton reproduce the model's own joints
    G = arr["global_rotation_cv"]
    root_pos = arr["joints24_camera_cv_m"][:, 0]
    fk = HS.fk_positions(G, arr["rest_offsets_m"], root_pos)
    rep["native_fk_max_abs_m"] = float(np.abs(fk - arr["joints24_camera_cv_m"]).max())
    # 3. round trips
    keep = np.isin(np.asarray(track["frame_ids"], int), SOURCE_INTERVAL)
    pose = np.asarray(track["pose"], float)[keep].reshape(-1, 24, 3)
    rv = HS.matrix_to_rotvec(np.concatenate([arr["root_orientation_cv"][:, None], arr["local_rotation"]], 1))
    rep["round_trip"] = {"rotvec_matrix_rotvec_max_abs_rad": float(np.abs(HS.rotvec_to_matrix(rv) - HS.rotvec_to_matrix(pose)).max()),
                         "global_local_global_max_abs": float(np.abs(HS.locals_from_globals(G) - arr["local_rotation"]).max()),
                         "canonical_round_trip_max_abs": float(np.abs((arr["joints24_camera_cv_m"] @ HS.CV_TO_CANON.T) @ HS.CV_TO_CANON
                                                                       - arr["joints24_camera_cv_m"]).max())}
    rep["rest_offsets_vs_model"] = {"frames": int(len(G)), "betas_std_max": float(arr["shape_betas"].std(0).max()),
                                   "rest_bone_length_std_max_m": float(np.linalg.norm(arr["rest_offsets_m"][:, 1:], axis=-1).std(0).max())}
    rep["numerical_validity"] = meta["numerical_validity"]
    m = HS.save(out / "s1_state", meta, arr)
    rep["state_arrays_sha256"] = m["arrays_sha256"]
    (out / "s1_adapter_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1)[:4000])


# ---------------------------------------------------------------------------------------------------------- ref ---
def b_values(j17, Rp, Rt, rc):
    """Historical W146B adapter (unchanged ``slot``) -> matched-scope channel values (W121 extraction rule)."""
    import w146b_action_b as AB
    fr = AB.slot(j17, Rp, Rt, rc)
    if fr is None:
        return None
    m = fr["modes"]["FIXED"]
    ex = dict(fr["extra_bone_locals_xyzw"]["FIXED"])
    ex.update(m.get("extra_bone_locals_xyzw", {}))
    v = {"__object__": fr["object_rotation_xyzw"]["FIXED"]}
    for b in ("spine_01", "thigh_l", "calf_l", "thigh_r", "calf_r"):
        v[b] = ex[b]
    v["upperarm_l"], v["lowerarm_l"] = m["proximal_local_xyzw"], m["distal_local_xyzw"]
    return v


def rest_offsets_from_joints(G, J):
    """Per-frame SMPL rest offsets implied by globals + posed joints (same rule for WHAM and reference)."""
    off = np.zeros(J.shape)
    for k in range(1, 24):
        p = HS.SMPL_PARENTS[k]
        off[:, k] = np.einsum("tji,tj->ti", G[:, p], J[:, k] - J[:, p])
    return off


def cmd_ref(a):
    import joblib
    import w121_independent_transfer as W121
    from motion.torso_frame import torso_frames
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    rows = json.loads((W146B / "phase4/rows.json").read_text())
    pop = json.loads((W146B / "phase2/w146b_population.json").read_text())
    clips = {c["clip_id"]: c for c in pop["clips"]}
    sel = [r for r in rows if r["reference_valid"] and r.get("wham_track") is not None]
    model = smpl_model(a.smpl)
    rc = W121.rig_ctx()
    rig = TR.load_rig()
    al, A = TR.rig_alignment()
    raws, whams = {}, {}
    per = {k: [] for k in ("row", "clip", "frame", "B_w", "C_w", "B_g", "C_g", "ok")}
    for r in sel:
        clip = clips[r["clip_id"]]
        seq = clip["sequence"]
        actor = int(r["sequence_id"].split("actor")[-1])
        if seq not in raws:
            with open(Path(a.raw) / "sequenceFiles" / "test" / f"{seq}.pkl", "rb") as fh:
                raws[seq] = pickle.load(fh, encoding="latin1")
        if r["clip_id"] not in whams:
            whams[r["clip_id"]] = joblib.load(W146B / "phase3/run" / r["clip_id"] / r["clip_id"] / "wham_output.pkl")
        raw, f = raws[seq], int(r["frame"])
        tr = whams[r["clip_id"]][r["wham_track"]]
        fids = np.asarray(tr["frame_ids"], int) + clip["input_frames"][0]
        k = np.flatnonzero(fids == f)
        if len(k) != 1:
            per["ok"].append(False)
            continue
        k = int(k[0])
        # --- WHAM native state (camera OpenCV axes) ---
        pw = np.asarray(tr["pose"], float)[k:k + 1]
        bw = np.asarray(tr["betas"], float)[k:k + 1]
        Mw = HS.rotvec_to_matrix(pw.reshape(1, 24, 3))
        Jw = HS.smpl_fk_joints(model, pw, bw)
        Gw = HS.globals_from_locals(Mw[:, 0], Mw[:, 1:])
        st_w = {"global_rotation_cv": Gw, "root_orientation_cv": Mw[:, 0], "rest_offsets_m": rest_offsets_from_joints(Gw, Jw)}
        # --- 3DPW reference native state (world axes for locals; camera for the root) ---
        pg = np.asarray(raw["poses"][actor][f], float)[None]
        Jg_world = np.asarray(raw["jointPositions"][actor][f], float).reshape(1, 24, 3)
        Rwc = np.asarray(raw["cam_poses"][f], float)[:3, :3]
        Mg = HS.rotvec_to_matrix(pg.reshape(1, 24, 3))
        Gg_world = HS.globals_from_locals(Mg[:, 0], Mg[:, 1:])
        root_cam = Rwc @ Mg[0, 0]
        Gg = HS.globals_from_locals(root_cam[None], Mg[:, 1:])
        st_g = {"global_rotation_cv": Gg, "root_orientation_cv": root_cam[None], "rest_offsets_m": rest_offsets_from_joints(Gg_world, Jg_world)}
        # --- matched-scope rig poses ---
        cw, _ = TR.transfer(st_w, rig, A, continuity=False)
        cg, _ = TR.transfer(st_g, rig, A, continuity=False)
        j17w = HS.canonical_joints17(Jw)[0]
        Rpw = HS.body_frame_canonical(Mw[0, 0])
        Rtw = torso_frames(j17w - j17w[0])[0]
        Jg_cam = np.einsum("ij,tkj->tki", Rwc, Jg_world)
        j17g = HS.canonical_joints17(Jg_cam)[0]
        Rpg = HS.body_frame_canonical(root_cam)
        Rtg = torso_frames(j17g - j17g[0])[0]
        bw_v = b_values(j17w, Rpw, Rtw, rc) if Rtw is not None else None
        bg_v = b_values(j17g, Rpg, Rtg, rc) if Rtg is not None else None
        if bw_v is None or bg_v is None:
            per["ok"].append(False)
            continue
        per["ok"].append(True)
        per["row"].append(r["bank_position"])
        per["clip"].append(r["clip_id"])
        per["frame"].append(f)
        for name, vals in (("B_w", bw_v), ("C_w", {c: np.asarray(v)[0] for c, v in cw.items()}), ("B_g", bg_v),
                           ("C_g", {c: np.asarray(v)[0] for c, v in cg.items()})):
            per[name].append([np.asarray(vals[c], float) for c in TR.MATCHED_CHANNELS])
    arr = {k: np.asarray(v) for k, v in per.items()}
    np.savez(out / "ref_rows.npz", **arr)
    rep = ref_report(arr, rig)
    rep["population"] = {"w146b_rows": len(rows), "reference_valid_with_wham_track": len(sel), "evaluated": int(arr["ok"].sum()),
                         "unsupported_or_unmatched": int((~arr["ok"]).sum()), "clips": sorted(set(arr["clip"].tolist()))}
    rep["smpl_hinge_axis_check"] = hinge_axis_check(raws, sel, clips)
    (out / "ref_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1)[:6000])


def pelvis_relative_pose(vals_rows, rig):
    """(N,8,4) channel values -> armature pose rotations per matched bone (object excluded)."""
    basis = {c: TR.xyzw_to_matrix(vals_rows[:, i]) for i, c in enumerate(TR.MATCHED_CHANNELS) if c != "__object__"}
    P, _, _ = TR.armature_fk(rig, basis)
    return P


def cluster_bootstrap(clusters, values, n=2000, seed=149):
    rng = np.random.default_rng(seed)
    clusters = np.asarray(clusters)
    uniq = np.unique(clusters)
    groups = [np.flatnonzero(clusters == u) for u in uniq]
    stats = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        stats.append(np.median(values[idx]))
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def ref_report(arr, rig):
    P = {n: pelvis_relative_pose(arr[n], rig) for n in ("B_w", "C_w", "B_g", "C_g")}
    clips = arr["clip"]
    rep = {"schema": "animcv_w149_reference_transfer_v1", "rows": int(len(clips)),
           "frame": "armature-space pelvis-relative bone rotations; reference = C_g (3DPW native rotations through the "
                    "W149 transport); B_g = historical joint-derived adapter on exact reference joints", "bones": {}}
    limbs = ["thigh_l", "calf_l", "thigh_r", "calf_r", "upperarm_l", "lowerarm_l"]
    pooled = {n: {"full": [], "dir": [], "twist": []} for n in ("B_w", "C_w", "B_g")}
    pooled_clip = []
    for b in ["spine_01"] + limbs:
        rep["bones"][b] = {}
        for n in ("B_w", "C_w", "B_g"):
            d, tw, full = TR.swing_twist(P["C_g"][b], P[n][b])
            rep["bones"][b][n] = {"full_median_deg": float(np.median(full)), "full_p90_deg": float(np.percentile(full, 90)),
                                  "direction_median_deg": float(np.median(d)), "twist_abs_median_deg": float(np.median(np.abs(tw))),
                                  "twist_abs_p90_deg": float(np.percentile(np.abs(tw), 90))}
            if b in limbs:
                pooled[n]["full"].append(full)
                pooled[n]["dir"].append(d)
                pooled[n]["twist"].append(np.abs(tw))
        if b in limbs:
            pooled_clip.append(clips)
        dw = TR.swing_twist(P["C_g"][b], P["B_w"][b])[2] - TR.swing_twist(P["C_g"][b], P["C_w"][b])[2]
        rep["bones"][b]["B_w_minus_C_w_full_median_deg"] = float(np.median(dw))
        rep["bones"][b]["B_w_minus_C_w_full_ci95"] = cluster_bootstrap(clips, dw)
    cl = np.concatenate(pooled_clip)
    rep["pooled_limbs"] = {}
    for n in ("B_w", "C_w", "B_g"):
        rep["pooled_limbs"][n] = {k: float(np.median(np.concatenate(v))) for k, v in pooled[n].items()}
    diff = np.concatenate(pooled["B_w"]["full"]) - np.concatenate(pooled["C_w"]["full"])
    rep["pooled_limbs"]["B_w_minus_C_w_full_median_deg"] = float(np.median(diff))
    rep["pooled_limbs"]["B_w_minus_C_w_full_ci95_clip_bootstrap"] = cluster_bootstrap(cl, diff)
    ddir = np.concatenate(pooled["C_w"]["dir"]) - np.concatenate(pooled["B_w"]["dir"])
    rep["pooled_limbs"]["C_w_minus_B_w_direction_median_deg"] = float(np.median(ddir))
    rep["pooled_limbs"]["C_w_minus_B_w_direction_ci95_clip_bootstrap"] = cluster_bootstrap(cl, ddir)
    by_clip = {}
    for c in sorted(set(clips.tolist())):
        m = np.concatenate([clips == c] * len(pooled_clip))
        by_clip[c] = {"rows": int((clips == c).sum()), "B_w_minus_C_w_full_median_deg": float(np.median(diff[m]))}
    rep["pooled_limbs"]["by_clip"] = by_clip
    return rep


def hinge_axis_check(raws, sel, clips):
    """Principal axis of the 3DPW reference knee / elbow local rotations (SMPL joint frames): checks the declared
    source hinge convention (knee +x, left elbow -y, right elbow +y).  Reference-side convention evidence only."""
    out = {}
    for name, j in (("left_knee", 4), ("right_knee", 5), ("left_elbow", 18), ("right_elbow", 19)):
        rv = []
        for r in sel:
            seq = clips[r["clip_id"]]["sequence"]
            actor = int(r["sequence_id"].split("actor")[-1])
            rv.append(np.asarray(raws[seq]["poses"][actor][int(r["frame"])], float)[3 * j:3 * j + 3])
        rv = np.asarray(rv)
        big = rv[np.linalg.norm(rv, axis=1) > np.radians(20)]
        if len(big) < 5:
            continue
        u, s, vt = np.linalg.svd(big, full_matrices=False)
        ax = vt[0] * np.sign(np.mean(big @ vt[0]))
        out[name] = {"rows_over_20deg": int(len(big)), "principal_axis_mean_sign": [float(x) for x in ax],
                     "explained": float(s[0] ** 2 / (s ** 2).sum())}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("s1", "ref"))
    p.add_argument("--smpl", default=str(W146A / "inbox/basicModel_neutral_lbs_10_207_0_v1.0.0.pkl"))
    p.add_argument("--raw", default="/ssd/nd/animcv-data/datasets/3dpw")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    {"s1": cmd_s1, "ref": cmd_ref}[a.mode](a)


if __name__ == "__main__":
    main()
