"""W157 Stage 0 (vislab70 CPU, WHAM env): error-rich real-error census, temporal observability and family selection.

  gt      per-actor reference tracks (3DPW sequence files; MPI-INF-3DHP test annotations) with GT-geometry observability,
          detector cues and integrity checks                                -> /ssd/nd/animcv-w157/data/tracks/*.npz, integrity.json
  census  --part trainval (selection; TEST never read) | test (after the Stage-1 freeze)   -> census_<part>.json, units_<part>.npz

Populations (frozen estimators, nothing re-run)
  P_W  WHAM (W146A condition) on 3DPW, W152 windows: TRAIN_ADAPT (3DPW TRAIN is in WHAM's training data), VAL_SELECT,
       TEST = EVAL_FRESH + HIST_DEV
  P_H  HMR 2.0b (W97 frozen predictions; single frame; no 3DPW in its training) on 3DPW VAL (every 3rd frame) / TEST
       (every 5th frame)
  P_X  HMR 2.0b on MPI-INF-3DHP test (official valid rows; external real-video domain; TEST role only)
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import w157_semantics as S  # noqa: E402

W = Path("/ssd/nd/animcv-w157")
SEQ3DPW = Path("/ssd/nd/animcv-data/datasets/3dpw/sequenceFiles")
IMG3DPW = Path("/ssd/nd/animcv-data/datasets/3dpw/imageFiles")
HP = Path("/ssd/nd/animcv-data/mpi_inf_3dhp_test/mpi_inf_3dhp_test_set")
HPANN = W / "data/3dhp_annot"
HIST = Path("/ssd/nd/animcv-w146b.BUyoeMHV/historical-inputs")
W152 = Path("/ssd/nd/animcv-w152")
TRACKS = W / "data/tracks"
HP_FPS = {"TS1": 25, "TS2": 25, "TS3": 25, "TS4": 25, "TS5": 50, "TS6": 50}
MOTION_DT = {"P_W": 6, "P_H_validation": 6, "P_H_test": 5, "P_X": 10}
ROLE = {"TRAIN_ADAPT": "TRAIN", "VAL_SELECT": "VAL", "EVAL_FRESH": "TEST", "HIST_DEV": "TEST"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cv_from_canon(c):
    c = np.asarray(c, float)
    return np.stack([c[..., 0], -c[..., 2], c[..., 1]], -1)


# ------------------------------------------------------------------------------------------------- tracks ---
def track_arrays(P_abs, others, K, size, det17=None):
    """P_abs (T, 17, 3) absolute camera joints (nan rows = invalid)."""
    vis, inside, hid_o = S.joint_visible(P_abs, others, K, size)
    P = S.root_rel(P_abs)
    out = {"P": P.astype(np.float32), "limb_obs": S.limb_observable(vis), "torso_obs": S.torso_observable(inside, hid_o),
           "inside": inside, "hid_other": hid_o, "vis": vis}
    uv = S.project(P_abs, K)
    out["uv"] = uv.astype(np.float32)
    if det17 is not None:
        lim = list(S.LIMB_JOINTS)
        box = np.nanmax(uv[:, lim], 1) - np.nanmin(uv[:, lim], 1)
        scale = np.nanmax(box, -1)
        out["det"] = det17.astype(np.float32)
        out["det_limb"] = S.det_limb(det17, S.BAND["det_conf"])
        out["D"] = S.gt_det_mismatch(uv, det17, scale)
    return out


def op18_to_17(p2d):
    """(T, 3, 18) 3DPW poses2d -> (T, 17, 3) pixels + conf (limb joints only)."""
    p = np.transpose(np.asarray(p2d, float), (0, 2, 1))
    out = np.zeros((len(p), 17, 3))
    for j, o in S.OP18_TO_17.items():
        out[:, j] = p[:, o]
    return out


def cmd_gt(a):
    import cv2
    TRACKS.mkdir(parents=True, exist_ok=True)
    integ = {"3dpw": {}, "3dhp": {}}
    for split in ("train", "validation", "test"):
        for f in sorted(glob.glob(str(SEQ3DPW / split / "*.pkl"))):
            d = pickle.load(open(f, "rb"), encoding="latin1")
            seq = Path(f).stem
            T = len(d["img_frame_ids"])
            ids_ok = sorted(set(np.diff(np.asarray(d["img_frame_ids"])).tolist()))      # 60 Hz ids of the 30 fps frames
            n_img = len(glob.glob(str(IMG3DPW / seq / "image_*.jpg")))
            img = cv2.imread(str(IMG3DPW / seq / "image_00000.jpg"))
            size = (img.shape[1], img.shape[0])
            K = np.asarray(d["cam_intrinsics"], float)
            Rt = np.asarray(d["cam_poses"], float)
            nA = len(d["jointPositions"])
            Pabs = []
            for ai in range(nA):
                J = np.asarray(d["jointPositions"][ai], float).reshape(T, 24, 3)
                Jc = np.einsum("tij,tkj->tki", Rt[:, :3, :3], J) + Rt[:, None, :3, 3]
                P = S.to17_smpl(Jc)
                P[~np.asarray(d["campose_valid"][ai]).astype(bool)] = np.nan
                Pabs.append(P)
            for ai in range(nA):
                arr = track_arrays(Pabs[ai], [Pabs[k] for k in range(nA) if k != ai], K, size, op18_to_17(d["poses2d"][ai]))
                arr["valid"] = np.asarray(d["campose_valid"][ai]).astype(bool)
                np.savez_compressed(TRACKS / f"3dpw__{seq}__a{ai}.npz", K=K, size=np.asarray(size), fps=30, **arr)
            integ["3dpw"][seq] = {"split": split, "frames": T, "images": n_img, "img_frame_ids_60hz_steps": ids_ok,
                                  "image_size": size, "actors": nA}
            print(seq, T, n_img, nA, flush=True)
    for ts in HP_FPS:
        z = np.load(HPANN / f"TS{ts[2]}_annot.npz")
        a3 = z["annot3"][:, 0] / 1000.0
        a2 = z["annot2"][:, 0]
        valid = z["valid_frame"].ravel().astype(bool)
        import cv2 as _cv
        im = _cv.imread(str(HP / ts / "imageSequence" / "img_000001.jpg"))
        size = (im.shape[1], im.shape[0])
        p, u = a3[valid], a2[valid]
        x, y = p[..., 0] / p[..., 2], p[..., 1] / p[..., 2]
        fx, cx = np.linalg.lstsq(np.stack([x.ravel(), np.ones(x.size)], 1), u[..., 0].ravel(), rcond=None)[0]
        fy, cy = np.linalg.lstsq(np.stack([y.ravel(), np.ones(y.size)], 1), u[..., 1].ravel(), rcond=None)[0]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        res = np.linalg.norm(S.project(p, K) - u, axis=-1)
        P = S.to17_hp(a3)
        arr = track_arrays(P, [], K, size, None)
        arr["valid"] = valid
        arr["eval_row"] = valid
        np.savez_compressed(TRACKS / f"3dhp__{ts}__a0.npz", K=K, size=np.asarray(size), fps=HP_FPS[ts], **arr)
        n_img = len(glob.glob(str(HP / ts / "imageSequence" / "img_*.jpg")))
        integ["3dhp"][ts] = {"frames": int(len(a3)), "valid_rows": int(valid.sum()), "images": n_img, "image_size": size,
                             "pinhole_fit": {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "residual_median_px": float(np.median(res)),
                                             "residual_p95_px": float(np.percentile(res, 95))}}
        print(ts, integ["3dhp"][ts], flush=True)
    integ.update(integrity_cross())
    (W / "integrity.json").write_text(json.dumps(integ, indent=1, default=float))
    print(json.dumps({k: v for k, v in integ.items() if k not in ("3dpw", "3dhp")}, indent=1, default=float))


def load_track(name, cache={}):
    if name not in cache:
        z = np.load(TRACKS / f"{name}.npz")
        cache[name] = {k: z[k] for k in z.files}
    return cache[name]


def bank():
    b = json.loads((HIST / "bank_3dpw_paired_v2.json").read_text())
    z = np.load(HIST / "bank_3dpw_paired_v2.npz")
    return b["samples"], z


def hmr_rows():
    z = np.load(HIST / "hmr_pred_full.npz", allow_pickle=True)
    pop = json.loads((HIST / "population.json").read_text())["rows"]
    return z, pop


def bank_actor(sample):
    _, seq, act = sample["sequence_id"].split(":")
    return seq, int(act.replace("actor", ""))


def integrity_cross():
    """Bank GT / detections vs the rebuilt tracks; HMR population rows vs bank; W152 reference vs tracks."""
    out = {}
    samples, bz = bank()
    d3, d2, n = [], [], 0
    rng = np.random.default_rng(157)
    for p in rng.choice(len(samples), 3000, replace=False):
        s = samples[p]
        seq, ai = bank_actor(s)
        tr = load_track(f"3dpw__{seq}__a{ai}")
        f = s["frame_index"]
        G = cv_from_canon(bz["target_3d"][p])
        ok = bz["target_valid"][p]
        P = tr["P"][f]
        if np.isfinite(P).all() and ok.all():
            d3.append(np.linalg.norm(P - G, axis=-1).max())
        W_, H_ = s["image_size"][0], s["image_size"][1]          # bank image_size = (width, height)
        inp = bz["input_2d"][p]
        det = tr["det"][f]
        lim = [j for j in S.LIMB_JOINTS if bz["input_valid"][p][j] and det[j, 2] > 0]
        if lim:
            d2.append(np.abs(inp[lim, 0] * W_ - det[lim, 0]).max() + np.abs(inp[lim, 1] * H_ - det[lim, 1]).max())
        n += 1
    out["bank_vs_tracks"] = {"checked_rows": n, "gt_max_joint_m": {"median": float(np.median(d3)), "p99": float(np.percentile(d3, 99)),
                                                                   "max": float(np.max(d3))},
                             "det_max_px": {"median": float(np.median(d2)), "p99": float(np.percentile(d2, 99)), "max": float(np.max(d2))}}
    z, pop = hmr_rows()
    mism = 0
    for i, r in enumerate(pop):
        if r["population"].startswith("3dpw"):
            s = samples[r["bank_position"]]
            if s["sequence_id"] != r["sequence_id"] or s["frame_index"] != r["frame_index"] or int(z["index"][0][i]) != r["bank_position"]:
                mism += 1
    out["hmr_rows_vs_bank"] = {"rows": len(pop), "mismatch": mism}
    # frame / camera correspondence: reference projection vs confident shipped detections (pixels / person size)
    rel = []
    for f in sorted(TRACKS.glob("3dpw__*.npz")):
        tr = load_track(f.stem)
        lim = list(S.LIMB_JOINTS)
        uv, det = tr["uv"][:, lim], tr["det"][:, lim]
        box = np.nanmax(uv, 1) - np.nanmin(uv, 1)
        sc = np.nanmax(box, -1)[:, None]
        m = (det[..., 2] >= S.BAND["det_conf_strong"]) & np.isfinite(uv).all(-1)
        rel.append((np.linalg.norm(uv - det[..., :2], axis=-1) / sc)[m])
    rel = np.concatenate(rel)
    out["reference_projection_vs_detection"] = {"joints": int(rel.size), "median_rel": float(np.median(rel)),
                                                "p90_rel": float(np.percentile(rel, 90)), "frac_gt_0.10": float((rel > 0.10).mean())}
    # W152 reference (FK of the 3DPW local rotations) vs the jointPositions tracks
    import w152_geometry as G152
    dd = []
    for idx in (W152 / "data/index.json", W152 / "data_hist/index.json"):
        for r in json.loads(idx.read_text())["pairs"]:
            z = np.load(idx.parent / f"{r['pair']}.npz")
            ok = z["ref_valid"]
            Pg = S.root_rel(S.to17_smpl(G152.fk_rr(z["ref_local"], z["ref_rest"])))
            tr = load_track(f"3dpw__{r['sequence']}__a{r['actor']}")
            fr = z["native_frame"]
            P = tr["P"][fr]
            m = ok & np.isfinite(P).all((1, 2))
            if m.any():
                dd.append(np.linalg.norm(P[m] - Pg[m], axis=-1).max(-1))
    dd = np.concatenate(dd)
    out["w152_ref_vs_tracks_max_joint_m"] = {"frames": int(dd.size), "median": float(np.median(dd)), "p99": float(np.percentile(dd, 99)),
                                             "max": float(dd.max())}
    return out


# ------------------------------------------------------------------------------------------- population ---
def est_hmr(i, z, row, K):
    """HMR 2.0b joints24 (crop camera) -> 17 joints, root-relative, rotated onto the full-camera ray of the box centre."""
    P = S.root_rel(S.to17_smpl(z["joints24"][i]))
    x1, y1, x2, y2 = row["box"]
    ray = np.linalg.solve(K, np.array([(x1 + x2) / 2, (y1 + y2) / 2, 1.0]))
    R = S.rot_to_ray(ray)
    return P @ R.T, P


def samples_for(part):
    """List of dicts: pop, role, seq, track, frames (n,), Pe (n,17,3), Pe_noray, fps, dt."""
    out = []
    want = {"trainval": ("TRAIN", "VAL"), "test": ("TEST",)}[part]
    import w152_geometry as G152
    for idx in (W152 / "data/index.json", W152 / "data_hist/index.json"):
        for r in json.loads(idx.read_text())["pairs"]:
            role = ROLE[r["role"]]
            if role not in want:
                continue
            z = np.load(idx.parent / f"{r['pair']}.npz")
            ok = z["sample_valid"] & z["wham_present"] & z["ref_valid"]
            Pe = S.root_rel(S.to17_smpl(G152.fk_rr(z["wham_local"], z["wham_rest"])))
            out.append({"pop": "P_W", "role": role, "seq": r["sequence"], "track": f"3dpw__{r['sequence']}__a{r['actor']}",
                        "group": r["pair"], "frames": z["native_frame"][ok], "Pe": Pe[ok], "fps": 30, "dt": MOTION_DT["P_W"]})
    z, pop = hmr_rows()
    samples, _ = bank()
    by = defaultdict(list)
    for i, r in enumerate(pop):
        p = r["population"]
        if p in ("3dpw_validation", "3dpw_test"):
            role = "VAL" if p == "3dpw_validation" else "TEST"
            if role not in want:
                continue
            seq, ai = bank_actor(samples[r["bank_position"]])
            by[("P_H", role, seq, f"3dpw__{seq}__a{ai}", p)].append((r["frame_index"], i, r))
        elif p == "3dhp" and "TEST" in want:
            ts = r["sequence_id"].split(":")[1]
            by[("P_X", "TEST", ts, f"3dhp__{ts}__a0", p)].append((r["frame_index"], i, r))
    for (popn, role, seq, trk, p), rows in by.items():
        rows.sort(key=lambda x: x[0])
        tr = load_track(trk)
        Pe, Pn = [], []
        for fi, i, r in rows:
            a_, b_ = est_hmr(i, z, r, tr["K"])
            Pe.append(a_)
            Pn.append(b_)
        dt = MOTION_DT["P_X"] if popn == "P_X" else MOTION_DT["P_H_" + ("validation" if role == "VAL" else "test")]
        out.append({"pop": popn, "role": role, "seq": seq, "track": trk, "group": trk, "frames": np.array([x[0] for x in rows]),
                    "Pe": np.asarray(Pe), "Pe_noray": np.asarray(Pn), "fps": int(tr["fps"]), "dt": dt})
    return out


# ---------------------------------------------------------------------------------------------- unit table ---
def context_frames(f, fps, T):
    offs = np.rint(np.asarray(S.CONTEXT_S) * fps).astype(int)
    fr = f[:, None] + offs[None]
    return fr, (fr >= 0) & (fr < T)


def nearest_prop(center_obs, ev_obs, ev_lab, center_lab):
    """Propagated reference label: the centre label if observable, else the nearest observable context frame's
    label (context ordered by |offset|), else None (abstain)."""
    order = np.argsort(np.abs(np.asarray(S.CONTEXT_S)), kind="stable")
    lab = np.where(center_obs[(...,) + (None,) * (center_lab.ndim - center_obs.ndim)], center_lab, 0).astype(center_lab.dtype)
    have = center_obs.copy()
    for k in order:
        take = ~have & ev_obs[:, k]
        sel = take[(...,) + (None,) * (center_lab.ndim - center_obs.ndim)]
        lab = np.where(sel, ev_lab[:, k], lab)
        have |= take
    return lab, have


def unit_table(part):
    rows = samples_for(part)
    U = defaultdict(list)
    for g in rows:
        tr = load_track(g["track"])
        T = len(tr["P"])
        f = g["frames"]
        Pg = tr["P"][f].astype(float)
        good = np.isfinite(Pg).all((1, 2)) & tr["valid"][f]
        f, Pg, Pe = f[good], Pg[good], g["Pe"][good]
        n = len(f)
        if not n:
            continue
        fps = g["fps"]
        cf, cin = context_frames(f, fps, T)
        cfc = np.clip(cf, 0, T - 1)
        Pc = tr["P"][cfc].astype(float)
        cok = cin & np.isfinite(Pc).all((-1, -2)) & tr["valid"][cfc]
        lo, to = tr["limb_obs"], tr["torso_obs"]
        ev_lobs = lo[cfc] & cok[..., None]
        ev_tobs = to[cfc] & cok
        bs_c, bs_k = S.body_segs(Pg), S.body_segs(np.where(np.isfinite(Pc), Pc, 0))
        ev_lsim = (S.angle(bs_k, bs_c[:, None]) <= S.BAND["similar_deg"]).all(-1)
        ev_tsim = S.geodesic(S.body_frame(np.where(np.isfinite(Pc), Pc, 0)), S.body_frame(Pg)[:, None]) <= S.BAND["similar_deg"]
        # +-2 s extension (any frame)
        ext = int(round(S.EXT_S * fps))
        ext_l = np.zeros((n, 4), bool)
        ext_t = np.zeros(n, bool)
        Pall = tr["P"].astype(float)
        okall = np.isfinite(Pall).all((1, 2)) & tr["valid"]
        bs_all = S.body_segs(np.where(np.isfinite(Pall), Pall, 0))
        bf_all = S.body_frame(np.where(np.isfinite(Pall), Pall, 0))
        for i in range(n):
            w = np.arange(max(0, f[i] - ext), min(T, f[i] + ext + 1))
            w = w[okall[w] & (w != f[i])]
            if len(w):
                ext_l[i] = (lo[w] & (S.angle(bs_all[w], bs_c[i][None]) <= S.BAND["similar_deg"]).all(-1)).any(0)
                ext_t[i] = (to[w] & (S.geodesic(bf_all[w], S.body_frame(Pg[i])[None]) <= S.BAND["similar_deg"])).any()
        # labels
        Re, Rg = S.r_label(Pe), S.r_label(Pg)
        Rk = S.r_label(np.where(np.isfinite(Pc), Pc, 0))
        Be, Bg, Bk = S.bend(Pe), S.bend(Pg), S.bend(np.where(np.isfinite(Pc), Pc, 0))
        Oe, Og, Ok = S.orientation(Pe), S.orientation(Pg), S.orientation(np.where(np.isfinite(Pc), Pc, 0))
        cl, ct = lo[f], to[f]
        Rp, Rh = nearest_prop(cl, ev_lobs, Rk, Rg)
        Bp, Bh = nearest_prop(cl, ev_lobs, Bk, Bg)
        Op, Oh = nearest_prop(ct, ev_tobs, Ok, Og)
        swap = S.swap_flag(Pe, Pg)
        U["pop"] += [g["pop"]] * n
        U["role"] += [g["role"]] * n
        U["seq"] += [g["seq"]] * n
        U["track"] += [g["track"]] * n
        U["group"] += [g["group"]] * n
        U["frame"].append(f)
        U["t_s"].append(f / fps)
        U["fps"].append(np.full(n, fps))
        U["limb_err"].append(S.limb_error(Pe, Pg))
        U["torso_err"].append(S.torso_error(Pe, Pg))
        if "Pe_noray" in g:
            Pn = g["Pe_noray"][good]
            U["torso_err_noray"].append(S.torso_error(Pn, Pg))
            U["limb_err_noray"].append(S.limb_error(Pn, Pg))
        else:
            U["torso_err_noray"].append(np.full(n, np.nan))
            U["limb_err_noray"].append(np.full((n, 4), np.nan))
        U["mpjpe_mm"].append(1000 * np.linalg.norm(Pe - Pg, axis=-1).mean(-1))
        U["lobs"].append(cl)
        U["tobs"].append(ct)
        U["D"].append(tr["D"][f] if "D" in tr else np.zeros((n, 4), bool))
        U["D_avail"].append(np.full(n, "D" in tr))
        U["det"].append(tr["det_limb"][f] if "det_limb" in tr else np.zeros((n, 4), bool))
        U["ev_lobs"].append(ev_lobs)
        U["ev_lsim"].append(ev_lsim)
        U["ev_tobs"].append(ev_tobs)
        U["ev_tsim"].append(ev_tsim)
        U["ext_l"].append(ext_l)
        U["ext_t"].append(ext_t)
        U["R_c"].append(S.r_flag_lab(Re, Rg) & cl)
        U["R_t"].append(S.r_flag_lab(Re, Rp) & Rh)
        U["R_all"].append(S.r_flag_lab(Re, Rg))
        U["J_c"].append((S.j_flag_lab(Be, Bg) | swap) & cl)
        U["J_t"].append((S.j_flag_lab(Be, Bp) | swap) & Bh)
        U["J_all"].append(S.j_flag_lab(Be, Bg) | swap)
        U["swap"].append(swap)
        U["O_c"].append(S.o_flag_lab(Oe, Og) & ct)
        U["O_t"].append(S.o_flag_lab(Oe, Op) & Oh)
        U["O_all"].append(S.o_flag_lab(Oe, Og))
        U["yaw_err"].append(np.abs(S.wrap(Oe[:, 0] - Og[:, 0])))
        # amendment 2: oracle corrective evidence (propagated label == centre reference label) and its source
        U["R_corr"].append((Rp == Rg).all(axis=(-1, -2)))
        U["J_corr"].append(S.bend_cls(Bp) == S.bend_cls(Bg))
        U["O_corr"].append((S.yaw_bin(Op[:, 0]) == S.yaw_bin(Og[:, 0])) & (S.yaw_bin(Op[:, 1]) == S.yaw_bin(Og[:, 1])))
        U["l_from_ctx"].append(Rh & ~cl)
        U["t_from_ctx"].append(Oh & ~ct)
        # amendment 2: condition-A cues (estimator's own instability to its +-dt samples; shipped-detector confidence)
        posa = {int(x): i for i, x in enumerate(f)}
        li = np.full((n, 4), np.nan)
        ti = np.full(n, np.nan)
        Rb = S.body_frame(Pe)
        for i, x in enumerate(f):
            for j in (posa.get(int(x) - g["dt"]), posa.get(int(x) + g["dt"])):
                if j is not None:
                    li[i] = np.fmax(li[i], S.seg_change(Pe[i], Pe[j]))
                    ti[i] = np.fmax(ti[i], S.geodesic(Rb[i], Rb[j]))
        U["inst_l"].append(li)
        U["inst_t"].append(ti)
        # motion units (t, t + dt) within the same group
        pos = {int(x): i for i, x in enumerate(f)}
        dt = g["dt"]
        mo = np.zeros((n, 4), bool)
        md = np.full((n, 4), np.nan)
        mc = np.zeros((n, 4), bool)
        mt = np.zeros((n, 4), bool)
        mall = np.zeros((n, 4), bool)
        for i, x in enumerate(f):
            j = pos.get(int(x) + dt)
            if j is None:
                continue
            mo[i] = True
            md[i] = S.discontinuity(Pe[i], Pe[j], Pg[i], Pg[j])
            fl = S.m_flag(S.end_body(Pe[j]) - S.end_body(Pe[i]), S.end_body(Pg[j]) - S.end_body(Pg[i]))
            mall[i] = fl
            mc[i] = fl & cl[i] & lo[f[j]]
            w = np.arange(max(0, x - int(round(4 / 6 * fps))), min(T, x + dt + int(round(4 / 6 * fps)) + 1))
            nob = lo[w].sum(0)
            mt[i] = fl & (nob >= 2)
        U["m_ok"].append(mo)
        U["m_disc"].append(md)
        U["M_c"].append(mc)
        U["M_t"].append(mt)
        U["M_all"].append(mall)
    out = {}
    for k, v in U.items():
        out[k] = np.asarray(v) if isinstance(v[0], str) else np.concatenate(v)
    return out


# ------------------------------------------------------------------------------------------------ analysis ---
def classes(U):
    """Temporal-observability class per limb unit (n, 4) and torso unit (n,)."""
    cl = S.temporal_class(U["lobs"], U["D"], np.moveaxis(U["ev_lobs"], 1, 2), np.moveaxis(U["ev_lsim"], 1, 2), U["ext_l"])
    ct = S.temporal_class(U["tobs"], np.zeros_like(U["tobs"]), U["ev_tobs"], U["ev_tsim"], U["ext_t"])
    return cl, ct


def family_units(U):
    """Per family: flat arrays of status, flags (center / temporal / unrestricted), class, episode key, time, seq."""
    n = len(U["seq"])
    cl, ct = classes(U)
    rep4 = lambda a: np.repeat(np.asarray(a), 4)
    lst = S.status(U["limb_err"]).ravel()
    lkey = np.array([f"{p}|{g}|{k}" for p, g in zip(U["pop"], U["track"]) for k in range(4)])
    base_l = {"st": lst, "cls": cl.ravel(), "key": lkey, "t": rep4(U["t_s"]), "seq": rep4(U["seq"]), "pop": rep4(U["pop"]),
              "role": rep4(U["role"]), "err": U["limb_err"].ravel(), "obs": U["lobs"].ravel(), "valid": np.ones(n * 4, bool),
              "row": rep4(np.arange(n)), "limb": np.tile(np.arange(4), n)}
    F = {"R_relation": dict(base_l, c=U["R_c"].ravel(), t_flag=U["R_t"].ravel(), all=U["R_all"].ravel()),
         "J_articulation": dict(base_l, c=U["J_c"].ravel(), t_flag=U["J_t"].ravel(), all=U["J_all"].ravel())}
    tkey = np.array([f"{p}|{g}|torso" for p, g in zip(U["pop"], U["track"])])
    F["O_orientation"] = {"st": S.status(U["torso_err"]), "cls": ct, "key": tkey, "t": U["t_s"], "seq": U["seq"], "pop": U["pop"],
                          "role": U["role"], "err": U["torso_err"], "obs": U["tobs"], "valid": np.ones(n, bool),
                          "row": np.arange(n), "limb": np.full(n, -1),
                          "c": U["O_c"], "t_flag": U["O_t"], "all": U["O_all"]}
    md = U["m_disc"].ravel()
    F["M_motion"] = dict(base_l, st=S.mstatus(np.nan_to_num(md, nan=0.0)), err=md, valid=U["m_ok"].ravel(),
                         c=U["M_c"].ravel(), t_flag=U["M_t"].ravel(), all=U["M_all"].ravel())
    for fam, d in F.items():
        e = (d["st"] == 1) & d["valid"]
        eid = np.full(len(e), -1)
        idx = np.where(e)[0]
        if len(idx):
            eid[idx] = S.episodes(d["t"][idx], list(d["key"][idx]))
        d["eid"] = eid
    return F


def boot_ci(seq, fn, n=1000, seed=157):
    us = np.unique(seq)
    if len(us) < 2:
        return None
    rng = np.random.default_rng(seed)
    pos = {s: np.where(seq == s)[0] for s in us}
    vals = []
    for _ in range(n):
        ix = np.concatenate([pos[s] for s in rng.choice(us, len(us), replace=True)])
        v = fn(ix)
        if v is not None:
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None


def family_report(d, mask, ci=False):
    m = mask & d["valid"]
    st, cls, eid, seq = d["st"][m], d["cls"][m], d["eid"][m], d["seq"][m]
    err = st == 1
    r = {"units": int(m.sum()), "erroneous_units": int(err.sum()), "normal_units": int((st == 0).sum()),
         "erroneous_rate": float(err.mean()) if m.sum() else None}
    ep = np.unique(eid[err])
    r["episodes"] = int(len(ep))
    r["episode_sequences"] = int(len(np.unique(seq[err])))
    # class of an episode = class of its largest-error unit
    ecls = {}
    errv = d["err"][m]
    for e_ in ep:
        ii = np.where(eid == e_)[0]
        ecls[e_] = cls[ii[np.nanargmax(errv[ii])]]
    r["episode_class"] = dict(Counter(ecls.values()))
    r["unit_class"] = dict(Counter(cls[err]))
    for name in ("c", "t_flag", "all"):
        fl = d[name][m]
        det = S.detection(fl, st)
        caught = {e_ for e_ in ep if (fl & (eid == e_)).any()}
        det["episodes_caught"] = len(caught)
        det["episode_catch"] = len(caught) / len(ep) if len(ep) else None
        det["episodes_caught_by_class"] = dict(Counter(ecls[e_] for e_ in caught))
        r[{"c": "oracle_center", "t_flag": "oracle_temporal", "all": "oracle_unrestricted"}[name]] = det
    cc = {e_ for e_ in ep if (d["c"][m] & (eid == e_)).any()}
    tt = {e_ for e_ in ep if (d["t_flag"][m] & (eid == e_)).any()}
    r["temporal_only_episodes"] = len(tt - cc)
    r["temporal_only_episodes_by_class"] = dict(Counter(ecls[e_] for e_ in tt - cc))
    if ci:
        def rec(ix, key):
            e = st[ix] == 1
            return float((d[key][m][ix] & e).sum() / e.sum()) if e.sum() else None

        def fp(ix, key):
            nn = st[ix] == 0
            return float((d[key][m][ix] & nn).sum() / nn.sum()) if nn.sum() else None

        def pr(ix, key):
            f_ = d[key][m][ix]
            return float((f_ & (st[ix] == 1)).sum() / f_.sum()) if f_.sum() else None
        r["ci"] = {k: {"recall": boot_ci(seq, lambda ix: rec(ix, k)), "fp_rate": boot_ci(seq, lambda ix: fp(ix, k)),
                       "precision": boot_ci(seq, lambda ix: pr(ix, k))} for k in ("c", "t_flag")}
    return r


def distribution(U, mask):
    le, te = U["limb_err"][mask], U["torso_err"][mask]
    q = lambda x: {"median": float(np.nanmedian(x)), "p90": float(np.nanpercentile(x, 90)), "p99": float(np.nanpercentile(x, 99))} if len(x) else None
    out = {"frames": int(mask.sum()), "sequences": int(len(np.unique(U["seq"][mask]))), "mpjpe_mm": q(U["mpjpe_mm"][mask]),
           "torso_err_deg": q(te), "limb_err_deg": {n: q(le[:, k]) for k, n in enumerate(S.LIMB_NAMES)},
           "erroneous_rate": {n: float((le[:, k] >= S.ERR_DEG).mean()) for k, n in enumerate(S.LIMB_NAMES)} | {"torso": float((te >= S.ERR_DEG).mean())},
           "limb_observable_rate": float(U["lobs"][mask].mean()), "torso_observable_rate": float(U["tobs"][mask].mean()),
           "detector_limb_rate": float(U["det"][mask].mean()),
           "geometry_vs_detector_agreement": float((U["lobs"][mask] == U["det"][mask]).mean()) if U["D_avail"][mask].all() else None,
           "D_rate": float(U["D"][mask].mean()) if U["D_avail"][mask].any() else None}
    tn = U["torso_err_noray"][mask]
    if np.isfinite(tn).any():
        out["camera_alignment"] = {"torso_err_median_ray": float(np.median(te)), "torso_err_median_noray": float(np.nanmedian(tn)),
                                   "limb_err_median_ray": float(np.median(le)), "limb_err_median_noray": float(np.nanmedian(U["limb_err_noray"][mask]))}
    return out


TAUS = (15.0, 20.0, 30.0, 45.0, 60.0, 90.0)


def cue_units(U, fam):
    """(instability per unit, detector-miss per unit or None) flattened like family_units."""
    if fam == "O_orientation":
        return U["inst_t"], None
    return U["inst_l"].ravel(), (~U["det"]).ravel() if U["D_avail"].all() else np.where(np.repeat(U["D_avail"], 4), (~U["det"]).ravel(), False)


def choose_tau(st, inst):
    for tau in TAUS:
        fl = np.nan_to_num(inst, nan=-1) >= tau
        nor = st == 0
        if nor.sum() and (fl & nor).sum() / nor.sum() <= 0.05:
            return tau
    return None


def cue_report(d, mask, inst, det, tau):
    m = mask & d["valid"]
    st, eid, cls = d["st"][m], d["eid"][m], d["cls"][m]
    out = {}
    for name, fl in (("A1_instability", None if tau is None else np.nan_to_num(inst[m], nan=-1) >= tau),
                     ("A2_detector_low_conf", None if det is None else det[m])):
        if fl is None:
            out[name] = None
            continue
        r = S.detection(fl, st)
        ep = np.unique(eid[st == 1])
        caught = [e_ for e_ in ep if (fl & (eid == e_)).any()]
        r["episodes"] = int(len(ep))
        r["episodes_caught"] = len(caught)
        r["tau_deg"] = tau if name == "A1_instability" else None
        out[name] = r
    return out


def corrective_report(U, d, fam, mask):
    """Among erroneous units flagged by the temporal oracle: propagated label == centre reference label."""
    m = mask & d["valid"]
    key = {"R_relation": "R_corr", "J_articulation": "J_corr", "O_orientation": "O_corr"}.get(fam)
    if key is None:
        return None
    corr = U[key].ravel() if fam != "O_orientation" else U[key]
    ctx = U["l_from_ctx"].ravel() if fam != "O_orientation" else U["t_from_ctx"]
    hit = m & d["t_flag"] & (d["st"] == 1)
    out = {"flagged_erroneous_units": int(hit.sum()),
           "corrective_rate": float(corr[hit].mean()) if hit.sum() else None,
           "from_context_units": int((hit & ctx).sum()),
           "corrective_rate_from_context": float(corr[hit & ctx].mean()) if (hit & ctx).sum() else None,
           "corrective_rate_from_centre": float(corr[hit & ~ctx].mean()) if (hit & ~ctx).sum() else None}
    return out


def observability_profile(d, mask):
    """Temporal class of every unit (erroneous or not) and of the centre-unobservable ones."""
    m = mask & d["valid"]
    cls = d["cls"][m]
    nonA = cls[(cls != "A") & (cls != "D")]
    return {"all_units": dict(Counter(cls)), "centre_unobservable_units": int(len(nonA)),
            "B_share_of_centre_unobservable": float((nonA == "B").mean()) if len(nonA) else None}


RULE = {"eligible": {"min_precision": 0.5, "max_fp": 0.05, "min_episodes": 20, "min_sequences": 5},
        "gate_stage1_temporal": {"min_temporal_only_episodes": 5, "min_episode_catch": 0.15},
        "test_minimum": {"min_episodes": 20, "min_sequences": 5, "min_normal_units": 200}}


def select(fr):
    c = {}
    for fam, r in fr.items():
        t = r["oracle_temporal"]
        el = (t["precision"] is not None and t["precision"] >= RULE["eligible"]["min_precision"] and t["fp_rate"] is not None
              and t["fp_rate"] <= RULE["eligible"]["max_fp"] and r["episodes"] >= RULE["eligible"]["min_episodes"]
              and r["episode_sequences"] >= RULE["eligible"]["min_sequences"])
        c[fam] = {"eligible": bool(el), "score_episodes_caught_temporal": t["episodes_caught"], "precision": t["precision"],
                  "fp_rate": t["fp_rate"], "episodes": r["episodes"], "episode_sequences": r["episode_sequences"],
                  "episode_catch": t["episode_catch"], "temporal_only_episodes": r["temporal_only_episodes"]}
    el = [k for k, v in c.items() if v["eligible"]]
    sel = max(el, key=lambda k: (c[k]["score_episodes_caught_temporal"], c[k]["episodes"])) if el else None
    gate = None
    if sel:
        g = RULE["gate_stage1_temporal"]
        gate = bool(c[sel]["temporal_only_episodes"] >= g["min_temporal_only_episodes"] and (c[sel]["episode_catch"] or 0) >= g["min_episode_catch"])
    return {"candidates": c, "selected": sel, "stage1_temporal_gate": gate, "rule": RULE}


def cmd_census(a):
    U = unit_table(a.part)
    np.savez_compressed(W / f"units_{a.part}.npz", **{k: v for k, v in U.items()})
    F = family_units(U)
    rep = {"schema": "animcv.w157.census.v1", "part": a.part, "band": S.BAND, "context_s": S.CONTEXT_S, "rule": RULE}
    groups = {}
    for pop in np.unique(U["pop"]):
        for role in np.unique(U["role"][U["pop"] == pop]):
            groups[f"{pop}:{role}"] = (U["pop"] == pop) & (U["role"] == role)
    if a.part == "trainval":
        groups["POOLED_TRAINVAL"] = np.ones(len(U["seq"]), bool)
        groups["HELD_OUT_VAL"] = U["role"] == "VAL"
    else:
        groups["POOLED_3DPW_TEST"] = np.isin(U["pop"], ["P_W", "P_H"])
    # amendment 2: condition-A tau per population, chosen on its VAL role
    if a.part == "trainval":
        taus = {}
        for fam, d in F.items():
            inst, _ = cue_units(U, fam)
            for pop in ("P_W", "P_H"):
                mm = (d["pop"] == pop) & (d["role"] == "VAL") & d["valid"]
                taus[f"{fam}|{pop}"] = choose_tau(d["st"][mm], inst[mm])
        rep["condition_A_tau"] = taus
    else:
        taus = json.loads((W / "census_trainval.json").read_text())["condition_A_tau"]
    for name, mrow in groups.items():
        rep[name] = {"distribution": distribution(U, mrow), "families": {}}
        for fam, d in F.items():
            mm = mrow[d["row"]]
            rep[name]["families"][fam] = family_report(d, mm, ci=name.startswith("POOLED"))
            rep[name]["families"][fam]["corrective_temporal_oracle"] = corrective_report(U, d, fam, mm)
            rep[name]["families"][fam]["observability_profile"] = observability_profile(d, mm)
            inst, det = cue_units(U, fam)
            pops = np.unique(d["pop"][mm & d["valid"]])
            if len(pops) == 1:
                tau = taus.get(f"{fam}|{'P_H' if pops[0] == 'P_X' else pops[0]}")
                rep[name]["families"][fam]["condition_A"] = cue_report(d, mm, inst, None if pops[0] == "P_X" else det, tau)
        print(name, {f: (v["episodes"], v["oracle_temporal"]["episodes_caught"], v["temporal_only_episodes"],
                         round(v["oracle_temporal"]["precision"] or 0, 2), round(v["oracle_temporal"]["fp_rate"] or 0, 3))
                     for f, v in rep[name]["families"].items()}, flush=True)
    if a.part == "trainval":
        rep["selection"] = select(rep["POOLED_TRAINVAL"]["families"])
        print(json.dumps(rep["selection"], indent=1, default=float))
    else:
        sel = json.loads((W / "census_trainval.json").read_text())["selection"]["selected"]
        if sel:
            r = rep["POOLED_3DPW_TEST"]["families"][sel]
            t = RULE["test_minimum"]
            rep["test_sample_rule"] = {"family": sel, "episodes": r["episodes"], "sequences": r["episode_sequences"],
                                       "normal_units": r["normal_units"],
                                       "met": bool(r["episodes"] >= t["min_episodes"] and r["episode_sequences"] >= t["min_sequences"]
                                                   and r["normal_units"] >= t["min_normal_units"])}
            print(rep["test_sample_rule"])
    # episode list (for review selection)
    eps = []
    for fam, d in F.items():
        e = np.unique(d["eid"][d["eid"] >= 0])
        for e_ in e:
            ii = np.where(d["eid"] == e_)[0]
            k = ii[np.nanargmax(d["err"][ii])]
            eps.append({"family": fam, "pop": str(d["pop"][k]), "role": str(d["role"][k]), "seq": str(d["seq"][k]),
                        "track": U["track"][d["row"][k]], "frame": int(U["frame"][d["row"][k]]), "limb": int(d["limb"][k]),
                        "units": int(len(ii)), "peak_err": float(d["err"][k]), "class": str(d["cls"][k]),
                        "oracle_center": bool(d["c"][ii].any()), "oracle_temporal": bool(d["t_flag"][ii].any())})
    rep["episodes_list"] = eps
    (W / f"census_{a.part}.json").write_text(json.dumps(rep, indent=1, default=float))


def cmd_cross(a):
    integ = json.loads((W / "integrity.json").read_text())
    for seq, v in integ["3dpw"].items():
        d = pickle.load(open(SEQ3DPW / v["split"] / f"{seq}.pkl", "rb"), encoding="latin1")
        v.pop("img_frame_ids_identity", None)
        v.pop("img_frame_ids_60hz_identity", None)
        ids = np.asarray(d["img_frame_ids"])
        v["img_frame_ids_60hz"] = {"first": int(ids[0]), "steps": sorted(set(np.diff(ids).tolist())), "max_step": int(np.diff(ids).max())}
    integ.update(integrity_cross())
    (W / "integrity.json").write_text(json.dumps(integ, indent=1, default=float))
    print(json.dumps({k: v for k, v in integ.items() if k not in ("3dpw", "3dhp")}, indent=1, default=float))
    integ["checks"] = {"image_count_equals_frames": all(v["images"] == v["frames"] for v in integ["3dpw"].values()),
                       "sequences_with_60hz_gap_gt_4": {s: v["img_frame_ids_60hz"]["max_step"] for s, v in integ["3dpw"].items()
                                                        if v["img_frame_ids_60hz"]["max_step"] > 4},
                       "bank_gt_ok": integ["bank_vs_tracks"]["gt_max_joint_m"]["median"] <= 0.005 and integ["bank_vs_tracks"]["gt_max_joint_m"]["p99"] <= 0.02,
                       "bank_det_ok": integ["bank_vs_tracks"]["det_max_px"]["median"] <= 1.0,
                       "hmr_rows_ok": integ["hmr_rows_vs_bank"]["mismatch"] == 0,
                       "3dhp_fit_ok": all(v["pinhole_fit"]["residual_median_px"] <= 2 for v in integ["3dhp"].values())}
    (W / "integrity.json").write_text(json.dumps(integ, indent=1, default=float))
    print(json.dumps(integ["checks"], indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("gt")
    sub.add_parser("cross")
    c = sub.add_parser("census")
    c.add_argument("--part", choices=("trainval", "test"), required=True)
    a = ap.parse_args()
    {"gt": cmd_gt, "cross": cmd_cross, "census": cmd_census}[a.cmd](a)


if __name__ == "__main__":
    main()
