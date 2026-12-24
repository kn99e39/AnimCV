"""W161 data: real-sequence stores (3DPW TRAIN / VAL / TEST), VAL_FIT error bank, synthetic-engine statistics fitted on
3DPW TRAIN, the synthetic evidence / init engine for AMASS, and the window datasets used by w161_train.py.

    python w161_data.py stores  --split train|validation|test   -> W/store/<split>/<seq>__a<k>.npz
    python w161_data.py bank                                    -> W/store/error_bank.npz       (VAL_FIT only)
    python w161_data.py synthfit                                -> W/store/synth_stats.npz      (3DPW TRAIN only)
    python w161_data.py amasspack                               -> W/store/amass_<split>.npz    (packed GT + labels)
    python w161_data.py gates                                   -> W/gates/G0.3_wholebody.json, G0.4_depth.json (VAL)

Coordinates: camera frame OpenCV; root rotation of every R array is camera-frame; joint rotations 22/23 = identity.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w161_common as C  # noqa: E402
import w161_geom as G  # noqa: E402

S = C.W / "store"
PERC = C.W / "perception"
T_WIN = 96
FPS = 30.0
SCORE_BINS = np.array([0.3, 0.5, 0.7])                 # bins: <0.3, 0.3-0.5, 0.5-0.7, >=0.7
KP_ANCHOR = [15, 15, 15, 15, 15, 16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8, 10, 10, 7, 11, 11, 8, 15, 15, 15, 15, 15, 15,
             20, 22, 22, 21, 23, 23]
HAND_KP = {"L": (29, 30, 31), "R": (32, 33, 34)}


def split_of(seq):
    for sp in ("train", "validation", "test"):
        if (C.SEQ3DPW / sp / f"{seq}.pkl").exists():
            return sp
    raise KeyError(seq)


def score_bin(sc):
    return np.digitize(sc, SCORE_BINS)


# ------------------------------------------------------------------------------------------- real stores --------
def mask_flags(m4, xy):
    """m4 (T,h,w) bool at 1/4 res, xy (T,K,2) px -> (T,K) {0,1}."""
    T, h, w = m4.shape
    u = np.floor(np.nan_to_num(xy[..., 0], nan=-1) / 4).astype(int)
    v = np.floor(np.nan_to_num(xy[..., 1], nan=-1) / 4).astype(int)
    ok = (u >= 0) & (v >= 0) & (u < w) & (v < h)
    out = np.zeros(u.shape, np.float32)
    tt = np.broadcast_to(np.arange(T)[:, None], u.shape)
    out[ok] = m4[tt[ok], v[ok], u[ok]]
    return out


def near_other(xy, others, side):
    """xy (T,K,2); others: list over frames of (n,2) arrays of other-person keypoints; side (T,) box side -> (T,K)."""
    T = len(xy)
    out = np.zeros(xy.shape[:2], np.float32)
    for t in range(T):
        o = others[t]
        if o is None or len(o) == 0 or not np.isfinite(side[t]):
            continue
        d = np.linalg.norm(xy[t][:, None] - o[None], axis=-1).min(1)
        out[t] = d < 0.05 * side[t]
    return out


def R_from_pose72(pose):
    R = C.rodrigues(np.asarray(pose, float).reshape(-1, 24, 3))
    R[:, 22:] = np.eye(3)
    return R


def cmd_stores(a):
    from w161_perceive import load_mask4, seqs_of, actors_of
    out = S / a.split
    out.mkdir(parents=True, exist_ok=True)
    for seq in a.seqs or seqs_of(a.split):
        ks = actors_of(a.split, seq)
        gts = {k: np.load(C.W / "gt/3dpw" / a.split / f"{seq}__a{k}.npz") for k in ks}
        pgs = {k: np.load(PERC / "gt" / a.split / f"{seq}__a{k}.npz") for k in ks}
        tracks = None
        if a.split != "train":
            tz = np.load(C.W / "assoc" / a.split / f"{seq}__tracks.npz")
            tracks = {int(t): (tz[f"t{t}_kf"], tz[f"t{t}_kp"]) for t in tz["ids"]}
        for k in ks:
            gt, pg = gts[k], pgs[k]
            T = len(gt["valid"])
            dw = np.load(PERC / "dwpose" / a.split / f"{seq}__a{k}.npz")
            xy, sc = C.wholebody_to_k35(dw["kp133"].astype(np.float64), dw["sc133"].astype(np.float64))
            box = dw["box"].astype(np.float64)
            box[dw["box_src"] == 0] = np.nan
            side = box[:, 2] - box[:, 0]
            m4, _ = load_mask4(PERC / "sam2" / a.split / f"{seq}__a{k}.npz")
            inm = mask_flags(m4, xy)
            others = [None] * T
            if a.split == "train":
                for k2 in ks:
                    if k2 == k:
                        continue
                    uv = pgs[k2]["joints_uv"]
                    for t in range(T):
                        if pgs[k2]["valid"][t]:
                            others[t] = uv[t] if others[t] is None else np.concatenate([others[t], uv[t]])
            else:
                az = np.load(C.W / "assoc" / a.split / f"{seq}__a{k}.npz")
                for tid, (kf, kp) in tracks.items():
                    for i, f in enumerate(kf):
                        if f >= T or az["assigned"][f] == tid:
                            continue
                        pts = kp[i][kp[i][:, 2] >= 0.3, :2]
                        others[f] = pts if others[f] is None else np.concatenate([others[f], pts])
            nob = near_other(xy, others, side)
            dpath = PERC / "depth" / a.split / f"{seq}__a{k}.npz"
            depth = np.load(dpath)["depth_kp"].astype(np.float64) if dpath.exists() else None
            K = gt["K"]
            ev = G.evidence_features(xy, sc, box, K, inm, nob, depth)
            rec = {"R_gt": G.rot_to_6d(gt["R"]).astype(np.float32), "betas": gt["betas"], "gender": gt["gender"], "valid": gt["valid"],
                   "K": K, "ev": ev, "xy": xy.astype(np.float32), "sc": sc.astype(np.float32), "box": box.astype(np.float32),
                   "inmask": inm, "nearother": nob, "depth_raw": np.zeros((T, C.K), np.float32) if depth is None else depth.astype(np.float32),
                   "has_depth": depth is not None, "joints_cam": gt["joints_cam"], "trans_c": gt["trans_c"],
                   "frames": np.arange(T), "time_s": np.arange(T) / FPS}
            for var in C.VARIANTS:
                rec[f"active_{var}"] = gt[f"active_{var}"]
                rec[f"phase_{var}"] = gt[f"phase_{var}"]
            rec["hard_neg"] = gt["hard_neg"]
            rec["dist"] = gt["dist"]
            if a.split != "train":
                for name in ("stitched", "longest", "oracle"):
                    pose = az[f"{name}_pose"]
                    av = np.isfinite(pose).all(1)
                    R = R_from_pose72(np.nan_to_num(pose))
                    rec[f"init_{name}_6d"] = G.rot_to_6d(R).astype(np.float32)
                    rec[f"init_{name}_avail"] = av
                    b = az[f"{name}_betas"]
                    rec[f"init_{name}_betas"] = np.nanmedian(b[av], 0) if av.any() else np.zeros(10)
                    rec[f"init_{name}_track"] = az[f"{name}_track"]
                rec["assigned"] = az["assigned"]
                rec["oracle_track"] = az["oracle"]
                rec["box_src"] = az["subject_box_src"]
            np.savez_compressed(out / f"{seq}__a{k}.npz", **rec)
            print(a.split, seq, k, T, flush=True)


# ------------------------------------------------------------------------------------------- error bank ---------
def cmd_bank(a):
    """VAL_FIT only: residual rotation trajectories of WHAM-stitched vs GT (E = R_wham R_gt^T per joint, local, camera
    root), availability masks, per-joint geodesic quantiles, WHAM-vs-GT beta differences."""
    E, AV, BD, ERR = [], [], [], []
    for seq in C.VAL_FIT:
        for f in sorted((S / "validation").glob(f"{seq}__a*.npz")):
            z = np.load(f)
            Rg = rot6d_np(z["R_gt"])
            Rw = rot6d_np(z["init_stitched_6d"])
            av = z["init_stitched_avail"] & z["valid"]
            Er = Rw @ np.swapaxes(Rg, -1, -2)
            rv = G.so3_log(Er).astype(np.float32)
            rv[:, 22:] = 0
            rv[~av] = 0
            E.append(rv)
            AV.append(z["init_stitched_avail"])
            ERR.append(G.geodesic(Rw[av], Rg[av]))
            BD.append(z["init_stitched_betas"] - z["betas"][:10])
    lens = np.array([len(e) for e in E])
    err = np.concatenate(ERR)
    q = np.quantile(err, [0.25, 0.5, 0.75, 0.9, 0.95], axis=0)            # (5,24)
    np.savez_compressed(S / "error_bank.npz", rv=np.concatenate(E), avail=np.concatenate(AV), lens=lens, joint_err_q=q,
                        beta_diff=np.stack(BD), sequences=np.array(C.VAL_FIT))
    print("bank frames", lens.sum(), "median err deg", np.degrees(q[1]).round(1).tolist())


def rot6d_np(x):
    a1, a2 = x[..., :3], x[..., 3:]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    b2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
    return np.stack([b1, b2, np.cross(b1, b2)], -1)


# ---------------------------------------------------------------------------------------- synthetic stats -------
def cmd_synthfit(a):
    """3DPW TRAIN only: per-keypoint mesh vertex, residual pools per (keypoint, score bin), score windows, in-mask
    rates per (keypoint, score bin), depth-feature regression and residuals, visibility of real keypoints."""
    rng = np.random.default_rng(0)
    files = sorted((S / "train").glob("*.npz"))
    body_n = C.Body("neutral")
    v0, _ = body_n.rest(np.zeros(10))
    # candidate vertices per keypoint: dominant-weight vertices of the anchor joint and its neighbours within 12 cm
    _, J0 = body_n.rest(np.zeros(10))
    cand = []
    for k in range(C.K):
        j = KP_ANCHOR[k]
        if k in (0, 24):
            cv = np.where(np.linalg.norm(v0 - v0[C.NOSE_VERTEX], axis=1) < 0.03)[0]
        else:
            cv = np.where(np.linalg.norm(v0 - J0[j], axis=1) < 0.12)[0]
        if len(cv) > 160:
            cv = cv[C.fps_subset(v0[cv], 160)]
        cand.append(cv)
    allc = np.unique(np.concatenate(cand))
    pos = {c: i for i, c in enumerate(allc)}
    D = [[] for _ in range(C.K)]
    frames_used = 0
    bodies = {}
    for f in files:
        z = np.load(f)
        g = str(z["gender"])
        bodies.setdefault(g, C.Body(g))
        body = bodies[g]
        Rg = rot6d_np(z["R_gt"])
        ok = z["valid"] & np.isfinite(z["box"]).all(1)
        idx = np.where(ok)[0]
        if len(idx) == 0:
            continue
        idx = rng.choice(idx, min(len(idx), 120), replace=False)
        Vc = body.forward(Rg[idx], z["betas"], z["trans_c"][idx], verts=allc)["verts"]
        uv = C.project(z["K"], Vc)                                            # (n, nc, 2)
        side = (z["box"][idx, 2] - z["box"][idx, 0])
        for k in range(C.K):
            good = z["sc"][idx, k] >= 0.5
            if not good.any():
                continue
            ci = [pos[c] for c in cand[k]]
            d = np.linalg.norm(uv[good][:, ci] - z["xy"][idx[good], k][:, None], axis=-1) / side[good][:, None]
            D[k].append(d)
        frames_used += len(idx)
    kv = np.array([cand[k][np.argmin(np.median(np.concatenate(D[k]), 0))] for k in range(C.K)])
    # residual pools, in-mask rates, depth regression, score windows
    res = [[[] for _ in range(4)] for _ in range(C.K)]
    inm = np.zeros((C.K, 4, 2))
    dfeat_real, dfeat_gt = [], []
    windows = []
    occ_stats = np.zeros((2, 4))
    for f in files:
        z = np.load(f)
        g = str(z["gender"])
        body = bodies[g]
        Rg = rot6d_np(z["R_gt"])
        T = len(Rg)
        fk = body.forward(Rg, z["betas"], z["trans_c"], verts=kv)
        Xc, Jc = fk["verts"], fk["joints"]
        uv = C.project(z["K"], Xc)
        box = z["box"].astype(np.float64)
        side = box[:, 2] - box[:, 0]
        ok = z["valid"] & np.isfinite(side)
        b = score_bin(z["sc"])
        r = (z["xy"] - uv) / side[:, None, None]
        for k in range(C.K):
            for bi in range(4):
                m = ok & (b[:, k] == bi) & np.isfinite(r[:, k]).all(-1)
                if m.any():
                    res[k][bi].append(r[m, k].astype(np.float32))
                    inm[k, bi, 0] += z["inmask"][m, k].sum()
                    inm[k, bi, 1] += m.sum()
        occ = G.occluded(Xc, Jc)
        for o in (0, 1):
            for bi in range(4):
                occ_stats[o, bi] += ((occ == bool(o)) & ok[:, None] & (b == bi)).sum()
        if bool(z["has_depth"]):
            dgt = G.evidence_features(uv, np.ones_like(z["sc"]), box, z["K"], np.ones_like(z["sc"]), np.zeros_like(z["sc"]),
                                      1.0 / np.maximum(Xc[..., 2], 0.1))[..., 7]
            pres = z["ev"][..., 8] > 0
            m = ok[:, None] & pres
            dfeat_real.append(z["ev"][..., 7][m])
            dfeat_gt.append(dgt[m])
        for s0 in range(0, T - T_WIN + 1, T_WIN // 2):
            if ok[s0:s0 + T_WIN].mean() > 0.9:
                windows.append(z["sc"][s0:s0 + T_WIN].astype(np.float16))
    pools, offs = [], np.zeros((C.K, 4, 2), np.int64)
    n = 0
    for k in range(C.K):
        for bi in range(4):
            arr = np.concatenate(res[k][bi]) if res[k][bi] else np.zeros((1, 2), np.float32)
            arr = arr[np.isfinite(arr).all(1)]
            arr = np.clip(arr, -1.0, 1.0)
            if len(arr) > 4000:
                arr = arr[rng.choice(len(arr), 4000, replace=False)]
            pools.append(arr)
            offs[k, bi] = (n, n + len(arr))
            n += len(arr)
    dr = np.concatenate(dfeat_real) if dfeat_real else np.zeros(1)
    dg = np.concatenate(dfeat_gt) if dfeat_gt else np.zeros(1)
    slope = float((dr * dg).sum() / max((dg * dg).sum(), 1e-9))
    dres = dr - slope * dg
    if len(dres) > 20000:
        dres = dres[rng.choice(len(dres), 20000, replace=False)]
    np.savez_compressed(S / "synth_stats.npz", kp_vertex=kv, res_pool=np.concatenate(pools), res_off=offs,
                        inmask_rate=inm[..., 0] / np.maximum(inm[..., 1], 1), score_windows=np.stack(windows),
                        depth_slope=slope, depth_res=dres.astype(np.float32), occ_bin_counts=occ_stats, frames_used=frames_used)
    print("kp vertices", kv.tolist(), "windows", len(windows), "depth slope", round(slope, 3), "occ x bin", occ_stats.tolist())


# --------------------------------------------------------------------------------------------- AMASS pack -------
NOISE_LAGS = (1, 3, 10, 30)


def fit_two_ar(c):
    """Autocorrelation c at NOISE_LAGS -> (a, rho_slow, rho_fast) of a * rho_slow^lag + (1 - a) * rho_fast^lag."""
    lag = np.array(NOISE_LAGS, float)
    a, rs, rf = np.meshgrid(np.linspace(0, 1, 41), [0.95, 0.97, 0.98, 0.99, 0.995, 0.998], [0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9], indexing="ij")
    m = a[..., None] * rs[..., None] ** lag + (1 - a[..., None]) * rf[..., None] ** lag
    i = np.unravel_index(((m - np.asarray(c)) ** 2).sum(-1).argmin(), a.shape)
    return float(a[i]), float(rs[i]), float(rf[i])


def cmd_noisecorr(a):
    """3DPW TRAIN only: temporal correlation of the evidence noise per keypoint (2D residual, depth residual, in-mask flag).
    Residuals are mapped to normal scores within (keypoint, score bin), i.e. the latent of the pool sampler."""
    from scipy.special import ndtri
    st = np.load(S / "synth_stats.npz")
    kv = st["kp_vertex"]
    seqs = []
    for f in sorted((S / "train").glob("*.npz")):
        z = np.load(f)
        fk = C.Body(str(z["gender"])).forward(rot6d_np(z["R_gt"]), z["betas"], z["trans_c"], verts=kv)
        uv = C.project(z["K"], fk["verts"])
        box = z["box"].astype(np.float64)
        side = box[:, 2] - box[:, 0]
        ok = (z["valid"] & np.isfinite(side))[:, None] & np.isfinite(z["xy"]).all(-1)
        one = np.ones_like(z["sc"])
        with np.errstate(all="ignore"):
            dg = G.evidence_features(uv, one, box, z["K"], one, 0 * one, 1.0 / np.maximum(fk["verts"][..., 2], 0.1))[..., 7]
        r = (z["xy"] - uv) / side[:, None, None]
        x = np.stack([r[..., 0], r[..., 1], z["ev"][..., 7] - float(st["depth_slope"]) * dg, z["inmask"].astype(float)], -1)
        seqs.append((x, ok, score_bin(z["sc"]), z["ev"][..., 8] > 0))
    X, OK, Bn, PR = (np.concatenate([q[i] for q in seqs]) for i in range(4))
    Z = np.full(X.shape, np.nan)
    for k in range(C.K):
        for bi in range(4):
            m = OK[:, k] & (Bn[:, k] == bi)
            for c in range(3):
                mm = m & PR[:, k] if c == 2 else m
                if mm.sum() > 1:
                    Z[mm, k, c] = ndtri((np.argsort(np.argsort(X[mm, k, c])) + 0.5) / mm.sum())
            if m.any():
                p_ = X[m, k, 3].mean()
                Z[m, k, 3] = (X[m, k, 3] - p_) / max(np.sqrt(p_ * (1 - p_)), 1e-6)
    ac = np.zeros((C.K, 4, len(NOISE_LAGS)))
    ends = np.cumsum([len(q[0]) for q in seqs])
    sid = np.searchsorted(ends, np.arange(len(Z)), side="right")
    for li, lag in enumerate(NOISE_LAGS):
        same = sid[lag:] == sid[:-lag]
        pr = np.where(same[:, None, None], Z[lag:] * Z[:-lag], np.nan)
        ac[..., li] = np.nan_to_num(np.nanmean(pr, 0))
    ac[:, 3] = np.sin(np.pi / 2 * np.clip(ac[:, 3], 0, 1))                 # binary flag -> latent correlation (exact at rate 0.5)
    par = np.array([[fit_two_ar(ac[k, c]) for c in range(4)] for k in range(C.K)])
    np.savez(S / "noise_corr.npz", autocorr=ac, params=par, lags=np.array(NOISE_LAGS))
    for c, nm in enumerate(("du", "dv", "depth", "in_mask")):
        print(nm, "autocorr at lags", NOISE_LAGS, ac[:, c].mean(0).round(3).tolist(), "mean slow share", par[:, c, 0].mean().round(3))


def cmd_amasspack(a):
    """Pack AMASS label files per split into one array file (frames concatenated, per-file offsets)."""
    for sp in ("train", "validation", "holdout"):
        files = sorted((C.W / "gt/amass" / sp).glob("*.npz"))
        P_, TR, A_, PH, HN, offs, meta = [], [], [], [], [], [0], []
        for f in files:
            z = np.load(f)
            P_.append(z["poses"])
            TR.append(z["trans"])
            A_.append(np.packbits(z["active_primary"], axis=-1))
            PH.append(z["phase_primary"])
            HN.append(np.packbits(z["hard_neg"], axis=-1))
            offs.append(offs[-1] + len(z["poses"]))
            meta.append({"id": f.stem, "gender": str(z["gender"]), "betas": z["betas"].tolist(), "fps": float(z["fps"]), "subset": str(z["subset"])})
        np.savez(S / f"amass_{sp}.npz", poses=np.concatenate(P_), trans=np.concatenate(TR), active=np.concatenate(A_),
                 phase=np.concatenate(PH), hard_neg=np.concatenate(HN), offs=np.array(offs))
        (S / f"amass_{sp}.json").write_text(json.dumps(meta))
        print(sp, len(files), offs[-1])


# ------------------------------------------------------------------------------------------- VAL gates ----------
def cmd_gates(a):
    """G0.3 (whole-body 2D on VAL) and G0.4 (depth sign on VAL)."""
    nose_e, hand_e = [], []
    dacc, dacc_wrong, n_d, n_dw = 0, 0, 0, 0
    for f in sorted((S / "validation").glob("*.npz")):
        seq, k = f.stem.split("__a")
        z = np.load(f)
        pg = np.load(PERC / "gt/validation" / f"{f.stem}.npz")
        bm = pg["box_mesh"]
        scale = np.sqrt((bm[:, 2] - bm[:, 0]) * (bm[:, 3] - bm[:, 1]))
        ok = z["valid"] & np.isfinite(scale) & np.isfinite(z["box"]).all(1)
        xy, sc = z["xy"], z["sc"]
        m = ok & (sc[:, 0] > 0)
        nose_e.append(np.linalg.norm(xy[m, 0] - pg["nose_uv"][m], axis=-1) / scale[m])
        for hi, h in enumerate(("L", "R")):
            hk = list(HAND_KP[h])
            hc = xy[:, hk].mean(1)
            mh = ok & (sc[:, hk].min(1) > 0)
            hand_e.append(np.linalg.norm(hc[mh] - pg["hand_uv"][mh, hi], axis=-1) / scale[mh])
        if bool(z["has_depth"]):
            Jc = z["joints_cam"]
            av = z["init_stitched_avail"]
            # WHAM camera-frame joints for the sign of wrist vs shoulder depth (root-relative is enough for the sign)
            Rw = rot6d_np(z["init_stitched_6d"])
            body = C.Body("neutral")
            fk = body.forward(Rw, z["init_stitched_betas"])["joints"]
            for (w_, s_, kw, ks) in ((20, 16, 9, 5), (21, 17, 10, 6)):
                dz = Jc[:, w_, 2] - Jc[:, s_, 2]
                dk = z["depth_raw"][:, kw] - z["depth_raw"][:, ks]
                pres = (z["ev"][:, kw, 8] > 0) & (z["ev"][:, ks, 8] > 0)
                mm = ok & pres & (np.abs(dz) >= 0.10)
                agree = np.sign(dk[mm]) == np.sign(-dz[mm])             # disparity larger = nearer
                dacc += agree.sum()
                n_d += mm.sum()
                wz = fk[:, w_, 2] - fk[:, s_, 2]
                wrong = mm & av & (np.sign(wz) != np.sign(dz))
                agree_w = np.sign(dk[wrong]) == np.sign(-dz[wrong])
                dacc_wrong += agree_w.sum()
                n_dw += wrong.sum()
    ne, he = np.concatenate(nose_e), np.concatenate(hand_e)
    g3 = {"median_nose_err_boxscale": float(np.median(ne)), "median_hand_centre_err_boxscale": float(np.median(he)),
          "frames_nose": int(len(ne)), "frames_hand": int(len(he)),
          "G0.3_pass": bool(np.median(ne) <= 0.05 and np.median(he) <= 0.08),
          "box_scale": "sqrt(w*h) of the GT-projected mesh box", "hand_centre": "mean of DWPose wrist, middle MCP, fingertip centroid vs projected GT hand-region centroid"}
    g4 = {"sign_accuracy": float(dacc / max(n_d, 1)), "frames": int(n_d), "sign_accuracy_where_wham_wrong": float(dacc_wrong / max(n_dw, 1)),
          "frames_wham_wrong": int(n_dw), "G0.4_pass": bool(dacc / max(n_d, 1) >= 0.70 and dacc_wrong / max(n_dw, 1) >= 0.50),
          "rule": "VAL frames with |GT z(wrist) - z(shoulder)| >= 10 cm; DAv2 relative inverse depth sign vs GT"}
    (C.W / "gates").mkdir(parents=True, exist_ok=True)
    (C.W / "gates/G0.3_wholebody.json").write_text(json.dumps(g3, indent=1))
    (C.W / "gates/G0.4_depth.json").write_text(json.dumps(g4, indent=1))
    print(json.dumps(g3), json.dumps(g4))


EV_CHANNELS = ("u", "v", "ray_x", "ray_y", "score", "in_mask", "near_other", "depth", "present")


def _win_summary(ev):
    """(T,35,9) window -> per channel [mean, std, mean |temporal diff|] over present keypoints."""
    pres = ev[..., 8] > 0
    out = []
    for c in range(ev.shape[-1]):
        x = ev[..., c]
        v = x[pres] if pres.any() else np.zeros(1)
        dx = np.abs(np.diff(x, axis=0))[(pres[1:] & pres[:-1])] if pres.sum() > 1 else np.zeros(1)
        out.append([float(v.mean()), float(v.std()), float(dx.mean()) if dx.size else 0.0])
    return np.array(out)


def _cv_auc(Xa, Xb, folds=5, seed=161):
    """5-fold logistic-regression AUC separating Xa (label 1) from Xb (label 0)."""
    X = np.concatenate([Xa, Xb])
    y = np.concatenate([np.ones(len(Xa)), np.zeros(len(Xb))])
    rng = np.random.default_rng(seed)
    fid = rng.integers(0, folds, len(y))
    sc = np.zeros(len(y))
    for f in range(folds):
        tr, te = fid != f, fid == f
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Xn = (X - mu) / sd
        Xn = np.concatenate([Xn, np.ones((len(Xn), 1))], 1)
        w = np.zeros(Xn.shape[1])
        for _ in range(300):
            p_ = 1 / (1 + np.exp(-(Xn[tr] @ w)))
            w -= 0.5 * (Xn[tr].T @ (p_ - y[tr]) / tr.sum() + 1e-3 * w)
        sc[te] = Xn[te] @ w
    o = np.argsort(sc)
    r = np.empty(len(sc))
    r[o] = np.arange(1, len(sc) + 1)
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cmd_simreal(a):
    """G0.7 (descriptive): per-channel two-sample classifier AUC, synthetic AMASS TRAIN windows vs real 3DPW TRAIN
    windows (evidence channels; init error summary).  Synthetic numbers are never evidence for a hypothesis."""
    from w161_synth import Engine, AmassSynth, Real3DPW
    g4 = json.loads((C.W / "gates/G0.4_depth.json").read_text()) if (C.W / "gates/G0.4_depth.json").exists() else {"G0.4_pass": False}
    E = Engine(use_depth=bool(g4.get("G0.4_pass")), contamination=True, occlusion=True)
    syn = AmassSynth("train", E)
    real = Real3DPW("train", sorted({f.stem.split("__a")[0] for f in (S / "train").glob("*.npz")}), E, real_init=False)
    rng = np.random.default_rng(1617)
    n = min(a.n, len(real))
    ri = rng.choice(len(real), n, replace=False)
    si = rng.choice(len(syn), n, replace=False)
    Rs = np.stack([_win_summary(real.item(int(i), np.random.default_rng(int(i)))["ev"]) for i in ri])
    Ss = np.stack([_win_summary(syn.item(int(i), np.random.default_rng(int(i)))["ev"]) for i in si])
    res = {"n_windows_each": int(n), "use_depth": E.use_depth, "per_channel_auc": {}, "note": "descriptive only"}
    for c, nm in enumerate(EV_CHANNELS):
        if nm == "depth" and not E.use_depth:
            continue
        res["per_channel_auc"][nm] = _cv_auc(Ss[:, c], Rs[:, c])
    res["all_channels_auc"] = _cv_auc(Ss.reshape(n, -1), Rs.reshape(n, -1))
    (C.W / "gates/G0.7_sim_real.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("stores")
    p.add_argument("--split", required=True)
    p.add_argument("--seqs", nargs="*")
    for n in ("bank", "synthfit", "noisecorr", "amasspack", "gates"):
        sub.add_parser(n)
    p = sub.add_parser("simreal")
    p.add_argument("--n", type=int, default=1500)
    a = ap.parse_args()
    {"stores": cmd_stores, "bank": cmd_bank, "synthfit": cmd_synthfit, "noisecorr": cmd_noisecorr, "amasspack": cmd_amasspack, "gates": cmd_gates, "simreal": cmd_simreal}[a.cmd](a)


if __name__ == "__main__":
    main()
