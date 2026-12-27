"""W162 data for the representation study: 3DPW TRAIN association, per-track stores, windows and candidate motions.

    python w162_data.py assoc                            WHAM on TRAIN -> subject track by the W161 mask rule (W2/assoc/train)
    python w162_data.py store --split train|validation|test       -> W2/store/<split>/<seq>__a<k>.npz   (30 fps, no images)
    python w162_data.py whamcheck                        WHAM error by split (declared check: TRAIN more than 20 % below VAL?)
    python w162_data.py gtfit                            frames whose ground truth does not fit the picture -> W2/store_fit/<split>/<track>.npy

Windows: 48 crop frames (15 fps), starts on a grid of 24, one window list for every arm.  Candidates: WHAM with its own errors, GT,
edited motions, or none.  Inputs never contain GT shape, GT translation or GT boxes on VAL / TEST.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w161_common as C  # noqa: E402
import w161_geom as G  # noqa: E402
import w162_common as W  # noqa: E402

W2 = W.W2
STORE, CROPS, FEAT = W2 / "store", W2 / "data/crops", W2 / "feat"
T_WIN, GRID_STEP, MIN_RUN = 48, 24, 16
FPS15 = 15.0
CROP_H = 1024.0
TRAIN_EDITS = ("arm_swap", "legs_swap", "hand_offset", "arm_frozen", "yaw", "other_person", "jitter")   # held out: mirror, time_shift, other_clip
MIX = {"none": 0.25, "gt": 0.15, "wham": 0.45, "edit": 0.15}
BONES = ((16, 18, 9, 10, 1.0), (18, 20, 10, 11, 1.5), (20, 22, 11, 12, 0.5), (17, 19, 14, 15, 1.0), (19, 21, 15, 16, 1.5), (21, 23, 16, 17, 0.5),
         (1, 4, 18, 19, 1.0), (4, 7, 19, 20, 1.0), (7, 10, 20, 22, 0.5), (2, 5, 23, 24, 1.0), (5, 8, 24, 25, 1.0), (8, 11, 25, 27, 0.5),
         (0, 12, 4, 5, 1.0), (2, 1, 23, 18, 1.0), (17, 16, 14, 9, 1.0), (12, 15, 5, 6, 0.5))      # SMPL parent, child, 3DHP parent, child, weight


def rot6(x):
    from w161_data import rot6d_np
    return rot6d_np(np.asarray(x, float))


# --------------------------------------------------------------------------------------------- association --------
def cmd_assoc(a):
    import joblib
    import w161_assoc as A

    def load_tracks(split, seq):
        cid = "r_" + seq
        base = W2 / "wham_train" / cid
        ex = json.loads((base / "execution.json").read_text())
        if ex["status"] != "PASS":
            return None, ex
        out, trk = joblib.load(base / cid / "wham_output.pkl"), joblib.load(base / cid / "tracking_results.pth")
        return {int(t): {"frames": np.asarray(out[t]["frame_ids"], int), "pose": np.asarray(out[t]["pose"], np.float32), "trans": np.asarray(out[t]["trans"], np.float32),
                         "betas": np.asarray(out[t]["betas"], np.float32), "kf": np.asarray(trk[t]["frame_id"], int), "kp": np.asarray(trk[t]["keypoints"], np.float32),
                         "bbox": np.asarray(trk[t]["bbox"], np.float32)} for t in sorted(out)}, ex
    A.load_tracks, A.A = load_tracks, W2 / "assoc"
    A.cmd_run(argparse.Namespace(split="train", seqs=a.seqs))


def cmd_store(a):
    out = STORE / a.split
    out.mkdir(parents=True, exist_ok=True)
    neutral = C.Body("neutral")
    bodies = {}
    for f in sorted((C.W / "store" / a.split).glob("*__a*.npz")):
        seq, k = f.stem.rsplit("__a", 1)
        if seq in C.GT_CORRUPT or (out / f.name).exists():
            continue
        z = np.load(f)
        af = (W2 if a.split == "train" else C.W) / "assoc" / a.split / f.name
        if not af.exists():
            print("no association yet", f.stem, flush=True)
            continue
        az = np.load(af)
        g = str(z["gender"])
        if g not in bodies:
            bodies[g] = C.Body(g)
        if a.split == "train":
            from w161_data import R_from_pose72
            p = az["stitched_pose"]
            av = np.isfinite(p).all(1)
            w6 = G.rot_to_6d(R_from_pose72(np.nan_to_num(p)))
            b = az["stitched_betas"][av]
            betas = b.mean(0) if len(b) else np.zeros(10)
        else:
            av, w6, betas = z["init_stitched_avail"], z["init_stitched_6d"], z["init_stitched_betas"]
        Jg = bodies[g].rest(z["betas"])[1]
        filled = G.slerp_fill(rot6(w6), av)
        s = C.load_3dpw(a.split, seq)
        up = W.unit(np.asarray(s["cam_poses"], float)[:, :3, :3] @ np.array([0, 1.0, 0]))
        np.savez_compressed(out / f.name, gt6=z["R_gt"], valid=z["valid"], jrest_gt=Jg, root=z["trans_c"] + Jg[0], K=z["K"], up=up, wham6=G.rot_to_6d(filled).astype(np.float32),
                            wham_avail=av, jrest_in=neutral.rest(betas)[1], betas_in=betas, xy=z["xy"], sc=z["sc"], inmask=z["inmask"], nearother=z["nearother"],
                            depth=z["ev"][..., 7], active=z["active_primary"], hard_neg=z["hard_neg"])
        print(a.split, f.stem, f"wham {av.mean():.2f} valid {z['valid'].mean():.2f}", flush=True)


def hand_err(R, z, m):
    """Hand joint error in the chest frame (cm) with the GT skeleton (pose error only)."""
    def pts(Q):
        P, L = G.fk_local(Q, z["jrest_gt"])
        return np.einsum("tba,tjb->tja", L[:, 9], P[:, [22, 23]] - P[:, 9][:, None])
    return np.linalg.norm(pts(R[m]) - pts(rot6(z["gt6"])[m]), axis=-1) * 100


def cmd_whamcheck(a):
    out = {}
    for sp in ("train", "validation"):
        per, ang = {}, {}
        for f in sorted((STORE / sp).glob("*.npz")):
            z = np.load(f)
            m = z["valid"] & z["wham_avail"]
            if m.sum() < 30:
                continue
            seq = f.stem.rsplit("__a", 1)[0]
            R, Rg = rot6(z["wham6"]), rot6(z["gt6"])
            per.setdefault(seq, []).append(hand_err(R, z, m).mean())
            ang.setdefault(seq, []).append(np.degrees(G.geodesic(R[m][:, :22], Rg[m][:, :22])).mean(0))
        h = np.array([np.mean(v) for v in per.values()])
        A = np.stack([np.mean(v, 0) for v in ang.values()])
        out[sp] = {"hand_cm": float(h.mean()), "n_seq": len(h), "root_deg": float(A[:, 0].mean()), "local_deg": float(A[:, 1:].mean()), "per_joint_deg": A.mean(0).round(2).tolist()}
        if sp == "validation":
            sel = [i for i, s in enumerate(per) if s in C.VAL_FIT]
            out["val_fit"] = {"hand_cm": float(h[sel].mean()), "root_deg": float(A[sel, 0].mean()), "local_deg": float(A[sel, 1:].mean()), "per_joint_deg": A[sel].mean(0).round(2).tolist()}
    r = out["train"]["hand_cm"] / out["val_fit"]["hand_cm"]
    s = np.clip(np.array(out["val_fit"]["per_joint_deg"]) / np.maximum(out["train"]["per_joint_deg"], 1e-6), 1.0, 3.0)
    out["train_over_val_fit_hand"] = r
    out["scale_train_errors"] = bool(r < 0.8)
    out["error_scale_per_joint"] = s.round(3).tolist()
    (W2 / "results").mkdir(exist_ok=True)
    (W2 / "results/whamcheck.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


# ------------------------------------------------------------------------------------- ground truth and picture ---
FIT_PARTS = {"elbow_L": [7], "elbow_R": [8], "wrist_L": [9], "wrist_R": [10], "knee_L": [13], "knee_R": [14], "ankle_L": [15], "ankle_R": [16]}
FIT_CM, FIT_WIN, FIT_MIN = 12.0, 91, 15                                         # amendment A3, fixed before any W162 model was trained or scored


def gt_fits(uv, xy, sc, inmask, nearother, box, valid):
    """(T,) bool.  False where, over 3 s around the frame, one limb point of the projected ground truth lies more than 12 cm (scale of a 1.7 m person)
    from confident DWPose points both as projected and after the torso offset of the frame is removed: a shifted ground truth is no pose error, and
    neither is the constant offset between hip keypoints and mesh.  Frames without enough confident points are not judged (True)."""
    good = (sc >= 0.5) & (inmask > 0) & (nearother == 0) & valid[:, None]
    e = np.where(good[..., None], uv - xy, np.nan) / (np.maximum((box[:, 3] - box[:, 1]) / 1.2, 1) / 170)[:, None, None]
    tor = e[:, [5, 6, 11, 12]]
    n = np.isfinite(tor[..., 0]).sum(1)
    sh = np.where((n >= 3)[:, None], np.nansum(tor, 1) / np.maximum(n, 1)[:, None], np.nan)
    d = np.minimum(np.linalg.norm(e, axis=-1), np.linalg.norm(e - sh[:, None], axis=-1))
    h, bad = FIT_WIN // 2, np.zeros(len(d), bool)
    for k in FIT_PARTS.values():
        x = np.lib.stride_tricks.sliding_window_view(np.pad(d[:, k], ((h, h), (0, 0)), constant_values=np.nan), FIT_WIN, 0).reshape(len(d), -1)
        ok = np.isfinite(x).sum(1) >= FIT_MIN
        if ok.any():
            m = np.zeros(len(d))
            m[ok] = np.nanmedian(x[ok], 1)
            bad |= m > FIT_CM
    return ~bad


def fit_job(a):
    split, f = a
    z = np.load(f)
    kv = np.load(C.W / "store/synth_stats.npz")["kp_vertex"]
    V = C.Body(str(z["gender"])).forward(rot6(z["R_gt"]), z["betas"], z["trans_c"], verts=kv)["verts"]
    r = gt_fits(C.project(z["K"], V), z["xy"].astype(float), z["sc"], z["inmask"], z["nearother"], z["box"].astype(float), z["valid"].astype(bool))
    (W2 / "store_fit" / split).mkdir(parents=True, exist_ok=True)
    np.save(W2 / "store_fit" / split / f"{f.stem}.npy", r)
    v = z["valid"].astype(bool)
    return split, f.stem, int(v.sum()), int((v & ~r).sum())


def cmd_gtfit(a):
    from multiprocessing import Pool
    jobs = [(sp, f) for sp in ("train", "validation", "test") for f in sorted((C.W / "store" / sp).glob("*__a*.npz")) if f.stem.rsplit("__a", 1)[0] not in C.GT_CORRUPT]
    with Pool(3) as p:
        rows = p.map(fit_job, jobs, chunksize=1)
    out = {sp: {"valid_frames": sum(r[2] for r in rows if r[0] == sp), "misfit_frames": sum(r[3] for r in rows if r[0] == sp), "tracks": {r[1]: round(r[3] / max(r[2], 1), 3) for r in rows if r[0] == sp and r[3]}}
           for sp in ("train", "validation", "test")}
    (W2 / "results/gt_fit_frames.json").write_text(json.dumps(out, indent=1))
    clips = {}
    for sp in ("validation", "test"):
        for c in json.loads((W2 / "bench" / sp / "clips.json").read_text()):
            fn = W2 / "store_fit" / sp / f"{c['seq']}__a{c['actor']}.npy"
            share = float((~np.load(fn)[c["start"]:c["start"] + W.CLIP]).mean()) if fn.exists() else 0.0
            clips[c["id"]] = {"misfit_share": round(share, 3), "mismatch": share >= 0.5}
    (W2 / "results/gt_video_check.json").write_text(json.dumps({"rule": f"a limb point more than {FIT_CM} cm off with and without removing the torso offset, 3 s median; clip flagged at >= 50 % of its frames", "clips": clips}, indent=1))
    for sp in ("validation", "test"):
        x = [k for k, v in clips.items() if k.startswith(sp) and v["mismatch"]]
        print(sp, sum(k.startswith(sp) for k in clips), "benchmark clips, flagged", len(x), x)
    for sp, v in out.items():
        print(sp, v["valid_frames"], "valid frames,", round(v["misfit_frames"] / v["valid_frames"], 3), "do not fit;", dict(sorted(v["tracks"].items(), key=lambda q: -q[1])[:12]))


# ------------------------------------------------------------------------------------------------ windows ---------
def runs_of(frames):
    cut = np.flatnonzero(np.diff(frames) != 2) + 1
    return list(zip(np.concatenate([[0], cut]).astype(int), np.concatenate([cut, [len(frames)]]).astype(int)))


def window_index(frames):
    """[(start index in the crop list, number of real frames)]"""
    out = []
    for s, e in runs_of(frames):
        n = e - s
        if n < MIN_RUN:
            continue
        if n <= T_WIN:
            out.append((s, n))
            continue
        st = list(range(s, e - T_WIN + 1, GRID_STEP))
        if st[-1] != e - T_WIN:
            st.append(e - T_WIN)
        out += [(x, T_WIN) for x in st]
    return out


def box_align(X, box, K):
    """Pixel projection of root-relative camera-frame joints (T,24,3) placed so that their extent fits the subject box
    (side = 1.2 x extent).  Uses only the motion and the box, so every candidate is aligned by the same rule."""
    f, pp = np.array([K[0, 0], K[1, 1]]), K[:2, 2]
    c, ext = (box[:, :2] + box[:, 2:]) / 2, (box[:, 3] - box[:, 1]) / 1.2
    Z = f[0] * np.maximum(np.ptp(X[..., :2], axis=1).max(1), 0.3) / ext + 1e-3
    r = np.concatenate([(c - pp) / f * Z[:, None], Z[:, None]], 1)
    for _ in range(6):
        P = X + r[:, None]
        uv = P[..., :2] / np.maximum(P[..., 2:], 0.2) * f + pp
        lo, hi = uv.min(1), uv.max(1)
        s = (hi - lo).max(1) / ext
        r[:, 2] = np.clip(r[:, 2] * s, 0.5, 60)
        r[:, :2] = r[:, :2] * s[:, None] + (c - (lo + hi) / 2) / f * r[:, 2:3]
    P = X + r[:, None]
    return P[..., :2] / np.maximum(P[..., 2:], 0.2) * f + pp


def crop_norm(uv, M):
    """Pixels (T,n,2) -> crop coordinates, v in [-1,1] over the crop height, u in [-0.75,0.75]."""
    p = np.einsum("tab,tnb->tna", M[:, :, :2], uv) + M[:, None, :, 2]
    return np.stack([(p[..., 0] / CROP_H - 0.375) * 2, (p[..., 1] / CROP_H - 0.5) * 2], -1)


def grid_positions(h=16, w=12):
    r, c = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    return np.stack([((c + 0.5) / w * 0.75 - 0.375) * 2, ((r + 0.5) / h - 0.5) * 2], -1).reshape(-1, 2).astype(np.float32)


class TrackData:
    """One 3DPW actor track at the 15 fps crop frames."""

    def __init__(self, split, name, wham_scale=None):
        z = np.load(STORE / split / f"{name}.npz")
        c = np.load(CROPS / split / f"{name}.npz")
        self.split, self.name, self.seq, self.actor = split, name, name.rsplit("__a", 1)[0], int(name.rsplit("__a", 1)[1])
        self.frames, self.M, self.box, self.K = c["frames"], c["M"], c["box"], z["K"]
        self.mask = c["mask"].astype(np.float32).reshape(len(self.frames), -1) / 255
        f = self.frames
        self.gt, self.valid, self.Jg, self.Jin, self.up = rot6(z["gt6"][f]), z["valid"][f], z["jrest_gt"], z["jrest_in"], z["up"][f]
        self.wham, self.avail = rot6(z["wham6"][f]), z["wham_avail"][f]
        if wham_scale is not None:
            E = G.so3_log(np.swapaxes(self.gt, -1, -2) @ self.wham)
            E[:, :22] = E[:, :22] * np.asarray(wham_scale)[None, :, None]
            n = np.linalg.norm(E, axis=-1, keepdims=True)
            self.wham = self.gt @ C.rodrigues(E * np.minimum(1, 2.8 / np.maximum(n, 1e-6)))
        self.active, self.root = z["active"][f], z["root"][f]
        q = W2 / "store_fit" / split / f"{name}.npy"
        self.fit = np.load(q)[f] if q.exists() else np.ones(len(f), bool)           # ground truth fits the picture (amendment A3)
        uv = crop_norm(np.nan_to_num(z["xy"][f].astype(float)), self.M)
        pres = np.isfinite(z["xy"][f]).all(-1) & (z["sc"][f] > 0)
        self.kp = np.concatenate([np.clip(uv, -1.5, 1.5) * pres[..., None], np.stack([z["sc"][f] * pres, z["inmask"][f] * pres, z["nearother"][f] * pres, z["depth"][f], pres], -1)], -1).astype(np.float32)
        self.cam = np.concatenate([((self.box[:, :2] + self.box[:, 2:]) / 2 - self.K[:2, 2]) / np.array([self.K[0, 0], self.K[1, 1]]),
                                   np.log((self.box[:, 3] - self.box[:, 1]) / self.K[0, 0])[:, None] + 1.0], 1).astype(np.float32)
        self.windows = window_index(self.frames)


def candidate_inputs(R, J, box, K, M):
    """-> cand6, root-relative camera-frame positions, crop projection."""
    P, _ = G.fk_local(R, J)
    X = np.einsum("tab,tjb->tja", R[:, 0], P)
    return G.rot_to_6d(R).astype(np.float32), X.astype(np.float32), np.clip(crop_norm(box_align(X, box, K), M), -2, 2).astype(np.float32)


def hands_chest(R, J):
    P, L = G.fk_local(R, J)
    return np.einsum("tba,tjb->tja", L[:, 9], P[:, [22, 23]] - P[:, 9][:, None])


def edit(name, tr, sl, rng, pool):
    """Edited GT for a training window (15 fps) or None when the edit is not possible."""
    import w162_bench as B
    R = tr.gt[sl].copy()
    n = len(R)
    hand = "LR"[rng.integers(2)]
    if name in ("arm_swap", "legs_swap"):
        o = pool[rng.integers(len(pool))]
        if len(o.gt) < n:
            return None
        s = rng.integers(len(o.gt) - n + 1)
        j = B.ARM[hand] if name == "arm_swap" else B.LEGS
        R[:, j] = o.gt[s:s + n][:, j]
        return R
    if name == "hand_offset":
        z = {"Jrest": tr.Jg, "root": tr.root}
        X, Gg = W.fk_camera(R, tr.Jg, tr.root[sl])
        d = W.unit(rng.normal(size=3)) * rng.uniform(0.10, 0.35)
        w0, w1 = sorted(rng.integers(0, n, 2))
        w = np.ones(n) if rng.random() < 0.5 else ((np.arange(n) >= w0) & (np.arange(n) <= max(w1, w0 + 8))).astype(float)
        return B.set_arm(R, z, sl, hand, X[:, W.WRIST[hand]] + w[:, None] * np.einsum("tab,b->ta", Gg[:, 9], d))[0]
    if name == "arm_frozen":
        a = int(rng.integers(0, n - 12))
        e = int(min(n, a + rng.integers(12, n)))
        R[a:e, B.ARM[hand]] = R[a, B.ARM[hand]]
        return R
    if name == "yaw":
        return B.yaw(R, tr.up[sl], rng.choice([-1, 1]) * rng.uniform(25, 180))
    if name == "other_person":
        o = [q for q in pool if q.seq == tr.seq and q.actor != tr.actor]
        if not o:
            return None
        i = np.searchsorted(o[0].frames, tr.frames[sl])
        i = np.clip(i, 0, len(o[0].frames) - 1)
        return o[0].gt[i].copy()
    if name == "jitter":
        x = B.band_noise(max(n, 16), (22, 3), rng, lo=3.0, hi=15.0)[:n] if n >= 16 else rng.normal(size=(n, 22, 3))
        R[:, :22] = R[:, :22] @ C.rodrigues(x * rng.uniform(0.02, 0.12))
        return R
    raise KeyError(name)


class Windows:
    """Window dataset of one or more splits.  arm inputs: kp / tok (feature folder) / smpl (HMR2 output) / text (folder)."""

    def __init__(self, items, tok=None, smpl=False, text=None, train=True, seed=0, wham_scale=None, mix=None, token_drop=0.15, frame_drop=0.1, ev_drop=0.1):
        """items: [(split, sequence names or None)]"""
        self.tr, self.win = [], []
        self.tok_dir, self.smpl_on, self.text_dir, self.train = tok, smpl, text, train
        self.mix, self.token_drop, self.frame_drop, self.ev_drop = mix or MIX, token_drop, frame_drop, ev_drop
        for split, seqs in items:
            for f in sorted((STORE / split).glob("*.npz")):
                seq = f.stem.rsplit("__a", 1)[0]
                if (seqs is None or seq in seqs) and (CROPS / split / f.name).exists():
                    self.tr.append(TrackData(split, f.stem, wham_scale if split == "train" else None))
        for i, t in enumerate(self.tr):
            if train:
                t.valid = t.valid & t.fit                                            # no loss where the ground truth contradicts the video
            self.win += [(i, s, n) for s, n in t.windows]
        self.feat = {}
        self.grid = grid_positions()

    def __len__(self):
        return len(self.win)

    def _mm(self, kind, t):
        key = (kind, t.split, t.name)
        if key not in self.feat:
            if kind == "tok":
                self.feat[key] = np.load(FEAT / self.tok_dir / t.split / f"{t.name}.npy", mmap_mode="r")
            elif kind == "smpl":
                z = np.load(FEAT / "hmr2" / t.split / f"{t.name}__native.npz")
                self.feat[key] = ray_corrected(z["R"].astype(float), t.cam)
            else:
                z = np.load(FEAT / self.text_dir / t.split / f"{t.name}.npz")
                x, m = z["tok"], z["n"]
                self.feat[key] = {int(s): (x[i], int(m[i])) for i, s in enumerate(z["start"])}
        return self.feat[key]

    def sample(self, w, rng, cand=None, ev=None, override=None):
        """cand: None = draw; "wham" | "gt" | "none" | array (n,24,3,3).  ev: None or the condition name.  override: (track, start) of the evidence."""
        ti, s, n = self.win[w]
        t = self.tr[ti]
        sl = slice(s, s + n)
        kind = cand if isinstance(cand, str) else ("array" if cand is not None else None)
        if kind is None:
            kind = str(rng.choice(list(self.mix), p=list(self.mix.values())))
        name, avail, Rc = kind, np.ones(n, bool), None
        if kind == "edit":
            for _ in range(4):
                name = str(rng.choice(TRAIN_EDITS))
                Rc = edit(name, t, sl, rng, self.tr)
                if Rc is not None:
                    break
            else:
                Rc, name = t.gt[sl], "gt"
        elif kind == "gt":
            Rc = t.gt[sl]
        elif kind == "wham":
            Rc, avail = t.wham[sl], t.avail[sl]
            if not avail.any():
                kind = name = "none"
        elif kind == "array":
            Rc = np.asarray(cand, float)
        has = kind != "none"
        if self.train and has and rng.random() < 0.15:                                # candidate missing for a span, as in tracking gaps
            a = int(rng.integers(0, n))
            q = avail.copy()
            q[a:a + int(rng.integers(3, 24))] = False
            if q.any():
                avail, Rc = q, G.slerp_fill(Rc, q)
        out = {"has_cand": np.bool_(has)}
        if has:
            c6, X, uv = candidate_inputs(Rc, t.Jin, t.box[sl], t.K, t.M[sl])
        else:
            c6, X, uv, avail = np.zeros((n, 24, 6), np.float32), np.zeros((n, 24, 3), np.float32), np.zeros((n, 24, 2), np.float32), np.zeros(n, bool)
        ch = lambda R: hands_chest(R, t.Jg)                                            # noqa: E731
        err = np.zeros((n, 24), np.float32)
        if has:                                                                       # candidate error per joint, pose only (cm)
            Pc, Pg = (np.einsum("tab,tjb->tja", R[:, 0], G.fk_local(R, t.Jg)[0]) for R in (Rc, t.gt[sl]))
            err = (np.linalg.norm(Pc - Pg, axis=-1) * 100).astype(np.float32)
            hc = np.linalg.norm(ch(Rc) - ch(t.gt[sl]), axis=-1) * 100
            err[:, 22:] = hc
        out.update(cand6=c6, candpos=X, canduv=uv, avail=avail, err_cand=err, gt6=G.rot_to_6d(t.gt[sl]).astype(np.float32), valid=t.valid[sl], rel=t.active[sl].astype(np.float32),
                   cam=t.cam[sl], tmask=np.ones(n, bool), time=((t.frames[sl] - t.frames[s]) / W.FPS).astype(np.float32))
        # evidence, possibly from another window
        et, es = (t, s) if override is None else (override[0], override[1])
        ei = np.clip(np.arange(es, es + n), 0, len(et.frames) - 1)
        if ev == "reversed":
            ei = ei[::-1].copy()
        elif ev == "shuffled":
            ei = rng.permutation(ei)
        out["kp"] = et.kp[ei]
        use = np.ones(n, bool)
        if self.train:
            if rng.random() < 0.3:
                a = int(rng.integers(0, n))
                use[a:a + int(rng.integers(2, 16))] = False
            use &= rng.random(n) > self.frame_drop
        none = ev == "none" or (self.train and rng.random() < self.ev_drop)
        both = self.train and self.tok_dir is not None and rng.random() < 0.3           # GV: one source dropped, so both paths are learnt
        dk = both and rng.random() < 0.5
        out["use_kp"], out["use_tok"] = use & (not none) & (not dk), use & (not none) & (not (both and not dk))
        if self.tok_dir is not None:
            f = self._mm("tok", et)
            out["tok"] = np.asarray(f[ei[0]:ei[-1] + 1] if np.all(np.diff(ei) == 1) else f[np.sort(np.unique(ei))][np.searchsorted(np.sort(np.unique(ei)), ei)])
            hm = 0.0 if self.train and rng.random() < 0.3 else 1.0
            out["tokmask"] = np.stack([et.mask[ei] * hm, np.full((n, 192), hm, np.float32)], -1).astype(np.float32)
            out["tok_keep"] = rng.random((n, 192)) > (self.token_drop if self.train else -1)
        if self.smpl_on:
            R = self._mm("smpl", et)[ei]
            P, _ = G.fk_local(R, t.Jin)
            out["smpl"] = np.concatenate([G.rot_to_6d(R), np.einsum("tab,tjb->tja", R[:, 0], P)], -1).astype(np.float32)
        if self.text_dir is not None:
            tb = self._mm("text", et)
            x, m = tb[min(tb, key=lambda q: abs(q - es))]
            out["text"], out["text_ok"] = x.astype(np.float32), np.arange(len(x)) < m
        out["jrest"] = t.Jg.astype(np.float32)
        out["bones"], out["is3dhp"] = np.zeros((n, len(BONES), 3), np.float32), np.bool_(False)
        pad = T_WIN - n
        if pad:
            for q, v in out.items():
                if isinstance(v, np.ndarray) and v.ndim >= 1 and q not in ("jrest", "text", "text_ok"):
                    out[q] = np.concatenate([v, np.zeros((pad,) + v.shape[1:], v.dtype)])
        out["kind"] = name
        return out


def ray_corrected(R, cam):
    """Root orientation of a crop-camera estimate moved to the full camera frame: rotate by the ray of the crop centre."""
    R = R.copy()
    d = W.unit(np.concatenate([cam[:, :2], np.ones((len(cam), 1))], 1).astype(float))
    z = np.tile([0, 0, 1.0], (len(d), 1))
    ax = np.cross(z, d)
    s, c = np.linalg.norm(ax, axis=1), (z * d).sum(1)
    R[:, 0] = C.rodrigues(W.unit(ax) * np.arctan2(s, c)[:, None]) @ R[:, 0]
    return R


class HP3D:
    """MPI-INF-3DHP evidence-only windows (12.5 fps), supervised by bone directions."""

    def __init__(self, tok=None, smpl=False, text=None, kp=True, token_drop=0.15, frame_drop=0.1):
        z = np.load(W2 / "data/3dhp_windows.npz")
        self.z = {q: z[q] for q in z.files}
        self.tok_dir, self.smpl_on, self.text_dir, self.token_drop, self.frame_drop = tok, smpl, text, token_drop, frame_drop
        self.idx = [i for i in range(len(self.z["cam"])) if (CROPS / "3dhp" / f"w{i:05d}.npz").exists() and (tok is None or (FEAT / tok / "3dhp" / f"w{i:05d}.npy").exists())]
        self.kp = {}
        if kp and (W2 / "data/3dhp_kp.npz").exists():
            k = np.load(W2 / "data/3dhp_kp.npz")
            ev = k["ev"]                                                              # read once: indexing the archive in the loop kept one full copy per window
            self.kp = {int(i): ev[j] for j, i in enumerate(k["index"])}
        self.meta = {}
        self.J = C.Body("neutral").rest(np.zeros(10))[1].astype(np.float32)

    def __len__(self):
        return len(self.idx)

    def sample(self, w, rng):
        i = self.idx[w]
        n = T_WIN
        if i not in self.meta:
            c = np.load(CROPS / "3dhp" / f"w{i:05d}.npz")
            b, K = c["box"], self.z["K"][i].astype(float)
            self.meta[i] = np.concatenate([((b[:, :2] + b[:, 2:]) / 2 - K[:2, 2]) / np.array([K[0, 0], K[1, 1]]), np.log((b[:, 3] - b[:, 1]) / K[0, 0])[:, None] + 1.0], 1).astype(np.float32)
        x = self.z["xyz"][i]
        bones = np.stack([W.unit(x[:, q[3]] - x[:, q[2]]) for q in BONES], 1).astype(np.float32)
        use = rng.random(n) > self.frame_drop
        out = {"has_cand": np.bool_(False), "cand6": np.zeros((n, 24, 6), np.float32), "candpos": np.zeros((n, 24, 3), np.float32), "canduv": np.zeros((n, 24, 2), np.float32),
               "avail": np.zeros(n, bool), "err_cand": np.zeros((n, 24), np.float32), "gt6": np.tile(np.array([1, 0, 0, 0, 1, 0], np.float32), (n, 24, 1)), "valid": np.zeros(n, bool),
               "rel": np.zeros((n, 14), np.float32), "cam": self.meta[i], "tmask": np.ones(n, bool), "time": (np.arange(n) / 12.5).astype(np.float32),
               "kp": self.kp.get(i, np.zeros((n, C.K, 7), np.float32)), "use_kp": use.copy(), "use_tok": use.copy(), "jrest": self.J, "bones": bones, "is3dhp": np.bool_(True), "kind": "3dhp"}
        if self.tok_dir is not None:
            out["tok"] = np.load(FEAT / self.tok_dir / "3dhp" / f"w{i:05d}.npy")
            out["tokmask"] = np.zeros((n, 192, 2), np.float32)
            out["tok_keep"] = rng.random((n, 192)) > self.token_drop
        if self.smpl_on:
            R = ray_corrected(np.load(FEAT / "hmr2/3dhp" / f"w{i:05d}__native.npz")["R"].astype(float), self.meta[i])
            P, _ = G.fk_local(R, self.J)
            out["smpl"] = np.concatenate([G.rot_to_6d(R), np.einsum("tab,tjb->tja", R[:, 0], P)], -1).astype(np.float32)
        if self.text_dir is not None:
            z = np.load(FEAT / self.text_dir / "3dhp" / f"w{i:05d}.npz")
            out["text"], out["text_ok"] = z["tok"][0].astype(np.float32), np.arange(z["tok"].shape[1]) < int(z["n"][0])
        return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("assoc")
    p.add_argument("--seqs", nargs="*")
    p = sub.add_parser("store")
    p.add_argument("--split", required=True)
    sub.add_parser("whamcheck")
    sub.add_parser("gtfit")
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
