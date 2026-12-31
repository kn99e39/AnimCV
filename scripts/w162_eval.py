"""W162 inference and evaluation of the motion readout decoders (declaration "task5", "task6", "endpoints", "guards").

    python w162_eval.py infer --names G_s0_train,... --split validation|test --conds ev,wham,...      GPU   -> W2/preds/<split>/<cond>/<name>/
    python w162_eval.py terms --split validation|test                                                 CPU   -> per-frame errors, cached
    python w162_eval.py mfb   --names ... --split test|validation|train                               GPU   -> motion answers and candidate judgements

Corrections are predicted at 15 fps on overlapping 48-frame windows (triangular blending), interpolated on SO(3) and applied to the 30 fps
candidate.  Frames without a subject box keep the candidate.  Hand errors use the W161 definition (hand centre in the thorax frame).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w161_common as C  # noqa: E402
import w161_geom as G  # noqa: E402
import w162_common as W  # noqa: E402
import w162_data as D  # noqa: E402

W2 = W.W2
PRED = W2 / "preds"
CONDS = {"ev": dict(cand="none"), "ev_mism": dict(cand="none", over="mism"), "ev_other": dict(cand="none", over="other"), "ev_rev": dict(cand="none", ev="reversed"), "ev_shuf": dict(cand="none", ev="shuffled"),
         "wham": dict(cand="wham"), "wham_none": dict(cand="wham", ev="none"), "wham_mism": dict(cand="wham", over="mism"), "wham_other": dict(cand="wham", over="other"),
         "wham_rev": dict(cand="wham", ev="reversed"), "wham_shuf": dict(cand="wham", ev="shuffled"), "gt": dict(cand="gt"), "gt_none": dict(cand="gt", ev="none"),
         "ev_gt2d": dict(cand="none", kp="gt"), "wham_gt2d": dict(cand="wham", kp="gt")}


def seqs_for(split):
    return tuple(sorted((set(C.TEST_U) | set(C.TEST_I)) - set(C.GT_CORRUPT))) if split == "test" else (tuple(sorted((set(C.VAL_FIT) | set(C.VAL_SELECT)) - set(C.GT_CORRUPT))) if split == "validation" else None)


# ----------------------------------------------------------------------------------------------- time base -------
def slerp_mid(A, B):
    return A @ C.rodrigues(0.5 * G.so3_log(np.swapaxes(A, -1, -2) @ B))


def to30(X, frames, T):
    """Rotations X (n,24,3,3) at 15 fps frame numbers -> (T,24,3,3) at 30 fps and the covered frames.  Odd frames are SO(3) midpoints."""
    out, cov = np.tile(np.eye(3), (T, X.shape[1], 1, 1)), np.zeros(T, bool)
    out[frames], cov[frames] = X, True
    i = np.flatnonzero(np.diff(frames) == 2)
    if len(i):
        out[frames[i] + 1], cov[frames[i] + 1] = slerp_mid(X[i], X[i + 1]), True
    last = np.array([f for j, f in enumerate(frames) if f + 1 < T and not cov[f + 1]], int)
    if len(last):
        out[last + 1], cov[last + 1] = out[last], True
    return out, cov


def apply_correction(Ro, frames, Rc30):
    """Output at 15 fps and the 30 fps candidate it corrects -> 30 fps output; uncovered frames keep the candidate."""
    Q, cov = to30(np.swapaxes(Rc30[frames], -1, -2) @ Ro, frames, len(Rc30))
    return Rc30 @ Q, cov


def blend(n, parts):
    """parts: [(start, 6D array (m,24,6))] -> rotations (n,24,3,3) by triangular weights; every frame must be covered."""
    acc, ws = np.zeros((n, 24, 6)), np.zeros(n)
    for s, x in parts:
        m = len(x)
        w = np.minimum(np.arange(m) + 1, m - np.arange(m)).astype(float)
        acc[s:s + m] += w[:, None, None] * x
        ws[s:s + m] += w
    assert (ws > 0).all()
    return D.rot6(acc / ws[:, None, None])


def infer_windows(frames, lo=None, hi=None):
    """All contiguous 15 fps runs (optionally cut to frame numbers [lo, hi)), 48-frame windows, half overlap."""
    out = []
    idx = np.arange(len(frames)) if lo is None else np.flatnonzero((frames >= lo) & (frames < hi))
    if not len(idx):
        return out
    fr = frames[idx]
    for s, e in D.runs_of(fr):
        n = e - s
        st = [0] if n <= D.T_WIN else list(range(0, n - D.T_WIN + 1, D.GRID_STEP))
        if n > D.T_WIN and st[-1] != n - D.T_WIN:
            st.append(n - D.T_WIN)
        out += [(int(idx[0] + s + x), int(min(n, D.T_WIN))) for x in st]
    return out


# ------------------------------------------------------------------------------------------------- model ---------
def checkpoint(name):
    """Runs on TRAIN: the best VAL checkpoint.  Final runs have a fixed length: always the last weights, because VAL_SELECT must not choose (declaration "final_length")."""
    best = W2 / "ckpt" / f"{name}_best.pt"
    return best if best.exists() and not name.endswith("_final") else W2 / "ckpt" / f"{name}_last.pt"


class Dec:
    def __init__(self, name, dev=None):
        import torch
        from w162_model import MRD
        dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
        self.t, self.dev, self.name = torch, dev, name
        ck = torch.load(checkpoint(name), map_location="cpu", weights_only=False)
        self.evid, self.kw, self.step = ck["evidence"], ck["kw"], ck["step"]
        self.net = MRD(self.evid, drop=0.0).to(dev).eval()
        self.net.load_state_dict(ck["model"])

    def run(self, ds, jobs, bs=48, pool=None):
        """jobs: [(window index, sample kwargs)] -> per job dict of numpy arrays cut to the real frames."""
        from w162_train import collate, to_dev
        t, out = self.t, []
        for i in range(0, len(jobs), bs):
            b = jobs[i:i + bs]
            f = lambda j: ds.sample(j[0], np.random.default_rng(j[0]), **j[1])                   # noqa: E731
            it = list(pool.map(f, b)) if pool else [f(j) for j in b]
            with t.no_grad(), t.autocast(self.dev, dtype=t.bfloat16, enabled=self.dev == "cuda"):
                o = self.net(to_dev(collate(it), self.dev))
            r6 = o["R"].float()[..., :, :2].transpose(-1, -2).flatten(-2).cpu().numpy()
            e1, e2, g = (o[k].float().cpu().numpy() for k in ("err_cand", "err_out", "gate"))
            for j, (w, _) in enumerate(b):
                n = ds.win[w][2]
                out.append({"R6": r6[j, :n], "err_cand": e1[j, :n], "err_out": e2[j, :n], "gate": g[j, :n]})
        return out


def other_track(ds, ti):
    t = ds.tr[ti]
    q = [j for j, o in enumerate(ds.tr) if o.seq == t.seq and o.actor != t.actor]
    return q[0] if q else None


def override_for(ds, ti, s, n, how):
    """Evidence taken from another sequence ("mism") or from the other person at the same time ("other") -> (track, start) or None."""
    t = ds.tr[ti]
    if how == "mism":
        c = [j for j, o in enumerate(ds.tr) if o.seq != t.seq and len(o.frames) >= n + 4]
        h = zlib.crc32(f"{t.name}|{s}".encode())
        o = ds.tr[c[h % len(c)]]
        return o, int((h // 997) % (len(o.frames) - n + 1))
    j = other_track(ds, ti)
    if j is None:
        return None
    o = ds.tr[j]
    i = int(np.searchsorted(o.frames, t.frames[s]))
    if i + n > len(o.frames) or not np.array_equal(o.frames[i:i + n], t.frames[s:s + n]):
        return None
    return o, i


def oracle_keypoints(t):
    """GT projections of the keypoint mesh points as evidence (oracle control)."""
    import w161_eval as EV
    z = EV.load_rec(t.split, t.seq, t.actor)
    kv = np.load(C.W / "store/synth_stats.npz")["kp_vertex"]
    V = EV.body(str(z["gender"])).forward(D.rot6(z["R_gt"]), z["betas"], z["trans_c"], verts=kv)["verts"]
    uv = D.crop_norm(C.project(z["K"], V)[t.frames], t.M)
    k = t.kp.copy()
    k[..., :2], k[..., 2], k[..., 3], k[..., 4], k[..., 6] = np.clip(uv, -1.5, 1.5), 1, 1, 0, 1
    return k.astype(np.float32)


def infer_track(dec, ds, ti, cond, pool):
    """-> R 30 fps, covered frames, 15 fps error predictions and gates; None when the condition does not exist for the track."""
    c = dict(CONDS[cond])
    t = ds.tr[ti]
    T = len(t.store_valid)
    win = infer_windows(t.frames)
    how, src = c.pop("over", None), c.pop("kp", None)
    keep = t.kp
    if src == "gt":
        t.kp = oracle_keypoints(t)
    jobs, used = [], []
    base = len(ds.win)
    for s, n in win:
        ov = override_for(ds, ti, s, n, how) if how else None
        if how and ov is None:
            continue
        ds.win.append((ti, s, n))
        jobs.append((len(ds.win) - 1, dict(c, override=ov)))
        used.append((s, n))
    try:
        res = dec.run(ds, jobs, pool=pool)
    finally:
        del ds.win[base:]
        t.kp = keep
    if not res:
        return None
    n = len(t.frames)
    sel = np.zeros(n, bool)
    for s, m in used:
        sel[s:s + m] = True
    pos = np.cumsum(sel) - 1
    parts = [(int(pos[s]), r["R6"]) for (s, _), r in zip(used, res)]
    R = blend(int(sel.sum()), parts)
    fr = t.frames[sel]
    cnt, e1, e2, g = np.zeros(len(fr)), *(np.zeros((len(fr), 24)) for _ in range(3))
    for (s, m), r in zip(used, res):
        p = int(pos[s])
        cnt[p:p + m] += 1
        for a, k in ((e1, "err_cand"), (e2, "err_out"), (g, "gate")):
            a[p:p + m] += r[k]
    e1, e2, g = (a / cnt[:, None] for a in (e1, e2, g))
    if c["cand"] == "none":
        R30, cov = to30(R, fr, T)
    else:
        R30, cov = apply_correction(R, fr, t.wham30 if c["cand"] == "wham" else t.gt30)
    return {"R6": G.rot_to_6d(R30).astype(np.float32), "covered": cov, "frames": fr, "err_cand": e1.astype(np.float32), "err_out": e2.astype(np.float32), "gate": g.astype(np.float32)}


def attach30(ds):
    for t in ds.tr:
        z = np.load(D.STORE / t.split / f"{t.name}.npz")
        t.wham30, t.gt30, t.store_valid = D.rot6(z["wham6"]), D.rot6(z["gt6"]), z["valid"]


def cmd_infer(a):
    t0 = time.time()
    cache = {}
    with ThreadPoolExecutor(6) as pool:
        for name in a.names.split(","):
            dec = Dec(name)
            key = json.dumps(dec.kw, sort_keys=True)
            if key not in cache:
                cache.clear()
                cache[key] = D.Windows([(a.split, seqs_for(a.split))], train=False, **dec.kw)
                attach30(cache[key])
            ds = cache[key]
            for cond in a.conds.split(","):
                if (CONDS[cond].get("kp") and "kp" not in dec.evid) or (not dec.evid and cond not in ("wham", "gt")):
                    continue
                out = PRED / a.split / cond / name
                out.mkdir(parents=True, exist_ok=True)
                for ti, t in enumerate(ds.tr):
                    fn = out / f"{t.name}.npz"
                    if fn.exists():
                        continue
                    r = infer_track(dec, ds, ti, cond, pool)
                    if r is not None:
                        np.savez_compressed(fn, **r)
                print(name, "step", dec.step, a.split, cond, f"{time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------ errors ---------
def frame_terms(split, seq, k, R):
    """Per-frame errors of a 30 fps motion: hand (T,2) as in W161 and its parts in the picture plane and along the viewing axis, wrist, MPJPE of
    22 pelvis-relative joints, root angle, hand positions."""
    import w161_eval as EV
    z = EV.load_rec(split, seq, k)
    pp, gp = EV.pred_points(R, z), EV.gt_pts(split, seq, k)
    e = EV.errors(pp, gp)
    Rg = D.rot6(z["R_gt"])
    X = np.einsum("tab,tjb->tja", R[:, 0], pp["P"])
    Y = np.einsum("tab,tjb->tja", Rg[:, 0], gp["P"])
    Gt = Rg[:, 0] @ G.fk_local(Rg, np.zeros((24, 3)))[1][:, 9]                                      # chest orientation of the ground truth in the camera frame
    d = np.einsum("tab,thb->tha", Gt, pp["hand"] - gp["hand"]) * 100
    return {"hand": e["hand"].astype(np.float32), "hand_plane": np.linalg.norm(d[..., :2], axis=-1).astype(np.float32), "hand_depth": np.abs(d[..., 2]).astype(np.float32), "wrist": e["wrist"].astype(np.float32), "mpjpe": (np.linalg.norm(X - Y, axis=-1)[:, 1:22].mean(1) * 100).astype(np.float32),
            "root": np.degrees(G.geodesic(R[:, 0], Rg[:, 0])).astype(np.float32), "handpos": pp["hand"].astype(np.float32)}


def term_job(j):
    split, src, dst = j
    if not dst.exists():
        seq, k = src.stem.rsplit("__a", 1)
        z = np.load(src)
        r = frame_terms(split, seq, int(k), D.rot6(z["R6"]))
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst, covered=z["covered"], **r)
    return str(dst)


def cmd_terms(a):
    from multiprocessing import Pool
    jobs = [(a.split, f, W2 / "terms" / f.relative_to(PRED)) for f in sorted((PRED / a.split).rglob("*.npz")) if not a.match or a.match in str(f)]
    jobs = [j for j in jobs if not j[2].exists()]
    base = W2 / "terms" / a.split / "wham_input/WHAM"
    base.mkdir(parents=True, exist_ok=True)
    for f in sorted((D.STORE / a.split).glob("*.npz")):
        if not (base / f.name).exists():
            z = np.load(f)
            seq, k = f.stem.rsplit("__a", 1)
            np.savez_compressed(base / f.name, covered=np.ones(len(z["valid"]), bool), **frame_terms(a.split, seq, int(k), D.rot6(z["wham6"])))
    with Pool(a.workers) as p:
        for i, r in enumerate(p.imap_unordered(term_job, jobs, chunksize=4)):
            if i % 100 == 0:
                print(i, len(jobs), r, flush=True)


# ------------------------------------------------------------------------------------------ benchmark -------------
def clip_root(t, lo, hi):
    """Pelvis positions (30 fps clip) on the ray of the subject box: only the viewing direction matters for the questions."""
    f = np.arange(lo, hi)
    c = np.stack([np.interp(f, t.frames, t.cam[:, i]) for i in range(2)], 1)
    return np.concatenate([c, np.ones((len(f), 1))], 1) * 4.0


def clip_answers(R30, J, root, up, hand):
    X, G9 = W.fk_camera(R30, J, root)
    m = W.measures(X, G9[:, 9], up, hand)
    return {q: int(v) for q, v in W.forced_answers(m).items()}


def cmd_mfb(a):
    """Motion readouts and candidate judgements from the 3 s of a clip only."""
    clips = json.loads((W2 / "bench" / a.split / "clips.json").read_text())
    out_dir = W2 / "results/mfb"
    out_dir.mkdir(parents=True, exist_ok=True)
    by = {}
    for c in clips:
        by.setdefault(f"{c['seq']}__a{c['actor']}", []).append(c)
    with ThreadPoolExecutor(6) as pool:
        for name in a.names.split(","):
            dec = Dec(name)
            ds = D.Windows([(a.split, seqs_for(a.split))], train=False, **dec.kw)
            attach30(ds)
            ans, judge = {}, {}
            for ti, t in enumerate(ds.tr):
                up30 = np.load(D.STORE / t.split / f"{t.name}.npz")["up"]
                for c in by.get(t.name, []):
                    lo, hi = c["start"], c["start"] + W.CLIP
                    win = infer_windows(t.frames, lo, hi)
                    if not win or sum(n for _, n in win) < 30:
                        continue
                    base = len(ds.win)
                    ds.win += [(ti, s, n) for s, n in win]
                    root = clip_root(t, lo, hi)

                    def motion(cond):
                        cc = dict(CONDS[cond])
                        how = cc.pop("over", None)
                        ovs = [override_for(ds, ti, s, n, how) if how else None for s, n in win]
                        if how and any(o is None for o in ovs):
                            return None
                        res = dec.run(ds, [(base + i, dict(cc, override=o)) for i, o in enumerate(ovs)], pool=pool)
                        fr = np.concatenate([t.frames[s:s + n] for s, n in win]) - lo
                        R, cov = to30(np.concatenate([D.rot6(r["R6"]) for r in res]), fr, W.CLIP)
                        return G.slerp_fill(R, cov)
                    conds = ["ev", "ev_mism", "ev_rev", "wham", "wham_none"] if dec.evid else ["wham"]
                    for cond in conds:
                        if cond.startswith("wham") and not all(t.avail[s:s + n].any() for s, n in win):
                            continue
                        R = motion(cond)
                        if R is not None:
                            ans.setdefault(cond, {})[c["id"]] = clip_answers(R, t.Jin, root, up30[lo:hi], c["hand"])
                    cf = W2 / "bench" / a.split / "cands" / f"{c['id']}.npz"
                    if cf.exists():
                        q = np.load(cf)
                        names = [n for n in q.files if n not in ("root", "Jrest", "K")]
                        for cond, kw in (("correct", {}), ("mismatched", {"over": 1}), ("none", {"ev": "none"})):
                            if not dec.evid and cond != "correct":
                                continue
                            jobs, idx = [], []
                            for nm in names:
                                Rc = D.rot6(q[nm])
                                for i, (s, n) in enumerate(win):
                                    kw2 = {k: v for k, v in kw.items() if k != "over"}
                                    if "over" in kw:
                                        kw2["override"] = override_for(ds, ti, s, n, "mism")
                                    jobs.append((base + i, dict(cand=Rc[t.frames[s:s + n] - lo], **kw2)))
                                    idx.append(nm)
                            res = dec.run(ds, jobs, pool=pool)
                            for nm in names:
                                e = np.concatenate([r["err_cand"] for r, i in zip(res, idx) if i == nm])
                                h = np.concatenate([t.frames[s:s + n] for s, n in win]) - lo >= W.CLIP // 2
                                cm = np.expm1(np.clip(e, 0, 6))
                                judge.setdefault(cond, {}).setdefault(c["id"], {})[nm] = {"h1": np.round(cm[~h].mean(0), 2).tolist() if (~h).any() else None, "h2": np.round(cm[h].mean(0), 2).tolist() if h.any() else None}
                    del ds.win[base:]
            (out_dir / f"{a.split}__{name}.json").write_text(json.dumps({"answers": ans, "judge": judge}))
            print(name, {k: len(v) for k, v in ans.items()}, {k: len(v) for k, v in judge.items()}, flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("infer", "terms", "mfb"):
        p = sub.add_parser(n)
        p.add_argument("--split", required=True)
        p.add_argument("--names", default="")
        p.add_argument("--conds", default="ev,ev_mism,wham,wham_none,wham_mism,wham_other,gt")
        p.add_argument("--workers", type=int, default=6)
        p.add_argument("--match", default="")
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
