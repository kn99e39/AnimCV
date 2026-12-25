"""W162 Task 1: attribution of the W161 failure by replay and re-analysis (declaration "task1_attribution").

    python w162_attrib.py rule                          evidence quality or evidence use: rule-based hand lift (A)
    python w162_attrib.py replay --stage finetune|pretrain --alpha ...     controlled replays (B), one GPU, small batches
    python w162_attrib.py correction                    applied correction against needed correction (B)
    python w162_attrib.py model2d                       stored W161 replays on the frames of the rule baseline (A)
    python w162_attrib.py axes                          W161 hand error in the picture plane and in depth (A)
    python w162_attrib.py jitter                        stability per stage (C)
    python w162_attrib.py gtspikes                      where the high-frequency energy of the ground truth sits (C)
    python w162_attrib.py dist                          synthetic against real initial errors (D)

Reads W161 stores, predictions and checkpoints; writes only below W2 (results/attrib_*.json, attrib/).  No training.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w161_common as C  # noqa: E402
import w161_eval as EV  # noqa: E402
import w161_geom as G  # noqa: E402
import w162_common as W  # noqa: E402
from w161_data import rot6d_np  # noqa: E402

RES, OUT = W.W2 / "results", W.W2 / "attrib"
ARMS, SEEDS = ("M0", "NOR", "FULL"), (0, 1, 2)


def cases(split, strata=("TEST_U",)):
    seqs = sorted(set(C.VAL_FIT) - set(C.GT_CORRUPT)) if split == "val_fit" else EV.stratum_seqs(split, strata)
    sp = "validation" if split == "val_fit" else split
    return [(sp, s, k) for s in seqs for k in EV.actors(sp, s)]


def pred_R(sp, cond, arm, seed, seq, k, key="R6", root=None):
    f = (root or C.W / "preds") / sp / cond / f"{arm}_s{seed}" / f"{seq}__a{k}.npz"
    return rot6d_np(np.load(f)[key]) if f.exists() else None


def wham_R(z):
    return G.slerp_fill(rot6d_np(z["init_stitched_6d"]), z["init_stitched_avail"])


# ----------------------------------------------------------------------------------------------- A: rule ---------
def fit_translation(X, uv, w, K):
    """Least-squares translation t with project(X + t) = uv.  X (n,3), uv (n,2), w (n,)."""
    f, c = np.array([K[0, 0], K[1, 1]]), K[:2, 2]
    q = (uv - c) / f
    A = np.zeros((2 * len(X), 3))
    b = np.zeros(2 * len(X))
    for i in (0, 1):
        A[i::2, i] = 1
        A[i::2, 2] = -q[:, i]
        b[i::2] = q[:, i] * X[:, 2] - X[:, i]
    ww = np.repeat(w, 2)
    return np.linalg.lstsq(A * ww[:, None], b * ww, rcond=None)[0]


def lift_case(args):
    """Hand displacement (chest frame, metres) that puts the WHAM hand on the observed pixels at WHAM's hand depth.
    Keypoints correspond to mesh points fitted on 3DPW TRAIN in W161 (`kp_vertex`); `raw` uses joint centres instead."""
    sp, seq, k = args
    z = EV.load_rec(sp, seq, k)
    kv = np.load(C.W / "store/synth_stats.npz")["kp_vertex"]
    R, av = wham_R(z), z["init_stitched_avail"] & z["valid"]
    bw, bg = EV.body(), EV.body(str(z["gender"]))
    J, vr, w = G.landmark_rest(bw, z["init_stitched_betas"])
    P, Gm = G.fk_local(R, J)
    LM = G.landmarks_from(Gm, P, J, vr, w)
    R0, T = R[:, 0], len(R)
    toc = lambda A, x: np.einsum("tab,tjb->tja", A, x)                          # noqa: E731
    X, H = toc(R0, P), toc(R0, LM[:, 2:4])                                      # pelvis-centred camera frame
    M = bw.forward(R, z["init_stitched_betas"], -J[0][None].repeat(T, 0), verts=kv)["verts"]
    Rg = rot6d_np(z["R_gt"])
    Mg = bg.forward(Rg, z["betas"], z["trans_c"], verts=kv)["verts"]
    uvg = C.project(z["K"], Mg)
    gp = EV.gt_pts(sp, seq, k)
    R9 = np.einsum("tab,tbc->tac", R0, Gm[:, 9])
    base = np.einsum("tba,tjb->tja", R9, H - X[:, 9][:, None])
    fx = np.array([z["K"][0, 0], z["K"][1, 1]])
    tk, hk = [5, 6, 11, 12], {"L": [9, 29, 30], "R": [10, 32, 33]}
    out = {"seq": seq, "actor": k, "need": gp["hand"] - base, "av": av, "act": EV.hand_masks(z)[0]}
    for nm in ("raw", "obs", "gt2d"):
        uv = uvg if nm == "gt2d" else z["xy"].astype(float)
        sc = np.ones((T, C.K)) if nm == "gt2d" else z["sc"].astype(float)
        good = sc >= 0.5
        if nm != "gt2d":
            good &= (z["inmask"] > 0) & (z["nearother"] == 0)
        tors = X[:, [16, 17, 1, 2]] if nm == "raw" else M[:, tk]
        d, ok, px = np.zeros((T, 2, 3)), np.zeros((T, 2), bool), np.full((T, 2), np.nan)
        for f in np.flatnonzero(av):
            s = np.where(sc[f, tk] >= 0.3, sc[f, tk], 0)
            if (s > 0).sum() < 3:
                continue
            t = fit_translation(tors[f], uv[f, tk], s, z["K"])
            for i, h in enumerate("LR"):
                q = [j for j in hk[h] if good[f, j]]
                if not q:
                    continue
                pts = (np.repeat(H[f, i][None], len(q), 0) if nm == "raw" else M[f, q]) + t
                if pts[:, 2].min() < 0.3:
                    continue
                d[f, i, :2] = ((uv[f, q] - C.project(z["K"], pts)) * pts[:, 2:3] / fx).mean(0)
                ok[f, i], px[f, i] = True, np.linalg.norm(uv[f, q] - uvg[f, q], axis=1).mean()
        out[f"d_{nm}"], out[f"ok_{nm}"], out[f"px_{nm}"] = np.einsum("tba,tjb->tja", R9, d), ok, px      # chest frame
    # reach: arm length limits the hand to a ball around the shoulder
    out["sh"] = np.einsum("tba,tjb->tja", R9, X[:, [16, 17]] - X[:, 9][:, None])
    reach = np.linalg.norm(LM[:, 2:4] - P[:, [16, 17]], axis=-1)
    arm = np.linalg.norm(J[18] - J[16]) + np.linalg.norm(J[20] - J[18]) + np.linalg.norm(LM[:, 2] - P[:, 20], axis=-1).mean()
    out["arm"], out["base"] = np.full((T, 2), max(arm, float(np.nanmax(reach)))), base
    out["box"] = np.repeat((z["box"][:, 3] - z["box"][:, 1])[:, None], 2, 1)
    return out


def moved(c, nm, lam):
    """Hand error (cm) after the step, reach-limited."""
    p = c["base"] + lam * c[f"d_{nm}"]
    v = p - c["sh"]
    L = np.linalg.norm(v, axis=-1, keepdims=True)
    p = c["sh"] + v * np.minimum(1, c["arm"][..., None] / np.maximum(L, 1e-9))
    return np.linalg.norm(p - (c["base"] + c["need"]), axis=-1) * 100


def cmd_rule(a):
    from multiprocessing import Pool
    with Pool(a.workers) as p:
        fit = p.map(lift_case, cases("val_fit"))
        test = p.map(lift_case, cases("test", ("TEST_U", "TEST_I")))
    grid = np.round(np.arange(0, 1.01, 0.05), 2)

    def per_seq(cs, fn, mask):
        r = {}
        for c in cs:
            m = mask(c)
            if m.any():
                r.setdefault(c["seq"], []).append((fn(c)[m].sum(), m.sum()))
        return {s: sum(x for x, _ in v) / sum(n for _, n in v) for s, v in r.items()}
    allm = lambda c: np.repeat(c["av"][:, None], 2, 1)                          # noqa: E731
    out = {"rule": "hand moved in the image plane at WHAM depth, step size lam", "lam_fit": {}}
    for nm in ("raw", "obs", "gt2d"):
        e = [np.mean(list(per_seq(fit, lambda c: moved(c, nm, g), allm).values())) for g in grid]
        out["lam_fit"][nm] = {"lam": float(grid[int(np.argmin(e))]), "val_fit_error_cm": dict(zip(map(str, grid), np.round(e, 3).tolist()))}
    for st, seqs in (("TEST_U", C.TEST_U), ("TEST_I", C.TEST_I)):
        cs = [c for c in test if c["seq"] in seqs]
        for sub, mask in (("all", allm), ("active", lambda c: c["act"] & c["av"][:, None]), ("wham_error_gt15", lambda c: allm(c) & (np.linalg.norm(c["need"], axis=-1) > .15)),
                          ("wham_error_lt5", lambda c: allm(c) & (np.linalg.norm(c["need"], axis=-1) < .05))):
            w = per_seq(cs, lambda c: moved(c, "obs", 0.0), mask)
            row = {"WHAM": W.seq_mean_ci(list(w.values()))}
            for nm in ("raw", "obs", "gt2d"):
                for lam in (1.0, out["lam_fit"][nm]["lam"]):
                    e = per_seq(cs, lambda c: moved(c, nm, lam), mask)
                    row[f"{nm}_lam{lam}"] = W.seq_mean_ci(list(e.values()))
                    row[f"{nm}_lam{lam}_minus_WHAM"] = W.seq_mean_ci([e[s] - w[s] for s in w])
            row["coverage_obs"] = float(np.mean(np.concatenate([c["ok_obs"][mask(c)] for c in cs])))
            row["obs_pixel_error_median"] = float(np.nanmedian(np.concatenate([c["px_obs"][mask(c)] for c in cs])))
            row["obs_error_share_of_box_median"] = float(np.nanmedian(np.concatenate([(c["px_obs"] / c["box"])[mask(c)] for c in cs])))
            out[f"{st}|{sub}"] = row
    (RES / "attrib_rule.json").write_text(json.dumps(out, indent=1, default=float))
    for k, v in out.items():
        if "|" in k:
            print(k, {q: (round(x["mean"], 2), [round(y, 2) for y in x["ci"]]) if isinstance(x, dict) else round(x, 2) for q, x in v.items()})
    print({k: v["lam"] for k, v in out["lam_fit"].items()})


# --------------------------------------------------------------------------------------------- B: replays --------
def scaled_init(z, alpha):
    """GT composed with alpha x the WHAM rotation error (per joint geodesic), on WHAM-available frames."""
    Rg, Rw = rot6d_np(z["R_gt"]), rot6d_np(z["init_stitched_6d"])
    E = G.so3_log(np.swapaxes(Rg, -1, -2) @ Rw)
    return Rg @ C.rodrigues(alpha * E)


def cmd_replay(a):
    import torch
    from w161_model import RGM
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    rng = np.random.default_rng(162)
    for arm in a.arms:
        for seed in a.seeds:
            ck = torch.load(C.W / "ckpt" / f"{a.stage}_{arm}_s{seed}.pt", map_location=dev)
            model = RGM(arm).to(dev).eval()
            model.load_state_dict(ck["model"])
            use_depth = bool(ck.get("use_depth", True))
            for alpha in a.alpha:
                nm = f"{a.stage}_alpha{alpha:g}" + ("_noev" if a.no_evidence else "")
                out = OUT / "preds/test" / nm / f"{arm}_s{seed}"
                out.mkdir(parents=True, exist_ok=True)
                for sp, seq, k in cases("test", a.strata):
                    fn = out / f"{seq}__a{k}.npz"
                    if fn.exists():
                        continue
                    z = dict(EV.load_rec(sp, seq, k))
                    if alpha != 1:
                        z["init_stitched_6d"] = G.rot_to_6d(scaled_init(z, alpha)).astype(np.float32)
                    X, _ = EV.build_inputs(z, "ev_removed" if a.no_evidence else "main", use_depth, rng)
                    o = EV.run_model(model, X, z, "main", dev, rng)
                    np.savez_compressed(fn, R6=G.rot_to_6d(o["R"]).astype(np.float32), **({"R6_u": G.rot_to_6d(o["R_u"]).astype(np.float32)} if "R_u" in o else {}))
                print(nm, arm, seed, flush=True)


def hands_in_chest(R, z):
    return EV.pred_points(R, z)["hand"]


def cmd_correction(a):
    out = {}
    cs = cases("test", ("TEST_U",))
    bins = [0, 5, 10, 15, 25, 1000]

    def block(get, tag, inp=None):
        n_, c_, seqs, m0 = [], [], [], []
        for sp, seq, k in cs:
            z = EV.load_rec(sp, seq, k)
            R = get(sp, seq, k)
            if R is None:
                continue
            m = z["valid"] & z["init_stitched_avail"]
            i = hands_in_chest(wham_R(z) if inp is None else inp(z), z)[m]
            o = hands_in_chest(R, z)[m]
            g = EV.gt_pts(sp, seq, k)["hand"][m]
            n_.append((g - i).reshape(-1, 3) * 100)
            c_.append((o - i).reshape(-1, 3) * 100)
            seqs += [seq] * (2 * int(m.sum()))
        n, c, seqs = np.concatenate(n_), np.concatenate(c_), np.array(seqs)
        N, Q = np.linalg.norm(n, axis=1), np.linalg.norm(c, axis=1)
        along = (c * n).sum(1) / np.maximum(N, 1e-6)
        from scipy.stats import spearmanr
        E = np.linalg.norm(n - c, axis=1)
        A = np.stack([N, np.ones_like(N)], 1)
        slope, icpt = np.linalg.lstsq(A, along, rcond=None)[0]
        r = {"n": len(N), "need_mean": N.mean(), "applied_mean": Q.mean(), "spearman_size": spearmanr(N, Q)[0], "along_slope": slope, "along_intercept": icpt,
             "cosine": float(np.mean((c * n).sum(1) / np.maximum(N * Q, 1e-6))), "err_in": N.mean(), "err_out": E.mean(),
             "by_input_error": {f"{lo}-{hi}": {"share": float(np.mean((N >= lo) & (N < hi))), "in": float(N[(N >= lo) & (N < hi)].mean()), "out": float(E[(N >= lo) & (N < hi)].mean()),
                                               "applied": float(Q[(N >= lo) & (N < hi)].mean()), "worse_share": float(np.mean(E[(N >= lo) & (N < hi)] > N[(N >= lo) & (N < hi)]))}
                                for lo, hi in zip(bins[:-1], bins[1:]) if ((N >= lo) & (N < hi)).any()}}
        # constant part: per hand mean of the correction over all frames, then per sequence
        hand = np.arange(len(c)) % 2
        glob = sum(((c[hand == h].mean(0) ** 2).sum()) * np.mean(hand == h) for h in (0, 1))
        per = np.zeros_like(c)
        for s in set(seqs.tolist()):
            for h in (0, 1):
                q = (seqs == s) & (hand == h)
                per[q] = c[q].mean(0)
        r["share_constant"], r["share_sequence_offset"] = glob / (c ** 2).sum(1).mean(), (per ** 2).sum(1).mean() / (c ** 2).sum(1).mean()
        out[tag] = {q: (x if isinstance(x, dict) else float(x)) for q, x in r.items()}
        return c

    C_ = {}
    for arm in ARMS:
        C_[arm] = [block(lambda sp, s, k: pred_R(sp, "main", arm, sd, s, k), f"{arm}_s{sd}|main") for sd in SEEDS]
    C_["FULL_u"] = [block(lambda sp, s, k: pred_R(sp, "main", "FULL", sd, s, k, "R6_u"), f"FULL_passU_s{sd}|main") for sd in SEEDS]
    for arm in ("NOR", "FULL"):
        for sd in SEEDS:
            e = block(lambda sp, s, k: pred_R(sp, "ev_removed", arm, sd, s, k), f"{arm}_s{sd}|ev_removed")
            c = C_[arm][sd]
            ev = c - e
            out[f"{arm}_s{sd}|parts"] = {"mean_sq_total": float((c ** 2).sum(1).mean()), "mean_sq_without_evidence": float((e ** 2).sum(1).mean()), "mean_sq_evidence_part": float((ev ** 2).sum(1).mean()),
                                         "corr_with_M0": float(np.corrcoef(c.ravel(), C_["M0"][sd].ravel())[0, 1])}
    for d in sorted((OUT / "preds/test").glob("*")):                             # replays: pretrained stage, alpha sweep
        alpha = float(d.name.split("alpha")[1].split("_")[0])
        for sub in sorted(d.glob("*_s*")):
            arm, sd = sub.name.rsplit("_s", 1)
            inp = None if alpha == 1 else (lambda z, al=alpha: scaled_init(z, al))
            if inp is not None:
                inp = (lambda z, al=alpha: G.slerp_fill(scaled_init(z, al), z["init_stitched_avail"]))
            block(lambda sp, s, k: pred_R(sp, d.name, arm, int(sd), s, k, root=OUT / "preds"), f"{sub.name}|{d.name}", inp)
    (RES / "attrib_correction.json").write_text(json.dumps(out, indent=1, default=float))
    for k, v in out.items():
        if "err_in" in v:
            print(k, {q: round(v[q], 2) for q in ("err_in", "err_out", "applied_mean", "spearman_size", "along_slope", "along_intercept", "cosine", "share_constant", "share_sequence_offset")})
        else:
            print(k, {q: round(x, 2) for q, x in v.items()})


# --------------------------------------------------------------------------------------- A, second part -----------
CONDS_A = ("main", "ev_removed", "gt2d", "ev_other_clip", "oracle_assoc", "gt_init")


def model_case(args):
    """Hand error (T,2) of every stored W161 replay of one track, with the frame masks of the rule baseline."""
    sp, seq, k = args
    z = EV.load_rec(sp, seq, k)
    gp = EV.gt_pts(sp, seq, k)["hand"]
    err = lambda R: (np.linalg.norm(hands_in_chest(R, z) - gp, axis=-1) * 100).astype(np.float32)               # noqa: E731
    q = W.W2 / "store_fit" / sp / f"{seq}__a{k}.npy"
    out = {"seq": seq, "av": z["init_stitched_avail"] & z["valid"], "act": EV.hand_masks(z)[0], "fit": np.load(q) if q.exists() else np.ones(len(z["valid"]), bool), "WHAM": err(wham_R(z))}
    for cond in CONDS_A:
        for arm in ARMS:
            e = [err(R) for R in (pred_R(sp, cond, arm, sd, seq, k) for sd in SEEDS) if R is not None]
            if e:
                out[f"{arm}|{cond}"] = np.mean(e, 0)
    return out


def cmd_model2d(a):
    from multiprocessing import Pool
    with Pool(a.workers) as p:
        cs = p.map(model_case, cases("test", ("TEST_U", "TEST_I")), chunksize=1)
    out = {}
    for st, seqs in (("TEST_U", C.TEST_U), ("TEST_I", C.TEST_I)):
        for sub, fn in (("all", lambda c: np.repeat(c["av"][:, None], 2, 1)), ("active", lambda c: c["act"] & c["av"][:, None]), ("wham_error_gt15", lambda c: c["av"][:, None] & (c["WHAM"] > 15)),
                        ("wham_error_lt5", lambda c: c["av"][:, None] & (c["WHAM"] < 5)), ("gt_fits", lambda c: np.repeat((c["av"] & c["fit"])[:, None], 2, 1)),
                        ("gt_fits_active", lambda c: c["act"] & (c["av"] & c["fit"])[:, None])):
            per = {}
            for c in cs:
                m = fn(c)
                if c["seq"] in seqs and m.any():
                    for q, e in c.items():
                        if q not in ("seq", "av", "act", "fit"):
                            per.setdefault(q, {}).setdefault(c["seq"], []).append((e[m].sum(), m.sum()))
            tab = {q: {s: sum(x for x, _ in v) / sum(n for _, n in v) for s, v in d.items()} for q, d in per.items()}
            row = {q: W.seq_mean_ci(list(d.values())) for q, d in tab.items()}
            dif = lambda x, y: W.seq_mean_ci([tab[x][s] - tab[y][s] for s in tab[x] if s in tab[y]])            # noqa: E731
            for arm in ARMS:
                for cond in ("main", "gt2d"):
                    if f"{arm}|{cond}" in tab:
                        row[f"{arm}|{cond} - WHAM"] = dif(f"{arm}|{cond}", "WHAM")
                        if f"{arm}|ev_removed" in tab:
                            row[f"{arm}|{cond} - {arm}|ev_removed"] = dif(f"{arm}|{cond}", f"{arm}|ev_removed")
                        if arm != "M0":
                            row[f"{arm}|{cond} - M0|main"] = dif(f"{arm}|{cond}", "M0|main")
            out[f"{st}|{sub}"] = row
    (RES / "attrib_model2d.json").write_text(json.dumps(out, indent=1, default=float))
    for k, v in out.items():
        print(k, {q: (round(x["mean"], 2), [round(y, 2) for y in x["ci"]]) for q, x in v.items() if " - " in q or q == "WHAM"})


def cmd_gtspikes(a):
    """Is the high-frequency energy of the GT a property of the motion or of a few annotation jumps?"""
    out = {}
    for sp, seq, k in cases("test", ("TEST_U", "TEST_I")):
        z = EV.load_rec(sp, seq, k)
        m = z["valid"] & z["init_stitched_avail"]
        r = {}
        for nm, R in (("GT", rot6d_np(z["R_gt"])), ("WHAM", wham_R(z))):
            w = np.linalg.norm(G.so3_log(np.swapaxes(R[:-1], -1, -2) @ R[1:]), axis=-1) * 30                    # rad/s
            acc = np.abs(np.diff(w, axis=0)) * 30
            ok = m[2:] & m[1:-1] & m[:-2]
            for part, j in (("root", [0]), ("local", list(range(1, 22)))):
                x = acc[ok][:, j].ravel()
                if len(x):
                    r[f"{nm}_{part}"] = {"mean_sq": float((x ** 2).mean()), "share_top1pct": float(np.sort(x ** 2)[::-1][:max(1, len(x) // 100)].sum() / max((x ** 2).sum(), 1e-9)), "median": float(np.median(x)), "p99": float(np.percentile(x, 99))}
        out[f"{seq}__a{k}"] = r
    keys = ("GT_root", "WHAM_root", "GT_local", "WHAM_local")
    out["summary"] = {q: {s: float(np.median([v[q][s] for n, v in out.items() if n != "summary" and q in v])) for s in ("mean_sq", "share_top1pct", "median", "p99")} for q in keys}
    (RES / "attrib_gtspikes.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=0))


# --------------------------------------------------------------------------------------------- C: jitter ---------
def band_energy(x, lo, hi, fps=30.0):
    """Mean squared amplitude of x (T,...) between lo and hi Hz (Hann window, mean removed), summed over components."""
    x = x - x.mean(0)
    w = np.hanning(len(x)).reshape(-1, *([1] * (x.ndim - 1)))
    F = np.fft.rfft(x * w, axis=0) / np.sqrt((w ** 2).sum() * len(x) / 2)
    fr = np.fft.rfftfreq(len(x), 1 / fps)
    m = (fr >= lo) & (fr < hi)
    return float((np.abs(F[m]) ** 2).sum(0).sum(-1).mean())


def stability(R, Rg, z, mask):
    """Stability of a motion against GT on contiguous evaluable runs (>= 45 frames)."""
    J = G.landmark_rest(EV.body(), z["init_stitched_betas"])
    Jg = G.landmark_rest(EV.body(str(z["gender"])), z["betas"])
    A, B = EV.thorax_frame_points(R, *J), EV.thorax_frame_points(Rg, *Jg)
    rel = lambda P, R0: np.einsum("tab,tjb->tja", R0, P)                        # noqa: E731
    sig = {"hand": (A["hand"], B["hand"]), "joints": (rel(A["P"], R[:, 0]), rel(B["P"], Rg[:, 0]))}
    w_loc = lambda R: G.so3_log(np.swapaxes(R[:-1], -1, -2) @ R[1:]) * 30       # noqa: E731  angular velocity, rad/s
    ang = {"root_w": (w_loc(R[:, :1]), w_loc(Rg[:, :1])), "local_w": (w_loc(R[:, 1:22]), w_loc(Rg[:, 1:22]))}
    rows = []
    for s, e in [(q[0], q[1]) for q in EV.LB.runs(mask)]:
        if e - s < 45:
            continue
        r = {"n": e - s}
        for nm, (p, g) in sig.items():
            p, g = p[s:e], g[s:e]
            ac, ag = np.diff(p, 2, axis=0) * 900, np.diff(g, 2, axis=0) * 900
            r[f"{nm}_speed"] = np.linalg.norm(np.diff(p, axis=0), axis=-1).mean() * 30
            r[f"{nm}_acc_err"] = np.linalg.norm(ac - ag, axis=-1).mean()
            r[f"{nm}_jerk"] = np.linalg.norm(np.diff(p, 3, axis=0), axis=-1).mean() * 27000
            r[f"{nm}_hf"], r[f"{nm}_err_hf"], r[f"{nm}_err_lf"] = band_energy(p, 5, 15.1), band_energy(p - g, 5, 15.1), band_energy(p - g, 0.2, 2)
        for nm, (p, g) in ang.items():
            p, g = p[s:e - 1], g[s:e - 1]
            r[f"{nm}_speed"] = np.linalg.norm(p, axis=-1).mean()
            r[f"{nm}_hf"], r[f"{nm}_err_hf"], r[f"{nm}_err_lf"] = band_energy(p, 5, 15.1), band_energy(p - g, 5, 15.1), band_energy(p - g, 0.2, 2)
        rows.append(r)
    return rows


def jitter_case(args):
    sp, seq, k = args
    z = EV.load_rec(sp, seq, k)
    Rg = rot6d_np(z["R_gt"])
    m = z["valid"] & z["init_stitched_avail"]
    st = {"GT": Rg, "WHAM": wham_R(z)}
    for arm in ARMS:
        for sd in SEEDS:
            st[f"{arm}_s{sd}"] = pred_R(sp, "main", arm, sd, seq, k)
            if arm == "FULL":
                st[f"FULL_passU_s{sd}"] = pred_R(sp, "main", arm, sd, seq, k, "R6_u")
    res = {n: stability(R, Rg, z, m) for n, R in st.items() if R is not None}
    # frame steps of the hand (chest frame) at window seams, at availability changes, elsewhere
    T = len(m)
    centre = np.array(EV.window_starts(T)) + EV.T_WIN / 2
    wi = np.abs(np.arange(T)[:, None] - centre[None]).argmin(1)
    seam = np.zeros(T, bool)
    seam[1:] = wi[1:] != wi[:-1]
    trk = np.load(C.W / "assoc" / sp / f"{seq}__a{k}.npz")["stitched_track"]
    sw = np.zeros(T, bool)
    sw[1:] = trk[1:] != trk[:-1]
    sw = sw | np.roll(sw, -1)
    ok = z["valid"] & np.roll(z["valid"], 1) & np.roll(z["valid"], -1)
    ok[[0, -1]] = False
    steps = {}
    for n, R in st.items():
        if R is None:
            continue
        h = EV.pred_points(R, z)["hand"] if n != "GT" else EV.gt_pts(sp, seq, k)["hand"]
        acc = np.zeros(T)
        acc[1:-1] = np.linalg.norm(np.diff(h, 2, axis=0), axis=-1).mean(1) * 900
        steps[n] = {q: (float(acc[mm & ok].sum()), int((mm & ok).sum())) for q, mm in
                    (("seam", (seam | np.roll(seam, -1)) & ~sw & m), ("track_change", sw), ("inside", ~seam & ~np.roll(seam, -1) & ~sw & m), ("wham_missing", ~z["init_stitched_avail"] & ~sw))}
    return seq, res, steps


def cmd_jitter(a):
    from multiprocessing import Pool
    with Pool(a.workers) as p:
        rs = p.map(jitter_case, cases("test", ("TEST_U", "TEST_I")))
    out = {"units": {"speed": "m/s or rad/s", "acc_err": "m/s^2", "jerk": "m/s^3", "hf": "m^2 or (rad/s)^2, 5-15 Hz", "lf": "0.2-2 Hz"}}
    names = list(rs[0][1])
    for st, seqs in (("TEST_U", C.TEST_U), ("TEST_I", C.TEST_I)):
        tab, sup = {}, {}
        for n in names:
            per = {}
            for seq, res, _ in rs:
                if seq in seqs:
                    per.setdefault(seq, []).extend(res.get(n, []))
            per = {s: v for s, v in per.items() if v}
            keys = [q for q in next(iter(per.values()))[0] if q != "n"]
            tab[n] = {q: {s: sum(r[q] * r["n"] for r in v) / sum(r["n"] for r in v) for s, v in per.items()} for q in keys}
            sup[n] = sum(r["n"] for v in per.values() for r in v)
        row = {}
        for n in names:
            row[n] = {q: float(np.mean(list(v.values()))) for q, v in tab[n].items()}
            for q in ("hand_jerk", "joints_jerk", "hand_hf", "joints_hf", "root_w_hf", "local_w_hf", "hand_acc_err", "joints_acc_err"):
                if n != "WHAM":
                    row[n][f"{q}_ratio_to_WHAM"] = W.seq_mean_ci([np.log(tab[n][q][s] / tab["WHAM"][q][s]) for s in tab[n][q]])
                if n != "GT" and "acc_err" not in q:
                    row[n][f"{q}_ratio_to_GT"] = W.seq_mean_ci([np.log(tab[n][q][s] / tab["GT"][q][s]) for s in tab[n][q]])
        for r in row.values():
            for q, x in r.items():
                if isinstance(x, dict) and x["mean"] is not None:
                    x["mean"], x["ci"] = float(np.exp(x["mean"])), [float(np.exp(y)) for y in x["ci"]]
        out[st] = {"frames": sup, "table": row}
        stp = {}
        for n in names:
            for q in ("seam", "track_change", "inside", "wham_missing"):
                v = [s[n][q] for seq, _, s in rs if seq in seqs and n in s]
                stp.setdefault(n, {})[q] = {"hand_acc": sum(x for x, _ in v) / max(sum(c for _, c in v), 1), "n": sum(c for _, c in v)}
        out[st]["hand_acceleration_by_place"] = stp
    (RES / "attrib_jitter.json").write_text(json.dumps(out, indent=1, default=float))
    t = out["TEST_U"]["table"]
    for n in names:
        print(n, {q: round(t[n][q], 4) for q in ("hand_speed", "hand_jerk", "hand_acc_err", "hand_hf", "joints_jerk", "root_w_hf", "local_w_hf", "hand_err_lf")},
              {q: round(x["hand_acc"], 1) for q, x in out["TEST_U"]["hand_acceleration_by_place"][n].items()})


# ----------------------------------------------------------------------------------------- D: distributions ------
def err_stats(E, hand):
    """E (N,T,22,3) rotation-vector errors of windows, hand (N,T,2) cm."""
    ang = np.degrees(np.linalg.norm(E, axis=-1))
    x = E - E.mean(1, keepdims=True)
    ac = {}
    for lag in (1, 5, 15, 30):
        ac[str(lag)] = float((x[:, lag:] * x[:, :-lag]).sum() / max((x ** 2).sum() * (1 - lag / E.shape[1]), 1e-9))
    joint = {"root": [0], "spine": [3, 6, 9], "head": [12, 15], "legs": [1, 2, 4, 5, 7, 8], "clavicle": [13, 14], "shoulder": [16, 17], "elbow": [18, 19], "wrist": [20, 21]}
    return {"hand_cm": {"mean": float(hand.mean()), "pct_10_50_90": np.percentile(hand, [10, 50, 90]).round(2).tolist()},
            "angle_deg": {q: float(ang[:, :, j].mean()) for q, j in joint.items()}, "share_constant_in_window": float((E.mean(1) ** 2).sum() / max((E ** 2).mean(1).sum(), 1e-12)),
            "autocorrelation_lag_frames": ac, "windows": int(len(E))}


def cmd_dist(a):
    import w161_synth as SY
    out = {}

    def real(sp, seqs, init=None):
        E, H = [], []
        for seq in seqs:
            for k in EV.actors(sp, seq):
                z = EV.load_rec(sp, seq, k)
                Rw, av = (rot6d_np(z["init_stitched_6d"]), z["init_stitched_avail"]) if init is None else init(seq, k)
                Rg = rot6d_np(z["R_gt"])
                m = z["valid"] & av
                e = G.so3_log(np.swapaxes(Rg[:, :22], -1, -2) @ Rw[:, :22])
                J, vr, w = G.landmark_rest(EV.body(), z["init_stitched_betas"] if "init_stitched_betas" in z else z["betas"])
                h = np.linalg.norm(EV.thorax_frame_points(Rw, J, vr, w)["hand"] - EV.gt_pts(sp, seq, k)["hand"], axis=-1) * 100
                for s in range(0, len(m) - 95, 96):
                    if m[s:s + 96].all():
                        E.append(e[s:s + 96])
                        H.append(h[s:s + 96])
        return err_stats(np.stack(E), np.stack(H))
    out["real_TEST_U"] = real("test", C.TEST_U)
    out["real_TEST_I"] = real("test", C.TEST_I)
    out["real_VAL_FIT"] = real("validation", sorted(set(C.VAL_FIT) - set(C.GT_CORRUPT)))
    out["real_VAL_SELECT"] = real("validation", C.VAL_SELECT)
    ta = W.W2 / "assoc/train"
    if ta.exists():
        def init(seq, k):
            z = np.load(ta / f"{seq}__a{k}.npz")
            p = z["stitched_pose"]
            av = np.isfinite(p).all(1)
            from w161_data import R_from_pose72
            return R_from_pose72(np.nan_to_num(p)), av
        out["real_TRAIN"] = real("train", sorted({f.stem.rsplit("__a", 1)[0] for f in ta.glob("*__a*.npz")}), init)
    SY.dropout = lambda *x, **y: None
    ds = SY.AmassSynth("train", SY.Engine(use_depth=True, contamination=False, occlusion=True))
    rng = np.random.default_rng(162)
    E, H = [], []
    for i in range(a.n):
        r = np.random.default_rng(1000 + i)
        it = ds.item(int(rng.integers(len(ds))), r)
        if it["avail"].min() < 1:
            continue
        Ri, Rg = rot6d_np(it["init6d"]), rot6d_np(it["gt6d"])
        E.append(G.so3_log(np.swapaxes(Rg[:, :22], -1, -2) @ Ri[:, :22]))
        P = EV.thorax_frame_points(Ri, *(it[q].astype(float) for q in ("jrest_init", "lmv_init", "lmw_init")))["hand"]
        _, Gm = G.fk_local(Rg, it["jrest_gt"].astype(float))
        gh = np.einsum("tji,tkj->tki", Gm[:, 9], it["gtlm"][:, 2:4] - it["gtpos"][:, 9][:, None])
        H.append(np.linalg.norm(P - gh, axis=-1) * 100)
    out["W161_synthetic_training"] = err_stats(np.stack(E), np.stack(H))
    (RES / "attrib_dist.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=0, default=float))


def axes_job(f):
    """Hand error of WHAM and the W161 arms in the picture plane and along the viewing direction, one track."""
    import w162_data as D
    import w162_eval as E
    seq, k = f.stem.rsplit("__a", 1)
    z = EV.load_rec("test", seq, int(k))
    m = z["valid"] & z["init_stitched_avail"]
    out = {"WHAM": E.frame_terms("test", seq, int(k), D.rot6(np.load(D.STORE / "test" / f.name)["wham6"]))}
    for a in ARMS:
        for s in SEEDS:
            out[f"{a}_s{s}"] = E.frame_terms("test", seq, int(k), D.rot6(np.load(C.W / "preds/test/main" / f"{a}_s{s}" / f.name)["R6"]))
    big = out["WHAM"]["hand"] > 15
    return seq, {n: {q: {"all": (float(t[q][m].sum()), int(2 * m.sum())), "wham_gt15": (float(t[q][m][big[m]].sum()), int(big[m].sum()))} for q in AXES} for n, t in out.items()}


AXES = ("hand", "hand_plane", "hand_depth")


def cmd_axes(a):
    from multiprocessing import Pool
    fs = [f for f in sorted((C.W / "preds/test/main" / f"{ARMS[0]}_s0").glob("*.npz")) if (W.W2 / "store/test" / f.name).exists()]
    with Pool(a.workers) as p:
        rows = p.map(axes_job, fs, chunksize=1)
    out = {}
    for st, seqs in (("TEST_U", C.TEST_U), ("TEST_I", C.TEST_I)):
        for sub in ("all", "wham_gt15"):
            for n in ("WHAM",) + tuple(ARMS):
                runs = [n] if n == "WHAM" else [f"{n}_s{s}" for s in SEEDS]
                for q in AXES:
                    def val(u, s):
                        v = [r[u][q][sub] for g, r in rows if g == s]
                        return sum(x for x, _ in v) / sum(c for _, c in v) if v and sum(c for _, c in v) else None
                    v = [(np.mean([val(u, s) for u in runs]), val("WHAM", s)) for s in seqs if val("WHAM", s) is not None]
                    d = W.seq_mean_ci([x - y for x, y in v])
                    out[f"{st}|{sub}|{n}|{q}"] = {"mean": float(np.mean([x for x, _ in v])), "minus_wham": d["mean"], "ci": d["ci"]}
    (RES / "attrib_axes.json").write_text(json.dumps(out, indent=1))
    for k, r in out.items():
        print(k, round(r["mean"], 2), round(r["minus_wham"], 2), [round(x, 2) for x in r["ci"]])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("rule", "model2d", "axes", "correction", "jitter", "gtspikes", "dist"):
        p = sub.add_parser(n)
        p.add_argument("--workers", type=int, default=6)
        p.add_argument("--n", type=int, default=300)
    p = sub.add_parser("replay")
    p.add_argument("--stage", default="finetune", choices=("finetune", "pretrain"))
    p.add_argument("--alpha", type=float, nargs="+", default=[0, 0.25, 0.5, 0.75, 1, 1.5, 2])
    p.add_argument("--arms", nargs="+", default=list(ARMS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--strata", nargs="+", default=["TEST_U"])
    p.add_argument("--no-evidence", action="store_true")
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
