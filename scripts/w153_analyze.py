"""W153 analysis (vislab70, CPU, numpy only): predictions of B / C (/ D) + prior A + frozen-WHAM relations ->
aggregate metrics with sequence-level cluster-bootstrap uncertainty, interventions, complementarity, pose consistency
and the declared verdicts (``examples/experimental_body_frame/w153_declaration.json``).

  gate      Stage 2 decision on VAL_SELECT only (no EVAL_FRESH metric is computed).
  analyze   full aggregate report (EVAL_FRESH verdict population; HIST_DEV / VAL_SELECT reported separately).

Private inputs: W152 paired arrays, W153 uv labels / sample plan / predictions.  Output: aggregate JSON only.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import w152_geometry as GEO
import w153_relations as REL

N_BOOT = 2000
SEED = 153
BIN = ("depth", "h", "v", "front")
TBIN = ("dchange", "flexchange")
REG = ("uv", "dist", "bone_dir", "flex")
MIN_N = 5
CONF = 0.8


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


# ------------------------------------------------------------------------------------------------------ data ---
class Data:
    def __init__(self, samples, uv_dir, roles):
        self.plan = [x for x in json.loads(Path(samples).read_text())["pairs"] if x["role"] in roles]
        self.arr = {}
        for x in self.plan:
            z = np.load(Path(x["root"]) / f"{x['pair']}.npz")
            self.arr[x["pair"]] = {"ref_rr": z["ref_rr"], "wham_local": z["wham_local"], "wham_rest": z["wham_rest"],
                                   "uv": np.load(Path(uv_dir) / f"{x['pair']}.npz")["uv"], "x": x}

    def role(self, r):
        return [x for x in self.plan if x["role"] == r]

    def ref(self, pairs, ts):
        return np.stack([self.arr[p]["ref_rr"][int(t)] for p, t in zip(pairs, ts)])

    def uv(self, pairs, ts):
        return np.stack([self.arr[p]["uv"][int(t)] for p, t in zip(pairs, ts)])

    def wham(self, pairs, ts):
        loc = np.stack([self.arr[p]["wham_local"][int(t)] for p, t in zip(pairs, ts)])
        rest = np.stack([self.arr[p]["wham_rest"][int(t)] for p, t in zip(pairs, ts)])
        return GEO.fk_rr(loc, rest)

    def seq(self, pairs):
        return np.array([self.arr[p]["x"]["sequence"] for p in pairs])

    def far(self, p, t):
        v = self.arr[p]["x"]["far"].get(str(int(t)))
        return None if v is None else int(v)


def seq_index(seq):
    u = sorted(set(seq.tolist()))
    return np.array([u.index(s) for s in seq]), u


# ----------------------------------------------------------------------------------------------------- prior ---
def make_prior(D):
    rows = [(x["pair"], t) for x in D.role("TRAIN_ADAPT") for t in x["static"]]
    P = D.ref([p for p, _ in rows], [t for _, t in rows])
    U = D.uv([p for p, _ in rows], [t for _, t in rows])
    s = REL.static(P)
    pr = {}
    for k, (y, m) in REL.binary_targets(s).items():
        n = m.sum(0)
        pr[k] = np.where(n > 0, (y & m).sum(0) / np.maximum(n, 1), 0.5)
    pr["dist"] = s["dist"].mean(0)
    pr["bone_dir"] = REL.unit(s["bone_dir"].mean(0))
    pr["flex"] = s["flex"].mean(0)
    ins = (np.abs(U) < 1.5).all(-1)
    pr["uv"] = np.stack([U[ins[:, j], j].mean(0) for j in range(REL.J)])
    trows = [(x["pair"], t) for x in D.role("TRAIN_ADAPT") for t in x["temporal"]]
    Pa = D.ref([p for p, _ in trows], [t for _, t in trows])
    Pb = D.ref([p for p, _ in trows], [t + REL.DELTA_T for _, t in trows])
    tf, tr = REL.temporal(Pa, Pb), REL.temporal(Pb, Pa)
    for k, band in (("dchange", REL.BAND["dchange"]), ("flexchange", REL.BAND["flexchange_deg"])):
        v = np.concatenate([tf[k], tr[k]])
        m = np.abs(v) >= band
        pr[k] = np.where(m.sum(0) > 0, ((v > 0) & m).sum(0) / np.maximum(m.sum(0), 1), 0.5)
    mc = np.concatenate([tf["motion"], tr["motion"]])
    pr["motion"] = np.array([np.bincount(mc[:, j][mc[:, j] >= 0], minlength=6).argmax() for j in range(mc.shape[1])])
    return pr


def prior_logit(rate):
    r = np.clip(rate, 1e-3, 1 - 1e-3)
    return np.log(r / (1 - r))


# ------------------------------------------------------------------------------------------------- bootstrap ---
def boot_pick(S, rng):
    return rng.integers(S, size=(N_BOOT, S))


def ci(dist, point):
    return {"value": None if point is None or not np.isfinite(point) else float(point),
            "lo": float(np.nanpercentile(dist, 2.5)) if np.isfinite(dist).any() else None,
            "hi": float(np.nanpercentile(dist, 97.5)) if np.isfinite(dist).any() else None}


def boot_ratio(num, den, si, S, pick):
    """Pooled ratio sum(num) / sum(den) over rows, CI by resampling sequences."""
    ns = np.bincount(si, weights=num, minlength=S)
    ds = np.bincount(si, weights=den, minlength=S)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = ns[pick].sum(1) / ds[pick].sum(1)
    pt = ns.sum() / ds.sum() if ds.sum() > 0 else np.nan
    r = ci(d, pt)
    r["n"] = int(ds.sum())
    return r, d


def boot_mean(x, si, S, pick):
    return boot_ratio(np.asarray(x, float), np.ones(len(x)), si, S, pick)


def conf_counts(pp, y, m, si, S):
    """(S, L, 4): TP, #pos, TN, #neg over decisive instances."""
    L = y.shape[1]
    C = np.zeros((S, L, 4))
    for s in range(S):
        sel = si == s
        yy, mm, p = y[sel], m[sel], pp[sel]
        C[s, :, 0] = (p & yy & mm).sum(0)
        C[s, :, 1] = (yy & mm).sum(0)
        C[s, :, 2] = (~p & ~yy & mm).sum(0)
        C[s, :, 3] = (~yy & mm).sum(0)
    return C


def ba_of(C, labels=None):
    """Macro balanced accuracy over labels; C (..., L, 4).  labels: fixed boolean set (else >= MIN_N per class)."""
    ok = (C[..., 1] >= MIN_N) & (C[..., 3] >= MIN_N) if labels is None else (labels & (C[..., 1] > 0) & (C[..., 3] > 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        b = (C[..., 0] / C[..., 1] + C[..., 2] / C[..., 3]) / 2
    b = np.where(ok, b, 0.0)
    n = ok.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, b.sum(-1) / np.maximum(n, 1), np.nan), n


def boot_ba(C, pick, labels):
    full = C.sum(0)
    pt, n = ba_of(full, labels)
    d, _ = ba_of(C[pick].sum(1), labels)
    r = ci(d, float(pt))
    r["labels"] = int(n)
    return r, d


def ece(logit, y, m, bins=10):
    p = sig(logit[m])
    yy = y[m]
    conf = np.maximum(p, 1 - p)
    corr = (p > 0.5) == yy
    e, edges = 0.0, np.linspace(0.5, 1.0, bins + 1)
    for i in range(bins):
        s = (conf >= edges[i]) & ((conf < edges[i + 1]) if i < bins - 1 else (conf <= 1.0))
        if s.any():
            e += s.mean() * abs(conf[s].mean() - corr[s].mean())
    return float(e)


# ---------------------------------------------------------------------------------------------- binary family ---
def binary_family(logit, y, m, si, S, pick, rate, seq_names):
    pp = logit > 0
    C = conf_counts(pp, y, m, si, S)
    labels = (C.sum(0)[:, 1] >= MIN_N) & (C.sum(0)[:, 3] >= MIN_N)
    r, d = boot_ba(C, pick, labels)
    per_seq = {}
    for s in range(S):
        b, n = ba_of(C[s])
        per_seq[seq_names[s]] = {"ba": None if not np.isfinite(b) else float(b), "labels": int(n)}
    pm = np.broadcast_to(rate > 0.5, y.shape)
    out = {"ba": r, "acc": float((pp == y)[m].mean()), "prior_majority_acc": float((pm == y)[m].mean()),
           "instances": int(m.sum()), "ece": ece(logit, y, m), "per_sequence": per_seq}
    nseq = sum(v["ba"] is not None for v in per_seq.values())
    win = sum((v["ba"] or 0) > 0.5 for v in per_seq.values())
    out["above_prior"] = bool(r["value"] is not None and r["value"] - 0.5 >= 0.05 and r["lo"] > 0.5 and win >= math.ceil(0.75 * nseq))
    out["sequences_above_0.5"] = f"{win}/{nseq}"
    return out, C, labels, d


def subset_ba(C, cols):
    cols = np.asarray(cols)
    b, n = ba_of(C.sum(0)[cols])
    return {"ba": None if not np.isfinite(b) else float(b), "labels": int(n)}


def pair_category(i, j):
    ri, rj = REL.JOINT_REGION[i], REL.JOINT_REGION[j]
    if ri == rj:
        return "within_region"
    if "torso" in (ri, rj):
        return "torso_limb"
    return "cross_limb"


PAIR_CAT = np.array([pair_category(i, j) for i, j in REL.PAIRS])


def breakdowns(fam, C, logit, y, m, s, uv, rate, si, S, pick):
    out = {}
    if fam in ("depth", "h", "v"):
        out["per_joint"] = {REL.NAMES[j]: subset_ba(C, [k for k, (a, b) in enumerate(REL.PAIRS) if j in (a, b)]) for j in range(REL.J)}
        out["pair_category"] = {c: subset_ba(C, np.where(PAIR_CAT == c)[0]) for c in ("within_region", "torso_limb", "cross_limb")}
        out["lr_pairs"] = subset_ba(C, REL.LR_IDX)
        out["lr_pairs_detail"] = {f"{REL.NAMES[a]}|{REL.NAMES[b]}": subset_ba(C, [k]) for (a, b), k in zip(REL.LR, REL.LR_IDX)}
    else:
        out["per_region_child"] = {r: subset_ba(C, [k for k, (c, _) in enumerate(REL.BONES) if REL.JOINT_REGION[c] == r]) for r in REL.REGION}
    strata = {}
    pm = np.broadcast_to(rate > 0.5, y.shape)
    pp = logit > 0
    out_uv = (np.abs(uv) > 1).any(-1)
    if fam in ("depth", "h", "v"):
        trunc = out_uv[:, REL.PI] | out_uv[:, REL.PJ]
    else:
        trunc = out_uv[:, [c for c, _ in REL.BONES]] | out_uv[:, [p for _, p in REL.BONES]]
    conds = {"truncated": trunc, "inside_crop": ~trunc}
    if fam == "depth":
        a = np.abs(s["depth"])
        conds.update({"moderate_5_15cm": a < REL.BAND["depth_clear_m"], "clear_ge15cm": a >= REL.BAND["depth_clear_m"],
                      "collapsed_2d_clear": (s["hv_sep"] < REL.BAND["collapsed_2d_m"]) & (a >= REL.BAND["depth_clear_m"])})
    for name, cnd in conds.items():
        mm = m & cnd
        if mm.sum() == 0:
            strata[name] = {"instances": 0}
            continue
        Cs = conf_counts(pp, y, mm, si, S)
        labels = (Cs.sum(0)[:, 1] >= MIN_N) & (Cs.sum(0)[:, 3] >= MIN_N)
        r, _ = boot_ba(Cs, pick, labels) if labels.any() else ({"value": None, "labels": 0}, None)
        acc_num = ((pp == y) & mm).sum(1).astype(float)
        pacc_num = ((pm == y) & mm).sum(1).astype(float)
        a_m, da = boot_ratio(acc_num, mm.sum(1).astype(float), si, S, pick)
        a_p, dp = boot_ratio(pacc_num, mm.sum(1).astype(float), si, S, pick)
        strata[name] = {"instances": int(mm.sum()), "ba": r, "acc": a_m, "prior_majority_acc": a_p["value"],
                        "acc_minus_prior": ci(da - dp, (a_m["value"] or 0) - (a_p["value"] or 0))}
    out["strata"] = strata
    return out


# ------------------------------------------------------------------------------------------- regression family ---
def reg_errors(fam, pred, s, uv):
    if fam == "uv":
        ins = (np.abs(uv) < 1).all(-1)
        e = np.linalg.norm(pred - uv, axis=-1) * 128
        return np.where(ins.sum(1) > 0, (e * ins).sum(1) / np.maximum(ins.sum(1), 1), np.nan)
    if fam == "dist":
        return np.abs(pred - s["dist"]).mean(1)
    if fam == "bone_dir":
        return np.rad2deg(np.arccos(np.clip((REL.unit(pred) * s["bone_dir"]).sum(-1), -1, 1))).mean(1)
    return np.abs(pred - s["flex"]).mean(1)


def regression_family(fam, pred, prior, s, uv, si, S, pick, seq_names):
    e = reg_errors(fam, pred, s, uv)
    ep = reg_errors(fam, np.broadcast_to(prior[fam], pred.shape), s, uv)
    ok = np.isfinite(e) & np.isfinite(ep)
    r, d = boot_mean(e[ok], si[ok], S, pick)
    rp, dp = boot_mean(ep[ok], si[ok], S, pick)
    diff = ci(d - dp, r["value"] - rp["value"])
    per_seq = {seq_names[k]: {"model": float(e[ok & (si == k)].mean()), "prior": float(ep[ok & (si == k)].mean())} for k in range(S) if (ok & (si == k)).any()}
    above = bool(r["value"] <= 0.9 * rp["value"] and diff["hi"] < 0)
    return {"error": r, "prior_error": rp, "model_minus_prior": diff, "ratio_to_prior": r["value"] / rp["value"],
            "per_sequence": per_seq, "above_prior": above,
            "unit": {"uv": "px (256 crop)", "dist": "normalised distance", "bone_dir": "deg", "flex": "deg"}[fam]}, e


# --------------------------------------------------------------------------------------------- static model ---
def load_pred(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def static_labels(D, pairs, ts):
    P = D.ref(pairs, ts)
    s = REL.static(P)
    return P, s, REL.binary_targets(s), D.uv(pairs, ts)


def static_report(D, pred, prior, rng, full=True):
    pairs, ts = pred["pair"], pred["t"].astype(int)
    seq = D.seq(pairs)
    si, names = seq_index(seq)
    S = len(names)
    pick = boot_pick(S, rng)
    P, s, bt, uv = static_labels(D, pairs, ts)
    rep, Cs = {"rows": int(len(ts)), "sequences": names}, {}
    for fam in BIN:
        y, m = bt[fam]
        r, C, labels, d = binary_family(pred[fam], y, m, si, S, pick, prior[fam], names)
        if full:
            r["breakdowns"] = breakdowns(fam, C, pred[fam], y, m, s, uv, prior[fam], si, S, pick)
        rep[fam] = r
        Cs[fam] = (C, labels, d)
    errs = {}
    for fam in REG:
        rep[fam], errs[fam] = regression_family(fam, pred[fam], prior, s, uv, si, S, pick, names)
    if full:
        rep["bone_dir"]["per_region_child_deg"] = {
            r: float(np.rad2deg(np.arccos(np.clip((REL.unit(pred["bone_dir"]) * s["bone_dir"]).sum(-1), -1, 1)))[:, [k for k, (c, _) in enumerate(REL.BONES) if REL.JOINT_REGION[c] == r]].mean())
            for r in REL.REGION}
        rep["flex"]["per_angle_deg"] = {n: {"model": float(np.abs(pred["flex"][:, i] - s["flex"][:, i]).mean()),
                                            "prior": float(np.abs(prior["flex"][i] - s["flex"][:, i]).mean())} for i, n in enumerate(REL.FLEX_NAMES)}
        ins = (np.abs(uv) < 1).all(-1)
        e = np.linalg.norm(pred["uv"] - uv, axis=-1) * 128
        rep["uv"]["per_joint_px"] = {REL.NAMES[j]: float(e[ins[:, j], j].mean()) for j in range(REL.J)}
    return rep, Cs, errs, (pairs, ts, si, S, pick, names, P, s, bt, uv)


# ---------------------------------------------------------------------------------------------- interventions ---
def interventions(D, pred, prior, blank, ctx, model_errs):
    pairs, ts, si, S, pick, names, P, s, bt, uv = ctx
    idx = {(p, int(t)): i for i, (p, t) in enumerate(zip(pairs, ts))}
    r_a, r_b = [], []
    for i, (p, t) in enumerate(zip(pairs, ts)):
        f = D.far(p, t)
        if f is not None and (p, f) in idx:
            r_a.append(i)
            r_b.append(idx[(p, f)])
    r_a, r_b = np.array(r_a), np.array(r_b)
    out = {"same_actor_rows": int(len(r_a))}
    sa = {}
    for fam in BIN:
        y, m = bt[fam]
        ch = m[r_a] & m[r_b] & (y[r_a] != y[r_b])
        pa, pb = pred[fam][r_a] > 0, pred[fam][r_b] > 0
        follow = ((pb == y[r_b]) & ch).sum(1).astype(float)
        stay = ((pb == y[r_a]) & ch).sum(1).astype(float)
        both = ((pa == y[r_a]) & (pb == y[r_b]) & ch).sum(1).astype(float)
        moved = ((pa != pb) & ch).sum(1).astype(float)
        den = ch.sum(1).astype(float)
        prior_follow = ((np.broadcast_to(prior[fam] > 0.5, ch.shape) == y[r_b]) & ch).sum(1).astype(float)
        fr, _ = boot_ratio(follow, den, si[r_a], S, pick)
        sa[fam] = {"changed_instances": int(den.sum()), "follow_rate": fr,
                   "both_frames_correct": boot_ratio(both, den, si[r_a], S, pick)[0]["value"],
                   "prediction_changed": boot_ratio(moved, den, si[r_a], S, pick)[0]["value"],
                   "agrees_with_unchanged_t": float(stay.sum() / max(den.sum(), 1)),
                   "prior_follow_rate": float(prior_follow.sum() / max(den.sum(), 1))}
        sa[fam]["source_following"] = bool(fr["value"] is not None and fr["value"] >= 0.60 and fr["lo"] > 0.5)
    for fam in REG:
        e_sw = reg_errors(fam, pred[fam][r_b], {k: v[r_a] for k, v in s.items()}, uv[r_a])
        e_m = model_errs[fam][r_a]
        ok = np.isfinite(e_sw) & np.isfinite(e_m)
        r, _ = boot_mean(e_sw[ok] - e_m[ok], si[r_a][ok], S, pick)
        gt_b = uv[r_b] if fam == "uv" else s[fam][r_b]
        gap = reg_errors(fam, gt_b, {k: v[r_a] for k, v in s.items()}, uv[r_a])     # descriptive: GT(t') scored against GT(t)
        sa[fam] = {"swap_minus_matched_error": r, "source_following": bool(r["lo"] is not None and r["lo"] > 0),
                   "reference_change_t_to_t_prime": float(np.nanmean(gap))}
    out["same_actor_swap"] = sa
    # different sequence: deterministic partner = same within-sequence index (mod) in the next sequence
    rows_by = [np.where(si == k)[0] for k in range(S)]
    part = np.empty(len(ts), int)
    for k in range(S):
        nxt = rows_by[(k + 1) % S]
        part[rows_by[k]] = nxt[np.arange(len(rows_by[k])) % len(nxt)]
    ds = {}
    for fam in BIN:
        y, m = bt[fam]
        C = conf_counts(pred[fam][part] > 0, y, m, si, S)
        labels = (C.sum(0)[:, 1] >= MIN_N) & (C.sum(0)[:, 3] >= MIN_N)
        ds[fam] = {"ba_vs_own_labels": boot_ba(C, pick, labels)[0]}
    for fam in REG:
        e = reg_errors(fam, pred[fam][part], s, uv)
        ok = np.isfinite(e) & np.isfinite(model_errs[fam])
        ds[fam] = {"error": boot_mean(e[ok], si[ok], S, pick)[0], "minus_matched": boot_mean(e[ok] - model_errs[fam][ok], si[ok], S, pick)[0]}
    out["different_sequence"] = ds
    if blank is not None:
        bl = {}
        for fam in BIN:
            bl[fam] = {"agrees_with_prior_majority": float(((blank[fam][0] > 0) == (prior[fam] > 0.5)).mean()),
                       "mean_abs_prob_minus_prior": float(np.abs(sig(blank[fam][0]) - prior[fam]).mean())}
        for fam in REG:
            e = reg_errors(fam, np.broadcast_to(blank[fam][0], pred[fam].shape), s, uv)
            ep = reg_errors(fam, np.broadcast_to(prior[fam], pred[fam].shape), s, uv)
            bl[fam] = {"error": float(np.nanmean(e)), "prior_error": float(np.nanmean(ep))}
        out["blank"] = bl
    return out


# ------------------------------------------------------------------------------------------------- temporal ---
def temporal_report(D, preds, prior, single, rng):
    """preds: {tfwd, trev, tdup} prediction dicts of one temporal model (same row order)."""
    f, r = preds["tfwd"], preds["trev"]
    if not (np.array_equal(f["pair"], r["pair"]) and np.array_equal(f["t"], r["t"])):
        raise RuntimeError("temporal prediction rows differ between forward and reversed")
    pairs, ts = f["pair"], f["t"].astype(int)
    si, names = seq_index(D.seq(pairs))
    S = len(names)
    pick = boot_pick(S, rng)
    Pa, Pb = D.ref(pairs, ts), D.ref(pairs, ts + REL.DELTA_T)
    tf, tr = REL.temporal(Pa, Pb), REL.temporal(Pb, Pa)
    rep = {"rows": int(len(ts)), "sequences": names}
    Cs = {}
    si2 = np.concatenate([si, si])
    for fam in TBIN:
        band = REL.BAND["dchange"] if fam == "dchange" else REL.BAND["flexchange_deg"]
        y = np.concatenate([tf[fam] > 0, tr[fam] > 0])
        m = np.concatenate([np.abs(tf[fam]) >= band, np.abs(tr[fam]) >= band])
        lg = np.concatenate([f[fam], r[fam]])
        res, C, labels, d = binary_family(lg, y, m, si2, S, pick, prior[fam], names)
        Cs[fam] = (C, labels, d)
        res["forward_only_acc"] = float(((f[fam] > 0) == (tf[fam] > 0))[np.abs(tf[fam]) >= band].mean())
        mf = np.abs(tf[fam]) >= band
        flip = (((f[fam] > 0) != (r[fam] > 0)) & mf).sum(1).astype(float)
        fl, _ = boot_ratio(flip, mf.sum(1).astype(float), si, S, pick)
        res["flip_rate"] = fl
        res["order_use"] = bool(fl["value"] is not None and fl["value"] >= 0.60 and fl["lo"] > 0.5)
        if "tdup" in preds:
            dup = preds["tdup"][fam]
            res["confidence_fwd"] = float(np.abs(sig(f[fam]) - 0.5).mean())
            res["confidence_dup"] = float(np.abs(sig(dup) - 0.5).mean())
            res["dup_uninformative_frac"] = float((np.abs(sig(dup) - 0.5) < 0.1).mean())
        res["source_grounded_success"] = bool(res["above_prior"] and res["order_use"])
        rep[fam] = res
    # motion
    yf, yr = tf["motion"], tr["motion"]
    lf, lr = f["motion"].argmax(-1), r["motion"].argmax(-1)
    y = np.concatenate([yf, yr])
    pr_ = np.concatenate([lf, lr])
    mv = y >= 0
    CM = np.zeros((S, 6, 6))
    for k in range(S):
        sel = (si2 == k)[:, None] & mv
        np.add.at(CM[k], (y[sel], pr_[sel]), 1)

    def mba(cm):
        rs = cm.sum(-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            rec = np.diagonal(cm, axis1=-2, axis2=-1) / rs
        return np.nanmean(np.where(rs > 0, rec, np.nan), -1)

    d = mba(CM[pick].sum(1))
    pt = float(mba(CM.sum(0)))
    pmot = np.broadcast_to(prior["motion"], y.shape)
    CMp = np.zeros((6, 6))
    np.add.at(CMp, (y[mv], pmot[mv]), 1)
    mres = {"ba": ci(d, pt), "acc": float((pr_ == y)[mv].mean()), "prior_ba": float(mba(CMp)), "prior_acc": float((pmot == y)[mv].mean()),
            "moving_instances": int(mv.sum()), "chance_ba": 1 / 6}
    mres["above_prior"] = bool(pt - 1 / 6 >= 0.05 and mres["ba"]["lo"] > 1 / 6)
    mvf = yf >= 0
    opp = ((lr == (lf ^ 1)) & mvf).sum(1).astype(float)
    same = ((lr == lf) & mvf).sum(1).astype(float)
    dd = mvf.sum(1).astype(float)
    ro, do = boot_ratio(opp, dd, si, S, pick)
    rs_, ds_ = boot_ratio(same, dd, si, S, pick)
    mres["reversal_opposite_rate"] = ro
    mres["reversal_same_rate"] = rs_
    mres["opposite_minus_same"] = ci(do - ds_, ro["value"] - rs_["value"])
    mres["order_use"] = bool(mres["opposite_minus_same"]["lo"] is not None and mres["opposite_minus_same"]["lo"] > 0)
    if "tdup" in preds:
        sm = lambda x: np.exp(x - x.max(-1, keepdims=True)) / np.exp(x - x.max(-1, keepdims=True)).sum(-1, keepdims=True)  # noqa: E731
        mres["max_prob_fwd"] = float(sm(f["motion"]).max(-1).mean())
        mres["max_prob_dup"] = float(sm(preds["tdup"]["motion"]).max(-1).mean())
    mres["source_grounded_success"] = bool(mres["above_prior"] and mres["order_use"])
    rep["motion"] = mres
    # static outputs of the multi-frame model vs the single-frame model on the same frames
    P_t = Pa
    s = REL.static(P_t)
    bt = REL.binary_targets(s)
    sidx = {(p, int(t)): i for i, (p, t) in enumerate(zip(single["pair"], single["t"]))}
    rows = np.array([sidx[(p, int(t))] for p, t in zip(pairs, ts)])
    mf_ = {}
    for fam in BIN:
        y_, m_ = bt[fam]
        C1 = conf_counts(f[fam] > 0, y_, m_, si, S)
        C0 = conf_counts(single[fam][rows] > 0, y_, m_, si, S)
        labels = (C0.sum(0)[:, 1] >= MIN_N) & (C0.sum(0)[:, 3] >= MIN_N)
        r1, d1 = boot_ba(C1, pick, labels)
        r0, d0 = boot_ba(C0, pick, labels)
        mf_[fam] = {"multi_frame_ba": r1["value"], "single_frame_ba": r0["value"], "difference": ci(d1 - d0, r1["value"] - r0["value"])}
        Pb_s = REL.binary_targets(REL.static(Pb))[fam]
        Cr = conf_counts(r[fam] > 0, Pb_s[0], Pb_s[1], si, S)
        mf_[fam]["reversed_static_ba_vs_first_presented"] = boot_ba(Cr, pick, (Cr.sum(0)[:, 1] >= MIN_N) & (Cr.sum(0)[:, 3] >= MIN_N))[0]["value"]
    for fam in REG:
        uv = D.uv(pairs, ts)
        e1 = reg_errors(fam, f[fam], s, uv)
        e0 = reg_errors(fam, single[fam][rows], s, uv)
        ok = np.isfinite(e1) & np.isfinite(e0)
        mf_[fam] = {"multi_frame": float(e1[ok].mean()), "single_frame": float(e0[ok].mean()),
                    "difference": boot_mean(e1[ok] - e0[ok], si[ok], S, pick)[0]}
    rep["multi_frame_static"] = mf_
    return rep, Cs


# ------------------------------------------------------------------------------------------- complementarity ---
def hist_auc(Hp, Hn):
    """AUC from score histograms (ties within a bin count half).  Hp, Hn (..., bins)."""
    cn = np.cumsum(Hn, -1) - Hn
    num = (Hp * (cn + 0.5 * Hn)).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / (Hp.sum(-1) * Hn.sum(-1))


def complementarity(D, pred, prior, ctx, model_errs, bins=2000):
    pairs, ts, si, S, pick, names, P, s, bt, uv = ctx
    W = D.wham(pairs, ts)
    sw = REL.static(W)
    out = {}
    for fam in BIN:
        y, m = bt[fam]
        wy = sw[fam] > 0
        wr = wy == y
        pp = pred[fam] > 0
        mr = pp == y
        pm = np.broadcast_to(prior[fam] > 0.5, y.shape)
        prr = pm == y
        ww = m & ~wr
        num_m = (mr & ww).sum(1).astype(float)
        num_p = (prr & ww).sum(1).astype(float)
        den = ww.sum(1).astype(float)
        rm, dm = boot_ratio(num_m, den, si, S, pick)
        rp, dp = boot_ratio(num_p, den, si, S, pick)
        pw = sig(pred[fam])
        p_w_model = np.where(wy, pw, 1 - pw)
        p_w_prior = np.where(wy, prior[fam], 1 - prior[fam])
        Hs = {}
        for nm, sc in (("model", 1 - p_w_model), ("prior", 1 - np.broadcast_to(p_w_prior, y.shape))):
            b = np.clip((sc * bins).astype(int), 0, bins - 1)
            Hp = np.zeros((S, bins))
            Hn = np.zeros((S, bins))
            for k in range(S):
                sel = (si == k)[:, None] & m
                np.add.at(Hp[k], b[sel & ~wr], 1)
                np.add.at(Hn[k], b[sel & wr], 1)
            Hs[nm] = (Hp, Hn)
        a_m = hist_auc(Hs["model"][0][pick].sum(1), Hs["model"][1][pick].sum(1))
        a_p = hist_auc(Hs["prior"][0][pick].sum(1), Hs["prior"][1][pick].sum(1))
        A_m = float(hist_auc(Hs["model"][0].sum(0), Hs["model"][1].sum(0)))
        A_p = float(hist_auc(Hs["prior"][0].sum(0), Hs["prior"][1].sum(0)))
        conf = np.maximum(pw, 1 - pw) >= CONF
        risk_num = (conf & ~mr & m & wr).sum(1).astype(float)
        risk_p, _ = boot_ratio(risk_num, (m & wr).sum(1).astype(float), si, S, pick)
        dis = conf & (pp != wy) & m
        fixes, breaks = int((dis & ~wr).sum()), int((dis & wr).sum())
        Cw = conf_counts(wy, y, m, si, S)
        labels = (Cw.sum(0)[:, 1] >= MIN_N) & (Cw.sum(0)[:, 3] >= MIN_N)
        n = m.sum()
        out[fam] = {
            "wham_ba": boot_ba(Cw, pick, labels)[0], "wham_acc": float(wr[m].mean()), "wham_wrong_instances": int(ww.sum()),
            "matrix_frac": {"wham_right_model_right": float((wr & mr & m).sum() / n), "wham_right_model_wrong": float((wr & ~mr & m).sum() / n),
                            "wham_wrong_model_right": float((~wr & mr & m).sum() / n), "wham_wrong_model_wrong": float((~wr & ~mr & m).sum() / n)},
            "p_correct_given_wham_wrong": rm, "prior_p_correct_given_wham_wrong": rp["value"],
            "model_minus_prior_given_wham_wrong": ci(dm - dp, rm["value"] - rp["value"]),
            "wham_error_auc": ci(a_m, A_m), "prior_wham_error_auc": A_p, "auc_model_minus_prior": ci(a_m - a_p, A_m - A_p),
            "confident_wrong_given_wham_right": risk_p, "confident_disagreements": {"fixes": fixes, "breaks": breaks, "net": fixes - breaks},
        }
        out[fam]["complementary"] = bool(out[fam]["model_minus_prior_given_wham_wrong"]["value"] >= 0.05 and out[fam]["model_minus_prior_given_wham_wrong"]["lo"] > 0)
        out[fam]["detects_wham_errors"] = bool(out[fam]["auc_model_minus_prior"]["value"] >= 0.05 and out[fam]["auc_model_minus_prior"]["lo"] > 0)
    for fam in ("dist", "bone_dir", "flex"):
        ew = reg_errors(fam, sw[fam], s, uv)
        em = model_errs[fam]
        out[fam] = {"wham_error": float(ew.mean()), "model_error": float(em.mean()), "model_better_frac": float((em < ew).mean()),
                    "error_correlation": float(np.corrcoef(ew, em)[0, 1])}
    return out


# ------------------------------------------------------------------------------------------ pose consistency ---
def signs(P):
    s = REL.static(P)
    bt = REL.binary_targets(s)
    return np.concatenate([bt[k][0] for k in BIN], -1), np.concatenate([bt[k][1] for k in BIN], -1)


def flip_choice(P):
    gy, gm = REL.binary_targets(REL.static(P))["depth"]
    best, cnt = None, None
    for r in (16, 17, 1, 2):
        Q = REL.depth_flip_limb(P, r)
        qy, qm = REL.binary_targets(REL.static(Q))["depth"]
        c = ((gy != qy) & (gm | qm)).sum(1)
        if best is None:
            best, cnt = Q.copy(), c
        else:
            take = c > cnt
            best[take] = Q[take]
            cnt = np.where(take, c, cnt)
    return best


def score(L, sg, msk):
    lp = np.where(sg, -np.logaddexp(0, -L), -np.logaddexp(0, L))
    return (lp * msk).sum(1) / np.maximum(msk.sum(1), 1)


def pose_consistency(D, pred, prior, ctx):
    pairs, ts, si, S, pick, names, P, s, bt, uv = ctx
    idx = {(p, int(t)): i for i, (p, t) in enumerate(zip(pairs, ts))}
    ra, rb = [], []
    for i, (p, t) in enumerate(zip(pairs, ts)):
        f = D.far(p, t)
        if f is not None and (p, f) in idx:
            ra.append(i)
            rb.append(idx[(p, f)])
    ra, rb = np.array(ra), np.array(rb)
    Pg, Pt2 = P[ra], P[rb]
    hyps = {"GT": Pg, "WHAM": D.wham(pairs[ra], ts[ra]), "obvious_error": Pg * np.array([1.0, -1.0, 1.0]), "other_pose": Pt2,
            "depth_flip": flip_choice(Pg)}
    sgm = {k: signs(v) for k, v in hyps.items()}
    gsg_b = signs(Pt2)
    L_model_a = np.concatenate([pred[k][ra] for k in BIN], -1)
    L_model_b = np.concatenate([pred[k][rb] for k in BIN], -1)
    L_prior = np.broadcast_to(np.concatenate([prior_logit(prior[k]) for k in BIN]), L_model_a.shape)
    lo = math.log(0.99 / 0.01)
    L_or_a = np.where(sgm["GT"][1], np.where(sgm["GT"][0], lo, -lo), 0.0)
    L_or_b = np.where(gsg_b[1], np.where(gsg_b[0], lo, -lo), 0.0)
    sa = si[ra]
    out = {"rows": int(len(ra)), "relations_scored": "depth/h/v/front (851 per frame)"}
    for nm, La, Lb in (("model", L_model_a, L_model_b), ("prior", L_prior, L_prior), ("oracle", L_or_a, L_or_b)):
        res = {}
        for alt in ("WHAM", "obvious_error", "other_pose", "depth_flip"):
            M = sgm["GT"][1] | sgm[alt][1]
            g, a = score(La, sgm["GT"][0], M), score(La, sgm[alt][0], M)
            win = np.where(g > a, 1.0, np.where(g == a, 0.5, 0.0))
            r, _ = boot_mean(win, sa, S, pick)
            res[f"GT_vs_{alt}"] = r
        M = sgm["GT"][1] | gsg_b[1]
        c1 = score(La, sgm["GT"][0], M) > score(La, gsg_b[0], M)
        c2 = score(Lb, gsg_b[0], M) > score(Lb, sgm["GT"][0], M)
        res["cross_source_both_correct"] = boot_mean((c1 & c2).astype(float), sa, S, pick)[0]
        res["cross_source_any_order"] = float(((c1 & ~c2) | (~c1 & c2)).mean())
        out[nm] = res
    m = out["model"]
    pr = out["prior"]
    out["criteria"] = {
        "other_pose": bool(m["GT_vs_other_pose"]["value"] >= 0.60 and m["GT_vs_other_pose"]["lo"] > 0.5 and m["GT_vs_other_pose"]["value"] > pr["GT_vs_other_pose"]["value"]),
        "depth_flip": bool(m["GT_vs_depth_flip"]["value"] >= 0.60 and m["GT_vs_depth_flip"]["lo"] > 0.5 and m["GT_vs_depth_flip"]["value"] > pr["GT_vs_depth_flip"]["value"]),
        "cross_source": bool(m["cross_source_both_correct"]["value"] >= 0.40 and m["cross_source_both_correct"]["lo"] > 0.25)}
    return out


# -------------------------------------------------------------------------------------------------- verdicts ---
def grounded_static(rep, iv):
    g = {}
    for fam in BIN + REG:
        g[fam] = bool(rep[fam]["above_prior"] and iv["same_actor_swap"][fam]["source_following"])
    return g


def paired_ba_diff(CsA, CsB, pick):
    (Ca, la, _), (Cb, lb, _) = CsA, CsB
    labels = la & lb
    ra, da = boot_ba(Ca, pick, labels)
    rb, db = boot_ba(Cb, pick, labels)
    return ci(da - db, ra["value"] - rb["value"])


def verdicts(R):
    ev = R["EVAL_FRESH"]
    models = [k for k in ("C_static", "D_static") if k in ev["static"]]
    v = {}
    g = {k: ev["static"][k]["grounded"] for k in models}

    def best(fams):
        return max(sum(g[k][f] for f in fams) for k in models)
    n1 = best(("uv", "h", "v"))
    v["H1"] = {"families_grounded": n1, "of": 3, "verdict": "SUPPORTED" if n1 == 3 else "PARTIALLY_SUPPORTED" if n1 >= 1 else "NOT_SUPPORTED"}
    dep = any(g[k]["depth"] for k in models)
    br = max(sum(g[k][f] for f in ("front", "bone_dir", "flex", "dist")) for k in models)
    clear = any(ev["static"][k]["report"]["depth"]["breakdowns"]["strata"]["clear_ge15cm"]["acc_minus_prior"]["lo"] > 0 for k in models)
    v["H2"] = {"depth_grounded": dep, "depth_clear_band_above_prior": clear, "body_relative_grounded": br,
               "verdict": "SUPPORTED" if dep and clear and br >= 2 else "PARTIALLY_SUPPORTED" if dep or br >= 1 else "NOT_SUPPORTED"}
    tm = ev["temporal"].get("C_temporal")
    if tm:
        n3 = sum(tm[f]["source_grounded_success"] for f in ("dchange", "flexchange", "motion"))
        v["H3"] = {"families_grounded": n3, "verdict": "SUPPORTED" if n3 >= 2 else "PARTIALLY_SUPPORTED" if n3 == 1 else "NOT_SUPPORTED"}
    vlm = ev["vlm_vs_vision"]
    nv = sum(d["passes"] for d in vlm.values())
    v["H4_vlm_value"] = {"families_passing": nv, "verdict": "SUPPORTED" if nv >= 2 else "NOT_SUPPORTED"}
    if "adaptation" in ev:
        na = sum(d["value"] >= 0.03 and d["lo"] > 0 for d in ev["adaptation"].values())
        v["H4_adaptation"] = {"families_passing": na, "verdict": "SUPPORTED" if na >= 2 else "NOT_SUPPORTED"}
    else:
        v["H4_adaptation"] = {"verdict": "INCONCLUSIVE", "reason": "Stage 2 not run"}
    comp = {k: ev["static"][k]["complementarity"] for k in models}
    c1 = any(comp[k][f]["complementary"] for k in models for f in BIN)
    c2 = any(comp[k][f]["detects_wham_errors"] for k in models for f in BIN)
    v["H5"] = {"complementary_any_family": c1, "detects_wham_errors_any_family": c2,
               "verdict": "SUPPORTED" if c1 and c2 else "PARTIALLY_SUPPORTED" if c1 or c2 else "NOT_SUPPORTED"}
    pc = {k: ev["static"][k]["pose_consistency"]["criteria"] for k in models}
    n6 = max(sum(pc[k].values()) for k in models)
    v["H6"] = {"criteria_met": n6, "of": 3, "verdict": "SUPPORTED" if n6 == 3 else "PARTIALLY_SUPPORTED" if n6 >= 1 else "NOT_SUPPORTED"}
    return v


# ------------------------------------------------------------------------------------------------- commands ---
def pred_path(d, key, role, kind):
    return Path(d) / f"pred__{key}__{role}__{kind}.npz"


def static_block(D, pdir, key, role, prior, rng, full):
    p = pred_path(pdir, key, role, "static")
    if not p.exists():
        return None
    pred = load_pred(p)
    rep, Cs, errs, ctx = static_report(D, pred, prior, rng, full)
    bl = Path(pdir) / f"pred__{key}__BLANK.npz"
    blank = load_pred(bl) if bl.exists() else None
    iv = interventions(D, pred, prior, blank, ctx, errs)
    out = {"report": rep, "interventions": iv, "grounded": grounded_static(rep, iv)}
    if full:
        out["complementarity"] = complementarity(D, pred, prior, ctx, errs)
        out["pose_consistency"] = pose_consistency(D, pred, prior, ctx)
    return out, Cs, pred, ctx


def cmd_gate(a):
    D = Data(a.samples, a.uv, {"TRAIN_ADAPT", "VAL_SELECT"})
    prior = make_prior(D)
    rng = np.random.default_rng(SEED)
    res = {}
    for key in ("B_static", "C_static"):
        b, _, _, _ = static_block(D, a.pred, key, "VAL_SELECT", prior, rng, False)
        res[key] = {"grounded": b["grounded"], "depth_ba": b["report"]["depth"]["ba"]["value"]}
    g = res["C_static"]["grounded"]
    lacks = (not g["depth"]) or sum(not g[f] for f in ("front", "bone_dir", "flex", "dist")) >= 2
    signal = max(res["B_static"]["depth_ba"], res["C_static"]["depth_ba"]) >= 0.52
    used = sum(json.loads(l)["seconds"] for l in Path(a.jobs).read_text().splitlines() if l.strip())
    remaining = 7200 - used
    sel = json.loads((Path(a.pred) / "readout.json").read_text())["C_static_selected"]
    L = int(sel.split("_L")[1])
    step_s = {36: 1.76, 24: 1.22, 12: 0.68}[L]
    dec = {"VAL_SELECT": res, "frozen_C_lacks_grounding": lacks, "learning_signal": signal, "gpu_used_s": used, "remaining_s": remaining,
           "run_stage2": bool(lacks and signal and remaining >= 2200), "layer": L, "steps": int(min(1000, math.floor(1500 / step_s)))}
    Path(a.out).write_text(json.dumps(dec, indent=1) + "\n")
    print(json.dumps(dec, indent=1))


def cmd_analyze(a):
    D = Data(a.samples, a.uv, {"TRAIN_ADAPT", "VAL_SELECT", "EVAL_FRESH", "HIST_DEV"})
    prior = make_prior(D)
    R = {"integrity": integrity(D, a)}
    pdirs = [a.pred] + ([a.lora] if a.lora else [])
    for role in ("EVAL_FRESH", "VAL_SELECT", "HIST_DEV"):
        rng = np.random.default_rng(SEED)
        full = role == "EVAL_FRESH"
        blk = {"static": {}, "temporal": {}}
        Cs_all = {}
        singles = {}
        for key in ("B_static", "C_static", "D_static"):
            for pd in pdirs:
                r = static_block(D, pd, key, role, prior, rng, full or role == "HIST_DEV")
                if r is not None:
                    blk["static"][key], Cs_all[key], singles[key], _ = r
        for key in ("B_temporal", "C_temporal"):
            ps = {k: pred_path(a.pred, key, role, k) for k in ("tfwd", "trev", "tdup")}
            if ps["tfwd"].exists() and ps["trev"].exists():
                single = singles[key.replace("temporal", "static")]
                blk["temporal"][key], Cs_all[key] = temporal_report(D, {k: load_pred(p) for k, p in ps.items() if p.exists()}, prior, single, rng)
        if "B_static" in Cs_all and "C_static" in Cs_all:
            S = len(blk["static"]["C_static"]["report"]["sequences"])
            pick = boot_pick(S, np.random.default_rng(SEED))
            vv = {f: {"C": paired_ba_diff(Cs_all["C_static"][f], Cs_all["B_static"][f], pick)} for f in ("depth", "front")}
            if "D_static" in Cs_all:
                for f in ("depth", "front"):
                    vv[f]["D"] = paired_ba_diff(Cs_all["D_static"][f], Cs_all["B_static"][f], pick)
                blk["adaptation"] = {f: paired_ba_diff(Cs_all["D_static"][f], Cs_all["C_static"][f], pick) for f in BIN}
            if "B_temporal" in Cs_all and "C_temporal" in Cs_all:
                for f in TBIN:
                    vv[f] = {"C": paired_ba_diff(Cs_all["C_temporal"][f], Cs_all["B_temporal"][f], pick)}
            for f, dd in vv.items():
                dd["passes"] = any(x["value"] >= 0.03 and x["lo"] > 0 for x in dd.values() if isinstance(x, dict))
            blk["vlm_vs_vision"] = vv
        R[role] = blk
    R["prior_summary"] = {k: {"mean_rate": float(np.mean(prior[k]))} for k in BIN + TBIN}
    R["verdicts"] = verdicts(R)
    Path(a.out).write_text(json.dumps(R, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
    print(json.dumps(R["verdicts"], indent=1))


def integrity(D, a):
    roles = {}
    for x in D.plan:
        roles.setdefault(x["role"], set()).add(x["sequence"])
    inter = {f"{r1}&{r2}": sorted(roles[r1] & roles[r2]) for i, r1 in enumerate(sorted(roles)) for r2 in sorted(roles)[i + 1:]}
    out = {"sequences": {r: sorted(v) for r, v in roles.items()}, "sequence_overlap": inter,
           "no_overlap": all(len(v) == 0 for v in inter.values()),
           "eval_fresh_declared": sorted(roles.get("EVAL_FRESH", [])) == ["downtown_car_00", "downtown_walkUphill_00", "downtown_warmWelcome_00", "flat_guitar_01"]}
    cov = {}
    for p in sorted(Path(a.pred).glob("pred__*__*__*.npz")):
        _, key, role, kind = p.stem.split("__")
        z = np.load(p)
        plan = [x for x in D.plan if x["role"] == role]
        exp = sum(len(x["static"] if kind == "static" else x["temporal"]) for x in plan)
        okpairs = set(z["pair"].tolist()) <= {x["pair"] for x in plan}
        cov[p.stem] = {"rows": int(len(z["t"])), "expected": int(exp), "pairs_within_role": bool(okpairs)}
    out["prediction_coverage"] = cov
    out["coverage_ok"] = all(v["rows"] == v["expected"] and v["pairs_within_role"] for v in cov.values())
    if a.cache:
        keys = set()
        for p in sorted(Path(a.cache).glob("*.npz"))[:400]:
            keys |= set(np.load(p).files)
        out["cache_array_keys"] = sorted(keys)
        out["cache_source_only"] = keys <= {"t", "hid", "vis"}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gate", "analyze"):
        p = sp.add_parser(name)
        p.add_argument("--samples", required=True)
        p.add_argument("--uv", required=True)
        p.add_argument("--pred", required=True)
        p.add_argument("--out", required=True)
        if name == "gate":
            p.add_argument("--jobs", required=True)
        else:
            p.add_argument("--lora")
            p.add_argument("--cache")
    a = ap.parse_args()
    {"gate": cmd_gate, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
