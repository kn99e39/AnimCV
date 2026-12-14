"""W148 Phase 6: frozen-feature diagnostic probes (ridge), fitted on the PROBE split only, evaluated on NEW / HDHP / DEV.

Diagnostic readouts, not a Motion Understanding architecture.  Frozen in w148_declaration.json: feature locations, ridge
family, PCA-256 (fit on PROBE only), lambda grid with 5-fold sequence-grouped CV on PROBE, targets and controls.  A
successful probe establishes recoverability under this contract only; it does not show that the VLM uses the information.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import w148_contract as C

LAMBDAS = (1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3, 1e4)
NPCA = 256
SEED = 148
POPS = ("NEW", "HDHP", "DEV")


class PCA:
    """PCA fitted by eigendecomposition of the covariance of <= max_rows PROBE rows; chunked float32 projection."""

    def __init__(self, X, k=NPCA, seed=SEED, max_rows=30000):
        rng = np.random.default_rng(seed)
        S = X if len(X) <= max_rows else X[np.sort(rng.choice(len(X), max_rows, replace=False))]
        S = np.asarray(S, np.float64)
        self.mu = S.mean(0)
        Sc = S - self.mu
        w, V = np.linalg.eigh(Sc.T @ Sc)
        order = np.argsort(w)[::-1][:min(k, len(S) - 1)]
        self.W = V[:, order].astype(np.float32)
        self.mu = self.mu.astype(np.float32)
        self.sd = ((Sc.astype(np.float32) @ self.W).std(0) + 1e-6).astype(np.float32)

    def __call__(self, X):
        out = []
        for i in range(0, len(X), 20000):
            out.append(((np.asarray(X[i:i + 20000], np.float32) - self.mu) @ self.W) / self.sd)
        return np.concatenate(out).astype(np.float64)


def ridge_fit(X, Y, lam):
    xm, ym = X.mean(0), Y.mean(0)
    Xc, Yc = X - xm, Y - ym
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ Yc)
    return W, ym - xm @ W


def ridge_cv(X, Y, groups, score, rows_of=None):
    """Pick lambda by 5-fold grouped CV (groups = sequences).  ``rows_of(idx)`` maps frame indices to row indices when
    rows are tokens.  ``score(pred, idx)`` higher is better."""
    ug = sorted(set(groups))
    rng = np.random.default_rng(SEED)
    fold_of = {g: int(f) for g, f in zip([ug[i] for i in rng.permutation(len(ug))], np.arange(len(ug)) % 5)}
    frames = np.arange(len(groups))
    best, best_s = None, -np.inf
    for lam in LAMBDAS:
        s = []
        for f in range(5):
            tr = frames[[fold_of[g] != f for g in groups]]
            te = frames[[fold_of[g] == f for g in groups]]
            rtr = rows_of(tr) if rows_of else tr
            rte = rows_of(te) if rows_of else te
            W, b = ridge_fit(X[rtr], Y[rtr], lam)
            s.append(score(X[rte] @ W + b, te))
        m = float(np.nanmean(s))
        if m > best_s:
            best, best_s = lam, m
    W, b = ridge_fit(X, Y, best)
    return W, b, best, best_s


# ------------------------------------------------------------------ targets ------------------------------------------
def heat_targets(refs, tids):
    Y = np.zeros((len(tids), 256, 17))
    gx, gy = np.meshgrid(np.arange(16) + 0.5, np.arange(16) + 0.5)
    for n, t in enumerate(tids):
        R = refs[t]
        uv = np.asarray(R["uv1000"]) / 62.5
        for k in range(17):
            if R["in_crop"][k]:
                Y[n, :, k] = np.exp(-((gx - uv[k, 0]) ** 2 + (gy - uv[k, 1]) ** 2) / 2.0).ravel()
    return Y.reshape(-1, 17)


def loc_eval(scores, refs, tids):
    """scores (n*256, 17) -> per-frame predicted joint centres (0-1000) and PCK / swap."""
    S = scores.reshape(len(tids), 256, 17)
    k = S.argmax(1)
    pred = np.stack([(k % 16 + 0.5) * 62.5, (k // 16 + 0.5) * 62.5], -1)       # (n, 17, 2)
    return pred


def pck_rows(pred, refs, tids):
    rows = []
    for n, t in enumerate(tids):
        R = refs[t]
        uv, ok, ext = np.asarray(R["uv1000"]), np.asarray(R["in_crop"]), R["extent1000"]
        for k in range(17):
            if ok[k] and np.isfinite(ext) and ext > 0:
                rows.append({"tid": t, "seq": R["sequence"], "joint": k, "err": float(np.linalg.norm(pred[n, k] - uv[k]) / ext)})
    return rows


def pck_summary(rows):
    if not rows:
        return None
    out = {f"pck@{a:.2f}": float(np.mean([r["err"] < a for r in rows])) for a in C.TOL["pck"]}
    out["n_joints"] = len(rows)
    out["by_region"] = {reg: float(np.mean([r["err"] < 0.10 for r in rows if C.REGION[r["joint"]] == reg]))
                        for reg in C.REGIONS if any(C.REGION[r["joint"]] == reg for r in rows)}
    out["by_joint"] = {C.NAMES[k]: float(np.mean([r["err"] < 0.10 for r in rows if r["joint"] == k]))
                       for k in range(17) if any(r["joint"] == k for r in rows)}
    return out


def swap_rate(pred, refs, tids):
    sw = tot = 0
    for n, t in enumerate(tids):
        R = refs[t]
        uv, ok, ext = np.asarray(R["uv1000"]), np.asarray(R["in_crop"]), R["extent1000"]
        for k in sorted(C.LEFT):
            s = C.SWAP[k]
            for a, b in ((k, s), (s, k)):
                if ok[a] and ok[b] and np.linalg.norm(uv[a] - uv[b]) >= C.TOL["lr_swap_min_sep"] * ext:
                    tot += 1
                    if np.linalg.norm(pred[n, a] - uv[b]) + C.TOL["lr_swap_margin"] * ext < np.linalg.norm(pred[n, a] - uv[a]):
                        sw += 1
    return {"swap_rate": sw / tot if tot else None, "n": tot}


REL_AXES = ("H", "V", "Z")
POS = {"H": "L", "V": "U", "Z": "N"}


def rel_targets(refs, tids, axis):
    Y = np.full((len(tids), len(C.PAIRS)), np.nan)
    for n, t in enumerate(tids):
        for p, (a, b) in enumerate(C.PAIRS):
            r = refs[t]["rel"].get(f"{a}-{b}")
            if isinstance(r, dict) and r[axis] is not None:
                Y[n, p] = 1.0 if r[axis] == POS[axis] else -1.0
    return Y


def facing_theta(R):
    Rp = R["Rp"]
    if Rp is None:
        return None
    up = R["up"] if R["up"] is not None else [0.0, 0.0, 1.0]
    return C.facing_angle(np.asarray(Rp), np.asarray(up))


def bal_acc(y, p):
    m = np.isfinite(y)
    if m.sum() == 0:
        return None
    y, p = y[m], p[m]
    rec = [np.mean(np.sign(p[y == c]) == c) for c in (-1.0, 1.0) if (y == c).any()]
    return float(np.mean(rec))


def global_probes(Xtr, Xev, refs, tr, ev, groups):
    """Pair-relation signs, facing sector and root-relative depth from one pooled feature."""
    pca = PCA(Xtr)
    Ztr, Zev = pca(Xtr), {p: pca(x) for p, x in Xev.items()}
    out = {}
    for axis in REL_AXES:
        Ytr = rel_targets(refs, tr, axis)
        preds = {p: np.full((len(ev[p]), len(C.PAIRS)), np.nan) for p in ev}
        lam_used = []
        for j in range(len(C.PAIRS)):
            m = np.isfinite(Ytr[:, j])
            ys = Ytr[m, j]
            if m.sum() < 10 or len(set(ys)) < 2:
                maj = 1.0 if (ys >= 0).mean() >= 0.5 else -1.0 if len(ys) else 1.0
                for p in ev:
                    preds[p][:, j] = maj
                continue
            g = [groups[i] for i in np.flatnonzero(m)]
            W, b, lam, _ = ridge_cv(Ztr[m], ys[:, None], g, lambda pr, idx, ys=ys: bal_acc(ys[idx], pr[:, 0]) or 0.0)
            lam_used.append(lam)
            for p in ev:
                preds[p][:, j] = (Zev[p] @ W + b)[:, 0]
        res = {}
        for p in ev:
            Yev = rel_targets(refs, ev[p], axis)
            cat = {}
            for c in C.CATEGORIES:
                idx = [k for k, (a, b) in enumerate(C.PAIRS) if C.pair_category(a, b) == c]
                cat[c] = bal_acc(Yev[:, idx].ravel(), preds[p][:, idx].ravel())
            res[p] = {"balanced_accuracy": bal_acc(Yev.ravel(), preds[p].ravel()), "by_category": cat,
                      "n": int(np.isfinite(Yev).sum())}
        out[f"rel_{axis}"] = {"eval": res, "lambda_median": float(np.median(lam_used)) if lam_used else None}
    # facing
    th = np.array([facing_theta(refs[t]) if facing_theta(refs[t]) is not None else np.nan for t in tr])
    m = np.isfinite(th)
    Y = np.stack([np.sin(np.radians(th[m])), np.cos(np.radians(th[m]))], 1)
    g = [groups[i] for i in np.flatnonzero(m)]

    def sect_score(pr, idx, th=th[m]):
        a = np.degrees(np.arctan2(pr[:, 0], pr[:, 1]))
        return float(np.mean([C.facing_sector(x) == C.facing_sector(y) for x, y in zip(a, th[idx]) if C.facing_sector(y)]))
    W, b, lam, _ = ridge_cv(Ztr[m], Y, g, sect_score)
    fres = {}
    for p in ev:
        pr = Zev[p] @ W + b
        a = np.degrees(np.arctan2(pr[:, 0], pr[:, 1]))
        ok = [(C.facing_sector(x), refs[t]["ori"]["hips_facing"]) for x, t in zip(a, ev[p])]
        ok = [(x, y) for x, y in ok if y not in (None, "UNAVAILABLE")]
        fres[p] = {"sector_accuracy": float(np.mean([x == y for x, y in ok])) if ok else None, "n": len(ok)}
    out["facing"] = {"eval": fres, "lambda": lam}
    # root-relative depth
    D = np.array([np.asarray(refs[t]["j_cam"])[:, 1] - np.asarray(refs[t]["j_cam"])[0, 1] for t in tr])
    W, b, lam, _ = ridge_cv(Ztr, D, groups, lambda pr, idx: -float(np.mean(np.abs(pr - D[idx]))))
    dres = {}
    for p in ev:
        De = np.array([np.asarray(refs[t]["j_cam"])[:, 1] - np.asarray(refs[t]["j_cam"])[0, 1] for t in ev[p]])
        pr = Zev[p] @ W + b
        m = np.isfinite(De)
        dres[p] = {"mae_mm": float(1000 * np.mean(np.abs(pr - De)[m]))}
    out["root_relative_depth"] = {"eval": dres, "lambda": lam}
    return out


def majority_controls(refs, tr, ev):
    out = {}
    for axis in REL_AXES:
        Ytr = rel_targets(refs, tr, axis)
        maj = np.where(np.nanmean(Ytr, 0) >= 0, 1.0, -1.0)
        out[f"rel_{axis}"] = {p: bal_acc(rel_targets(refs, ev[p], axis).ravel(), np.tile(maj, (len(ev[p]), 1)).ravel()) for p in ev}
    c = defaultdict(int)
    for t in tr:
        f = refs[t]["ori"]["hips_facing"]
        if f:
            c[f] += 1
    m = max(c, key=c.get)
    out["facing_majority"] = {p: float(np.mean([refs[t]["ori"]["hips_facing"] == m for t in ev[p]
                                                if refs[t]["ori"]["hips_facing"] not in (None, "UNAVAILABLE")])) for p in ev}
    D = np.array([np.asarray(refs[t]["j_cam"])[:, 1] - np.asarray(refs[t]["j_cam"])[0, 1] for t in tr])
    mu = np.nanmean(D, 0)
    out["depth_mean_mae_mm"] = {p: float(1000 * np.nanmean(np.abs(np.array([np.asarray(refs[t]["j_cam"])[:, 1] - np.asarray(refs[t]["j_cam"])[0, 1] for t in ev[p]]) - mu))) for p in ev}
    mean_uv = np.nanmean(np.array([[u if ok else [np.nan, np.nan] for u, ok in zip(refs[t]["uv1000"], refs[t]["in_crop"])] for t in tr]), 0)
    out["position_only_localization"] = {p: pck_summary(pck_rows(np.tile(mean_uv, (len(ev[p]), 1, 1)), refs, ev[p])) for p in ev}
    return out


def pixel_features(root, images, size=24):
    from PIL import Image
    return np.stack([np.asarray(Image.open(root / n).convert("RGB").resize((size, size), Image.BILINEAR), np.float32).ravel() / 255.0 for n in images])


def token_pixels(root, images):
    from PIL import Image
    out = []
    for n in images:
        a = np.asarray(Image.open(root / n).convert("RGB"), np.float32) / 255.0
        a = a.reshape(16, 32, 16, 32, 3).transpose(0, 2, 1, 3, 4).reshape(256, -1)
        out.append(a)
    return np.stack(out)


def random_relu(X, d=4096, seed=SEED):
    R = np.random.default_rng(seed).standard_normal((X.shape[-1], d)).astype(np.float32) / np.sqrt(X.shape[-1])
    return np.maximum(X.astype(np.float32) @ R, 0.0)


def localization_probe(Ftr, Fev, refs, tr, ev, groups):
    """Ftr (n,256,D), Fev {pop: (m,256,D)} -> per-token heatmap ridge."""
    n, T, Dm = Ftr.shape
    pca = PCA(Ftr.reshape(-1, Dm))
    Xtr = pca(Ftr.reshape(-1, Dm))
    Ytr = heat_targets(refs, tr)

    def rows_of(idx):
        return (np.asarray(idx)[:, None] * 256 + np.arange(256)[None]).ravel()

    def score(pr, idx):
        tt = [tr[i] for i in idx]
        return pck_summary(pck_rows(loc_eval(pr, refs, tt), refs, tt))["pck@0.10"]
    W, b, lam, cv = ridge_cv(Xtr, Ytr, groups, score, rows_of=rows_of)
    res = {}
    for p, F in Fev.items():
        pred = loc_eval(pca(F.reshape(-1, Dm)) @ W + b, refs, ev[p])
        res[p] = {**pck_summary(pck_rows(pred, refs, ev[p])), **swap_rate(pred, refs, ev[p])}
    return {"eval": res, "lambda": lam, "cv_pck@0.10": cv}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--feat", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    refs = json.loads((args.dataset / "references.json").read_text())
    meta = json.loads((args.feat / "meta.json").read_text())["rows"]
    tids = [m["tid"] for m in meta]
    pos = {t: i for i, t in enumerate(tids)}
    tr = [t for t in tids if refs[t]["pop"] == "PROBE"]
    ev = {p: [t for t in tids if refs[t]["pop"] == p] for p in POPS}
    groups = [refs[t]["sequence"] for t in tr]
    itr = [pos[t] for t in tr]
    iev = {p: [pos[t] for t in ev[p]] for p in POPS}
    root = args.dataset / "images"
    out = {"train_frames": len(tr), "train_sequences": len(set(groups)), "eval_frames": {p: len(ev[p]) for p in POPS}}
    out["controls"] = majority_controls(refs, tr, ev)
    # pooled / last-token features
    glob = {}
    for name in ("pool_L0in", "pool_L12", "pool_L24", "pool_L35", "last_L12", "last_L24", "last_L35"):
        X = np.load(args.feat / f"{name}.npy")
        glob[name] = global_probes(X[itr], {p: X[iev[p]] for p in POPS}, refs, tr, ev, groups)
        print(name, json.dumps({k: v["eval"]["NEW"] for k, v in glob[name].items()})[:400], flush=True)
    img = {t: refs[t]["image_A"] for t in tids}
    P = pixel_features(root, [img[t] for t in tids])
    glob["pixel_24x24"] = global_probes(P[itr], {p: P[iev[p]] for p in POPS}, refs, tr, ev, groups)
    RP = random_relu(P)
    glob["random_relu_pixels"] = global_probes(RP[itr], {p: RP[iev[p]] for p in POPS}, refs, tr, ev, groups)
    out["global"] = glob
    # token-level localization
    loc = {}
    for name in ("T24", "V0"):
        F = np.load(args.feat / f"{name}.npy", mmap_mode="r")
        loc[name] = localization_probe(np.asarray(F[itr]), {p: np.asarray(F[iev[p]]) for p in POPS}, refs, tr, ev, groups)
        print(name, json.dumps(loc[name]["eval"]["NEW"])[:300], flush=True)
    TP = token_pixels(root, [img[t] for t in tids])
    loc["token_pixels"] = localization_probe(TP[itr], {p: TP[iev[p]] for p in POPS}, refs, tr, ev, groups)
    TR = random_relu(TP.reshape(-1, TP.shape[-1]), d=1024).reshape(TP.shape[0], 256, 1024)
    loc["random_relu_token_pixels"] = localization_probe(TR[itr], {p: TR[iev[p]] for p in POPS}, refs, tr, ev, groups)
    out["localization"] = loc
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "probe_results.json").write_text(json.dumps(out, indent=1))
    print("done")


if __name__ == "__main__":
    main()
