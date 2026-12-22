"""W156 Stage-1 analysis (vislab70 CPU, WHAM env): F2 orientation capability against the frozen Stage-1 declaration.

  analyze --train /ssd/nd/animcv-w156/train --native /ssd/nd/animcv-w156/native --out analysis.json

Per condition (PRIOR, NB, ND, O_A, O_B24, O_C24, O_A512p, O_B24_512, ORACLE): VAL recoverability, TEST extraction (upper /
lower bin, front/back, within-45, |yaw error|, pitch / twist BA), counterfactuals (same person different facing, source swap,
blank, mirror), real-error detection on TEST torso units (precision / recall / FP / bins / frames / sequences / episodes),
synthetic errors (separate), resolution subsets, fencing lean attribution, declared verdicts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import w152_geometry as G  # noqa: E402
import w156_semantics as SEM  # noqa: E402

W = Path("/ssd/nd/animcv-w156")
PLAN = Path("/ssd/nd/animcv-w153/samples.json")
HEADS = ("O_A", "O_B24", "O_C24", "O_A512p", "O_B24_512")
STAGE2 = ("O_LoRA",)                                     # Stage 2 adapted head (present only if Stage 2 produced predictions)
TEST = ("EVAL_FRESH", "HIST_DEV")
CENTRE = np.arange(8) * 45.0


# ------------------------------------------------------------------------------------------------ data ---
class Frames:
    """One row per planned frame of VAL_SELECT / EVAL_FRESH / HIST_DEV with reference and WHAM orientation."""

    def __init__(self):
        xs = [x for x in json.loads(PLAN.read_text())["pairs"] if x["role"] in ("VAL_SELECT",) + TEST]
        cols = {k: [] for k in ("pair", "seq", "role", "t", "terr", "tvis", "side")}
        og, ow, self.Pw = {k: [] for k in ("yaw_upper", "yaw_lower", "pitch", "twist")}, {k: [] for k in ("yaw_upper", "yaw_lower", "pitch", "twist")}, []
        self.Pg = []
        for x in xs:
            z = np.load(Path(x["root"]) / f"{x['pair']}.npz")
            ts = np.array(x["static"], int)
            Pw = G.fk_rr(z["wham_local"][ts], z["wham_rest"][ts])
            Pg = G.fk_rr(z["ref_local"][ts], z["ref_rest"][ts])
            a, b = SEM.orientation(Pg), SEM.orientation(Pw)
            for k in og:
                og[k].append(a[k])
                ow[k].append(b[k])
            self.Pw.append(Pw)
            self.Pg.append(Pg)
            cols["terr"].append(SEM.torso_error(Pw, Pg))
            cols["tvis"].append(SEM.torso_visible(z["kp2d"][ts].astype(float), z["crop_inside"][ts]))
            sp = W / "crops512" / f"{x['pair']}.npz"
            cols["side"].append(np.load(sp)["side"] if sp.exists() else 200.0 * z["bbox"][ts, 2])
            n = len(ts)
            cols["pair"] += [x["pair"]] * n
            cols["seq"] += [x["sequence"]] * n
            cols["role"] += [x["role"]] * n
            cols["t"].append(ts)
        for k in ("pair", "seq", "role"):
            setattr(self, k, np.array(cols[k]))
        for k in ("t", "terr", "tvis", "side"):
            setattr(self, k, np.concatenate(cols[k]))
        self.gt = {k: np.concatenate(v) for k, v in og.items()}
        self.wh = {k: np.concatenate(v) for k, v in ow.items()}
        self.Pw = np.concatenate(self.Pw)
        self.Pg = np.concatenate(self.Pg)
        self.st = SEM.status(self.terr)
        self.key = {(p, int(t)): i for i, (p, t) in enumerate(zip(self.pair, self.t))}
        self.n = len(self.t)


def align(F, z):
    """Prediction npz -> per-frame arrays aligned to F (nan / -1 where missing)."""
    out = {k: np.full(F.n, np.nan) for k in ("yaw_upper", "yaw_lower", "pitch", "twist")}
    has = np.zeros(F.n, bool)
    for i, (p, t) in enumerate(zip(z["pair"], z["t"])):
        j = F.key.get((str(p), int(t)))
        if j is not None:
            has[j] = True
            for k in out:
                out[k][j] = z[k][i]
    out["has"] = has
    return out


def native_pred(F, scores, items):
    out = {k: np.full(F.n, np.nan) for k in ("yaw_upper", "yaw_lower", "pitch", "twist")}
    has = np.zeros(F.n, bool)
    it = {x["id"]: x for x in items}
    for s in scores:
        x = it[s["id"]]
        j = F.key.get((x["pair"], int(x["frames"][0])))
        if j is None:
            continue
        b = x["order"][int(np.argmax(s["lp"]))]
        out["yaw_upper"][j] = SEM.wrap(CENTRE[b])
        has[j] = True
    out["has"] = has
    out["upper_only"] = True
    return out


def prior_pred(F, labels):
    b = labels["F2"]
    yaw = lambda k: SEM.wrap(CENTRE[k])
    return {"yaw_upper": np.full(F.n, yaw(b[0])), "yaw_lower": np.full(F.n, yaw(b[1])),
            "pitch": np.full(F.n, 30.0 * b[2]), "twist": np.full(F.n, 30.0 * b[3]), "has": np.ones(F.n, bool)}


# --------------------------------------------------------------------------------------------- metrics ---
def cls3(v, band):
    return SEM.sign3(v, band)


def per_frame(F, P):
    """Correctness indicators per frame (nan where the condition has no prediction)."""
    h = P["has"]
    r = {}
    for k in ("yaw_upper", "yaw_lower"):
        e = np.abs(SEM.wrap(P[k] - F.gt[k]))
        ok = SEM.yaw_bin(np.nan_to_num(P[k])) == SEM.yaw_bin(F.gt[k])
        r[f"{k}_bin"] = np.where(h & np.isfinite(P[k]), ok, np.nan)
        r[f"{k}_w45"] = np.where(h & np.isfinite(P[k]), e < 45, np.nan)
        r[f"{k}_err"] = np.where(h & np.isfinite(P[k]), e, np.nan)
    fb_p = np.abs(np.nan_to_num(P["yaw_upper"])) >= 90
    fb_g = np.abs(F.gt["yaw_upper"]) >= 90
    r["front_back"] = np.where(h & np.isfinite(P["yaw_upper"]), fb_p == fb_g, np.nan)
    return r


def ba3(pred, gt, m):
    accs = []
    for c in (-1, 0, 1):
        s = m & (gt == c)
        if s.sum():
            accs.append((pred[s] == c).mean())
    return float(np.mean(accs)) if accs else None


class Boot:
    def __init__(self, seqs, n=2000, seed=156):
        self.u = np.unique(seqs)
        rng = np.random.default_rng(seed)
        self.W = np.stack([np.bincount(rng.integers(len(self.u), size=len(self.u)), minlength=len(self.u)) for _ in range(n)]).astype(float)
        self.ix = {s: i for i, s in enumerate(self.u)}

    def sums(self, seqs, v, m):
        S = np.zeros((len(self.u), 2))
        for s, x, ok in zip(seqs, v, m):
            if ok and s in self.ix:
                S[self.ix[s]] += (x, 1)
        return S

    def rate(self, seqs, v, m):
        S = self.sums(seqs, v, m)
        full = S[:, 0].sum() / max(S[:, 1].sum(), 1)
        bs = (self.W @ S[:, 0]) / np.maximum(self.W @ S[:, 1], 1)
        return ci(full, bs)

    def diff(self, seqs, v1, v2, m):
        S1, S2 = self.sums(seqs, v1, m), self.sums(seqs, v2, m)
        full = S1[:, 0].sum() / max(S1[:, 1].sum(), 1) - S2[:, 0].sum() / max(S2[:, 1].sum(), 1)
        bs = (self.W @ S1[:, 0]) / np.maximum(self.W @ S1[:, 1], 1) - (self.W @ S2[:, 0]) / np.maximum(self.W @ S2[:, 1], 1)
        return ci(full, bs)


def ci(v, bs):
    return {"value": float(v), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}


def extraction(F, P, m):
    r = per_frame(F, P)
    out = {"frames": int((m & P["has"]).sum())}
    for k in ("yaw_upper_bin", "yaw_upper_w45", "front_back", "yaw_lower_bin"):
        v = r[k][m]
        out[k] = float(np.nanmean(v)) if np.isfinite(v).any() else None
    e = r["yaw_upper_err"][m]
    out["yaw_upper_median_err"] = float(np.nanmedian(e)) if np.isfinite(e).any() else None
    if not P.get("upper_only"):
        hm = m & P["has"]
        out["pitch_ba"] = ba3(cls3(P["pitch"], SEM.BAND["pitch_deg"]), cls3(F.gt["pitch"], SEM.BAND["pitch_deg"]), hm)
        out["twist_ba"] = ba3(cls3(P["twist"], SEM.BAND["twist_deg"]), cls3(F.gt["twist"], SEM.BAND["twist_deg"]), hm)
    return out


def flags(F, P, wh=None, m_yaw=45.0):
    """F2 rule with the condition's orientation in place of the reference; wh = WHAM orientation (default the real one)."""
    wh = F.wh if wh is None else wh
    f = np.zeros(F.n, bool)
    keys = ("yaw_upper",) if P.get("upper_only") else ("yaw_upper", "yaw_lower")
    for k in keys:
        p = np.nan_to_num(P[k])
        f |= (SEM.yaw_bin(p) != SEM.yaw_bin(wh[k])) & (np.abs(SEM.wrap(p - wh[k])) >= m_yaw)
    if not P.get("upper_only"):
        f |= (cls3(P["pitch"], SEM.BAND["pitch_deg"]) * cls3(wh["pitch"], SEM.BAND["pitch_deg"])) < 0
        f |= (cls3(P["twist"], SEM.BAND["twist_deg"]) * cls3(wh["twist"], SEM.BAND["twist_deg"])) < 0
    return f & P["has"]


def episodes(F, m):
    e = np.where(m & (F.st == 1))[0]
    n, last = 0, None
    for i in e:
        if last is None or F.pair[i] != F.pair[last] or F.t[i] - F.t[last] > 5:
            n += 1
        last = i
    return n


def detection(F, P, m, m_yaw=45.0):
    fl = flags(F, P, m_yaw=m_yaw)
    mm = m & P["has"]
    d = SEM.detection(fl[mm], F.st[mm])
    bins = {}
    for lo, hi in ((0, 15), (15, 30), (30, 45), (45, 90), (90, 181)):
        s = mm & (F.terr >= lo) & (F.terr < hi)
        bins[f"{lo}-{hi}"] = {"units": int(s.sum()), "flag_rate": float(fl[s].mean()) if s.sum() else None}
    d["error_bins"] = bins
    d["per_sequence"] = {s: {"frames": int((mm & (F.seq == s)).sum()), "flag_rate": float(fl[mm & (F.seq == s)].mean()) if (mm & (F.seq == s)).sum() else None,
                             "erroneous": int((mm & (F.seq == s) & (F.st == 1)).sum())} for s in np.unique(F.seq[mm])}
    return d, fl


def rotate_about_up(P, deg):
    R = SEM.body_frame(P)                                   # (..., 3, 3) columns x, y, z
    a = np.deg2rad(deg)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    M = np.einsum("nij,jk,nlk->nil", R, Ry, R)              # R Ry R^T
    return np.einsum("nij,nkj->nki", M, P)


def synthetic(F, P, m, deg, m_yaw=45.0):
    """Real WHAM poses rotated about their own body up axis by deg on frames with normal torso units."""
    mm = m & P["has"] & (F.st == 0)
    Pr = rotate_about_up(F.Pw, deg)
    wh = SEM.orientation(Pr)
    fl = flags(F, P, wh=wh, m_yaw=m_yaw)
    return {"frames": int(mm.sum()), "catch_rate": float(fl[mm].mean()) if mm.sum() else None}


def pairs_cf(F, m, min_deg, rng, max_per_pair=4000):
    """(t, u) index pairs inside one pair window with |reference upper-yaw difference| >= min_deg (or < 20 if min_deg < 0)."""
    out = []
    for p in np.unique(F.pair[m]):
        ix = np.where(m & (F.pair == p))[0]
        if len(ix) < 2:
            continue
        a, b = np.meshgrid(ix, ix, indexing="ij")
        a, b = a.ravel(), b.ravel()
        k = a != b
        a, b = a[k], b[k]
        d = np.abs(SEM.wrap(F.gt["yaw_upper"][a] - F.gt["yaw_upper"][b]))
        s = (d >= min_deg) if min_deg >= 0 else (d < 20)
        a, b = a[s], b[s]
        if len(a) > max_per_pair:
            sel = rng.choice(len(a), max_per_pair, replace=False)
            a, b = a[sel], b[sel]
        out.append(np.stack([a, b], 1))
    return np.concatenate(out) if out else np.zeros((0, 2), int)


def counterfactuals(F, P, m, PB):
    rng = np.random.default_rng(156)
    h = P["has"]
    mm = m & h
    res = {}
    big = pairs_cf(F, mm, 90, rng)
    if len(big):
        pu = P["yaw_upper"]
        ch = np.abs(SEM.wrap(pu[big[:, 0]] - pu[big[:, 1]])) >= 45
        okt = np.abs(SEM.wrap(pu[big[:, 0]] - F.gt["yaw_upper"][big[:, 0]])) < 45
        oku = np.abs(SEM.wrap(pu[big[:, 1]] - F.gt["yaw_upper"][big[:, 1]])) < 45
        res["same_person_diff_facing"] = {"pairs": int(len(big)), "changed": float(ch.mean()), "both_within45": float((okt & oku).mean())}
    # source swap: WHAM of t judged with the image of u
    small = pairs_cf(F, mm, -1, rng)
    sw = {}
    for name, pr in (("diff_facing", big), ("same_facing", small)):
        if not len(pr):
            continue
        t, u = pr[:, 0], pr[:, 1]
        whT = {k: F.wh[k][t] for k in F.wh}
        Pu = {k: P[k][u] for k in ("yaw_upper", "yaw_lower", "pitch", "twist")} | {"has": np.ones(len(t), bool), "upper_only": P.get("upper_only", False)}
        Gu = {k: F.gt[k][u] for k in F.gt} | {"has": np.ones(len(t), bool), "upper_only": P.get("upper_only", False)}
        Ft = type("X", (), {"n": len(t), "wh": whT})
        pred = flags(Ft, Pu, wh=whT)
        truth = flags(Ft, Gu, wh=whT)
        sw[name] = {"pairs": int(len(t)), "truth_flag_rate": float(truth.mean()), "pred_flag_rate": float(pred.mean()),
                    "agreement": float((pred == truth).mean())}
    res["source_swap"] = sw
    if PB is not None:
        bb = SEM.yaw_bin(np.array([PB]))[0]
        res["blank"] = {"blank_yaw_upper": float(PB), "accuracy_if_blank": float((SEM.yaw_bin(F.gt["yaw_upper"][m]) == bb).mean())}
    return res


def mirror(F, P, Pm):
    """Pm: predictions on horizontally flipped crops; yaw should negate."""
    h = P["has"] & Pm["has"]
    c = np.abs(SEM.wrap(Pm["yaw_upper"][h] + P["yaw_upper"][h])) < 45
    acc = SEM.yaw_bin(Pm["yaw_upper"][h]) == SEM.yaw_bin(-F.gt["yaw_upper"][h])
    return {"frames": int(h.sum()), "consistency": float(c.mean()), "bin_acc_vs_negated_reference": float(acc.mean())}


# ---------------------------------------------------------------------------------------------- main ---
def cmd_analyze(a):
    F = Frames()
    census = json.loads((W / "census_trainval.json").read_text())
    conds = {"PRIOR": prior_pred(F, census["prior_labels"]),
             "ORACLE": {k: F.gt[k].copy() for k in F.gt} | {"has": np.ones(F.n, bool)}}
    items = json.loads((W / "data/orient.items.json").read_text())
    for tag, name in (("frozen", "NB"), ("ft", "ND")):
        p = Path(a.native) / f"orient__{tag}.scores.json"
        if p.exists():
            conds[name] = native_pred(F, json.loads(p.read_text()), items)
    blanks, mirrors = {}, {}
    srcs = [(s, Path(a.train), s[2:]) for s in HEADS] + [("O_LoRA", Path(a.stage2), "LoRA")]
    for s, root, tag in srcs:
        p = root / f"pred__{tag}.npz"
        if p.exists():
            z = np.load(p)
            conds[s] = align(F, z)
            if "blank_yaw_upper" in z.files:
                blanks[s] = float(z["blank_yaw_upper"][0])
            pm = root / f"predmirror__{tag}.npz"
            if pm.exists():
                mirrors[s] = align(F, np.load(pm))
    val = F.role == "VAL_SELECT"
    test = np.isin(F.role, TEST)
    B = Boot(F.seq[test])
    rep = {"frames": {r: int((F.role == r).sum()) for r in ("VAL_SELECT",) + TEST},
           "torso_units_test": {"erroneous": int(((F.st == 1) & test).sum()), "normal": int(((F.st == 0) & test).sum()),
                                "episodes": episodes(F, test)},
           "observable": {"torso_visible_test": float(F.tvis[test].mean()), "torso_visible_val": float(F.tvis[val].mean())},
           "native_items": {k: int(conds[k]["has"].sum()) for k in ("NB", "ND") if k in conds}}
    ext, det = {}, {}
    for c, P in conds.items():
        ext[c] = {"VAL": extraction(F, P, val), "TEST": extraction(F, P, test),
                  **{r: extraction(F, P, F.role == r) for r in TEST}}
        pf = per_frame(F, P)
        ext[c]["TEST_ci"] = {k: B.rate(F.seq[test], pf[k][test], np.isfinite(pf[k][test])) for k in ("yaw_upper_bin", "front_back")}
        det[c] = {"TEST": detection(F, P, test)[0], "VAL": detection(F, P, val)[0]}
        ms = [m for m in (45.0, 67.5, 90.0, 135.0) if (detection(F, P, val, m)[0]["fp_rate"] or 0) <= 0.05]
        my = ms[0] if ms else 135.0
        det[c]["secondary_threshold_deg"] = my
        det[c]["TEST_secondary"] = detection(F, P, test, my)[0]
        det[c]["VAL_secondary"] = detection(F, P, val, my)[0]
        det[c]["secondary_met_val_fp"] = bool(ms)
        det[c]["synthetic"] = {f"yaw{d}": synthetic(F, P, test, d) for d in (90, 180)}
        det[c]["synthetic_secondary"] = {f"yaw{d}": synthetic(F, P, test, d, my) for d in (90, 180)}
    rep["extraction"] = ext
    rep["detection"] = det
    # differences (TEST, sequence-cluster CI); native comparison on the native item frames
    pf = {c: per_frame(F, P) for c, P in conds.items()}
    diffs = {}

    def dd(c1, c2, mask, key="yaw_upper_bin"):
        if c1 not in pf or c2 not in pf:
            return None
        v1, v2 = pf[c1][key], pf[c2][key]
        m = mask & np.isfinite(v1) & np.isfinite(v2)
        return B.diff(F.seq[test], np.nan_to_num(v1[test]), np.nan_to_num(v2[test]), m[test]) | {"frames": int(m.sum())}

    for c in HEADS + STAGE2 + ("NB", "ND"):
        diffs[f"{c}-PRIOR"] = dd(c, "PRIOR", test)
    diffs["O_B24-NB"] = dd("O_B24", "NB", test)
    diffs["O_A-NB"] = dd("O_A", "NB", test)
    diffs["ND-NB"] = dd("ND", "NB", test)
    diffs["O_B24-O_A"] = dd("O_B24", "O_A", test)
    diffs["O_C24-O_B24"] = dd("O_C24", "O_B24", test)
    hr = F.side >= 512
    diffs["O_A512p-O_A|side>=512"] = dd("O_A512p", "O_A", test & hr)
    diffs["O_B24_512-O_B24|side>=512"] = dd("O_B24_512", "O_B24", test & hr)
    diffs["O_A512p-O_A|upsampled"] = dd("O_A512p", "O_A", test & ~hr)
    diffs["O_B24_512-O_B24|upsampled"] = dd("O_B24_512", "O_B24", test & ~hr)
    diffs["O_B24-O_A|front_back"] = dd("O_B24", "O_A", test, "front_back")
    if "O_LoRA" in conds:                                # Stage 2 (declared baselines: frozen O_B24 and O_A)
        diffs["O_LoRA-O_B24"] = dd("O_LoRA", "O_B24", test)
        diffs["O_LoRA-O_A"] = dd("O_LoRA", "O_A", test)
        diffs["O_LoRA-NB"] = dd("O_LoRA", "NB", test)
        diffs["O_LoRA-O_B24|front_back"] = dd("O_LoRA", "O_B24", test, "front_back")
        diffs["O_LoRA-O_A|front_back"] = dd("O_LoRA", "O_A", test, "front_back")
    rep["differences"] = diffs
    rep["resolution"] = {"test_frames_side_ge_512": int((test & hr).sum()), "test_frames_upsampled": int((test & ~hr).sum()),
                         "side_median_test": float(np.median(F.side[test]))}
    rep["counterfactuals"] = {c: counterfactuals(F, conds[c], test, blanks.get(c)) for c in conds if c not in ("PRIOR",)}
    rep["mirror"] = {c: mirror(F, conds[c], mirrors[c]) for c in mirrors}
    # fencing lean attribution (camera-frame torso pitch, HIST_DEV fencing pair)
    fen = F.seq == "outdoors_fencing_01"
    if fen.any():
        rep["fencing_lean"] = {"frames": int(fen.sum()), "pitch_wham_median": float(np.median(F.wh["pitch"][fen])),
                               "pitch_ref_median": float(np.median(F.gt["pitch"][fen])),
                               "pitch_diff_median": float(np.median(F.wh["pitch"][fen] - F.gt["pitch"][fen])),
                               "torso_err_median": float(np.median(F.terr[fen]))}
    rep["verdicts"] = verdicts(rep)
    Path(a.out).write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep["verdicts"], indent=1))


def q5(rep, c, prior_acc):
    cf = rep["counterfactuals"].get(c, {})
    mi = rep["mirror"].get(c)
    a_ok = cf.get("same_person_diff_facing", {}).get("both_within45", 0) >= 0.60
    m_ok = mi is not None and mi["consistency"] >= 0.80
    b_ok = cf.get("blank", {}).get("accuracy_if_blank", 1) <= prior_acc + 0.05
    return "GROUNDED" if a_ok and m_ok and b_ok else "PARTIAL" if (a_ok or m_ok) else "NOT GROUNDED"


def verdicts(rep):
    ext, dif, det = rep["extraction"], rep["differences"], rep["detection"]
    v = {}
    q1 = {}
    for c in HEADS + STAGE2 + ("NB", "ND"):
        d = dif.get(f"{c}-PRIOR")
        if d is None or c not in ext:
            continue
        fb = ext[c]["TEST"]["front_back"]
        if d["value"] >= 0.30 and d["lo"] > 0.20 and fb is not None and fb >= 0.90:
            q1[c] = "EXTRACTED"
        elif d["lo"] > 0:
            q1[c] = "PARTIAL"
        else:
            q1[c] = "ABSENT"
    v["Q1_capability_extracted"] = q1
    d = dif.get("O_B24-NB")
    v["Q2_latent_vs_native"] = None if d is None else ("ADVANTAGE" if d["value"] >= 0.10 and d["lo"] > 0 else "NATIVE BETTER" if d["hi"] < 0 else "NONE")

    def rule(d):
        if d is None:
            return None
        if d["value"] >= 0.05 and d["lo"] > 0:
            return "better"
        if abs(d["value"]) <= 0.01:
            return "no difference"
        return "unclear"
    v["Q3_lm_path_and_finetune"] = {"O_B24-O_A": rule(dif.get("O_B24-O_A")), "O_C24-O_B24": rule(dif.get("O_C24-O_B24"))}
    q4 = {}
    for k in ("O_A512p-O_A|side>=512", "O_B24_512-O_B24|side>=512"):
        d = dif.get(k)
        q4[k] = None if d is None else ("HELPS" if d["value"] >= 0.03 and d["lo"] > 0 else "NO GAIN" if d["lo"] <= 0 or d["value"] <= 0 else "unclear")
    v["Q4_resolution"] = q4
    prior_acc = ext["PRIOR"]["TEST"]["yaw_upper_bin"]
    v["Q5_source_grounding"] = q5(rep, "O_B24", prior_acc)
    if "O_LoRA" in ext:                                  # Stage 2: the Stage-1 rules applied to the adapted head
        v["stage2"] = {"Q1": q1.get("O_LoRA"), "vs_O_B24": rule(dif.get("O_LoRA-O_B24")), "vs_O_A": rule(dif.get("O_LoRA-O_A")),
                       "Q2_vs_native": None if dif.get("O_LoRA-NB") is None else
                       ("ADVANTAGE" if dif["O_LoRA-NB"]["value"] >= 0.10 and dif["O_LoRA-NB"]["lo"] > 0 else
                        "NATIVE BETTER" if dif["O_LoRA-NB"]["hi"] < 0 else "NONE"),
                       "Q5_source_grounding": q5(rep, "O_LoRA", prior_acc)}
    tu = rep["torso_units_test"]
    if tu["erroneous"] < 20 or tu["episodes"] < 3:
        v["Q6_real_error_utility"] = f"INCONCLUSIVE (insufficient samples: {tu['erroneous']} erroneous TEST torso units, {tu['episodes']} episodes)"
    else:
        best = max(("O_A", "O_B24", "O_C24"), key=lambda c: ext[c]["VAL"]["yaw_upper_bin"] if c in ext else -1)
        r, o = det[best]["TEST"], det["ORACLE"]["TEST"]
        if (r["recall"] or 0) >= 0.5 * (o["recall"] or 0) and (r["fp_rate"] or 1) <= 0.05 and (r["precision"] or 0) >= 0.5:
            v["Q6_real_error_utility"] = "SUCCESS"
        elif (r["recall"] or 0) > 0 and (r["fp_rate"] or 1) <= 0.05:
            v["Q6_real_error_utility"] = "PARTIAL"
        else:
            v["Q6_real_error_utility"] = "FAILURE"
    # Stage-2 condition 2 (VAL only)
    best = max([c for c in ("O_A", "O_B24", "O_C24") if c in ext], key=lambda c: ext[c]["VAL"]["yaw_upper_bin"], default=None)
    if best:
        vb, vf = ext[best]["VAL"]["yaw_upper_bin"], ext[best]["VAL"]["front_back"]
        v["stage2_condition2_deficiency"] = {"best_frozen_head_by_VAL": best, "VAL_upper_bin": vb, "VAL_front_back": vf,
                                             "deficiency": bool(vb < 0.85 or vf < 0.97)}
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("analyze")
    c.add_argument("--train", default=str(W / "train"))
    c.add_argument("--native", default=str(W / "native"))
    c.add_argument("--stage2", default=str(W / "stage2"))
    c.add_argument("--out", default=str(W / "analysis.json"))
    a = ap.parse_args()
    {"analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
