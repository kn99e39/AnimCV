"""W162 tables from per-frame errors (declaration "endpoints", "guards", "task6_causal_controls").

    python w162_report.py table     --split validation --arms "P0=P0_s0_train;V=V_hmr2_s0_train" --conds ev,wham,wham_none --out val_arms
    python w162_report.py stability --split test --arms ... --cond wham --out test_stability
    python w162_report.py judge     --split test --arms ... --out test_judge          predicted against true error of WHAM (PE5)

An arm is a list of runs separated by "+": per-frame errors are averaged over the runs (seeds) after the per-sequence means are formed.
All arms and conditions of one table are compared on the same frames: ground truth valid, WHAM available, covered by every arm.
Unit = sequence (actors pooled); 95 % CI from 10,000 resamples of the sequences.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w161_common as C  # noqa: E402
import w162_common as W  # noqa: E402

W2 = W.W2
TERMS, RES = W2 / "terms", W2 / "results"


def parse_arms(s):
    return {a.split("=")[0]: a.split("=")[1].split("+") for a in s.split(";") if a}


def strata(split):
    if split == "test":
        return {"TEST_U": C.TEST_U, "TEST_I": C.TEST_I, "TEST": tuple(C.TEST_U) + tuple(C.TEST_I)}
    return {"VAL": tuple(sorted((set(C.VAL_FIT) | set(C.VAL_SELECT)) - set(C.GT_CORRUPT))), "VAL_SELECT": C.VAL_SELECT}


def frames_of(split):
    """{track: masks} from the W161 store and the WHAM error."""
    import w161_eval as EV
    out = {}
    for f in sorted((TERMS / split / "wham_input/WHAM").glob("*.npz")):
        seq, k = f.stem.rsplit("__a", 1)
        z, w = EV.load_rec(split, seq, int(k)), np.load(f)
        act, hn = EV.hand_masks(z)
        sc = np.stack([z["sc"][:, [9, 29, 30, 31]].mean(1), z["sc"][:, [10, 32, 33, 34]].mean(1)], 1)
        bx = z["box"]
        q = W2 / "store_fit" / split / f"{f.stem}.npy"
        fit = np.repeat((np.load(q) if q.exists() else np.ones(len(z["valid"]), bool))[:, None], 2, 1)
        out[f.stem] = {"fit": fit, "seq": seq, "valid": z["valid"], "avail": z["valid"] & z["init_stitched_avail"], "active": act, "hard_neg": hn, "wham": w["hand"],
                       "hand_hidden": sc < 0.4, "small": np.repeat((np.nan_to_num(bx[:, 3] - bx[:, 1], nan=0) < 250)[:, None], 2, 1), "near": np.repeat((z["nearother"].mean(1) > 0.1)[:, None], 2, 1)}
    return out


SUBSETS = {"all": lambda m: np.ones_like(m["active"]), "active": lambda m: m["active"], "hard_neg": lambda m: m["hard_neg"], "wham_gt15": lambda m: m["wham"] > 15, "wham_5_15": lambda m: (m["wham"] >= 5) & (m["wham"] <= 15),
           "wham_lt5": lambda m: m["wham"] < 5, "hand_hidden": lambda m: m["hand_hidden"], "near_other": lambda m: m["near"], "small": lambda m: m["small"],
           "gt_fits": lambda m: m["fit"], "gt_fits_active": lambda m: m["fit"] & m["active"], "gt_misfit": lambda m: ~m["fit"]}


def load(split, cond, name):
    d = TERMS / split / ("wham_input/WHAM" if name == "WHAM" else f"{cond}/{name}")
    return {f.stem: np.load(f) for f in sorted(d.glob("*.npz"))}


def per_sequence(split, M, runs, need_avail=True, extra=None):
    """runs: {(arm, cond): [run dirs]} -> {(arm, cond): {subset: {metric: {seq: [value per run]}}}}, frame counts."""
    T = {}
    for (arm, cond), names in runs.items():
        for n in names:
            T[(arm, cond, n)] = load(split, cond, n)
    tracks = [t for t in M if all(t in d for d in T.values())]
    acc, cnt = {}, {}
    for t in tracks:
        m = M[t]
        ok = m["avail"] if need_avail else m["valid"]
        ok = ok & np.all([d[t]["covered"] for d in T.values()], 0)
        for sub, fn in SUBSETS.items():
            s = fn(m) & ok[:, None]
            if not s.any():
                continue
            cnt.setdefault(sub, {}).setdefault(m["seq"], 0)
            cnt[sub][m["seq"]] += int(s.sum())
            for key, d in T.items():
                r = acc.setdefault(key, {}).setdefault(sub, {})
                for q in ("hand", "hand_plane", "hand_depth"):
                    r.setdefault(q, {}).setdefault(m["seq"], []).append((d[t][q][s].sum(), s.sum()))
                if sub in ("all", "gt_fits"):
                    o = ok & m["fit"][:, 0] if sub == "gt_fits" else ok
                    for q in ("mpjpe", "root"):
                        r.setdefault(q, {}).setdefault(m["seq"], []).append((d[t][q][o].sum(), o.sum()))
    out = {}
    for (arm, cond, n), subs in acc.items():
        for sub, qs in subs.items():
            for q, seqs in qs.items():
                for s, v in seqs.items():
                    out.setdefault((arm, cond), {}).setdefault(sub, {}).setdefault(q, {}).setdefault(s, []).append(sum(x for x, _ in v) / max(sum(c for _, c in v), 1))
    return out, cnt, tracks


def summarise(tab, seqs, pairs):
    row = {}
    for (arm, cond), subs in tab.items():
        for sub, qs in subs.items():
            for q, d in qs.items():
                v = [np.mean(d[s]) for s in seqs if s in d]
                if v:
                    row.setdefault(f"{arm}|{cond}", {}).setdefault(sub, {})[q] = W.seq_mean_ci(v)
    dif = {}
    for x, y in pairs:
        if x not in tab or y not in tab:
            continue
        for sub in tab[x]:
            for q in tab[x][sub]:
                a, b = tab[x][sub][q], tab[y].get(sub, {}).get(q, {})
                ss = [s for s in seqs if s in a and s in b]
                if not ss:
                    continue
                r = W.seq_mean_ci([np.mean(a[s]) - np.mean(b[s]) for s in ss])
                na, nb = len(a[ss[0]]), len(b[ss[0]])
                if na > 1:
                    r["per_seed"] = [float(np.mean([a[s][i] - (b[s][i] if nb == na else np.mean(b[s])) for s in ss])) for i in range(na)]
                dif.setdefault("{}|{} - {}|{}".format(*x, *y), {}).setdefault(sub, {})[q] = r
    return row, dif


def cmd_table(a):
    arms, conds = parse_arms(a.arms), a.conds.split(",")
    M = frames_of(a.split)
    runs = {("WHAM", "input"): ["WHAM"]}
    for arm, names in arms.items():
        for c in conds:
            if all(any((TERMS / a.split / c / n).glob("*.npz")) if (TERMS / a.split / c / n).exists() else False for n in names):
                runs[(arm, c)] = names
    keys = list(runs)
    pairs = [(k, ("WHAM", "input")) for k in keys if k[0] != "WHAM"]
    fam = {"ev": ("ev_mism", "ev_other", "ev_rev", "ev_shuf"), "wham": ("wham_none", "wham_mism", "wham_other", "wham_rev", "wham_shuf")}
    for arm in arms:
        for c, o in fam.items():
            pairs += [((arm, c), (arm, q)) for q in o]
    for c in ("ev", "wham"):
        pairs += [((x, c), (y, c)) for x in arms for y in arms if x != y]
    out = {"split": a.split, "arms": arms, "frames": {}, "strata": {}}
    # conditions that need the other person exist on fewer tracks: separate tables
    groups = {"main": [k for k in keys if "other" not in k[1]], "other_person": [k for k in keys if k[1] in ("input", "ev", "wham", "ev_other", "wham_other")]}
    for g, ks in groups.items():
        if g == "other_person" and not any("other" in k[1] for k in ks):
            continue
        tab, cnt, tracks = per_sequence(a.split, M, {k: runs[k] for k in ks})
        for st, seqs in strata(a.split).items():
            row, dif = summarise(tab, seqs, pairs)
            out["strata"].setdefault(st, {})[g] = {"means": row, "differences": dif, "frames": {s: sum(v for q, v in c.items() if q in seqs) for s, c in cnt.items()}, "tracks": len([t for t in tracks if M[t]["seq"] in seqs])}
    RES.mkdir(exist_ok=True)
    (RES / f"table_{a.out}.json").write_text(json.dumps(out, indent=1, default=float))
    st = "TEST_U" if a.split == "test" else "VAL"
    for k, v in out["strata"][st]["main"]["means"].items():
        print(f"{k:34s}", " ".join(f"{q}={v['all'][q]['mean']:.2f}" for q in ("mpjpe", "hand", "root")), " active={:.2f} gt15={:.2f} lt5={:.2f}".format(*(v[s]["hand"]["mean"] if s in v else np.nan for s in ("active", "wham_gt15", "wham_lt5"))))
    f = lambda r: f"{r['mean']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]"      # noqa: E731
    for k, v in out["strata"][st]["main"]["differences"].items():
        if any(x in k for x in a.show.split(";")) if a.show else (" - WHAM" in k or "none" in k or "mism" in k):
            print(f"{k:60s}", "hand", f(v["all"]["hand"]), "mpjpe", f(v["all"]["mpjpe"]), "root", f(v["all"]["root"]))


def stab_job(j):
    import w161_eval as EV
    import w162_attrib as A
    from w161_data import rot6d_np
    split, track, src = j
    seq, k = track.rsplit("__a", 1)
    z = EV.load_rec(split, seq, int(k))
    Rg = rot6d_np(z["R_gt"])
    m = z["valid"] & z["init_stitched_avail"]
    out = {}
    for n, f in src.items():
        if f == "GT":
            R = Rg
        elif f == "WHAM":
            R = A.wham_R(z)
        else:
            q = np.load(f)
            R = rot6d_np(q["R6"])
        out[n] = A.stability(R, Rg, z, m)
    return seq, out


def cmd_stability(a):
    from multiprocessing import Pool
    arms = parse_arms(a.arms)
    tr = [f.stem for f in sorted((TERMS / a.split / "wham_input/WHAM").glob("*.npz"))]
    jobs = []
    for t in tr:
        src = {"GT": "GT", "WHAM": "WHAM"}
        for arm, names in arms.items():
            for i, n in enumerate(names):
                f = W2 / "preds" / a.split / a.cond / n / f"{t}.npz"
                if f.exists():
                    src[f"{arm}#{i}"] = str(f)
        jobs.append((a.split, t, src))
    with Pool(a.workers) as p:
        rs = p.map(stab_job, jobs, chunksize=1)
    out = {"cond": a.cond, "arms": arms, "strata": {}}
    keys = ("hand_jerk", "joints_jerk", "hand_hf", "joints_hf", "root_w_hf", "local_w_hf", "hand_acc_err", "joints_acc_err", "hand_speed")
    for st, seqs in strata(a.split).items():
        per = {}
        for seq, res in rs:
            if seq in seqs:
                for n, rows in res.items():
                    per.setdefault(n, {}).setdefault(seq, []).extend(rows)
        tab = {n: {q: {s: sum(r[q] * r["n"] for r in v) / sum(r["n"] for r in v) for s, v in d.items() if v} for q in keys} for n, d in per.items()}
        o = {}
        for n in ["GT", "WHAM"] + list(arms):
            runs = [n] if n in tab else [x for x in tab if x.startswith(n + "#")]
            if not runs:
                continue
            ss = sorted(set.intersection(*[set(tab[r]["hand_jerk"]) for r in runs]) & set(tab["WHAM"]["hand_jerk"]))
            o[n] = {}
            for q in keys:
                v = np.array([[tab[r][q][s] for s in ss] for r in runs])
                b, g = np.array([tab["WHAM"][q][s] for s in ss]), np.array([tab["GT"][q][s] for s in ss])
                e = {"mean": float(v.mean())}
                for nm, ref in (("ratio_to_WHAM", b), ("ratio_to_GT", g)):
                    if ref.min() > 0:
                        r = W.seq_mean_ci(np.log(v / ref).mean(0))
                        e[nm] = {"mean": float(np.exp(r["mean"])), "ci": [float(np.exp(x)) for x in r["ci"]]}
                o[n][q] = e
        out["strata"][st] = o
    (RES / f"stability_{a.out}.json").write_text(json.dumps(out, indent=1, default=float))
    st = "TEST_U" if a.split == "test" else "VAL"
    for n, r in out["strata"][st].items():
        print(f"{n:16s}", {q: (round(r[q]["mean"], 3), round(r[q]["ratio_to_WHAM"]["mean"], 2) if "ratio_to_WHAM" in r[q] else None) for q in ("hand_jerk", "joints_jerk", "hand_hf", "root_w_hf", "local_w_hf", "joints_acc_err")})


def cmd_judge(a):
    """Does the predicted error of the WHAM candidate follow its true error?  AUROC for hand error > 15 cm, Spearman, per sequence resampling."""
    from scipy.stats import spearmanr
    arms = parse_arms(a.arms)
    M = frames_of(a.split)
    out = {}
    for st, seqs in strata(a.split).items():
        for arm, names in arms.items():
            for key in ("err_cand", "gate"):
                per = []
                for n in names:
                    P, E, S = [], [], []
                    for t, m in M.items():
                        f = W2 / "preds" / a.split / a.cond / n / f"{t}.npz"
                        if m["seq"] not in seqs or not f.exists():
                            continue
                        z = np.load(f)
                        fr = z["frames"]
                        ok = m["avail"][fr]
                        P.append(z[key][ok][:, 22:].ravel())
                        E.append(m["wham"][fr][ok].ravel())
                        S += [m["seq"]] * (2 * int(ok.sum()))
                    if P:
                        per.append((np.concatenate(P), np.concatenate(E), np.array(S)))
                if not per:
                    continue
                r = {}
                au, sp = [], []
                for p, e, s in per:
                    y = e > 15
                    o = np.argsort(np.argsort(p))
                    au.append((o[y].sum() - y.sum() * (y.sum() - 1) / 2) / max(y.sum() * (~y).sum(), 1))
                    sp.append(spearmanr(p, e)[0])
                p, e, s = np.mean([x[0] for x in per], 0), per[0][1], per[0][2]
                y = e > 15
                r = {"auroc_gt15": float(np.mean(au)), "auroc_per_seed": [float(x) for x in au], "spearman": float(np.mean(sp)), "share_gt15": float(y.mean()), "n": int(len(y))}
                sq = [spearmanr(p[s == q], e[s == q])[0] for q in sorted(set(s.tolist()))]
                r["spearman_within_sequence"] = W.seq_mean_ci(sq)
                r["auroc_ci"] = auc_ci(p, y, s)
                out.setdefault(st, {}).setdefault(arm, {})[key] = r
    (RES / f"judge_{a.out}.json").write_text(json.dumps(out, indent=1, default=float))
    for st, d in out.items():
        for arm, r in d.items():
            rd = lambda x: None if x is None else round(x, 3)                                          # noqa: E731
            print(st, arm, {k: (rd(v["auroc_gt15"]), [rd(x) for x in v["auroc_ci"]], rd(v["spearman"]), rd(v["spearman_within_sequence"]["mean"])) for k, v in r.items()})


def auc_ci(p, y, s, n=2000, bins=400):
    """Sequence bootstrap of the AUROC from per-sequence histograms of the ranks."""
    r = np.argsort(np.argsort(p)) * bins // len(p)
    ids = sorted(set(s.tolist()))
    H1 = np.stack([np.bincount(r[(s == q) & y], minlength=bins) for q in ids]).astype(float)
    H0 = np.stack([np.bincount(r[(s == q) & ~y], minlength=bins) for q in ids]).astype(float)
    rng = np.random.default_rng(162)
    out = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))
        a, b = w @ H1, w @ H0
        if a.sum() and b.sum():
            out.append((a * (np.cumsum(b) - b / 2)).sum() / (a.sum() * b.sum()))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("table", "stability", "judge"):
        p = sub.add_parser(n)
        p.add_argument("--split", required=True)
        p.add_argument("--arms", required=True)
        p.add_argument("--conds", default="ev,ev_mism,ev_other,ev_rev,ev_shuf,wham,wham_none,wham_mism,wham_other,wham_rev,wham_shuf,gt")
        p.add_argument("--cond", default="wham")
        p.add_argument("--out", required=True)
        p.add_argument("--show", default="")
        p.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
