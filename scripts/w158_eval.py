"""W158 evaluation (vislab70 CPU, WHAM env): reconstruction quality of the completed motion vs GT.

  baselines  A1 / A1c Gaussian-smoothing sigma chosen on P_H VAL_SELECT (declared grid) -> a1_select.json
  evaluate   every method / counterfactual on every evaluated population -> eval.json (aggregates only)
Populations: P_H VAL_SELECT (selection set, descriptive), P_H TEST (primary), P_X TEST (3DHP, descriptive),
P_W TEST (WHAM, descriptive; a separate error distribution).  Units, classes and episodes follow W157.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import w157_semantics as S  # noqa: E402
import w158_core as C  # noqa: E402

W = Path("/ssd/nd/animcv-w158")
U157 = Path("/ssd/nd/animcv-w157")
SIGMA_GRID = (0.033, 0.067, 0.1, 0.15, 0.2, 0.3)
NOMINAL_DT = {("P_H", "VAL_SELECT"): 0.1, ("P_H", "VAL_FIT"): 0.1, ("P_H", "TEST"): 1 / 6, ("P_W", "TEST"): 1 / 30}
MOTION_DT_FRAMES = {("P_H", "VAL_SELECT"): 6, ("P_H", "TEST"): 5, ("P_X", "TEST"): 10, ("P_W", "TEST"): 6}
FAST_Q = 0.90
CLASSES = ("A", "B", "C_ext", "C", "D")
N_BOOT = 2000


def nominal_dt(d):
    if d["pop"] == "P_X":
        return 1.0 / (2.5 if d["seq"] in ("TS1", "TS2", "TS3", "TS4") else 50.0)
    return NOMINAL_DT[(d["pop"], d["role"])]


def load_tracks():
    return pickle.load(open(W / "data/real_tracks.pkl", "rb"))


def a1(d, sigma, conf_w=False):
    return C.gauss_smooth(d["X"], d["t"], sigma, C.conf_weight(d["conf"], d["known"]) if conf_w else None)


def cmd_baselines(a):
    tr = load_tracks()
    ids = [i for i, d in enumerate(tr) if d["pop"] == "P_H" and d["role"] == "VAL_SELECT"]
    rep = {}
    for name, cw in (("A1", False), ("A1c", True)):
        sc = {}
        for s in SIGMA_GRID:
            e = np.concatenate([C.mpjpe(a1(tr[i], s, cw), tr[i]["G"]) for i in ids])
            sc[s] = float(1000 * e.mean())
        best = min(sc, key=lambda k: (sc[k], k))
        rep[name] = {"val_select_mpjpe_by_sigma": sc, "sigma_s": best}
    rep["identity_val_select_mpjpe"] = float(1000 * np.concatenate([C.mpjpe(tr[i]["X"], tr[i]["G"]) for i in ids]).mean())
    (W / "a1_select.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


# ------------------------------------------------------------------------------------------------ units ---
def unit_index():
    out = {}
    for part in ("trainval", "test"):
        U = np.load(U157 / f"units_{part}.npz")
        import w157_census as CEN
        cl, _ = CEN.classes({k: U[k] for k in U.files})
        for i, (p, g, f) in enumerate(zip(U["pop"], U["group"], U["frame"])):
            out[(str(p), str(g), int(f))] = (cl[i], U["limb_err"][i])
    return out


def per_track_arrays(d, Y):
    G = d["G"]
    out = {"mpjpe": C.mpjpe(Y, G), "pa": C.pa_mpjpe(Y, G), "limb": C.limb_err(Y, G), "artic": C.articulation_err(Y, G),
           "bone_err": np.abs(C.bone_lengths(Y) - C.bone_lengths(G)).mean(-1)}
    for k, v in C.region_err(Y, G).items():
        out["reg_" + k] = v
    nd = nominal_dt(d)
    out["vel"], _ = C.velocity_err(Y, G, d["t"], nd)
    out["acc"], _ = C.accel_err(Y, G, d["t"], nd)
    out["path"] = C.path_ratio(Y, G, d["t"], nd)
    out["bone_std"] = float(C.bone_lengths(Y).std(0).mean()) if len(Y) > 1 else np.nan
    # W157 motion-discontinuity units at the population's motion dt
    md = MOTION_DT_FRAMES.get((d["pop"], d["role"]))
    if md:
        fr = d["frames"]
        pos = {int(f): k for k, f in enumerate(fr)}
        pairs = [(k, pos[int(f) + md]) for k, f in enumerate(fr) if int(f) + md in pos]
        if pairs:
            i0, i1 = np.array(pairs).T
            dd = S.discontinuity(Y[i0], Y[i1], G[i0], G[i1])
            out["disc"] = dd
    return out


def boot_diff(seq, a, b, n=N_BOOT, seed=158):
    """Sequence-cluster bootstrap of mean(a) - mean(b) over rows (a, b aligned per row)."""
    seq = np.asarray(seq)
    us = np.unique(seq)
    sa = np.array([a[seq == s].sum() for s in us])
    sb = np.array([b[seq == s].sum() for s in us])
    nn = np.array([(seq == s).sum() for s in us])
    rng = np.random.default_rng(seed)
    k = rng.integers(0, len(us), (n, len(us)))
    d = (sa[k].sum(1) - sb[k].sum(1)) / nn[k].sum(1)
    return {"diff": float((sa.sum() - sb.sum()) / nn.sum()), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "clusters": int(len(us))}


def summarize(rows, units, A0units):
    r = {}
    for k in ("mpjpe", "pa", "bone_err", "reg_arms", "reg_legs", "reg_torso_head"):
        r[k + "_mm"] = float(1000 * np.mean(rows[k]))
    r["limb_err_deg"] = float(np.nanmean(rows["limb"]))
    r["artic_err_deg"] = float(np.nanmean(rows["artic"]))
    r["vel_err_mm_s"] = float(np.mean(rows["vel"])) if len(rows["vel"]) else None
    r["acc_err_mm_s2"] = float(np.mean(rows["acc"])) if len(rows["acc"]) else None
    py, pg = np.sum([p[0] for p in rows["path"]]), np.sum([p[1] for p in rows["path"]])
    r["path_ratio"] = float(py / pg) if pg > 0 else None
    r["bone_len_temporal_std_mm"] = float(1000 * np.nanmean(rows["bone_std"]))
    if len(rows["disc"]):
        dd = np.concatenate(rows["disc"])
        r["discontinuity_unit_rate"] = float((S.mstatus(dd) == 1).mean())
        r["discontinuity_units"] = int(dd.size)
    lim = rows["limb"]
    r["limb_erroneous_unit_rate"] = float((lim >= S.ERR_DEG).mean())
    r["rows"] = int(len(rows["mpjpe"]))
    return r


def correction(units_cls, lim0, lim, seq, keys, times):
    """Unit-level before/after (W157 units: row x limb); episodes = W157 single linkage on A0-erroneous units."""
    out = {}
    d = lim - lim0
    err0 = lim0 >= S.ERR_DEG
    nor0 = lim0 < S.NORMAL_DEG

    def block(m):
        if not m.any():
            return {"units": 0}
        return {"units": int(m.sum()), "fixed_lt30": float((lim[m] < S.ERR_DEG).mean()), "to_normal_lt15": float((lim[m] < S.NORMAL_DEG).mean()),
                "mean_delta_deg": float(d[m].mean()), "median_delta_deg": float(np.median(d[m])),
                "improved_5deg": float((d[m] <= -5).mean()), "worsened_5deg": float((d[m] >= 5).mean()),
                "mean_err_before": float(lim0[m].mean()), "mean_err_after": float(lim[m].mean())}

    def nblock(m):
        if not m.any():
            return {"units": 0}
        return {"units": int(m.sum()), "new_major_ge30": float((lim[m] >= S.ERR_DEG).mean()), "new_ge15": float((lim[m] >= S.NORMAL_DEG).mean()),
                "mean_delta_deg": float(d[m].mean()), "worsened_5deg": float((d[m] >= 5).mean()),
                "worsened_10deg": float((d[m] >= 10).mean())}

    out["erroneous_units"] = block(err0)
    out["normal_units"] = nblock(nor0)
    out["by_class"] = {c: {"erroneous": block(err0 & (units_cls == c)), "normal": nblock(nor0 & (units_cls == c))} for c in CLASSES}
    ei = np.where(err0.ravel())[0]
    if len(ei):
        eid = S.episodes(times.ravel()[ei], [keys.ravel()[i] for i in ei])
        ep_before = defaultdict(list)
        ep_after = defaultdict(list)
        ep_cls = {}
        for e, i in zip(eid, ei):
            ep_before[e].append(lim0.ravel()[i])
            ep_after[e].append(lim.ravel()[i])
            ep_cls.setdefault(e, units_cls.ravel()[i])
        b = np.array([np.mean(ep_before[e]) for e in sorted(ep_before)])
        af = np.array([np.mean(ep_after[e]) for e in sorted(ep_before)])
        cl = np.array([ep_cls[e] for e in sorted(ep_before)])
        out["episodes"] = {"n": int(len(b)), "corrected_mean_lt30": float((af < S.ERR_DEG).mean()), "improved_5deg": float((af - b <= -5).mean()),
                           "worsened_5deg": float((af - b >= 5).mean()), "mean_delta_deg": float((af - b).mean()),
                           "by_class": {c: {"n": int((cl == c).sum()), "corrected_mean_lt30": float((af[cl == c] < S.ERR_DEG).mean()) if (cl == c).any() else None,
                                            "mean_delta_deg": float((af - b)[cl == c].mean()) if (cl == c).any() else None} for c in CLASSES}}
    return out


def collect(tr, ids, Ys, uidx):
    rows = defaultdict(list)
    seq, cls, lim0, keys, times, valid_unit = [], [], [], [], [], []
    disc = []
    for i in ids:
        d = tr[i]
        a = per_track_arrays(d, Ys[i])
        for k in ("mpjpe", "pa", "limb", "artic", "bone_err", "reg_arms", "reg_legs", "reg_torso_head"):
            rows[k].append(a[k])
        rows["vel"].append(a["vel"])
        rows["acc"].append(a["acc"])
        rows["path"].append(a["path"])
        rows["bone_std"].append(a["bone_std"])
        if "disc" in a:
            disc.append(a["disc"])
        seq += [d["seq"]] * len(d["t"])
        for k, f in enumerate(d["frames"]):
            u = uidx.get((d["pop"], d["group"], int(f)))
            cls.append(u[0] if u is not None else np.array(["NA"] * 4))
            lim0.append(u[1] if u is not None else np.full(4, np.nan))
            keys.append([(d["pop"], d["group"], j) for j in range(4)])
            times.append([d["t"][k]] * 4)
            valid_unit.append(u is not None)
    out = {k: np.concatenate(v) for k, v in rows.items() if k not in ("vel", "acc", "path", "bone_std")}
    out["vel"] = np.concatenate(rows["vel"])
    out["acc"] = np.concatenate(rows["acc"])
    out["path"] = rows["path"]
    out["bone_std"] = np.asarray(rows["bone_std"])
    out["disc"] = disc
    out["seq"] = np.asarray(seq)
    out["cls"] = np.asarray(cls)
    out["lim0_w157"] = np.asarray(lim0, float)
    out["keys"] = np.empty((len(keys), 4), object)
    for r, kk in enumerate(keys):
        for j in range(4):
            out["keys"][r, j] = kk[j]
    out["times"] = np.asarray(times)
    out["unit_ok"] = np.asarray(valid_unit)
    return out


def fast_rows(tr, ids):
    sp = np.concatenate([C.gt_speed(tr[i]["G"], tr[i]["t"]) for i in ids])
    thr = np.nanquantile(sp, FAST_Q)
    return sp >= thr, float(thr)


def cmd_evaluate(a):
    tr = load_tracks()
    sel = json.loads((W / "a1_select.json").read_text())
    uidx = unit_index()
    preds = {}
    for name in ("B_syn", "B", "C", "D", "B_scratch"):
        f = W / f"preds/{name}.pkl"
        if f.exists():
            preds[name] = pickle.load(open(f, "rb"))["outputs"]
    pops = {"P_H/TEST": ("P_H", "TEST"), "P_H/VAL_SELECT": ("P_H", "VAL_SELECT"), "P_X/TEST": ("P_X", "TEST"), "P_W/TEST": ("P_W", "TEST")}
    rep = {"a1_select": sel, "populations": {}}
    for pname, (pop, role) in pops.items():
        ids = [i for i, d in enumerate(tr) if d["pop"] == pop and d["role"] == role]
        methods = {"A0": {i: tr[i]["X"] for i in ids},
                   "A1": {i: a1(tr[i], sel["A1"]["sigma_s"]) for i in ids},
                   "A1c": {i: a1(tr[i], sel["A1c"]["sigma_s"], True) for i in ids}}
        for name, out in preds.items():
            for mode, Yd in out.items():
                if all(i in Yd for i in ids):
                    methods[name if mode == "normal" else f"{name}:{mode}"] = {i: Yd[i] for i in ids}
        fast, thr = fast_rows(tr, ids)
        res = {"tracks": len(ids), "sequences": len({tr[i]["seq"] for i in ids}), "fast_speed_threshold_m_s": thr, "methods": {}}
        col = {m: collect(tr, ids, Y, uidx) for m, Y in methods.items()}
        base = col["A0"]
        uok = base["unit_ok"]
        lim0 = base["limb"]
        chk = np.abs(base["lim0_w157"][uok] - lim0[uok])
        res["a0_vs_w157_limb_err_max_abs_deg"] = float(np.nanmax(chk)) if uok.any() else None
        for m, c in col.items():
            s = summarize(c, None, None)
            f = fast
            s["fast"] = {"rows": int(f.sum()), "mpjpe_mm": float(1000 * c["mpjpe"][f].mean()), "limb_err_deg": float(np.nanmean(c["limb"][f]))}
            dm = c["mpjpe"] - base["mpjpe"]
            s["rows_vs_A0"] = {"improved_5mm": float((dm <= -0.005).mean()), "worsened_5mm": float((dm >= 0.005).mean()),
                               "worsened_mean_mm": float(1000 * dm[dm >= 0.005].mean()) if (dm >= 0.005).any() else 0.0,
                               "delta_p95_mm": float(1000 * np.percentile(dm, 95)), "delta_p05_mm": float(1000 * np.percentile(dm, 5))}
            if uok.any():
                s["correction"] = correction(c["cls"][uok], lim0[uok], c["limb"][uok], c["seq"][uok], c["keys"][uok], c["times"][uok])
            res["methods"][m] = s
        comps = [("B", "A0"), ("B", "A1"), ("B", "A1c"), ("B_syn", "A0"), ("B_syn", "A1"), ("B", "B_syn"), ("A1", "A0"), ("A1c", "A0"),
                 ("C", "B"), ("D", "B"), ("D", "C"), ("C", "A0"), ("D", "A0"),
                 ("C", "C:feat_removed"), ("C", "C:feat_wrong_frame"), ("D", "D:feat_removed"), ("D", "D:feat_wrong_frame"),
                 ("B", "B:centre_only"), ("B", "B:duplicate"), ("B", "B:shuffle"), ("C", "C:centre_only"), ("C", "C:shuffle"),
                 ("D", "D:centre_only"), ("D", "D:shuffle"), ("B_syn", "B_syn:centre_only"),
                 ("B_syn", "B_syn:conf_unknown"), ("B", "B:conf_unknown"), ("C", "C:conf_unknown"), ("D", "D:conf_unknown"),
                 ("B_syn:conf_unknown", "A0"), ("B_scratch", "A0"), ("B", "B_scratch"), ("B_scratch", "B_scratch:centre_only")]
        res["comparisons"] = {}
        for x, y in comps:
            if x in col and y in col:
                cx, cy = col[x], col[y]
                q = {"mpjpe_mm": boot_diff(cx["seq"], 1000 * cx["mpjpe"], 1000 * cy["mpjpe"]),
                     "pa_mpjpe_mm": boot_diff(cx["seq"], 1000 * cx["pa"], 1000 * cy["pa"]),
                     "limb_err_deg": boot_diff(cx["seq"], np.nanmean(cx["limb"], 1), np.nanmean(cy["limb"], 1))}
                e = lim0 >= S.ERR_DEG
                if e.any():
                    rr = e.any(1)
                    q["erroneous_rows_mpjpe_mm"] = boot_diff(cx["seq"][rr], 1000 * cx["mpjpe"][rr], 1000 * cy["mpjpe"][rr])
                q["fast_rows_mpjpe_mm"] = boot_diff(cx["seq"][fast], 1000 * cx["mpjpe"][fast], 1000 * cy["mpjpe"][fast])
                res["comparisons"][f"{x} - {y}"] = q
        if pop == "P_X":
            res["by_ts"] = {}
            for grp, seqs in (("TS1-4 (2.5 fps rows)", ("TS1", "TS2", "TS3", "TS4")), ("TS5-6 (50 fps rows)", ("TS5", "TS6"))):
                m = np.isin(base["seq"], seqs)
                res["by_ts"][grp] = {mm: float(1000 * c["mpjpe"][m].mean()) for mm, c in col.items()}
        rep["populations"][pname] = res
        print(pname, {m: round(v["mpjpe_mm"], 2) for m, v in res["methods"].items()}, flush=True)
    (W / "eval.json").write_text(json.dumps(rep, indent=1, default=float) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("baselines")
    sp.add_parser("evaluate")
    a = ap.parse_args()
    {"baselines": cmd_baselines, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
