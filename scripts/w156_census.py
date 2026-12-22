"""W156 Stage 0 census (CPU, numpy): real WHAM reconstruction errors vs the 3DPW reference on the W152 paired arrays,
attribution (observable / hard to observe / GT-observation mismatch), oracle utility of each candidate semantic family,
frequency-prior comparison and the declared capability selection.

  census --roles TRAIN_ADAPT,VAL_SELECT --out census_trainval.json      (selection; TEST never read)
  census --roles EVAL_FRESH,HIST_DEV   --out census_test.json           (after the Stage-1 freeze; reporting only)

Inputs (read only): /ssd/nd/animcv-w152/data{,_hist}/*.npz + index.json, /ssd/nd/animcv-w153/uv/*.npz.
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

W152 = Path("/ssd/nd/animcv-w152")
UV = Path("/ssd/nd/animcv-w153/uv")
DT = SEM.BAND["motion_dt"]


def pair_index():
    out = []
    for d in ("data", "data_hist"):
        p = W152 / d / "index.json"
        if p.exists():
            for r in json.loads(p.read_text())["pairs"]:
                r["path"] = str(W152 / d / f"{r['pair']}.npz")
                out.append(r)
    return out


def load_pair(r):
    d = np.load(r["path"])
    ok = d["sample_valid"] & d["wham_present"] & d["ref_valid"]
    Pw = G.fk_rr(d["wham_local"], d["wham_rest"])
    Pg = G.fk_rr(d["ref_local"], d["ref_rest"])
    uvp = UV / f"{r['pair']}.npz"
    uv = np.load(uvp)["uv"] if uvp.exists() else np.full((len(ok), 24, 2), np.nan)
    return {"ok": ok, "Pw": Pw, "Pg": Pg, "kp": d["kp2d"].astype(float), "inside": d["crop_inside"], "uv": uv,
            "frame": d["native_frame"], "has_uv": uvp.exists()}


def labels(P):
    """Categorical semantic labels per family (for the frequency prior)."""
    o = SEM.orientation(P)
    return {"F1": SEM.sign3(SEM.placement(P), SEM.BAND["place_m"]),
            "F2": np.stack([SEM.yaw_bin(o["yaw_upper"]), SEM.yaw_bin(o["yaw_lower"]), SEM.sign3(o["pitch"], SEM.BAND["pitch_deg"]),
                            SEM.sign3(o["twist"], SEM.BAND["twist_deg"])], -1),
            "F3": SEM.bend_cls(SEM.bend(P))}


def motion_cls(d):
    m = np.linalg.norm(d, axis=-1)
    ax = np.abs(d).argmax(-1)
    sg = np.take_along_axis(d, ax[..., None], -1)[..., 0] > 0
    return np.where(m >= SEM.BAND["motion_static_m"], ax * 2 + (~sg), -1), m


def collect(pairs):
    U = {k: [] for k in ("seq", "pair", "limb_err", "limb_end_mm", "torso_err", "lvis", "tvis", "agree", "obs_dist", "f1", "f2", "f3",
                         "swap", "f5", "f5_ok", "lab_w_F1", "lab_g_F1", "lab_w_F2", "lab_g_F2", "lab_w_F3", "lab_g_F3",
                         "mot_w", "mot_g", "mot_mw", "mpjpe", "has_uv", "yaw_err_u", "pitch_w", "pitch_g")}
    for r in pairs:
        A = load_pair(r)
        ok = A["ok"]
        idx = np.where(ok)[0]
        if not len(idx):
            continue
        Pw, Pg = A["Pw"][idx], A["Pg"][idx]
        n = len(idx)
        U["seq"] += [r["sequence"]] * n
        U["pair"] += [r["pair"]] * n
        U["limb_err"].append(SEM.limb_error(Pw, Pg))
        U["limb_end_mm"].append(SEM.end_error_mm(Pw, Pg))
        U["torso_err"].append(SEM.torso_error(Pw, Pg))
        U["mpjpe"].append(1000 * np.linalg.norm(Pw - Pg, axis=-1).mean(-1))
        U["lvis"].append(SEM.limb_visible(A["kp"][idx], A["inside"][idx]))
        U["tvis"].append(SEM.torso_visible(A["kp"][idx], A["inside"][idx]))
        U["agree"].append(SEM.gt_obs_agree(A["uv"][idx], A["kp"][idx]) if A["has_uv"] else np.ones((n, 4), bool))
        U["obs_dist"].append(SEM.gt_obs_dist(A["uv"][idx], A["kp"][idx]) if A["has_uv"] else np.full((n, 4), np.nan))
        U["has_uv"].append(np.full(n, A["has_uv"]))
        U["f1"].append(SEM.f1_flag(Pw, Pg))
        U["f2"].append(SEM.f2_flag(Pw, Pg))
        f3, sw = SEM.f3_flag(Pw, Pg)
        U["f3"].append(f3)
        U["swap"].append(sw)
        ow, og = SEM.orientation(Pw), SEM.orientation(Pg)
        U["yaw_err_u"].append(np.abs(SEM.wrap(ow["yaw_upper"] - og["yaw_upper"])))
        U["pitch_w"].append(ow["pitch"])
        U["pitch_g"].append(og["pitch"])
        lw, lg = labels(Pw), labels(Pg)
        for k in ("F1", "F2", "F3"):
            U[f"lab_w_{k}"].append(lw[k])
            U[f"lab_g_{k}"].append(lg[k])
        # F5: frame t with t + DT valid in the same pair
        nxt = idx + DT
        okn = np.zeros(n, bool)
        okn[nxt < len(ok)] = ok[nxt[nxt < len(ok)]]
        f5 = np.zeros((n, 4), bool)
        mw = np.zeros((n, 4, 3))
        mg = np.zeros((n, 4, 3))
        if okn.any():
            j = idx[okn]
            f5[okn] = SEM.f5_flag(A["Pw"][j], A["Pw"][j + DT], A["Pg"][j], A["Pg"][j + DT])
            mw[okn] = SEM.end_body(A["Pw"][j + DT]) - SEM.end_body(A["Pw"][j])
            mg[okn] = SEM.end_body(A["Pg"][j + DT]) - SEM.end_body(A["Pg"][j])
        U["f5"].append(f5)
        U["f5_ok"].append(okn)
        cw, mmw = motion_cls(mw)
        cg, _ = motion_cls(mg)
        U["mot_w"].append(cw)
        U["mot_g"].append(cg)
        U["mot_mw"].append(mmw)
    out = {}
    for k, v in U.items():
        out[k] = np.asarray(v) if k in ("seq", "pair") else np.concatenate(v) if v else np.zeros(0)
    return out


def mode(a, axis=0):
    a = np.asarray(a)
    flat = a.reshape(a.shape[0], -1)
    m = []
    for c in range(flat.shape[1]):
        vals, cnt = np.unique(flat[:, c], return_counts=True)
        m.append(vals[cnt.argmax()])
    return np.asarray(m).reshape(a.shape[1:])


def prior_flags(U, P):
    """Frequency prior: the TRAIN-majority reference label per unit; flag when WHAM's label decisively disagrees with it."""
    f1 = ((U["lab_w_F1"] * P["F1"][None]) < 0).any(axis=(-1, -2))
    w = U["lab_w_F2"]
    f2 = (w[:, 0] != P["F2"][0]) | (w[:, 1] != P["F2"][1]) | ((w[:, 2] * P["F2"][2]) < 0) | ((w[:, 3] * P["F2"][3]) < 0)
    f3 = U["lab_w_F3"] != P["F3"][None]
    f5 = (U["mot_w"] != P["F5"][None]) & ((U["mot_mw"] >= SEM.BAND["motion_big_m"]) | (P["F5"][None] >= 0))
    return {"F1_placement": f1, "F2_orientation": f2, "F3_articulation": f3, "F5_motion": f5 & U["f5_ok"][:, None]}


def unit_sets(U):
    """Per family: flags, unit status, observable & GT-agree mask, valid-unit mask, sequence per unit (all flattened)."""
    nl = len(U["seq"])
    lst = SEM.status(U["limb_err"])
    tst = SEM.status(U["torso_err"])
    seq_l = np.repeat(U["seq"], 4)
    obs_l = (U["lvis"] & U["agree"]).ravel()
    out = {}
    for fam, fl in (("F1_placement", U["f1"]), ("F3_articulation", U["f3"])):
        out[fam] = {"flag": fl.ravel(), "st": lst.ravel(), "obs": obs_l, "valid": np.ones(nl * 4, bool), "seq": seq_l}
    out["F2_orientation"] = {"flag": U["f2"], "st": tst, "obs": U["tvis"], "valid": np.ones(nl, bool), "seq": U["seq"]}
    v5 = np.repeat(U["f5_ok"], 4)
    out["F5_motion"] = {"flag": U["f5"].ravel(), "st": lst.ravel(), "obs": obs_l, "valid": v5, "seq": seq_l}
    return out


def boot_ci(seq, fn, n=1000, seed=156):
    us = np.unique(seq)
    rng = np.random.default_rng(seed)
    pos = {s: np.where(seq == s)[0] for s in us}
    vals = []
    for _ in range(n):
        pick = rng.choice(us, len(us), replace=True)
        ix = np.concatenate([pos[s] for s in pick])
        v = fn(ix)
        if v is not None:
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None


def family_report(S, prior=None, ci=False):
    v = S["valid"]
    flag, st, obs, seq = S["flag"][v], S["st"][v], S["obs"][v], S["seq"][v]
    r = SEM.detection(flag, st, obs)
    err = st == 1
    r["flagged_erroneous_observable_frac"] = float((flag & err & obs).sum() / (flag & err).sum()) if (flag & err).sum() else None
    r["erroneous_observable_frac"] = float((err & obs).sum() / err.sum()) if err.sum() else None
    if ci:
        def S_(ix):
            e = st[ix] == 1
            return float((flag[ix] & e & obs[ix]).sum() / e.sum()) if e.sum() else None

        def FP(ix):
            nn = st[ix] == 0
            return float((flag[ix] & nn).sum() / nn.sum()) if nn.sum() else None

        def PR(ix):
            return float((flag[ix] & (st[ix] == 1)).sum() / flag[ix].sum()) if flag[ix].sum() else None
        r["ci"] = {"observable_catch": boot_ci(seq, S_), "fp_rate": boot_ci(seq, FP), "precision": boot_ci(seq, PR)}
    if prior is not None:
        pf = prior[v]
        r["prior"] = SEM.detection(pf, st, obs)
        r["oracle_minus_prior"] = {k: (r[k] - r["prior"][k]) if r[k] is not None and r["prior"][k] is not None else None
                                   for k in ("precision", "recall", "fp_rate", "observable_catch")}
    # error-size bins (limb / torso error, deg)
    e = None
    return r


def error_bins(S, err_deg):
    v = S["valid"]
    flag, e = S["flag"][v], err_deg[v]
    out = {}
    for lo, hi in ((0, 15), (15, 30), (30, 45), (45, 90), (90, 181)):
        m = (e >= lo) & (e < hi)
        out[f"{lo}-{hi}"] = {"units": int(m.sum()), "flag_rate": float(flag[m].mean()) if m.sum() else None}
    return out


def attribution(U):
    lst = SEM.status(U["limb_err"])
    err = lst == 1
    vis, agr = U["lvis"], U["agree"]
    tot = int(err.sum())
    a = {"limb_units": int(lst.size), "erroneous_limb_units": tot,
         "observable_and_gt_agree": int((err & vis & agr).sum()),
         "hard_to_observe": int((err & ~vis).sum()),
         "gt_observation_mismatch": int((err & vis & ~agr).sum())}
    a["fractions"] = {k: (a[k] / tot if tot else None) for k in ("observable_and_gt_agree", "hard_to_observe", "gt_observation_mismatch")}
    tst = SEM.status(U["torso_err"])
    a["torso_units"] = int(tst.size)
    a["erroneous_torso_units"] = int((tst == 1).sum())
    a["torso_erroneous_hard_to_observe"] = int(((tst == 1) & ~U["tvis"]).sum())
    a["limb_swap_units"] = int(U["swap"].sum())
    return a


def distribution(U):
    le, te = U["limb_err"], U["torso_err"]
    q = lambda x: {k: float(np.percentile(x, p)) for k, p in (("median", 50), ("p90", 90), ("p99", 99))} | {"mean": float(np.mean(x))}
    out = {"frames": int(len(te)), "sequences": int(len(np.unique(U["seq"]))), "mpjpe_mm": q(U["mpjpe"]), "torso_err_deg": q(te),
           "limb_err_deg": {n: q(le[:, k]) for k, n in enumerate(SEM.LIMB_NAMES)},
           "limb_end_err_mm": {n: q(U["limb_end_mm"][:, k]) for k, n in enumerate(SEM.LIMB_NAMES)},
           "erroneous_rate": {n: float((le[:, k] >= SEM.ERR_DEG).mean()) for k, n in enumerate(SEM.LIMB_NAMES)} | {"torso": float((te >= SEM.ERR_DEG).mean())},
           "normal_rate": {n: float((le[:, k] < SEM.NORMAL_DEG).mean()) for k, n in enumerate(SEM.LIMB_NAMES)} | {"torso": float((te < SEM.NORMAL_DEG).mean())},
           "frame_any_erroneous": float(((le >= SEM.ERR_DEG).any(-1) | (te >= SEM.ERR_DEG)).mean()),
           "gt_obs_dist_median": float(np.nanmedian(U["obs_dist"])) if np.isfinite(U["obs_dist"]).any() else None,
           "gt_obs_dist_p90": float(np.nanpercentile(U["obs_dist"], 90)) if np.isfinite(U["obs_dist"]).any() else None}
    out["per_sequence"] = {s: {"frames": int((U["seq"] == s).sum()),
                               "limb_erroneous_rate": float((le[U["seq"] == s] >= SEM.ERR_DEG).mean()),
                               "torso_erroneous_rate": float((te[U["seq"] == s] >= SEM.ERR_DEG).mean())} for s in np.unique(U["seq"])}
    return out


def frame_level(U):
    """Frame flagged if any family unit is flagged; frame erroneous if any limb / torso unit is erroneous, normal if all normal."""
    le, te = U["limb_err"], U["torso_err"]
    st = np.where((le >= SEM.ERR_DEG).any(-1) | (te >= SEM.ERR_DEG), 1, np.where((le < SEM.NORMAL_DEG).all(-1) & (te < SEM.NORMAL_DEG), 0, -1))
    fl = {"F1_placement": U["f1"].any(-1), "F2_orientation": U["f2"], "F3_articulation": U["f3"].any(-1), "F5_motion": U["f5"].any(-1)}
    return {k: SEM.detection(v, st) for k, v in fl.items()}


def select(rep, pooled_key, val_key, rule):
    cands = {}
    for fam in SEM.FAMILIES:
        p, v = rep[pooled_key]["families"][fam], rep[val_key]["families"][fam]
        elig = (p["fp_rate"] is not None and p["fp_rate"] <= rule["max_fp"] and p["precision"] is not None and p["precision"] >= rule["min_precision"])
        cands[fam] = {"eligible": bool(elig), "S": p["observable_catch"], "fp": p["fp_rate"], "precision": p["precision"],
                      "val_S": v["observable_catch"], "val_fp": v["fp_rate"], "val_precision": v["precision"]}
    el = {k: c for k, c in cands.items() if c["eligible"] and c["S"] is not None}
    sel = max(el, key=lambda k: el[k]["S"]) if el else None
    gate = None
    if sel:
        c = cands[sel]
        gate = bool(c["S"] >= rule["min_S"] and c["val_S"] is not None and c["val_S"] >= rule["min_val_S"]
                    and c["val_precision"] is not None and c["val_precision"] >= rule["min_precision"]
                    and c["val_fp"] is not None and c["val_fp"] <= rule["max_fp"])
    return {"candidates": cands, "selected": sel, "oracle_gate_pass": gate, "rule": rule}


RULE = {"max_fp": 0.05, "min_precision": 0.5, "min_S": 0.15, "min_val_S": 0.10}


def cmd_census(a):
    roles = a.roles.split(",")
    allp = [r for r in pair_index() if r["role"] in roles]
    rep = {"schema": "animcv.w156.census.v1", "roles": roles, "rule": RULE, "not_evaluated": SEM.NOT_EVALUATED, "band": SEM.BAND}
    groups = {r: [p for p in allp if p["role"] == r] for r in roles}
    if len(roles) > 1:
        groups["+".join(roles)] = allp
    prior = None
    for name, ps in groups.items():
        U = collect(ps)
        if prior is None and "TRAIN_ADAPT" in roles:
            T = collect([p for p in allp if p["role"] == "TRAIN_ADAPT"])
            prior = {"F1": mode(T["lab_g_F1"]), "F2": mode(T["lab_g_F2"]), "F3": mode(T["lab_g_F3"]), "F5": mode(T["mot_g"][T["f5_ok"]])}
            rep["prior_labels"] = {k: v.tolist() for k, v in prior.items()}
        elif prior is None and a.prior:
            prior = {k: np.asarray(v) for k, v in json.loads(Path(a.prior).read_text())["prior_labels"].items()}
        PF = prior_flags(U, prior)
        S = unit_sets(U)
        fams = {}
        for fam in SEM.FAMILIES:
            pf = PF[fam].ravel() if PF[fam].ndim > 1 else PF[fam]
            fams[fam] = family_report(S[fam], pf, ci=a.ci and "+" in name or a.ci and len(roles) == 1)
            fams[fam]["error_bins"] = error_bins(S[fam], (U["torso_err"] if fam == "F2_orientation" else U["limb_err"].ravel()))
        rep[name] = {"pairs": len(ps), "distribution": distribution(U), "attribution": attribution(U), "families": fams,
                     "frame_level": frame_level(U)}
        print(name, len(ps), {f: (round(fams[f]["observable_catch"] or 0, 3), round(fams[f]["precision"] or 0, 3),
                                  round(fams[f]["fp_rate"] or 0, 3)) for f in SEM.FAMILIES}, flush=True)
    if "TRAIN_ADAPT" in roles and "VAL_SELECT" in roles:
        rep["selection"] = select(rep, "TRAIN_ADAPT+VAL_SELECT", "VAL_SELECT", RULE)
        print(json.dumps(rep["selection"], indent=1))
    Path(a.out).write_text(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("census")
    c.add_argument("--roles", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--prior", default=None)
    c.add_argument("--ci", action="store_true")
    a = ap.parse_args()
    {"census": cmd_census}[a.cmd](a)


if __name__ == "__main__":
    main()
