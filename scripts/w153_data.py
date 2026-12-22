"""W153 Stage 0 data (vislab70 WHAM env, CPU).  Reuses the W152 paired arrays (same populations, splits, crops);
adds the reference image-space labels and a label / observability census.  Restricted data stays on the server.

  uv       per pair: reference joints projected with the official 3DPW intrinsics into the crop frame ([-1, 1]).
  plan     the static and temporal sample lists of every population (deterministic rules below).
  census   label counts, class balance, decisiveness, joint / sequence coverage and observability strata.

Sample rules (declared): static = every sample-valid frame (TRAIN_ADAPT, VAL_SELECT, EVAL_FRESH) / every 2nd
(HIST_DEV); temporal = (t, t + 8) with both frames sample-valid in the same pair, every 2nd t (TRAIN_ADAPT) / every t
(VAL_SELECT, EVAL_FRESH); HIST_DEV static only.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]

import w152_geometry as GEO  # noqa: E402
import w153_relations as REL  # noqa: E402

RAW = Path("/ssd/nd/animcv-data/datasets/3dpw")
W152 = Path("/ssd/nd/animcv-w152")


def pairs():
    out = []
    for root in (W152 / "data", W152 / "data_hist"):
        for p in json.loads((root / "index.json").read_text())["pairs"]:
            if p["samples"] > 0:
                out.append(dict(p, root=str(root)))
    return out


def cmd_uv(a):
    import w146b_core as core
    split = {k: v["split"] for k, v in json.loads((W152 / "plan/population.json").read_text())["sequence_meta"].items()}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    refs = {}
    worst = 0.0
    for p in pairs():
        seq = p["sequence"]
        if seq not in refs:
            refs[seq] = core.Reference3DPW(RAW / "sequenceFiles" / split[seq] / f"{seq}.pkl")
        ref = refs[seq]
        z = np.load(Path(p["root"]) / f"{p['pair']}.npz")
        fr = z["native_frame"]
        A = ref.actors[p["actor"]]
        n = len(A["valid"])
        jcv = np.stack([A["jcv"][f] if f < n else np.full((24, 3), np.nan) for f in fr])
        uv = REL.project_crop(jcv, ref.K, z["bbox"])
        v = z["sample_valid"]
        worst = max(worst, float(np.abs((jcv - jcv[:, :1])[v] - z["ref_rr"][v]).max()))
        np.savez(out / f"{p['pair']}.npz", uv=uv.astype(np.float32))
    (out / "uv.json").write_text(json.dumps({"pairs": len(pairs()), "ref_rr_vs_jcv_max_m": worst}) + "\n")
    print("ref_rr vs jcv", worst)


def plan_samples(p, z):
    v = np.where(z["sample_valid"])[0]
    role = p["role"]
    st = v[::2] if role == "HIST_DEV" else v
    vs = set(v.tolist())
    tt = [] if role == "HIST_DEV" else [t for t in v if t + REL.DELTA_T in vs]
    if role == "TRAIN_ADAPT":
        tt = tt[::2]
    return [int(t) for t in st], [int(t) for t in tt]


def far(ts, t):
    ts = np.asarray(ts)
    c = ts[np.abs(ts - t) >= 45]
    if len(c) == 0:
        return None
    tgt = t + 75 if t + 75 <= ts.max() else t - 75
    return int(c[np.argmin(np.abs(c - tgt))])


def cmd_plan(a):
    rows = []
    for p in pairs():
        z = np.load(Path(p["root"]) / f"{p['pair']}.npz")
        st, tt = plan_samples(p, z)
        rows.append({"pair": p["pair"], "root": p["root"], "role": p["role"], "sequence": p["sequence"], "static": st, "temporal": tt,
                     "far": {str(t): far(st, t) for t in st}})
    Path(a.out).write_text(json.dumps({"schema": "animcv_w153_samples_v1", "delta_t": REL.DELTA_T, "pairs": rows}) + "\n")
    for r in ("TRAIN_ADAPT", "VAL_SELECT", "EVAL_FRESH", "HIST_DEV"):
        rr = [x for x in rows if x["role"] == r]
        print(r, len(rr), sum(len(x["static"]) for x in rr), sum(len(x["temporal"]) for x in rr), len({x["sequence"] for x in rr}))


def cmd_census(a):
    plan = json.loads(Path(a.samples).read_text())
    uvdir = Path(a.uv)
    rep = {}
    for role in ("TRAIN_ADAPT", "VAL_SELECT", "EVAL_FRESH", "HIST_DEV"):
        S, T, U, seqs = [], [], [], []
        for x in plan["pairs"]:
            if x["role"] != role:
                continue
            z = np.load(Path(x["root"]) / f"{x['pair']}.npz")
            uv = np.load(uvdir / f"{x['pair']}.npz")["uv"]
            P = z["ref_rr"]
            S.append(REL.static(P[x["static"]]))
            U.append(uv[x["static"]])
            seqs += [x["sequence"]] * len(x["static"])
            if x["temporal"]:
                t = np.array(x["temporal"])
                T.append(REL.temporal(P[t], P[t + REL.DELTA_T]))
        cat = lambda L, k: np.concatenate([d[k] for d in L])  # noqa: E731
        s = {k: cat(S, k) for k in S[0]}
        uv = np.concatenate(U)
        r = {"static_samples": int(len(uv)), "sequences": len(set(seqs))}
        bt = REL.binary_targets(s)
        for k, (y, m) in bt.items():
            r[k] = {"labels": int(y.size), "decisive_frac": float(m.mean()), "positive_rate_decisive": float(y[m].mean()),
                    "min_label_positive_rate": float(np.nanmin(np.where(m.sum(0) > 0, (y & m).sum(0) / np.maximum(m.sum(0), 1), np.nan))),
                    "max_label_positive_rate": float(np.nanmax(np.where(m.sum(0) > 0, (y & m).sum(0) / np.maximum(m.sum(0), 1), np.nan)))}
        dm = np.abs(s["depth"])
        r["depth_bands"] = {"boundary_lt5cm": float((dm < 0.05).mean()), "moderate_5_15cm": float(((dm >= 0.05) & (dm < 0.15)).mean()),
                            "clear_ge15cm": float((dm >= 0.15).mean()),
                            "collapsed_2d_clear_depth": float(((s["hv_sep"] < REL.BAND["collapsed_2d_m"]) & (dm >= 0.15)).mean())}
        out_crop = (np.abs(uv) > 1).any(-1)
        r["uv_outside_crop_joint_frac"] = float(out_crop.mean())
        r["uv_outside_crop_per_joint"] = {REL.NAMES[j]: float(out_crop[:, j].mean()) for j in range(24)}
        r["flex_deg_mean"] = {n: float(v) for n, v in zip(REL.FLEX_NAMES, s["flex"].mean(0))}
        if T:
            t = {k: cat(T, k) for k in T[0]}
            r["temporal_samples"] = int(len(t["dchange"]))
            for k in ("dchange", "flexchange"):
                band = REL.BAND["dchange"] if k == "dchange" else REL.BAND["flexchange_deg"]
                m = np.abs(t[k]) >= band
                r[k] = {"decisive_frac": float(m.mean()), "positive_rate_decisive": float((t[k] > 0)[m].mean())}
            mc = t["motion"]
            r["motion"] = {"moving_frac": float((mc >= 0).mean()), "class_freq": np.bincount(mc[mc >= 0], minlength=6).tolist()}
        rep[role] = r
        print(role, json.dumps({k: r[k] for k in ("static_samples", "sequences")}), flush=True)
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("uv")
    p.add_argument("--out", required=True)
    p = sp.add_parser("plan")
    p.add_argument("--out", required=True)
    p = sp.add_parser("census")
    p.add_argument("--samples", required=True)
    p.add_argument("--uv", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"uv": cmd_uv, "plan": cmd_plan, "census": cmd_census}[a.cmd](a)


if __name__ == "__main__":
    main()
