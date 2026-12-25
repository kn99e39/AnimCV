"""W162 Task 1 C, rig stage: does retargeting or relation realisation add jitter?  Local CPU, stored W161 rig inputs, unchanged BaseRig path.

    python scripts/w162_rigjitter.py        -> result/w162/results/attrib_rigjitter.json

Signal: hand centre relative to the thorax point in armature axes, divided by the arm length of its own skeleton, so source motion and rig are comparable.
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
METHODS = (("GT", "gt"), ("WHAM", "st"), ("FULL_s0", "full0"))


def band(x, lo, hi):
    x = x - x.mean(0)
    w = np.hanning(len(x))[:, None]
    F = np.fft.rfft(x * w, axis=0) / np.sqrt((w ** 2).sum() * len(x) / 2)
    f = np.fft.rfftfreq(len(x), 1 / 30.0)
    m = (f >= lo) & (f < hi)
    return float((np.abs(F[m]) ** 2).sum())


def stats(x, runs):
    n = sum(e - s for s, e in runs)
    j = sum(np.linalg.norm(np.diff(x[s:e], 3, axis=0), axis=-1).mean() * 27000 * (e - s) for s, e in runs) / n
    h = sum(band(x[s:e], 5, 15.1) * (e - s) for s, e in runs) / n
    return [float(j), float(h)]


def one(f):
    import w161_rig as R
    from hmr_native.chain import chain_transfer
    z = dict(np.load(f))
    tgt, A = R.L6.rig_target()
    ok = z["valid"].astype(bool) & z["st_avail"].astype(bool)
    idx = np.flatnonzero(ok)
    cut = np.flatnonzero(np.diff(idx) != 1) + 1
    runs = [(s, e) for s, e in zip(np.r_[0, cut], np.r_[cut, len(idx)]) if e - s >= 45]
    if not runs:
        return f.stem, None
    out = {}
    for name, pre in METHODS:
        st = R.build_state(z, pre, idx, name)
        src = R.source_of(st, z, pre, idx, A)
        res = chain_transfer(st, tgt.rig, A, R.L6.PROFILE)
        b0 = R.L6.basis_of(dict(res.values))
        stage = {"A0": b0, "A1": R.C6.realize(tgt, b0, R.C6.source_relations(src, tgt), src.frac)[0]}
        if pre.startswith("full"):
            stage["A1L"] = R.C6.realize(tgt, b0, R.adapter_relations(src, tgt, z[f"{pre}_rel"][idx]), src.frac)[0]
        v = []
        for h in ("l", "r"):
            v.append(stats((src.points[f"hand_c_{h}"] - src.points["thorax"]) / src.scale[f"wrist_{h}"].mean(), runs))
        out[f"{name}|source"] = np.mean(v, 0).tolist()
        for s, b in stage.items():
            P, H, _ = R.L6.fk(tgt.rig, b, len(idx))
            L = tgt.landmarks(P, H, src.frac)
            out[f"{name}|{s}"] = np.mean([stats((L[f"hand_c_{h}"] - L["thorax"]) / tgt.limb_len(f"wrist_{h}"), runs) for h in ("l", "r")], 0).tolist()
    return f.stem, out


def main():
    import w161_rig as R
    fs = [f for f in sorted(R.IN.glob("*.npz")) if f.stem.split("__a")[0] in R.TEST_U]
    with Pool(6) as p:
        rows = [r for r in p.map(one, fs, chunksize=1) if r[1]]
    per = {}
    for n, o in rows:
        per.setdefault(n.split("__a")[0], []).append(o)
    keys = list(rows[0][1])
    tab = {k: {s: np.mean([o[k] for o in v], 0) for s, v in per.items()} for k in keys}
    rng = np.random.default_rng(162)
    seqs = sorted(per)
    B = rng.integers(0, len(seqs), (10000, len(seqs)))
    out = {"units": "arm lengths / s^3 (jerk); arm lengths^2 in 5-15 Hz (hf)", "n_seq": len(seqs), "values": {k: dict(zip(("jerk", "hf"), np.mean(list(v.values()), 0).tolist())) for k, v in tab.items()}, "ratios": {}}

    def ratio(a, b):
        r = {}
        for i, q in enumerate(("jerk", "hf")):
            d = np.log(np.array([tab[a][s][i] / tab[b][s][i] for s in seqs]))
            m = d[B].mean(1)
            r[q] = {"ratio": float(np.exp(d.mean())), "ci": np.exp(np.percentile(m, [2.5, 97.5])).round(3).tolist()}
        out["ratios"][f"{a} / {b}"] = r
    for n, _ in METHODS:
        ratio(f"{n}|A0", f"{n}|source")
        ratio(f"{n}|A1", f"{n}|A0")
    ratio("FULL_s0|A1L", "FULL_s0|A0")
    ratio("FULL_s0|source", "WHAM|source")
    ratio("FULL_s0|A1L", "WHAM|A0")
    fn = ROOT / "result/w162/results/attrib_rigjitter.json"
    fn.parent.mkdir(parents=True, exist_ok=True)
    fn.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["values"]))
    for k, v in out["ratios"].items():
        print(k, {q: (round(x["ratio"], 2), x["ci"]) for q, x in v.items()})


if __name__ == "__main__":
    main()
