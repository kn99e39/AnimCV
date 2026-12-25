"""Does a trained checkpoint use its evidence?  (declaration amendment A4, pilot criterion)

    python w161_evidence_use.py --ckpt pilot/pretrain_NOR_s0.pt [more ...] --set amass|tdpw [--n 160]

Fixed windows of AMASS HOLDOUT (synthetic evidence, primary) or 3DPW TRAIN (real evidence, synthetic init, descriptive).
Neither VAL_SELECT nor TEST is read.  Gain = hand error with the evidence zeroed minus hand error with the evidence (cm,
thorax frame, paired per window); 95 % CI from a bootstrap over source files.  Writes W/results/evidence_use_<set>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w161_common as C  # noqa: E402
import w161_eval as EV  # noqa: E402
import w161_geom as G  # noqa: E402
import w161_synth as SY  # noqa: E402

GAIN_CM = 2.0
_DS = {}


def dataset(name):
    if name not in _DS:
        SY.dropout = lambda *a, **k: None
        E = SY.Engine(use_depth=True, contamination=False, occlusion=True)
        if name == "amass":
            _DS[name] = SY.AmassSynth("holdout", E)
        else:
            _DS[name] = SY.Real3DPW("train", sorted({f.stem.split("__a")[0] for f in (SY.S / "train").glob("*.npz")}), E, False)
    return _DS[name]


def sample(arg):
    name, i = arg
    ds = dataset(name)
    r = np.random.default_rng(500 + i)
    w = int(r.integers(len(ds)))
    return int(ds.windows[w][0]), ds.item(w, r)


def terms(R, it):
    """hand error (cm, thorax frame), root rotation error, mean joint rotation error (deg)."""
    P = EV.thorax_frame_points(R, *(it[k].astype(float) for k in ("jrest_init", "lmv_init", "lmw_init")))
    Rg = EV.rot6d_np(it["gt6d"])
    _, Gm = G.fk_local(Rg, it["jrest_gt"].astype(float))
    gh = np.einsum("tji,tkj->tki", Gm[:, 9], it["gtlm"][:, 2:4] - it["gtpos"][:, 9][:, None])
    v = it["valid"] > 0
    ang = np.degrees(G.geodesic(R[:, :22], Rg[:, :22]))
    return [np.linalg.norm(P["hand"] - gh, axis=-1)[v].mean() * 100, ang[v, 0].mean(), ang[v, 1:].mean()]


def cluster_ci(gain, src, n=10000, seed=161):
    """mean over windows, percentile CI from resampling source files with all their windows."""
    u, g = np.unique(src, return_inverse=True)
    s, c = np.bincount(g, gain), np.bincount(g)
    d = np.random.default_rng(seed).integers(0, len(u), (n, len(u)))
    b = s[d].sum(1) / c[d].sum(1)
    return {"mean": float(np.mean(gain)), "ci": [float(x) for x in np.percentile(b, [2.5, 97.5])], "n_windows": len(gain), "n_files": len(u)}


def main():
    import torch
    from w161_model import RGM
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--set", default="amass", choices=("amass", "tdpw"))
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        got = list(ex.map(sample, [(a.set, i) for i in range(a.n)], chunksize=8))
    src, items = np.array([g[0] for g in got]), [g[1] for g in got]
    f = C.W / f"results/evidence_use_{a.set}.json"
    out = json.loads(f.read_text()) if f.exists() else {}
    out["init"] = np.mean([terms(EV.rot6d_np(it["init6d"]), it) for it in items], 0).tolist()
    dev = torch.device("cuda")
    for c in a.ckpt:
        ck = torch.load(C.W / c, map_location=dev, weights_only=False)
        m = RGM(ck["arm"]).to(dev).eval()
        m.load_state_dict(ck["model"])
        res = {}
        for cond in ("normal", "evidence_zeroed", "init_removed"):
            rows = []
            for it in items:
                b = dict(it)
                if cond == "evidence_zeroed":
                    b["ev"] = np.zeros_like(it["ev"])
                if cond == "init_removed":
                    av = np.zeros_like(it["avail"])
                    R0 = G.slerp_fill(EV.rot6d_np(it["init6d"]), av > 0)
                    P, _ = G.fk_local(R0, it["jrest_init"].astype(float))
                    b.update(avail=av, init6d=G.rot_to_6d(R0).astype(np.float32), initpos=P.astype(np.float32))
                rows.append(terms(EV._fwd(m, b, dev), it))
            res[cond] = np.array(rows)
        gain = cluster_ci(res["evidence_zeroed"][:, 0] - res["normal"][:, 0], src)
        out[c] = {**{k: v.mean(0).tolist() for k, v in res.items()}, "evidence_gain_cm": gain,
                  "criterion_met": bool(gain["mean"] >= GAIN_CM and gain["ci"][0] > 0)}
        print(c, json.dumps(out[c]), flush=True)
    f.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
