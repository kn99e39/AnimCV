#!/usr/bin/env python3
"""W161 rig stage (local Windows CPU; declaration rig_adapter and endpoint F1).

Path (unchanged W159 / W160 machinery, unchanged BaseRig asset):
  state (hmr_native.state.build from the exported arrays) -> chain_transfer('full_chain', polar) = A0
  -> w160_core.realize with relations from
       A1   proximity weights (W160 source_relations)
       A1L  learned coupling probabilities (FULL relation head; Gaussian sigma 2 frames, other-hand cap 0.9,
            own-root weight max(1 - sum p, 0.05); realize renormalises)
       A1G  GT relation labels as weights (oracle labels)
Methods: WHAM (stitched) A0 / A1; FULL A0 / A1 / A1L / A1G (each seed); GT oracle A1.
Metric (W160): relation offset deviation vs the GT source on GT-active frames (normalised distance < ACTIVE_NORM),
hand pairs; per-sequence mean -> sequence-cluster bootstrap.  Validity V1-V4 per run (V5/V6 in the Blender stage).

    python scripts/w161_rig.py run       -> result/w161/rig/metrics.json (+ per-run deviations)
    python scripts/w161_rig.py summary   -> result/w161/rig/summary.json (H_F contrasts, validity)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from hmr_native import state as S  # noqa: E402
from hmr_native.skeleton import SMPL24  # noqa: E402

import w160_core as C6  # noqa: E402
import w160_local as L6  # noqa: E402

IN = ROOT / "result/w161/rig_inputs"
OUT = ROOT / "result/w161/rig"
CLASSES = tuple(f"{h}:{r}" for h in ("L", "R") for r in ("face", "head", "neck", "own_shoulder", "other_shoulder", "chest", "other_hand"))
TEST_U = ("downtown_arguing_00", "downtown_car_00", "downtown_downstairs_00", "downtown_enterShop_00", "downtown_runForBus_00",
          "downtown_stairs_00", "downtown_upstairs_00", "downtown_walkUphill_00", "downtown_warmWelcome_00",
          "downtown_weeklyMarket_00", "downtown_windowShopping_00", "flat_guitar_01", "outdoors_fencing_01")
SIDE = {"wrist_l": "L", "wrist_r": "R"}
REF = {"wrist_l": {"face": "face", "head": "head_c", "neck": "neck", "own_shoulder": "shoulder_l", "other_shoulder": "shoulder_r",
                   "chest": "thorax", "other_hand": "wrist_r"},
       "wrist_r": {"face": "face", "head": "head_c", "neck": "neck", "own_shoulder": "shoulder_r", "other_shoulder": "shoulder_l",
                   "chest": "thorax", "other_hand": "wrist_l"}}
LM_NAMES = ("face", "head_c", "hand_c_l", "hand_c_r")


def smooth(p, sigma=2.0):
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(p, ((r, r), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, j], k, mode="valid") for j in range(p.shape[1])], 1)


def adapter_relations(src, tgt, P, smooth_sigma=2.0, cap_other=0.9, floor=0.05):
    """Learned (or label) coupling probabilities P (T,14) -> W160 Relation objects for both wrists."""
    P = np.clip(np.nan_to_num(np.asarray(P, float)), 0.0, 1.0)
    if smooth_sigma:
        P = smooth(P, smooth_sigma)
    rels = []
    for e in ("wrist_l", "wrist_r"):
        h = SIDE[e]
        cols = [i for i, c in enumerate(CLASSES) if c.startswith(h + ":")]
        es = src.points[e]
        k = tgt.limb_len(e) / src.scale[e]
        ps = {}
        for i in cols:
            ref = CLASSES[i].split(":")[1]
            w = P[:, i].copy()
            if ref == "other_hand":
                w = np.minimum(w, cap_other)
            ps[ref] = w
        tot = np.sum(list(ps.values()), 0)
        root = C6.EFFECTORS[e]["refs"][0]
        rels.append(C6.Relation(e, root, k[:, None] * (es - src.points[root]), np.maximum(1.0 - tot, floor), "adapter_own_root"))
        for ref, w in ps.items():
            name = REF[e][ref]
            rels.append(C6.Relation(e, name, k[:, None] * (es - src.points[name]), w, "adapter_learned"))
    return rels


def build_state(z, pre, idx, tag):
    fs = {k: S.field_status(True, "DERIVED", tag) for k in ("root_orientation", "local_rotation", "joints", "translation")}
    fs["global_rotation"] = S.field_status(True, "DERIVED")
    fs["rest_offsets"] = S.field_status(True, "DERIVED", "W161 SMPL-H flat-hand body (SMPL-24 regressor)")
    J = z[f"{pre}_joints"][idx]
    rest = np.broadcast_to(z[f"{pre}_rest"], (len(idx), 24, 3)).copy()
    return S.build(skeleton=SMPL24, source={"w161": tag}, subject={}, fps=30.0, frames=z["frames"][idx], root=z[f"{pre}_root"][idx],
                   local=z[f"{pre}_local"][idx], joints=J, rest_offsets=rest, translation=J[:, 0],
                   coordinates={"root": "camera_cv", "joints": "camera_cv"}, field_status_=fs, provenance={"batch": "W161"})


def source_of(st, z, pre, idx, A):
    lm = z[f"{pre}_lm"][idx]
    return C6.source_from_state(st, A, {n: lm[:, i] for i, n in enumerate(LM_NAMES)})


def hand_dev(gsrc, L, tgt):
    """-> (n, n_pairs) offset deviation with NaN where the GT pair is not active, pair names."""
    rel = C6.relation_metrics(gsrc, L, tgt, L6.HAND_PAIRS + C6.SURFACE_PAIRS)      # wrist pairs (W160 primary) + hand-centre pairs
    names = list(rel)
    D = np.stack([np.where(rel[k]["active"], rel[k]["offset_dev"], np.nan) for k in names], 1)
    return D, names


def run_one(z, tgt, A, rig, methods):
    from hmr_native.chain import chain_transfer
    valid = z["valid"].astype(bool)
    out = {}
    for name, (pre, avail, P) in methods.items():
        idx = np.where(valid & avail)[0]
        if len(idx) < 10:
            continue
        gst = build_state(z, "gt", idx, "gt")
        gsrc = source_of(gst, z, "gt", idx, A)
        st = build_state(z, pre, idx, name)
        src = source_of(st, z, pre, idx, A)
        res = chain_transfer(st, rig, A, L6.PROFILE)
        b0 = L6.basis_of({("__object__" if k == "__object__" else k): v for k, v in res.values.items()})
        runs = {"A0": (b0, None)}
        runs["A1"] = C6.realize(tgt, b0, C6.source_relations(src, tgt), src.frac)
        if P is not None:
            runs["A1L"] = C6.realize(tgt, b0, adapter_relations(src, tgt, P[idx]), src.frac)
        if name != "GT":
            runs["A1G"] = C6.realize(tgt, b0, adapter_relations(src, tgt, z["active"][idx].astype(float), smooth_sigma=0), src.frac)
        for rn, (basis, rep) in runs.items():
            Pk, H, Tl = L6.fk(rig, basis, len(idx))
            L = tgt.landmarks(Pk, H, gsrc.frac)
            D, names = hand_dev(gsrc, L, tgt)
            v = {"frames": idx, "dev": D.astype(np.float32), "pairs": names}
            v["V1_bone_length_max_rel"] = float(max(np.abs(np.linalg.norm(Tl[n] - H[n], axis=-1) / bb["len"] - 1).max()
                                                    for n, bb in rig.bones.items() if bb["len"] > 0))
            v["V3_orthonormal_max"] = float(max(np.abs(R @ np.swapaxes(R, -1, -2) - np.eye(3)).max() for R in basis.values()))
            if rep is not None:
                changed = {bb for e in C6.EFFECTORS for bb in C6.EFFECTORS[e]["chain"]}
                v["V2_unchanged_exact"] = bool(all(np.array_equal(basis[k], b0[k]) for k in b0 if k not in changed))
                ok = {e: rep["status"][e] == 0 for e in rep["status"]}
                v["V4_solved_residual_max"] = float(max(rep["effector_residual"][e][ok[e]].max() if ok[e].any() else 0.0 for e in ok))
                v["status_unreachable_share"] = float(np.mean([((s & C6.STATUS["UNREACHABLE"]) > 0).mean() for s in rep["status"].values()]))
            out[f"{name}|{rn}"] = v
    return out


def cmd_run(a):
    tgt, A = L6.rig_target()
    rig = tgt.rig
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"schema": "animcv_w161_rig_v1", "sequences": {}}
    t0 = time.time()
    for f in sorted(IN.glob("*.npz")):
        seq = f.stem.split("__a")[0]
        if a.seqs and seq not in a.seqs:
            continue
        z = dict(np.load(f))
        methods = {"GT": ("gt", np.ones(len(z["valid"]), bool), None),
                   "WHAM": ("st", z["st_avail"].astype(bool), None)}
        for s in (0, 1, 2):
            if f"full{s}_root" in z:
                methods[f"FULL_s{s}"] = (f"full{s}", np.ones(len(z["valid"]), bool), z[f"full{s}_rel"])
        r = run_one(z, tgt, A, rig, methods)
        (OUT / "runs").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / "runs" / f"{f.stem}.npz", **{f"{k}|frames": v["frames"] for k, v in r.items()},
                            **{f"{k}|dev": v["dev"] for k, v in r.items()}, pairs=np.array(next(iter(r.values()))["pairs"]))
        res["sequences"].setdefault(seq, {})[f.stem] = {k: {kk: vv for kk, vv in v.items() if kk not in ("frames", "dev", "pairs")} for k, v in r.items()}
        print(f.stem, {k: round(float(np.nanmean(v["dev"])), 4) if np.isfinite(v["dev"]).any() else None for k, v in r.items()},
              round(time.time() - t0), flush=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=1))


def cmd_summary(a):
    """H_F (declared): wrist pairs (W160 primary), GT-active pair-frames on frames where WHAM and FULL both exist, pooled per
    sequence, FULL averaged over 3 seeds; paired sequence bootstrap.  Percent of arm length."""
    own = {"wrist_l|shoulder_l", "wrist_r|shoulder_r"}
    met = json.loads((OUT / "metrics.json").read_text())
    out = {"unit": "percent of arm length; relation offset deviation from the GT source on GT-active frames", "strata": {}}

    def ci(d, n=10000):
        d = np.asarray(d, float)
        d = d[np.isfinite(d)]
        if len(d) < 2:
            return {"mean": float(d.mean()) if len(d) else None, "ci": None, "n_seq": len(d)}
        b = d[np.random.default_rng(161).integers(0, len(d), (n, len(d)))].mean(1)
        return {"mean": float(d.mean()), "ci": [float(x) for x in np.percentile(b, [2.5, 97.5])], "n_seq": len(d)}

    for stratum, seqs in (("TEST_U", TEST_U), ("TEST_I", sorted(set(met["sequences"]) - set(TEST_U)))):
        tab, frames = {}, {}
        for seq in seqs:
            pool = {}
            for f in sorted((OUT / "runs").glob(f"{seq}__a*.npz")):
                z = np.load(f)
                pairs = [str(p) for p in z["pairs"]]
                runs = sorted({k.split("|dev")[0] for k in z.files if k.endswith("|dev")})
                if "WHAM|A0" not in runs:
                    continue
                common = set(z["WHAM|A0|frames"].tolist())
                for r in runs:
                    common &= set(z[f"{r}|frames"].tolist())
                common = np.array(sorted(common))
                n_w = len(L6.HAND_PAIRS)
                fam = {"wrist": list(range(n_w)), "own_shoulder": [i for i in range(n_w) if pairs[i] in own],
                       "other_wrist": [i for i in range(n_w) if pairs[i] not in own], "hand_centre": list(range(n_w, len(pairs)))}
                for r in runs:
                    D = z[f"{r}|dev"][np.searchsorted(z[f"{r}|frames"], common)] * 100
                    for k, cols in fam.items():
                        v = D[:, cols]
                        pool.setdefault((r, k), []).append(v[np.isfinite(v)])
                    if r == "WHAM|A0":
                        frames[seq] = frames.get(seq, 0) + int(np.isfinite(D[:, fam["wrist"]]).any(1).sum())
            for key, v in pool.items():
                v = np.concatenate(v)
                tab.setdefault(key, {})[seq] = float(v.mean()) if len(v) else np.nan

        def row(m, k):
            if m.startswith("FULL|"):
                return np.mean([row(f"FULL_s{s}|{m[5:]}", k) for s in (0, 1, 2)], 0)
            return np.array([tab.get((m, k), {}).get(s, np.nan) for s in seqs])
        res = {"relation_active_frames": frames, "means": {}, "contrasts": {}}
        methods = ("WHAM|A0", "WHAM|A1", "WHAM|A1G", "FULL|A0", "FULL|A1", "FULL|A1L", "FULL|A1G", "GT|A0", "GT|A1")
        for k in ("wrist", "own_shoulder", "other_wrist", "hand_centre"):
            res["means"][k] = {m: ci(row(m, k)) for m in methods}
            res["contrasts"][k] = {}
            for x, y in (("FULL|A1L", "WHAM|A0"), ("FULL|A1L", "WHAM|A1"), ("FULL|A1L", "FULL|A0"), ("FULL|A1L", "FULL|A1"), ("FULL|A0", "WHAM|A0"),
                         ("WHAM|A1", "WHAM|A0"), ("FULL|A1G", "FULL|A1L")):
                c = ci(row(x, k) - row(y, k))
                if x.startswith("FULL"):
                    c["per_seed"] = [float(np.nanmean(row(x.replace("FULL", f"FULL_s{s}"), k) - row(y.replace("FULL", f"FULL_s{s}"), k))) for s in (0, 1, 2)]
                res["contrasts"][k][f"{x} - {y}"] = c
        out["strata"][stratum] = res
    runs = [r for q in met["sequences"].values() for t in q.values() for r in t.values()]
    out["validity"] = {"runs": len(runs), "V1_bone_length_max_rel": max(r["V1_bone_length_max_rel"] for r in runs),
                       "V2_unchanged_exact": all(r.get("V2_unchanged_exact", True) for r in runs),
                       "V3_orthonormal_max": max(r["V3_orthonormal_max"] for r in runs),
                       "V4_solved_residual_max": max(r.get("V4_solved_residual_max", 0.0) for r in runs),
                       "unreachable_share_mean": float(np.mean([r["status_unreachable_share"] for r in runs if "status_unreachable_share" in r]))}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))


def wrist_thorax(root, local, joints):
    """Wrists relative to spine3 in the spine3 frame, metres (T,2,3)."""
    R = root
    for j in (3, 6, 9):
        R = R @ local[:, j - 1]
    return np.einsum("tji,twj->twi", R, joints[:, [20, 21]] - joints[:, [9]])


def cmd_secondary(a):
    """Declared 12-clip secondary comparison: wrist error (cm, spine3 frame) of the 6 fps HMR 2.0b and +W158-B rows against
    WHAM-stitched and the W161 arms' FULL output on the same frames.  Clip bootstrap; inspected clips, descriptive."""
    rng = np.random.default_rng(161)
    rows = {}
    for c in L6.clips():
        cid = c["clip_id"]
        z = np.load(IN / f"{cid[4:].rsplit('_a', 1)[0]}__a{cid[-1]}.npz")
        ok = z["valid"].astype(bool)
        gt = wrist_thorax(z["gt_root"], z["gt_local"], z["gt_joints"])
        err = {"WHAM_stitched": (np.linalg.norm(wrist_thorax(z["st_root"], z["st_local"], z["st_joints"]) - gt, axis=-1), z["st_avail"].astype(bool))}
        err["FULL"] = (np.mean([np.linalg.norm(wrist_thorax(z[f"full{s}_root"], z[f"full{s}_local"], z[f"full{s}_joints"]) - gt, axis=-1) for s in (0, 1, 2)], 0), ok)
        r, keys = {}, None
        for g, name in (("A6", "HMR2b"), ("B6", "HMR2b_W158B")):
            st = L6.load(cid, g)
            f = np.asarray(st.arrays["source_frame"]).astype(int)
            m = ok[f]
            w = wrist_thorax(st.arrays["root_orientation"], st.arrays["local_rotation"], st.arrays["joints"])
            e = np.full((len(ok), 2), np.nan)
            e[f[m]] = np.linalg.norm(w - gt[f], axis=-1)[m]
            err[name] = (e, np.isfinite(e[:, 0]))
            keys = set(f[m]) if keys is None else keys & set(f[m])
        fr = np.array(sorted(keys))
        for name, (e, av) in err.items():
            r[name] = {"all_rows_cm": float(e[fr][av[fr]].mean() * 100) if av[fr].any() else None, "coverage": float(av[fr].mean())}
        cm = fr[err["WHAM_stitched"][1][fr]]
        r["n_rows"], r["n_common_rows"] = len(fr), len(cm)
        r["common_cm"] = {n: float(e[cm].mean() * 100) for n, (e, _) in err.items()} if len(cm) else None
        rows[cid] = r
    out = {"metric": cmd_secondary.__doc__, "clips": rows, "contrasts_common_cm": {}}
    for x, y in (("FULL", "HMR2b"), ("FULL", "HMR2b_W158B"), ("FULL", "WHAM_stitched"), ("WHAM_stitched", "HMR2b")):
        d = np.array([r["common_cm"][x] - r["common_cm"][y] for r in rows.values() if r["common_cm"]])
        b = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
        out["contrasts_common_cm"][f"{x} - {y}"] = {"mean": float(d.mean()), "ci": [float(v) for v in np.percentile(b, [2.5, 97.5])], "n_clips": len(d)}
    out["mean_common_cm"] = {n: float(np.mean([r["common_cm"][n] for r in rows.values() if r["common_cm"]])) for n in ("HMR2b", "HMR2b_W158B", "WHAM_stitched", "FULL")}
    (OUT / "secondary_12clips.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("mean_common_cm", "contrasts_common_cm")}, indent=1), {k: (r["n_rows"], r["n_common_rows"]) for k, r in rows.items()})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--seqs", nargs="*")
    sub.add_parser("summary")
    sub.add_parser("secondary")
    a = ap.parse_args()
    {"run": cmd_run, "summary": cmd_summary, "secondary": cmd_secondary}[a.cmd](a)


if __name__ == "__main__":
    main()
