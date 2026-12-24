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

    python scripts/w161_rig.py run       -> result/w161/rig/metrics.json (+ per-run rig values for the render clips)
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


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--seqs", nargs="*")
    a = ap.parse_args()
    {"run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
