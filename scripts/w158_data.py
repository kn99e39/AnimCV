"""W158 Stage 0 (vislab70 CPU, WHAM env): data and representation contract for Conditional Motion Completion.

  contract   inventory + contract checks (identity, skeleton, coordinates, timestamps, splits, overlap) and the
             real-estimator / GT-motion corpora used by training and evaluation:
               data/gt_amass_{train,validation,holdout}.npz   AMASS (existing W-era prepared clips; SMPL+H; 17 joints)
               data/real_tracks.pkl                           P_H (HMR 2.0b 3DPW VAL/TEST), P_X (3DHP), P_W (WHAM)
             3DPW GT tracks are read directly from the W157 tracks (/ssd/nd/animcv-w157/data/tracks, read only).
Outputs stay private on vislab70 (3DPW-derived); only aggregate counts reach the repository.
"""

from __future__ import annotations

import argparse
import glob
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import w157_semantics as S  # noqa: E402
import w158_core as C  # noqa: E402

W = Path("/ssd/nd/animcv-w158")
AMASS = Path("/ssd/nd/animcv-data/amass/prepared/clips")
BEDLAM = Path("/ssd/nd/animcv-data/bedlam")
TRACKS = Path("/ssd/nd/animcv-w157/data/tracks")
UNITS = Path("/ssd/nd/animcv-w157")
VAL_SELECT_POSITIONS = (1, 5, 9)          # declared: sorted 3DPW VAL sequence names, these positions -> VAL_SELECT


def cv_from_canon(c):
    c = np.asarray(c, float)
    return np.stack([c[..., 0], -c[..., 2], c[..., 1]], -1)


def conf_known(det):
    """OpenPose COCO-18 confidence on the 12 mapped limb joints; other joints unknown."""
    conf = np.zeros(det.shape[:2], np.float32)
    known = np.zeros(det.shape[:2], np.float32)
    lim = list(C.KNOWN_CONF_JOINTS)
    conf[:, lim] = det[:, lim, 2]
    known[:, lim] = 1.0
    return conf, known


def val_split(seqs):
    s = sorted(seqs)
    return {q: ("VAL_SELECT" if i in VAL_SELECT_POSITIONS else "VAL_FIT") for i, q in enumerate(s)}


# ------------------------------------------------------------------------------------------------- AMASS ---
def build_amass():
    rep = {}
    for split in ("train", "validation", "holdout"):
        P, T, off, ids, subs, fps = [], [], [0], [], [], []
        for f in sorted(glob.glob(str(AMASS / split / "**" / "*.json"), recursive=True)):
            d = json.loads(Path(f).read_text())
            fr = d["frames"]
            if len(fr) < C.L_WIN:
                continue
            x = cv_from_canon(np.asarray([q["target_3d"] for q in fr], np.float32))
            x = x - x[:, :1]
            P.append(x.astype(np.float32))
            T.append(np.asarray([q["frame_index"] for q in fr], float) / float(d["source_fps"]))
            off.append(off[-1] + len(fr))
            ids.append(d["sequence_id"])
            subs.append(Path(f).relative_to(AMASS / split).parts[0])
            fps.append(float(d["source_fps"]))
        P = np.concatenate(P)
        np.savez(W / f"data/gt_amass_{split}.npz", P=P, t=np.concatenate(T), off=np.asarray(off), ids=np.asarray(ids),
                 subset=np.asarray(subs), fps=np.asarray(fps))
        up = (P[:, 10, 1] < P[:, 0, 1]).mean()                         # head above pelvis in the cv frame (y down)
        rep[split] = {"clips": len(ids), "frames": int(len(P)), "subsets": dict(Counter(subs)),
                      "fps": {"min": float(min(fps)), "median": float(np.median(fps)), "max": float(max(fps))},
                      "head_above_pelvis_frac": float(up), "bone_len_median_m": np.median(C.bone_lengths(P[::50]), 0).round(3).tolist(),
                      "hours": float(len(P) / np.median(fps) / 3600)}
        print("amass", split, rep[split]["clips"], rep[split]["frames"], flush=True)
    return rep


# --------------------------------------------------------------------------------------------- 3DPW GT ---
def gt_3dpw_report():
    out = defaultdict(lambda: {"tracks": 0, "frames": 0, "valid_frames": 0, "sequences": set()})
    bl = []
    for f in sorted(TRACKS.glob("3dpw__*.npz")):
        z = np.load(f)
        seq = f.stem.split("__")[1]
        out_key = None
        for sp in ("train", "validation", "test"):
            if (Path("/ssd/nd/animcv-data/datasets/3dpw/sequenceFiles") / sp / f"{seq}.pkl").exists():
                out_key = sp
        r = out[out_key]
        r["tracks"] += 1
        r["frames"] += int(len(z["P"]))
        r["valid_frames"] += int(z["valid"].sum())
        r["sequences"].add(seq)
        if out_key == "train":
            P = z["P"][z["valid"]]
            bl.append(C.bone_lengths(P[::30]))
        assert int(z["fps"]) == 30
    rep = {k: dict(v, sequences=len(v["sequences"])) for k, v in out.items()}
    rep["train_bone_len_median_m"] = np.median(np.concatenate(bl), 0).round(3).tolist()
    return rep


# ------------------------------------------------------------------------------------------ real tracks ---
def real_tracks():
    import w157_census as CEN
    tracks = []
    for part in ("trainval", "test"):
        for s in CEN.samples_for(part):
            tr = CEN.load_track(s["track"])
            fr = np.asarray(s["frames"])
            G = tr["P"][fr].astype(np.float32)
            ok = np.isfinite(G).all((1, 2))
            if s["pop"] == "P_X":
                ok &= tr["valid"][fr]
                conf = np.zeros((len(fr), C.J), np.float32)
                known = np.zeros((len(fr), C.J), np.float32)
            else:
                conf, known = conf_known(tr["det"][fr])
            d = {k: s[k] for k in ("pop", "role", "seq", "track", "group", "fps", "dt")}
            d.update(frames=fr[ok], t=fr[ok] / float(s["fps"]), X=s["Pe"][ok].astype(np.float32), G=G[ok], conf=conf[ok],
                     known=known[ok], obs=tr["limb_obs"][fr][ok] if "limb_obs" in tr else None)
            if s["pop"] == "P_X":
                d["X_noray"] = s["Pe_noray"][ok].astype(np.float32)
            tracks.append(d)
    vs = val_split({d["seq"] for d in tracks if d["pop"] == "P_H" and d["role"] == "VAL"})
    for d in tracks:
        if d["pop"] == "P_H" and d["role"] == "VAL":
            d["role"] = vs[d["seq"]]
    # row -> image / box for the visual feature path (P_H only)
    z, pop = CEN.hmr_rows()
    samples, _ = CEN.bank()
    key = {}
    for i, r in enumerate(pop):
        if r["population"] in ("3dpw_validation", "3dpw_test"):
            seq, ai = CEN.bank_actor(samples[r["bank_position"]])
            key[(f"3dpw__{seq}__a{ai}", int(r["frame_index"]))] = (r["image"], r["box"])
    for d in tracks:
        if d["pop"] == "P_H":
            d["image"] = [key[(d["track"], int(f))][0] for f in d["frames"]]
            d["box"] = np.asarray([key[(d["track"], int(f))][1] for f in d["frames"]], float)
    return tracks, vs


def overlap_and_contract(tracks):
    rep = {}
    rows = Counter((d["pop"], d["role"]) for d in tracks for _ in d["frames"])
    rep["rows"] = {f"{a}/{b}": n for (a, b), n in sorted(rows.items())}
    rep["tracks"] = {f"{a}/{b}": n for (a, b), n in sorted(Counter((d["pop"], d["role"]) for d in tracks).items())}
    rep["sequences"] = {f"{a}/{b}": len({d["seq"] for d in tracks if (d["pop"], d["role"]) == (a, b)})
                        for (a, b) in sorted({(d["pop"], d["role"]) for d in tracks})}
    rate = defaultdict(Counter)
    for d in tracks:
        g = np.round(np.diff(d["t"]), 4)
        rate[f"{d['pop']}/{d['role']}"].update(g.tolist())
    rep["row_gap_s_top"] = {k: {str(a): b for a, b in v.most_common(4)} for k, v in rate.items()}
    # A0 limb-error reproduction against the W157 unit tables (same rows, same ray rotation)
    chk = {}
    for part in ("trainval", "test"):
        U = np.load(UNITS / f"units_{part}.npz")
        ix = {(p, g, int(f)): i for i, (p, g, f) in enumerate(zip(U["pop"], U["group"], U["frame"]))}
        dif, n = [], 0
        for d in tracks:
            le = C.limb_err(d["X"], d["G"])
            for k, f in enumerate(d["frames"]):
                i = ix.get((d["pop"], d["group"], int(f)))
                if i is not None:
                    a, b = U["limb_err"][i], le[k]
                    m = np.isfinite(a) & np.isfinite(b)
                    dif.append(np.abs(a[m] - b[m]).max(initial=0.0))
                    n += 1
        chk[part] = {"matched_rows": n, "max_abs_deg": float(max(dif)) if dif else None}
    rep["a0_limb_error_vs_w157_units"] = chk
    # temporal integrity: strictly increasing times, root-relative, finite
    rep["time_strictly_increasing"] = all(bool((np.diff(d["t"]) > 0).all()) for d in tracks)
    rep["root_relative_max_m"] = float(max(np.abs(d["X"][:, 0]).max() for d in tracks))
    rep["all_finite"] = all(bool(np.isfinite(d["X"]).all() and np.isfinite(d["G"]).all()) for d in tracks)
    rep["conf_known_joints"] = list(C.KNOWN_CONF_JOINTS)
    return rep


def bedlam_report():
    gt = sorted(p for p in (BEDLAM / "ground_truth").iterdir() if p.is_dir())
    lab = BEDLAM / "labels" / "neutral_ground_truth_motioninfo"
    n_motion = len(list(lab.iterdir())) if lab.exists() else 0
    files = []
    for p in gt[:2]:
        files += [str(q.relative_to(p)) for q in list(p.rglob("*"))[:5]]
    return {"ground_truth_scene_dirs": len(gt), "motioninfo_subject_dirs": n_motion, "example_entries": files,
            "body_model": "SMPL-X (neutral)", "images_on_disk": False}


AMASS_RAW = Path("/ssd/nd/animcv-data/amass/raw/amass_hf/raw")
SMPLH = Path("/ssd/nd/animcv-data/body_models/smplh")
VALIDATION_SUBSETS, HOLDOUT_SUBSETS = {"HumanEva", "SFU"}, {"SSM_synced", "Transitions_mocap"}   # = scripts/prepare_amass.py


def _rodrigues(r):
    th = np.linalg.norm(r, axis=-1, keepdims=True)
    k = r / np.maximum(th, 1e-12)
    K = np.zeros(r.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K = K - np.swapaxes(K, -1, -2)
    s, c = np.sin(th)[..., None], np.cos(th)[..., None]
    return np.eye(3) + s * K + (1 - c) * K @ K


_MODELS = {}


def smplh_joints22(poses, trans, betas, gender):
    """Posed SMPL+H body joints 0..21 (world, z-up) by forward kinematics of the regressed rest joints; pose blend
    shapes do not move joints, so this equals the body model's joint output."""
    if gender not in _MODELS:
        z = np.load(SMPLH / gender / "model.npz")
        _MODELS[gender] = (z["J_regressor"][:22], z["v_template"], z["shapedirs"], z["kintree_table"][0, :22].astype(np.int64))
    Jr, vt, sd, par = _MODELS[gender]
    nb = min(len(betas), sd.shape[-1])
    Jrest = Jr @ (vt + sd[..., :nb] @ betas[:nb])
    R = _rodrigues(poses[:, :66].reshape(-1, 22, 3))
    Rg = np.zeros_like(R)
    pos = np.zeros((len(poses), 22, 3))
    Rg[:, 0] = R[:, 0]
    pos[:, 0] = Jrest[0] + trans
    for j in range(1, 22):
        p = int(par[j])
        Rg[:, j] = Rg[:, p] @ R[:, j]
        pos[:, j] = pos[:, p] + np.einsum("tij,j->ti", Rg[:, p], Jrest[j] - Jrest[p])
    return pos


def zup_to_cv(P):
    P = np.asarray(P, float)
    return np.stack([P[..., 0], -P[..., 2], P[..., 1]], -1)


def cmd_amass_full(a):
    """Full-length AMASS corpus (all raw SMPL+H sequences, 30 fps by integer stride), same subset split as the existing
    prepared corpus; integrity: joint agreement with the existing prepared clips after a rigid alignment."""
    rep = {"skipped": Counter()}
    out = {s: {"P": [], "t": [], "off": [0], "ids": [], "subset": [], "fps": []} for s in ("train", "validation", "holdout")}
    files = sorted(AMASS_RAW.rglob("*.npz"))
    for k, f in enumerate(files):
        try:
            z = np.load(f)
            if not {"poses", "trans", "betas", "gender", "mocap_framerate"} <= set(z.files):
                rep["skipped"]["no_motion_fields"] += 1
                continue
            fps = float(z["mocap_framerate"])
            stride = max(1, round(fps / 30.0))
            poses, trans = z["poses"][::stride], z["trans"][::stride]
            if len(poses) < C.L_WIN:
                rep["skipped"]["short"] += 1
                continue
            g = str(np.asarray(z["gender"]).item())
            g = g.decode() if isinstance(g, bytes) else g
            g = g if g in ("male", "female", "neutral") else "neutral"
            P = S.to17_smpl(np.concatenate([zup_to_cv(smplh_joints22(poses, trans, z["betas"], g)), np.zeros((len(poses), 2, 3))], 1))
        except Exception as e:  # noqa: BLE001
            rep["skipped"][type(e).__name__] += 1
            continue
        sub = f.relative_to(AMASS_RAW).parts[0]
        sp = "holdout" if sub in HOLDOUT_SUBSETS else "validation" if sub in VALIDATION_SUBSETS else "train"
        o = out[sp]
        o["P"].append(S.root_rel(P).astype(np.float32))
        o["t"].append(np.arange(len(P)) * stride / fps)
        o["off"].append(o["off"][-1] + len(P))
        o["ids"].append(str(f.relative_to(AMASS_RAW)))
        o["subset"].append(sub)
        o["fps"].append(fps / stride)
        if k % 500 == 0:
            print(k, len(files), flush=True)
    for sp, o in out.items():
        P = np.concatenate(o["P"])
        np.savez(W / f"data/gt_amassfull_{sp}.npz", P=P, t=np.concatenate(o["t"]), off=np.asarray(o["off"]), ids=np.asarray(o["ids"]),
                 subset=np.asarray(o["subset"]), fps=np.asarray(o["fps"]))
    rep["skipped"] = dict(rep["skipped"])
    rep.update(amass_check())
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


def amass_check():
    """Corpus counts + integrity vs the existing prepared clips (same source file, frame-time matched, rigid alignment)."""
    rep = {}
    for sp in ("train", "validation", "holdout"):
        z = np.load(W / f"data/gt_amassfull_{sp}.npz")
        P = z["P"]
        rep[sp] = {"sequences": int(len(z["ids"])), "frames": int(len(P)), "hours": float(len(P) / 30.0 / 3600),
                   "subsets": dict(Counter(z["subset"].tolist())), "head_above_pelvis_frac": float((P[:, 10, 1] < P[:, 0, 1]).mean()),
                   "fps": {"min": float(z["fps"].min()), "median": float(np.median(z["fps"])), "max": float(z["fps"].max())}}
    dev = []
    for sp in ("train", "validation"):
        zp = np.load(W / f"data/gt_amass_{sp}.npz")
        zf = np.load(W / f"data/gt_amassfull_{sp}.npz")
        fid = {str(i): k for k, i in enumerate(zf["ids"])}
        for k, sid in enumerate(zp["ids"][:300]):
            key = str(sid).split(":")[1] + ".npz"
            if key not in fid:
                continue
            q = fid[key]
            A = zp["P"][zp["off"][k]:zp["off"][k + 1]]
            ta = zp["t"][zp["off"][k]:zp["off"][k + 1]]
            Bq = zf["P"][zf["off"][q]:zf["off"][q + 1]]
            tb = zf["t"][zf["off"][q]:zf["off"][q + 1]]
            ib = np.clip(np.searchsorted(tb, ta - 1e-6), 0, len(tb) - 1)
            m = np.abs(tb[ib] - ta) < 1e-3
            if m.sum() < 5:
                continue
            X, Y = A[m].reshape(-1, 3), Bq[ib[m]].reshape(-1, 3)
            U_, _, Vt = np.linalg.svd(X.T @ Y)
            Dg = np.diag([1, 1, np.sign(np.linalg.det(U_ @ Vt))])
            R = U_ @ Dg @ Vt
            dev.append(float(np.linalg.norm(X @ R - Y, axis=-1).mean()))
    rep["integrity_vs_prepared_rigid_mpjpe_m"] = {"clips": len(dev), "median": float(np.median(dev)) if dev else None,
                                                  "p95": float(np.percentile(dev, 95)) if dev else None,
                                                  "max": float(np.max(dev)) if dev else None}
    return rep


def cmd_amass_check(a):
    rep = amass_check()
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


def cmd_contract(a):
    (W / "data").mkdir(parents=True, exist_ok=True)
    rep = {"amass": build_amass(), "gt_3dpw": gt_3dpw_report(), "bedlam": bedlam_report()}
    tracks, vs = real_tracks()
    rep["val_split"] = vs
    rep["real"] = overlap_and_contract(tracks)
    with open(W / "data/real_tracks.pkl", "wb") as f:
        pickle.dump(tracks, f)
    Path(a.out).write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print(json.dumps(rep, indent=1, default=str)[:6000])


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("contract")
    p.add_argument("--out", default=str(W / "stage0_contract.json"))
    p = sp.add_parser("amass_full")
    p.add_argument("--out", default=str(W / "stage0_amass_full.json"))
    p = sp.add_parser("amass_check")
    p.add_argument("--out", default=str(W / "stage0_amass_full.json"))
    a = ap.parse_args()
    {"contract": cmd_contract, "amass_full": cmd_amass_full, "amass_check": cmd_amass_check}[a.cmd](a)


if __name__ == "__main__":
    main()
