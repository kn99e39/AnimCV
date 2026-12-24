"""W161 label engine and ground-truth stores (CPU, vislab70).

    python w161_labels.py regions                 -> W/labels/regions.npz (+ json summary)
    python w161_labels.py gt3dpw  --workers 12    -> W/gt/3dpw/<split>/<seq>__a<k>.npz  (camera-frame GT + labels)
    python w161_labels.py amass   --workers 14    -> W/gt/amass/<split>/<id>.npz        (pose params + labels)
    python w161_labels.py stats                   -> W/labels/stats.json   (GT label support; no model output involved)

Relation labels (declared in w161_declaration.json "relation_labels"):
  d(h, a, t)  = min Euclidean distance between farthest-point samples of the hand region and of the reference region
                on the flat-hand SMPL-24 mesh (SMPL-H template), metres
  contact     = d < 3.0 cm for >= 3 consecutive frames
  dwell       = d < 10 cm on a 0.3 s window whose mean hand-centroid speed relative to the reference centroid < 0.3 m/s
  active      = contact OR dwell;  variants strict / loose scale both distance thresholds by 0.75 / 1.5
  phase       = 1 approach (<= 0.5 s monotone decrease before an active run), 2 hold (active), 3 release (after), 0 none
  hard_neg    = d < 15 cm and not active (primary variant)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w161_common as C  # noqa: E402

N_HAND, N_REF = 128, 80
PREFILTER_M = 0.40
FPS = 30.0


# ------------------------------------------------------------------------------------------------ regions --------
def build_regions():
    body = C.Body("neutral")
    reg = C.regions(body)
    v, _ = body.rest(np.zeros(10))
    samples = {k: idx[C.fps_subset(v[idx], N_HAND if k.startswith("hand") else N_REF)] for k, idx in reg.items()}
    return reg, samples


def cmd_regions(a):
    reg, samples = build_regions()
    out = C.W / "labels"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "regions.npz", **{f"full_{k}": v for k, v in reg.items()}, **{f"s_{k}": v for k, v in samples.items()})
    summ = {k: {"vertices": int(len(reg[k])), "samples": int(len(samples[k]))} for k in reg}
    (out / "regions.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


def load_regions():
    z = np.load(C.W / "labels/regions.npz")
    return {k[2:]: z[k] for k in z.files if k.startswith("s_")}, {k[5:]: z[k] for k in z.files if k.startswith("full_")}


# ------------------------------------------------------------------------------------------ label kernel ---------
def runs(mask):
    """[(start, end_exclusive)] of True runs."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def labels_from_distance(d, speed, scale=1.0, fps=FPS):
    """d, speed (T,) -> active (T,) bool, contact (T,) bool, phase (T,) int8."""
    T = len(d)
    contact = np.zeros(T, bool)
    for s, e in runs(d < C.CONTACT_M * scale):
        if e - s >= C.CONTACT_FRAMES:
            contact[s:e] = True
    win = max(1, int(round(C.DWELL_S * fps)))
    dwell = np.zeros(T, bool)
    if T >= win:
        near = (d < C.DWELL_M * scale).astype(np.int32)
        cn = np.concatenate([[0], np.cumsum(near)])
        cs = np.concatenate([[0.0], np.cumsum(speed)])
        ok = ((cn[win:] - cn[:-win]) == win) & ((cs[win:] - cs[:-win]) / win < C.DWELL_SPEED)   # window start t
        if ok.any():
            dwell = np.convolve(ok.astype(np.int32), np.ones(win, np.int32))[:T] > 0
    active = contact | dwell
    phase = np.where(active, 2, 0).astype(np.int8)
    ph = int(round(C.PHASE_S * fps))
    for s, e in runs(active):
        t = s - 1
        while t >= max(0, s - ph) and not active[t] and d[t] > d[t + 1]:
            phase[t] = 1
            t -= 1
        t = e
        while t < min(T, e + ph) and not active[t] and d[t] > d[t - 1]:
            phase[t] = 3
            t += 1
    return active, contact, phase


def min_dist(A, B, chunk=256):
    """A (n,a,3), B (n,b,3) -> (n,) min pairwise distance."""
    out = np.empty(len(A))
    for s in range(0, len(A), chunk):
        a, b = A[s:s + chunk], B[s:s + chunk]
        d2 = (a * a).sum(-1)[:, :, None] + (b * b).sum(-1)[:, None, :] - 2.0 * np.einsum("nak,nbk->nab", a, b)
        out[s:s + chunk] = np.sqrt(np.maximum(d2.min((1, 2)), 0.0))
    return out


def relation_distances(body, R, betas, samples, fps=FPS):
    """R (T,24,3,3) -> d (T,14) min sample distance per class, speed (T,14) of the hand centroid relative to the
    reference centroid, d_pelvis (T,2) (descriptive), joints (T,24,3), number of frames that needed vertices."""
    T = len(R)
    Jt = body.forward(R, betas)["joints"]
    names = sorted(samples)
    allv = np.concatenate([samples[n] for n in names])
    offs = np.cumsum([0] + [len(samples[n]) for n in names])
    sl = {n: slice(offs[i], offs[i + 1]) for i, n in enumerate(names)}
    joint_of = {"face": 15, "head": 15, "neck": 12, "shoulder_L": 16, "shoulder_R": 17, "chest": 9, "hand_L": 20, "hand_R": 21,
                "pelvis_front": 0}
    # prefilter by joint distance; vertices are posed only for frames where some hand is near some region
    need = np.zeros(T, bool)
    for h in C.HANDS:
        wj = 20 if h == "L" else 21
        for r in list(C.REFS) + ["pelvis_front"]:
            rg = C.ref_region(r, h, None)
            need |= np.linalg.norm(Jt[:, wj] - Jt[:, joint_of[rg]], axis=-1) < PREFILTER_M + (0.15 if rg in ("head", "face") else 0.0)
    idx = np.where(need)[0]
    Vn = np.zeros((len(idx), len(allv), 3))
    for s in range(0, len(idx), 512):
        Vn[s:s + 512] = body.forward(R[idx[s:s + 512]], betas, verts=allv)["verts"]
    cen = {}
    for n in names:
        c = Jt[:, joint_of[n]].copy()
        c[idx] = Vn[:, sl[n]].mean(1)
        cen[n] = c
    d = np.empty((T, len(C.CLASSES)))
    speed = np.empty((T, len(C.CLASSES)))
    for ci, cname in enumerate(C.CLASSES):
        h, r = cname.split(":")
        rg = C.ref_region(r, h, None)
        d[:, ci] = np.linalg.norm(Jt[:, 20 if h == "L" else 21] - Jt[:, joint_of[rg]], axis=-1)   # far frames (> prefilter)
        if len(idx):
            d[idx, ci] = min_dist(Vn[:, sl[f"hand_{h}"]], Vn[:, sl[rg]])
        rel = cen[f"hand_{h}"] - cen[rg]
        v = np.zeros(T)
        if T > 1:
            v[1:] = np.linalg.norm(np.diff(rel, axis=0), axis=-1) * fps
            v[0] = v[1]
        speed[:, ci] = v
    dp = np.full((T, 2), 9.0)
    for hi, h in enumerate(C.HANDS):
        if len(idx):
            dp[idx, hi] = min_dist(Vn[:, sl[f"hand_{h}"]], Vn[:, sl["pelvis_front"]])
    return d, speed, dp, Jt, int(need.sum())


def label_block(d, speed, fps=FPS):
    out = {}
    for var, sc in C.VARIANTS.items():
        A = np.zeros(d.shape, bool)
        Cc = np.zeros(d.shape, bool)
        P = np.zeros(d.shape, np.int8)
        for ci in range(d.shape[1]):
            A[:, ci], Cc[:, ci], P[:, ci] = labels_from_distance(d[:, ci], speed[:, ci], sc, fps)
        out[f"active_{var}"], out[f"contact_{var}"], out[f"phase_{var}"] = A, Cc, P
    out["hard_neg"] = (d < C.HARDNEG_M) & ~out["active_primary"]
    return out


# ---------------------------------------------------------------------------------------------- 3DPW ------------
def one_3dpw(args):
    split, seq = args
    samples, _ = load_regions()
    s = C.load_3dpw(split, seq)
    res = []
    for k in range(len(s["poses"])):
        g0 = C.actor_gt(s, k)
        body = C.Body(g0["gender"])
        gt = C.actor_gt(s, k, body)
        d, speed, dp, _, nneed = relation_distances(body, gt["R_w"], gt["betas"], samples)   # frame-invariant: world root
        lab = label_block(d, speed)
        off, _ = body.rest_offsets(gt["betas"])
        Jc = body.forward(gt["R"], gt["betas"], gt["trans_c"])["joints"]                        # camera-frame GT joints
        out = C.W / "gt/3dpw" / split
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / f"{seq}__a{k}.npz", R=gt["R"].astype(np.float32), trans_c=gt["trans_c"], joints_cam=Jc.astype(np.float32),
                            betas=gt["betas"], gender=gt["gender"], rest_offsets=off, valid=gt["valid"], K=gt["K"], frames=gt["frames"],
                            dist=d.astype(np.float32), speed=speed.astype(np.float32), dist_pelvis=dp.astype(np.float32),
                            **{k2: v for k2, v in lab.items()})
        res.append({"seq": seq, "actor": k, "split": split, "frames": int(len(d)), "valid": int(gt["valid"].sum()), "vert_frames": nneed,
                    "active_primary_frames": {c: int(lab["active_primary"][gt["valid"], i].sum()) for i, c in enumerate(C.CLASSES)}})
    return res


def cmd_gt3dpw(a):
    jobs = [(sp, p.stem) for sp in ("train", "validation", "test") for p in sorted((C.SEQ3DPW / sp).glob("*.pkl"))]
    t0 = time.time()
    rep = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(one_3dpw, jobs):
            rep += r
            print(r[0]["split"], r[0]["seq"], f"{time.time() - t0:.0f}s", flush=True)
    (C.W / "labels").mkdir(parents=True, exist_ok=True)
    (C.W / "labels/gt3dpw_report.json").write_text(json.dumps({"seconds": time.time() - t0, "actors": rep}, indent=1))


# --------------------------------------------------------------------------------------------- AMASS ------------
def amass_split(sub):
    return "holdout" if sub in C.AMASS_HOLDOUT else "validation" if sub in C.AMASS_VALIDATION else "train" if sub in C.AMASS_TRAIN else None


def one_amass(f):
    f = Path(f)
    sub = f.relative_to(C.AMASS_RAW).parts[0]
    sp = amass_split(sub)
    if sp is None:
        return {"file": str(f), "status": "subset_not_declared"}
    try:
        z = np.load(f)
        if not {"poses", "trans", "betas", "gender", "mocap_framerate"} <= set(z.files):
            return {"file": str(f), "status": "no_motion_fields"}
        fps = float(z["mocap_framerate"])
        stride = max(1, int(round(fps / FPS)))                          # declared: 30 fps by integer stride
        src = np.arange(0, len(z["poses"]), stride)
        fps_out = fps / stride                                           # label time constants use the true rate
        poses, trans = z["poses"][src, :66].astype(np.float64), z["trans"][src].astype(np.float64)
        if len(poses) < 96:
            return {"file": str(f), "status": "short"}
        g = np.asarray(z["gender"]).item()
        g = g.decode() if isinstance(g, bytes) else str(g)
        g = g if g in ("male", "female", "neutral") else "neutral"
        betas = np.asarray(z["betas"], float)[:16]
        R = np.tile(np.eye(3), (len(poses), 24, 1, 1))
        R[:, :22] = C.rodrigues(poses.reshape(-1, 22, 3))
        samples, _ = load_regions()
        body = C.Body(g)
        d, speed, dp, Jt, nneed = relation_distances(body, R, betas, samples, fps_out)
        lab = label_block(d, speed, fps_out)
        rid = str(f.relative_to(C.AMASS_RAW)).replace("/", "__")[:-4]
        out = C.W / "gt/amass" / sp
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / f"{rid}.npz", poses=poses.astype(np.float32), trans=trans.astype(np.float32), betas=betas, gender=g,
                            fps=fps_out, src_fps=fps, stride=stride, subset=sub, dist=d.astype(np.float16), dist_pelvis=dp.astype(np.float16),
                            **{k2: v for k2, v in lab.items()})
        return {"file": rid, "status": "ok", "split": sp, "subset": sub, "frames": int(len(d)), "vert_frames": nneed,
                "active_primary": int(lab["active_primary"].sum()), "contact_primary": int(lab["contact_primary"].sum())}
    except Exception as e:  # noqa: BLE001
        return {"file": str(f), "status": f"error {type(e).__name__}: {e}"}


def cmd_amass(a):
    files = sorted(str(p) for p in C.AMASS_RAW.rglob("*.npz"))
    if a.limit:
        files = files[:a.limit]
    t0 = time.time()
    rep = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(one_amass, files, chunksize=4)):
            rep.append(r)
            if i % 200 == 0:
                print(i, len(files), f"{time.time() - t0:.0f}s", flush=True)
    (C.W / "labels").mkdir(parents=True, exist_ok=True)
    (C.W / "labels/amass_report.json").write_text(json.dumps({"seconds": time.time() - t0, "files": rep}, indent=1))
    print({s: sum(1 for r in rep if r["status"] == s) for s in {r["status"] if r["status"].startswith(("ok", "short", "no_", "subset")) else "error" for r in rep}})


# --------------------------------------------------------------------------------------------- stats ------------
def cmd_stats(a):
    """GT-only label support per split / stratum / class / variant (no model output involved)."""
    rep = {}
    for sp in ("train", "validation", "test"):
        for f in sorted((C.W / "gt/3dpw" / sp).glob("*.npz")):
            z = np.load(f)
            seq = f.stem.split("__a")[0]
            stratum = sp if sp != "test" else ("TEST_U" if seq in C.TEST_U else "TEST_I")
            v = z["valid"]
            for var in C.VARIANTS:
                A = z[f"active_{var}"][v]
                for ci, c in enumerate(C.CLASSES):
                    e = rep.setdefault(stratum, {}).setdefault(var, {}).setdefault(c, {"frames": 0, "events": 0, "seqs": set()})
                    n = int(A[:, ci].sum())
                    e["frames"] += n
                    e["events"] += len(runs(A[:, ci]))
                    if n:
                        e["seqs"].add(seq)
            hn = rep.setdefault(stratum, {}).setdefault("hard_neg_frames", 0)
            rep[stratum]["hard_neg_frames"] = hn + int(z["hard_neg"][v].sum())
    for st in rep.values():
        for var, cl in st.items():
            if isinstance(cl, dict):
                for c, e in cl.items():
                    e["seqs"] = len(e["seqs"])
    am = json.loads((C.W / "labels/amass_report.json").read_text()) if (C.W / "labels/amass_report.json").exists() else None
    if am:
        rep["amass"] = {sp: {"files": sum(1 for r in am["files"] if r.get("split") == sp),
                             "frames": sum(r.get("frames", 0) for r in am["files"] if r.get("split") == sp),
                             "active_primary_class_frames": sum(r.get("active_primary", 0) for r in am["files"] if r.get("split") == sp)}
                        for sp in ("train", "validation", "holdout")}
    q = {c: (rep.get("TEST_U", {}).get("primary", {}).get(c, {}).get("frames", 0) >= 30 and
             rep.get("TEST_U", {}).get("primary", {}).get(c, {}).get("seqs", 0) >= 3) for c in C.CLASSES}
    rep["G0.6_TEST_U_qualifying_classes"] = [c for c, ok in q.items() if ok]
    (C.W / "labels/stats.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["G0.6_TEST_U_qualifying_classes"]), json.dumps(rep.get("amass")))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("regions")
    p = sub.add_parser("gt3dpw")
    p.add_argument("--workers", type=int, default=12)
    p = sub.add_parser("amass")
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--limit", type=int, default=0)
    sub.add_parser("stats")
    a = ap.parse_args()
    {"regions": cmd_regions, "gt3dpw": cmd_gt3dpw, "amass": cmd_amass, "stats": cmd_stats}[a.cmd](a)


if __name__ == "__main__":
    main()
