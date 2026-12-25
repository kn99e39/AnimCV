"""W162 rig stage: decoded motion on the unchanged BaseRig, same path and same clips as W159 - W161.

    python w162_rig.py export --names GV_x_s0_final,GV_x_s1_final --cond wham     server -> W2/rig_inputs/<track>.npz (new arm only)
    python w162_rig.py run      local CPU: BaseRig transfer, relation deviation, jitter, validity -> result/w162/rig/{metrics,summary}.json
    python w162_rig.py prep     local CPU: Blender job list for seed 0 and the missing side views of the stored W161 scenes
    python w162_rig.py compose  local: videos, source / WHAM / W161 / W162 / ground truth on one time axis, three views
    python w162_rig.py check    local: Blender read-back against the Python rig (V5 / V6)

W162 has no relation head and does not touch retargeting: the compared rig motions are the plain rotation transfer (A0) of every method; A1
(W160 proximity relations) is measured for WHAM and W162 as well, because it is the retargeting that W160 / W161 found worth keeping.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
IN1, IN2 = ROOT / "result/w161/rig_inputs", ROOT / "result/w162/rig_inputs"
OUT, BL, BL1 = ROOT / "result/w162/rig", ROOT / "result/w162/blender", ROOT / "result/w161/blender"
ROWS = ("WHAM_A0", "FULL_A0", "W162_A0", "GT_A1")
LABEL = {"WHAM_A0": "WHAM", "FULL_A0": "W161", "W162_A0": "W162", "GT_A1": "3DPW 정답"}


# ------------------------------------------------------------------------------------------------ server ---------
def cmd_export(a):
    import w161_eval as EV
    from w161_data import rot6d_np
    W2 = Path(os.environ.get("W162_ROOT", "/ssd/nd/animcv-w162"))
    out = W2 / "rig_inputs"
    out.mkdir(parents=True, exist_ok=True)
    names = a.names.split(",")
    for f in sorted((W2 / "preds/test" / a.cond / names[0]).glob("*.npz")):
        seq, k = f.stem.rsplit("__a", 1)
        z = EV.load_rec("test", seq, int(k))
        rec = {}
        for i, n in enumerate(names):
            p = np.load(W2 / "preds/test" / a.cond / n / f.name)
            o = EV.rig_arrays(rot6d_np(p["R6"]), EV.body(), z["init_stitched_betas"], np.arange(len(z["valid"])))
            rec.update({f"new{i}_{q}": v for q, v in o.items() if q != "frames"})
            rec[f"new{i}_covered"] = p["covered"].astype(bool)
        np.savez_compressed(out / f.name, names=np.array(names), cond=a.cond, **rec)
        print(f.stem, flush=True)


# ------------------------------------------------------------------------------------------------ local ----------
def merged(stem):
    """W161 rig arrays of the track plus the new arm."""
    z = dict(np.load(IN1 / f"{stem}.npz"))
    q = np.load(IN2 / f"{stem}.npz", allow_pickle=False)
    z.update({k: q[k] for k in q.files})
    return z


def methods_of(z):
    n = len(z["valid"])
    m = {"GT": ("gt", np.ones(n, bool)), "WHAM": ("st", z["st_avail"].astype(bool)), "W161": ("full0", np.ones(n, bool))}
    i = 0
    while f"new{i}_root" in z:
        m[f"W162_s{i}"] = (f"new{i}", z[f"new{i}_covered"].astype(bool))
        i += 1
    return m


def one(stem):
    import w161_rig as R
    from hmr_native.chain import chain_transfer
    from w162_rigjitter import stats
    z = merged(stem)
    tgt, A = R.L6.rig_target()
    M = methods_of(z)
    ok = z["valid"].astype(bool)
    for _, (_, av) in M.items():
        ok = ok & av                                                             # every method on the same frames
    idx = np.flatnonzero(ok)
    if len(idx) < 45:
        return stem, None
    cut = np.flatnonzero(np.diff(idx) != 1) + 1
    runs = [(s, e) for s, e in zip(np.r_[0, cut], np.r_[cut, len(idx)]) if e - s >= 45]
    gsrc = R.source_of(R.build_state(z, "gt", idx, "gt"), z, "gt", idx, A)
    out = {}
    for name, (pre, _) in M.items():
        st = R.build_state(z, pre, idx, name)
        src = R.source_of(st, z, pre, idx, A)
        res = chain_transfer(st, tgt.rig, A, R.L6.PROFILE)
        b0 = R.L6.basis_of(dict(res.values))
        stage = {"A0": b0}
        if name != "W161":
            stage["A1"] = R.C6.realize(tgt, b0, R.C6.source_relations(src, tgt), src.frac)[0]
        for s, b in stage.items():
            P, H, Tl = R.L6.fk(tgt.rig, b, len(idx))
            L = tgt.landmarks(P, H, gsrc.frac)
            D, pairs = R.hand_dev(gsrc, L, tgt)
            nw = len(R.L6.HAND_PAIRS)
            r = {"dev": np.nanmean(D[:, :nw]) * 100 if np.isfinite(D[:, :nw]).any() else np.nan, "n_active": int(np.isfinite(D[:, :nw]).any(1).sum()),
                 "sum": float(np.nansum(D[:, :nw]) * 100), "cnt": int(np.isfinite(D[:, :nw]).sum()),
                 "V1": float(max(np.abs(np.linalg.norm(Tl[n] - H[n], axis=-1) / bb["len"] - 1).max() for n, bb in tgt.rig.bones.items() if bb["len"] > 0)),
                 "V3": float(max(np.abs(q @ np.swapaxes(q, -1, -2) - np.eye(3)).max() for q in b.values()))}
            if runs:
                r["jerk"], r["hf"] = np.mean([stats((L[f"hand_c_{h}"] - L["thorax"]) / tgt.limb_len(f"wrist_{h}"), runs) for h in ("l", "r")], 0).tolist()
            out[f"{name}|{s}"] = r
    return stem, out


def cmd_run(a):
    from multiprocessing import Pool
    import w161_rig as R
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(a.workers) as p:
        rows = dict(p.map(one, sorted(f.stem for f in IN2.glob("*.npz")), chunksize=1))
    (OUT / "metrics.json").write_text(json.dumps(rows, indent=1))
    rng, res = np.random.default_rng(162), {"seconds": round(time.time() - t0), "strata": {}}
    for st in ("TEST_U", "ALL"):
        per = {}
        for stem, r in rows.items():
            seq = stem.rsplit("__a", 1)[0]
            if r and (st == "ALL" or seq in R.TEST_U):
                per.setdefault(seq, []).append(r)
        seqs = sorted(per)
        B = rng.integers(0, len(seqs), (10000, len(seqs)))

        def val(m, q):
            """Per-sequence value of a method; W162 = mean over seeds."""
            ms = [k for k in next(iter(per.values()))[0] if k.split("|")[1] == m.split("|")[1] and k.split("|")[0].startswith(m.split("|")[0])]
            if q == "dev":
                return np.mean([[sum(r[k]["sum"] for r in per[s]) / max(sum(r[k]["cnt"] for r in per[s]), 1) if sum(r[k]["cnt"] for r in per[s]) else np.nan for s in seqs] for k in ms], 0)
            return np.mean([[np.mean([r[k][q] for r in per[s] if q in r[k]] or [np.nan]) for s in seqs] for k in ms], 0)
        o = {"n_seq": len(seqs), "values": {}, "contrasts": {}}
        for m in ("GT|A0", "GT|A1", "WHAM|A0", "WHAM|A1", "W161|A0", "W162|A0", "W162|A1"):
            o["values"][m] = {q: float(np.nanmean(val(m, q))) for q in ("dev", "jerk", "hf")}
        for x, y in (("W162|A0", "WHAM|A0"), ("W162|A0", "W161|A0"), ("W162|A1", "WHAM|A1"), ("WHAM|A1", "WHAM|A0"), ("W162|A1", "W162|A0")):
            c = {}
            for q in ("dev", "jerk", "hf"):
                u, v = val(x, q), val(y, q)
                d = u - v if q == "dev" else np.log(u / v)
                b = np.nanmean(d[B], 1)
                f = (lambda t: t) if q == "dev" else np.exp
                c[q if q == "dev" else f"{q}_ratio"] = {"value": float(f(np.nanmean(d))), "ci": [float(f(t)) for t in np.nanpercentile(b, [2.5, 97.5])], "n_seq": int(np.isfinite(d).sum())}
            o["contrasts"][f"{x} - {y}"] = c
        res["strata"][st] = o
    allr = [r for t in rows.values() if t for r in t.values()]
    res["validity"] = {"runs": len(allr), "V1_bone_length_max_rel": max(r["V1"] for r in allr), "V3_orthonormal_max": max(r["V3"] for r in allr)}
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["strata"]["TEST_U"], indent=1), res["validity"], res["seconds"], "s")


def views_of(c):
    return ("cu",) if c["id"].startswith("k00") else ("src", "side", "cu")


def cmd_prep(a):
    import w161_render as R1
    import w161_rig as R
    from hmr_native import action as AC
    from hmr_native.chain import chain_transfer
    from hmr_native.rotation import quat_xyzw
    L6 = R.L6
    tgt, A = L6.rig_target()
    rig, rest = "/work/repo/examples/skinned_mannequin/BaseRig_Skinned.fbx", "/work/repo/examples/e2e_demo/baserig_blender_rest.json"
    rq = [1.0, -1.410649872468639e-07, 0.0, 0.0]
    srv = lambda p: "/work/srv/" + str(Path(p).relative_to(BL)).replace("\\", "/")                  # noqa: E731

    def job(mode, log, **kw):
        v = ["/work/docker/drun.sh", "-t", "4", "-P", "/work/repo/scripts/w159_blender.py", "--", mode]
        for k, x in kw.items():
            v += ["--" + k.replace("_", "-"), str(x)]
        return {"mode": mode, "log": srv(log), "argv": v}
    builds, renders, inspects, clips = [], [], [], []
    for c in R1.clip_list():
        z = merged(f"{c['seq']}__a{c['actor']}")
        idx = np.flatnonzero(z["valid"].astype(bool) & z["new0_covered"].astype(bool))
        st = R.build_state(z, "new0", idx, "W162")
        res = chain_transfer(st, tgt.rig, A, L6.PROFILE)
        b, obj = L6.basis_of(dict(res.values.items())), np.asarray(res.values["__object__"])
        sel = np.flatnonzero((idx >= c["lo"]) & (idx <= c["hi"]))
        d = BL / "actions" / c["id"]
        d.mkdir(parents=True, exist_ok=True)
        c["runs"], vv = {}, L6.views(c["id"], rq)
        if len(sel) >= 2:
            run, f = "W162_A0", idx[sel]
            vals = {"__object__": obj[sel], **{k: quat_xyzw(v[sel], True) for k, v in b.items()}}
            L6.save_values(d / f"{run}_values.npz", vals)
            src = {"kind": "W162", "run": run, "clip": c["id"], "arm": str(z["names"][0]), "condition": str(z["cond"]), "translation": "not keyed (contract)", "profile": L6.PROFILE.profile_id}
            sj, pv, blend, jp = d / f"{run}_state.json", d / f"{run}_provenance.json", d / f"{run}.blend", d / f"{run}_render_jobs.json"
            sj.unlink(missing_ok=True)
            AC.write_states_file(sj, run, AC.animation_state(f, L6.PROFILE.channels, vals, "BaseRig", src, {"kind": "W162_ROTATION_TRANSFER"}))
            pv.write_text(json.dumps({"w162": src, "first_native_frame": int(f[0]), "keys": len(f)}))
            np.save(d / f"{run}_frames.npy", f)
            builds.append(job("build", d / f"{run}.build.log", rig=rig, rest=rest, states=srv(sj), state_name=run, action_name=f"W162 {c['id']} {run}", out_blend=srv(blend), provenance=srv(pv),
                              report=srv(d / f"{run}_build.json"), fps=30))
            fr = [int(x - f[0] + 1) for x in f]
            jp.write_text(json.dumps({"size": L6.SIZE, "lens": 50, "grid_location": [0.0, 0.0, 0.0], "views": [vv[v] for v in views_of(c)], "frames": fr}))
            rd = BL / "render" / c["id"] / run
            renders.append(dict(job("render", d / f"{run}_render.log", blend=srv(blend), jobs=srv(jp), out_dir=srv(rd)), jpeg_dir=srv(rd), frames=len(fr) * len(views_of(c))))
            dd = BL / "check" / c["id"] / run
            dd.mkdir(parents=True, exist_ok=True)
            (dd / "frames.json").write_text(json.dumps(fr))
            inspects.append(job("inspect", dd / "inspect.log", blend=srv(blend), frames=srv(dd / "frames.json"), out_npz=srv(dd / "inspect.npz"), report=srv(dd / "inspect.json"), vertices="0"))
            c["runs"][run] = {"first": int(f[0]), "n": len(f)}
        if "side" in views_of(c):                                               # stored W161 scenes: only the side view is new
            for run in ("WHAM_A0", "FULL_A0", "GT_A1"):
                fn = BL1 / "actions" / c["id"] / f"{run}_frames.npy"
                if not fn.exists():
                    continue
                f = np.load(fn)
                fr = [int(x - f[0] + 1) for x in f]
                jp = d / f"{run}_side_jobs.json"
                jp.write_text(json.dumps({"size": L6.SIZE, "lens": 50, "grid_location": [0.0, 0.0, 0.0], "views": [vv["side"]], "frames": fr}))
                rd = BL / "render" / c["id"] / run
                renders.append(dict(job("render", d / f"{run}_side.log", blend=f"/w161/actions/{c['id']}/{run}.blend", jobs=srv(jp), out_dir=srv(rd)), jpeg_dir=srv(rd), frames=len(fr)))
        clips.append({**c, "views": views_of(c)})
        print(c["id"], c["runs"], flush=True)
    (BL / "clips.json").write_text(json.dumps(clips, indent=1))
    (BL / "remote").mkdir(exist_ok=True)
    (BL / "remote/jobs.json").write_text(json.dumps({"builds": builds, "renders": renders, "inspects": inspects, "exports": []}))
    print(len(builds), "builds", sum(r["frames"] for r in renders), "render frames", len(inspects), "inspects")


def dist_signal(c):
    """Hand-to-reference distance (cm, source geometry) of every method; reference = the relation with most GT-active frames (rule of W161)."""
    import w161_render as R1
    import w161_rig as R
    z = merged(f"{c['seq']}__a{c['actor']}")
    act = z["active"].astype(bool)[c["lo"]:c["hi"] + 1] & z["valid"].astype(bool)[c["lo"]:c["hi"] + 1, None]
    n = act.sum(0)
    if n.max() == 0:
        return None
    i = int(n.argmax())
    h, ref = R.CLASSES[i].split(":")
    J = {"neck": 12, "own_shoulder": 16 if h == "L" else 17, "other_shoulder": 17 if h == "L" else 16, "chest": 9}

    def d(pre):
        lm, jt = z[f"{pre}_lm"], z[f"{pre}_joints"]
        p = lm[:, 0] if ref == "face" else lm[:, 1] if ref == "head" else lm[:, 3 if h == "L" else 2] if ref == "other_hand" else jt[:, J[ref]]
        return np.linalg.norm(lm[:, 2 if h == "L" else 3] - p, axis=-1) * 100
    v = z["valid"].astype(bool)
    s = {"GT_A1": np.where(v, d("gt"), np.nan), "WHAM_A0": np.where(v & z["st_avail"].astype(bool), d("st"), np.nan), "FULL_A0": np.where(v, d("full0"), np.nan),
         "W162_A0": np.where(v & z["new0_covered"], d("new0"), np.nan)}
    return {"cls": f"{'왼손' if h == 'L' else '오른손'}–{R1.REF_KO[ref]}", "sig": s, "active": act[:, i]}


COL = {"GT_A1": (120, 220, 120), "WHAM_A0": (240, 160, 90), "FULL_A0": (200, 120, 220), "W162_A0": (110, 170, 255)}


def compose_one(c):
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    S, TH = 352, 352 + 24
    F = lambda n: ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", n)           # noqa: E731
    f16, f12 = F(16), F(12)
    sig, views = dist_signal(c), c["views"]
    H = max(len(views), 2) * TH + 26
    path = BL / "videos" / f"{c['id']}_rig.mp4"
    vw = cv2.VideoWriter(str(path), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), 30.0, (S * 5, H))
    if not vw.isOpened():
        return f"{path.name}: H.264 writer not available"
    first = {}
    for r in ROWS:
        fn = (BL if r == "W162_A0" else BL1) / "actions" / c["id"] / f"{r}_frames.npy"
        if fn.exists():
            first[r] = np.load(fn)
    vname = {"src": "카메라 방향", "side": "옆", "cu": "상체 가까이"}
    missing = 0
    for f in range(c["lo"], c["hi"] + 1):
        im = Image.new("RGB", (S * 5, H), (24, 24, 26))
        dr = ImageDraw.Draw(im)
        dr.text((6, 3), "원본 영상", font=f16, fill=(255, 255, 255))
        p = BL1 / "crops" / c["id"] / f"f{f:05d}.jpg"
        if p.exists():
            im.paste(Image.open(p).convert("RGB").resize((S, S)), (0, 24))
        dr.text((6, TH + 3), "손과 기준 부위의 거리 (cm)" + (f"  {sig['cls']}" if sig else ""), font=f16, fill=(255, 255, 255))
        if sig:
            ox, oy, w, h = 34, TH + 50, S - 44, S - 60
            n = max(1, c["hi"] - c["lo"])
            X = lambda k: ox + k / n * w                                          # noqa: E731
            for k in np.flatnonzero(sig["active"]):
                dr.rectangle([X(k), oy, X(k + 1), oy + h], fill=(52, 52, 70))
            for g in (0, 20, 40, 60, 80):
                y = oy + h - g / 80 * h
                dr.line([ox, y, ox + w, y], fill=(60, 60, 64))
                dr.text((6, y - 8), str(g), font=f12, fill=(150, 150, 150))
            for i, (nm, s) in enumerate(sig["sig"].items()):
                y = oy + h - np.minimum(s[c["lo"]:c["hi"] + 1], 80) / 80 * h
                pts = [(X(k), y[k]) for k in range(n + 1)]
                for k in range(n):
                    if np.isfinite(y[k]) and np.isfinite(y[k + 1]):
                        dr.line([pts[k], pts[k + 1]], fill=COL[nm], width=2)
                dr.text((ox + i * 78, oy - 22), LABEL[nm], font=f12, fill=COL[nm])
            dr.line([X(f - c["lo"]), oy, X(f - c["lo"]), oy + h], fill=(255, 255, 255))
        else:
            dr.text((20, TH + S // 2), "이 구간에는 정답에 손 접근 관계가 없음", font=f16, fill=(170, 170, 170))
        for j, v in enumerate(views):
            for i, r in enumerate(ROWS):
                x0, y0 = (i + 1) * S, j * TH
                dr.text((x0 + 6, y0 + 3), f"{LABEL[r]} · {vname[v]}", font=f16, fill=(255, 255, 255))
                if r not in first or f not in first[r]:
                    dr.text((x0 + 110, y0 + S // 2), "결과 없음", font=f16, fill=(200, 120, 120))
                    continue
                q = (BL if r == "W162_A0" or v == "side" else BL1) / "render" / c["id"] / r / f"{v}_{f - first[r][0] + 1:05d}.jpg"
                if not q.exists():
                    missing += 1
                    continue
                im.paste(Image.open(q).convert("RGB").resize((S, S)), (x0, y0 + 24))
        dr.text((6, H - 21), f"{c['id']}   프레임 {f}   {(f - c['lo']) / 30:.2f}초   30 fps 실시간, 몸통 위치는 고정, 후처리 없음", font=f12, fill=(230, 230, 230))
        vw.write(cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR))
    vw.release()
    return f"{path.name} missing images {missing}"


def cmd_compose(a):
    from concurrent.futures import ProcessPoolExecutor
    (BL / "videos").mkdir(parents=True, exist_ok=True)
    todo = [c for c in json.loads((BL / "clips.json").read_text()) if not a.clips or c["id"].startswith(tuple(a.clips.split(",")))]
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(compose_one, todo):
            print(r, flush=True)


def cmd_check(a):
    import w161_rig as R
    from hmr_native.rotation import xyzw_to_matrix
    L6 = R.L6
    tgt, _ = L6.rig_target()
    res = {}
    for c in json.loads((BL / "clips.json").read_text()):
        for run in c["runs"]:
            d = BL / "check" / c["id"] / run
            if not (d / "inspect.json").exists():
                res[f"{c['id']}/{run}"] = "not run"
                continue
            ins, I = json.loads((d / "inspect.json").read_text()), np.load(d / "inspect.npz")
            v = np.load(BL / "actions" / c["id"] / f"{run}_values.npz")
            basis = {k: xyzw_to_matrix(v[k]) for k in v.files if k != "OBJobjectOBJ"}
            P, H, Tl = L6.fk(tgt.rig, basis, len(v["OBJobjectOBJ"]))
            obj = xyzw_to_matrix(v["OBJobjectOBJ"])
            b = json.loads((BL / "actions" / c["id"] / f"{run}_build.json").read_text())["rig"]
            q = np.asarray(b["rest_rotation_wxyz"])
            Rq = xyzw_to_matrix(np.array([q[1], q[2], q[3], q[0]])[None])[0]
            dev = max(float(np.abs((I["tail"][:, j] - I["head"][:, j]) - np.einsum("ij,tjk,tk->ti", Rq, obj, Tl[n] - H[n]) * float(b["scale"][0])).max())
                      for j, n in enumerate(ins["bones"]) if n in H)
            m = ins["mesh"]
            res[f"{c['id']}/{run}"] = {"frames": len(I["frames"]), "bone_vector_max_dev_m": dev, "pass": dev <= 1e-4, "edge_strain_p99_max": float(max(x["edge_strain_p99"] for x in m))}
            print(c["id"], res[f"{c['id']}/{run}"], flush=True)
    (OUT / "check.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("export")
    p.add_argument("--names", required=True)
    p.add_argument("--cond", default="wham")
    p = sub.add_parser("run")
    p.add_argument("--workers", type=int, default=6)
    sub.add_parser("prep")
    p = sub.add_parser("compose")
    p.add_argument("--clips", default="")
    p.add_argument("--workers", type=int, default=5)
    sub.add_parser("check")
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
