#!/usr/bin/env python3
"""W161 rig videos (spec 6.4): BaseRig motion of the rig stage rendered with the unchanged W159 Blender modes.

Clips: the 12 W159/W160 clips plus 6 TEST_U windows chosen from GT relation labels only (render_clips.json, logged
before any TEST metric was read).  Seed 0 is rendered.  Tiles:
    WHAM_A0 / WHAM_A1      stitched WHAM, rotation transfer / W160 proximity relations
    FULL_A0 / FULL_A1L     W161 model, rotation transfer / learned relation weights
    GT_A1                  3DPW reference with W160 proximity relations (oracle input)

    python scripts/w161_render.py prep      local CPU: rig values, Blender state files, job list
    python scripts/w161_render.py compose   videos from the collected renders and source crops
    python scripts/w161_render.py check     V5 / V6: Blender read-back vs Python FK, skin strain, FBX re-import
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from hmr_native import action as AC  # noqa: E402
from hmr_native.rotation import quat_xyzw, xyzw_to_matrix  # noqa: E402

import w160_core as C6  # noqa: E402
import w160_local as L6  # noqa: E402
import w161_rig as RG  # noqa: E402

BL = ROOT / "result/w161/blender"      # mirrored to vislab70 /ssd/nd/animcv-w161/blender/srv
SRV = "/work/srv"
RUNS = ("WHAM_A0", "WHAM_A1", "FULL_A0", "FULL_A1L", "GT_A1")
LABEL = {"WHAM_A0": "WHAM · 회전 전달", "WHAM_A1": "WHAM · W160 관계 보정", "FULL_A0": "W161 모델 · 회전 전달",
         "FULL_A1L": "W161 모델 · 학습된 관계", "GT_A1": "3DPW 정답 · W160 관계 보정"}
REF_KO = {"face": "얼굴", "head": "머리", "neck": "목", "own_shoulder": "같은 쪽 어깨", "other_shoulder": "반대쪽 어깨", "chest": "가슴", "other_hand": "반대 손"}
EXPORT = ("k05", "u0", "u2")           # clips whose FULL_A1L FBX is exported and re-imported


def clip_list():
    out = []
    for c in L6.clips():
        cid = c["clip_id"]
        lo, hi = c["interval"]
        out.append({"id": cid, "seq": cid[4:].rsplit("_a", 1)[0], "actor": int(cid[-1]), "lo": lo, "hi": hi})
    for i, c in enumerate(json.loads((ROOT / "result/w161/results/render_clips.json").read_text())["selected"]):
        out.append({"id": f"u{i}_{c['seq']}_a{c['actor']}", "seq": c["seq"], "actor": c["actor"], "lo": c["start"], "hi": c["end"]})
    return out


def views_of(c):
    return ("cu",) if c["id"].startswith("k00") else ("src", "cu")


def srv(p):
    return SRV + "/" + str(Path(p).relative_to(BL)).replace("\\", "/")


def job(mode, log, **kw):
    a = ["/work/docker/drun.sh", "-t", "4", "-P", "/work/repo/scripts/w159_blender.py", "--", mode]
    for k, v in kw.items():
        a += ["--" + k.replace("_", "-"), str(v)]
    return {"mode": mode, "log": srv(log), "argv": a}


def rig_values(z, tgt, A):
    """{run: (frames, basis, object quaternion)} on the whole sequence (weights are smoothed before any cut)."""
    from hmr_native.chain import chain_transfer
    valid = z["valid"].astype(bool)
    out = {}
    for name, pre, avail, P, todo in (("WHAM", "st", z["st_avail"].astype(bool), None, ("A0", "A1")),
                                      ("FULL", "full0", np.ones(len(valid), bool), z["full0_rel"], ("A0", "A1L")),
                                      ("GT", "gt", np.ones(len(valid), bool), None, ("A1",))):
        idx = np.where(valid & avail)[0]
        st = RG.build_state(z, pre, idx, name)
        src = RG.source_of(st, z, pre, idx, A)
        res = chain_transfer(st, tgt.rig, A, L6.PROFILE)
        b0 = L6.basis_of(dict(res.values.items()))
        obj = np.asarray(res.values["__object__"])
        for r in todo:
            b = b0
            if r == "A1":
                b = C6.realize(tgt, b0, C6.source_relations(src, tgt), src.frac)[0]
            elif r == "A1L":
                b = C6.realize(tgt, b0, RG.adapter_relations(src, tgt, P[idx]), src.frac)[0]
            out[f"{name}_{r}"] = (idx, b, obj)
    return out


def cmd_prep(a):
    tgt, A = L6.rig_target()
    rig, rest = "/work/repo/examples/skinned_mannequin/BaseRig_Skinned.fbx", "/work/repo/examples/e2e_demo/baserig_blender_rest.json"
    rq = [1.0, -1.410649872468639e-07, 0.0, 0.0]          # BaseRig rest rotation (identical in every W159 build report)
    builds, renders, inspects, exports, cache = [], [], [], [], {}
    for c in clip_list():
        key = (c["seq"], c["actor"])
        if key not in cache:
            cache = {key: rig_values(dict(np.load(RG.IN / f"{c['seq']}__a{c['actor']}.npz")), tgt, A)}
        d = BL / "actions" / c["id"]
        d.mkdir(parents=True, exist_ok=True)
        c["runs"] = {}
        for run in RUNS:
            fr, b, obj = cache[key][run]
            sel = np.where((fr >= c["lo"]) & (fr <= c["hi"]))[0]
            if len(sel) < 2:
                continue
            f = fr[sel]
            vals = {"__object__": obj[sel], **{k: quat_xyzw(v[sel], True) for k, v in b.items()}}
            L6.save_values(d / f"{run}_values.npz", vals)
            src = {"kind": "W161", "run": run, "clip": c["id"], "seed": 0, "translation": "not keyed (contract)", "profile": L6.PROFILE.profile_id}
            sj, pv = d / f"{run}_state.json", d / f"{run}_provenance.json"
            sj.unlink(missing_ok=True)
            AC.write_states_file(sj, run, AC.animation_state(f, L6.PROFILE.channels, vals, "BaseRig", src, {"kind": "W161_REALIZATION"}))
            pv.write_text(json.dumps({"w161": src, "first_native_frame": int(f[0]), "keys": len(f)}))
            np.save(d / f"{run}_frames.npy", f)
            blend = d / f"{run}.blend"
            builds.append(job("build", d / f"{run}.build.log", rig=rig, rest=rest, states=srv(sj), state_name=run, action_name=f"W161 {c['id']} {run}",
                              out_blend=srv(blend), provenance=srv(pv), report=srv(d / f"{run}_build.json"), fps=30))
            frames = [int(x - f[0] + 1) for x in f]
            vv = L6.views(c["id"], rq)
            jp = d / f"{run}_render_jobs.json"
            jp.write_text(json.dumps({"size": L6.SIZE, "lens": 50, "grid_location": [0.0, 0.0, 0.0], "views": [vv[v] for v in views_of(c)], "frames": frames}))
            rd = BL / "render" / c["id"] / run
            renders.append(dict(job("render", d / f"{run}_render.log", blend=srv(blend), jobs=srv(jp), out_dir=srv(rd)), jpeg_dir=srv(rd),
                                frames=len(frames) * len(views_of(c))))
            c["runs"][run] = {"first": int(f[0]), "n": len(f)}
            if run in ("FULL_A0", "FULL_A1L"):
                dd = BL / "check" / c["id"] / run
                dd.mkdir(parents=True, exist_ok=True)
                (dd / "frames.json").write_text(json.dumps(frames))
                ex = run == "FULL_A1L" and c["id"].startswith(EXPORT)
                inspects.append(job("inspect", dd / "inspect.log", blend=srv(blend), frames=srv(dd / "frames.json"), out_npz=srv(dd / "inspect.npz"),
                                    report=srv(dd / "inspect.json"), vertices="1" if ex else "0"))
                if ex:
                    fa, fs = BL / "assets" / f"{c['id']}_anim_only.fbx", BL / "assets" / f"{c['id']}_skinned.fbx"
                    fa.parent.mkdir(exist_ok=True)
                    exports.append([job("export", dd / "export.log", blend=srv(blend), fbx_anim=srv(fa), fbx_skinned=srv(fs), report=srv(dd / "export.json"), simplify="0"),
                                    job("reimport", dd / "re.log", fbx=srv(fs), frames=srv(dd / "frames.json"), out_npz=srv(dd / "re.npz"),
                                        report=srv(dd / "re.json"), vertices="1")])
        print(c["id"], c["runs"], flush=True)
        (BL / "clips.json").parent.mkdir(exist_ok=True)
    cl = clip_list()
    (BL / "clips.json").write_text(json.dumps([{**c, "views": views_of(c)} for c in cl], indent=1))
    (BL / "remote").mkdir(exist_ok=True)
    (BL / "remote/jobs.json").write_text(json.dumps({"builds": builds, "renders": renders, "inspects": inspects, "exports": exports}))
    print(len(builds), "builds", sum(r["frames"] for r in renders), "render frames", len(inspects), "inspects", len(exports), "exports")


# ------------------------------------------------------------------------------------------------- videos -------
def dist_signal(c):
    """GT / WHAM / model hand-to-reference distance (cm, source geometry): the reference with most GT-active frames."""
    z = np.load(RG.IN / f"{c['seq']}__a{c['actor']}.npz")
    act = z["active"].astype(bool)[c["lo"]:c["hi"] + 1] & z["valid"].astype(bool)[c["lo"]:c["hi"] + 1, None]
    n = act.sum(0)
    if n.max() == 0:
        return None
    i = int(n.argmax())
    h, ref = RG.CLASSES[i].split(":")
    J = {"neck": 12, "own_shoulder": 16 if h == "L" else 17, "other_shoulder": 17 if h == "L" else 16, "chest": 9}

    def d(pre):
        lm, jt = z[f"{pre}_lm"], z[f"{pre}_joints"]
        hand = lm[:, 2 if h == "L" else 3]
        p = lm[:, 0] if ref == "face" else lm[:, 1] if ref == "head" else lm[:, 3 if h == "L" else 2] if ref == "other_hand" else jt[:, J[ref]]
        return np.linalg.norm(hand - p, axis=-1) * 100
    v = z["valid"].astype(bool)
    s = {"3DPW 정답": np.where(v, d("gt"), np.nan), "WHAM": np.where(v & z["st_avail"].astype(bool), d("st"), np.nan), "W161 모델": np.where(v, d("full0"), np.nan)}
    return {"cls": f"{'왼손' if h == 'L' else '오른손'}–{REF_KO[ref]}", "sig": s, "active": act[:, i]}


def cmd_compose(a):
    from concurrent.futures import ProcessPoolExecutor
    out = BL / "videos"
    out.mkdir(exist_ok=True)
    todo = [(c, v) for c in json.loads((BL / "clips.json").read_text()) for v in c["views"] if not a.clips or c["id"].startswith(tuple(a.clips))]
    with ProcessPoolExecutor(6) as ex:
        for r in ex.map(compose_one, todo):
            print(r, flush=True)


def compose_one(cv_):
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    c, view = cv_
    S_ = L6.SIZE
    F = lambda n: ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", n)  # noqa: E731
    f17, f13 = F(17), F(13)
    first = {r: np.load(BL / "actions" / c["id"] / f"{r}_frames.npy") for r in RUNS if (BL / "actions" / c["id"] / f"{r}_frames.npy").exists()}
    sig = dist_signal(c)
    tiles = [("src", 0, 0), ("WHAM_A0", 1, 0), ("WHAM_A1", 2, 0), ("GT_A1", 3, 0), ("plot", 0, 1), ("FULL_A0", 1, 1), ("FULL_A1L", 2, 1)]
    W_, TH = S_ * 4, S_ + 34
    H_ = TH * 2 + 28
    path = BL / "videos" / f"{c['id']}_{view}.mp4"
    vw = cv2.VideoWriter(str(path), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), 30.0, (W_, H_))      # Windows H.264 encoder
    if not vw.isOpened():
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W_, H_))
    missing = 0
    col = {"3DPW 정답": (120, 220, 120), "WHAM": (240, 160, 90), "W161 모델": (110, 170, 255)}
    for f in range(c["lo"], c["hi"] + 1):
        im = Image.new("RGB", (W_, H_), (24, 24, 26))
        dr = ImageDraw.Draw(im)
        for t, cx, cy in tiles:
            x0, y0 = cx * S_, cy * TH
            if t == "plot":
                dr.text((x0 + 8, y0 + 6), "손–기준부위 거리 (cm)" + (f"  {sig['cls']}" if sig else ""), font=f17, fill=(255, 255, 255))
                if sig is None:
                    dr.text((x0 + 20, y0 + S_ // 2), "이 구간에는 GT 관계가 없음", font=f17, fill=(170, 170, 170))
                    continue
                ox, oy, w, h = x0 + 40, y0 + 44, S_ - 56, S_ - 60
                n, ymax = c["hi"] - c["lo"], 80.0
                X = lambda k: ox + k / max(1, n) * w  # noqa: E731
                for k in np.where(sig["active"])[0]:
                    dr.rectangle([X(k), oy, X(k + 1), oy + h], fill=(52, 52, 70))
                for g in (0, 20, 40, 60, 80):
                    y = oy + h - g / ymax * h
                    dr.line([ox, y, ox + w, y], fill=(60, 60, 64))
                    dr.text((ox - 30, y - 9), str(g), font=f13, fill=(150, 150, 150))
                for i, (nm, s) in enumerate(sig["sig"].items()):
                    y = oy + h - np.minimum(s[c["lo"]:c["hi"] + 1], ymax) / ymax * h
                    for k in range(n):
                        if np.isfinite(y[k]) and np.isfinite(y[k + 1]):
                            dr.line([X(k), y[k], X(k + 1), y[k + 1]], fill=col[nm], width=2)
                    dr.text((ox + 6 + i * 100, oy + 2), nm, font=f13, fill=col[nm])
                dr.line([X(f - c["lo"]), oy, X(f - c["lo"]), oy + h], fill=(255, 255, 255))
                continue
            dr.text((x0 + 8, y0 + 6), "원본 영상" if t == "src" else LABEL[t], font=f17, fill=(255, 255, 255))
            if t == "src":
                p = BL / "crops" / c["id"] / f"f{f:05d}.jpg"
            elif t in first and f in first[t]:
                p = BL / "render" / c["id"] / t / f"{view}_{f - first[t][0] + 1:05d}.jpg"
            else:
                dr.text((x0 + S_ // 2 - 80, y0 + S_ // 2), "추적 없음" if t.startswith("WHAM") else "정답 없음", font=f17, fill=(200, 120, 120))
                continue
            if not p.exists():
                missing += 1
                continue
            im.paste(Image.open(p).convert("RGB").resize((S_, S_)), (x0, y0 + 34))
        dr.text((8, H_ - 23), f"{c['id']}   프레임 {f}   {(f - c['lo']) / 30:.2f}초   (실시간 30 fps, 몸통 위치는 고정)", font=f13, fill=(230, 230, 230))
        vw.write(cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR))
    vw.release()
    if missing:
        raise RuntimeError(f"{path.name}: {missing} expected images missing")
    return path.name


# ------------------------------------------------------------------------------------------------- check --------
def cmd_check(a):
    import w159_local as L9
    import w159_core as TR  # noqa: F401
    tgt, _ = L6.rig_target()
    res = {}
    for c in json.loads((BL / "clips.json").read_text()):
        for run in ("FULL_A0", "FULL_A1L"):
            d = BL / "check" / c["id"] / run
            if not (d / "inspect.json").exists():
                continue
            ins, I = json.loads((d / "inspect.json").read_text()), np.load(d / "inspect.npz")
            v = np.load(BL / "actions" / c["id"] / f"{run}_values.npz")
            basis = {k: xyzw_to_matrix(v[k]) for k in v.files if k != "OBJobjectOBJ"}
            P, H, Tl = L6.fk(tgt.rig, basis, len(v["OBJobjectOBJ"]))
            obj = xyzw_to_matrix(v["OBJobjectOBJ"])
            b = json.loads((BL / "actions" / c["id"] / f"{run}_build.json").read_text())["rig"]
            rq = np.asarray(b["rest_rotation_wxyz"])
            Rq = xyzw_to_matrix(np.array([rq[1], rq[2], rq[3], rq[0]])[None])[0]
            dev = max(float(np.abs((I["tail"][:, j] - I["head"][:, j]) - np.einsum("ij,tjk,tk->ti", Rq, obj, Tl[bn] - H[bn]) * float(b["scale"][0])).max())
                      for j, bn in enumerate(ins["bones"]) if bn in H)
            m = ins["mesh"]
            r = {"frames": len(I["frames"]), "bone_vector_max_dev_m": dev, "V6_pass": dev <= 1e-4,
                 "edge_strain_p99_max": float(max(x["edge_strain_p99"] for x in m)),
                 "frames_tri_area_lt_0.25": int(sum(x["tri_area_ratio_lt_0.25"] > 0 for x in m))}
            if (d / "re.json").exists():
                rj = json.loads((d / "re.json").read_text())
                r["reimport"] = L9._cmp_npz(d / "inspect.npz", d / "re.npz", ins["bones"], rj["bones"])
            res[f"{c['id']}/{run}"] = r
            print(c["id"], run, r, flush=True)
    (ROOT / "result/w161/rig/check.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prep", "compose", "check"))
    ap.add_argument("--clips", nargs="*")
    a = ap.parse_args()
    {"prep": cmd_prep, "compose": cmd_compose, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
