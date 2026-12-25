"""Side-by-side pictures of the 18 fixed clips: source, WHAM, W161, W162, ground truth on one time axis, camera view and side view.

    python w162_viz.py frames  --arms "W162 GV=GV_hmr2_s0_final" --cond wham [--clips u0,k05]     server, CPU -> W2/viz/<clip>/f#####.jpg
    python w162_viz.py encode  --src <dir> --out <dir>                                            local Windows -> H.264 videos

Every method drives the same body (shape of the 3DPW subject) and is drawn at the ground-truth pelvis position, because none of the compared
methods is evaluated on translation here; only orientation, pose and timing differ.  Nothing is smoothed for the pictures.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
SZ, HEAD = 352, 26


def clip_table(clips_json):
    """[{id, seq, actor, lo, hi}]: the W161 render list (12 W159 / W160 clips and 6 TEST_U windows)."""
    return [{q: c[q] for q in ("id", "seq", "actor", "lo", "hi")} for c in json.loads(Path(clips_json).read_text())]


def motions(c, arms, cond):
    import w161_common as C
    import w161_eval as EV
    import w162_attrib as A
    import w162_common as W
    from w161_data import rot6d_np
    z = EV.load_rec("test", c["seq"], c["actor"])
    name = f"{c['seq']}__a{c['actor']}"
    out = {"WHAM": (A.wham_R(z), z["init_stitched_avail"])}
    out["W161"] = (rot6d_np(np.load(C.W / "preds/test/main/FULL_s0" / f"{name}.npz")["R6"]), np.ones(len(z["valid"]), bool))
    for lab, run in arms.items():
        q = np.load(W.W2 / "preds/test" / cond / run / f"{name}.npz")
        out[lab] = (rot6d_np(q["R6"]), q["covered"])
    out["GT"] = (rot6d_np(z["R_gt"]), z["valid"])
    return z, out


def hand_error(z, R, seq, actor):
    import w161_eval as EV
    e = np.linalg.norm(EV.pred_points(R, z)["hand"] - EV.gt_pts("test", seq, actor)["hand"], axis=-1).mean(1) * 100
    return np.where(z["valid"], e, np.nan)


def side_vertices(V, pelvis, up):
    """Rotate 90 degrees about the vertical through the pelvis: the viewer stands on the image-left side of the camera ray."""
    import w161_common as C
    R = C.rodrigues(np.asarray(up, float)[None] * np.pi / 2)[0]
    return (V - pelvis) @ R.T + pelvis


def one(job):
    import cv2
    import w162_bench as B
    import w162_common as W
    import w162_draw as DR
    from w161_perceive import image_path
    c, arms, cond, out = job
    cv2.setNumThreads(1)
    d = Path(out) / c["id"]
    d.mkdir(parents=True, exist_ok=True)
    z, M = motions(c, arms, cond)
    r = DR.record("test", c["seq"], c["actor"])
    n = c["hi"] - c["lo"] + 1
    from w162_feat import smooth_track
    obs = r["obs_box"].astype(float)
    ok = np.isfinite(obs).all(1)
    t = np.arange(len(obs))
    box = np.stack([np.interp(t, t[ok], obs[ok, i]) for i in range(4)], 1)
    cs = smooth_track(np.concatenate([(box[:, :2] + box[:, 2:]) / 2, (box[:, 3] - box[:, 1])[:, None]], 1), 5.0)
    err = {k: hand_error(z, R, c["seq"], c["actor"]) for k, (R, _) in M.items() if k != "GT"}
    root = r["root"].copy()
    v = r["valid"]
    if not v.all():
        for i in range(3):
            root[:, i] = np.interp(t, t[v], root[v, i])
    cols = ["source"] + list(M)
    color = {"WHAM": (90, 160, 240), "W161": (200, 120, 200), "GT": (120, 220, 120)}
    pal = [(255, 170, 60), (80, 220, 230)]
    for i, k in enumerate(arms):
        color[k] = pal[i % 2]
    ymax = 40.0
    for f in range(c["lo"], c["hi"] + 1):
        im = np.full((2 * (SZ + HEAD), SZ * len(cols), 3), 24, np.uint8)
        aff = DR.panel_affine(np.array([cs[f, 0] - cs[f, 2] / 2, cs[f, 1] - cs[f, 2] / 2, cs[f, 0] + cs[f, 2] / 2, cs[f, 1] + cs[f, 2] / 2]), SZ, 1.2)
        s = cv2.imread(str(image_path(c["seq"], f)))
        im[HEAD:HEAD + SZ, :SZ] = cv2.warpAffine(s, aff, (SZ, SZ), flags=cv2.INTER_AREA if aff[0, 0] < 1 else cv2.INTER_LINEAR)
        cv2.putText(im, "Source video", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        for j, (k, (R, av)) in enumerate(M.items()):
            x = (j + 1) * SZ
            lab = {"GT": "Ground truth", "W161": "W161 (FULL)"}.get(k, k)
            cv2.putText(im, lab, (x + 6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color[k], 1, cv2.LINE_AA)
            cv2.putText(im, "side view", (x + 6, SZ + HEAD + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1, cv2.LINE_AA)
            if not av[f]:
                cv2.putText(im, "no tracking" if k != "GT" else "no ground truth", (x + 90, HEAD + SZ // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 120, 200), 1, cv2.LINE_AA)
                if k == "GT":
                    continue
            V, F = DR.mesh(R[f:f + 1], r["betas"], str(r["gender"]), root[f:f + 1])
            im[HEAD:HEAD + SZ, x:x + SZ] = DR.render_mesh(V[0], F, r["K"], aff, size=SZ, ss=1)
            S = side_vertices(V[0], root[f], r["up"][f])
            im[2 * HEAD + SZ:, x:x + SZ] = DR.render_mesh(S, F, r["K"], aff, size=SZ, ss=1)
        # hand error over time below the source
        x0, y0, w, h = 34, SZ + 2 * HEAD + 6, SZ - 44, SZ - 40
        cv2.putText(im, "hand error, mean of both hands (cm)", (6, SZ + HEAD + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
        for g in (0, 10, 20, 30, 40):
            y = int(y0 + h - g / ymax * h)
            cv2.line(im, (x0, y), (x0 + w, y), (60, 60, 60), 1)
            cv2.putText(im, str(g), (4, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1, cv2.LINE_AA)
        for k, e in err.items():
            seg = e[c["lo"]:c["hi"] + 1]
            p = np.stack([x0 + np.arange(n) / max(n - 1, 1) * w, y0 + h - np.minimum(seg, ymax) / ymax * h], 1)
            for i in range(n - 1):
                if np.isfinite(p[i:i + 2]).all():
                    cv2.line(im, tuple(int(q) for q in p[i]), tuple(int(q) for q in p[i + 1]), color[k], 1, cv2.LINE_AA)
        xc = int(x0 + (f - c["lo"]) / max(n - 1, 1) * w)
        cv2.line(im, (xc, y0), (xc, y0 + h), (255, 255, 255), 1)
        cv2.putText(im, f"{c['id']}  frame {f}  {(f - c['lo']) / 30:.2f} s", (6, 2 * (SZ + HEAD) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.imwrite(str(d / f"f{f:05d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 88])
    m = {k: float(np.nanmean(e[c["lo"]:c["hi"] + 1])) for k, e in err.items()}
    (d / "error.json").write_text(json.dumps(m))
    return c["id"], m


def cmd_frames(a):
    from multiprocessing import Pool
    import w162_common as W
    arms = dict(x.split("=") for x in a.arms.split(";") if x)
    cl = [c for c in clip_table(a.table) if not a.clips or c["id"].startswith(tuple(a.clips.split(",")))]
    with Pool(a.workers) as p:
        for r in p.imap_unordered(one, [(c, arms, a.cond, str(W.W2 / a.dir)) for c in cl]):
            print(r, flush=True)


def cmd_encode(a):
    import cv2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for d in sorted(Path(a.src).iterdir()):
        fr = sorted(d.glob("f*.jpg"))
        if not fr:
            continue
        h, w = cv2.imread(str(fr[0])).shape[:2]
        p = out / f"{d.name}.mp4"
        vw = cv2.VideoWriter(str(p), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), 30.0, (w, h))
        assert vw.isOpened()
        for f in fr:
            vw.write(cv2.imread(str(f)))
        vw.release()
        print(p.name, len(fr), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("frames")
    p.add_argument("--arms", required=True)
    p.add_argument("--cond", default="wham")
    p.add_argument("--clips", default="")
    p.add_argument("--dir", default="viz")
    p.add_argument("--table", default="/ssd/nd/animcv-w162/data/render_clips18.json")
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("encode")
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
