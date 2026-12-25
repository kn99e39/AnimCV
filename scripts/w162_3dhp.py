"""MPI-INF-3DHP TRAIN windows for W162 (evidence-only training data; licence: non-commercial, cited in worklog 162).

    python w162_3dhp.py pack  --repo-data <repo>/datasets/mpi_inf_3dhp --out <dir>      local: annotations -> 3dhp_windows.npz
    python w162_3dhp.py crops                                                            server: videos -> W2/data/crops/3dhp/*.npz
    python w162_3dhp.py kp                                                               server, GPU, W161 image: DWPose + depth -> W2/data/3dhp_kp.npz

One window = 48 frames at 12.5 fps (3.84 s).  Every subject and sequence is cut into consecutive windows; each window uses one of the
eight VNect cameras drawn at random, so a moment of the recording is never seen twice.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

CAMS = (0, 1, 2, 4, 5, 6, 7, 8)
T_WIN, FPS_EFF = 48, 12.5
PANEL_T = [int(t) for t in np.linspace(10, 47, 16).round()]        # 16 frames over the last 2.96 s, as in the benchmark panels
VID = Path("/ssd/nd/animcv-data/mpi_inf_3dhp_train")


def fps_table(info_m):
    """(subject, seq) -> fps, read from the dataset's own mpii_get_sequence_info.m."""
    out, subj, seq, fps_subj = {}, None, None, {}
    for ln in Path(info_m).read_text(errors="replace").splitlines():
        s = ln.split("%")[0].strip()
        if s.startswith("case"):
            n = int(s.split()[1])
            ind = len(ln) - len(ln.lstrip())
            if ind <= 5:
                subj, seq = n, None
            else:
                seq = n
                out[(f"S{subj}", seq)] = fps_subj.get(subj, 25)
        elif s.startswith("fps") and subj is not None:
            v = int(s.split("=")[1].strip(" ;"))
            if seq is None:
                fps_subj[subj] = v
            else:
                out[(f"S{subj}", seq)] = v
    return out


def cmd_pack(a):
    import scipy.io as sio
    fps = fps_table(a.info)
    rng = np.random.default_rng(162)
    rows = {q: [] for q in ("subject", "seq", "cam", "frames", "xyz", "uv", "K")}
    for s in range(1, 9):
        for q in (1, 2):
            d = Path(a.repo_data) / f"S{s}" / f"Seq{q}"
            raw = b"".join(p.read_bytes() for p in sorted(d.glob("annot.mat.part-*")))
            m = sio.loadmat(io.BytesIO(raw))
            f0 = m["frames"].ravel().astype(int)
            step = int(round(fps[(f"S{s}", q)] / FPS_EFF))
            cal = {}
            for ln in (d / "camera.calibration").read_text().splitlines():
                w = ln.split()
                if w[:1] == ["name"]:
                    c = int(w[1])
                elif w[:1] == ["intrinsic"]:
                    v = np.array(w[1:], float).reshape(4, 4)
                    cal[c] = v[:3, :3]
            n = (len(f0) - 1) // step // T_WIN
            for i in range(n):
                idx = np.arange(i * T_WIN, (i + 1) * T_WIN) * step
                c = int(rng.choice(CAMS))
                rows["subject"].append(s)
                rows["seq"].append(q)
                rows["cam"].append(c)
                rows["frames"].append(idx)
                rows["xyz"].append(m["annot3"][c, 0][idx].reshape(T_WIN, 28, 3) / 1000.0)
                rows["uv"].append(m["annot2"][c, 0][idx].reshape(T_WIN, 28, 2))
                rows["K"].append(cal[c])
            X, K = rows["xyz"][-1], rows["K"][-1]
            pr = X @ K.T
            print(f"S{s} Seq{q} fps {fps[(f'S{s}', q)]} frames {len(f0)} first index {f0[0]} windows {n} reprojection px {np.abs(pr[..., :2] / pr[..., 2:] - rows['uv'][-1]).mean():.2f}", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "3dhp_windows.npz", **{q: np.asarray(v, np.float32 if q in ("xyz", "uv", "K") else np.int32) for q, v in rows.items()})
    print(len(rows["cam"]), "windows")


def cmd_crops(a):
    import cv2
    from w162_draw import CYAN, SIZE, panel_affine
    from w162_feat import CROP_HW, crop_affine, pack_jpegs
    W2 = Path("/ssd/nd/animcv-w162")
    z = np.load(W2 / "data/3dhp_windows.npz")
    out, pan = W2 / "data/crops/3dhp", W2 / "data/panels3dhp"
    out.mkdir(parents=True, exist_ok=True)
    pan.mkdir(parents=True, exist_ok=True)

    def panel(im, b, uv):
        """Benchmark-style panel (1.5 x box, thin outline around the joints) for the question-tuning set."""
        M = panel_affine(b, SIZE)
        q = cv2.warpAffine(im, M, (SIZE, SIZE), flags=cv2.INTER_AREA)
        lo, hi = uv.min(0), uv.max(0)
        m = 0.05 * (hi - lo).max()
        c = np.clip((np.stack([lo - m, hi + m]) @ M[:, :2].T + M[:, 2]).round(), 1, SIZE - 2).astype(int)
        cv2.rectangle(q, tuple(int(x) for x in c[0]), tuple(int(x) for x in c[1]), CYAN, 2)
        return cv2.imencode(".jpg", q, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].ravel()
    for s in [int(x) for x in a.subjects.split(",")]:
        for q in (1, 2):
            fz = VID / f"S{s}/Seq{q}/vnect_cameras.zip"
            sel = np.flatnonzero((z["subject"] == s) & (z["seq"] == q))
            todo = [i for i in sel if not (out / f"w{i:05d}.npz").exists()]
            if not todo or not fz.exists():
                continue
            zf = zipfile.ZipFile(fz)
            names = {int(Path(n).stem.split("_")[-1]): n for n in zf.namelist() if n.lower().endswith((".avi", ".mp4"))}
            for c in sorted({int(z["cam"][i]) for i in todo}):
                tmp = W2 / "tmp" / f"3dhp_S{s}_{q}_{c}{Path(names[c]).suffix}"
                tmp.write_bytes(zf.read(names[c]))
                cap = cv2.VideoCapture(str(tmp))
                need = {}
                for i in todo:
                    if z["cam"][i] == c:
                        for t, f in enumerate(z["frames"][i]):
                            need.setdefault(int(f), []).append((i, t))
                buf, pb, f = {}, {}, 0
                last = max(need)
                boxes = {i: window_boxes(z["uv"][i], i) for i in todo if z["cam"][i] == c}
                while f <= last:
                    if f in need:
                        ok, im = cap.read()
                        if not ok:
                            break
                        for i, t in need[f]:
                            M = crop_affine(boxes[i][t:t + 1])[0]
                            if t in PANEL_T:
                                pb.setdefault(i, {})[t] = panel(im, boxes[i][t], z["uv"][i, t])
                            buf.setdefault(i, {})[t] = (cv2.imencode(".jpg", cv2.warpAffine(im, M, (CROP_HW[1], CROP_HW[0]), flags=cv2.INTER_AREA if M[0, 0] < 1 else cv2.INTER_LINEAR), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].ravel(), M)
                    elif not cap.grab():
                        break
                    f += 1
                cap.release()
                tmp.unlink()
                for i, d in buf.items():
                    if len(d) == T_WIN:
                        np.savez(out / f"w{i:05d}.npz", **pack_jpegs([d[t][0] for t in range(T_WIN)]), M=np.stack([d[t][1] for t in range(T_WIN)]), box=boxes[i], wh=np.array([2048, 2048]))
                        np.savez(pan / f"w{i:05d}.npz", **{f"source__{q}": v for q, v in pack_jpegs([pb[i][t] for t in PANEL_T]).items()})
                print(f"S{s} Seq{q} cam {c} windows {len(buf)}", flush=True)


def cmd_kp(a):
    """Keypoint evidence of the 3DHP windows with the W161 DWPose and depth models, in the channel order of the G arm:
    u, v (crop coordinates), score, in-mask, near-other, depth relative to the torso, present.  One person per video: in-mask = 1, near-other = 0."""
    import onnxruntime as ort
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    import w161_common as C
    import w161_geom as G
    import w161_perceive as P
    from w162_data import crop_norm
    from w162_feat import CROP_HW, CROP_SCALE, CROPS, Track
    sess = ort.InferenceSession(str(P.WEIGHTS / "dw-ll_ucoco_384.onnx"), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    print(sess.get_providers(), flush=True)
    name = "depth-anything/Depth-Anything-V2-Small-hf"
    proc, net = AutoImageProcessor.from_pretrained(name), AutoModelForDepthEstimation.from_pretrained(name).cuda().eval()
    half = CROP_HW[0] / CROP_SCALE / 2
    box = np.array([CROP_HW[1] / 2 - half, CROP_HW[0] / 2 - half, CROP_HW[1] / 2 + half, CROP_HW[0] / 2 + half])            # subject box in the crop
    eye = np.tile(np.array([[1.0, 0, 0], [0, 1.0, 0]]), (T_WIN, 1, 1))
    ev, idx, t0 = [], [], time.time()
    import cv2
    with ThreadPoolExecutor(6) as pool:
        for fn in sorted((CROPS / "3dhp").glob("w*.npz"))[:a.limit or None]:
            tr = Track(fn)
            M, c, s = P.dw_affine(box)

            def prep(i):
                im = tr.image(i)
                x = cv2.warpAffine(im, M, (P.DW_W, P.DW_H), flags=cv2.INTER_LINEAR)
                return proc(images=[im], return_tensors="np")["pixel_values"][0].astype(np.float32), ((x.astype(np.float32) - P.MEAN) / P.STD).transpose(2, 0, 1)
            it = list(pool.map(prep, range(len(tr))))
            sx, sy = sess.run(None, {"input": np.stack([i[1] for i in it])})
            kp, sc = P.dw_decode(sx, sy, np.repeat(c[None], len(it), 0), np.repeat(s[None], len(it), 0))
            xy, sc = C.wholebody_to_k35(kp.astype(np.float64), sc.astype(np.float64))
            D = []
            for i in range(0, len(it), 8):
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                    d = net(pixel_values=torch.from_numpy(np.stack([x[0] for x in it[i:i + 8]])).cuda()).predicted_depth.float()
                g = torch.from_numpy(np.clip((xy[i:i + 8] + 0.5) / [CROP_HW[1], CROP_HW[0]] * 2 - 1, -1, 1)).float().cuda()
                D.append(torch.nn.functional.grid_sample(d[:, None], g[:, None], mode="bilinear", align_corners=False)[:, 0, 0].cpu().numpy())
            inside = (xy[..., 0] >= 0) & (xy[..., 1] >= 0) & (xy[..., 0] < CROP_HW[1]) & (xy[..., 1] < CROP_HW[0])
            dk = np.where(inside, np.concatenate(D), np.nan)
            f = G.evidence_features(xy, sc, np.repeat(box[None], len(it), 0), np.eye(3), np.ones_like(sc), np.zeros_like(sc), dk)
            pres = f[..., 8]
            ev.append(np.concatenate([np.clip(crop_norm(xy, eye[:len(it)]), -1.5, 1.5) * pres[..., None], np.stack([sc * pres, pres, 0 * pres, f[..., 7], pres], -1)], -1).astype(np.float32))
            idx.append(int(fn.stem[1:]))
            if len(idx) % 50 == 0 or a.limit:
                print(len(idx), fn.stem, "score", round(float(sc.mean()), 2), "body", round(float(sc[:, 5:17].mean()), 2), f"{len(idx) * T_WIN / (time.time() - t0):.0f} frames/s", flush=True)
    np.savez_compressed("/ssd/nd/animcv-w162/data/3dhp_kp.npz" if not a.limit else "/ssd/nd/animcv-w162/tmp/3dhp_kp_check.npz", ev=np.stack(ev), index=np.array(idx))
    print("saved", len(idx), flush=True)


def window_boxes(uv, i):
    """Square person box per frame as for 3DPW TRAIN in W161: 1.2 x joint extent, one random scale and shift per window, smoothed."""
    rng = np.random.default_rng(10_000 + int(i))
    lo, hi = uv.min(1), uv.max(1)
    c, side = (lo + hi) / 2, 1.2 * (hi - lo).max(1)
    side = side * rng.uniform(0.93, 1.08)
    c = c + side[:, None] * rng.uniform(-0.04, 0.04, 2)
    from w162_feat import smooth_track
    c, side = smooth_track(c, 1.6), smooth_track(side[:, None], 1.6)[:, 0]
    return np.concatenate([c - side[:, None] / 2, c + side[:, None] / 2], 1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--repo-data", required=True)
    p.add_argument("--info", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("crops")
    p.add_argument("--subjects", default="1,2,3,4,5,6,7,8")
    p = sub.add_parser("kp")
    p.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    {"pack": cmd_pack, "crops": cmd_crops, "kp": cmd_kp}[a.cmd](a)


if __name__ == "__main__":
    main()
