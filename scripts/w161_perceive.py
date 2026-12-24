"""W161 observation layer (declaration "observation_layer"): GT boxes / prompts, SAM 2.1 subject masklets, DWPose
whole-body keypoints, Depth Anything V2 relative depth.

    gtboxes                      (CPU, wham-env)  W/perception/gt/<split>/<seq>__a<k>.npz
    sam2    --split S            (GPU, docker)    W/perception/sam2/<split>/<seq>__a<k>.npz
    dwpose  --split S            (GPU, docker)    W/perception/dwpose/<split>/<seq>__a<k>.npz   (val/test need W/assoc)
    depth   --split S            (GPU, docker)    W/perception/depth/<split>/<seq>__a<k>.npz    (needs dwpose)

Boxes are xyxy in full-resolution pixels.  Box scale = sqrt(w * h) of the box (G0.3).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w161_common as C  # noqa: E402

P = C.W / "perception"
WEIGHTS = C.W / "weights"
SPLITS = ("train", "validation", "test")
MIN_AREA_PX = 200
CHUNK = 300
DS = 4                                                                  # stored mask downsampling


def seqs_of(split):
    return sorted(p.stem for p in (C.SEQ3DPW / split).glob("*.pkl") if p.stem not in C.GT_CORRUPT)


def actors_of(split, seq):
    return sorted(int(p.stem.split("__a")[1]) for p in (C.W / "gt/3dpw" / split).glob(f"{seq}__a*.npz"))


def image_path(seq, f):
    return C.IMG3DPW / seq / f"image_{f:05d}.jpg"


def box_of(uv, ok=None):
    if ok is not None:
        uv = uv[ok]
    if len(uv) == 0 or not np.isfinite(uv).all():
        return np.full(4, np.nan)
    return np.array([uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()])


def expand(b, f):
    c, h = (b[:2] + b[2:]) / 2, (b[2:] - b[:2]) / 2 * (1 + f)
    return np.concatenate([c - h, c + h])


# ------------------------------------------------------------------------------------------ GT boxes (CPU) -------
def cmd_gtboxes(a):
    from PIL import Image
    sub = None
    rep = []
    for split in SPLITS:
        for seq in seqs_of(split):
            s = C.load_3dpw(split, seq)
            W_, H_ = Image.open(image_path(seq, 0)).size
            for k in range(len(s["poses"])):
                g0 = C.actor_gt(s, k)
                body = C.Body(g0["gender"])
                if sub is None:
                    v, _ = body.rest(np.zeros(10))
                    sub = C.fps_subset(v, 1500)
                    full = C.regions(body)
                    hands = {h: full[f"hand_{h}"] for h in C.HANDS}
                gt = C.actor_gt(s, k, body)
                verts = np.concatenate([sub, [C.NOSE_VERTEX], hands["L"], hands["R"]])
                parts = [body.forward(gt["R"][i:i + 400], gt["betas"], gt["trans_c"][i:i + 400], verts=verts)
                         for i in range(0, len(gt["R"]), 400)]
                Vc, Jc = np.concatenate([q["verts"] for q in parts]), np.concatenate([q["joints"] for q in parts])
                n = len(sub)
                uvV, uvJ = C.project(gt["K"], Vc), C.project(gt["K"], Jc)
                nose = uvV[:, n]
                hc = np.stack([C.project(gt["K"], Vc[:, n + 1:n + 1 + len(hands["L"])].mean(1)),
                               C.project(gt["K"], Vc[:, n + 1 + len(hands["L"]):].mean(1))], 1)
                T = len(Jc)
                okV, okJ = Vc[:, :n, 2] > 0.05, Jc[..., 2] > 0.05
                box_mesh = np.stack([box_of(uvV[t, :n], okV[t]) for t in range(T)])
                box_joints = np.stack([box_of(uvJ[t], okJ[t]) for t in range(T)])
                valid = gt["valid"]
                vf = np.where(valid)[0]
                prompt = None
                if len(vf):
                    t0 = int(vf[0])
                    pb = expand(box_joints[t0], 0.10)
                    pb = np.clip(pb, 0, [W_ - 1, H_ - 1, W_ - 1, H_ - 1])
                    prompt = {"frame": t0, "box": pb.tolist()}
                out = P / "gt" / split
                out.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out / f"{seq}__a{k}.npz", box_mesh=box_mesh, box_joints=box_joints, joints_uv=uvJ.astype(np.float32),
                                    joints_z=Jc[..., 2].astype(np.float32), nose_uv=nose, hand_uv=hc, valid=valid, image_wh=np.array([W_, H_]),
                                    prompt_frame=-1 if prompt is None else prompt["frame"],
                                    prompt_box=np.full(4, np.nan) if prompt is None else np.array(prompt["box"]))
                rep.append({"split": split, "seq": seq, "actor": k, "frames": T, "valid": int(valid.sum()), "image_wh": [W_, H_], "prompt": prompt})
                print(split, seq, k, prompt, flush=True)
    (P / "gt/prompts.json").write_text(json.dumps(rep, indent=1))


# ------------------------------------------------------------------------------------------ SAM 2.1 (GPU) -------
def downsample_mask(m):
    H, W = m.shape
    h, w = H // DS, W // DS
    return m[:h * DS, :w * DS].reshape(h, DS, w, DS).mean((1, 3)) >= 0.5


def sam2_track(pred, torch, seq, order, prompt_box, tmp, chunk_len=CHUNK):
    """Propagate one object along `order` (list of frame ids; prompt at order[0]) in chunks of CHUNK frames.
    Returns {frame: (mask_full_bool or None, max_logit)} and chunk log."""
    res, log = {}, []
    pos, prompt = 0, ("box", prompt_box)
    while True:
        chunk = order[pos:pos + chunk_len]
        if os.path.exists(tmp):
            shutil.rmtree(tmp)
        os.makedirs(tmp)
        for i, f in enumerate(chunk):
            os.symlink(image_path(seq, f), os.path.join(tmp, f"{i:05d}.jpg"))
        st = pred.init_state(video_path=tmp, offload_video_to_cpu=True, offload_state_to_cpu=True)
        if prompt[0] == "box":
            pred.add_new_points_or_box(st, frame_idx=0, obj_id=1, box=np.asarray(prompt[1], np.float32))
        else:
            pred.add_new_mask(st, frame_idx=0, obj_id=1, mask=prompt[1])
        last_ok = None
        for fi, _, logits in pred.propagate_in_video(st):
            lg = logits[0, 0].float()
            m = (lg > 0).cpu().numpy()
            f = chunk[fi]
            if fi == 0 and pos > 0:
                continue                                          # overlap frame: keep the earlier chunk's result
            ok = m.sum() >= MIN_AREA_PX
            res[f] = (m if ok else None, float(lg.max().item()))
            if ok and fi > 0:
                last_ok = (fi, m)
        pred.reset_state(st)
        del st
        torch.cuda.empty_cache()
        log.append({"start": int(chunk[0]), "n": len(chunk), "prompt": prompt[0], "last_ok": None if last_ok is None else int(last_ok[0])})
        if pos + len(chunk) >= len(order):
            break
        if last_ok is not None and last_ok[0] >= chunk_len // 2:
            pos, prompt = pos + last_ok[0], ("mask", last_ok[1])
        elif last_ok is not None:                                 # object lost early: stale mask re-prompt half a chunk on
            pos, prompt = pos + chunk_len // 2, ("mask", last_ok[1])
            log[-1]["stale_reprompt"] = True
        else:
            pos = pos + len(chunk) - 1
            log[-1]["stale_reprompt"] = True
    return res, log


def cmd_sam2(a):
    import torch
    from sam2.build_sam import build_sam2_video_predictor
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if a.threads:
        torch.set_num_threads(a.threads)
    pred = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_s.yaml", str(WEIGHTS / "sam2.1_hiera_small.pt"), device=a.device)
    out = P / ("sam2" if not a.smoke else "sam2_smoke") / a.split
    out.mkdir(parents=True, exist_ok=True)
    tmp = str(C.W / "tmp" / f"sam2_{a.split}")
    seqs = a.seqs or seqs_of(a.split)
    for seq in seqs:
        for k in actors_of(a.split, seq):
            fn = out / f"{seq}__a{k}.npz"
            if fn.exists():
                continue
            g = np.load(P / "gt" / a.split / f"{seq}__a{k}.npz")
            T = len(g["valid"]) if not a.smoke else min(a.smoke, len(g["valid"]))
            W_, H_ = [int(x) for x in g["image_wh"]]
            p0 = int(g["prompt_frame"])
            t0 = time.time()
            m4 = np.zeros((T, H_ // DS, W_ // DS), bool)
            box = np.full((T, 4), np.nan)
            area = np.zeros(T, np.int32)
            logit = np.full(T, np.nan, np.float32)
            logs = {}
            if p0 >= 0:
                with torch.inference_mode(), torch.autocast(a.device, dtype=torch.bfloat16, enabled=a.device == "cuda"):
                    for name, order in (("fwd", list(range(p0, T))), ("rev", list(range(p0, -1, -1)))):
                        if len(order) < 2 and name == "rev":
                            continue
                        res, logs[name] = sam2_track(pred, torch, seq, order, g["prompt_box"], tmp, a.chunk)
                        for f, (m, lg) in res.items():
                            if name == "rev" and f == p0:
                                continue
                            logit[f] = lg
                            if m is not None:
                                m4[f] = downsample_mask(m)
                                ys, xs = np.nonzero(m)
                                box[f] = [xs.min(), ys.min(), xs.max(), ys.max()]
                                area[f] = len(xs)
            np.savez_compressed(fn, mask4=np.packbits(m4, axis=-1), mask4_shape=np.array(m4.shape), box=box, area=area, logit=logit,
                                present=area > 0, chunks=json.dumps(logs))
            print(a.split, seq, k, T, f"present {int((area > 0).sum())}/{T}", f"{time.time() - t0:.0f}s", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)


def load_mask4(fn):
    z = np.load(fn)
    sh = tuple(z["mask4_shape"])
    return np.unpackbits(z["mask4"], axis=-1, count=sh[-1]).astype(bool).reshape(sh), z


# ------------------------------------------------------------------------------------------ DWPose (GPU) --------
DW_W, DW_H = 288, 384
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)


def dw_affine(box):
    """xyxy -> (2x3 affine image->input, centre, scale (w,h)) with RTMPose padding 1.25 and aspect fix."""
    x0, y0, x1, y1 = box
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    w, h = (x1 - x0) * 1.25, (y1 - y0) * 1.25
    ar = DW_W / DW_H
    if w > h * ar:
        h = w / ar
    else:
        w = h * ar
    s = np.array([w, h])
    src = np.array([c, c + [0, -h / 2], c + [-w / 2, -h / 2]], np.float32)
    dst = np.array([[DW_W / 2, DW_H / 2], [DW_W / 2, 0], [0, 0]], np.float32)
    import cv2
    return cv2.getAffineTransform(src, dst), c, s


def dw_decode(sx, sy, c, s):
    """simcc (N,133,576), (N,133,768) -> keypoints (N,133,2) image px, scores (N,133)."""
    ix, iy = sx.argmax(-1), sy.argmax(-1)
    vx, vy = sx.max(-1), sy.max(-1)
    sc = np.minimum(vx, vy)
    loc = np.stack([ix, iy], -1).astype(np.float32) / 2.0                  # simcc split ratio 2
    kp = loc / np.array([DW_W, DW_H]) * s[:, None] + c[:, None] - s[:, None] / 2
    return kp, sc


def square_box(b, factor):
    """xyxy extent -> WHAM-convention square box (side = factor * max extent side, same centre)."""
    c = (b[..., :2] + b[..., 2:]) / 2
    h = (b[..., 2:] - b[..., :2]).max(-1, keepdims=True) * factor / 2
    return np.concatenate([c - h, c + h], -1)


def subject_boxes(split, seq, k, T):
    """(T,4) square subject boxes (WHAM convention) and source codes for DWPose: train = jittered square box of the
    GT-projected SMPL joints, factor 1.2 (1); val/test = associated WHAM track box (2), else subject-mask box with the
    detector factor 1.05 (3), else none (0).  Boxes for val/test come from w161_assoc.py."""
    if split == "train":
        g = np.load(P / "gt" / split / f"{seq}__a{k}.npz")
        bb = square_box(g["box_joints"], 1.2)
        rng = np.random.default_rng(zlib.crc32(f"{seq}__a{k}".encode()))
        knots = np.arange(0, T + 30, 30)
        J = rng.uniform(-1, 1, (len(knots), 3)) * [0.05, 0.05, 0.10]       # centre shift (frac of side), log-scale
        jt = np.stack([np.interp(np.arange(T), knots, J[:, i]) for i in range(3)], 1)
        c, side = (bb[:, :2] + bb[:, 2:]) / 2, bb[:, 2:3] - bb[:, 0:1]
        c = c + jt[:, :2] * side
        side = side * np.exp(jt[:, 2:3])
        bb = np.concatenate([c - side / 2, c + side / 2], 1)
        src = np.where(np.isfinite(bb).all(1) & g["valid"], 1, 0).astype(np.int8)
        return bb, src
    z = np.load(C.W / "assoc" / split / f"{seq}__a{k}.npz")
    return z["subject_box"], z["subject_box_src"]


def cmd_dwpose(a):
    import cv2
    import onnxruntime as ort
    prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if a.device == "cuda" else ["CPUExecutionProvider"]
    so = ort.SessionOptions()
    if a.threads:
        so.intra_op_num_threads = a.threads
    sess = ort.InferenceSession(str(WEIGHTS / "dw-ll_ucoco_384.onnx"), so, providers=prov)
    print("providers", sess.get_providers(), flush=True)
    out = P / "dwpose" / a.split
    out.mkdir(parents=True, exist_ok=True)
    pool = ThreadPoolExecutor(6)
    for seq in a.seqs or seqs_of(a.split):
        for k in actors_of(a.split, seq):
            fn = out / f"{seq}__a{k}.npz"
            if fn.exists():
                continue
            t0 = time.time()
            T = len(np.load(C.W / "gt/3dpw" / a.split / f"{seq}__a{k}.npz")["valid"])
            boxes, src = subject_boxes(a.split, seq, k, T)
            kp = np.full((T, 133, 2), np.nan, np.float32)
            sc = np.zeros((T, 133), np.float16)
            todo = [t for t in range(T) if src[t] > 0 and (boxes[t, 2:] - boxes[t, :2]).min() > 4]

            def prep(t):
                im = cv2.imread(str(image_path(seq, t)))[:, :, ::-1]               # RGB
                M, c, s = dw_affine(boxes[t])
                x = cv2.warpAffine(im, M, (DW_W, DW_H), flags=cv2.INTER_LINEAR)
                return ((x.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1), c, s

            for b0 in range(0, len(todo), a.batch):
                ts = todo[b0:b0 + a.batch]
                items = list(pool.map(prep, ts))
                x = np.stack([i[0] for i in items])
                sx, sy = sess.run(None, {"input": x})
                k2, s2 = dw_decode(sx, sy, np.stack([i[1] for i in items]), np.stack([i[2] for i in items]))
                kp[ts], sc[ts] = k2, s2
            np.savez_compressed(fn, kp133=kp, sc133=sc, box=boxes, box_src=src)
            print(a.split, seq, k, T, len(todo), f"{time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------ Depth Anything V2 (GPU) ----
def cmd_depth(a):
    import cv2
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    name = "depth-anything/Depth-Anything-V2-Small-hf"
    proc = AutoImageProcessor.from_pretrained(name)
    model = AutoModelForDepthEstimation.from_pretrained(name).cuda().eval()
    out = P / "depth" / a.split
    out.mkdir(parents=True, exist_ok=True)
    pool = ThreadPoolExecutor(6)
    for seq in a.seqs or seqs_of(a.split):
        for k in actors_of(a.split, seq):
            fn = out / f"{seq}__a{k}.npz"
            if fn.exists():
                continue
            t0 = time.time()
            dw = np.load(P / "dwpose" / a.split / f"{seq}__a{k}.npz")
            boxes, src = dw["box"], dw["box_src"]
            k35, _ = C.wholebody_to_k35(dw["kp133"].astype(np.float64), dw["sc133"].astype(np.float64))
            T = len(boxes)
            dk = np.full((T, C.K), np.nan, np.float32)
            dmap = np.zeros((T, 48, 36), np.float16)
            todo = [t for t in range(T) if src[t] > 0 and np.isfinite(boxes[t]).all() and (boxes[t, 2:] - boxes[t, :2]).min() > 4]

            def crop(t):
                im = cv2.imread(str(image_path(seq, t)))[:, :, ::-1]
                H_, W_ = im.shape[:2]
                b = expand(boxes[t], 0.2)
                x0, y0 = int(max(0, np.floor(b[0]))), int(max(0, np.floor(b[1])))
                x1, y1 = int(min(W_, np.ceil(b[2]))), int(min(H_, np.ceil(b[3])))
                return im[y0:y1, x0:x1].copy(), (x0, y0)

            for b0 in range(0, len(todo), a.batch):
                ts = todo[b0:b0 + a.batch]
                crops = list(pool.map(crop, ts))
                for t, (cr, (x0, y0)) in zip(ts, crops):
                    if min(cr.shape[:2]) < 8:
                        continue
                    inp = proc(images=cr, return_tensors="pt").to("cuda")
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                        d = model(**inp).predicted_depth[0].float()
                    d = torch.nn.functional.interpolate(d[None, None], size=cr.shape[:2], mode="bilinear", align_corners=False)[0, 0]
                    d = d.cpu().numpy()                                           # relative inverse depth (larger = nearer)
                    dmap[t] = cv2.resize(d, (36, 48), interpolation=cv2.INTER_AREA)
                    uv = k35[t] - [x0, y0]
                    okp = np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < cr.shape[1] - 1) & (uv[:, 1] < cr.shape[0] - 1)
                    if okp.any():
                        u, v = uv[okp, 0], uv[okp, 1]
                        u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
                        fu, fv = u - u0, v - v0
                        dk[t, okp] = (d[v0, u0] * (1 - fu) * (1 - fv) + d[v0, u0 + 1] * fu * (1 - fv) + d[v0 + 1, u0] * (1 - fu) * fv
                                      + d[v0 + 1, u0 + 1] * fu * fv)
            np.savez_compressed(fn, depth_kp=dk, depth_map=dmap)
            print(a.split, seq, k, T, len(todo), f"{time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("gtboxes")
    for n in ("sam2", "dwpose", "depth"):
        p = sub.add_parser(n)
        p.add_argument("--split", required=True, choices=SPLITS)
        p.add_argument("--seqs", nargs="*")
        p.add_argument("--batch", type=int, default=32)
        if n == "sam2":
            p.add_argument("--chunk", type=int, default=CHUNK)
            p.add_argument("--smoke", type=int, default=0, help="smoke test: first N frames only, output to sam2_smoke/")
        p.add_argument("--device", default="cuda")
        p.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    {"gtboxes": cmd_gtboxes, "sam2": cmd_sam2, "dwpose": cmd_dwpose, "depth": cmd_depth}[a.cmd](a)


if __name__ == "__main__":
    main()
