"""Video panels for MFB-162: source clips with the person outlined, and one neutral renderer for every candidate motion.

    python w162_draw.py panels --split test|validation|train [--limit N]      -> W2/bench/<split>/panels/<clip>.npz

The outline comes from the SAM 2 subject mask, not from ground truth.  All candidates of a clip share body shape, colour, light, camera, crop and pelvis path (taken from the clip, not from the candidate),
so the pictures differ only in pose, orientation and timing.  Stored as JPEG lists under neutral keys.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w161_common as C  # noqa: E402
import w162_common as W  # noqa: E402
import w162_bench as B  # noqa: E402

try:
    from numba import njit
except ImportError:                                          # the renderer needs numba; everything else works without
    def njit(*a, **k):
        return a[0] if a and callable(a[0]) else (lambda f: f)

SIZE, NF, CONTEXT = 448, 16, 1.5
CYAN = (255, 230, 0)                                         # BGR
BG = np.array([236, 236, 236], np.float32)
SKIN = np.array([196, 160, 120], np.float32)                 # BGR, one colour for every candidate


@njit(cache=True)
def _raster(P, Z, F, S, h, w):
    """z-buffer rasteriser.  P (n,2) px, Z (n,), F (m,3), S (n,) vertex shade -> shade (h,w), depth (h,w)."""
    out = np.zeros((h, w), np.float32)
    zb = np.full((h, w), 1e9, np.float32)
    for f in range(F.shape[0]):
        a, b, c = F[f]
        x0, y0, x1, y1, x2, y2 = P[a, 0], P[a, 1], P[b, 0], P[b, 1], P[c, 0], P[c, 1]
        if Z[a] < 0.1 or Z[b] < 0.1 or Z[c] < 0.1:
            continue
        lx, hx = int(np.floor(min(x0, x1, x2))), int(np.ceil(max(x0, x1, x2)))
        ly, hy = int(np.floor(min(y0, y1, y2))), int(np.ceil(max(y0, y1, y2)))
        if hx < 0 or hy < 0 or lx >= w or ly >= h:
            continue
        d = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(d) < 1e-9:
            continue
        for y in range(max(ly, 0), min(hy, h - 1) + 1):
            for x in range(max(lx, 0), min(hx, w - 1) + 1):
                px, py = x + 0.5, y + 0.5
                u = ((px - x0) * (y2 - y0) - (x2 - x0) * (py - y0)) / d
                v = ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) / d
                if u >= -1e-6 and v >= -1e-6 and u + v <= 1 + 1e-6:
                    z = (1 - u - v) * Z[a] + u * Z[b] + v * Z[c]
                    if z < zb[y, x]:
                        zb[y, x] = z
                        out[y, x] = (1 - u - v) * S[a] + u * S[b] + v * S[c]
    return out, zb


def vertex_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    out = np.zeros_like(V)
    for i in range(3):
        for a in range(3):
            out[:, a] += np.bincount(F[:, i], n[:, a], len(V))
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def render_mesh(V, F, K, M, size=SIZE, ss=2, bg=BG, color=SKIN, light=(0.35, -0.55, -0.75)):
    """Camera-frame vertices -> BGR image through intrinsics K and the image-to-panel matrix M (2x3)."""
    import cv2
    uv = np.stack([K[0, 0] * V[:, 0] / V[:, 2] + K[0, 2], K[1, 1] * V[:, 1] / V[:, 2] + K[1, 2]], 1)
    p = (uv @ M[:, :2].T + M[:, 2]) * ss
    N = vertex_normals(V, F)
    N = np.where((N * V).sum(1, keepdims=True) > 0, -N, N)
    L = np.asarray(light) / np.linalg.norm(light)
    s = (0.42 + 0.58 * np.clip(N @ L, 0, 1)).astype(np.float32)
    sh, zb = _raster(p.astype(np.float32), V[:, 2].astype(np.float32), F.astype(np.int64), s, size * ss, size * ss)
    m = (zb < 1e8)[..., None]
    im = np.where(m, sh[..., None] * color[None, None], bg[None, None]).astype(np.float32)
    return np.clip(cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA), 0, 255).astype(np.uint8)


_B = {}


def mesh(R, betas, gender, root):
    if gender not in _B:
        _B[gender] = C.Body(gender)
    b = _B[gender]
    J0 = b.rest(betas)[1][0]
    return b.forward(R, betas, root - J0, verts=np.arange(6890))["verts"], b.faces.astype(np.int64)


def clip_frames(start, n=NF):
    return start + np.round(np.linspace(0, W.CLIP - 1, n)).astype(int)


def panel_affine(box, size=SIZE, context=CONTEXT):
    """Square panel around a subject box."""
    c, side = (box[:2] + box[2:]) / 2, (box[3] - box[1]) * context
    s = size / side
    return np.array([[s, 0, size / 2 - s * c[0]], [0, s, size / 2 - s * c[1]]])


def clip_boxes(z, start):
    """Smoothed square subject boxes of the clip from the W161 observation box (tracker / mask), GT mesh box where missing."""
    from w162_feat import smooth_track
    b = z["obs_box"][start:start + W.CLIP].astype(float)
    g = z["box_mesh"][start:start + W.CLIP]
    gs = B_square(g, 1.05)
    ok = np.isfinite(b).all(1)
    b = np.where(ok[:, None], b, gs)
    ok = np.isfinite(b).all(1)
    t = np.arange(len(b))
    b = np.stack([np.interp(t, t[ok], b[ok, i]) for i in range(4)], 1)
    cs = np.concatenate([(b[:, :2] + b[:, 2:]) / 2, (b[:, 3] - b[:, 1])[:, None]], 1)
    cs = smooth_track(cs, 5.0)
    return np.concatenate([cs[:, :2] - cs[:, 2:] / 2, cs[:, :2] + cs[:, 2:] / 2], 1)


def B_square(b, f):
    c, h = (b[:, :2] + b[:, 2:]) / 2, (b[:, 2:] - b[:, :2]).max(1, keepdims=True) * f / 2
    return np.concatenate([c - h, c + h], 1)


def outline_boxes(z, start, crop):
    """Tight subject outline from the SAM 2 mask (one prompt in the first frame of the sequence, as in W161); the crop box shrunk to the
    joint extent where the mask is empty."""
    from w162_feat import smooth_track
    b = z["mask_box"][start:start + W.CLIP].astype(float)
    ok = np.isfinite(b).all(1) & (b[:, 3] - b[:, 1] > 8)
    c, h = (crop[:, :2] + crop[:, 2:]) / 2, (crop[:, 3] - crop[:, 1])[:, None] / 2.4
    fb = np.concatenate([c - h * [0.5, 1.0], c + h * [0.5, 1.0]], 1)
    b = np.where(ok[:, None], b, fb)
    return smooth_track(b, 2.0) + np.array([-4.0, -4, 4, 4])


def source_panels(z, seq, start, boxes, size=SIZE):
    import cv2
    from w161_perceive import image_path
    out = []
    lines = outline_boxes(z, start, boxes)
    for f in clip_frames(start):
        im = cv2.imread(str(image_path(seq, int(f))))
        M = panel_affine(boxes[f - start], size)
        p = cv2.warpAffine(im, M, (size, size), flags=cv2.INTER_AREA if M[0, 0] < 1 else cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        b = lines[f - start]
        q = np.clip((np.array([[b[0], b[1]], [b[2], b[3]]]) @ M[:, :2].T + M[:, 2]).round(), 1, size - 2).astype(int)
        cv2.rectangle(p, tuple(int(x) for x in q[0]), tuple(int(x) for x in q[1]), CYAN, 2)
        out.append(p)
    return out


def identity_frames(z, z2, seq, start, target_is_1, height=640):
    """Full frames: the target outlined in the first frame, both people outlined and numbered in the last one."""
    import cv2
    from w161_perceive import image_path
    out = []
    fr = clip_frames(start)
    for i, f in enumerate(fr):
        im = cv2.imread(str(image_path(seq, int(f))))
        s = height / im.shape[0]
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        def box(q, txt=None):
            b = (q["box_mesh"][f] * s).round().astype(int)
            cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), CYAN, 3)
            if txt:
                cv2.rectangle(im, (int(b[0]), int(b[1]) - 34), (int(b[0]) + 30, int(b[1])), CYAN, -1)
                cv2.putText(im, txt, (int(b[0]) + 5, int(b[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
        if i == 0:
            box(z)
        elif i == len(fr) - 1:
            box(z, "1" if target_is_1 else "2")
            box(z2, "2" if target_is_1 else "1")
        out.append(im)
    return out


def jpegs(ims, q=92):
    import cv2
    from w162_feat import pack_jpegs
    p = pack_jpegs([cv2.imencode(".jpg", i, [cv2.IMWRITE_JPEG_QUALITY, q])[1].ravel() for i in ims])
    return p


def record(split, seq, k):
    z = B.rec(split, seq, k)
    if "obs_box" not in z:
        z["obs_box"] = B.store(split, seq, k)["box"]
        z["mask_box"] = np.load(W.W1 / "perception/sam2" / split / f"{seq}__a{k}.npz")["box"]
    return z


def one_clip(job):
    import cv2
    cv2.setNumThreads(1)
    c, with_cands = job
    fn = B.BENCH / c["split"] / "panels" / f"{c['id']}.npz"
    if fn.exists():
        return c["id"] + " skip"
    z = record(c["split"], c["seq"], c["actor"])
    s0 = c["start"]
    boxes = clip_boxes(z, s0)
    arr = {}

    def put(key, ims):
        p = jpegs(ims)
        arr[f"{key}__data"], arr[f"{key}__offs"] = p["data"], p["offs"]
    put("source", source_panels(z, c["seq"], s0, boxes))
    if c["labels"].get("A1_identity") is not None:
        z2 = record(c["split"], c["seq"], c["other_actor"])
        if np.isfinite(z["box_mesh"][s0]).all() and np.isfinite(z2["box_mesh"][s0 + W.CLIP - 1]).all():
            put("identity", identity_frames(z, z2, c["seq"], s0, c["labels"]["A1_identity"] == 0))
    cf = B.BENCH / c["split"] / "cands" / f"{c['id']}.npz"
    if with_cands and cf.exists():
        q = np.load(cf)
        from w161_data import rot6d_np
        fr = clip_frames(0)
        for name in q.files:
            if name in ("root", "Jrest", "K"):
                continue
            R = rot6d_np(q[name][fr].astype(float))
            V, F = mesh(R, z["betas"], str(z["gender"]), z["root"][s0 + fr])
            put(f"cand_{name}", [render_mesh(V[i], F, z["K"], panel_affine(boxes[f])) for i, f in enumerate(fr)])
    np.savez(fn, **arr)
    return f"{c['id']} {len(arr) // 2} panels"


def cmd_panels(a):
    from multiprocessing import Pool
    (B.BENCH / a.split / "panels").mkdir(parents=True, exist_ok=True)
    clips = json.loads((B.BENCH / a.split / "clips.json").read_text())
    if a.only_cands:
        clips = [c for c in clips if (B.BENCH / a.split / "cands" / f"{c['id']}.npz").exists()]
    if a.limit:
        clips = clips[:: max(1, len(clips) // a.limit)][:a.limit]
    with Pool(a.workers) as p:
        for r in p.imap_unordered(one_clip, [(c, True) for c in clips], chunksize=4):
            print(r, flush=True)


def load_panel(split, cid, key):
    """-> list of RGB uint8 frames."""
    import cv2
    z = np.load(B.BENCH / split / "panels" / f"{cid}.npz")
    if f"{key}__data" not in z.files:
        return None
    d, o = z[f"{key}__data"], z[f"{key}__offs"]
    return [cv2.imdecode(d[o[i]:o[i + 1]], 1)[:, :, ::-1].copy() for i in range(len(o) - 1)]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("panels")
    p.add_argument("--split", required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--only-cands", action="store_true")
    a = ap.parse_args()
    {"panels": cmd_panels}[a.cmd](a)


if __name__ == "__main__":
    main()
