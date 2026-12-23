"""W158 Stage 2 frozen visual features for the HMR 2.0b rows (Qwen3-VL container, vislab70 RTX 3080 Ti device 1 only).

Same extraction path as W155/W156 (``w153_model.VLM``: NF4 Qwen3-VL-8B, the W153 static prompt listing the 24 joints,
one 256 px person crop per row): per row
  A    frozen vision-encoder tokens (64 x 4096, after the merger)
  B24  frozen LM layer-24 hidden states at the 24 joint-marker positions (24 x 4096); forward truncated after layer 25
       (W156: identical to the full forward)
Crop = square of side max(w, h) of the W97 HMR 2.0b person box (built from dataset-provided 2D detections, no GT),
centred on the box, outside-image pixels 0, resized to 256 px.  Nothing but the crop and the fixed text is an input.
Outputs /w/feat/<group>.npz (private on vislab70).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import w153_model as M153

W = Path("/w")
IMG = Path("/img")


def crop(path, box, size=256):
    im = Image.open(path).convert("RGB")
    x1, y1, x2, y2 = [float(v) for v in box]
    cx, cy, s = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1)
    c = im.crop((int(round(cx - s / 2)), int(round(cy - s / 2)), int(round(cx + s / 2)), int(round(cy + s / 2))))
    return np.asarray(c.resize((size, size), Image.BILINEAR), np.uint8), im.size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N rows of the first track only")
    a = ap.parse_args()
    t0 = time.monotonic()
    tracks = pickle.load(open(W / "data/real_tracks.pkl", "rb"))
    todo = [d for d in tracks if d["pop"] == "P_H"]
    out = W / ("feat_smoke" if a.limit else "feat")
    out.mkdir(exist_ok=True)
    vlm = M153.VLM(layers=25)
    vlm.model.eval()
    rep = {"tracks": 0, "rows": 0, "size_mismatch": 0}
    for d in todo[:1] if a.limit else todo:
        f = out / f"{d['group']}.npz"
        if f.exists():
            continue
        n = a.limit or len(d["frames"])
        A, B, dig = [], [], hashlib.sha256()
        for s in range(0, n, a.batch):
            crops = []
            for k in range(s, min(n, s + a.batch)):
                c, size = crop(IMG / d["image"][k].split("/", 1)[1], d["box"][k])
                crops.append(c)
                dig.update(c.tobytes())
            h, v, _ = vlm.forward([[c] for c in crops], "static", layers=(24,))
            B.append(h[:, 0].cpu().half().numpy())
            A.append(v.cpu().half().numpy())
        np.savez(f, frames=d["frames"][:n], A=np.concatenate(A), B24=np.concatenate(B), crop_sha256=dig.hexdigest())
        rep["tracks"] += 1
        rep["rows"] += n
        print(d["group"], d["role"], n, f"{time.monotonic() - t0:.0f}s", flush=True)
    if a.limit:
        z = np.load(out / f"{todo[0]['group']}.npz")
        h2, v2, _ = vlm.forward([[crop(IMG / todo[0]["image"][k].split("/", 1)[1], todo[0]["box"][k])[0]] for k in range(min(4, a.limit))], "static", layers=(24,))
        rep["repeat_rel"] = {"B24": float(np.linalg.norm(h2[:, 0].cpu().half().float().numpy() - z["B24"][:4].astype(np.float32)) / np.linalg.norm(z["B24"][:4].astype(np.float32))),
                             "A": float(np.linalg.norm(v2.cpu().half().float().numpy() - z["A"][:4].astype(np.float32)) / np.linalg.norm(z["A"][:4].astype(np.float32)))}
        rep["shapes"] = {"A": list(z["A"].shape), "B24": list(z["B24"].shape)}
    rep.update(wall_s=time.monotonic() - t0, memory=M153.gpu_mem(), device=torch.cuda.get_device_name(0))
    (out / "extract.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
