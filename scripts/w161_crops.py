"""W161 source-video panels for the TEST_U render windows (vislab70, CPU; private output).  Square crop around the
detected keypoints of the evidence person used by the model (conf >= 0.3; not the GT), median-filtered, 480 px JPEG."""
import json
from pathlib import Path

import cv2
import numpy as np

import w161_common as C

OUT = C.W / "blender/srv/crops"
sel = json.loads((C.W / "results/render_clips.json").read_text())["selected"]
for i, c in enumerate(sel):
    z = np.load(C.W / "store/test" / f"{c['seq']}__a{c['actor']}.npz")
    fr = np.arange(c["start"], c["end"] + 1)
    xy, ok = z["xy"][fr], z["sc"][fr] >= 0.3
    box = np.full((len(fr), 3), np.nan)
    for k in range(len(fr)):
        if ok[k].sum() >= 6:
            p = xy[k][ok[k]]
            box[k] = [*((p.min(0) + p.max(0)) / 2), 1.4 * (p.max(0) - p.min(0)).max()]
    g = np.isfinite(box[:, 0])
    x = np.arange(len(fr))
    box = np.stack([np.interp(x, x[g], box[g, j]) for j in range(3)], 1)
    box = np.stack([[np.median(box[max(0, k - 15):k + 16, j]) for j in range(3)] for k in x])
    box[:, 2] = np.maximum(box[:, 2], 200)
    d = OUT / f"u{i}_{c['seq']}_a{c['actor']}"
    d.mkdir(parents=True, exist_ok=True)
    for k, f in enumerate(fr):
        img = cv2.imread(str(C.IMG3DPW / c["seq"] / f"image_{f:05d}.jpg"))
        s = 480 / box[k, 2]
        M = np.array([[s, 0, 240 - s * box[k, 0]], [0, s, 240 - s * box[k, 1]]])
        cv2.imwrite(str(d / f"f{f:05d}.jpg"), cv2.warpAffine(img, M, (480, 480), flags=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(d.name, len(fr), int(g.sum()), flush=True)
