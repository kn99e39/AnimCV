"""W158 qualitative review (vislab70 CPU, WHAM env): same-time-axis strips and GIFs for declared P_H/TEST picks.

Per case: 9 consecutive rows on one time axis; rows of the sheet = source crop, A0 (HMR 2.0b), A1*, B (motion-only),
C (vision-conditioned), D (VLM-conditioned); each skeleton panel shows GT (green) and the method (red) from the camera
(front: x-y) and from the side (z-y), so depth flips are visible.  Conditions that were not run are marked NOT RUN.
Declared picks (w158_declaration.json "qualitative"): 3 largest B improvements, 3 largest B worsenings (episodes),
2 A0-normal rows with the largest B worsening, 2 fastest-motion windows, 2 random episodes (seed 158).
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import w157_semantics as S  # noqa: E402
import w158_core as C  # noqa: E402
import w158_eval as E  # noqa: E402

W = Path("/ssd/nd/animcv-w158")
IMG = Path("/ssd/nd/animcv-data/datasets/3dpw/imageFiles")
OUT = W / "review"
EDGES = [(C.PARENT[j], j) for j in range(1, C.J)]
NROW = 9


def crop(d, k, size=160):
    import cv2
    im = cv2.imread(str(IMG / d["image"][k].split("/", 1)[1]))[:, :, ::-1]
    x1, y1, x2, y2 = d["box"][k]
    cx, cy, s = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1)
    M = np.array([[size / s, 0, size / 2 - cx * size / s], [0, size / s, size / 2 - cy * size / s]])
    return cv2.warpAffine(np.ascontiguousarray(im), M, (size, size))


def draw(ax, G, Y, title, side=False):
    a, b = (2, 1) if side else (0, 1)
    for p, c in EDGES:
        ax.plot([G[p, a], G[c, a]], [G[p, b], G[c, b]], color="#2a9d3a", lw=1.6)
        if Y is not None:
            ax.plot([Y[p, a], Y[c, a]], [Y[p, b], Y[c, b]], color="#d62728", lw=1.3)
    ax.set_xlim(-0.9, 0.9)
    ax.set_ylim(0.9, -1.0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=6)


def picks(tr, ids, M, uidx):
    """Declared case selection from B vs A0 on P_H/TEST."""
    c0 = E.collect(tr, ids, M["A0"], uidx)
    cb = E.collect(tr, ids, M["B"], uidx)
    rowmap = [(i, k) for i in ids for k in range(len(tr[i]["t"]))]
    lim0, limb = c0["limb"], cb["limb"]
    err = lim0 >= S.ERR_DEG
    ei = np.where(err.ravel())[0]
    eid = S.episodes(c0["times"].ravel()[ei], [c0["keys"].ravel()[i] for i in ei])
    eps = {}
    for e, flat in zip(eid, ei):
        r, j = divmod(flat, 4)
        eps.setdefault(e, []).append((r, j))
    delta = {e: np.mean([limb[r, j] - lim0[r, j] for r, j in v]) for e, v in eps.items()}
    peak = {e: max(v, key=lambda x: lim0[x])[0] for e, v in eps.items()}
    order = sorted(delta, key=lambda e: delta[e])
    out = [("B_improved", peak[e], delta[e]) for e in order[:3]] + [("B_worsened", peak[e], delta[e]) for e in order[-3:][::-1]]
    nor = lim0 < S.NORMAL_DEG
    dn = np.where(nor, limb - lim0, -np.inf).max(1)
    for r in np.argsort(-dn)[:2]:
        out.append(("normal_worsened", int(r), float(dn[r])))
    sp = np.concatenate([C.gt_speed(tr[i]["G"], tr[i]["t"]) for i in ids])
    for r in np.argsort(-np.nan_to_num(sp, nan=-1))[:2]:
        out.append(("fast_motion", int(r), float(sp[r])))
    rng = np.random.default_rng(158)
    for e in rng.choice(sorted(eps), 2, replace=False):
        out.append(("random_episode", peak[e], delta[e]))
    return [(kind, rowmap[r][0], rowmap[r][1], val) for kind, r, val in out]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    OUT.mkdir(exist_ok=True)
    tr = E.load_tracks()
    sel = json.loads((W / "a1_select.json").read_text())
    star = "A1" if sel["A1"]["val_select_mpjpe_by_sigma"][str(sel["A1"]["sigma_s"])] <= sel["A1c"]["val_select_mpjpe_by_sigma"][str(sel["A1c"]["sigma_s"])] else "A1c"
    ids = [i for i, d in enumerate(tr) if d["pop"] == "P_H" and d["role"] == "TEST"]
    M = {"A0": {i: tr[i]["X"] for i in ids},
         star: {i: E.a1(tr[i], sel[star]["sigma_s"], star == "A1c") for i in ids}}
    for name in ("B", "C", "D"):
        f = W / f"preds/{name}.pkl"
        M[name] = pickle.load(open(f, "rb"))["outputs"]["normal"] if f.exists() else None
    uidx = E.unit_index()
    cases = picks(tr, ids, M, uidx)
    methods = ["A0", star, "B", "C", "D"]
    index = []
    for n, (kind, i, k, val) in enumerate(cases):
        d = tr[i]
        rows = list(range(max(0, k - NROW // 2), min(len(d["t"]), k - NROW // 2 + NROW)))
        fig, axes = plt.subplots(1 + 2 * len(methods), len(rows), figsize=(1.25 * len(rows), 1.25 * (1 + 2 * len(methods))))
        frames = []
        for c, r in enumerate(rows):
            axes[0, c].imshow(crop(d, r))
            axes[0, c].set_xticks([])
            axes[0, c].set_yticks([])
            axes[0, c].set_title(f"t={d['t'][r]:.2f}s" + (" *" if r == k else ""), fontsize=6)
            for m, name in enumerate(methods):
                Y = M[name][i][r] if M[name] is not None else None
                lab = name if Y is not None else f"{name} NOT RUN"
                if Y is not None:
                    le = C.limb_err(Y[None], d["G"][r][None])[0]
                    lab += f" {1000 * C.mpjpe(Y[None], d['G'][r][None])[0]:.0f}mm {np.nanmax(le):.0f}°"
                draw(axes[1 + 2 * m, c], d["G"][r], Y, lab + " front")
                draw(axes[2 + 2 * m, c], d["G"][r], Y, "side", side=True)
        fig.suptitle(f"{n:02d} {kind} {d['seq']} {d['track'].split('__')[-1]} rows {rows[0]}-{rows[-1]} (6 fps)  green=GT red=method", fontsize=7)
        fig.tight_layout()
        png = OUT / f"{n:02d}_{kind}_{d['seq']}.png"
        fig.savefig(png, dpi=110)
        plt.close(fig)
        # animation: one frame per row, panels side by side
        for r in range(max(0, k - 12), min(len(d["t"]), k + 13)):
            f2, ax = plt.subplots(2, 1 + len(methods), figsize=(1.6 * (1 + len(methods)), 3.2))
            ax[0, 0].imshow(crop(d, r))
            ax[0, 0].set_title(f"t={d['t'][r]:.2f}s", fontsize=7)
            ax[1, 0].axis("off")
            ax[0, 0].set_xticks([])
            ax[0, 0].set_yticks([])
            for m, name in enumerate(methods):
                Y = M[name][i][r] if M[name] is not None else None
                draw(ax[0, 1 + m], d["G"][r], Y, name if Y is not None else f"{name} NOT RUN")
                draw(ax[1, 1 + m], d["G"][r], Y, "side", side=True)
            f2.tight_layout()
            f2.canvas.draw()
            frames.append(Image.fromarray(np.asarray(f2.canvas.buffer_rgba())[..., :3]))
            plt.close(f2)
        gif = OUT / f"{n:02d}_{kind}_{d['seq']}.gif"
        frames[0].save(gif, save_all=True, append_images=frames[1:], duration=1000 // 6, loop=0)
        index.append({"n": n, "kind": kind, "sequence": d["seq"], "track": d["track"], "centre_row": int(k), "value": float(val),
                      "png": png.name, "gif": gif.name})
        print(n, kind, d["seq"], k, round(float(val), 2), flush=True)
    (OUT / "index.json").write_text(json.dumps({"methods": methods, "cases": index}, indent=1) + "\n")


if __name__ == "__main__":
    main()
