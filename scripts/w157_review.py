"""W157 visual review (vislab70 CPU): representative real-error episodes by temporal-observability class, rendered as
consecutive source frames (the declared context offsets, +-0.67 s) with the reference (green) and the estimate (red,
root placed at the reference pelvis) projected, the episode's limb highlighted, plus front / side skeleton views of the
centre frame.  Writes /ssd/nd/animcv-w157/review/*.png and index.json (private; copied to user_eval).
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import w157_census as C  # noqa: E402
import w157_semantics as S  # noqa: E402

OUT = C.W / "review"
BONES = ((0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7), (7, 8), (8, 9), (9, 10), (8, 11), (11, 12), (12, 13),
         (8, 14), (14, 15), (15, 16))
PICK = {("R_relation", "A"): 1, ("R_relation", "B"): 2, ("R_relation", "C_ext"): 1, ("R_relation", "C"): 2, ("R_relation", "D"): 2,
        ("J_articulation", "A"): 1, ("J_articulation", "B"): 1, ("O_orientation", "A"): 1, ("O_orientation", "B"): 1,
        ("O_orientation", "C"): 1, ("M_motion", "B"): 1, ("M_motion", "C"): 1}


def abs_reference(track):
    kind, seq, a = track.split("__")
    if kind == "3dpw":
        for split in ("train", "validation", "test"):
            p = C.SEQ3DPW / split / f"{seq}.pkl"
            if p.exists():
                d = pickle.load(open(p, "rb"), encoding="latin1")
                break
        ai = int(a[1:])
        T = len(d["img_frame_ids"])
        J = np.asarray(d["jointPositions"][ai], float).reshape(T, 24, 3)
        Rt = np.asarray(d["cam_poses"], float)
        Jc = np.einsum("tij,tkj->tki", Rt[:, :3, :3], J) + Rt[:, None, :3, 3]
        return S.to17_smpl(Jc), lambda f: C.IMG3DPW / seq / f"image_{f:05d}.jpg"
    z = np.load(C.HPANN / f"TS{seq[2]}_annot.npz")
    return S.to17_hp(z["annot3"][:, 0] / 1000.0), lambda f: C.HP / seq / "imageSequence" / f"img_{f + 1:06d}.jpg"


def draw(img, uv, color, hl, thick):
    for a, b in BONES:
        if np.isfinite(uv[[a, b]]).all():
            w = thick * 2 if (a in hl and b in hl) else thick
            cv2.line(img, tuple(int(v) for v in uv[a]), tuple(int(v) for v in uv[b]), color, w, cv2.LINE_AA)


def render(ep, est_by, k, part):
    trk = C.load_track(ep["track"])
    Pabs, img_of = abs_reference(ep["track"])
    K, fps, T = trk["K"], int(trk["fps"]), len(trk["P"])
    f0 = ep["frame"]
    offs = [0] + [int(round(s * fps)) for s in S.CONTEXT_S]
    offs = sorted(offs)
    limb = ep["limb"]
    hl = set(S.LIMBS[S.LIMB_NAMES[limb]]) if limb >= 0 else {1, 4, 11, 14, 0, 9}
    Pe = est_by.get((ep["track"], f0))
    tiles = []
    lab = []
    for o in offs:
        f = f0 + o
        if not (0 <= f < T) or not np.isfinite(Pabs[f]).all():
            tiles.append(np.zeros((300, 300, 3), np.uint8))
            lab.append(f"{o:+d}f n/a")
            continue
        img = cv2.imread(str(img_of(f)))
        uvg = S.project(Pabs[f], K)
        draw(img, uvg, (0, 200, 0), hl, 2)
        pe = est_by.get((ep["track"], f))
        if pe is not None:
            draw(img, S.project(pe + Pabs[f][:1], K), (0, 0, 230), hl, 2)
        if "det" in trk:
            for j in S.LIMB_JOINTS:
                x, y, c = trk["det"][f][j]
                if c > 0:
                    cv2.circle(img, (int(x), int(y)), 5, (255, 160, 0) if c >= S.BAND["det_conf"] else (120, 120, 120), -1)
        H_, W_ = img.shape[:2]
        okp = np.isfinite(uvg).all(-1) & (uvg[:, 0] > -W_) & (uvg[:, 0] < 2 * W_) & (uvg[:, 1] > -H_) & (uvg[:, 1] < 2 * H_)
        lim = uvg[okp] if okp.sum() >= 3 else np.array([[W_ / 2, H_ / 2]])
        cx, cy = np.median(lim, 0)
        side = min(1.3 * max(np.ptp(lim[:, 0]), np.ptp(lim[:, 1]), 60), max(W_, H_))
        x0, y0 = int(cx - side / 2), int(cy - side / 2)
        pad = int(side)
        big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        crop = big[y0 + pad:y0 + pad + int(side), x0 + pad:x0 + pad + int(side)]
        tiles.append(cv2.resize(crop, (300, 300)))
        ob = trk["limb_obs"][f][limb] if limb >= 0 else trk["torso_obs"][f]
        lab.append(f"{o / fps:+.2f}s {'obs' if ob else 'HIDDEN'}" + (" EST" if pe is not None else ""))
    fig = plt.figure(figsize=(22, 7.2))
    for i, (t, l) in enumerate(zip(tiles, lab)):
        ax = fig.add_axes([i / 9 + 0.002, 0.42, 1 / 9 - 0.004, 0.5])
        ax.imshow(t[..., ::-1])
        ax.set_title(("[CENTRE] " if offs[i] == 0 else "") + l, fontsize=9, color="red" if offs[i] == 0 else "black")
        ax.axis("off")
    Pg = trk["P"][f0].astype(float)
    for j, (ax_i, ax_j, name) in enumerate(((0, 1, "front (x-y)"), (2, 1, "side (z-y)"))):
        ax = fig.add_axes([0.03 + j * 0.2, 0.03, 0.16, 0.34])
        for P, c in ((Pg, "g"), (Pe, "r")):
            if P is None:
                continue
            for a, b in BONES:
                w = 3 if (a in hl and b in hl) else 1
                ax.plot([P[a, ax_i], P[b, ax_i]], [P[a, ax_j], P[b, ax_j]], c, lw=w)
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.set_title(name, fontsize=9)
        ax.tick_params(labelsize=6)
    txt = (f"{ep['family']}  class {ep['class']}  {ep['pop']} {ep['role']}  {ep['seq']}  {ep['track'].split('__')[-1]}  frame {f0}\n"
           f"unit: {S.LIMB_NAMES[limb] if limb >= 0 else 'torso'}   peak error {ep['peak_err']:.1f} deg   episode units {ep['units']}   "
           f"centre oracle {'caught' if ep['oracle_center'] else 'no'} / temporal oracle {'caught' if ep['oracle_temporal'] else 'no'}\n"
           "green = 3DPW / 3DHP reference, red = estimate (root at the reference pelvis), thick = episode unit; "
           "dots = shipped OpenPose (orange conf>=0.3, grey lower); obs / HIDDEN = GT-geometry observability of the unit\n"
           "class A observable in the centre / B a context frame shows a similar configuration / C_ext only within +-2 s / C none / D reference vs detection mismatch")
    fig.text(0.45, 0.06, txt, fontsize=9, va="bottom")
    name = f"{k:02d}_{part}_{ep['family'].split('_')[0]}_{ep['class']}_{ep['pop']}_{ep['seq']}_f{f0}.png"
    fig.savefig(OUT / name, dpi=80)
    plt.close(fig)
    return name


def main():
    OUT.mkdir(exist_ok=True)
    index = []
    k = 0
    for part in ("trainval", "test"):
        rep = json.loads((C.W / f"census_{part}.json").read_text())
        est_by = {}
        for g in C.samples_for(part):
            for f, P in zip(g["frames"], g["Pe"]):
                est_by[(g["track"], int(f))] = P
        eps = sorted(rep["episodes_list"], key=lambda e: -e["peak_err"])
        want = dict(PICK) if part == "trainval" else {kk: min(v, 1) for kk, v in PICK.items()}
        seen = set()
        for e in eps:
            key = (e["family"], e["class"])
            if want.get(key, 0) <= 0 or (e["family"], e["seq"]) in seen:
                continue
            if e["family"] == "J_articulation" and any(x["track"] == e["track"] and abs(x["frame"] - e["frame"]) < 30 for x in index):
                continue
            name = render(e, est_by, k, part)
            index.append(dict(e, file=name, part=part))
            want[key] -= 1
            seen.add((e["family"], e["seq"]))
            k += 1
            print(name, flush=True)
    (OUT / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
