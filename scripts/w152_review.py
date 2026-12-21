"""W152 private review material (vislab70 CPU; output copied to the gitignored user_eval/ only).

Reads the stored EVAL_FRESH predictions (no inference) and renders:
  videos/<pair>.mp4        source crop | front view | side view per frame: reference (green), frozen WHAM A (red),
                           candidate D after correction (blue); per-frame mean supervised rotation error.
  sheets/<pair>.png        6 evenly spaced frames of the same.
  source_swap.png          same geometry, true vs swapped source: D's corrected skeletons overlaid (blue = true source,
                           orange = swapped source) with the reference (green).
  per_joint.png            mean rotation error per supervised joint, A / B / C / D, and D's mean correction angle on
                           authentic inputs vs exactly correct inputs (reference geometry + true source).
Skeletons: root-relative camera-frame joints (OpenCV axes; image-like front view x/y, side view z/y).  A and D use the
hypothesis (WHAM) shape; the reference uses the 3DPW joints.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import w152_geometry as GEO

EDGES = [(k, p) for k, p in enumerate(GEO.PARENTS) if p >= 0]
NAMES = ["pelvis", "L_hip", "R_hip", "spine1", "L_knee", "R_knee", "spine2", "L_ankle", "R_ankle", "spine3", "L_foot", "R_foot", "neck",
         "L_collar", "R_collar", "head", "L_shoulder", "R_shoulder", "L_elbow", "R_elbow", "L_wrist", "R_wrist", "L_hand", "R_hand"]
GREEN, RED, BLUE, ORANGE = (60, 180, 60), (40, 40, 220), (220, 120, 30), (0, 140, 255)   # BGR
S = 256


def load(p):
    z = np.load(p, allow_pickle=True)
    return {k: z[k] for k in z.files}


def corrected(pred):
    return GEO.apply_delta(pred["R_in"], GEO.from6d(pred["delta6"]))


def draw(panel, P, color, view, scale=95.0, thick=2):
    a, b = (0, 1) if view == "front" else (2, 1)
    c = np.array([S / 2, S * 0.42])
    uv = P[:, [a, b]] * scale + c
    for k, p in EDGES:
        cv2.line(panel, tuple(int(v) for v in uv[k]), tuple(int(v) for v in uv[p]), color, thick, cv2.LINE_AA)
    return panel


def blank(label):
    im = np.full((S, S, 3), 255, np.uint8)
    cv2.putText(im, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return im


def frame_panel(crop, ref, A, D, text):
    views = []
    for v in ("front", "side"):
        im = blank(f"{v} view")
        for P, col in ((ref, GREEN), (A, RED), (D, BLUE)):
            draw(im, P, col, v)
        views.append(im)
    left = cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_RGB2BGR)
    row = np.concatenate([left] + views, 1)
    bar = np.full((22, row.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return np.concatenate([bar, row], 0)


def legend(width):
    bar = np.full((22, width, 3), 255, np.uint8)
    x = 6
    for name, col in (("reference (3DPW)", GREEN), ("A frozen WHAM", RED), ("D corrected", BLUE)):
        cv2.line(bar, (x, 11), (x + 20, 11), col, 3)
        cv2.putText(bar, name, (x + 26, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        x += 200
    return bar


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "videos").mkdir(parents=True, exist_ok=False)
    (out / "sheets").mkdir()
    idx = json.loads((Path(a.data) / "index.json").read_text())
    pd = Path(a.pred)
    mD = load(pd / "D/EVAL_FRESH__matched.npz")
    names = list(mD["pairs"])
    arrs = {n: np.load(Path(a.data) / f"{n}.npz") for n in names}
    Rc = corrected(mD)
    key = {(int(p), int(t)): k for k, (p, t) in enumerate(zip(mD["pair"], mD["t"]))}
    summary = {}
    for pi, name in enumerate(names):
        z = arrs[name]
        ts = sorted(t for (p, t) in key if p == pi)
        frames, errs = [], []
        for t in ts:
            k = key[(pi, t)]
            rest = z["wham_rest"][t]
            ref = z["ref_rr"][t]
            A = GEO.fk_rr(mD["R_in"][k], rest)
            D = GEO.fk_rr(Rc[k], rest)
            eA = GEO.rel_deg(mD["R_in"][k], z["ref_local"][t])[GEO.SUP_MASK].mean()
            eD = GEO.rel_deg(Rc[k], z["ref_local"][t])[GEO.SUP_MASK].mean()
            errs.append((eA, eD))
            frames.append(frame_panel(z["crop"][t], ref, A, D, f"{name}  frame {int(z['native_frame'][t])}   mean rot err  A {eA:5.1f} deg   D {eD:5.1f} deg"))
        h, w = frames[0].shape[:2]
        lg = legend(w)
        vw = cv2.VideoWriter(str(out / "videos" / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h + 22))
        for f in frames:
            vw.write(np.concatenate([lg, f], 0))
        vw.release()
        pick = np.linspace(0, len(frames) - 1, 6).round().astype(int)
        cv2.imwrite(str(out / "sheets" / f"{name}.png"), np.concatenate([lg] + [frames[i] for i in pick], 0))
        e = np.array(errs)
        summary[name] = {"frames": len(ts), "mean_err_A": float(e[:, 0].mean()), "mean_err_D": float(e[:, 1].mean())}
        print(name, summary[name], flush=True)
    # source swap: same geometry, true vs swapped source
    sw = load(pd / "D/EVAL_FRESH__swap_source_same_seq.npz")
    Rs = corrected(sw)
    rows = []
    sel = np.linspace(0, len(sw["pair"]) - 1, 8).round().astype(int)
    for j in sel:
        pi, t = int(sw["pair"][j]), int(sw["t"][j])
        si, st = [int(v) for v in sw["src"][j]]
        z, zs = arrs[names[pi]], arrs[names[si]]
        k = key[(pi, t)]
        rest = z["wham_rest"][t]
        Dm, Ds = GEO.fk_rr(Rc[k], rest), GEO.fk_rr(Rs[j], rest)
        diff = GEO.rel_deg(Rc[k], Rs[j])[GEO.SUP_MASK].mean()
        im = blank("front view")
        draw(im, z["ref_rr"][t], GREEN, "front")
        draw(im, Dm, BLUE, "front", thick=3)
        draw(im, Ds, ORANGE, "front", thick=1)
        tc = cv2.cvtColor(np.ascontiguousarray(z["crop"][t]), cv2.COLOR_RGB2BGR)
        sc = cv2.cvtColor(np.ascontiguousarray(zs["crop"][st]), cv2.COLOR_RGB2BGR)
        cv2.putText(tc, "true source", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(sc, f"swapped source (frame {int(zs['native_frame'][st])})", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        row = np.concatenate([tc, sc, im], 1)
        bar = np.full((22, row.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, f"{names[pi]} frame {int(z['native_frame'][t])}: D(true) vs D(swapped) mean difference {diff:.2f} deg",
                    (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        rows.append(np.concatenate([bar, row], 0))
    lg = np.full((22, rows[0].shape[1], 3), 255, np.uint8)
    x = 6
    for nm, col in (("reference", GREEN), ("D with true source", BLUE), ("D with swapped source", ORANGE)):
        cv2.line(lg, (x, 11), (x + 20, 11), col, 3)
        cv2.putText(lg, nm, (x + 26, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        x += 230
    cv2.imwrite(str(out / "source_swap.png"), np.concatenate([lg] + rows, 0))
    # per-joint chart
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ref_local = np.stack([arrs[names[int(p)]]["ref_local"][int(t)] for p, t in zip(mD["pair"], mD["t"])])
    sup = list(GEO.SUPERVISED)
    errs = {"A frozen WHAM": GEO.rel_deg(mD["R_in"], ref_local)[:, sup].mean(0)}
    for k in "BCD":
        m = load(pd / f"{k}/EVAL_FRESH__matched.npz")
        errs[f"{k}"] = GEO.rel_deg(corrected(m), ref_local)[:, sup].mean(0)
    ch = load(pd / "D/EVAL_FRESH__correct_hypothesis.npz")
    mag_auth = GEO.angle_deg(GEO.from6d(mD["delta6"]))[:, sup].mean(0)
    mag_corr = GEO.angle_deg(GEO.from6d(ch["delta6"]))[:, sup].mean(0)
    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    x = np.arange(len(sup))
    cols = {"A frozen WHAM": "#d62728", "B": "#7f7f7f", "C": "#bcbd22", "D": "#1f77b4"}
    for i, (k, v) in enumerate(errs.items()):
        ax[0].bar(x + (i - 1.5) * 0.2, v, 0.2, label=k, color=cols[k])
    ax[0].set_ylabel("mean rotation error (deg)")
    ax[0].set_title("EVAL_FRESH authentic: per-joint error after correction (lower is better)")
    ax[0].legend(ncol=4)
    ax[1].bar(x - 0.2, mag_auth, 0.4, label="D correction on WHAM input", color="#1f77b4")
    ax[1].bar(x + 0.2, mag_corr, 0.4, label="D correction on exactly correct input", color="#9467bd")
    ax[1].set_ylabel("mean correction angle (deg)")
    ax[1].set_title("D applies nearly the same correction whether or not the input is wrong")
    ax[1].legend()
    ax[1].set_xticks(x)
    ax[1].set_xticklabels([NAMES[j] for j in sup], rotation=60, ha="right")
    fig.tight_layout()
    fig.savefig(out / "per_joint.png", dpi=110)
    summary["per_joint_mean_correction_deg"] = {"authentic": float(mag_auth.mean()), "correct_input": float(mag_corr.mean()),
                                                "corr_coefficient_across_joints": float(np.corrcoef(mag_auth, mag_corr)[0, 1])}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary["per_joint_mean_correction_deg"]))


if __name__ == "__main__":
    main()
