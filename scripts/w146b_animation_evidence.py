"""W146B Phase 8: actual animation evidence for A (W126 original) vs B (W146B WHAM-derived) on the real BaseRig.

Identical fresh-process Blender Workbench renders (orthographic diagnostic front and side views, same camera, same
size) of every integer Action frame 1-240 for A and B, composed at native 30 fps next to the original S1 source frame
(source = Action + 78).  Diagnostic views are NOT calibrated source-camera reprojections.  Also writes aspect-preserved
comparison sheets for the mandatory review windows and the W144 extreme events, and the A/B Object (pelvis owner) yaw /
step trajectories read back from Blender.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import w146b_action_b as AB  # noqa: E402

SOURCE = Path("C:/Users/dna10/animcv-w121/data/originals/64498918_Double_Kettlebell_Strict_Press_side_view_.webm")
VIEWS = [{"name": "front", "ortho_scale": 2.6, "centre": [0.3, -0.1, 0.95], "offset": [0.0, -6.0, 0.0]},
         {"name": "side", "ortho_scale": 2.6, "centre": [0.3, -0.1, 0.95], "offset": [6.0, 0.0, 0.0]}]
EVENTS = {"W144 22->23": (22, 23), "W144 26->27 (largest A shoulder step)": (26, 27), "W144 170->171": (170, 171),
          "W144 176->177 (historical 244 mm)": (176, 177)}
WINDOWS = ((11, 22), (21, 27), (135, 146), (168, 180), (196, 203), (206, 217), (229, 240))
SIZE = 480


def render(args):
    out = args.out
    jobs = out / "jobs.json"
    out.mkdir(parents=True, exist_ok=True)
    jobs.write_text(json.dumps({"size": SIZE, "views": VIEWS, "frames": [{"blender_frame": f} for f in range(1, 241)]}))
    before = AB.protected_files()
    argv = []
    for name, blend in (("A", AB.W126 / "baseline/baseline.blend"), ("B", ROOT / "result/w146b/action_b/action_b.blend")):
        cmd = [AB.BLENDER, "-b", "-t", "4", "--python-exit-code", "1", "-P", str(AB.STAGE), "--", "render", "--blend", str(blend),
               "--jobs", str(jobs), "--out-dir", str(out / name)]
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        (out / f"render_{name}.log").write_text(" ".join(cmd) + "\n" + r.stdout[-5000:] + "\n" + r.stderr[-5000:], encoding="utf-8")
        if r.returncode != 0:
            raise SystemExit(f"STOP: render {name} failed")
        argv.append(cmd)
    after = AB.protected_files()
    (out / "render_execution.json").write_text(json.dumps({"argv": argv, "protected_unchanged": before == after}, indent=1))
    if before != after:
        raise SystemExit("STOP: protected W126 file changed during rendering")


def source_frames():
    import cv2
    cap = cv2.VideoCapture(str(SOURCE))
    frames = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        frames.append(img)
    cap.release()
    return frames


def label(img, text, colour=(255, 255, 255)):
    import cv2
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)
    return img


def tile(src_frames, out, action):
    import cv2
    src = src_frames[action + AB.OFFSET]
    h = SIZE
    s = cv2.resize(src, (int(round(src.shape[1] * h / src.shape[0])), h), interpolation=cv2.INTER_AREA)  # aspect preserved
    label(s, f"source {action + AB.OFFSET} / Action {action}")
    panes = [s]
    for name in ("A", "B"):
        for v in ("front", "side"):
            img = cv2.imread(str(out / name / f"{v}_f{action:04d}.png"))
            tag = "A W126 original" if name == "A" else "B W146B WHAM"
            panes.append(label(img, f"{tag} - {v} (diagnostic view)", (120, 200, 255) if name == "A" else (140, 255, 140)))
    return np.concatenate(panes, axis=1)


def compose(args):
    import cv2
    out = args.out
    frames = source_frames()
    if len(frames) != 1631:
        raise SystemExit(f"STOP: decoded source frame count {len(frames)} != 1631")
    first = tile(frames, out, 1)
    video = out / "w146b_s1_A_vs_B_30fps.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (first.shape[1], first.shape[0]))
    for a in range(1, 241):
        writer.write(tile(frames, out, a))
    writer.release()
    sheets = []
    for title, (lo, hi) in [(k, v) for k, v in EVENTS.items()] + [(f"window {lo}-{hi}", (lo, hi)) for lo, hi in WINDOWS]:
        acts = sorted({max(1, lo - 1), lo, hi, min(240, hi + 1)} | ({(lo + hi) // 2} if hi - lo > 2 else set()))
        rows = [tile(frames, out, a) for a in acts]
        sheet = np.concatenate(rows, axis=0)
        scale = 0.5
        sheet = cv2.resize(sheet, (int(sheet.shape[1] * scale), int(sheet.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        name = out / ("sheet_" + title.split(" (")[0].replace(" ", "_").replace("->", "to") + ".jpg")
        cv2.imwrite(str(name), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        sheets.append({"title": title, "actions": acts, "file": name.name})
    # Object (pelvis owner) yaw and step trajectories from the Blender readbacks
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = np.load(ROOT / "result/w146b/action_b/world_series.npz")
    x = np.arange(1, 241)
    fig, ax = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    for n, c in (("A", "#d62728"), ("B", "#1f77b4")):
        R = z[f"{n}_object"]
        yaw = np.degrees(np.unwrap(np.arctan2(R[:, 1, 1], R[:, 0, 1])))
        ax[0].plot(x, yaw, color=c, label=f"{n} Object forward-axis world yaw (Blender readback)")
        ax[1].plot(x[1:], z[f"{n}_object_step_deg"], color=c, label=f"{n} Object frame-to-frame rotation")
    for a in ax:
        for lo, hi in WINDOWS:
            a.axvspan(lo - 0.5, hi + 0.5, color="#999999", alpha=0.15)
        a.grid(alpha=0.3)
        a.legend(loc="upper right")
    ax[0].set_ylabel("deg")
    ax[1].set_ylabel("deg / frame")
    ax[1].set_xlabel("Action frame")
    fig.suptitle("W146B actual Blender A vs B: pelvis owner (Armature Object) orientation; no S1 anatomical reference")
    fig.tight_layout()
    fig.savefig(out / "object_orientation_A_vs_B.png", dpi=110)
    rep = {"schema": "animcv_w146b_animation_evidence_v1", "video": video.name, "video_frames": 240, "fps": 30.0,
           "frame_size": [int(first.shape[1]), int(first.shape[0])], "source_decoded_frames": len(frames),
           "source": str(SOURCE), "views": VIEWS, "sheets": sheets,
           "note": "diagnostic orthographic Blender views; not calibrated source-camera reprojections"}
    (out / "animation_evidence.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep)[:1500])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("render", "compose"))
    parser.add_argument("--out", type=Path, default=ROOT / "result/w146b/render")
    args = parser.parse_args()
    {"render": render, "compose": compose}[args.mode](args)


if __name__ == "__main__":
    main()
