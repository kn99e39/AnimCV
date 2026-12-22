"""W156 Stage-1 data (vislab70 CPU, WHAM env): high-resolution crops and native orientation question items.

  crops512  re-crop every planned frame (W153 sample plan: TRAIN_ADAPT, VAL_SELECT, EVAL_FRESH all valid frames; HIST_DEV
            its declared every-other-frame subset) from the original 3DPW image at 512 px with the same WHAM bbox as the
            256 px crop; records the native crop side (px) so that upsampled frames (side < 512) are reported separately
  native    one upper-body facing question per frame (VAL_SELECT, EVAL_FRESH, HIST_DEV planned frames, every 2nd), 8 image-
            relative options in a seeded rotated order; items carry no label; answer keys are written to a separate file
Outputs: /ssd/nd/animcv-w156/{crops512,data}.  Nothing here is committed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import w152_geometry as G  # noqa: E402
import w156_semantics as SEM  # noqa: E402

W = Path("/ssd/nd/animcv-w156")
RAW = Path("/ssd/nd/animcv-data/datasets/3dpw")
PLAN = Path("/ssd/nd/animcv-w153/samples.json")
SIZE = 512
LETTERS = "ABCDEFGH"
# image-relative facing options, index = yaw bin (0 = chest toward the camera, + = toward the image right)
FACING = ("toward the camera", "toward the camera and to the right side of the image", "to the right side of the image",
          "away from the camera and to the right side of the image", "away from the camera (we see the back)",
          "away from the camera and to the left side of the image", "to the left side of the image",
          "toward the camera and to the left side of the image")
QUESTION = ("Look at the person in the image. Which way is the front of the person's upper body (the chest) facing? "
            "Answer with the letter of the best option.")


def plan(roles):
    return [x for x in json.loads(PLAN.read_text())["pairs"] if x["role"] in roles]


def sequence_of(x):
    return x["sequence"]


def cmd_crops512(a):
    import cv2  # noqa: F401
    import w152_data as WD
    out = W / "crops512"
    out.mkdir(parents=True, exist_ok=True)
    rep = {}
    for x in plan(a.roles.split(",")):
        f = out / f"{x['pair']}.npz"
        if f.exists():
            continue
        z = np.load(Path(x["root"]) / f"{x['pair']}.npz")
        ts = np.array(x["static"], int)
        crops = np.zeros((len(ts), SIZE, SIZE, 3), np.uint8)
        side = np.zeros(len(ts))
        d = RAW / "imageFiles" / x["sequence"]
        for i, t in enumerate(ts):
            import cv2 as cv
            img = cv.imread(str(d / f"image_{int(z['native_frame'][t]):05d}.jpg"))[:, :, ::-1]
            crops[i], _ = WD.crop_image(img, z["bbox"][t], size=SIZE)
            side[i] = 200.0 * z["bbox"][t][2]
        # identity check: the 512 crop downsampled to 256 matches the stored 256 crop
        import cv2 as cv
        chk = np.mean([np.abs(cv.resize(crops[i], (256, 256), interpolation=cv.INTER_AREA).astype(float) - z["crop"][ts[i]].astype(float)).mean()
                       for i in range(0, len(ts), max(1, len(ts) // 5))])
        np.savez(f, t=ts, crop=crops, side=side)
        rep[x["pair"]] = {"frames": int(len(ts)), "side_median": float(np.median(side)), "frac_ge_512": float((side >= SIZE).mean()),
                          "mean_abs_diff_vs_256_crop": float(chk)}
        print(x["pair"], rep[x["pair"]], flush=True)
    p = W / "crops512" / "index.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update(rep)
    p.write_text(json.dumps(old, indent=1))


def cmd_native(a):
    out = W / "data"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(156)
    items, keys = [], []
    for x in plan(("VAL_SELECT", "EVAL_FRESH", "HIST_DEV")):
        z = np.load(Path(x["root"]) / f"{x['pair']}.npz")
        Pg = G.fk_rr(z["ref_local"], z["ref_rest"])
        yb = SEM.yaw_bin(SEM.orientation(Pg)["yaw_upper"])
        for t in x["static"][::2]:
            rot = int(rng.integers(8))
            order = [(rot + k) % 8 for k in range(8)]            # option k shows facing bin order[k]
            iid = len(items)
            items.append({"id": iid, "root": x["root"], "pair": x["pair"], "frames": [int(t)],
                          "text": QUESTION + "\n" + "\n".join(f"{LETTERS[k]}. {FACING[b]}" for k, b in enumerate(order)),
                          "letters": LETTERS, "order": order})
            keys.append({"id": iid, "pair": x["pair"], "t": int(t), "role": x["role"], "bin": int(yb[int(t)])})
    (out / "orient.items.json").write_text(json.dumps(items) + "\n")
    (out / "orient.answers.json").write_text(json.dumps(keys) + "\n")
    print(len(items), "items")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("crops512")
    c.add_argument("--roles", default="TRAIN_ADAPT,VAL_SELECT,EVAL_FRESH,HIST_DEV")
    sub.add_parser("native")
    a = ap.parse_args()
    {"crops512": cmd_crops512, "native": cmd_native}[a.cmd](a)


if __name__ == "__main__":
    main()
