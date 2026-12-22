"""W154 data (vislab70 WHAM env, CPU): unused-TEST population, evaluation items and the prior sample.

  fresh   EVAL_UNUSED: the 8 3DPW TEST sequences never used by W149-W153 or by any motion question (they were in W148's
          NEW set, probed by a frozen VLM on ~7 frames each).  One centred 150-frame window per actor; crop = square box
          around the dataset-provided OpenPose detections (3DPW ``poses2d``; not the reference), side 1.25 x extent,
          9-frame median smoothing, 256 x 256.  Reference joints / uv are labels only.
  items   evaluation / selection items.  Prompt fields go to ``<pop>.items.json`` (what the model job reads); answers and
          label metadata go to ``<pop>.answers.json`` (read only by the analysis / the VAL selection).
  prior   class frequencies of every (family, subject) on TRAIN_ADAPT (forward + reversed) for the prior control.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]

import w153_relations as REL  # noqa: E402
import w154_qa as QA  # noqa: E402

RAW = Path("/ssd/nd/animcv-data/datasets/3dpw")
W153 = Path("/ssd/nd/animcv-w153")
UNUSED = ("downtown_bar_00", "downtown_crossStreets_00", "downtown_downstairs_00", "downtown_enterShop_00", "downtown_upstairs_00",
          "downtown_walkBridge_01", "downtown_weeklyMarket_00", "office_phoneCall_00")
WIN = 150


# ------------------------------------------------------------------------------------------------- fresh ---
def openpose_box(p2d):
    """p2d (3, 18) x, y, conf -> (cx, cy, side) or None (>= 6 body keypoints with conf > 0.3)."""
    c = p2d[2, :14]
    ok = np.isfinite(c) & (c > 0.3)
    if ok.sum() < 6:
        return None
    x, y = p2d[0, :14][ok], p2d[1, :14][ok]
    return (x.min() + x.max()) / 2, (y.min() + y.max()) / 2, 1.25 * max(x.max() - x.min(), y.max() - y.min())


def medfilt(v, ok, k=9):
    out = v.copy()
    idx = np.where(ok)[0]
    for i in idx:
        nb = idx[np.abs(idx - i) <= k // 2]
        out[i] = np.median(v[nb])
    return out


def cmd_fresh(a):
    import cv2
    import w146b_core as core
    from w152_data import crop_image
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    index = []
    for seq in UNUSED:
        ref = core.Reference3DPW(RAW / "sequenceFiles" / "test" / f"{seq}.pkl")
        for actor, A in enumerate(ref.actors):
            n = len(A["valid"])
            first = max(0, n // 2 - WIN // 2)
            fr = np.arange(first, min(n, first + WIN))
            boxes = [openpose_box(A["p2d"][f]) for f in fr]
            ok = np.array([b is not None for b in boxes]) & A["valid"][fr]
            if ok.sum() < 40:
                print(seq, actor, "skipped: valid", int(ok.sum()))
                continue
            B = np.array([b if b is not None else (np.nan, np.nan, np.nan) for b in boxes], float)
            for k in range(3):
                B[:, k] = medfilt(B[:, k], ok)
            bbox = np.stack([B[:, 0], B[:, 1], B[:, 2] / 200.0], -1)
            crops = np.zeros((len(fr), 256, 256, 3), np.uint8)
            inside = np.zeros(len(fr))
            for i, f in enumerate(fr):
                if not ok[i]:
                    continue
                img = cv2.cvtColor(cv2.imread(str(RAW / "imageFiles" / seq / f"image_{f:05d}.jpg")), cv2.COLOR_BGR2RGB)
                crops[i], inside[i] = crop_image(img, bbox[i])
            jcv = A["jcv"][fr]
            sv = ok & (inside >= 0.6)
            pair = f"un_{seq}__a{actor}"
            np.savez(out / f"{pair}.npz", crop=crops, ref_rr=jcv - jcv[:, :1], uv=REL.project_crop(jcv, ref.K, np.where(ok[:, None], bbox, 1.0)).astype(np.float32),
                     sample_valid=sv, native_frame=fr, bbox=bbox, crop_inside=inside)
            index.append({"pair": pair, "sequence": seq, "actor": actor, "role": "EVAL_UNUSED", "frames": [int(fr[0]), int(fr[-1])],
                          "valid": int(sv.sum()), "root": str(out)})
            print(pair, int(sv.sum()), flush=True)
    (out / "index.json").write_text(json.dumps({"pairs": index, "crop_rule": "OpenPose poses2d box x1.25, 9-frame median, 256 px",
                                                "window": WIN}, indent=1) + "\n")


# ------------------------------------------------------------------------------------------------- items ---
class Src:
    """Arrays of one pair: reference joints (camera, root-relative) and crop-frame uv."""

    def __init__(self, x):
        self.x = x
        z = np.load(Path(x["root"]) / f"{x['pair']}.npz")
        self.P = z["ref_rr"]
        self.uv = z["uv"] if "uv" in z.files else np.load(W153 / "uv" / f"{x['pair']}.npz")["uv"]
        self.valid = z["sample_valid"]


def populations():
    plan = json.loads((W153 / "samples.json").read_text())["pairs"]
    pops = {"EVAL_FRESH": [], "VAL_SELECT": [], "TRAIN_ADAPT": []}
    for x in plan:
        if x["role"] in pops:
            pops[x["role"]].append(x)
    fi = Path(a_fresh) / "index.json"
    pops["EVAL_UNUSED"] = []
    for x in json.loads(fi.read_text())["pairs"]:
        z = np.load(Path(x["root"]) / f"{x['pair']}.npz")
        v = np.where(z["sample_valid"])[0]
        vs = set(v.tolist())
        x = dict(x, temporal=[int(t) for t in v if t + REL.DELTA_T in vs], static=[int(t) for t in v], far={})
        pops["EVAL_UNUSED"].append(x)
    return pops


a_fresh = "/ssd/nd/animcv-w154/fresh"


def add(items, answers, pop, x, frames, kind, family, subject, tmpl, order, cls, extra=None):
    key = QA.item_key(pop, x["pair"], *frames, kind, family, subject, tmpl)
    text, letters = QA.prompt(family, subject, tmpl, order)
    iid = len(items)
    items.append({"id": iid, "pop": pop, "root": x["root"], "pair": x["pair"], "frames": [int(f) if f is not None else None for f in frames],
                  "text": text, "letters": letters})
    answers.append({"id": iid, "pop": pop, "pair": x["pair"], "sequence": x["sequence"], "frames": [int(f) if f is not None else None for f in frames],
                    "kind": kind, "family": family, "subject": subject if not isinstance(subject, tuple) else list(subject),
                    "template": tmpl, "order": order, "label": None if cls is None else int(cls), **(extra or {})})


def battery(pop, x, t, rng, items, answers, full):
    S = Src(x)
    a, b = t, t + REL.DELTA_T
    fw = QA.temporal_labels(S.P[a], S.P[b], S.uv[a], S.uv[b])
    group = QA.item_key(pop, x["pair"], t)[:16]
    chosen = {}
    fams = QA.TEMPORAL if full else QA.PRIMARY + ("B_mot2", "B_dist2")
    for f in QA.PRIMARY + ("D_limb",) + ("B_mot2", "B_dist2"):
        if f not in fams:
            continue
        link = None
        if f == "B_dist2" and "C_dist" in chosen:
            link = chosen["C_dist"][0]
        if f == "B_mot2" and "C_motion" in chosen:
            link = chosen["C_motion"][0]
        if link is not None and fw[f].get(link, QA.AMBIG) != QA.AMBIG:
            sub, c, linked = link, fw[f][link], True
        else:
            ch = QA.choose(fw, rng, f)
            if ch is None:
                continue
            (sub, c), linked = ch, False
        chosen[f] = (sub, c)
        tmpl = int(rng.integers(2))
        order = QA.option_order(QA.item_key("order", pop, x["pair"], t, f, sub), QA.n_classes(f))
        ex = {"group": group, "linked": linked}
        add(items, answers, pop, x, (a, b), "fwd", f, sub, tmpl, order, c, ex)
        add(items, answers, pop, x, (b, a), "rev", f, sub, tmpl, order, QA.reverse_class(f, c), ex)
        if f != "D_limb":
            add(items, answers, pop, x, (a, a), "dup", f, sub, tmpl, order, QA.NONE_CLASS[f], ex)
        if full and f in QA.PRIMARY:
            add(items, answers, pop, x, (a, None), "blank", f, sub, tmpl, order, None, dict(ex, fwd_label=int(c)))
            add(items, answers, pop, x, (a, b), "fwd_heldout", f, sub, "h", order, c, ex)
            add(items, answers, pop, x, (b, a), "rev_heldout", f, sub, "h", order, QA.reverse_class(f, c), ex)
    if not full:
        return
    # same-actor far pair (larger, unseen interval)
    fr = x["far"].get(str(t))
    if fr is not None and S.valid[fr]:
        fl = QA.temporal_labels(S.P[a], S.P[fr], S.uv[a], S.uv[fr])
        for f in QA.PRIMARY:
            ch = QA.choose(fl, rng, f)
            if ch is not None:
                order = QA.option_order(QA.item_key("order", pop, x["pair"], t, fr, f, ch[0]), QA.n_classes(f))
                add(items, answers, pop, x, (a, fr), "far", f, ch[0], int(rng.integers(2)), order, ch[1], {"group": group})
    # static anchors: linked depth (C_depth pair) and flexion (C_flex joint) on both frames, independent L/R on frame a
    for fr_, tag in ((a, "a"), (b, "b")):
        st = QA.static_labels(S.P[fr_], S.uv[fr_])
        if "C_depth" in chosen and st["A_depth"][chosen["C_depth"][0]] != QA.AMBIG:
            sub = chosen["C_depth"][0]
            order = QA.option_order(QA.item_key("order", pop, x["pair"], t, "A_depth", sub), 2)
            add(items, answers, pop, x, (fr_,), f"static_{tag}", "A_depth", sub, 0, order, st["A_depth"][sub], {"group": group, "linked": True})
        if "C_flex" in chosen and chosen["C_flex"][0] in QA.FLEX_STATE_J and st["A_flex"][chosen["C_flex"][0]] != QA.AMBIG:
            sub = chosen["C_flex"][0]
            order = QA.option_order(QA.item_key("order", pop, x["pair"], t, "A_flex", sub), 2)
            add(items, answers, pop, x, (fr_,), f"static_{tag}", "A_flex", sub, 0, order, st["A_flex"][sub], {"group": group, "linked": True})
    st = QA.static_labels(S.P[a], S.uv[a])
    for f in QA.STATIC:
        ch = QA.choose(st, rng, f)
        if ch is not None:
            order = QA.option_order(QA.item_key("order", pop, x["pair"], t, "ind", f, ch[0]), 2)
            add(items, answers, pop, x, (a,), "static_ind", f, ch[0], int(rng.integers(2)), order, ch[1], {"group": group, "linked": False})


def cmd_items(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pops = populations()
    spec = {"EVAL_FRESH": (4, True), "EVAL_UNUSED": (8, False), "VAL_SELECT": (5, False)}
    rep = {}
    for pop, (stride, full) in spec.items():
        rng = np.random.default_rng(154)
        items, answers = [], []
        for x in pops[pop]:
            for t in x["temporal"][::stride]:
                battery(pop, x, t, rng, items, answers, full)
        if pop == "VAL_SELECT":       # selection set: primary families, forward / reversed, seen templates only
            keep = [i for i, an in enumerate(answers) if an["family"] in QA.PRIMARY and an["kind"] in ("fwd", "rev")]
            items = [dict(items[i], id=k) for k, i in enumerate(keep)]
            answers = [dict(answers[i], id=k) for k, i in enumerate(keep)]
        (out / f"{pop}.items.json").write_text(json.dumps(items) + "\n")
        (out / f"{pop}.answers.json").write_text(json.dumps(answers) + "\n")
        from collections import Counter
        rep[pop] = {"items": len(items), "pairs": len({(an["pair"], an["frames"][0]) for an in answers if an["kind"] == "fwd"}),
                    "sequences": len({an["sequence"] for an in answers}), "by_kind": Counter(an["kind"] for an in answers),
                    "by_family": Counter(an["family"] for an in answers),
                    "images": sum(len([f for f in it["frames"]]) for it in items)}
        print(pop, json.dumps(rep[pop]), flush=True)
    (out / "items_summary.json").write_text(json.dumps(rep, indent=1) + "\n")


def cmd_prior(a):
    pops = populations()
    cnt = {}
    for x in pops["TRAIN_ADAPT"]:
        S = Src(x)
        for t in x["temporal"]:
            for (p, q) in ((t, t + REL.DELTA_T), (t + REL.DELTA_T, t)):
                lab = QA.temporal_labels(S.P[p], S.P[q], S.uv[p], S.uv[q])
                for f, d in lab.items():
                    for s, c in d.items():
                        if c != QA.AMBIG:
                            cnt.setdefault(f, {}).setdefault(str(s), np.zeros(QA.n_classes(f), int))[c] += 1
        for t in x["static"]:
            lab = QA.static_labels(S.P[t], S.uv[t])
            for f, d in lab.items():
                for s, c in d.items():
                    if c != QA.AMBIG:
                        cnt.setdefault(f, {}).setdefault(str(s), np.zeros(2, int))[c] += 1
    Path(a.out).write_text(json.dumps({f: {s: v.tolist() for s, v in d.items()} for f, d in cnt.items()}) + "\n")
    print({f: int(sum(np.sum(v) for v in d.values())) for f, d in cnt.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for n in ("fresh", "items", "prior"):
        p = sp.add_parser(n)
        p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"fresh": cmd_fresh, "items": cmd_items, "prior": cmd_prior}[a.cmd](a)


if __name__ == "__main__":
    main()
