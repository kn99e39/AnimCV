"""MFB-162 questions as text: one list of items per split, shared by every VLM and every condition.

    python w162_items.py --split test|validation|train        -> W2/bench/<split>/items.json (part 1) and items2.json (part 2)

The wording is fixed here, before any model answers.  Labels come from w162_bench (geometry of the ground truth, metadata or construction).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w162_bench as B  # noqa: E402
import w162_common as W  # noqa: E402

OWN = "\"Own left\" and \"own right\" are the person's own sides, not the sides of the image."
SIDE = {"L": "left", "R": "right"}
TEXT = {
    "A1_identity": "In the first frame one person is outlined: this is the target person. In the last frame two people are outlined and numbered 1 and 2. Which number is the target person?",
    "B1_activity": "What is the outlined person doing in this video?",
    "B2_gait": "How does the outlined person move in this video?",
    "B3_person_contact": "At the end of the video, is the outlined person touching the other person?",
    "C1_facing": "At the end of the video, which way does the front of the outlined person's body (the chest) face?",
    "C2_higher_hand": "At the end of the video, which hand of the outlined person is higher above the ground?",
    "C3_closer_hand": "At the end of the video, which hand of the outlined person is closer to the camera?",
    "C4_hand_height": "At the end of the video, how high is the outlined person's own {hand} hand?",
    "C5_elbow": "At the end of the video, is the outlined person's own {hand} elbow clearly bent or nearly straight?",
    "C6_hand_place": "At the end of the video, where is the outlined person's own {hand} hand?",
    "C7_front_foot": "At the end of the video, which foot of the outlined person is further in front, in the direction the body faces?",
    "C8_legs": "At the end of the video, are the outlined person's legs nearly straight or strongly bent at the knees?",
    "D1_turn": "From the start to the end of the video, how does the facing direction of the outlined person's body change?",
    "D2_hand_vertical": "From the start to the end of the video, how does the outlined person's own {hand} hand move relative to the chest?",
    "D3_playback": "Is this video played forward as it was filmed, or is it played backward in time?",
    "D4_move_state": "How does the outlined person move through the scene during the video?",
    "D5_more_active_hand": "Which hand of the outlined person moves more during the video?",
    "D6_peak_time": "When is the outlined person's own {hand} hand at its highest position relative to the chest?",
    "E5_visibility": "At the end of the video, is the outlined person's own {hand} hand visible or hidden?",
}
PART_OPT = ("the person's own left arm", "the person's own right arm", "the legs", "the orientation of the whole body")
E1_TEXT = ("Left panel: a video of a person (outlined). Right panel: a 3D animation rendered from the same camera, frame by frame at the same moments. "
           "Does the animation show the same body orientation, pose and movement as the outlined person?")
E2_TEXT = ("Left panel: a video of a person (outlined). Panels A and B: two 3D animations rendered from the same camera, frame by frame at the same moments. "
           "Which animation shows the body orientation, pose and movement of the outlined person more faithfully?")
E3_TEXT = ("Left panel: a video of a person (outlined). Right panel: a 3D animation rendered from the same camera, frame by frame at the same moments. "
           "One thing in the animation does not match the person in the video. What is wrong?")
E4_TEXT = ("Left panel: a video of a person (outlined). Right panel: a 3D animation rendered from the same camera, frame by frame at the same moments. "
           "In one half of the clip the person's own {hand} arm in the animation does not match the video. Which half?")
N1_TEXT = "Left panel: a video of a person (outlined). Right panel: a 3D animation of a person. Is the movement of the animation smooth or shaky?"


def mismatch_of(c, clips):
    """Another clip for the mismatched condition: other sequence, same gait label when there is one, two people when needed."""
    g = c["labels"].get("B2_gait")
    pool = [q for q in clips if q["seq"] != c["seq"] and q["labels"].get("B2_gait") == g]
    if c["labels"].get("A1_identity") is not None:
        pool = [q for q in clips if q["seq"] != c["seq"] and q["labels"].get("A1_identity") is not None] or pool
    pool = pool or [q for q in clips if q["seq"] != c["seq"]]
    return pool[B.h01(c["id"], "mis") % len(pool)]["id"]


def part1(clips):
    out = []
    for c in clips:
        for q, (cat, opts) in W.QUESTIONS.items():
            y = c["labels"].get(q)
            if y is None:
                continue
            o = list(c["activity_options"]) if q == "B1_activity" else list(opts)
            it = {"id": f"{c['id']}|{q}", "clip": c["id"], "seq": c["seq"], "stratum": c["stratum"], "q": q, "cat": cat, "hand": c["hand"] if q in W.HAND_Q else None,
                  "text": TEXT[q].format(hand=SIDE[c["hand"]]), "options": o, "label": int(y), "mismatched_clip": mismatch_of(c, clips), "panel": "identity" if q == "A1_identity" else "source", "reverse": False}
            if q == "A1_identity":
                it["order_swapped"] = c.get("order_swapped")
            out.append(it)
            if q == "D3_playback":                                             # the same clip played backward
                out.append(dict(it, id=it["id"] + "|rev", label=1, reverse=True))
    return out


X_TEXT = {"X2_higher_hand": TEXT["C2_higher_hand"], "X3_closer_hand": TEXT["C3_closer_hand"], "X7_front_foot": TEXT["C7_front_foot"],
          "X4_hand_height": "At the end of the video, how high is the outlined person's hand that is further to the {side} in the image?",
          "X5_elbow": "At the end of the video, look at the outlined person's hand that is further to the {side} in the image. Is the elbow of this arm clearly bent or nearly straight?"}
X_GAP = 0.15                                                                     # m between the two limbs across the viewing direction: the picture side is unambiguous


def diagnostic(split, clips):
    """The same facts asked with picture sides instead of the person's own sides (amendment A4)."""
    out = []
    for c in clips:
        X = B.rec(split, c["seq"], c["actor"])["X"][c["start"] + W.CLIP - 1]
        for q, base, joint in (("X2_higher_hand", "C2_higher_hand", W.WRIST), ("X3_closer_hand", "C3_closer_hand", W.WRIST), ("X4_hand_height", "C4_hand_height", W.WRIST), ("X5_elbow", "C5_elbow", W.WRIST),
                               ("X7_front_foot", "C7_front_foot", W.ANKLE)):
            y, d = c["labels"].get(base), X[joint["L"], 0] - X[joint["R"], 0]
            if y is None or abs(d) < X_GAP:
                continue
            left_is_own_left = d < 0
            if q in ("X4_hand_height", "X5_elbow"):
                side = "left" if (c["hand"] == "L") == left_is_own_left else "right"
                text, lab = X_TEXT[q].format(side=side), int(y)
            else:
                text, lab = X_TEXT[q], int(y) if left_is_own_left else 1 - int(y)
            out.append({"id": f"{c['id']}|{q}", "clip": c["id"], "seq": c["seq"], "stratum": c["stratum"], "q": q, "cat": "X", "hand": c["hand"], "text": text, "options": list(W.QUESTIONS[q][1]), "label": lab,
                        "mismatched_clip": mismatch_of(c, clips), "panel": "source", "reverse": False, "own_side_agrees": bool(left_is_own_left)})
    return out


def part2(clips, cands):
    by = {}
    for r in cands:
        by.setdefault(r["clip"], {})[r["cand"]] = r
    cl = {c["id"]: c for c in clips}
    ids = sorted(by)
    out = []

    def add(kind, cid, a, b=None, **k):
        out.append(dict({"id": f"{cid}|{kind}|{a}" + (f"|{b}" if b else ""), "clip": cid, "seq": cl[cid]["seq"], "stratum": cl[cid]["stratum"], "kind": kind, "a": a, "b": b}, **k))
    for i, cid in enumerate(ids):
        R = by[cid]
        hand = cl[cid]["hand"]
        other = [q for q in ids if cl[q]["seq"] != cl[cid]["seq"]]
        mis = other[B.h01(cid, "mis2") % len(other)]
        for n, r in R.items():
            truth = r["truth"]
            if r["type"] == "real":
                add("E1", cid, n, label=None, type="real", err=r["err"])
                add("N1", cid, n, label=None, type="real", err=r["err"])
                continue
            if n == "jitter":
                add("N1", cid, n, label=1, type=r["type"])
                continue
            add("E1", cid, n, label=0 if n == "gt" else 1, type=r["type"], err=r["err"])               # option 0 = yes
            if n == "gt":
                add("N1", cid, n, label=0, type="1_correct")
                add("E1", cid, f"{mis}:gt", label=1, type="mismatched_video")                          # a correct animation of another clip
                continue
            add("E2", cid, "gt", n, label=0, type=r["type"])
            if n in ("hand_offset", "arm_swap", "arm_frozen", "legs_swap", "yaw"):
                p = truth["part"]
                add("E3", cid, n, label={"arm_L": 0, "arm_R": 1, "legs": 2, "orientation": 3}[p], type=r["type"])
            if n == "arm_frozen":
                add("E4", cid, n, label=int(truth["half"]), type=r["type"], hand=hand)
        real = [n for n in R if R[n]["type"] == "real"] + ["gt"]
        for x in range(len(real)):
            for y in range(x + 1, len(real)):
                a, b = R[real[x]]["err"], R[real[y]]["err"]
                ha, hb = (a["hand_L"] + a["hand_R"]) / 2, (b["hand_L"] + b["hand_R"]) / 2
                dh, dj = ha - hb, a["joints"] - b["joints"]
                if abs(dh) >= 5 or abs(dj) >= 3:
                    if dh * dj < 0 and abs(dh) >= 1 and abs(dj) >= 1:
                        continue                                                                       # hands and body disagree: no single better one
                    lab = 0 if (dh if abs(dh) >= 5 else dj) < 0 else 1
                    closer, farther = (a, b) if lab == 0 else (b, a)
                    add("E2", cid, real[x], real[y], label=lab, type="real_pair" if "gt" not in (real[x], real[y]) else "real_vs_gt", d_hand=round(dh, 2), d_joints=round(dj, 2),
                        closer_is_shakier=bool(closer["jerk"] > 1.25 * farther["jerk"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--diagnostic", action="store_true", help="only items_x.json (amendment A4); the declared lists stay untouched")
    a = ap.parse_args()
    d = B.BENCH / a.split
    clips = json.loads((d / "clips.json").read_text())
    if a.diagnostic:
        it = diagnostic(a.split, clips)
        (d / "items_x.json").write_text(json.dumps(it, indent=0))
        print("diagnostic:", len(it), {q: (sum(i["q"] == q for i in it), sum(i["label"] for i in it if i["q"] == q)) for q in X_TEXT}, "own side = picture side in", sum(i["own_side_agrees"] for i in it))
        return
    it = part1(clips)
    (d / "items.json").write_text(json.dumps(it, indent=0))
    print("part 1:", len(it), "items", {q: sum(i["q"] == q for i in it) for q in W.QUESTIONS})
    f = d / "cands.json"
    if f.exists():
        i2 = part2(clips, json.loads(f.read_text()))
        (d / "items2.json").write_text(json.dumps(i2, indent=0))
        n = {}
        for i in i2:
            n[(i["kind"], i["type"])] = n.get((i["kind"], i["type"]), 0) + 1
        print("part 2:", len(i2), n)


if __name__ == "__main__":
    main()
