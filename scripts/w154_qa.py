"""W154 native motion-QA contract (numpy only; runs in the WHAM env, the Qwen container and locally).

Multiple-choice questions about one person in one image (static anchors) or in two images of the same person shown
"first then second" (temporal).  Every answer is computed from 3DPW reference joints with the W153 relation contract
(``w153_relations``) plus the bands declared here; the model never receives joints, labels or metadata, only the crop
image(s) and the question text.  Option order is a seeded permutation of the item key, so a letter is never tied to an
answer, and the same permutation is used for the forward, reversed, duplicated and blank variants of an item.

Families (class 'none' = no clear change; values between the 'none' band and the decisive band are AMBIGUOUS and are
never asked):
  A_lr      static, image: is X to the image-left or image-right of Y            uv x-difference, 8 px / ambiguous < 8 px
  A_depth   static, camera: which of X, Y is closer to the camera                 |dz| >= 5 cm (W153 band)
  A_flex    static: is the knee / elbow bent or nearly straight                    angle < 140 deg bent, > 160 straight
  B_mot2    2D temporal: image-plane movement of X relative to the pelvis          >= 8 px dominant axis; none < 3 px
  B_dist2   2D temporal: image distance X-Y increased / decreased / none           >= 8 px; none < 3 px
  C_dist    3D temporal: normalised 3D distance X-Y (W153 dchange)                 >= 0.03; none < 0.01
  C_flex    3D temporal: flexion change (W153 flexchange)                           >= 5 deg; none < 2 deg
  C_motion  3D temporal: body-relative movement direction (W153 motion)            >= 3 cm (W153); none < 1.5 cm
  C_depth   3D temporal (camera space): X moved closer / farther vs Y              |d(z_X - z_Y)| >= 5 cm; none < 2 cm
  D_limb    whole body: which body part moved most (body-relative)                top >= 3 cm and top - 2nd >= 2 cm;
                                                                                    none: top < 1.5 cm
Temporal labels are b minus a for the presented order (first image a, second b); the reversed presentation flips every
directional class and keeps 'none' / D_limb.  Body-relative motion uses each frame's own body frame (W153), so camera
rotation is not body motion; it is not a world-space displacement.  Two frames give the net change only, not the path.
"""

from __future__ import annotations

import hashlib

import numpy as np

import w153_relations as REL

PX = 128.0                     # crop units -> px of the 256 crop
LETTERS = "ABCDEFG"
J13 = (15, 16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8)
BONE = {tuple(sorted((k, p))) for k, p in REL.BONES}
PAIRS = [(i, j) for a, i in enumerate(J13) for j in J13[a + 1:] if tuple(sorted((i, j))) not in BONE and {i, j} not in ({1, 2}, {16, 17})]
PAIR_IDX = [REL.PAIRS.index(tuple(sorted(p))) for p in PAIRS]
MOT_J = (15, 18, 19, 20, 21, 4, 5, 7, 8)
FLEX_STATE_J = ("left knee", "right knee", "left elbow", "right elbow")
LIMBS = {"left arm": (18, 20), "right arm": (19, 21), "left leg": (4, 7), "right leg": (5, 8), "head": (15,)}
BANDS = {"lr_px": 8.0, "depth_m": REL.BAND["depth_m"], "bent_deg": 140.0, "straight_deg": 160.0,
         "mot2_px": 8.0, "mot2_none_px": 3.0, "dist2_px": 8.0, "dist2_none_px": 3.0,
         "dist": REL.BAND["dchange"], "dist_none": 0.01, "flex_deg": REL.BAND["flexchange_deg"], "flex_none_deg": 2.0,
         "motion_m": REL.BAND["motion_m"], "motion_none_m": 0.015, "depthc_m": 0.05, "depthc_none_m": 0.02,
         "limb_m": 0.03, "limb_margin_m": 0.02, "limb_none_m": 0.015}
AMBIG = -1
FAMILIES = ("A_lr", "A_depth", "A_flex", "B_mot2", "B_dist2", "C_dist", "C_flex", "C_motion", "C_depth", "D_limb")
STATIC = ("A_lr", "A_depth", "A_flex")
TEMPORAL = ("B_mot2", "B_dist2", "C_dist", "C_flex", "C_motion", "C_depth", "D_limb")
PRIMARY = ("C_dist", "C_flex", "C_motion", "C_depth")
NONE_CLASS = {"B_mot2": 4, "B_dist2": 2, "C_dist": 2, "C_flex": 2, "C_motion": 6, "C_depth": 2, "D_limb": 5}
# reversed presentation: class map (directional classes swap, 'none' stays)
REVERSE = {"B_mot2": (1, 0, 3, 2, 4), "B_dist2": (1, 0, 2), "C_dist": (1, 0, 2), "C_flex": (1, 0, 2),
           "C_motion": (1, 0, 3, 2, 5, 4, 6), "C_depth": (1, 0, 2), "D_limb": (0, 1, 2, 3, 4, 5)}

# flexion semantics: sign of W153 flexchange that means "more bent / raised / tilted"
FLEX_MORE = {"left knee": -1, "right knee": -1, "left elbow": -1, "right elbow": -1, "left hip": -1, "right hip": -1,
             "left shoulder": +1, "right shoulder": +1, "trunk": +1}


# ------------------------------------------------------------------------------------------------- labels ---
def _three(v, band, none):
    return np.where(v >= band, 0, np.where(v <= -band, 1, np.where(np.abs(v) < none, 2, AMBIG)))


def static_labels(P, uv):
    """Single frame: P (24, 3) root-relative camera joints, uv (24, 2) crop units -> {family: {subject: class}}."""
    s = REL.static(P)
    out = {"A_lr": {}, "A_depth": {}, "A_flex": {}}
    for (i, j), k in zip(PAIRS, PAIR_IDX):
        dx = (uv[i, 0] - uv[j, 0]) * PX
        out["A_lr"][(i, j)] = 0 if dx <= -BANDS["lr_px"] else 1 if dx >= BANDS["lr_px"] else AMBIG     # 0: X image-left of Y
        dz = P[i, 2] - P[j, 2]
        out["A_depth"][(i, j)] = 0 if dz <= -BANDS["depth_m"] else 1 if dz >= BANDS["depth_m"] else AMBIG  # 0: X closer
    for n in FLEX_STATE_J:
        a = s["flex"][REL.FLEX_NAMES.index(n)]
        out["A_flex"][n] = 0 if a < BANDS["bent_deg"] else 1 if a > BANDS["straight_deg"] else AMBIG       # 0: bent
    return out


def temporal_labels(Pa, Pb, uva, uvb):
    """Presented pair (first a, second b) -> {family: {subject: class}}."""
    t = REL.temporal(Pa, Pb)
    out = {f: {} for f in TEMPORAL}
    for (i, j), k in zip(PAIRS, PAIR_IDX):
        out["C_dist"][(i, j)] = int(_three(t["dchange"][k], BANDS["dist"], BANDS["dist_none"]))
        dd = (Pb[i, 2] - Pb[j, 2]) - (Pa[i, 2] - Pa[j, 2])
        out["C_depth"][(i, j)] = int(_three(-dd, BANDS["depthc_m"], BANDS["depthc_none_m"]))                    # 0: X closer
        d2 = (np.linalg.norm(uvb[i] - uvb[j]) - np.linalg.norm(uva[i] - uva[j])) * PX
        out["B_dist2"][(i, j)] = int(_three(d2, BANDS["dist2_px"], BANDS["dist2_none_px"]))
    for n in REL.FLEX_NAMES:
        v = t["flexchange"][REL.FLEX_NAMES.index(n)] * FLEX_MORE[n]
        out["C_flex"][n] = int(_three(v, BANDS["flex_deg"], BANDS["flex_none_deg"]))                             # 0: more bent
    for j in MOT_J:
        m = t["motion_mag"][j - 1]
        out["C_motion"][j] = int(t["motion"][j - 1]) if m >= BANDS["motion_m"] else 6 if m < BANDS["motion_none_m"] else AMBIG
        d = ((uvb[j] - uvb[0]) - (uva[j] - uva[0])) * PX
        mg = np.linalg.norm(d)
        if mg < BANDS["mot2_none_px"]:
            out["B_mot2"][j] = 4
        elif mg < BANDS["mot2_px"]:
            out["B_mot2"][j] = AMBIG
        else:
            ax = int(np.argmax(np.abs(d)))
            out["B_mot2"][j] = (0 if d[0] > 0 else 1) if ax == 0 else (2 if d[1] > 0 else 3)     # 0 right 1 left 2 down 3 up
    mags = {g: float(np.mean([t["motion_mag"][j - 1] for j in js])) for g, js in LIMBS.items()}
    order = sorted(mags.values(), reverse=True)
    top = max(mags, key=mags.get)
    if order[0] < BANDS["limb_none_m"]:
        out["D_limb"]["whole"] = 5
    elif order[0] >= BANDS["limb_m"] and order[0] - order[1] >= BANDS["limb_margin_m"]:
        out["D_limb"]["whole"] = list(LIMBS).index(top)
    else:
        out["D_limb"]["whole"] = AMBIG
    return out


def reverse_class(family, c):
    return c if c == AMBIG else REVERSE[family][c]


# ---------------------------------------------------------------------------------------------- templates ---
def jn(j):
    return REL.NAMES[j] if isinstance(j, (int, np.integer)) else j


TEMPORAL_PREFIX = {
    "train": "The two images show the same person at two moments: first the first image, then the second image.",
    "heldout": "Picture 1 was taken before picture 2; both show one and the same person.",
}

# family -> template set -> (question, option texts by class)
T = {
    "A_lr": {
        0: ("In the image, is the person's {X} to the left or to the right of their {Y} (left and right as seen in the image)?",
            ("to the left in the image", "to the right in the image")),
        1: ("Looking at the image, where is the {X} relative to the {Y}, horizontally?", ("image-left of it", "image-right of it")),
        "h": ("Seen from the viewer's position, does the {X} appear on the left side or the right side of the {Y}?",
              ("on the left side", "on the right side")),
    },
    "A_depth": {
        0: ("Which is closer to the camera: the person's {X} or their {Y}?", ("the {X}", "the {Y}")),
        1: ("Of the {X} and the {Y}, which one is nearer to the camera?", ("the {X}", "the {Y}")),
        "h": ("Which body part is at a smaller distance from the viewer: {X} or {Y}?", ("{X}", "{Y}")),
    },
    "A_flex": {
        0: ("Is the person's {X} clearly bent or nearly straight?", ("clearly bent", "nearly straight")),
        1: ("Describe the {X} of the person.", ("it is bent", "it is almost fully extended")),
        "h": ("How is the {X} held in this picture?", ("flexed", "extended")),
    },
    "B_mot2": {
        0: ("Compared with the person's pelvis, how did the {X} move in the image from the first to the second image?",
            ("to the right in the image", "to the left in the image", "down in the image", "up in the image", "no clear movement")),
        1: ("Relative to the hips, in which image direction did the {X} shift between the two images?",
            ("image-right", "image-left", "image-down", "image-up", "it did not clearly shift")),
        "h": ("Relative to the hips, how does the {X} shift on screen from picture 1 to picture 2?",
              ("rightward on screen", "leftward on screen", "downward on screen", "upward on screen", "no visible shift")),
    },
    "B_dist2": {
        0: ("In the image, did the distance between the person's {X} and {Y} get larger or smaller from the first to the second image?",
            ("larger", "smaller", "no clear change")),
        1: ("On the image plane, how did the gap between the {X} and the {Y} change between the two images?",
            ("it grew", "it shrank", "it stayed about the same")),
        "h": ("On screen, from picture 1 to picture 2, the gap between the {X} and the {Y} ...",
              ("widens", "narrows", "remains roughly equal")),
    },
    "C_dist": {
        0: ("In 3D, did the distance between the person's {X} and {Y} increase or decrease from the first to the second image?",
            ("increased", "decreased", "no clear change")),
        1: ("Between the two moments, did the person's {X} and {Y} move apart or come together in real space?",
            ("moved apart", "came together", "kept about the same distance")),
        "h": ("In the real 3D world, from picture 1 to picture 2, the {X} and the {Y} of this person ...",
              ("separate further", "draw closer to each other", "keep their separation")),
    },
    "C_flex": {
        0: ("From the first to the second image, how did the person's {X} change?", ("{MORE}", "{LESS}", "no clear change")),
        1: ("Between the two moments, what happened at the person's {X}?", ("{MORE}", "{LESS}", "it stayed about the same")),
        "h": ("Picture 1 to picture 2: the {X} of this person ...", ("{MORE}", "{LESS}", "is unchanged")),
    },
    "C_motion": {
        0: ("Relative to the person's own torso, in which direction did the {X} mainly move from the first to the second image?",
            ("toward the person's own left side", "toward the person's own right side", "upward, toward the head",
             "downward, toward the feet", "forward, in front of the body", "backward, behind the body", "no clear movement")),
        1: ("Measured from the person's own body, where did the {X} mostly go between the two images?",
            ("to the person's left", "to the person's right", "up along the body", "down along the body",
             "to the front of the body", "to the back of the body", "it stayed in place")),
        "h": ("In the person's own body coordinates, picture 1 to picture 2, the {X} travels mainly ...",
              ("to their left", "to their right", "headward", "footward", "frontward", "rearward", "nowhere noticeable")),
    },
    "C_depth": {
        0: ("Compared with the person's {Y}, did the {X} move closer to the camera or farther from it from the first to the second image?",
            ("closer to the camera", "farther from the camera", "no clear change")),
        1: ("Relative to the {Y}, how did the {X} move along the viewing direction between the two images?",
            ("toward the camera", "away from the camera", "no clear change in depth")),
        "h": ("Picture 1 to picture 2, taking the {Y} as reference, the {X} ...",
              ("approaches the viewer", "recedes from the viewer", "keeps its depth")),
    },
    "D_limb": {
        0: ("Relative to the torso, which part of the person moved the most from the first to the second image?",
            ("the left arm", "the right arm", "the left leg", "the right leg", "the head", "nothing moved clearly")),
        1: ("Which body part changed its position relative to the torso the most between the two images?",
            ("left arm", "right arm", "left leg", "right leg", "head", "no part moved clearly")),
        "h": ("From picture 1 to picture 2, which part of the body shows the largest movement relative to the trunk?",
              ("the left arm", "the right arm", "the left leg", "the right leg", "the head", "none noticeably")),
    },
}
FLEX_WORDS = {"knee": ("bent more", "straightened"), "elbow": ("bent more", "straightened"),
              "hip": ("flexed more (thigh closer to the torso)", "extended (thigh away from the torso)"),
              "shoulder": ("raised further from the torso", "lowered toward the torso"), "trunk": ("bent or tilted more", "straightened")}
INSTRUCTION = "Answer with the letter of the correct option only."


def item_key(*parts):
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()


def option_order(key, n):
    rng = np.random.default_rng(int(key[:12], 16))
    return [int(x) for x in rng.permutation(n)]


def prompt(family, subject, tmpl, order):
    """-> (question text, letters).  order[k] = class shown at letter k."""
    q, opts = T[family][tmpl]
    if isinstance(subject, tuple):
        X, Y = jn(subject[0]), jn(subject[1])
    else:
        X, Y = jn(subject), ""
    if family == "C_flex":
        w = FLEX_WORDS[[k for k in FLEX_WORDS if k in X][0]]
        opts = tuple(o.replace("{MORE}", w[0]).replace("{LESS}", w[1]) for o in opts)
    opts = [o.format(X=X, Y=Y) for o in opts]
    text = q.format(X=X, Y=Y)
    if family in TEMPORAL:
        text = TEMPORAL_PREFIX["heldout" if tmpl == "h" else "train"] + " " + text
    lines = [f"{LETTERS[k]}. {opts[c]}" for k, c in enumerate(order)]
    return text + "\n" + "\n".join(lines) + "\n" + INSTRUCTION, LETTERS[:len(order)]


def n_classes(family):
    return len(T[family][0][1])


def choose(labels, rng, family):
    """Class-balanced choice: uniform over the classes present (non-ambiguous), then a subject with that class."""
    sub = {s: c for s, c in labels[family].items() if c != AMBIG}
    if not sub:
        return None
    classes = sorted(set(sub.values()))
    c = classes[rng.integers(len(classes))]
    cands = sorted([s for s, v in sub.items() if v == c], key=str)
    return cands[rng.integers(len(cands))], c
