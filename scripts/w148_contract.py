"""W148 whole-body capability contract: joint vocabulary, hierarchy, all-pair relations, anatomical orientation and
temporal labels, counterfactual transforms, consistency measures, prompts and strict parsers.

Pure numpy.  No model, dataset or file access.  Every reference label is derived here from explicit geometry with a
prospectively declared tolerance; a relation inside its tolerance band is UNDETERMINED (None) and never scored as ordered.

Coordinate conventions (identical to COORDINATE_CONVENTIONS / W93 canonical camera frame):
  canonical camera frame: X = image right, Y = depth away from the camera, Z = up (camera up, or gravity-levelled when
  stated); metres; root-relative where stated.  OpenCV camera (x right, y down, z forward) maps by CV_TO_CANON.
  body frame columns (torso_frames and native SMPL alike): x = the person's anatomical RIGHT, y = forward (chest normal),
  z = up along the trunk.  "left"/"right" joint names are ANATOMICAL (the person's own side).
  prompt / model-output 3D convention ("view axes"): x = image right, y = up, z = TOWARD the camera, centimetres (model
  output) or millimetres (supplied geometry), root (pelvis) at the origin.  view = (X, Z, -Y).
"""

from __future__ import annotations

import itertools
import json
import math
import re

import numpy as np

# ------------------------------------------------------------------ vocabulary and hierarchy --------------------------
NAMES = ["pelvis", "l_hip", "l_knee", "l_ankle", "r_hip", "r_knee", "r_ankle", "spine", "thorax", "neck", "head",
         "l_shoulder", "l_elbow", "l_wrist", "r_shoulder", "r_elbow", "r_wrist"]          # W93 / H36M-17 order
IDX = {n: i for i, n in enumerate(NAMES)}
PARENT = {1: 0, 2: 1, 3: 2, 4: 0, 5: 4, 6: 5, 7: 0, 8: 7, 9: 8, 10: 9, 11: 8, 12: 11, 13: 12, 14: 8, 15: 14, 16: 15}
LEFT = frozenset({1, 2, 3, 11, 12, 13})
RIGHT = frozenset({4, 5, 6, 14, 15, 16})
SWAP = [0, 4, 5, 6, 1, 2, 3, 7, 8, 9, 10, 14, 15, 16, 11, 12, 13]
UPPER = frozenset({8, 9, 10, 11, 12, 13, 14, 15, 16})
LOWER = frozenset({1, 2, 3, 4, 5, 6})
REGION = {0: "pelvis_trunk", 7: "pelvis_trunk", 8: "pelvis_trunk", 9: "head_neck", 10: "head_neck",
          1: "left_lower", 2: "left_lower", 3: "left_lower", 4: "right_lower", 5: "right_lower", 6: "right_lower",
          11: "left_upper", 12: "left_upper", 13: "left_upper", 14: "right_upper", 15: "right_upper", 16: "right_upper"}
REGIONS = ("head_neck", "pelvis_trunk", "left_upper", "right_upper", "left_lower", "right_lower")
# reference source of each canonical joint
SMPL24 = {"pelvis": 0, "l_hip": 1, "l_knee": 4, "l_ankle": 7, "r_hip": 2, "r_knee": 5, "r_ankle": 8, "spine": 3,
          "thorax": 9, "neck": 12, "head": 15, "l_shoulder": 16, "l_elbow": 18, "l_wrist": 20, "r_shoulder": 17,
          "r_elbow": 19, "r_wrist": 21}
# MPI-INF-3DHP 'relevant' order: head_top, neck, r_sho, r_elb, r_wri, l_sho, l_elb, l_wri, r_hip, r_kne, r_ank, l_hip,
# l_kne, l_ank, pelvis, spine, head.  thorax has no 3DHP equivalent (explicitly unavailable); 3DHP 'spine' is a
# mid-spine point, not SMPL spine1 (definition differs; flagged).
HDHP17 = {"pelvis": 14, "l_hip": 11, "l_knee": 12, "l_ankle": 13, "r_hip": 8, "r_knee": 9, "r_ankle": 10, "spine": 15,
          "thorax": None, "neck": 1, "head": 16, "l_shoulder": 5, "l_elbow": 6, "l_wrist": 7, "r_shoulder": 2,
          "r_elbow": 3, "r_wrist": 4}
DEFINITION_FLAGS = {"3dhp": {"spine": "3DHP mid-spine point vs SMPL spine1", "thorax": "unavailable in 3DHP",
                             "neck": "3DHP neck vs SMPL neck joint (both base of neck; regressors differ)",
                             "head": "3DHP head vs SMPL head joint"},
                    "3dpw": {"all": "SMPL joints of the fitted reference (fitting uncertainty, no marker GT)"}}
JOINT_TEXT = {"pelvis": "pelvis centre (between the hips)", "spine": "lower spine (just above the pelvis)",
              "thorax": "upper chest / upper spine (between the shoulder blades)", "neck": "base of the neck",
              "head": "centre of the head", "l_hip": "left hip joint", "r_hip": "right hip joint",
              "l_knee": "left knee", "r_knee": "right knee", "l_ankle": "left ankle", "r_ankle": "right ankle",
              "l_shoulder": "left shoulder joint", "r_shoulder": "right shoulder joint", "l_elbow": "left elbow",
              "r_elbow": "right elbow", "l_wrist": "left wrist", "r_wrist": "right wrist"}

PAIRS = [(i, j) for i in range(17) for j in range(i + 1, 17)]          # 136 unordered pairs


def pair_category(i, j):
    """One primary category per unordered pair (priority adjacent > symmetric > cross_body > upper_lower > other)."""
    if PARENT.get(i) == j or PARENT.get(j) == i:
        return "adjacent"
    if SWAP[i] == j:
        return "symmetric"
    if (i in LEFT and j in RIGHT) or (i in RIGHT and j in LEFT):
        return "cross_body"
    if (i in UPPER and j in LOWER) or (i in LOWER and j in UPPER):
        return "upper_lower"
    return "other_nonadjacent"


CATEGORIES = ("adjacent", "symmetric", "cross_body", "upper_lower", "other_nonadjacent")
UNDET = None

# ------------------------------------------------------------------ tolerances (declared before any outcome) ---------
TOL = {
    "image_rel": 0.03,          # image-plane order undetermined if |du| or |dv| < 0.03 x reference 2D body extent
    "depth_m": 0.06,            # camera-depth order undetermined if |dY| < 60 mm (3DPW fitting error ~26 mm, x2.3)
    "view3d_m": 0.05,           # order on supplied 3D coordinates (Condition D labels): |d| < 50 mm undetermined
    "facing_margin_deg": 7.5,   # 8 facing sectors of 45 deg; within 7.5 deg of a boundary undetermined
    "facing_min_horizontal": 0.5,
    "lean_upright_deg": 15.0, "lean_bent_deg": 30.0, "lean_dominance": 1.5,
    "twist_none_deg": 8.0, "twist_turned_deg": 20.0,
    "flex_straight_deg": 20.0, "flex_bent_deg": 45.0,
    "front_m": 0.10,
    "disp_move_m": 0.10, "disp_still_m": 0.04,
    "path_still_m": 0.08, "path_outback_m": 0.20, "outback_ratio": 0.35, "directed_m": 0.15, "directed_ratio": 0.7,
    "turn_deg": 25.0, "turn_none_deg": 8.0, "turn_camera_disagree_deg": 15.0,
    "pck": (0.05, 0.10, 0.20),  # x reference 2D body extent
    "lr_swap_margin": 0.05, "lr_swap_min_sep": 0.10,
}


def unit(v, eps=1e-12):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > eps else np.zeros_like(v)


def angle_deg(a, b):
    a, b = unit(a), unit(b)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b))))))


def wrap180(d):
    return (d + 180.0) % 360.0 - 180.0


# ------------------------------------------------------------------ pair relations ------------------------------------
INV = {"L": "R", "R": "L", "U": "D", "D": "U", "N": "F", "F": "N"}


def _order(d, tol, neg, pos):
    if not np.isfinite(d) or abs(d) < tol:
        return UNDET
    return neg if d < 0 else pos


def image_extent(uv, valid):
    p = np.asarray(uv, float)[np.asarray(valid, bool)]
    if len(p) < 2:
        return float("nan")
    return float(max(np.ptp(p[:, 0]), np.ptp(p[:, 1])))


def pair_relation(uv, depth, valid, a, b, extent, depth_tol=None):
    """Reference relation of joint a RELATIVE TO joint b.
    H: 'L' a is left of b in the image / 'R';  V: 'U' a is above b / 'D';  Z: 'N' a is nearer the camera / 'F'."""
    if not (valid[a] and valid[b]):
        return {"H": UNDET, "V": UNDET, "Z": UNDET}
    t2 = TOL["image_rel"] * extent
    tz = TOL["depth_m"] if depth_tol is None else depth_tol
    out = {"H": _order(uv[a][0] - uv[b][0], t2, "L", "R"), "V": _order(uv[a][1] - uv[b][1], t2, "U", "D")}
    out["Z"] = UNDET if depth is None else _order(depth[a] - depth[b], tz, "N", "F")
    return out


def view_relation(v3, valid, a, b, tol=None):
    """Relation on supplied 3D view-axis coordinates (x right, y up, z toward camera): Condition-D labels."""
    t = TOL["view3d_m"] if tol is None else tol
    if not (valid[a] and valid[b]):
        return {"H": UNDET, "V": UNDET, "Z": UNDET}
    d = np.asarray(v3[a], float) - np.asarray(v3[b], float)
    return {"H": _order(d[0], t, "L", "R"), "V": _order(-d[1], t, "U", "D"), "Z": _order(-d[2], t, "N", "F")}


def invert(rel):
    return {k: (INV[v] if v in INV else v) for k, v in rel.items()}


def mirror_rel_map(rel):
    """Reference pair relations of the horizontally reflected image: the reflected person's joint k sits where the
    original SWAP[k] was, so relation(a, b) = horizontal-flip(relation(SWAP[a], SWAP[b])); vertical and depth unchanged."""
    out = {}
    for a, b in PAIRS:
        sa, sb = SWAP[a], SWAP[b]
        r = rel[f"{min(sa, sb)}-{max(sa, sb)}"]
        if r == "UNAVAILABLE":
            out[f"{a}-{b}"] = r
            continue
        r = r if sa < sb else invert(r)
        out[f"{a}-{b}"] = {"H": {"L": "R", "R": "L"}.get(r["H"], r["H"]), "V": r["V"], "Z": r["Z"]}
    return out


def canon_to_view(j):
    j = np.asarray(j, float)
    return np.stack([j[..., 0], j[..., 2], -j[..., 1]], axis=-1)


def view_to_canon(v):
    v = np.asarray(v, float)
    return np.stack([v[..., 0], -v[..., 2], v[..., 1]], axis=-1)


# ------------------------------------------------------------------ anatomical orientation ----------------------------
FACING = ("toward", "toward_right", "right", "away_right", "away", "away_left", "left", "toward_left")


def facing_angle(R, up):
    """Camera-relative horizontal facing (deg) of a body frame's forward axis: 0 = toward the camera, +90 = the front
    points to image right, +-180 = away.  None if the forward axis is too close to vertical."""
    up = unit(up)
    f = np.asarray(R, float)[:, 1]
    h = f - np.dot(f, up) * up
    if np.linalg.norm(h) < TOL["facing_min_horizontal"]:
        return None
    # camera-horizontal basis orthogonal to up: right ~ +X, away ~ +Y
    x = unit(np.array([1.0, 0, 0]) - up[0] * up)
    y = np.cross(up, x)
    return math.degrees(math.atan2(float(np.dot(h, x)), -float(np.dot(h, y))))


def facing_sector(theta):
    if theta is None:
        return UNDET
    t = wrap180(theta)
    k = int(math.floor(((t + 22.5) % 360.0) / 45.0))
    centre = k * 45.0
    if abs(wrap180(t - centre)) > 22.5 - TOL["facing_margin_deg"]:
        return UNDET
    return FACING[k]


def mirror_facing(label):
    m = {"toward": "toward", "away": "away", "right": "left", "left": "right", "toward_right": "toward_left",
         "toward_left": "toward_right", "away_right": "away_left", "away_left": "away_right"}
    return m.get(label, label)


def lean_label(j, Rp, up):
    """Trunk inclination (joint trunk axis pelvis->thorax vs gravity up) and its direction in the person's frame."""
    if up is None or Rp is None:
        return UNDET
    t = unit(np.asarray(j[8], float) - np.asarray(j[0], float))
    inc = angle_deg(t, up)
    if inc < TOL["lean_upright_deg"]:
        return "upright"
    if inc < TOL["lean_bent_deg"]:
        return UNDET
    h = t - np.dot(t, unit(up)) * unit(up)
    fwd, side = float(np.dot(h, Rp[:, 1])), float(np.dot(h, Rp[:, 0]))
    if abs(fwd) >= TOL["lean_dominance"] * abs(side):
        return "forward" if fwd > 0 else "backward"
    if abs(side) >= TOL["lean_dominance"] * abs(fwd):
        return "right" if side > 0 else "left"
    return UNDET


def twist_degrees(Rp, Rt):
    """Signed rotation of the chest relative to the hips about the pelvis up axis; + = chest turned to the person's LEFT."""
    if Rp is None or Rt is None:
        return None
    f = np.asarray(Rp, float).T @ np.asarray(Rt, float)[:, 1]
    return math.degrees(math.atan2(-f[0], f[1]))


def twist_label(deg):
    if deg is None:
        return UNDET
    if abs(deg) < TOL["twist_none_deg"]:
        return "none"
    if abs(deg) < TOL["twist_turned_deg"]:
        return UNDET
    return "left" if deg > 0 else "right"


def flexion_deg(j, a, b, c):
    return angle_deg(np.asarray(j[b]) - np.asarray(j[a]), np.asarray(j[c]) - np.asarray(j[b]))


def flex_label(deg):
    if deg is None or not np.isfinite(deg):
        return UNDET
    if deg <= TOL["flex_straight_deg"]:
        return "straight"
    if deg >= TOL["flex_bent_deg"]:
        return "bent"
    return UNDET


FRONT_JOINTS = ("l_wrist", "r_wrist", "l_ankle", "r_ankle")
LIMB_FLEX = {"l_elbow": (11, 12, 13), "r_elbow": (14, 15, 16), "l_knee": (1, 2, 3), "r_knee": (4, 5, 6)}


def front_label(j, Rp, name):
    if Rp is None:
        return UNDET
    d = float(np.dot(np.asarray(j[IDX[name]]) - np.asarray(j[0]), np.asarray(Rp)[:, 1]))
    if abs(d) < TOL["front_m"]:
        return UNDET
    return "front" if d > 0 else "back"


ORI_FIELDS = ("hips_facing", "chest_facing", "lean", "twist", "l_elbow", "r_elbow", "l_knee", "r_knee",
              "l_wrist_front", "r_wrist_front", "l_ankle_front", "r_ankle_front")
ORI_OPTIONS = {"hips_facing": FACING, "chest_facing": FACING,
               "lean": ("upright", "forward", "backward", "left", "right"), "twist": ("none", "left", "right"),
               **{k: ("bent", "straight") for k in LIMB_FLEX}, **{f"{k}_front": ("front", "back") for k in FRONT_JOINTS}}


def orientation_labels(j, Rp, Rt, up):
    """Reference anatomical labels.  ``Rp``/``Rt`` are the frames used for orientation (native SMPL where available,
    otherwise joint-derived); ``up`` is gravity up in the same camera frame (None = unavailable)."""
    lab = {"hips_facing": facing_sector(facing_angle(Rp, up)) if (Rp is not None and up is not None) else UNDET,
           "chest_facing": facing_sector(facing_angle(Rt, up)) if (Rt is not None and up is not None) else UNDET,
           "lean": lean_label(j, Rp, up), "twist": twist_label(twist_degrees(Rp, Rt))}
    for k, (a, b, c) in LIMB_FLEX.items():
        lab[k] = flex_label(flexion_deg(j, a, b, c))
    for k in FRONT_JOINTS:
        lab[f"{k}_front"] = front_label(j, Rp, k)
    return lab


def mirror_orientation(lab):
    out = dict(lab)
    out["hips_facing"], out["chest_facing"] = mirror_facing(lab.get("hips_facing")), mirror_facing(lab.get("chest_facing"))
    flip = {"left": "right", "right": "left"}
    out["lean"] = flip.get(lab.get("lean"), lab.get("lean"))
    out["twist"] = flip.get(lab.get("twist"), lab.get("twist"))
    for a, b in (("l_elbow", "r_elbow"), ("l_knee", "r_knee"), ("l_wrist_front", "r_wrist_front"),
                 ("l_ankle_front", "r_ankle_front")):
        out[a], out[b] = lab.get(b), lab.get(a)
    return out


# ------------------------------------------------------------------ temporal labels -----------------------------------
TEMP_JOINTS = ("pelvis", "head", "l_wrist", "r_wrist", "l_ankle", "r_ankle")


def _disp(d, move, still, neg, pos):
    if abs(d) >= move:
        return pos if d > 0 else neg
    if abs(d) < still:
        return "0"
    return UNDET


def temporal_labels(seq_canon, pelvis_yaw_world, pelvis_yaw_camera):
    """``seq_canon``: (T,17,3) camera-frame canonical joints (NOT root-relative) at the frames SHOWN to the model, in
    the order shown.  Yaws (deg, unwrapped, + = turning to the person's left seen from above) at the same frames."""
    s = np.asarray(seq_canon, float)
    lab = {}
    for name in TEMP_JOINTS:
        k = IDX[name]
        d = s[-1, k] - s[0, k]
        lab[name] = {"h": _disp(d[0], TOL["disp_move_m"], TOL["disp_still_m"], "L", "R"),
                     "v": _disp(d[2], TOL["disp_move_m"], TOL["disp_still_m"], "D", "U"),
                     "z": _disp(-d[1], TOL["disp_move_m"], TOL["disp_still_m"], "A", "T")}
    for name in ("l_wrist", "r_wrist"):   # root-relative path pattern
        k = IDX[name]
        r = s[:, k] - s[:, 0]
        path = float(np.linalg.norm(np.diff(r, axis=0), axis=1).sum())
        net = float(np.linalg.norm(r[-1] - r[0]))
        if path < TOL["path_still_m"]:
            pat = "still"
        elif path >= TOL["path_outback_m"] and net <= TOL["outback_ratio"] * path:
            pat = "out_back"
        elif net >= TOL["directed_m"] and net >= TOL["directed_ratio"] * path:
            pat = "directed"
        else:
            pat = UNDET
        lab[f"{name}_pattern"] = pat
    dw = float(pelvis_yaw_world[-1] - pelvis_yaw_world[0])
    dc = float(pelvis_yaw_camera[-1] - pelvis_yaw_camera[0])
    if abs(dw - dc) > TOL["turn_camera_disagree_deg"]:
        turn = UNDET
    elif abs(dw) >= TOL["turn_deg"]:
        turn = "left" if dw > 0 else "right"
    elif abs(dw) < TOL["turn_none_deg"]:
        turn = "none"
    else:
        turn = UNDET
    lab["turn"] = turn
    return lab


def flat_temporal(lab):
    out = {}
    for k, v in lab.items():
        if isinstance(v, dict):
            for a, b in v.items():
                out[f"{k}.{a}"] = b
        else:
            out[k] = v
    return out


def reverse_temporal(lab):
    inv = {"L": "R", "R": "L", "U": "D", "D": "U", "A": "T", "T": "A", "left": "right", "right": "left"}
    out = {}
    for k, v in lab.items():
        if isinstance(v, dict):
            out[k] = {a: inv.get(b, b) for a, b in v.items()}
        elif k == "turn":
            out[k] = inv.get(v, v)
        else:
            out[k] = v                       # path pattern is time-symmetric
    return out


def static_temporal():
    lab = {n: {"h": "0", "v": "0", "z": "0"} for n in TEMP_JOINTS}
    lab.update({"l_wrist_pattern": "still", "r_wrist_pattern": "still", "turn": "none"})
    return lab


def mirror_temporal(lab):
    out = {}
    for name in TEMP_JOINTS:
        src = lab[NAMES[SWAP[IDX[name]]]]
        out[name] = {"h": {"L": "R", "R": "L"}.get(src["h"], src["h"]), "v": src["v"], "z": src["z"]}
    out["l_wrist_pattern"], out["r_wrist_pattern"] = lab["r_wrist_pattern"], lab["l_wrist_pattern"]
    out["turn"] = {"left": "right", "right": "left"}.get(lab["turn"], lab["turn"])
    return out


# ------------------------------------------------------------------ pair query design --------------------------------
def query_plan(n_targets, seed, available=None):
    """Per target: a 4-joint clique (6 pairs, cycle-closure check), 6 pairs from a global seeded cycle over all 136
    pairs (all-pair coverage), and 1 reversed duplicate of a clique pair (antisymmetry check).  13 ordered queries,
    shuffled.  ``available``: per-target set of usable joint indices (e.g. 3DHP without thorax)."""
    rng = np.random.default_rng(seed)
    cycle = [PAIRS[i] for i in rng.permutation(len(PAIRS))]
    pos = 0
    pools = [(0, 7, 8, 9, 10), (11, 12, 13), (14, 15, 16), (1, 2, 3), (4, 5, 6)]
    plans = []
    for t in range(n_targets):
        ok = set(range(17)) if available is None else set(available[t])
        groups = [p for p in pools]
        rng.shuffle(groups)
        clique = []
        for g in groups[:4]:
            cand = [j for j in g if j in ok]
            if cand:
                clique.append(int(rng.choice(cand)))
        clique = sorted(clique)
        cq = [(a, b) for a, b in itertools.combinations(clique, 2)]
        extra = []
        guard = 0
        while len(extra) < 6 and guard < 400:
            p = cycle[pos % len(cycle)]
            pos += 1
            guard += 1
            if p[0] in ok and p[1] in ok and p not in cq and p not in extra:
                extra.append(p)
        ordered = [(a, b) if rng.integers(2) else (b, a) for a, b in cq + extra]
        dup = ordered[int(rng.integers(len(cq)))] if cq else None
        qs = [{"a": a, "b": b, "role": "clique" if (min(a, b), max(a, b)) in cq else "cycle"} for a, b in ordered]
        if dup:
            qs.append({"a": dup[1], "b": dup[0], "role": "antisymmetry"})
        order = rng.permutation(len(qs))
        plans.append({"clique": clique, "queries": [qs[i] for i in order]})
    return plans


# ------------------------------------------------------------------ consistency --------------------------------------
AXIS_LETTERS = {"H": ("L", "R"), "V": ("U", "D"), "Z": ("N", "F")}


def ordered_edges(answers, axis):
    """answers: list of (a, b, letters dict).  Edge (x, y) means x precedes y (x left of / above / nearer than y)."""
    first = AXIS_LETTERS[axis][0]
    second = AXIS_LETTERS[axis][1]
    edges = {}
    for a, b, rel in answers:
        v = rel.get(axis)
        if v == first:
            edges[(a, b)] = True
        elif v == second:
            edges[(b, a)] = True
    return edges


def cyclic_triangles(nodes, edges):
    """(evaluable triangles, cyclic triangles) among ``nodes`` given directed precedence edges."""
    ev = cyc = 0
    for x, y, z in itertools.combinations(nodes, 3):
        def d(p, q):
            if (p, q) in edges and (q, p) in edges:
                return None
            return 1 if (p, q) in edges else (-1 if (q, p) in edges else 0)
        e = [d(x, y), d(y, z), d(z, x)]
        if any(v is None or v == 0 for v in e):
            continue
        ev += 1
        if e[0] == e[1] == e[2]:
            cyc += 1
    return ev, cyc


def scale_fit(pred, ref):
    """Scale-only least squares (no rotation, no translation beyond the shared root)."""
    p, r = np.asarray(pred, float), np.asarray(ref, float)
    den = float((p * p).sum())
    return float((p * r).sum() / den) if den > 0 else 1.0


def bone_lengths(j):
    j = np.asarray(j, float)
    return {c: float(np.linalg.norm(j[c] - j[p])) for c, p in PARENT.items()}


SYM_BONES = [(2, 5), (3, 6), (12, 15), (13, 16), (11, 14), (1, 4)]   # child joint pairs of symmetric bones


def symmetry_error(j):
    L = bone_lengths(j)
    out = []
    for a, b in SYM_BONES:
        m = 0.5 * (L[a] + L[b])
        if m > 0:
            out.append(abs(L[a] - L[b]) / m)
    return float(np.mean(out)) if out else float("nan")


# ------------------------------------------------------------------ prompts ------------------------------------------
_JOINT_LIST = ", ".join(f"{n} ({JOINT_TEXT[n]})" for n in NAMES)
_SIDE = ("'l_' and 'r_' mean the person's OWN anatomical left and right side (not the image side): a person facing the "
         "camera has their left side on the image right.")
_TARGET = "The target person is the person in the centre of the image."
_VIEW3D = ("3D axes are relative to the camera view, with the pelvis at the origin: x points to image right, y points "
           "up, z points TOWARD the camera (positive z = closer to the camera than the pelvis).")


def prompt_sk2d():
    return (f"{_TARGET} {_SIDE}\nLocate these 17 body joints of the target person in the image: {_JOINT_LIST}.\n"
            "Coordinates are integers 0-1000 relative to the image width (x, left to right) and height (y, top to "
            "bottom). Set v to 1 if the joint is directly visible, 0 if it is hidden or outside the image (still give "
            "your best estimate).\nAnswer with JSON only: {\"pelvis\": [x, y, v], \"l_hip\": [x, y, v], ...} with all "
            "17 keys.")


def prompt_sk3d(context=""):
    return (f"{context}{_TARGET} {_SIDE}\nEstimate the 3D position of each of these 17 joints of the target person, in "
            f"centimetres: {_JOINT_LIST}.\n{_VIEW3D}\nAnswer with JSON only: {{\"pelvis\": [0, 0, 0], \"l_hip\": [x, y, "
            "z], ...}} with all 17 keys and integer centimetres.")


def prompt_rel(queries, context=""):
    lines = "\n".join(f"{k + 1}. A = {NAMES[q['a']]}, B = {NAMES[q['b']]}" for k, q in enumerate(queries))
    return (f"{context}{_TARGET} {_SIDE}\nFor each numbered joint pair, compare joint A with joint B of the target "
            "person and answer with three letters:\n"
            "1st letter (image horizontal): L if A appears left of B in the image, R if right of B, ? if they are at about "
            "the same horizontal position or you cannot tell.\n"
            "2nd letter (image vertical): U if A appears higher than B in the image, D if lower, ? if about the same or "
            "you cannot tell.\n"
            "3rd letter (depth): N if A is nearer to the camera than B, F if farther, ? if about the same distance or you "
            "cannot tell.\n"
            f"Pairs:\n{lines}\nAnswer with JSON only, e.g. {{\"1\": \"LUN\", \"2\": \"R?F\", ...}} with one entry per "
            "pair.")


def prompt_ori(context=""):
    f = " / ".join(FACING)
    return (f"{context}{_TARGET} {_SIDE}\nDescribe the target person's body orientation and articulation. Answer with "
            "JSON only, using exactly these keys and one option each (use \"?\" if you cannot tell):\n"
            f"\"hips_facing\": direction the front of the HIPS points, relative to the camera: {f} (toward = facing the "
            "camera; right/left = the front points to the image right/left side; away = back to the camera)\n"
            f"\"chest_facing\": same options for the CHEST\n"
            "\"lean\": trunk relative to vertical: upright / forward / backward / left / right (left/right = the person's "
            "own side)\n"
            "\"twist\": chest rotated relative to the hips: none / left / right (toward the person's own left or right)\n"
            "\"l_elbow\", \"r_elbow\", \"l_knee\", \"r_knee\": bent / straight\n"
            "\"l_wrist_front\", \"r_wrist_front\", \"l_ankle_front\", \"r_ankle_front\": front / back (is the joint in "
            "front of or behind the person's own body, measured along the direction the hips face)")


def prompt_temp(n_frames, step_s, context=""):
    js = ", ".join(TEMP_JOINTS)
    return (f"{context}The images are {n_frames} frames of one video in time order (frame 1 first), {step_s:.1f} s apart. "
            f"{_TARGET} {_SIDE}\nDescribe how the target person moved from the FIRST to the LAST frame.\n"
            f"For each of {js}: three characters — horizontal: L (moved toward image left) / R (image right) / 0 (no clear "
            "movement); vertical: U (up) / D (down) / 0; depth: T (toward the camera) / A (away) / 0. Use ? for any "
            "character you cannot tell.\n"
            "\"l_wrist_pattern\", \"r_wrist_pattern\" (hand motion relative to the pelvis): still / directed (moved "
            "mainly in one direction) / out_back (moved away and came back) / ?\n"
            "\"turn\": did the whole body turn: left / right (toward the person's own left or right, seen from above) / "
            "none / ?\n"
            "Answer with JSON only, e.g. {\"pelvis\": \"R0T\", \"head\": \"R0T\", \"l_wrist\": \"LU0\", \"r_wrist\": "
            "\"000\", \"l_ankle\": \"R00\", \"r_ankle\": \"R00\", \"l_wrist_pattern\": \"directed\", "
            "\"r_wrist_pattern\": \"still\", \"turn\": \"none\"}")


def numeric2d_block(uv1000, available):
    """Oracle 2D (Condition C): identified reference 2D joints in the image's 0-1000 coordinates."""
    rows = [f"{n}: [{int(round(uv1000[i][0]))}, {int(round(uv1000[i][1]))}]" for i, n in enumerate(NAMES) if available[i]]
    return ("Accurate 2D image positions of the target person's joints (x, y in 0-1000 of the image width/height):\n"
            + "\n".join(rows) + "\n")


def numeric3d_block(view_mm, available, rotations=None):
    """Oracle / supplied 3D geometry (Conditions D/E/F) in view axes, millimetres, pelvis at the origin."""
    rows = [f"{n}: [{int(round(view_mm[i][0]))}, {int(round(view_mm[i][1]))}, {int(round(view_mm[i][2]))}]"
            for i, n in enumerate(NAMES) if available[i]]
    text = ("3D joint positions of the target person in millimetres. " + _VIEW3D + " The camera is level (y is "
            "vertical).\n" + "\n".join(rows) + "\n")
    if rotations:
        text += ("Anatomical orientation (unit vectors in the same axes; 'forward' = direction the front points, 'up' = "
                 "along the trunk toward the head):\n" + "\n".join(
                     f"{k}: forward [{v['forward'][0]:.2f}, {v['forward'][1]:.2f}, {v['forward'][2]:.2f}], up "
                     f"[{v['up'][0]:.2f}, {v['up'][1]:.2f}, {v['up'][2]:.2f}]" for k, v in rotations.items()) + "\n")
    return text


def prompt_match(block):
    return (f"{_TARGET} {_SIDE}\n{block}Does this 3D skeleton correctly describe the pose of the target person in the "
            "image, including which side is left/right and which way the body faces?\nAnswer with JSON only: "
            "{\"match\": \"yes\" | \"no\" | \"?\", \"problem\": \"none\" | \"left_right_swapped\" | "
            "\"front_back_reversed\" | \"different_pose\" | \"?\"}")


REGION_OPTIONS = ("none", "left_arm", "right_arm", "left_leg", "right_leg", "torso", "?")


def prompt_region(block):
    return (f"{_TARGET} {_SIDE}\n{block}This 3D skeleton is a reconstruction of the target person. Which body region of "
            "the skeleton disagrees most clearly with the image? Answer with JSON only: {\"region\": one of "
            + " / ".join(f'\"{r}\"' for r in REGION_OPTIONS) + "}")


# ------------------------------------------------------------------ strict parsers ------------------------------------
INVALID = "INVALID"


def _json_obj(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    s = m.group(0)
    try:
        o = json.loads(s)
    except Exception:
        try:                                           # tolerate a trailing chatter after the first balanced object
            depth = 0
            for k, ch in enumerate(s):
                depth += ch == "{"
                depth -= ch == "}"
                if depth == 0:
                    o = json.loads(s[:k + 1])
                    break
            else:
                return None
        except Exception:
            return None
    return o if isinstance(o, dict) else None


def _num_list(v, n):
    if not isinstance(v, (list, tuple)) or len(v) != n:
        return None
    try:
        out = [float(x) for x in v]
    except Exception:
        return None
    return out if all(math.isfinite(x) for x in out) else None


def parse_skeleton(text, dims):
    """dims=3 for SK2D ([x, y, v]) and SK3D ([x, y, z]).  Returns {status, joints: {name: list|None}}; never repaired."""
    o = _json_obj(text)
    if o is None:
        return {"status": INVALID, "joints": {n: None for n in NAMES}}
    j = {n: _num_list(o.get(n), dims) for n in NAMES}
    k = sum(v is not None for v in j.values())
    return {"status": "VALID" if k == 17 else ("PARTIAL" if k else INVALID), "joints": j}


def parse_rel(text, n):
    o = _json_obj(text)
    out = []
    for k in range(n):
        v = o.get(str(k + 1)) if o else None
        if isinstance(v, str) and len(v.strip()) == 3:
            s = v.strip().upper()
            h, vv, z = s[0], s[1], s[2]
            out.append({"H": h if h in "LR?" else INVALID, "V": vv if vv in "UD?" else INVALID,
                        "Z": z if z in "NF?" else INVALID})
        else:
            out.append({"H": INVALID, "V": INVALID, "Z": INVALID})
    status = "VALID" if all(INVALID not in r.values() for r in out) else ("PARTIAL" if any(
        INVALID not in r.values() for r in out) else INVALID)
    return {"status": status, "answers": out}


def parse_ori(text):
    o = _json_obj(text)
    out = {}
    for k in ORI_FIELDS:
        v = o.get(k) if o else None
        v = v.strip().lower() if isinstance(v, str) else None
        out[k] = v if (v in ORI_OPTIONS[k] or v == "?") else INVALID
    k = sum(v != INVALID for v in out.values())
    return {"status": "VALID" if k == len(ORI_FIELDS) else ("PARTIAL" if k else INVALID), "fields": out}


def parse_temp(text):
    o = _json_obj(text)
    out = {}
    for name in TEMP_JOINTS:
        v = o.get(name) if o else None
        s = v.strip().upper() if isinstance(v, str) else ""
        if len(s) == 3:
            out[f"{name}.h"] = s[0] if s[0] in "LR0?" else INVALID
            out[f"{name}.v"] = s[1] if s[1] in "UD0?" else INVALID
            out[f"{name}.z"] = s[2] if s[2] in "TA0?" else INVALID
        else:
            out[f"{name}.h"] = out[f"{name}.v"] = out[f"{name}.z"] = INVALID
    for k, opts in (("l_wrist_pattern", ("still", "directed", "out_back")), ("r_wrist_pattern", ("still", "directed", "out_back")),
                    ("turn", ("left", "right", "none"))):
        v = o.get(k) if o else None
        v = v.strip().lower() if isinstance(v, str) else None
        out[k] = v if (v in opts or v == "?") else INVALID
    k = sum(v != INVALID for v in out.values())
    return {"status": "VALID" if k == len(out) else ("PARTIAL" if k else INVALID), "fields": out}


def parse_choice(text, key, options):
    o = _json_obj(text)
    v = o.get(key) if o else None
    v = v.strip().lower() if isinstance(v, str) else None
    return v if v in options else INVALID


def parse_match(text):
    return {"match": parse_choice(text, "match", ("yes", "no", "?")),
            "problem": parse_choice(text, "problem", ("none", "left_right_swapped", "front_back_reversed", "different_pose", "?"))}


# ------------------------------------------------------------------ scoring primitives ----------------------------------
def score_letter(pred, ref):
    """'correct' / 'wrong' / 'abstain' (? or =) / 'invalid' / None (reference undetermined -> not scored as ordered)."""
    if ref is None:
        return None
    if pred == INVALID or pred is None:
        return "invalid"
    if pred in ("?", "0") and ref not in ("0",):
        return "abstain"
    return "correct" if pred == ref else "wrong"


def balanced_accuracy(pairs):
    """pairs: list of (ref, outcome) with outcome in correct/wrong/abstain/invalid; mean per-reference-class recall."""
    by = {}
    for r, o in pairs:
        if r is None or o is None:
            continue
        by.setdefault(r, []).append(o == "correct")
    if not by:
        return None
    return float(np.mean([np.mean(v) for v in by.values()]))
