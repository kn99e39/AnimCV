"""W162 shared definitions: paths, the benchmark label function (3D joints -> answers), statistics.

The label function is the only source of spatial / temporal labels of MFB-162.  It reads camera-frame SMPL-24 joints, so
ground truth, WHAM, W161 output and W162 decoders are read by the same code as the reference for VLM answers.

    strict label  : None inside a margin around every class boundary (items are built from GT with this one)
    forced answer : always a class (estimates are scored with this one)

Coordinates: OpenCV camera frame (x right, y down, z forward), metres, 30 fps.  `up` is the world vertical in that frame.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w161_common as C  # noqa: E402
import w161_geom as G  # noqa: E402

W1 = C.W
W2 = Path(os.environ.get("W162_ROOT", "/ssd/nd/animcv-w162"))        # another root is used by smoke tests only
FPS = 30
CLIP = 90                                                   # 3.0 s
J = C.J
WRIST, HAND, ELBOW, SHOULDER = {"L": 20, "R": 21}, {"L": 22, "R": 23}, {"L": 18, "R": 19}, {"L": 16, "R": 17}
HIP, KNEE, ANKLE = {"L": 1, "R": 2}, {"L": 4, "R": 5}, {"L": 7, "R": 8}

# question id -> (category, options).  "own" = the person's own left / right.
QUESTIONS = {
    "C1_facing": ("C", ("toward the camera", "away from the camera", "toward the left side of the image", "toward the right side of the image")),
    "C2_higher_hand": ("C", ("the person's own left hand", "the person's own right hand")),
    "C3_closer_hand": ("C", ("the person's own left hand", "the person's own right hand")),
    "C4_hand_height": ("C", ("above the shoulder", "between the shoulder and the hip", "below the hip")),
    "C5_elbow": ("C", ("clearly bent", "nearly straight")),
    "C6_hand_place": ("C", ("at or next to the person's own head", "next to the person's other hand", "in front of the person's chest or belly",
                            "hanging beside the person's hip or thigh")),
    "C7_front_foot": ("C", ("the person's own left foot", "the person's own right foot")),
    "C8_legs": ("C", ("nearly straight", "strongly bent")),
    "D1_turn": ("D", ("it turns toward the person's own left", "it turns toward the person's own right", "it stays about the same")),
    "D2_hand_vertical": ("D", ("it moves up", "it moves down", "it stays at about the same height")),
    "D3_playback": ("D", ("played forward", "played backward")),
    "D4_move_state": ("D", ("the person starts moving from standing", "the person stops moving", "the person keeps walking or running", "the person stays in place")),
    "D5_more_active_hand": ("D", ("the person's own left hand", "the person's own right hand")),
    "D6_peak_time": ("D", ("in the first third of the video", "in the middle third of the video", "in the last third of the video")),
    "B1_activity": ("B", None),
    "B2_gait": ("B", ("standing still", "walking", "running")),
    "B3_person_contact": ("B", ("yes", "no")),
    "A1_identity": ("A", ("1", "2")),
    "E5_visibility": ("E", ("visible", "hidden or outside the image")),
    # diagnostic twins of C2, C3, C4, C5, C7 that name the limb by its side in the picture (amendment A4); never part of a declared score
    "X2_higher_hand": ("X", ("the hand further to the left in the image", "the hand further to the right in the image")),
    "X3_closer_hand": ("X", ("the hand further to the left in the image", "the hand further to the right in the image")),
    "X4_hand_height": ("X", ("above the shoulder", "between the shoulder and the hip", "below the hip")),
    "X5_elbow": ("X", ("clearly bent", "nearly straight")),
    "X7_front_foot": ("X", ("the foot further to the left in the image", "the foot further to the right in the image")),
}
GEOMETRY_Q = ("C1_facing", "C2_higher_hand", "C3_closer_hand", "C4_hand_height", "C5_elbow", "C6_hand_place", "C7_front_foot", "C8_legs",
              "D1_turn", "D2_hand_vertical", "D5_more_active_hand", "D6_peak_time")      # answerable from any 3D estimate
HAND_Q = ("C4_hand_height", "C5_elbow", "C6_hand_place", "D2_hand_vertical", "D6_peak_time", "E5_visibility")   # need a given hand


def unit(v, axis=-1):
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), 1e-9)


def fk_camera(R, Jrest, root):
    """R (T,24,3,3) with camera-frame root, rest joints (24,3), pelvis positions (T,3) -> joints (T,24,3), G (T,24,3,3)."""
    P, L = G.fk_local(R, Jrest)
    P = np.einsum("tab,tjb->tja", R[:, 0], P) + root[:, None]
    return P, np.einsum("tab,tjbc->tjac", R[:, 0], L)


def body_axes(X):
    """X (T,24,3) -> unit left, up, forward of the torso."""
    left = unit((X[:, 16] - X[:, 17]) + (X[:, 1] - X[:, 2]))
    upb = unit(X[:, 12] - X[:, 0])
    fwd = unit(np.cross(left, upb))
    return left, upb, fwd


def facing_angle(X, up):
    """Signed angle (deg) about `up` from the horizontal direction person -> camera to the horizontal body-forward direction.
    0 = toward the camera, +-180 = away, -90 = image left, +90 = image right; a turn to the person's own left increases it."""
    _, _, f = body_axes(X)
    c = -X[:, 0]
    fh = f - (f * up).sum(-1, keepdims=True) * up
    ch = c - (c * up).sum(-1, keepdims=True) * up
    return np.degrees(np.arctan2((np.cross(ch, fh) * up).sum(-1), (ch * fh).sum(-1)))


def angle_at(a, b, c):
    """Angle (deg) at b."""
    u, v = unit(a - b), unit(c - b)
    return np.degrees(np.arccos(np.clip((u * v).sum(-1), -1, 1)))


def smooth(x, n):
    """Centred moving average along time with edge replication (labels only, never applied to outputs)."""
    k = np.ones(n) / n
    p = np.concatenate([np.repeat(x[:1], n // 2, 0), x, np.repeat(x[-1:], n - 1 - n // 2, 0)])
    return np.apply_along_axis(lambda c: np.convolve(c, k, "valid"), 0, p)


def measures(X, G9, up, hand):
    """Continuous quantities behind the questions for one clip.  X (T,24,3), G9 (T,3,3) chest rotation, up (T,3)."""
    o = "R" if hand == "L" else "L"
    h = lambda j: (X[:, j] * up).sum(-1)                                       # noqa: E731  height
    lft, _, f = body_axes(X)
    fh = unit(f - (f * up).sum(-1, keepdims=True) * up)
    phi = facing_angle(X, up)
    phu = np.degrees(np.unwrap(np.radians(phi)))
    w = {s: np.einsum("tba,tb->ta", G9, X[:, WRIST[s]] - X[:, 9]) for s in "LR"}   # wrist in the chest frame
    path = {s: np.linalg.norm(np.diff(smooth(w[s], 5), axis=0), axis=-1).sum() for s in "LR"}
    rel = h(WRIST[hand]) - h(9)
    T = len(X)
    th = [rel[:T // 3].max(), rel[T // 3:2 * T // 3].max(), rel[2 * T // 3:].max()]
    hc = X[-1, HAND[hand]]
    axis_t = np.clip(((hc - X[-1, 0]) * (X[-1, 12] - X[-1, 0])).sum() / max(((X[-1, 12] - X[-1, 0]) ** 2).sum(), 1e-9), 0, 1)
    tors = X[-1, 0] + axis_t * (X[-1, 12] - X[-1, 0])
    side = X[-1, HIP[hand]]
    dh = hc - side
    m = {"phi_end": phi[-1], "dphi": phu[-1] - phu[0],
         "dh_hands": (h(WRIST["L"]) - h(WRIST["R"]))[-1], "dz_hands": X[-1, WRIST["L"], 2] - X[-1, WRIST["R"], 2],
         "h_sh": (h(WRIST[hand]) - h(SHOULDER[hand]))[-1], "h_hip": (h(WRIST[hand]) - h(0))[-1],
         "elbow": angle_at(X[-1, SHOULDER[hand]], X[-1, ELBOW[hand]], X[-1, WRIST[hand]]),
         "d_head": np.linalg.norm(hc - X[-1, 15]), "d_other": np.linalg.norm(hc - X[-1, HAND[o]]),
         "d_torso": np.linalg.norm(hc - tors), "torso_t": axis_t, "torso_fwd": ((hc - tors) * f[-1]).sum(),
         "torso_lat": abs(((hc - tors) * lft[-1]).sum()),
         "hip_down": -(dh * up[-1]).sum(), "hip_side": np.linalg.norm(dh - (dh * up[-1]).sum() * up[-1]),
         "dfoot": ((X[-1, ANKLE["L"]] - X[-1, ANKLE["R"]]) * fh[-1]).sum(),
         "knees": np.array([angle_at(X[-1, HIP[s]], X[-1, KNEE[s]], X[-1, ANKLE[s]]) for s in "LR"]),
         "rel_delta": rel[-3:].mean() - rel[:3].mean(), "rel_range": rel.max() - rel.min(), "thirds": np.array(th),
         "path": np.array([path["L"], path["R"]])}
    return m


def _place(m, k):
    """C6 membership with the limits multiplied by k."""
    return np.array([m["d_head"] < 0.33 * k, m["d_other"] < 0.20 * k,
                     m["torso_fwd"] > 0.15 / k and m["torso_lat"] < 0.22 * k and m["d_torso"] < 0.45 * k and 0.0 < m["torso_t"] < 0.95,
                     m["hip_down"] > -0.05 * k and m["hip_side"] < 0.33 * k])


def strict_labels(m):
    """-> {question: class or None}."""
    out = {}
    a = m["phi_end"]
    d = np.abs((np.array([a, a - 180, a + 90, a - 90]) + 180) % 360 - 180)
    out["C1_facing"] = int(d.argmin()) if d.min() <= 30 else None
    two = lambda v, t: 0 if v >= t else (1 if v <= -t else None)               # noqa: E731
    out["C2_higher_hand"] = two(m["dh_hands"], 0.15)
    out["C3_closer_hand"] = two(-m["dz_hands"], 0.15)
    out["C4_hand_height"] = 0 if m["h_sh"] >= 0.05 else (2 if m["h_hip"] <= -0.05 else (1 if m["h_sh"] <= -0.05 and m["h_hip"] >= 0.05 else None))
    out["C5_elbow"] = 0 if m["elbow"] < 100 else (1 if m["elbow"] > 150 else None)
    ins, loose = _place(m, 1 / 1.15), _place(m, 1.15)
    out["C6_hand_place"] = int(ins.argmax()) if ins.sum() == 1 and loose.sum() == 1 else None
    out["C7_front_foot"] = two(m["dfoot"], 0.25)
    out["C8_legs"] = 0 if m["knees"].min() > 155 else (1 if m["knees"].max() < 115 else None)
    out["D1_turn"] = 0 if m["dphi"] >= 45 else (1 if m["dphi"] <= -45 else (2 if abs(m["dphi"]) <= 15 else None))
    out["D2_hand_vertical"] = 0 if m["rel_delta"] >= 0.20 else (1 if m["rel_delta"] <= -0.20 else (2 if m["rel_range"] <= 0.10 else None))
    p = m["path"]
    out["D5_more_active_hand"] = int(p.argmax()) if p.max() >= 0.5 and p.max() >= 2 * p.min() else None
    t = np.sort(m["thirds"])
    out["D6_peak_time"] = int(m["thirds"].argmax()) if t[-1] - t[-2] >= 0.10 else None
    return out


def forced_answers(m):
    """-> {question: class}; boundaries in the middle of the strict margins."""
    out = {}
    a = m["phi_end"]
    d = np.abs((np.array([a, a - 180, a + 90, a - 90]) + 180) % 360 - 180)
    out["C1_facing"] = int(d.argmin())
    out["C2_higher_hand"] = int(m["dh_hands"] < 0)
    out["C3_closer_hand"] = int(m["dz_hands"] > 0)
    out["C4_hand_height"] = 0 if m["h_sh"] >= 0 else (2 if m["h_hip"] <= 0 else 1)
    out["C5_elbow"] = int(m["elbow"] > 125)
    r = np.array([m["d_head"] / 0.33, m["d_other"] / 0.20,
                  max(m["d_torso"] / 0.45, m["torso_lat"] / 0.22, 2 - m["torso_fwd"] / 0.15 if m["torso_fwd"] < 0.15 else 0),
                  max(m["hip_side"] / 0.33, -m["hip_down"] / 0.05)])
    out["C6_hand_place"] = int(r.argmin())
    out["C7_front_foot"] = int(m["dfoot"] < 0)
    out["C8_legs"] = int(m["knees"].mean() < 135)
    out["D1_turn"] = 0 if m["dphi"] >= 30 else (1 if m["dphi"] <= -30 else 2)
    out["D2_hand_vertical"] = 0 if m["rel_delta"] >= 0.10 else (1 if m["rel_delta"] <= -0.10 else 2)
    out["D5_more_active_hand"] = int(m["path"].argmax())
    out["D6_peak_time"] = int(m["thirds"].argmax())
    return out


# --------------------------------------------------------------------------------------------- statistics ---------
def balanced_accuracy(y, p, n):
    y, p = np.asarray(y), np.asarray(p)
    rec = [np.mean(p[y == c] == c) for c in range(n) if (y == c).any()]
    return float(np.mean(rec)) if rec else np.nan


def kappa(y, p, n):
    """Chance-corrected balanced accuracy over the classes that occur."""
    y = np.asarray(y)
    k = len(set(y.tolist()))
    if k < 2:
        return np.nan
    return (balanced_accuracy(y, p, n) - 1 / k) / (1 - 1 / k)


def cluster_boot(stat, groups, n=10000, seed=162):
    """stat(index array) -> float; resamples groups (sequences) with all their items.  -> (value, lo, hi)."""
    groups = np.asarray(groups)
    ids = [np.flatnonzero(groups == g) for g in sorted(set(groups.tolist()))]
    rng = np.random.default_rng(seed)
    v = [stat(np.concatenate([ids[i] for i in rng.integers(0, len(ids), len(ids))])) for _ in range(n)]
    v = np.asarray([x for x in v if np.isfinite(x)])
    if not len(v):
        return stat(np.arange(len(groups))), np.nan, np.nan
    return stat(np.arange(len(groups))), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def seq_mean_ci(per_seq, n=10000, seed=162):
    """Bootstrap over sequences of a per-sequence mean (paired differences)."""
    v = np.asarray([x for x in per_seq if x is not None and np.isfinite(x)], float)
    if not len(v):
        return {"mean": None, "ci": [None, None], "n_seq": 0}
    rng = np.random.default_rng(seed)
    b = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return {"mean": float(v.mean()), "ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], "n_seq": int(len(v))}
