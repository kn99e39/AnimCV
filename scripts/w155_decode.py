"""W155 decoding contract (numpy only): per-frame spatial readout outputs -> explicit static difference (T0), class
rules, query / label layout shared by the decoders (T1) and the analysis.

Per-frame spatial readout outputs (W153 static heads + two continuous auxiliary heads):
  uv    (24, 2)  crop frame [-1, 1]                         image-plane positive control
  dist  (276,)   |P_i - P_j| / body size (W153 REL.PAIRS)  normalised inter-joint distance
  flex  (9,)     deg (W153 REL.FLEX_NAMES)                  joint flexion
  zcam  (24,)    m, root-relative camera depth (+z away)    auxiliary (camera-relative depth)
  body  (24, 3)  m, joints in the frame's own body frame     auxiliary (body-relative position; W153 body_frame)

T0 (explicit static difference) for a presented pair (first a, second b) = same relation at b minus at a, mapped to
the W154 QA classes with the W154 sign conventions:
  C_dist   v = dist_b - dist_a                                  0 increased / 1 decreased / 2 none
  C_depth  v = -[(z_X - z_Y)_b - (z_X - z_Y)_a]                 0 X closer  / 1 farther   / 2 none
  C_flex   v = (flex_b - flex_a) * FLEX_MORE                    0 more      / 1 less      / 2 none
  B_dist2  v = (|uv_X - uv_Y|_b - |uv_X - uv_Y|_a) * PX         0 larger    / 1 smaller   / 2 none
  C_motion d = body_b[j] - body_a[j] (3)                        argmax |axis| -> 0 +x 1 -x 2 +y 3 -y 4 +z 5 -z ; 6 none
  B_mot2   d = ((uv_j - uv_0)_b - (uv_j - uv_0)_a) * PX          0 right 1 left 2 down 3 up ; 4 none
The 'none' decision uses one threshold tau per (source, family), chosen on VALIDATION only from a declared grid;
the forced directional answer ignores tau.  T0 is antisymmetric by construction: reversing the pair negates v / d,
so forward and reversed correctness coincide on directional items (structural, not learned).
"""

from __future__ import annotations

import numpy as np

import w153_relations as REL
import w154_qa as QA

TEMPORAL_FAMS = ("C_dist", "C_flex", "C_motion", "C_depth", "B_mot2", "B_dist2")
PRIMARY = QA.PRIMARY
DIRECTIONAL_BAND = {"C_dist": QA.BANDS["dist"], "C_flex": QA.BANDS["flex_deg"], "C_depth": QA.BANDS["depthc_m"],
                    "C_motion": QA.BANDS["motion_m"], "B_dist2": QA.BANDS["dist2_px"], "B_mot2": QA.BANDS["mot2_px"]}
TAU_GRID = (0.2, 0.4, 0.6, 0.8, 1.0)                     # x directional band; chosen on VALIDATION
CHANCE_FORCED = {"C_dist": 0.5, "C_flex": 0.5, "C_depth": 0.5, "B_dist2": 0.5, "C_motion": 1 / 6, "B_mot2": 0.25}

# decoder subject layout (= the W154 QA subjects)
SUBJECTS = {"C_dist": list(QA.PAIRS), "C_depth": list(QA.PAIRS), "B_dist2": list(QA.PAIRS),
            "C_flex": list(REL.FLEX_NAMES), "C_motion": list(QA.MOT_J), "B_mot2": list(QA.MOT_J)}


def subject_index(family, subject):
    s = tuple(subject) if isinstance(subject, list) else subject
    return SUBJECTS[family].index(s)


def label_vectors(Pa, Pb, uva, uvb):
    """QA labels of a presented pair as fixed-layout int8 vectors (AMBIG = -1)."""
    lab = QA.temporal_labels(Pa, Pb, uva, uvb)
    return {f: np.array([lab[f][s] for s in SUBJECTS[f]], np.int8) for f in TEMPORAL_FAMS}


# ------------------------------------------------------------------------------------------------- targets ---
def aux_targets(P):
    """Continuous auxiliary targets of root-relative camera joints P (..., 24, 3)."""
    P = np.asarray(P, float)
    q = np.einsum("...ji,...kj->...ki", REL.body_frame(P), P)
    return {"zcam": P[..., 2], "body": q}


# ---------------------------------------------------------------------------------------------------- T0 ---
def t0_value(Ra, Rb, family, subject):
    """Signed scalar (or 2 / 3-vector for the motion families) of the explicit difference for one subject."""
    if family in ("C_dist", "C_depth", "B_dist2"):
        i, j = subject
        if family == "C_dist":
            k = REL.PAIRS.index(tuple(sorted((i, j))))
            return float(Rb["dist"][k] - Ra["dist"][k])
        if family == "C_depth":
            return float(-((Rb["zcam"][i] - Rb["zcam"][j]) - (Ra["zcam"][i] - Ra["zcam"][j])))
        return float((np.linalg.norm(Rb["uv"][i] - Rb["uv"][j]) - np.linalg.norm(Ra["uv"][i] - Ra["uv"][j])) * QA.PX)
    if family == "C_flex":
        k = REL.FLEX_NAMES.index(subject)
        return float((Rb["flex"][k] - Ra["flex"][k]) * QA.FLEX_MORE[subject])
    j = int(subject)
    if family == "C_motion":
        return np.asarray(Rb["body"][j] - Ra["body"][j], float)
    return np.asarray(((Rb["uv"][j] - Rb["uv"][0]) - (Ra["uv"][j] - Ra["uv"][0])) * QA.PX, float)


def t0_classify(family, v, tau):
    """-> (class with 'none', forced directional class)."""
    if family in ("C_dist", "C_depth", "B_dist2", "C_flex"):
        forced = 0 if v > 0 else 1
        return (QA.NONE_CLASS[family] if abs(v) < tau else forced), forced
    v = np.asarray(v, float)
    if family == "C_motion":
        ax = int(np.argmax(np.abs(v)))
        forced = ax * 2 + (0 if v[ax] > 0 else 1)
    else:
        ax = int(np.argmax(np.abs(v)))
        forced = (0 if v[0] > 0 else 1) if ax == 0 else (2 if v[1] > 0 else 3)
    return (QA.NONE_CLASS[family] if np.linalg.norm(v) < tau else forced), forced


def forced_from_scores(family, scores):
    """Forced directional class from class scores (argmax excluding 'none')."""
    s = np.array(scores, float).copy()
    s[QA.NONE_CLASS[family]] = -np.inf
    return int(np.argmax(s))


# --------------------------------------------------------------------------------------------- metrics ---
def ba(y, p):
    y, p = np.asarray(y), np.asarray(p)
    cls = np.unique(y)
    return float(np.mean([(p[y == c] == c).mean() for c in cls])) if len(cls) else np.nan


def none_pr(y, p, none):
    y, p = np.asarray(y), np.asarray(p)
    tp = ((p == none) & (y == none)).sum()
    return {"precision": float(tp / max((p == none).sum(), 1)), "recall": float(tp / max((y == none).sum(), 1))}


# --------------------------------------------------------------------------------------- vectorised T0 ---
QPI = np.array([p[0] for p in QA.PAIRS])
QPJ = np.array([p[1] for p in QA.PAIRS])
FLEX_SIGN = np.array([QA.FLEX_MORE[n] for n in REL.FLEX_NAMES], float)
MOTJ = np.array(QA.MOT_J)


def reference_readout(P, uv):
    """The readout quantities computed from reference joints (exact T0 inputs; used for the true change)."""
    s = REL.static(P)
    aux = aux_targets(P)
    return {"uv": np.asarray(uv, float), "dist": s["dist"], "flex": s["flex"], "zcam": aux["zcam"], "body": aux["body"]}


def t0_all(Ra, Rb):
    """Stacked readouts (n, ...) of the first / second presented frames -> family -> values (n, S) or (n, S, k)."""
    out = {}
    out["C_dist"] = Rb["dist"][:, QA.PAIR_IDX] - Ra["dist"][:, QA.PAIR_IDX]
    dz = lambda R: R["zcam"][:, QPI] - R["zcam"][:, QPJ]  # noqa: E731
    out["C_depth"] = -(dz(Rb) - dz(Ra))
    n2 = lambda R: np.linalg.norm(R["uv"][:, QPI] - R["uv"][:, QPJ], axis=-1)  # noqa: E731
    out["B_dist2"] = (n2(Rb) - n2(Ra)) * QA.PX
    out["C_flex"] = (Rb["flex"] - Ra["flex"]) * FLEX_SIGN
    out["C_motion"] = Rb["body"][:, MOTJ] - Ra["body"][:, MOTJ]
    rel = lambda R: R["uv"][:, MOTJ] - R["uv"][:, :1]  # noqa: E731
    out["B_mot2"] = (rel(Rb) - rel(Ra)) * QA.PX
    return out


def t0_classes(family, v, tau):
    """Vectorised t0_classify: values (..., ) or (..., k) -> (class, forced) int arrays."""
    v = np.asarray(v, float)
    if family in ("C_dist", "C_depth", "B_dist2", "C_flex"):
        forced = np.where(v > 0, 0, 1)
        return np.where(np.abs(v) < tau, QA.NONE_CLASS[family], forced), forced
    ax = np.abs(v).argmax(-1)
    comp = np.take_along_axis(v, ax[..., None], -1)[..., 0]
    if family == "C_motion":
        forced = ax * 2 + (comp <= 0)
    else:
        forced = np.where(ax == 0, np.where(v[..., 0] > 0, 0, 1), np.where(v[..., 1] > 0, 2, 3))
    mag = np.linalg.norm(v, axis=-1)
    return np.where(mag < tau, QA.NONE_CLASS[family], forced), forced


def magnitude(family, v):
    v = np.asarray(v, float)
    return np.abs(v) if family in ("C_dist", "C_depth", "B_dist2", "C_flex") else np.linalg.norm(v, axis=-1)
