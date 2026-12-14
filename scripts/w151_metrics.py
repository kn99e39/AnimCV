"""W151 shared metrics (local + vislab70): source-to-rig trunk-chain geometry, orientation anchors, descendant
preservation and temporal continuity.  All quantities in the pelvis-relative ARMATURE frame unless stated.

Correspondence (frozen in w151_declaration.json):
  rig   spine_01.head .. spine_01..05 tails .. neck_01.head     (polyline; rig units, normalised by its arc length)
  SMPL  pelvis -> spine1 -> spine2 -> spine3 -> neck             (FK of native rotations + rest offsets)
  E_pn     angle(rig spine_01.head -> neck_01.head, SMPL pelvis -> neck)                         (primary)
  E_shape  RMS over 11 uniform normalised-arc points of |rig_pt - src_pt| / 1 (both polylines start at their anchor and
           are scaled to unit arc length)                                                         (x100 = % of chain)
  E_land   normalised distance at the SOURCE joint fractions (spine1, spine2, spine3)
  pelvis->shoulder / pelvis->wrist  angle(rig spine_01.head -> upperarm/hand head, SMPL pelvis -> shoulder/wrist)
"""

from __future__ import annotations

import numpy as np

from hmr_native import transfer as TR
from hmr_native.chain import SMPL_BASERIG_SPINE, chain_positions, polyline_point
from hmr_native.rotation import geodesic_deg, swing_twist, vector_angle_deg, xyzw_to_matrix
from hmr_native.skeleton import SMPL24

SPEC = SMPL_BASERIG_SPINE
SPINE = ("spine_01", "spine_02", "spine_03", "spine_04", "spine_05")
SRC_CHAIN = ("pelvis", "spine1", "spine2", "spine3", "neck")
RELATIONS = {"pelvis_to_shoulder_l": ("upperarm_l", "head", "left_shoulder"), "pelvis_to_shoulder_r": ("upperarm_r", "head", "right_shoulder"),
             "pelvis_to_wrist_l": ("hand_l", "head", "left_wrist"), "pelvis_to_wrist_r": ("hand_r", "head", "right_wrist"),
             "pelvis_to_head": ("neck_02", "tail", "head")}
N_ARC = 11


def source_positions(state, A, Q=None):
    """SMPL joint positions relative to the pelvis in armature axes, from native rotations + rest offsets (T,24,3)."""
    sk = state.skeleton
    M = A @ TR.BODY_AXES[sk.skeleton_id].T
    Q = TR.native_pelvis_relative(state, A) if Q is None else Q
    off = np.einsum("ij,tkj->tki", M, state.arrays["rest_offsets"])
    pos = np.zeros_like(off)
    for k in range(1, sk.n_joints):
        p = sk.parents[k]
        pos[:, k] = pos[:, p] + np.einsum("tij,tj->ti", Q[:, p], off[:, k])
    return pos


def resample(poly, n=N_ARC):
    """poly (T,K,3) polyline -> n points at uniform normalised arc length, start at origin, unit arc length."""
    seg = np.diff(poly, axis=1)
    L = np.linalg.norm(seg, axis=-1)
    cum = np.concatenate([np.zeros((len(L), 1)), np.cumsum(L, axis=1)], axis=1)
    tot = cum[:, -1:]
    out = np.stack([polyline_point(seg, cum / tot, np.full(len(poly), s)) for s in np.linspace(0, 1, n)], axis=1)
    return out / tot[:, :, None], cum / tot


def basis_from_values(values):
    return {c: xyzw_to_matrix(np.asarray(v, float)) for c, v in values.items() if c != "__object__"}


def evaluate(state, rig, A, values, ref_W=None, src_pos=None):
    """Per-frame metrics for one transfer result (values = keyed channels).  ref_W: W150 desired rotations (anchors)."""
    T = state.frames
    basis = basis_from_values(values)
    pts, P, H, Tl = chain_positions(rig, basis, SPEC, T)
    src = source_positions(state, A) if src_pos is None else src_pos
    sidx = [SMPL24.index(j) for j in SRC_CHAIN]
    spoly = src[:, sidx]
    out = {"E_pn": vector_angle_deg(pts[:, -1] - pts[:, 0], spoly[:, -1] - spoly[:, 0])}
    rr, _ = resample(pts)
    sr, scum = resample(spoly)
    out["E_shape"] = np.sqrt(np.mean(np.sum((rr - sr) ** 2, axis=-1), axis=1))
    seg = np.diff(pts, axis=1)
    L = np.linalg.norm(seg, axis=-1)
    cum = np.concatenate([np.zeros((T, 1)), np.cumsum(L, axis=1)], axis=1)
    tot = cum[:, -1:]
    for i, j in enumerate(("spine1", "spine2", "spine3"), start=1):
        rp = polyline_point(seg, cum / tot, scum[:, i]) / tot
        sp = spoly[:, i] / np.linalg.norm(np.diff(spoly, axis=1), axis=-1).sum(1, keepdims=True)
        out[f"E_land_{j}"] = np.linalg.norm(rp - sp, axis=-1)
    for name, (bone, end, joint) in RELATIONS.items():
        rv = (H[bone] if end == "head" else Tl[bone]) - H["spine_01"]
        out[name] = vector_angle_deg(rv, src[:, SMPL24.index(joint)])
    if ref_W is not None:
        for b in ("spine_05", "neck_01", "neck_02"):
            out[f"anchor_{b}_deg"] = geodesic_deg(P[b], ref_W[b])
    out["_P"] = P
    out["_pts"] = pts
    return out


def steps(R):
    """Per-transition geodesic step (T-1,)."""
    return geodesic_deg(R[1:], R[:-1])


def temporal(P, Q):
    """Candidate spine-bone armature steps vs source spine-segment steps per transition."""
    cand = np.max(np.stack([steps(P[b]) for b in SPINE]), axis=0)
    src = np.max(np.stack([steps(Q[:, SMPL24.index(j)]) for j in ("spine1", "spine2", "spine3")]), axis=0)
    return cand, src


def local_twist(values, bone):
    """Signed twist (deg) of the keyed pose-bone basis about its own y axis."""
    Bm = xyzw_to_matrix(np.asarray(values[bone], float))
    _, tw, _ = swing_twist(np.broadcast_to(np.eye(3), Bm.shape), Bm)
    return tw


def summary(x):
    x = np.asarray(x, float)
    return {"n": int(x.size), "median": float(np.median(x)), "p90": float(np.percentile(x, 90)), "p99": float(np.percentile(x, 99)),
            "max": float(x.max()), "mean": float(x.mean())}
