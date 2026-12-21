"""W152 geometry contract: explicit SMPL-24 anatomical tokens from a HumanMotionState (numpy only).

Self-contained so the same code runs in the WHAM env (data build), in the Qwen container (training / evaluation)
and locally (tests).  Nothing here reads a body model, a dataset or a prediction.

Contract (declared in ``w152_declaration.json``):
  * skeleton      SMPL-24, ``PARENTS`` (identical to ``hmr_native.skeleton.SMPL24.parents``), rest = identity.
  * rotations     ``local[t, 0]`` = root orientation in the CAMERA frame (OpenCV axes); ``local[t, k>0]`` =
                  parent-relative SMPL local rotation.  Matrices act on column vectors.
  * rest offsets  child-minus-parent in the parent's rest frame (``hmr_native`` convention); per-frame arrays.
  * positions     root-relative FK joints in the camera frame: ``J_k = J_p + G_p @ off_k``, pelvis at the origin.
                  NO translation (nominal or otherwise) is an input.  Positions are DERIVED from rotations + rest
                  offsets, never copied from a backend's own joint array.
  * time          temporal window of ``WINDOW`` frames centred on the target frame (offsets -HALF..+HALF);
                  missing neighbours are replaced by the nearest valid frame of the window and flagged invalid.
  * identity      joint identity = token index (0..23, fixed order) + learned joint / parent embeddings in the encoder;
                  temporal identity = fixed slot order inside each joint token.
  * discrepancy   ``Delta = R_in^T R_ref`` (right-multiplied, parent frame); ``R_corr = R_in @ Delta``; SO(3) by
                  construction through the 6D (Gram-Schmidt) parameterisation.  Supervised: ``SUPERVISED`` only;
                  toes (10, 11) and hands (22, 23) are reference-unsupported leaf DOFs and are never changed.
"""

from __future__ import annotations

import numpy as np

PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)
J = 24
HALF = 4
WINDOW = 2 * HALF + 1
SUPERVISED = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21)
UNSUPPORTED = (10, 11, 22, 23)
REGIONS = {"root": (0,), "spine_head": (3, 6, 9, 12, 15), "legs": (1, 2, 4, 5, 7, 8), "arms": (13, 14, 16, 17, 18, 19, 20, 21)}
PER_FRAME_JOINT = 6 + 3 + 1             # local-rotation 6D, root-relative position (m), valid flag
F_JOINT = WINDOW * PER_FRAME_JOINT + 3  # + rest offset of the joint (m)
F_GLOBAL = WINDOW * (6 + 1) + 1         # root-orientation increment w.r.t. the centre frame (6D) + valid; + body scale
SUP_MASK = np.isin(np.arange(J), SUPERVISED)


# ------------------------------------------------------------------------------------------------ rotations ---
def to6d(R):
    """First two columns, flattened column-major: (..., 3, 3) -> (..., 6)."""
    R = np.asarray(R, float)
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def from6d(x):
    """Gram-Schmidt: (..., 6) -> (..., 3, 3) in SO(3)."""
    x = np.asarray(x, float)
    a, b = x[..., :3], x[..., 3:]
    c0 = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - (c0 * b).sum(-1, keepdims=True) * c0
    c1 = b / np.linalg.norm(b, axis=-1, keepdims=True)
    c2 = np.cross(c0, c1)
    return np.stack([c0, c1, c2], axis=-1)


def axis_angle(axis, deg):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    th = np.deg2rad(np.asarray(deg, float))[..., None, None]
    K = np.zeros(axis.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -axis[..., 2], axis[..., 1], axis[..., 2]
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -axis[..., 0], -axis[..., 1], axis[..., 0]
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def angle_deg(R):
    """Rotation angle of R (or of R1^T R2 when given the relative rotation); trace-based, clipped."""
    tr = np.trace(np.asarray(R, float), axis1=-2, axis2=-1)
    return np.rad2deg(np.arccos(np.clip((tr - 1) / 2, -1.0, 1.0)))


def rel_deg(R1, R2):
    return angle_deg(np.swapaxes(R1, -1, -2) @ R2)


def delta(R_in, R_ref):
    """Discrepancy target: R_in^T R_ref (so that R_in @ Delta == R_ref)."""
    return np.swapaxes(np.asarray(R_in, float), -1, -2) @ np.asarray(R_ref, float)


def apply_delta(local, D, joints=SUPERVISED):
    """R_corr = R_in @ Delta on the listed joints only; every other joint is returned unchanged (copy)."""
    out = np.array(local, float, copy=True)
    idx = list(joints)
    out[..., idx, :, :] = out[..., idx, :, :] @ np.asarray(D, float)[..., idx, :, :]
    return out


# ---------------------------------------------------------------------------------------------------- FK -----
def globals_(local):
    """local (..., 24, 3, 3) with local[..., 0] = root orientation -> global rotations (..., 24, 3, 3)."""
    local = np.asarray(local, float)
    G = np.empty_like(local)
    G[..., 0, :, :] = local[..., 0, :, :]
    for k in range(1, J):
        G[..., k, :, :] = G[..., PARENTS[k], :, :] @ local[..., k, :, :]
    return G


def fk_rr(local, rest):
    """Root-relative joints (..., 24, 3) from local rotations and rest offsets (pelvis at the origin)."""
    G = globals_(local)
    rest = np.broadcast_to(np.asarray(rest, float), G.shape[:-2] + (3,))
    P = np.zeros(G.shape[:-2] + (3,))
    for k in range(1, J):
        p = PARENTS[k]
        P[..., k, :] = P[..., p, :] + np.einsum("...ij,...j->...i", G[..., p, :, :], rest[..., k, :])
    return P


def body_scale(rest):
    """Sum of rest-offset lengths along pelvis->head and pelvis->left ankle (m); a single body-size scalar."""
    rest = np.asarray(rest, float)
    chain = (3, 6, 9, 12, 15, 1, 4, 7)
    return np.linalg.norm(rest[..., chain, :], axis=-1).sum(-1)


# ------------------------------------------------------------------------------------------- windows / tokens ---
def window_index(t, valid):
    """Indices of the WINDOW frames centred on t (edge/invalid -> nearest valid frame in the window) + validity flags."""
    T = len(valid)
    want = np.arange(t - HALF, t + HALF + 1)
    ok = (want >= 0) & (want < T)
    ok[ok] &= np.asarray(valid, bool)[want[ok]]
    if not ok[HALF]:
        raise ValueError("the centre frame must be valid")
    idx = want.copy()
    good = np.where(ok)[0]
    for i in np.where(~ok)[0]:
        idx[i] = want[good[np.argmin(np.abs(good - i))]]
    return idx, ok.astype(float)


def tokens(local_win, rest_c, ok):
    """Geometry tokens for one sample.

    local_win (WINDOW, 24, 3, 3) local rotations (joint 0 = camera-frame root orientation), rest_c (24, 3) rest offsets
    of the centre frame, ok (WINDOW,) validity -> (joint tokens (24, F_JOINT), global token (F_GLOBAL,)).
    """
    local_win = np.asarray(local_win, float)
    P = fk_rr(local_win, rest_c)                                   # (W, 24, 3) camera frame, pelvis-relative
    r6 = to6d(local_win)                                           # (W, 24, 6)
    flag = np.broadcast_to(np.asarray(ok, float)[:, None, None], (WINDOW, J, 1))
    per = np.concatenate([r6, P, flag], axis=-1)                   # (W, 24, 10)
    jt = np.concatenate([per.transpose(1, 0, 2).reshape(J, WINDOW * PER_FRAME_JOINT), np.asarray(rest_c, float)], axis=-1)
    root = local_win[:, 0]
    inc = to6d(np.swapaxes(root[HALF], -1, -2)[None] @ root)        # (W, 6) R_c^T R_t
    gt = np.concatenate([np.concatenate([inc, np.asarray(ok, float)[:, None]], axis=-1).reshape(-1), [body_scale(rest_c)]])
    return jt.astype(np.float32), gt.astype(np.float32)


def decode_tokens(jt):
    """Inverse view of the joint tokens (for the contract check): (W, 24, 3, 3) rotations, (W, 24, 3) positions, rest."""
    per = jt[:, : WINDOW * PER_FRAME_JOINT].reshape(J, WINDOW, PER_FRAME_JOINT).transpose(1, 0, 2)
    return from6d(per[..., :6]), per[..., 6:9], per[..., 9], jt[:, WINDOW * PER_FRAME_JOINT:]


def contract_check(local_win, rest_c, ok, tol=1e-5):
    """Information-preservation check of one token set: rotations, FK positions and rest offsets are recovered."""
    jt, gt = tokens(local_win, rest_c, ok)
    R, P, f, rest = decode_tokens(jt)
    R0 = np.asarray(local_win, float)
    rot = float(np.abs(R - R0).max())                       # matrix residual (the arccos angle has a float floor)
    rep = {"rotation_max_abs": rot, "fk_position_max_m": float(np.abs(P - fk_rr(R, rest)).max()),
           "rest_max_m": float(np.abs(rest - np.asarray(rest_c, float)).max()),
           "flags_equal": bool(np.array_equal(f[:, 0], np.asarray(ok, float))),
           "finite": bool(np.isfinite(jt).all() and np.isfinite(gt).all())}
    rep["pass"] = bool(rot < tol and rep["fk_position_max_m"] < tol and rep["rest_max_m"] < tol and rep["flags_equal"] and rep["finite"])
    return rep


# ------------------------------------------------------------------------------------------ synthetic errors ---
def perturb(local_win, rng, k=None, lo=15.0, hi=60.0):
    """Known synthetic discrepancy (training / synthetic-evaluation population only; always flagged SYNTHETIC).

    k random supervised joints (k in {1,2,3} unless given) receive one random rotation each, constant over the window:
    local' = local @ E  ->  true Delta = local'^T local = E^T.  Returns (perturbed window, Delta (24,3,3), joints).
    """
    if k is None:
        k = int(rng.integers(1, 4))
    joints = sorted(rng.choice(np.asarray(SUPERVISED), size=k, replace=False).tolist()) if k else []
    D = np.tile(np.eye(3), (J, 1, 1))
    out = np.array(local_win, float, copy=True)
    for j in joints:
        E = axis_angle(rng.normal(size=3), rng.uniform(lo, hi))
        out[:, j] = out[:, j] @ E
        D[j] = E.T
    return out, D, joints
