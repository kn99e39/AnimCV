"""W159 Rigged Animation Readiness: contract constants and pure-numpy instruments (local and vislab70).

Nothing here changes ``src/hmr_native``; it consumes its state, skeleton, rotation and transfer APIs unchanged.

Position -> rotation contract (``w159_swing_on_native_v1``):
  The W158 completer outputs root-relative 17-joint POSITIONS.  The rig needs ROTATIONS.  Every candidate rotation state
  is the ORIGINAL HMR 2.0b native SMPL rotation state with minimal (swing-only) corrections that make the segment
  directions observable from 17 joints equal to the target positions' segment directions:
    root (pelvis)        weighted Kabsch of the unit directions pelvis -> {L hip, R hip, spine1}
    spine1               swing of the spine1 -> spine3 chord (spine2 local kept)
    spine3               Kabsch of the unit directions spine3 -> {neck, L shoulder, R shoulder} (collar locals kept)
    hips, knees          swing of thigh / shank direction
    shoulders, elbows    swing of upper-arm / forearm direction
    neck                 swing of the neck -> head direction
  NOT observable from 17 positions, kept native: axial twist of every segment, spine2, collars, ankles / feet, wrists /
  hands, head orientation about the neck -> head axis.  Bone lengths are the native shaped SMPL rest offsets (never
  scaled), so the corrected FK reproduces the target DIRECTIONS, not the target positions (the residual is reported).
  Identity: targets equal to the state's own FK return the state's rotations (no-op, tested).
"""

from __future__ import annotations

import numpy as np

from hmr_native.rotation import matrix_to_rotvec, rotvec_to_matrix, unit
from hmr_native.skeleton import SMPL24, globals_from_locals, locals_from_globals, fk_positions

SMPL24_TO_17 = (0, 1, 4, 7, 2, 5, 8, 3, 9, 12, 15, 16, 18, 20, 17, 19, 21)
J17 = {s: k for k, s in enumerate(SMPL24_TO_17)}          # SMPL index -> 17 index
PARENTS = SMPL24.parents
# SMPL joint whose rotation is swung -> (SMPL child whose direction is matched)
SWING = {1: 4, 2: 5, 4: 7, 5: 8, 12: 15, 16: 18, 17: 19, 18: 20, 19: 21}
ROOT_CHILDREN = (1, 2, 3)            # pelvis -> L hip, R hip, spine1
THORAX = 9                           # spine3
THORAX_TARGETS = ((12, (12,)), (16, (13, 16)), (17, (14, 17)))   # target joint, SMPL chain below spine3 to reach it
SPINE1 = 3
SPINE1_CHAIN = (6, 9)                # spine1 -> spine2 -> spine3
NOT_OBSERVABLE = ("axial twist of every segment", "spine2 local (spine1->spine3 chord only)", "collar locals",
                  "ankle / foot", "wrist / hand", "head orientation about the neck->head axis", "segment lengths (native kept)")
LIMB_JOINTS = {"thigh_l": (1, 4), "calf_l": (4, 7), "thigh_r": (2, 5), "calf_r": (5, 8),
               "upperarm_l": (16, 18), "lowerarm_l": (18, 20), "upperarm_r": (17, 19), "lowerarm_r": (19, 21)}


def min_rot(a, b, eps=1e-9):
    """Minimal rotation taking direction a onto b, (...,3) -> (...,3,3); antiparallel -> pi about a perpendicular axis."""
    a, b = unit(a), unit(b)
    v = np.cross(a, b)
    c = np.clip(np.einsum("...i,...i->...", a, b), -1.0, 1.0)
    s = np.linalg.norm(v, axis=-1)
    ang = np.arctan2(s, c)
    axis = np.where(s[..., None] > eps, v / np.maximum(s, eps)[..., None], 0.0)
    anti = (s <= eps) & (c < 0)
    if np.any(anti):
        ref = np.where(np.abs(a[..., :1]) < 0.9, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
        perp = unit(np.cross(a, ref))
        axis = np.where(anti[..., None], perp, axis)
    return rotvec_to_matrix(axis * ang[..., None])


def kabsch(V, U, w=None):
    """Rotation R minimising sum w ||R v - u||^2 over unit directions; V, U (T,K,3) -> (T,3,3)."""
    V, U = unit(V), unit(U)
    w = np.ones(V.shape[1]) if w is None else np.asarray(w, float)
    H = np.einsum("k,tki,tkj->tij", w, U, V)
    Uu, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Uu @ Vt))
    Dm = np.zeros_like(H)
    Dm[:, 0, 0] = 1
    Dm[:, 1, 1] = 1
    Dm[:, 2, 2] = d
    return Uu @ Dm @ Vt


def fk_rr(root, local, rest):
    """Root-relative SMPL-24 joints from root (T,3,3), locals (T,23,3,3), rest offsets (T,24,3)."""
    G = globals_from_locals(PARENTS, root, local)
    return fk_positions(PARENTS, G, rest, np.zeros((len(root), 3))), G


def swing_on_native(root, local, rest, Y17):
    """Apply the w159_swing_on_native_v1 contract.  Y17 (T,17,3) root-relative targets in the frame of ``root``.
    Returns (root', local', report)."""
    T = len(root)
    L = np.asarray(local, float)
    rest = np.asarray(rest, float)
    Y = np.asarray(Y17, float)
    G = np.zeros((T, 24, 3, 3))
    # pelvis: Kabsch of the rest child offsets (as currently rotated) onto the target child directions
    V = np.stack([np.einsum("tij,tj->ti", root, rest[:, c]) for c in ROOT_CHILDREN], 1)
    U = np.stack([Y[:, J17[c]] - Y[:, 0] for c in ROOT_CHILDREN], 1)
    G[:, 0] = kabsch(V, U) @ root
    for k in range(1, 24):
        Gk = G[:, PARENTS[k]] @ L[:, k - 1]
        if k in SWING:
            c = SWING[k]
            Gk = min_rot(np.einsum("tij,tj->ti", Gk, rest[:, c]), Y[:, J17[c]] - Y[:, J17[k]]) @ Gk
        elif k == SPINE1:
            cur = np.einsum("tij,tj->ti", Gk, rest[:, SPINE1_CHAIN[0]]) + \
                np.einsum("tij,tj->ti", Gk @ L[:, SPINE1_CHAIN[0] - 1], rest[:, SPINE1_CHAIN[1]])
            Gk = min_rot(cur, Y[:, J17[9]] - Y[:, J17[3]]) @ Gk
        elif k == THORAX:
            V, U = [], []
            for tgt, chain in THORAX_TARGETS:
                v, Gc = np.zeros((T, 3)), Gk
                for j, cj in enumerate(chain):
                    v = v + np.einsum("tij,tj->ti", Gc, rest[:, cj])
                    if j + 1 < len(chain):
                        Gc = Gc @ L[:, cj - 1]
                V.append(v)
                U.append(Y[:, J17[tgt]] - Y[:, J17[9]])
            Gk = kabsch(np.stack(V, 1), np.stack(U, 1)) @ Gk
        G[:, k] = Gk
    Ln = locals_from_globals(PARENTS, G)
    P, _ = fk_rr(G[:, 0], Ln, rest)
    rep = {"direction_residual_deg_max": float(max(direction_error(P, Y, k, c).max() for k, c in SWING.items())),
           "position_residual_mm_mean": float(1000 * np.linalg.norm(P[:, list(SMPL24_TO_17)] - Y, axis=-1).mean())}
    return G[:, 0], Ln, rep


def direction_error(P24, Y17, k, c):
    a = P24[:, c] - P24[:, k]
    b = Y17[:, J17[c]] - Y17[:, J17[k]]
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.einsum("ti,ti->t", a, b)))


def slerp_resample(frames, R, out_frames, max_gap):
    """Geodesic interpolation of rotations R (T,...,3,3) keyed at integer ``frames`` onto ``out_frames``.  Inside a key
    gap > ``max_gap`` frames the earlier key is HELD (flagged).  Returns (R_out, flags) with flags 0 = key, 1 =
    interpolated, 2 = held across a long gap."""
    frames = np.asarray(frames, int)
    out = np.asarray(out_frames, int)
    i = np.clip(np.searchsorted(frames, out, side="right") - 1, 0, len(frames) - 1)
    j = np.clip(i + 1, 0, len(frames) - 1)
    gap = frames[j] - frames[i]
    t = np.where(gap > 0, (out - frames[i]) / np.maximum(gap, 1), 0.0)
    exact = frames[i] == out
    hold = ~exact & ((gap > max_gap) | (out > frames[-1]) | (out < frames[0]))
    t = np.where(hold | exact, 0.0, t)
    R0, R1 = R[i], R[j]
    rel = matrix_to_rotvec(np.swapaxes(R0, -1, -2) @ R1)
    Ro = R0 @ rotvec_to_matrix(rel * t.reshape((-1,) + (1,) * (rel.ndim - 1)))
    flags = np.where(exact, 0, np.where(hold, 2, 1))
    return Ro, flags


def angular_speed_deg_s(R, t):
    """Per-step geodesic angle / dt for (T,...,3,3) rotations at times t (T,)."""
    rel = np.swapaxes(R[:-1], -1, -2) @ R[1:]
    ang = np.degrees(np.linalg.norm(matrix_to_rotvec(rel), axis=-1))
    dt = np.diff(np.asarray(t, float)).reshape((-1,) + (1,) * (ang.ndim - 1))
    return ang / dt


def path_ratio(P, G):
    """End-effector path length of P over that of G (T,3) each; 1 = amplitude kept."""
    lp = np.linalg.norm(np.diff(P, axis=0), axis=-1).sum()
    lg = np.linalg.norm(np.diff(G, axis=0), axis=-1).sum()
    return float(lp / max(lg, 1e-9))
