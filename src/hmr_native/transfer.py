"""Rotation-aware transfer: Human Motion State -> target-rig channels (W149 transport, consolidated).

Per driven target bone b with source joint k and source child c:

    Q_k   = A . B^T . (G_0^T G_k) . B . A^T      pelvis-relative native rotation in armature axes
    D_b   = two-vector rest correspondence        rig rest bone axis -> source rest segment direction (A B^T offset_c),
                                                  secondary axis = native flexion hinge for declared limb chains (rig:
                                                  y_prox x y_dist), else forward (or up for forward-pointing bones);
                                                  D = I when c is None (upright rest equivalence)
    W_b   = Q_k . D_b . R_b^rest                  desired armature-space pose rotation
    basis = R_b^T R_par^rest W_par^T W_b          Blender pose-bone local rotation, solved on the rig's own chain

and the armature Object (pelvis owner) = A . Rp . A^T with Rp = CV_TO_CANON . G_0 . B (W98 body frame).  A is the frozen
W102 rig alignment (``retarget.framepose_fk``) and B the source skeleton's body axes.  Source locals are never copied
into Blender channels; target proportions, bone lengths and timestamps are preserved; translation is not produced.

``rest_projection``: "none" uses the BaseRig ``matrix_local`` rotations exactly as stored (float32-derived, column-
normalised; W149 behaviour, exact replay); "polar" replaces each by its nearest SO(3) rotation (rest change <= 1.5e-5 deg;
adopted as the entrypoint default by the declared W150 numerical-control rule).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .profiles import TransferProfile
from .rotation import polar_so3, quat_xyzw, two_vector_rotation, unit, xyzw_to_matrix

ROOT = Path(__file__).resolve().parents[2]
BASERIG_REST_JSON = ROOT / "examples/e2e_demo/baserig_blender_rest.json"
BASERIG_FBX = ROOT / "examples/skinned_mannequin/BaseRig_Skinned.fbx"
BASERIG_CALIBRATION = ROOT / "examples/e2e_demo/framepose_fk_calibration.json"
RIG_PINS = {"rest_json": "1dcdc8268777bd433d1b73d56acef9a3f67b30f16456a80618d76fb6e70f9358",
            "fbx": "c2947ba7f0d088aa47dbf0e04729a991699f24c649acce252b7b902740bb61d7",
            "calibration": "a2b8594d9301a2258446859bb4cb3f702de8ae940c509c20dd24ba6b18b0f69b"}
# Source-skeleton body axes (columns = body left, front, up in the skeleton's rest axes) and the canonical camera map.
CV_TO_CANON = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
BODY_AXES = {"smpl24_v1": np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])}
SOURCE_FRONT_UP = {"smpl24_v1": (np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]))}
RIG_FRONT, RIG_UP = np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])


@dataclass
class Rig:
    rig_id: str
    bones: dict
    order: list
    rest_projection: str
    rest_sha256: str


def load_rig(rest_json=BASERIG_REST_JSON, rest_projection="none"):
    import hashlib
    raw = Path(rest_json).read_bytes()
    r = json.loads(raw)
    bones = {}
    for n, b in r["bones"].items():
        M = np.asarray(b["matrix_local"], float)
        R = M[:3, :3] / np.linalg.norm(M[:3, :3], axis=0, keepdims=True)
        if rest_projection == "polar":
            R = polar_so3(R)
        elif rest_projection != "none":
            raise ValueError(rest_projection)
        bones[n] = {"parent": b["parent"], "R": R, "head": np.asarray(b["head"], float),
                    "len": float(np.linalg.norm(np.asarray(b["tail"], float) - np.asarray(b["head"], float)))}
    order, seen = [], set()
    while len(order) < len(bones):
        for n in sorted(bones):
            if n not in seen and (bones[n]["parent"] is None or bones[n]["parent"] in seen):
                order.append(n)
                seen.add(n)
    return Rig(r["rig_id"], bones, order, rest_projection, hashlib.sha256(raw).hexdigest())


def rig_alignment(rest_json=BASERIG_REST_JSON, calibration=BASERIG_CALIBRATION):
    from retarget.framepose_fk import derive_rig_alignment, load_rig_fk_calibration
    from retarget.framepose_target_rest import load_target_rest_pose
    al = np.asarray(derive_rig_alignment(load_target_rest_pose(rest_json), load_rig_fk_calibration(calibration)), float)
    return al, xyzw_to_matrix(al)


def armature_fk(rig, basis, T=None):
    """basis: bone -> (T,3,3) (missing = identity) -> armature-space pose rotation, head, tail per bone."""
    T = T or len(next(iter(basis.values())))
    P, H, Tl = {}, {}, {}
    for n in rig.order:
        b = rig.bones[n]
        Bm = basis.get(n, np.broadcast_to(np.eye(3), (T, 3, 3)))
        if b["parent"] is None:
            P[n] = b["R"] @ Bm
            H[n] = np.broadcast_to(b["head"], (T, 3)).copy()
        else:
            p = rig.bones[b["parent"]]
            frame = P[b["parent"]] @ p["R"].T
            P[n] = frame @ b["R"] @ Bm
            H[n] = H[b["parent"]] + np.einsum("tij,j->ti", frame, b["head"] - p["head"])
        Tl[n] = H[n] + P[n][:, :, 1] * b["len"]
    return P, H, Tl


@dataclass
class TransferResult:
    values: dict          # channel -> (T,4) xyzw
    W: dict               # bone -> (T,3,3) desired armature pose rotation
    D: dict               # bone -> (T,3,3) rest correspondence
    basis: dict           # bone -> (T,3,3) solved pose-bone local rotation
    Q: np.ndarray         # (T,J,3,3) native pelvis-relative rotations in armature axes
    provenance: dict


def native_pelvis_relative(state, A):
    G = state.arrays["global_rotation"]
    Bx = BODY_AXES[state.skeleton.skeleton_id]
    rel = np.swapaxes(G[:, :1], -1, -2) @ G
    return A @ Bx.T @ rel @ Bx @ A.T


def object_rotation(state, A):
    Bx = BODY_AXES[state.skeleton.skeleton_id]
    return A @ (CV_TO_CANON @ state.arrays["root_orientation"] @ Bx) @ A.T


def rest_correspondence(state, rig, A, profile, bone, child):
    T = state.frames
    if child is None:
        return np.broadcast_to(np.eye(3), (T, 3, 3)).copy()
    sk = state.skeleton
    M = A @ BODY_AXES[sk.skeleton_id].T
    y_rig = np.broadcast_to(rig.bones[bone]["R"][:, 1], (T, 3))
    r_s = np.einsum("ij,tj->ti", M, state.arrays["rest_offsets"][:, sk.index(child)])
    h = profile.hinge(bone)
    if h is not None:
        prox, dist, hinge_joint = h
        axis = sk.hinge_axis(hinge_joint)
        if axis is None:
            raise ValueError(f"profile declares a hinge at {hinge_joint} but the skeleton has no native hinge axis")
        n_rig = np.broadcast_to(np.cross(rig.bones[prox]["R"][:, 1], rig.bones[dist]["R"][:, 1]), (T, 3))
        n_s = np.broadcast_to(M @ np.asarray(axis, float), (T, 3))
        return two_vector_rotation(y_rig, n_rig, r_s, n_s)
    front, up = SOURCE_FRONT_UP[sk.skeleton_id]
    use_up = abs(float(unit(rig.bones[bone]["R"][:, 1]) @ RIG_FRONT)) > 0.7
    h_rig, h_s = (RIG_UP, M @ up) if use_up else (RIG_FRONT, M @ front)
    return two_vector_rotation(y_rig, np.broadcast_to(h_rig, (T, 3)), r_s, np.broadcast_to(h_s, (T, 3)))


def transfer(state, rig, A, profile: TransferProfile, continuity=True):
    if state.skeleton.skeleton_id != profile.source_skeleton:
        raise ValueError(f"profile {profile.profile_id} expects {profile.source_skeleton}, state has {state.skeleton.skeleton_id}")
    missing = [b for b, _, _ in profile.bones if b not in rig.bones]
    if missing:
        raise ValueError(f"target rig lacks profile bones {missing}")
    Q = native_pelvis_relative(state, A)
    T = state.frames
    W, D = {}, {}
    for bone, joint, child in profile.bones:
        D[bone] = rest_correspondence(state, rig, A, profile, bone, child)
        W[bone] = Q[:, state.skeleton.index(joint)] @ D[bone] @ rig.bones[bone]["R"]
    basis, pose = {}, {}
    for n in rig.order:
        b = rig.bones[n]
        par = b["parent"]
        if n in W:
            basis[n] = (b["R"].T @ W[n]) if par is None else (b["R"].T @ rig.bones[par]["R"] @ np.swapaxes(pose[par], -1, -2) @ W[n])
        else:
            basis[n] = np.broadcast_to(np.eye(3), (T, 3, 3)).copy()
        pose[n] = (b["R"] @ basis[n]) if par is None else (pose[par] @ rig.bones[par]["R"].T @ b["R"] @ basis[n])
    values = {"__object__": quat_xyzw(object_rotation(state, A), continuity)}
    for bone, _, _ in profile.bones:
        values[bone] = quat_xyzw(basis[bone], continuity)
    prov = {"profile": profile.to_dict(), "rig_id": rig.rig_id, "rig_rest_sha256": rig.rest_sha256,
            "rest_projection": rig.rest_projection, "alignment_xyzw": None, "translation_keyed": False,
            "state_arrays_sha256": state.meta.get("arrays_sha256")}
    return TransferResult(values, W, D, basis, Q, prov)


def recover_native(result, rig, profile, state):
    """Invert channels -> native pelvis-relative rotations (reversibility check)."""
    basis = {c: xyzw_to_matrix(np.asarray(result.values[c])) for c in profile.channels if c != "__object__"}
    P, _, _ = armature_fk(rig, basis, T=state.frames)
    return {b: P[b] @ rig.bones[b]["R"].T @ np.swapaxes(result.D[b], -1, -2) for b, _, _ in profile.bones}
