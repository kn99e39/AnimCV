"""W149 rotation-aware transfer: experimental Human Motion State (native SMPL rotations) -> exact W126 BaseRig channels.

Transport (global-orientation matching with an explicit rest correspondence), per mapped target bone b driven by SMPL
joint k:

    Q_k   = A . SMPL_BODY^T . (G_0^T G_k) . SMPL_BODY . A^T        pelvis-relative native rotation, armature axes
    r_s   = normalise(A . SMPL_BODY^T . d_k)                       SMPL rest direction of segment k -> child (armature)
    D_b   = two-vector rest correspondence: maps the rig rest bone axis y_b onto r_s AND a declared anatomical secondary
            axis onto its SMPL counterpart (limb chains: the flexion hinge, so a pure source hinge stays a pure target
            hinge; other bones: the forward axis).  D = I for bones whose SMPL segment has no child (spine_01 in the
            matched scope, neck_02), i.e. upright rest equivalence, which is also B's spine_01 convention.
            (A swing-only D was rejected by the pure-hinge known-pose control: see the W149 declaration.)
    W_b   = Q_k . D_b . R_b^rest                                   desired armature-space pose rotation of bone b
    basis_b = (R_b^rest)^T . R_parent^rest . (W_parent)^T . W_b    pose-bone local (Blender rotation_quaternion)

with ``A`` the frozen W102 rig alignment and ``R^rest`` the BaseRig ``matrix_local`` rotations.  The armature Object
rotation is A . Rp . A^T with Rp = CV_TO_CANON . G_0 . SMPL_BODY: the SAME formula B uses (W102 ``pose_export``), so B and
C share the identical pelvis owner.  SMPL locals are never copied into Blender channels: every channel is solved against
the target's own rest frames and parent chain.  Bones without a mapped SMPL joint keep identity basis (they inherit).

Only numpy, the BaseRig rest JSON and ``retarget.framepose_fk`` (alignment) are imported: no S0 module, S0 cache or the
historical shared-trunk-axis decoder (W149 H4 boundary; tested).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import w149_state as HS

ROOT = Path(__file__).resolve().parents[1]
REST_JSON = ROOT / "examples/e2e_demo/baserig_blender_rest.json"
CALIBRATION = ROOT / "examples/e2e_demo/framepose_fk_calibration.json"

# Matched scope = the W126 / W146B driven channels.  bone: (SMPL joint whose global rotation drives it, child for r_s)
MATCHED = {"spine_01": (9, None), "thigh_l": (1, 4), "calf_l": (4, 7), "thigh_r": (2, 5), "calf_r": (5, 8),
           "upperarm_l": (16, 18), "lowerarm_l": (18, 20)}
MATCHED_CHANNELS = ["__object__", "spine_01", "thigh_l", "calf_l", "thigh_r", "calf_r", "upperarm_l", "lowerarm_l"]
# Supplementary full-body demonstration (reported separately).  The 3 SMPL spine joints drive spine_01/03/05; spine_02/04
# inherit.  neck_02 carries the SMPL head joint (the BaseRig has no separate head bone).
FULL = {"spine_01": (3, 6), "spine_03": (6, 9), "spine_05": (9, 12), "neck_01": (12, 15), "neck_02": (15, None),
        "clavicle_l": (13, 16), "clavicle_r": (14, 17), "upperarm_l": (16, 18), "lowerarm_l": (18, 20), "hand_l": (20, 22),
        "upperarm_r": (17, 19), "lowerarm_r": (19, 21), "hand_r": (21, 23), "thigh_l": (1, 4), "calf_l": (4, 7),
        "foot_l": (7, 10), "thigh_r": (2, 5), "calf_r": (5, 8), "foot_r": (8, 11)}
UNSUPPORTED = {
    "SMPL left_foot / right_foot (10, 11) toe articulation": "BaseRig has no toe bones; foot bone rotation carries the ankle only",
    "SMPL left_hand / right_hand (22, 23) and finger articulation": "SMPL body model has no finger joints; BaseRig fingers stay at rest",
    "SMPL spine1/2/3 -> BaseRig spine_01..05": "3 source joints vs 5 target bones: spine_02 and spine_04 inherit (identity basis)",
    "SMPL head (15)": "BaseRig has neck_01 / neck_02 only; neck_02 carries the head joint rotation",
    "matched scope": "only __object__, spine_01, legs and the LEFT arm are driven (W126/W146B scope); spine_01 carries the "
                     "whole native thorax (G_0^T G_9) because spine_02..05, clavicles and the right arm stay at rest",
    "root translation": "not keyed: WHAM camera-relative translation is nominal, not verified world motion",
}


def load_rig(rest_json=REST_JSON):
    r = json.loads(Path(rest_json).read_text())
    bones = {}
    for n, b in r["bones"].items():
        M = np.asarray(b["matrix_local"], float)
        R = M[:3, :3] / np.linalg.norm(M[:3, :3], axis=0, keepdims=True)
        bones[n] = {"parent": b["parent"], "R": R, "head": np.asarray(b["head"], float),
                    "len": float(np.linalg.norm(np.asarray(b["tail"], float) - np.asarray(b["head"], float)))}
    order, seen = [], set()
    while len(order) < len(bones):
        for n in sorted(bones):
            if n not in seen and (bones[n]["parent"] is None or bones[n]["parent"] in seen):
                order.append(n)
                seen.add(n)
    return {"bones": bones, "order": order, "rig_id": r["rig_id"]}


def rig_alignment():
    """The frozen W102 rig alignment A (canonical body axes -> BaseRig armature axes), from the existing rig FK
    calibration (Production ``retarget.framepose_fk``; no S0 model, cache or torso decoder involved)."""
    from retarget.framepose_fk import derive_rig_alignment, load_rig_fk_calibration
    from retarget.framepose_target_rest import load_target_rest_pose
    al = derive_rig_alignment(load_target_rest_pose(REST_JSON), load_rig_fk_calibration(CALIBRATION))
    return np.asarray(al, float), xyzw_to_matrix(np.asarray(al, float))


def armature_fk(rig, basis):
    """basis: bone -> (T,3,3) local rotation (missing = identity).  Returns armature-space pose rotation and head/tail
    positions (object-relative, armature units) per bone, (T,...)."""
    T = len(next(iter(basis.values())))
    P, H, Tl = {}, {}, {}
    for n in rig["order"]:
        b = rig["bones"][n]
        Bm = basis.get(n, np.broadcast_to(np.eye(3), (T, 3, 3)))
        if b["parent"] is None:
            P[n] = b["R"] @ Bm
            H[n] = np.broadcast_to(b["head"], (T, 3)).copy()
        else:
            p = rig["bones"][b["parent"]]
            frame = P[b["parent"]] @ p["R"].T
            P[n] = frame @ b["R"] @ Bm
            H[n] = H[b["parent"]] + np.einsum("tij,j->ti", frame, b["head"] - p["head"])
        Tl[n] = H[n] + P[n][:, :, 1] * b["len"]
    return P, H, Tl


def minimal_rotation(u, v):
    """(T,3) unit u -> unit v, swing-only."""
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    ax = np.cross(u, v)
    s = np.linalg.norm(ax, axis=-1)
    c = np.clip(np.einsum("ti,ti->t", u, v), -1, 1)
    ang = np.arctan2(s, c)
    k = np.divide(ax, s[:, None], out=np.zeros_like(ax), where=s[:, None] > 1e-12)
    return HS.rotvec_to_matrix(k * ang[:, None])


def native_pelvis_relative(state, A):
    """Q_k for all 24 SMPL joints in armature axes: (T,24,3,3)."""
    G = state["global_rotation_cv"]
    rel = np.swapaxes(G[:, :1], -1, -2) @ G
    S = HS.SMPL_BODY
    return A @ S.T @ rel @ S @ A.T


def object_quaternion(state, A):
    Rp = HS.body_frame_canonical(state["root_orientation_cv"])
    return A @ Rp @ A.T


# Rest correspondence secondary axes.  Limb chains: the hinge (flexion) axis.  Target: the BaseRig's own rest bend plane
# n = y_proximal x y_distal (elbow rest bend 39 deg toward the front; knee 5 deg toward the back).  Source: the SMPL
# joint-frame flexion axis (SMPL joint frames coincide with the model axes at rest): knee +x (positive rotation moves the
# shank backward), left elbow -y and right elbow +y (positive rotation moves the forearm forward).  Other bones: the
# anatomical forward axis (up when the bone itself points mostly forward).  Axes in SMPL rest coordinates: +x left,
# +y up, +z front; in armature coordinates (BaseRig): +x left, -y front, +z up.
LIMB_CHAINS = {"upperarm_l": ("upperarm_l", "lowerarm_l", (0, -1, 0)), "lowerarm_l": ("upperarm_l", "lowerarm_l", (0, -1, 0)),
               "upperarm_r": ("upperarm_r", "lowerarm_r", (0, 1, 0)), "lowerarm_r": ("upperarm_r", "lowerarm_r", (0, 1, 0)),
               "thigh_l": ("thigh_l", "calf_l", (1, 0, 0)), "calf_l": ("thigh_l", "calf_l", (1, 0, 0)),
               "thigh_r": ("thigh_r", "calf_r", (1, 0, 0)), "calf_r": ("thigh_r", "calf_r", (1, 0, 0))}
SMPL_FRONT, SMPL_UP = np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])
RIG_FRONT, RIG_UP = np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def two_vector_rotation(y_from, h_from, y_to, h_to):
    """Rotation D with D y_from = y_to and D h_from(perp) = h_to(perp); (T,3) inputs (or broadcastable)."""
    def frame(y, h):
        y = _unit(y)
        h = _unit(h - np.einsum("...i,...i->...", h, y)[..., None] * y)
        return np.stack([y, h, np.cross(y, h)], axis=-1)
    return frame(y_to, h_to) @ np.swapaxes(frame(y_from, h_from), -1, -2)


def rest_correspondence(state, rig, A, bone, k, child):
    """D_b (T,3,3): maps the BaseRig rest frame of ``bone`` onto the SMPL rest frame of segment k (armature axes)."""
    T = len(state["rest_offsets_m"])
    if child is None:
        return np.broadcast_to(np.eye(3), (T, 3, 3)).copy()
    M = A @ HS.SMPL_BODY.T
    y_rig = np.broadcast_to(rig["bones"][bone]["R"][:, 1], (T, 3))
    r_s = np.einsum("ij,tj->ti", M, state["rest_offsets_m"][:, child])
    if bone in LIMB_CHAINS:
        prox, dist, axis = LIMB_CHAINS[bone]
        n_rig = np.broadcast_to(np.cross(rig["bones"][prox]["R"][:, 1], rig["bones"][dist]["R"][:, 1]), (T, 3))
        n_s = np.broadcast_to(M @ np.asarray(axis, float), (T, 3))
        return two_vector_rotation(y_rig, n_rig, r_s, n_s)
    use_up = abs(float(_unit(rig["bones"][bone]["R"][:, 1]) @ RIG_FRONT)) > 0.7
    h_rig, h_s = (RIG_UP, M @ SMPL_UP) if use_up else (RIG_FRONT, M @ SMPL_FRONT)
    return two_vector_rotation(y_rig, np.broadcast_to(h_rig, (T, 3)), r_s, np.broadcast_to(h_s, (T, 3)))


def transfer(state, rig, A, mapping=MATCHED, continuity=True):
    """Returns channel -> (T,4) xyzw values plus diagnostics (desired world W, rest correspondence D)."""
    Q = native_pelvis_relative(state, A)
    T = len(Q)
    W, D = {}, {}
    for bone, (k, child) in mapping.items():
        Rr = np.broadcast_to(rig["bones"][bone]["R"], (T, 3, 3))
        D[bone] = rest_correspondence(state, rig, A, bone, k, child)
        W[bone] = Q[:, k] @ D[bone] @ Rr
    basis = {}
    pose = {}
    for n in rig["order"]:
        b = rig["bones"][n]
        par = b["parent"]
        parent_pose = pose.get(par) if par is not None else None
        if n in W:
            if par is None:
                basis[n] = np.swapaxes(b["R"], -1, -2) @ W[n]
            else:
                pr = rig["bones"][par]["R"]
                basis[n] = b["R"].T @ pr @ np.swapaxes(parent_pose, -1, -2) @ W[n]
        else:
            basis[n] = np.broadcast_to(np.eye(3), (T, 3, 3)).copy()
        pose[n] = (b["R"] @ basis[n]) if par is None else (parent_pose @ rig["bones"][par]["R"].T @ b["R"] @ basis[n])
    values = {"__object__": quat_xyzw(object_quaternion(state, A), continuity)}
    for bone in mapping:
        values[bone] = quat_xyzw(basis[bone], continuity)
    return values, {"W": W, "D": D, "basis": basis}


def quat_xyzw(R, continuity=True):
    q = HS.matrix_to_quat_wxyz(R)
    if continuity:
        for t in range(1, len(q)):
            if np.dot(q[t], q[t - 1]) < 0:
                q[t] = -q[t]
    return q[:, [1, 2, 3, 0]]


def xyzw_to_matrix(q):
    q = np.asarray(q, float)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def values_to_basis(values, channels):
    return {c: xyzw_to_matrix(np.asarray(values[c], float)) for c in channels if c != "__object__"}


def swing_twist(R_ref, R, axis_col=1):
    """Decompose E = R_ref^T R into swing (direction change of the bone axis) and twist about the bone axis.
    Returns (direction_deg, twist_deg signed, full_deg)."""
    E = np.swapaxes(R_ref, -1, -2) @ R
    q = HS.matrix_to_quat_wxyz(E)
    tw = 2 * np.degrees(np.arctan2(q[..., 1 + axis_col], q[..., 0]))
    tw = (tw + 180) % 360 - 180
    a = R_ref[..., :, axis_col]
    b = R[..., :, axis_col]
    direction = np.degrees(np.arccos(np.clip(np.einsum("...i,...i->...", a, b), -1, 1)))
    return direction, tw, HS.geodesic_deg(R_ref, R)
