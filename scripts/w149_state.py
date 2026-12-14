"""W149 experimental Human Motion State (isolated; NOT the Production MotionGraph schema) and the frozen-WHAM adapter.

The state keeps the verified HMR model's native anatomical output without re-deriving it from joint positions:

  * native parent-relative SMPL rotations (23 local joints, rest frame = identity, SMPL model axes) and the native root
    global orientation (OpenCV camera axes, WHAM camera-local condition), plus derived global rotations;
  * the SMPL kinematic tree, joint names and order, the body-model identity and per-frame shape coefficients;
  * native-FK joint positions (24 SMPL joints, metres) and the per-frame rest skeleton implied by the shape;
  * WHAM's nominal camera-relative translation, labelled as NOMINAL (not verified world root motion);
  * per-field status flags that separate AVAILABLE / NUMERICALLY_VALID / OBSERVED-vs-INFERRED / VERIFIED / CALIBRATED.

Nothing here fabricates reliability: WHAM provides no per-joint or per-frame confidence, so ``calibrated_confidence`` is
UNAVAILABLE and every joint is INFERRED_BY_MODEL.  Only numpy is needed to read, validate and run FK on a saved state;
``from_wham_track`` (adapter) additionally needs the licensed SMPL model through ``smplx`` and runs on the private
research server only.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SCHEMA = "animcv_w149_human_motion_state_v1"
SMPL_PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)
SMPL_NAMES = ("pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle", "right_ankle",
              "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head", "left_shoulder",
              "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hand", "right_hand")
SMPL_MODEL_SHA256 = "98e65c74ad9b998783132f00880d1025a8d64b158e040e6ef13a557e5098bc42"  # W146A recovered neutral v1.0.0
CV_TO_CANON = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])  # OpenCV camera -> AnimCV canonical camera
SMPL_BODY = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])    # W94/W98 body axes in SMPL rest axes
SMPL24_TO_17 = (0, 1, 4, 7, 2, 5, 8, 3, 9, 12, 15, 16, 18, 20, 17, 19, 21)

# Per-field status (declared, not measured confidence).
FIELD_STATUS = {
    "source_frame": {"available": True, "kind": "IDENTITY", "verified": "source video SHA-256 + frame index"},
    "local_rotation": {"available": True, "kind": "INFERRED_BY_MODEL", "verified": "NOT_INDEPENDENTLY_VERIFIED_ON_S1",
                       "convention": "SMPL parent-relative, rest = identity, SMPL model axes, rotation matrices"},
    "root_orientation": {"available": True, "kind": "INFERRED_BY_MODEL", "verified": "NOT_INDEPENDENTLY_VERIFIED_ON_S1",
                         "convention": "SMPL global_orient in the OpenCV axes of WHAM's nominal camera (run_global=False)"},
    "global_rotation": {"available": True, "kind": "DERIVED", "verified": "derived from local + root by the SMPL tree"},
    "joints24_camera_m": {"available": True, "kind": "DERIVED_BY_NATIVE_FK", "verified": "native SMPL FK of the state"},
    "rest_offsets_m": {"available": True, "kind": "DERIVED_FROM_SHAPE", "verified": "SMPL J_regressor on shaped template"},
    "shape_betas": {"available": True, "kind": "INFERRED_BY_MODEL", "verified": "NOT_INDEPENDENTLY_VERIFIED",
                    "note": "retained as source information; target rig proportions are NOT changed"},
    "nominal_camera_translation_m": {"available": True, "kind": "INFERRED_BY_MODEL",
                                     "verified": "NOMINAL_INTRINSICS_UNVERIFIED; NOT world root motion"},
    "per_joint_confidence": {"available": False, "kind": "UNAVAILABLE", "note": "WHAM outputs none; not fabricated"},
    "per_frame_confidence": {"available": False, "kind": "UNAVAILABLE", "note": "W146A pelvis_valid was a constant True"},
    "visibility": {"available": False, "kind": "UNAVAILABLE", "note": "no per-joint visibility in WHAM output"},
    "world_root_motion": {"available": False, "kind": "UNAVAILABLE", "note": "run_global=False; camera-local only"},
    "subject_identity": {"available": True, "kind": "UPSTREAM_TRACK_ID", "verified": "TRACK_CONTINUITY_UNVERIFIED"},
    "calibrated_confidence": {"available": False, "kind": "UNAVAILABLE"},
}


# ---------------------------------------------------------------------------------------------------- rotations ---
def rotvec_to_matrix(rv):
    rv = np.asarray(rv, float)
    th = np.linalg.norm(rv, axis=-1, keepdims=True)
    k = np.divide(rv, th, out=np.zeros_like(rv), where=th > 0)
    K = np.zeros(rv.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -k[..., 2], k[..., 1], k[..., 2]
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 0], -k[..., 1], k[..., 0]
    s, c = np.sin(th)[..., None], np.cos(th)[..., None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def matrix_to_rotvec(R):
    R = np.asarray(R, float)
    q = matrix_to_quat_wxyz(R)
    w = np.clip(q[..., 0], -1, 1)
    v = q[..., 1:]
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    ang = 2 * np.arctan2(n[..., 0], w)[..., None]
    return np.divide(v * ang, n, out=np.zeros_like(v), where=n > 1e-15)


def matrix_to_quat_wxyz(R):
    """Robust (Shepperd) conversion, w >= 0."""
    R = np.asarray(R, float)
    flat = R.reshape(-1, 3, 3)
    out = np.zeros((len(flat), 4))
    for i, m in enumerate(flat):
        if not np.isfinite(m).all():
            out[i] = np.nan
            continue
        t = np.trace(m)
        if t > 0:
            s = np.sqrt(t + 1.0) * 2
            out[i] = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
            out[i] = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        elif m[1, 1] > m[2, 2]:
            s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
            out[i] = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
        else:
            s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
            out[i] = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
        if out[i, 0] < 0:
            out[i] = -out[i]
        out[i] /= np.linalg.norm(out[i])
    return out.reshape(R.shape[:-2] + (4,))


# Generic SMPL-like rest skeleton for synthetic tests (hand-authored, rounded; NOT derived from the licensed model).
# Offsets child - parent in SMPL rest axes (+x left, +y up, +z front), metres.
GENERIC_REST_OFFSETS = np.array([
    [0, 0, 0], [0.07, -0.09, 0], [-0.07, -0.09, 0], [0, 0.11, -0.02], [0.03, -0.39, 0], [-0.03, -0.39, 0],
    [0, 0.13, 0.01], [-0.01, -0.42, -0.04], [0.01, -0.42, -0.04], [0, 0.05, 0.02], [0.02, -0.05, 0.12],
    [-0.02, -0.05, 0.12], [0, 0.22, -0.04], [0.08, 0.12, -0.01], [-0.08, 0.12, -0.01], [0, 0.07, 0.05],
    [0.12, 0.04, -0.02], [-0.12, 0.04, -0.02], [0.26, 0, -0.01], [-0.26, 0, -0.01], [0.26, 0, 0], [-0.26, 0, 0],
    [0.09, -0.01, -0.01], [-0.09, -0.01, -0.01]], float)


def geodesic_deg(R1, R2):
    R = np.swapaxes(np.asarray(R1, float), -1, -2) @ np.asarray(R2, float)
    c = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(c))


def orthonormal_error(R):
    R = np.asarray(R, float)
    return float(np.abs(np.swapaxes(R, -1, -2) @ R - np.eye(3)).max()), float(np.abs(np.linalg.det(R) - 1).max())


# ---------------------------------------------------------------------------------------------------- kinematics ---
def globals_from_locals(root, local23):
    """root (T,3,3), local23 (T,23,3,3) -> global (T,24,3,3) in the root's axes."""
    T = len(root)
    G = np.zeros((T, 24, 3, 3))
    G[:, 0] = root
    for k in range(1, 24):
        G[:, k] = G[:, SMPL_PARENTS[k]] @ local23[:, k - 1]
    return G


def locals_from_globals(G):
    L = np.zeros((len(G), 23, 3, 3))
    for k in range(1, 24):
        L[:, k - 1] = np.swapaxes(G[:, SMPL_PARENTS[k]], -1, -2) @ G[:, k]
    return L


def fk_positions(G, rest_offsets, root_position):
    """Native SMPL skeleton FK (rotation of each joint frame applied to its rest child offset).
    rest_offsets (T,24,3): rest joint minus rest parent joint (row 0 = rest pelvis position); root_position (T,3)."""
    T = len(G)
    J = np.zeros((T, 24, 3))
    J[:, 0] = root_position
    for k in range(1, 24):
        p = SMPL_PARENTS[k]
        J[:, k] = J[:, p] + np.einsum("tij,tj->ti", G[:, p], rest_offsets[:, k])
    return J


# ---------------------------------------------------------------------------------------------------- the state ---
def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def make_state(*, source, subject, frames, fps, root_cv, local23, betas, rest_joints, joints24_cv, translation_cv,
               provenance):
    """Assemble the state (all arrays float64).  rest_joints (T,24,3): shaped rest joints (pelvis-relative)."""
    frames = np.asarray(frames, int)
    rest_offsets = np.asarray(rest_joints, float).copy()
    rest_offsets[:, 1:] = rest_joints[:, 1:] - rest_joints[:, list(SMPL_PARENTS[1:])]
    arrays = {
        "source_frame": frames, "source_time_s": frames / float(fps),
        "root_orientation_cv": np.asarray(root_cv, float), "local_rotation": np.asarray(local23, float),
        "global_rotation_cv": globals_from_locals(np.asarray(root_cv, float), np.asarray(local23, float)),
        "shape_betas": np.asarray(betas, float), "rest_joints_m": np.asarray(rest_joints, float),
        "rest_offsets_m": rest_offsets, "joints24_camera_cv_m": np.asarray(joints24_cv, float),
        "nominal_camera_translation_cv_m": np.asarray(translation_cv, float)}
    num = numerical_validity(arrays)
    meta = {"schema": SCHEMA, "source": source, "subject": subject, "fps": float(fps), "frames": int(len(frames)),
            "skeleton": {"body_model": "SMPL v1.0.0 neutral (licensed; not distributed)", "body_model_sha256": SMPL_MODEL_SHA256,
                         "joint_names": list(SMPL_NAMES), "parents": list(SMPL_PARENTS), "units": "metres",
                         "rest_frame": "all joint frames identity in SMPL model axes (T-pose)"},
            "coordinates": {"camera": "OpenCV (x right, y down, z forward) of WHAM's nominal camera",
                            "canonical": "AnimCV canonical camera X right, Y depth away, Z up = CV_TO_CANON @ x_cv",
                            "body_axes": "W94/W98 SMPL_BODY columns"},
            "field_status": FIELD_STATUS, "numerical_validity": num, "provenance": provenance}
    return meta, arrays


def numerical_validity(a):
    G = a["global_rotation_cv"]
    finite = {k: bool(np.isfinite(v).all()) for k, v in a.items() if np.issubdtype(np.asarray(v).dtype, np.floating)}
    oe, de = orthonormal_error(np.concatenate([a["local_rotation"].reshape(-1, 3, 3), G.reshape(-1, 3, 3)]))
    return {"all_finite": all(finite.values()), "finite": finite, "rotation_orthonormal_max_abs": oe,
            "rotation_det_minus_1_max_abs": de, "per_frame_numerically_valid": int(np.isfinite(G).all(axis=(1, 2, 3)).sum())}


def save(path_stem: Path, meta, arrays):
    path_stem = Path(path_stem)
    np.savez(path_stem.with_suffix(".npz"), **arrays)
    meta = dict(meta)
    meta["arrays_sha256"] = sha256_bytes(path_stem.with_suffix(".npz").read_bytes())
    path_stem.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    return meta


def load(path_stem: Path):
    path_stem = Path(path_stem)
    meta = json.loads(path_stem.with_suffix(".json").read_text())
    if sha256_bytes(path_stem.with_suffix(".npz").read_bytes()) != meta["arrays_sha256"]:
        raise ValueError("state arrays do not match the recorded SHA-256")
    with np.load(path_stem.with_suffix(".npz")) as z:
        arrays = {k: z[k] for k in z.files}
    return meta, arrays


def body_frame_canonical(root_cv):
    """W98 Rp (canonical camera axes, body columns) from the native root: used identically by B and C."""
    return CV_TO_CANON @ np.asarray(root_cv, float) @ SMPL_BODY


def canonical_joints17(joints24_cv):
    j = np.asarray(joints24_cv, float)[..., SMPL24_TO_17, :] @ CV_TO_CANON.T
    return j - j[..., :1, :]


# ---------------------------------------------------------------------------------------------------- adapter -----
def shaped_rest_joints(model, betas):
    """Rest (zero-pose) SMPL joints for per-frame betas via the licensed model (pelvis-relative)."""
    import torch
    out = []
    with torch.no_grad():
        for chunk in np.array_split(np.asarray(betas, np.float32), max(1, int(np.ceil(len(betas) / 64)))):
            r = model(global_orient=torch.zeros(len(chunk), 3), body_pose=torch.zeros(len(chunk), 69),
                      betas=torch.as_tensor(chunk))
            j = r.joints[:, :24].numpy().astype(float)
            out.append(j - j[:, :1])
    return np.concatenate(out)


def smpl_fk_joints(model, pose72, betas):
    import torch
    out = []
    idx = np.array_split(np.arange(len(pose72)), max(1, int(np.ceil(len(pose72) / 64))))
    with torch.no_grad():
        for ii in idx:
            r = model(global_orient=torch.as_tensor(pose72[ii, :3], dtype=torch.float32),
                      body_pose=torch.as_tensor(pose72[ii, 3:], dtype=torch.float32),
                      betas=torch.as_tensor(np.asarray(betas)[ii], dtype=torch.float32))
            out.append(r.joints[:, :24].numpy().astype(float))
    return np.concatenate(out)


def from_wham_track(track, model, keep_frames, *, source, subject, fps, provenance):
    """WHAM per-track output (frame_ids, pose (N,72) axis-angle, betas (N,10), trans (N,3)) -> state.

    No rotation is re-estimated: locals and root are converted 1:1 from WHAM's axis-angle.  Joint positions are the
    native SMPL FK of the same pose/betas (camera-local, root at WHAM's nominal translation)."""
    frame_ids = np.asarray(track["frame_ids"], int)
    keep = np.isin(frame_ids, keep_frames)
    frames = frame_ids[keep]
    pose = np.asarray(track["pose"], float)[keep]
    betas = np.asarray(track["betas"], float)[keep]
    trans = np.asarray(track["trans"], float)[keep]
    mats = rotvec_to_matrix(pose.reshape(-1, 24, 3))
    rest = shaped_rest_joints(model, betas)
    j24 = smpl_fk_joints(model, pose, betas) + trans[:, None]
    return make_state(source=source, subject=subject, frames=frames, fps=fps, root_cv=mats[:, 0], local23=mats[:, 1:],
                      betas=betas, rest_joints=rest, joints24_cv=j24, translation_cv=trans, provenance=provenance)


def inventory(track_keys):
    """Which native WHAM per-track fields the state preserves, transforms, or omits (with reason)."""
    plan = {"frame_ids": "PRESERVED as source_frame (+ timestamps)",
            "pose": "PRESERVED 1:1 as root_orientation_cv + local_rotation (axis-angle -> matrix, round trip tested)",
            "betas": "PRESERVED as shape_betas (+ derived rest_joints_m / rest_offsets_m)",
            "trans": "PRESERVED as nominal_camera_translation_cv_m (NOMINAL; not world motion)",
            "verts": "OMITTED (6,890 x 3 per frame mesh is a deterministic function of pose + betas + the licensed model)",
            "pose_world": "OMITTED (WHAM global branch; run_global=False in W146A, values unverified)",
            "trans_world": "OMITTED (WHAM global branch; run_global=False in W146A, values unverified)"}
    return {k: plan.get(k, "UNACCOUNTED") for k in sorted(track_keys)}
