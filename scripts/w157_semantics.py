"""W157 semantic / observability contract (numpy only) on the 17-joint FrameBank skeleton, camera frame (OpenCV axes:
x right, y down, z forward), metres.  Shared by every population (WHAM / HMR 2.0b on 3DPW, HMR 2.0b on MPI-INF-3DHP).

Units and errors (unchanged W156 thresholds)
  limb unit   (frame, limb), limbs = left / right arm (shoulder, elbow, wrist), left / right leg (hip, knee, ankle);
              error = mean direction angle of its two segments (deg)
  torso unit  (frame); error = geodesic angle between the hip-based body frames (x = left hip - right hip, y = pelvis -> neck)
  ERRONEOUS >= 30 deg, NORMAL < 15 deg, otherwise intermediate
  motion unit (frame pair t, t + dt, limb): discontinuity = estimator segment-direction change minus reference change
              (deg, mean over the two segments); ERRONEOUS >= 30, NORMAL < 15 (|.|)
Families (oracle flag = the estimator's semantic label decisively differs from a reference label; W156 bands)
  R relation     mid / end joint relative to the limb root in the body frame, 3 axes x {-, 0, +} (5 cm band)  [limb units]
  O orientation  upper / lower-body facing yaw (8 x 45 deg bins, |d| >= 45), pitch (15), twist (20)         [torso units]
  J articulation elbow / knee bend class (30 / 90 deg; |d| >= 30) + left / right limb swap (20 deg margin)    [limb units]
  M motion       limb end-effector displacement over dt in the body frame (static < 3 cm; >= 90 deg or
                 static vs >= 9 cm)                                                                         [motion units]
Observability (GT geometry, detector independent; for analysis only, never a model input)
  a joint is visible when its projection lies inside the image and no capsule of the same or another annotated actor
  lies in front of it: the capsule axis point nearest in the image is within the capsule's projected radius and is
  closer to the camera than the joint by more than (capsule radius + joint radius).  Segments touching the joint are
  not occluders.  Limb unit observable = its 3 joints visible.  Torso unit observable = >= 3 of the 4 shoulder / hip
  joints inside the image and not hidden by another actor (self-occlusion is how orientation is seen).
"""

from __future__ import annotations

import numpy as np

J17 = ("pelvis", "left_hip", "left_knee", "left_ankle", "right_hip", "right_knee", "right_ankle", "spine", "thorax", "neck",
       "head", "left_shoulder", "left_elbow", "left_wrist", "right_shoulder", "right_elbow", "right_wrist")
LIMBS = {"left arm": (11, 12, 13), "right arm": (14, 15, 16), "left leg": (1, 2, 3), "right leg": (4, 5, 6)}
LIMB_NAMES = list(LIMBS)
MIRROR = {0: 1, 1: 0, 2: 3, 3: 2}
SMPL24_TO_17 = (0, 1, 4, 7, 2, 5, 8, 3, 9, 12, 15, 16, 18, 20, 17, 19, 21)   # W93 / W97 GT and HMR adapter
HP17_TO_17 = (14, 11, 12, 13, 8, 9, 10, 15, 1, 1, 16, 5, 6, 7, 2, 3, 4)         # MPI-INF-3DHP test "relevant" order
OP18_TO_17 = {11: 5, 12: 6, 13: 7, 14: 2, 15: 3, 16: 4, 1: 11, 2: 12, 3: 13, 4: 8, 5: 9, 6: 10}   # OpenPose COCO-18 (limbs)
TORSO4 = (11, 14, 1, 4)
PELVIS, NECK, LHIP, RHIP, LSHO, RSHO = 0, 9, 1, 4, 11, 14
FAMILIES = ("R_relation", "O_orientation", "J_articulation", "M_motion")
ERR_DEG, NORMAL_DEG = 30.0, 15.0
BAND = {"place_m": 0.05, "yaw_deg": 45.0, "pitch_deg": 15.0, "twist_deg": 20.0, "bend_cls": (30.0, 90.0), "bend_deg": 30.0,
        "swap_deg": 20.0, "motion_static_m": 0.03, "motion_big_m": 0.09, "motion_angle_deg": 90.0,
        "similar_deg": 20.0, "det_conf": 0.3, "det_conf_strong": 0.5, "gt_det_mismatch": 0.10}
# occluder capsules (joint a, joint b, radius m) and joint radii (m)
SEGMENTS = ((0, 9, 0.13), (1, 4, 0.09), (11, 14, 0.08), (9, 10, 0.10), (11, 12, 0.05), (14, 15, 0.05), (12, 13, 0.04),
            (15, 16, 0.04), (1, 2, 0.08), (4, 5, 0.08), (2, 3, 0.05), (5, 6, 0.05))
JOINT_R = {1: 0.07, 2: 0.05, 3: 0.04, 4: 0.07, 5: 0.05, 6: 0.04, 11: 0.05, 12: 0.04, 13: 0.03, 14: 0.05, 15: 0.04, 16: 0.03}
LIMB_JOINTS = tuple(sorted(JOINT_R))
CONTEXT_S = (-4 / 6, -3 / 6, -2 / 6, -1 / 6, 1 / 6, 2 / 6, 3 / 6, 4 / 6)   # Stage-1 temporal context offsets (s)
EXT_S = 2.0                                                               # clip-extension window (s)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def angle(u, v):
    return np.rad2deg(np.arccos(np.clip((unit(u) * unit(v)).sum(-1), -1.0, 1.0)))


def wrap(d):
    return (d + 180.0) % 360.0 - 180.0


def to17_smpl(j24):
    j = np.asarray(j24, float)[..., SMPL24_TO_17, :]
    return j


def to17_hp(j17hp):
    return np.asarray(j17hp, float)[..., HP17_TO_17, :]


def root_rel(P):
    return P - P[..., :1, :]


def rot_to_ray(ray):
    """Rotation taking the optical axis (0, 0, 1) onto the unit ray (minimal rotation)."""
    r = unit(np.asarray(ray, float))
    z = np.array([0.0, 0.0, 1.0])
    v, c = np.cross(z, r), float(z @ r)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


# ------------------------------------------------------------------------------------------------- frames ---
def frame_from(P, a, b):
    x = unit(P[..., a, :] - P[..., b, :])
    y0 = P[..., NECK, :] - P[..., PELVIS, :]
    y = unit(y0 - (y0 * x).sum(-1, keepdims=True) * x)
    z = np.cross(x, y)
    return np.stack([x, y, z], -1)


def body_frame(P):
    return frame_from(P, LHIP, RHIP)


def upper_frame(P):
    return frame_from(P, LSHO, RSHO)


def geodesic(Ra, Rb):
    R = np.einsum("...ji,...jk->...ik", Ra, Rb)
    tr = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1.0, 1.0)
    return np.rad2deg(np.arccos(tr))


def segs(P):
    """(..., 4, 2, 3) the two segment vectors of each limb."""
    return np.stack([np.stack([P[..., m, :] - P[..., r, :], P[..., e, :] - P[..., m, :]], -2) for r, m, e in LIMBS.values()], -3)


def body_segs(P):
    """Limb segments in the body frame (orientation-invariant articulation)."""
    return np.einsum("...ji,...ksj->...ksi", body_frame(P), segs(P))


# ------------------------------------------------------------------------------------------------- errors ---
def limb_error(Pe, Pg):
    return angle(segs(Pe), segs(Pg)).mean(-1)


def limb_error_swapped(Pe, Pg):
    sg = segs(Pg)[..., [MIRROR[k] for k in range(4)], :, :]
    return angle(segs(Pe), sg).mean(-1)


def torso_error(Pe, Pg):
    return geodesic(body_frame(Pe), body_frame(Pg))


def status(err):
    return np.where(err >= ERR_DEG, 1, np.where(err < NORMAL_DEG, 0, -1))


def seg_change(P0, P1):
    """(..., 4) mean segment-direction change between two frames (deg, camera frame)."""
    return angle(segs(P0), segs(P1)).mean(-1)


def discontinuity(Pe0, Pe1, Pg0, Pg1):
    return seg_change(Pe0, Pe1) - seg_change(Pg0, Pg1)


def mstatus(d):
    return np.where(d >= ERR_DEG, 1, np.where(np.abs(d) < NORMAL_DEG, 0, -1))


# ----------------------------------------------------------------------------------------------- families ---
def sign3(v, band):
    return np.where(v >= band, 1, np.where(v <= -band, -1, 0))


def placement(P):
    R = body_frame(P)
    out = []
    for r, m, e in LIMBS.values():
        out.append(np.stack([np.einsum("...ji,...j->...i", R, P[..., j, :] - P[..., r, :]) for j in (m, e)], -2))
    return np.stack(out, -3)


def r_label(P):
    return sign3(placement(P), BAND["place_m"])


def r_flag_lab(le, lg):
    return ((le * lg) < 0).any(axis=(-1, -2))


def yaw_deg(R):
    z = R[..., :, 2]
    return np.rad2deg(np.arctan2(z[..., 0], -z[..., 2]))


def pitch_deg(R):
    y = R[..., :, 1]
    return np.rad2deg(np.arcsin(np.clip(-y[..., 2], -1, 1)))


def orientation(P):
    U, L = upper_frame(P), body_frame(P)
    yu, yl = yaw_deg(U), yaw_deg(L)
    return np.stack([yu, yl, pitch_deg(L), wrap(yu - yl)], -1)


def yaw_bin(y):
    return np.floor(((y + 22.5) % 360.0) / 45.0).astype(int)


def o_flag_lab(oe, og):
    f = np.zeros(oe.shape[:-1], bool)
    for k in (0, 1):
        f |= (yaw_bin(oe[..., k]) != yaw_bin(og[..., k])) & (np.abs(wrap(oe[..., k] - og[..., k])) >= BAND["yaw_deg"])
    f |= (sign3(oe[..., 2], BAND["pitch_deg"]) * sign3(og[..., 2], BAND["pitch_deg"])) < 0
    f |= (sign3(oe[..., 3], BAND["twist_deg"]) * sign3(og[..., 3], BAND["twist_deg"])) < 0
    return f


def bend(P):
    return np.stack([180.0 - angle(P[..., r, :] - P[..., m, :], P[..., e, :] - P[..., m, :]) for r, m, e in LIMBS.values()], -1)


def bend_cls(b):
    lo, hi = BAND["bend_cls"]
    return np.where(b < lo, 0, np.where(b < hi, 1, 2))


def j_flag_lab(be, bg):
    return (bend_cls(be) != bend_cls(bg)) & (np.abs(be - bg) >= BAND["bend_deg"])


def swap_flag(Pe, Pg):
    e, es = limb_error(Pe, Pg), limb_error_swapped(Pe, Pg)
    a = (e[..., 0] + e[..., 1]) - (es[..., 0] + es[..., 1])
    l = (e[..., 2] + e[..., 3]) - (es[..., 2] + es[..., 3])
    return np.stack([a, a, l, l], -1) >= 2 * BAND["swap_deg"]


def end_body(P):
    R = body_frame(P)
    return np.stack([np.einsum("...ji,...j->...i", R, P[..., e, :] - P[..., 0, :]) for _, _, e in LIMBS.values()], -2)


def m_flag(De, Dg):
    """De / Dg (..., 4, 3) end-effector displacement in the body frame."""
    mw, mg = np.linalg.norm(De, axis=-1), np.linalg.norm(Dg, axis=-1)
    st, big = BAND["motion_static_m"], BAND["motion_big_m"]
    both = (mw >= st) & (mg >= st) & (angle(De, Dg) >= BAND["motion_angle_deg"])
    one = ((mw < st) & (mg >= big)) | ((mg < st) & (mw >= big))
    return both | one


# ---------------------------------------------------------------------------------------------- observation ---
def project(P, K):
    return np.stack([K[0, 0] * P[..., 0] / P[..., 2] + K[0, 2], K[1, 1] * P[..., 1] / P[..., 2] + K[1, 2]], -1)


def joint_visible(P_self, P_others, K, size):
    """P_self (T, 17, 3) absolute camera-frame joints of the target actor; P_others list of (T, 17, 3) (nan = absent);
    size (W, H).  -> visible (T, 17) for the limb joints (others False), inside (T, 17), hidden_by_other (T, 17)."""
    T = P_self.shape[0]
    W, H = size
    uv = project(P_self, K)
    inside = (P_self[..., 2] > 0.1) & (uv[..., 0] >= 0) & (uv[..., 0] < W) & (uv[..., 1] >= 0) & (uv[..., 1] < H)
    hid_self = np.zeros((T, 17), bool)
    hid_other = np.zeros((T, 17), bool)
    f = 0.5 * (K[0, 0] + K[1, 1])
    for owner, Q in [("self", P_self)] + [("other", O) for O in P_others]:
        for a, b, rad in SEGMENTS:
            A, B = Q[:, a], Q[:, b]
            ua, ub = project(A, K), project(B, K)
            ok_seg = np.isfinite(A).all(-1) & np.isfinite(B).all(-1) & (A[:, 2] > 0.1) & (B[:, 2] > 0.1)
            d2 = ub - ua
            for j in LIMB_JOINTS:
                if owner == "self" and j in (a, b):
                    continue
                p = uv[:, j]
                t = np.clip(((p - ua) * d2).sum(-1) / np.maximum((d2 * d2).sum(-1), 1e-9), 0, 1)
                q2 = ua + t[:, None] * d2
                Qz = A[:, 2] + t * (B[:, 2] - A[:, 2])
                rpx = f * rad / np.maximum(Qz, 1e-3)
                hit = ok_seg & (np.linalg.norm(p - q2, axis=-1) < rpx) & (Qz < P_self[:, j, 2] - (rad + JOINT_R[j]))
                if owner == "self":
                    hid_self[:, j] |= hit
                else:
                    hid_other[:, j] |= hit
    vis = inside & ~hid_self & ~hid_other
    lim = np.zeros(17, bool)
    lim[list(LIMB_JOINTS)] = True
    return vis & lim, inside, hid_other


def limb_observable(vis):
    return np.stack([vis[..., list(j)].all(-1) for j in LIMBS.values()], -1)


def torso_observable(inside, hid_other):
    ok = inside[..., list(TORSO4)] & ~hid_other[..., list(TORSO4)]
    return ok.sum(-1) >= 3


def det_limb(det17, conf):
    """det17 (T, 17, 3) detector (x, y, conf) in pixels, limb joints filled -> (T, 4) all three joints >= conf."""
    return np.stack([(det17[..., list(j), 2] >= conf).all(-1) for j in LIMBS.values()], -1)


def gt_det_mismatch(uv, det17, scale):
    """(T, 4) a confidently detected limb joint lies farther than band * person scale (px) from the GT projection."""
    out = []
    for j in LIMBS.values():
        d = np.linalg.norm(uv[..., list(j), :] - det17[..., list(j), :2], axis=-1)
        c = det17[..., list(j), 2] >= BAND["det_conf_strong"]
        out.append(((d > BAND["gt_det_mismatch"] * scale[..., None]) & c).any(-1))
    return np.stack(out, -1)


# ------------------------------------------------------------------------------------------ temporal classes ---
def temporal_class(center_obs, center_D, ev_obs, ev_similar, ext_obs):
    """Per erroneous unit: 'D' reference uncertain, 'A' observable in the centre frame, 'B' a context frame (declared
    offsets) has the unit observable with a reference configuration within 20 deg of the centre, 'C_ext' no such context
    frame but an observable similar frame within +-2 s, 'C' none.  ev_* (..., K) over the context offsets."""
    b = (ev_obs & ev_similar).any(-1)
    return np.where(center_D, "D", np.where(center_obs, "A", np.where(b, "B", np.where(ext_obs, "C_ext", "C"))))


def episodes(frames_s, keys, gap_s=0.5):
    """Single-linkage grouping of erroneous samples: same key (population, sequence, actor, unit) and <= gap_s apart.
    frames_s (n,) times in seconds, keys (n,) hashable -> episode id per sample."""
    order = sorted(range(len(keys)), key=lambda i: (str(keys[i]), frames_s[i]))
    eid = np.full(len(keys), -1)
    cur, last_k, last_t = -1, None, None
    for i in order:
        if keys[i] != last_k or frames_s[i] - last_t > gap_s + 1e-9:
            cur += 1
        eid[i] = cur
        last_k, last_t = keys[i], frames_s[i]
    return eid


def detection(flag, st, extra=None):
    flag = np.asarray(flag, bool)
    st = np.asarray(st)
    err, nor = st == 1, st == 0
    return {"units": int(flag.size), "erroneous": int(err.sum()), "normal": int(nor.sum()), "flagged": int(flag.sum()),
            "precision": float((flag & err).sum() / flag.sum()) if flag.sum() else None,
            "precision_vs_normal": float((flag & err).sum() / (flag & (err | nor)).sum()) if (flag & (err | nor)).sum() else None,
            "recall": float((flag & err).sum() / err.sum()) if err.sum() else None,
            "fp_rate": float((flag & nor).sum() / nor.sum()) if nor.sum() else None,
            "base_rate": float(err.mean()) if flag.size else None}
