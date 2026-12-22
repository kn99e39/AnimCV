"""W156 semantic contract (numpy only): reconstruction-error units, candidate semantic capability families, oracle flags,
observability and GT-observation agreement on root-relative camera-frame SMPL-24 joints.

Joints P (..., 24, 3) are root-relative, camera frame (OpenCV: x right, y down, z forward), from
``w152_geometry.fk_rr(local, rest)`` of the WHAM hypothesis or of the 3DPW reference.

Units
  limb unit  (frame, limb) for the four limbs: left / right arm (shoulder, elbow, wrist), left / right leg (hip, knee, ankle)
  torso unit (frame) for the global upper / lower body orientation
Reconstruction error of a unit (WHAM vs reference, same camera frame)
  limb  : mean angle of its two segments (root->mid, mid->end) in degrees
  torso : geodesic angle between the two hip-based body frames in degrees
  ERRONEOUS >= 30 deg, NORMAL < 15 deg, between = intermediate (neither counted as an error nor as a normal unit)
Candidate families (semantic label of each skeleton; ORACLE flag = WHAM label decisively differs from the reference label)
  F1 placement    limb mid / end joint relative to its root joint in the skeleton's own body frame, 3 axes x {-, 0, +} (5 cm band);
                  flag = an axis where the two labels have opposite non-zero signs
  F2 orientation  upper-body (shoulder) and lower-body (hip) facing yaw in the camera (8 x 45 deg bins), torso pitch toward /
                  away from the camera (+-15 deg) and upper-lower twist (+-20 deg); flag = facing bins differ with |d yaw| >= 45 deg,
                  or pitch / twist with opposite decisive signs
  F3 articulation elbow / knee bend class (straight < 30, bent 30-90, strongly bent >= 90 deg); flag = classes differ with
                  |d bend| >= 30 deg; plus left / right limb swap (mirror match better by >= 20 deg) flags both limbs of the pair
  F4 support / contact  not computable from the paired arrays (no root translation / ground) -> reported as not evaluated
  F5 motion direction   limb end-effector displacement over 8 frames in the body frame; static < 3 cm; flag = both moving and
                  angle >= 90 deg, or one static and the other >= 9 cm
"""

from __future__ import annotations

import numpy as np

PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)
LIMBS = {"left arm": (16, 18, 20), "right arm": (17, 19, 21), "left leg": (1, 4, 7), "right leg": (2, 5, 8)}
LIMB_NAMES = list(LIMBS)
MIRROR = {0: 1, 1: 0, 2: 3, 3: 2}
SMPL_TO_COCO = {16: 5, 17: 6, 18: 7, 19: 8, 20: 9, 21: 10, 1: 11, 2: 12, 4: 13, 5: 14, 7: 15, 8: 16}
TORSO_COCO = (5, 6, 11, 12)
FAMILIES = ("F1_placement", "F2_orientation", "F3_articulation", "F5_motion")
NOT_EVALUATED = {"F4_support_contact": "no root translation, ground plane or contact annotation in the paired WHAM / 3DPW arrays; "
                                       "a contact label would need world-frame trajectories that the census does not have"}
ERR_DEG, NORMAL_DEG = 30.0, 15.0
BAND = {"place_m": 0.05, "yaw_deg": 45.0, "pitch_deg": 15.0, "twist_deg": 20.0, "bend_cls": (30.0, 90.0), "bend_deg": 30.0,
        "swap_deg": 20.0, "motion_static_m": 0.03, "motion_big_m": 0.09, "motion_angle_deg": 90.0, "motion_dt": 8,
        "kp_conf": 0.5, "crop_inside": 0.9, "gt_obs_agree": 0.15}


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def angle(u, v):
    return np.rad2deg(np.arccos(np.clip((unit(u) * unit(v)).sum(-1), -1.0, 1.0)))


def frame_from(P, a, b):
    """Columns x (subject-left, joint a minus joint b), y (up along pelvis->neck), z (front)."""
    x = unit(P[..., a, :] - P[..., b, :])
    y0 = P[..., 12, :] - P[..., 0, :]          # pelvis -> neck (body up, whatever the camera axes)
    y = unit(y0 - (y0 * x).sum(-1, keepdims=True) * x)
    z = np.cross(x, y)
    return np.stack([x, y, z], -1)


def body_frame(P):
    return frame_from(P, 1, 2)


def upper_frame(P):
    return frame_from(P, 16, 17)


def geodesic(Ra, Rb):
    R = np.einsum("...ji,...jk->...ik", Ra, Rb)
    tr = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1.0, 1.0)
    return np.rad2deg(np.arccos(tr))


# --------------------------------------------------------------------------------------------- errors ---
def limb_error(Pw, Pg):
    """(..., 4) mean segment-direction angle (deg) per limb."""
    out = []
    for r, m, e in LIMBS.values():
        out.append(0.5 * (angle(Pw[..., m, :] - Pw[..., r, :], Pg[..., m, :] - Pg[..., r, :])
                          + angle(Pw[..., e, :] - Pw[..., m, :], Pg[..., e, :] - Pg[..., m, :])))
    return np.stack(out, -1)


def limb_error_swapped(Pw, Pg):
    """(..., 4) error of WHAM limb k against the reference's mirror limb."""
    out = []
    names = LIMB_NAMES
    for k, (r, m, e) in enumerate(LIMBS.values()):
        r2, m2, e2 = LIMBS[names[MIRROR[k]]]
        out.append(0.5 * (angle(Pw[..., m, :] - Pw[..., r, :], Pg[..., m2, :] - Pg[..., r2, :])
                          + angle(Pw[..., e, :] - Pw[..., m, :], Pg[..., e2, :] - Pg[..., m2, :])))
    return np.stack(out, -1)


def torso_error(Pw, Pg):
    return geodesic(body_frame(Pw), body_frame(Pg))


def end_error_mm(Pw, Pg):
    """(..., 4) limb end-effector position error (mm) after aligning the limb root joint."""
    out = []
    for r, m, e in LIMBS.values():
        out.append(1000 * np.linalg.norm((Pw[..., e, :] - Pw[..., r, :]) - (Pg[..., e, :] - Pg[..., r, :]), axis=-1))
    return np.stack(out, -1)


def status(err):
    """1 erroneous, 0 normal, -1 intermediate."""
    return np.where(err >= ERR_DEG, 1, np.where(err < NORMAL_DEG, 0, -1))


# ------------------------------------------------------------------------------------------- families ---
def placement(P):
    """(..., 4, 2, 3) mid / end joint relative to the limb root in the body frame (m)."""
    R = body_frame(P)
    out = []
    for r, m, e in LIMBS.values():
        out.append(np.stack([np.einsum("...ji,...j->...i", R, P[..., j, :] - P[..., r, :]) for j in (m, e)], -2))
    return np.stack(out, -3)


def sign3(v, band):
    return np.where(v >= band, 1, np.where(v <= -band, -1, 0))


def f1_flag(Pw, Pg):
    a, b = sign3(placement(Pw), BAND["place_m"]), sign3(placement(Pg), BAND["place_m"])
    return ((a * b) < 0).any(axis=(-1, -2))


def yaw_deg(R):
    z = R[..., :, 2]
    return np.rad2deg(np.arctan2(z[..., 0], -z[..., 2]))         # 0 = facing the camera, + = turned to the image right


def pitch_deg(R):
    y = R[..., :, 1]                                              # up vector, camera frame (y down)
    return np.rad2deg(np.arcsin(np.clip(-y[..., 2], -1, 1)))       # + = top of the torso toward the camera


def wrap(d):
    return (d + 180.0) % 360.0 - 180.0


def orientation(P):
    U, L = upper_frame(P), body_frame(P)
    yu, yl = yaw_deg(U), yaw_deg(L)
    return {"yaw_upper": yu, "yaw_lower": yl, "pitch": pitch_deg(L), "twist": wrap(yu - yl)}


def yaw_bin(y):
    return np.floor(((y + 22.5) % 360.0) / 45.0).astype(int)


def f2_flag(Pw, Pg):
    a, b = orientation(Pw), orientation(Pg)
    f = np.zeros(np.shape(a["pitch"]), bool)
    for k in ("yaw_upper", "yaw_lower"):
        f |= (yaw_bin(a[k]) != yaw_bin(b[k])) & (np.abs(wrap(a[k] - b[k])) >= BAND["yaw_deg"])
    f |= (sign3(a["pitch"], BAND["pitch_deg"]) * sign3(b["pitch"], BAND["pitch_deg"])) < 0
    f |= (sign3(a["twist"], BAND["twist_deg"]) * sign3(b["twist"], BAND["twist_deg"])) < 0
    return f


def bend(P):
    """(..., 4) bend angle at elbow / knee (0 = straight)."""
    return np.stack([180.0 - angle(P[..., r, :] - P[..., m, :], P[..., e, :] - P[..., m, :]) for r, m, e in LIMBS.values()], -1)


def bend_cls(b):
    lo, hi = BAND["bend_cls"]
    return np.where(b < lo, 0, np.where(b < hi, 1, 2))


def f3_flag(Pw, Pg):
    bw, bg = bend(Pw), bend(Pg)
    f = (bend_cls(bw) != bend_cls(bg)) & (np.abs(bw - bg) >= BAND["bend_deg"])
    e, es = limb_error(Pw, Pg), limb_error_swapped(Pw, Pg)
    pair = np.stack([(e[..., 0] + e[..., 1]) - (es[..., 0] + es[..., 1]), (e[..., 0] + e[..., 1]) - (es[..., 0] + es[..., 1]),
                     (e[..., 2] + e[..., 3]) - (es[..., 2] + es[..., 3]), (e[..., 2] + e[..., 3]) - (es[..., 2] + es[..., 3])], -1)
    swap = pair >= 2 * BAND["swap_deg"]
    return f | swap, swap


def end_body(P):
    """(..., 4, 3) end effector relative to the pelvis in the body frame."""
    R = body_frame(P)
    return np.stack([np.einsum("...ji,...j->...i", R, P[..., e, :] - P[..., 0, :]) for _, _, e in LIMBS.values()], -2)


def f5_flag(Pw0, Pw1, Pg0, Pg1):
    dw, dg = end_body(Pw1) - end_body(Pw0), end_body(Pg1) - end_body(Pg0)
    mw, mg = np.linalg.norm(dw, axis=-1), np.linalg.norm(dg, axis=-1)
    st, big = BAND["motion_static_m"], BAND["motion_big_m"]
    both = (mw >= st) & (mg >= st) & (angle(dw, dg) >= BAND["motion_angle_deg"])
    one = ((mw < st) & (mg >= big)) | ((mg < st) & (mw >= big))
    return both | one


# ---------------------------------------------------------------------------------------- observation ---
def limb_visible(kp, crop_inside):
    """kp (..., 17, 3) crop-normalised ViTPose keypoints -> (..., 4) all three limb joints confident and inside the crop."""
    out = []
    for r, m, e in LIMBS.values():
        c = np.stack([kp[..., SMPL_TO_COCO[j], 2] for j in (r, m, e)], -1)
        xy = np.stack([kp[..., SMPL_TO_COCO[j], :2] for j in (r, m, e)], -2)
        out.append((c >= BAND["kp_conf"]).all(-1) & (np.abs(xy) <= 1).all(axis=(-1, -2)))
    return np.stack(out, -1) & (np.asarray(crop_inside)[..., None] >= BAND["crop_inside"])


def torso_visible(kp, crop_inside):
    c = kp[..., list(TORSO_COCO), 2]
    xy = kp[..., list(TORSO_COCO), :2]
    return (c >= BAND["kp_conf"]).all(-1) & (np.abs(xy) <= 1).all(axis=(-1, -2)) & (np.asarray(crop_inside) >= BAND["crop_inside"])


def gt_obs_agree(uv, kp):
    """(..., 4) reference 2D projection vs ViTPose for the limb joints (crop-normalised); True also when not checkable."""
    out = []
    for r, m, e in LIMBS.values():
        d = np.stack([np.linalg.norm(uv[..., j, :] - kp[..., SMPL_TO_COCO[j], :2], axis=-1) for j in (r, m, e)], -1)
        c = np.stack([kp[..., SMPL_TO_COCO[j], 2] for j in (r, m, e)], -1) >= BAND["kp_conf"]
        out.append(~((d > BAND["gt_obs_agree"]) & c).any(-1))
    return np.stack(out, -1)


def gt_obs_dist(uv, kp):
    """(..., 4) max reference-vs-ViTPose distance over confident limb joints (nan if none)."""
    out = []
    for r, m, e in LIMBS.values():
        d = np.stack([np.linalg.norm(uv[..., j, :] - kp[..., SMPL_TO_COCO[j], :2], axis=-1) for j in (r, m, e)], -1)
        c = np.stack([kp[..., SMPL_TO_COCO[j], 2] for j in (r, m, e)], -1) >= BAND["kp_conf"]
        out.append(np.where(c.any(-1), np.where(c, d, -np.inf).max(-1), np.nan))
    return np.stack(out, -1)


# ------------------------------------------------------------------------------------------- metrics ---
def detection(flag, st, extra=None):
    """flag (n,) bool, st (n,) status -> precision / recall (coverage of erroneous) / false-positive rate on normal units."""
    flag = np.asarray(flag, bool)
    st = np.asarray(st)
    err, nor = st == 1, st == 0
    m = extra if extra is not None else np.ones_like(flag)
    caught = flag & err & m
    return {"units": int(flag.size), "erroneous": int(err.sum()), "normal": int(nor.sum()), "flagged": int(flag.sum()),
            "flag_rate": float(flag.mean()) if flag.size else None,
            "precision": float((flag & err).sum() / flag.sum()) if flag.sum() else None,
            "precision_vs_normal": float((flag & err).sum() / (flag & (err | nor)).sum()) if (flag & (err | nor)).sum() else None,
            "recall": float((flag & err).sum() / err.sum()) if err.sum() else None,
            "fp_rate": float((flag & nor).sum() / nor.sum()) if nor.sum() else None,
            "observable_catch": float(caught.sum() / err.sum()) if err.sum() else None,
            "base_rate": float(err.mean()) if flag.size else None}
