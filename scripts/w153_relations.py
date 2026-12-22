"""W153 relation contract: whole-body spatial and motion relations computed from 3D joints (numpy only).

Labels are computed from 3DPW reference joints for supervision / offline evaluation only; the same functions compute
the relations of a frozen-WHAM reconstruction or of a controlled pose hypothesis for comparison.  Models never receive
any of these as input.

Coordinates (declared):
  * camera space   root-relative joints in the 3DPW camera frame, OpenCV axes (+x image-right, +y image-DOWN,
                   +z away from the camera).  ``depth`` = z_i - z_j (> 0: joint i farther than joint j).
                   ``h`` = x_i - x_j (> 0: i to the image-right of j), ``v`` = y_i - y_j (> 0: i below j); h / v are the
                   orthographic image-plane relations (perspective ignored), so that a reconstruction without
                   calibrated intrinsics can be compared on the same definition.
  * image space    ``uv``: perspective projection of the reference joints with the official 3DPW intrinsics, in the
                   person-crop frame normalised to [-1, 1] (crop = WHAM bbox, side 200 x scale); reference only.
  * body frame     from the joints themselves: x = unit(L_hip - R_hip) (subject-left), y = neck - pelvis made
                   orthogonal to x (up), z = x cross y (front).  Body-relative quantities are invariant to camera
                   rotation and root translation.
  * time           two frames (a = first presented, b = second presented).  Temporal relations are b minus a; the
                   body-relative displacement uses each frame's own body frame, so camera motion is not read as body
                   motion.  World-space root translation is out of scope.
Joint positions of all 24 SMPL joints are supported by the reference (leaf rotations of 10, 11, 22, 23 move no joint);
no relation uses a leaf rotation.
"""

from __future__ import annotations

import numpy as np

PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)
NAMES = ("pelvis", "left hip", "right hip", "lower spine", "left knee", "right knee", "middle spine", "left ankle", "right ankle",
         "upper spine", "left foot", "right foot", "neck", "left collar", "right collar", "head", "left shoulder", "right shoulder",
         "left elbow", "right elbow", "left wrist", "right wrist", "left hand", "right hand")
J = 24
PAIRS = [(i, j) for i in range(J) for j in range(i + 1, J)]
PI = np.array([p[0] for p in PAIRS])
PJ = np.array([p[1] for p in PAIRS])
LR = [(1, 2), (4, 5), (7, 8), (10, 11), (13, 14), (16, 17), (18, 19), (20, 21), (22, 23)]
LR_IDX = [PAIRS.index(p) for p in LR]
BONES = [(k, PARENTS[k]) for k in range(1, J)]
# flexion / bend angles (deg): ("tri", a, b, c) = angle at b between a-b and c-b; ("vec", (p0, p1), (q0, q1)) = angle between
FLEX = {"left knee": ("tri", 1, 4, 7), "right knee": ("tri", 2, 5, 8), "left elbow": ("tri", 16, 18, 20), "right elbow": ("tri", 17, 19, 21),
        "left hip": ("vec", (0, 12), (1, 4)), "right hip": ("vec", (0, 12), (2, 5)),
        "left shoulder": ("vec", (12, 0), (16, 18)), "right shoulder": ("vec", (12, 0), (17, 19)),
        "trunk": ("vec", (0, 6), (12, 15))}
FLEX_NAMES = list(FLEX)
REGION = {"torso": (0, 3, 6, 9, 12, 13, 14, 15), "left arm": (16, 18, 20, 22), "right arm": (17, 19, 21, 23),
          "left leg": (1, 4, 7, 10), "right leg": (2, 5, 8, 11)}
JOINT_REGION = {j: r for r, js in REGION.items() for j in js}
DELTA_T = 8

# decisiveness / observability bands (declared)
BAND = {"depth_m": 0.05, "depth_clear_m": 0.15, "hv_m": 0.03, "front": 0.25, "dchange": 0.03, "flexchange_deg": 5.0, "motion_m": 0.03,
        "collapsed_2d_m": 0.05}


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def body_frame(P):
    """(..., 24, 3) -> (..., 3, 3) columns x (subject-left), y (up), z (front) in the joints' coordinate frame."""
    x = unit(P[..., 1, :] - P[..., 2, :])
    y0 = P[..., 12, :] - P[..., 0, :]
    y = unit(y0 - (y0 * x).sum(-1, keepdims=True) * x)
    z = np.cross(x, y)
    return np.stack([x, y, z], -1)


def scale(P):
    """Body size (m): pelvis->neck + left thigh + left shank."""
    return (np.linalg.norm(P[..., 12, :] - P[..., 0, :], axis=-1) + np.linalg.norm(P[..., 4, :] - P[..., 1, :], axis=-1)
            + np.linalg.norm(P[..., 7, :] - P[..., 4, :], axis=-1))


def angle(u, v):
    return np.rad2deg(np.arccos(np.clip((unit(u) * unit(v)).sum(-1), -1, 1)))


def flex(P):
    out = []
    for d in FLEX.values():
        if d[0] == "tri":
            _, a, b, c = d
            out.append(angle(P[..., a, :] - P[..., b, :], P[..., c, :] - P[..., b, :]))
        else:
            (p0, p1), (q0, q1) = d[1], d[2]
            out.append(angle(P[..., p1, :] - P[..., p0, :], P[..., q1, :] - P[..., q0, :]))
    return np.stack(out, -1)


def static(P):
    """Static relations of root-relative camera-frame joints P (..., 24, 3)."""
    P = np.asarray(P, float)
    d = P[..., PI, :] - P[..., PJ, :]
    R = body_frame(P)
    bones = unit(P[..., [k for k, _ in BONES], :] - P[..., [p for _, p in BONES], :])
    bd = np.einsum("...ji,...bj->...bi", R, bones)            # body-frame bone directions
    return {"depth": d[..., 2], "h": d[..., 0], "v": d[..., 1], "hv_sep": np.linalg.norm(d[..., :2], axis=-1),
            "dist": np.linalg.norm(d, axis=-1) / scale(P)[..., None], "bone_dir": bd, "front": bd[..., 2], "flex": flex(P)}


def temporal(Pa, Pb):
    """Temporal relations from the first presented frame a to the second b."""
    sa, sb = static(Pa), static(Pb)
    qa = np.einsum("...ji,...kj->...ki", body_frame(Pa), Pa)
    qb = np.einsum("...ji,...kj->...ki", body_frame(Pb), Pb)
    disp = (qb - qa)[..., 1:, :]                              # body-relative displacement of joints 1..23
    mag = np.linalg.norm(disp, axis=-1)
    ax = np.abs(disp).argmax(-1)
    sign = np.take_along_axis(disp, ax[..., None], -1)[..., 0] > 0
    cls = np.where(mag >= BAND["motion_m"], ax * 2 + (~sign), -1)   # 0:+x 1:-x 2:+y 3:-y 4:+z 5:-z, -1 static
    return {"dchange": sb["dist"] - sa["dist"], "flexchange": sb["flex"] - sa["flex"], "motion": cls, "motion_mag": mag}


def binary_targets(s, t=None):
    """Binary labels and decisiveness masks for the classification families."""
    out = {"depth": (s["depth"] > 0, np.abs(s["depth"]) >= BAND["depth_m"]),
           "h": (s["h"] > 0, np.abs(s["h"]) >= BAND["hv_m"]),
           "v": (s["v"] > 0, np.abs(s["v"]) >= BAND["hv_m"]),
           "front": (s["front"] > 0, np.abs(s["front"]) >= BAND["front"])}
    if t is not None:
        out["dchange"] = (t["dchange"] > 0, np.abs(t["dchange"]) >= BAND["dchange"])
        out["flexchange"] = (t["flexchange"] > 0, np.abs(t["flexchange"]) >= BAND["flexchange_deg"])
    return out


def project_crop(jcv, K, bbox):
    """Perspective projection of camera-frame joints with intrinsics K into the crop frame normalised to [-1, 1]."""
    uv = (jcv @ np.asarray(K, float).T)
    uv = uv[..., :2] / uv[..., 2:3]
    side = 200.0 * np.asarray(bbox, float)[..., 2]
    return (uv - np.asarray(bbox, float)[..., None, :2]) / (side[..., None, None] / 2)


def depth_flip_limb(P, root_joint):
    """2D-preserving alternative: reflect the descendants of ``root_joint`` in camera depth about that joint
    (x, y unchanged -> identical orthographic projection; bone lengths preserved)."""
    P = np.array(P, float, copy=True)
    desc = [k for k in range(J) if _is_desc(k, root_joint)]
    P[..., desc, 2] = 2 * P[..., root_joint, 2][..., None] - P[..., desc, 2]
    return P


def _is_desc(k, r):
    while k != -1:
        k = PARENTS[k]
        if k == r:
            return True
    return False
