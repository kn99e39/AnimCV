"""W147 core: capability contract, labels, perturbations, representations, prompts and strict parsing.

Pure numpy + OpenCV.  Body representation everywhere: the W93/H36M 17-joint skeleton in the AnimCV canonical camera
frame (X right in the image, Y depth away from the camera, Z up), root-relative, in metres.  Every candidate shown to
the VLM (reference, perturbation, alternative motion, S0, HMR 2.0b, WHAM) is first re-targeted to ONE fixed template
skeleton (bone directions kept, template bone lengths imposed) so bone proportions, joint topology and rendering style
cannot fingerprint the prediction source.
"""

from __future__ import annotations

import json
import math
import re

import numpy as np

# ---------------------------------------------------------------- skeleton -------------------------------------------
PELVIS, L_HIP, L_KNEE, L_ANKLE, R_HIP, R_KNEE, R_ANKLE, SPINE, THORAX, NECK, HEAD = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
L_SHO, L_ELB, L_WRI, R_SHO, R_ELB, R_WRI = 11, 12, 13, 14, 15, 16
PARENT = {1: 0, 2: 1, 3: 2, 4: 0, 5: 4, 6: 5, 7: 0, 8: 7, 9: 8, 10: 9, 11: 8, 12: 11, 13: 12, 14: 8, 15: 14, 16: 15}
ORDER = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]  # parents before children
TEMPLATE_LENGTH = {1: 0.11, 2: 0.40, 3: 0.40, 4: 0.11, 5: 0.40, 6: 0.40, 7: 0.12, 8: 0.26, 9: 0.12, 10: 0.12,
                   11: 0.17, 12: 0.27, 13: 0.25, 14: 0.17, 15: 0.27, 16: 0.25}
LEFT = {1, 2, 3, 11, 12, 13}
RIGHT = {4, 5, 6, 14, 15, 16}
SWAP = [0, 4, 5, 6, 1, 2, 3, 7, 8, 9, 10, 14, 15, 16, 11, 12, 13]
PANELS = 6            # time points per sample
PANEL_STEP = 15       # native frames between panels (0.5 s at 30 fps); a sample spans 75 native frames.
                      # 15 is a common multiple of the historical bank strides (TEST 5, VALIDATION 3)
MID = 2               # "panel 3" (0-based index 2) for single-time relations


def unit(v, eps=1e-9):
    n = float(np.linalg.norm(v))
    return v / n if n > eps else np.zeros_like(v)


def normalize_skeleton(j17):
    """Root-relative template re-targeting: bone directions of ``j17`` with TEMPLATE_LENGTH lengths."""
    j = np.asarray(j17, float)
    j = j - j[PELVIS]
    out = np.zeros_like(j)
    for c in ORDER:
        p = PARENT[c]
        d = unit(j[c] - j[p])
        out[c] = out[p] + TEMPLATE_LENGTH[c] * d
    return out


def rot_about(axis, deg):
    a = unit(np.asarray(axis, float))
    t = math.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def body_frames(j):
    from motion.torso_frame import torso_frames
    return torso_frames(np.asarray(j, float))


def horizontal(v, up):
    up = unit(up)
    return v - np.dot(v, up) * up


def facing_angle(R_p, up):
    """Camera-relative horizontal facing of the pelvis forward axis: 0 = toward the camera, +90 = facing image right,
    +-180 = away from the camera."""
    f = horizontal(np.asarray(R_p, float)[:, 1], up)
    return math.degrees(math.atan2(f[0], -f[1]))


def yaw_about_up(R, up):
    """Signed heading (deg) of a frame's forward axis about ``up`` measured in the camera x/depth plane."""
    f = horizontal(np.asarray(R, float)[:, 1], up)
    return math.degrees(math.atan2(f[0], f[1]))


def unwrap_deg(a):
    return np.degrees(np.unwrap(np.radians(np.asarray(a, float))))


def wrap180(d):
    return (d + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------- capability contract --------------------------------
FIELDS = {
    "left_hand_side": ("IMAGE_LEFT", "IMAGE_RIGHT"),
    "closer_hand": ("LEFT", "RIGHT"),
    "facing": ("TOWARD_CAMERA", "AWAY_FROM_CAMERA", "IMAGE_LEFT", "IMAGE_RIGHT"),
    "trunk": ("UPRIGHT", "BENT"),
    "turn": ("TURN_LEFT", "TURN_RIGHT", "NO_TURN"),
    "twist": ("WHOLE_BODY", "TORSO_ONLY", "NEITHER"),
}
UNDET = "UNDETERMINED"
CAPABILITY = {"left_hand_side": "1 anatomical identity", "closer_hand": "2 relative depth", "facing": "3 body orientation",
              "trunk": "3 body orientation (tilt)", "turn": "5 temporal reasoning", "twist": "4 articulation ownership"}
LABEL_RULES = {
    "frame": "camera-relative (canonical camera frame); panel 3 = time index 2; turn/twist over panels 1->6 (75 native frames, 2.5 s)",
    "left_hand_side": "subject LEFT wrist x minus RIGHT wrist x (camera x = image right): >= +0.10 m IMAGE_RIGHT, <= -0.10 m IMAGE_LEFT, else UNDETERMINED",
    "closer_hand": "wrist depth difference >= 0.10 m: nearer wrist; else UNDETERMINED",
    "facing": "pelvis forward axis, horizontal w.r.t. world up: |a|<=30 TOWARD_CAMERA, |a|>=150 AWAY, 60..120 IMAGE_RIGHT, -120..-60 IMAGE_LEFT, else UNDETERMINED",
    "trunk": "thorax-pelvis axis vs world up: <=15 deg UPRIGHT, >=35 deg BENT, else UNDETERMINED",
    "turn": "pelvis heading change about world up panel1->6 (unwrapped): >=+45 TURN_LEFT (counter-clockwise seen from above = toward the subject's left), <=-45 TURN_RIGHT, |d|<=15 NO_TURN, else UNDETERMINED",
    "twist": "pelvis heading change dp and thorax-relative-to-pelvis heading change dr: |dp|>=40 & |dr|<=15 WHOLE_BODY; |dr|>=20 & |dp|<=15 TORSO_ONLY; both <=10 NEITHER; else UNDETERMINED",
}


def field_labels(seq, ups):
    """Reference labels for one sample from its (PANELS, 17, 3) canonical camera joints and per-panel world-up vectors.
    The pelvis/thorax frames are the joint-defined W93 frames of the same skeleton for every source."""
    seq = np.asarray(seq, float)
    up = unit(np.mean(ups, axis=0))
    j = seq[MID] - seq[MID][PELVIS]
    out = {}
    dx = j[L_WRI, 0] - j[R_WRI, 0]
    out["left_hand_side"] = "IMAGE_RIGHT" if dx >= 0.10 else ("IMAGE_LEFT" if dx <= -0.10 else UNDET)
    dy = j[L_WRI, 1] - j[R_WRI, 1]
    out["closer_hand"] = "RIGHT" if dy >= 0.10 else ("LEFT" if dy <= -0.10 else UNDET)
    frames = [body_frames(s - s[PELVIS]) for s in seq]
    if any(f[0] is None or f[1] is None for f in frames):
        return None
    a = facing_angle(frames[MID][1], up)
    if abs(a) <= 30:
        out["facing"] = "TOWARD_CAMERA"
    elif abs(a) >= 150:
        out["facing"] = "AWAY_FROM_CAMERA"
    elif 60 <= a <= 120:
        out["facing"] = "IMAGE_RIGHT"
    elif -120 <= a <= -60:
        out["facing"] = "IMAGE_LEFT"
    else:
        out["facing"] = UNDET
    tilt = math.degrees(math.acos(np.clip(np.dot(unit(j[THORAX] - j[PELVIS]), up), -1, 1)))
    out["trunk"] = "UPRIGHT" if tilt <= 15 else ("BENT" if tilt >= 35 else UNDET)
    hp = unwrap_deg([yaw_about_up(f[1], up) for f in frames])
    ht = unwrap_deg([yaw_about_up(f[0], up) for f in frames])
    dp = float(hp[-1] - hp[0])
    dr = float((ht[-1] - hp[-1]) - (ht[0] - hp[0]))
    # yaw_about_up grows clockwise seen from above (x right, y away); a turn toward the subject's left is counter-clockwise
    turn = -dp
    out["turn"] = "TURN_LEFT" if turn >= 45 else ("TURN_RIGHT" if turn <= -45 else ("NO_TURN" if abs(turn) <= 15 else UNDET))
    if abs(dp) >= 40 and abs(dr) <= 15:
        out["twist"] = "WHOLE_BODY"
    elif abs(dr) >= 20 and abs(dp) <= 15:
        out["twist"] = "TORSO_ONLY"
    elif abs(dp) <= 10 and abs(dr) <= 10:
        out["twist"] = "NEITHER"
    else:
        out["twist"] = UNDET
    out["_values"] = {"wrist_dx_m": float(dx), "wrist_ddepth_m": float(dy), "facing_deg": a, "trunk_tilt_deg": tilt,
                      "turn_deg": turn, "pelvis_heading_change_deg": dp, "relative_heading_change_deg": dr}
    return out


# ---------------------------------------------------------------- perturbations (sample type C) -----------------------
PERTURBATIONS = ("depth_flip", "yaw60", "lr_swap", "reverse", "turn_freeze", "tiny_yaw")
DETERMINED_DISTANCE_M = 0.10


def perturb(seq, ups, kind, sign=1.0):
    """Controlled 3D perturbation of an authenticated reference sequence (camera-frame, root-relative)."""
    s = np.asarray(seq, float) - np.asarray(seq, float)[:, :1]
    up = unit(np.mean(ups, axis=0))
    if kind == "depth_flip":            # projection-preserving front/back mirror (classic monocular ambiguity)
        return s * np.array([1.0, -1.0, 1.0])
    if kind == "yaw60":
        return s @ rot_about(up, 60.0 * sign).T
    if kind == "tiny_yaw":
        return s @ rot_about(up, 8.0 * sign).T
    if kind == "lr_swap":               # anatomical identity error: limbs keep their positions, labels swap sides
        return s[:, SWAP]
    if kind == "reverse":
        return s[::-1].copy()
    if kind == "turn_freeze":           # keeps the start facing: removes a genuine turn
        frames = [body_frames(x)[1] for x in s]
        h = unwrap_deg([yaw_about_up(f, up) for f in frames])
        return np.stack([x @ rot_about(up, (h[t] - h[0])).T for t, x in enumerate(s)])
    raise ValueError(kind)


def motion_distance(a, b):
    """Mean per-joint distance (m) between the VISIBLE template-normalised joints of two sequences (what the VLM sees)."""
    na = np.stack([visible_skeleton(x)[0][list(VISIBLE)] for x in a])
    nb = np.stack([visible_skeleton(x)[0][list(VISIBLE)] for x in b])
    return float(np.linalg.norm(na - nb, axis=-1).mean())


def level_rotation(up):
    """Minimal rotation taking the camera-frame world-up vector to +Z (a camera-only quantity, identical for every
    candidate of a sample): renders, numeric coordinates and labels all live in this gravity-levelled camera frame."""
    u = unit(np.asarray(up, float))
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(u, z)
    s, c = float(np.linalg.norm(axis)), float(np.dot(u, z))
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    return rot_about(axis, math.degrees(math.atan2(s, c)))


# ---------------------------------------------------------------- rendering (representation R1) ------------------------
CELL = 192
SCALE = 82.0          # px per metre
LEFT_BGR, RIGHT_BGR, MID_BGR = (40, 40, 235), (235, 140, 30), (235, 235, 235)


VISIBLE = (PELVIS, L_HIP, L_KNEE, L_ANKLE, R_HIP, R_KNEE, R_ANKLE, THORAX, L_SHO, L_ELB, L_WRI, R_SHO, R_ELB, R_WRI)
VISIBLE_NAMES = ("pelvis", "l_hip", "l_knee", "l_ankle", "r_hip", "r_knee", "r_ankle", "chest", "l_shoulder", "l_elbow",
                 "l_wrist", "r_shoulder", "r_elbow", "r_wrist")
# Bones actually drawn.  Spine/neck/head joints are NOT shown (their definitions differ most between prediction sources);
# the trunk is one pelvis->chest segment and the head marker sits on the trunk axis.
BONES = ((PELVIS, L_HIP), (L_HIP, L_KNEE), (L_KNEE, L_ANKLE), (PELVIS, R_HIP), (R_HIP, R_KNEE), (R_KNEE, R_ANKLE),
         (PELVIS, THORAX), (THORAX, L_SHO), (L_SHO, L_ELB), (L_ELB, L_WRI), (THORAX, R_SHO), (R_SHO, R_ELB), (R_ELB, R_WRI))
HEAD_OFFSET = 0.22
TOP_ZOOM = 1.8      # the top view is drawn 1.8x larger than the camera view (stated in the prompt)


def visible_skeleton(j17):
    """Exactly what any representation exposes: template-normalised VISIBLE joints (+ head marker on the trunk axis)."""
    n = normalize_skeleton(j17)
    head = n[THORAX] + HEAD_OFFSET * unit(n[THORAX] - n[PELVIS])
    return n, head


def _bone_colour(c):
    return LEFT_BGR if c in LEFT else (RIGHT_BGR if c in RIGHT else MID_BGR)


def render_candidate(seq, cell=160):
    """Two rows x PANELS columns: camera view (x right, z up, orthographic) and top view (x right, depth upward,
    camera at the bottom edge).  Red = the skeleton's LEFT side, blue = its RIGHT side."""
    import cv2
    scale = SCALE * cell / CELL
    H = 2 * cell
    img = np.full((H, PANELS * cell, 3), 30, np.uint8)
    for t, j in enumerate(seq):
        n, head = visible_skeleton(j)
        R_t = body_frames(n)[0]
        nose = head + (0.12 * R_t[:, 1] if R_t is not None else 0.0)   # chest-forward tick = "face" direction
        pts = np.vstack([n, head[None], nose[None]])
        for row in (0, 1):
            ox, oy = t * cell, row * cell
            cv2.rectangle(img, (ox, oy), (ox + cell - 1, oy + cell - 1), (70, 70, 70), 1)
            if row == 0:
                uv = np.stack([ox + cell / 2 + scale * pts[:, 0], oy + cell * 0.50 - scale * pts[:, 2]], 1)
                depth = pts[:, 1]
            else:
                uv = np.stack([ox + cell / 2 + TOP_ZOOM * scale * pts[:, 0], oy + cell * 0.50 - TOP_ZOOM * scale * pts[:, 1]], 1)
                depth = -pts[:, 2]
                cv2.drawMarker(img, (int(ox + cell / 2), int(oy + cell - 9)), (120, 220, 120), cv2.MARKER_TRIANGLE_UP, 12, 2)
            for a, b in sorted(BONES, key=lambda e: depth[e[0]] + depth[e[1]], reverse=True):  # far bones first
                cv2.line(img, tuple(int(round(v)) for v in uv[a]), tuple(int(round(v)) for v in uv[b]), _bone_colour(b), 3, cv2.LINE_AA)
            cv2.circle(img, tuple(int(round(v)) for v in uv[-2]), 5, MID_BGR, -1, cv2.LINE_AA)
            cv2.line(img, tuple(int(round(v)) for v in uv[-2]), tuple(int(round(v)) for v in uv[-1]), (60, 220, 255), 3, cv2.LINE_AA)
            if row == 0:
                cv2.putText(img, str(t + 1), (ox + 4, oy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    return img


def numeric_candidate(seq):
    """Representation R2: the same VISIBLE template-normalised joints in integer centimetres, canonical camera frame."""
    lines = []
    for t, j in enumerate(seq):
        n = np.rint(visible_skeleton(j)[0] * 100).astype(int)
        lines.append(f"t{t + 1}: " + " ".join(f"{nm}({n[k, 0]},{n[k, 1]},{n[k, 2]})" for nm, k in zip(VISIBLE_NAMES, VISIBLE)))
    return "\n".join(lines)


def crop_box(p2d, conf=0.2, margin=0.25):
    """Square crop from the 3DPW-shipped OpenPose 2D detections (a detector output, not reference geometry)."""
    xy = np.asarray(p2d, float)
    if xy.shape[0] == 3:
        xy = xy.T
    ok = np.isfinite(xy).all(1) & (xy[:, 2] > conf)
    if ok.sum() < 4:
        return None
    lo, hi = xy[ok, :2].min(0), xy[ok, :2].max(0)
    c, s = (lo + hi) / 2, float((hi - lo).max()) * (1 + 2 * margin)
    return [float(c[0] - s / 2), float(c[1] - s / 2), s]


def render_source(images, boxes):
    import cv2
    tiles = []
    for t, (img, (x0, y0, s)) in enumerate(zip(images, boxes)):
        M = np.array([[CELL / s, 0, -x0 * CELL / s], [0, CELL / s, -y0 * CELL / s]])
        tile = cv2.warpAffine(img, M, (CELL, CELL), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        cv2.putText(tile, str(t + 1), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    return np.concatenate(tiles, 1)


# ---------------------------------------------------------------- prompts ---------------------------------------------
_FIELD_SPEC = """Return exactly one JSON object with these keys and one allowed value each:
"left_hand_side": in panel 3, where the {who}'s LEFT hand is relative to its RIGHT hand along the image horizontal: IMAGE_LEFT | IMAGE_RIGHT | UNDETERMINED
"closer_hand": in panel 3, which hand is closer to the camera: LEFT | RIGHT | UNDETERMINED
"facing": in panel 3, which way the {who}'s hips face: TOWARD_CAMERA | AWAY_FROM_CAMERA | IMAGE_LEFT | IMAGE_RIGHT | UNDETERMINED
"trunk": in panel 3, the trunk (hips to chest) is UPRIGHT | BENT (tilted at least ~35 degrees) | UNDETERMINED
"turn": from panel 1 to panel 6 the whole body rotates TURN_LEFT (toward its own left) | TURN_RIGHT | NO_TURN | UNDETERMINED
"twist": from panel 1 to panel 6, WHOLE_BODY (hips and chest rotate together) | TORSO_ONLY (chest rotates relative to the hips) | NEITHER | UNDETERMINED
LEFT and RIGHT always mean the {who}'s own anatomical left and right. Answer UNDETERMINED when the input does not determine the answer. Output only the JSON object."""

RENDER_DESC = ("Each candidate image shows a 3D skeleton at the same 6 time steps (columns 1-6, 0.5 s apart). Top row: the skeleton "
               "as seen from the video camera. Bottom row: the same skeleton seen from directly above (enlarged), with the camera at the "
               "bottom edge (green triangle). Red bones = the skeleton's LEFT side, blue bones = its RIGHT side, white = trunk and head, yellow tick = the direction the chest faces.")


def prompt_fields_source():
    return ("The image shows 6 video frames (panels 1-6, left to right, 0.5 s apart) of one person, centred in each panel.\n"
            + _FIELD_SPEC.format(who="person"))


def prompt_fields_render():
    return ("The image shows a 3D skeleton at 6 time steps (panels 1-6, 0.5 s apart). Top row: the skeleton as seen from a "
            "camera. Bottom row: the same skeleton seen from directly above (enlarged), with the camera at the bottom edge (green "
            "triangle). Red bones = the skeleton's LEFT side, blue bones = its RIGHT side, white = trunk and head, yellow tick = the direction the chest faces.\n" + _FIELD_SPEC.format(who="skeleton"))


def prompt_fields_numeric(text):
    return ("Below are the 3D joint positions of a skeleton at 6 time steps (t1-t6, 0.5 s apart), in centimetres, root at "
            "the pelvis. Axes: x = to the right in the camera image, y = depth away from the camera, z = up. 'l_' joints are "
            "the skeleton's LEFT side, 'r_' its RIGHT side; 'chest' is the top of the trunk. 'panel 3' means t3.\n" + text + "\n" + _FIELD_SPEC.format(who="skeleton"))


def prompt_pair(source_conditioned=True):
    if source_conditioned:
        return ("Image 1 shows 6 video frames (panels 1-6, 0.5 s apart) of one person. Images 2 and 3 show two candidate 3D "
                "reconstructions, X (image 2) and Y (image 3), of that person's motion over the same 6 time steps. "
                + RENDER_DESC + " Which candidate matches the person in the video in 3D (which way the body faces, which "
                "limbs are left and right, front/back depth, and how the body moves over time)? Return exactly one JSON "
                'object: {"match": "X"} or {"match": "Y"} or {"match": "UNDETERMINED"} if the video does not decide it.')
    return ("Images 1 and 2 show two candidate 3D human motions, X (image 1) and Y (image 2), over 6 time steps. " + RENDER_DESC
            + ' Which candidate is the more natural, physically plausible human motion? Return exactly one JSON object: '
            '{"match": "X"} or {"match": "Y"} or {"match": "UNDETERMINED"}.')


# ---------------------------------------------------------------- strict parsing --------------------------------------
_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.S)


def parse_json_object(text):
    t = text.strip()
    m = _FENCE.match(t)
    if m:
        t = m.group(1).strip()
    if not (t.startswith("{") and t.endswith("}")):
        return None
    try:
        obj = json.loads(t)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def parse_fields(text):
    obj = parse_json_object(text)
    if obj is None or set(obj) != set(FIELDS):
        return {k: "INVALID" for k in FIELDS}
    return {k: (obj[k] if isinstance(obj[k], str) and obj[k] in FIELDS[k] + (UNDET,) else "INVALID") for k in FIELDS}


def parse_pair(text):
    obj = parse_json_object(text)
    if obj is None or set(obj) != {"match"} or obj["match"] not in ("X", "Y", UNDET):
        return "INVALID"
    return obj["match"]


def field_target(labels):
    return json.dumps({k: labels[k] for k in FIELDS})
