"""W161 common definitions: sequence strata, body model (SMPL-24 on the SMPL-H template with flat hands), mesh regions
for relation labels, whole-body keypoint subset, 3DPW ground-truth loader, camera helpers.

Body model: SMPL-H model.npz (gendered, 16 betas) driven as a 24-joint SMPL: `J_regressor_prior` (24 x 6890) and
`weights_prior` (6890 x 24) ship with the AMASS SMPL-H files, so the flat-hand mesh has the 6,890-vertex SMPL topology
and the SMPL-24 kinematic tree used by the Human Motion State and the BaseRig path.  Pose blend shapes use the 21 body
joints only (the SMPL-H finger part is zero = flat hand).  3DPW ground truth is an SMPL (10-beta) fit; it is evaluated
on the SMPL-H shape space with the same 10 betas (approximation, disclosed; landmark error of order 1 cm).

Coordinates: camera frames are OpenCV (x right, y down, z forward), metres.  AMASS world is z-up.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------------------------- server paths ------
DATA = Path("/ssd/nd/animcv-data")
SEQ3DPW = DATA / "datasets/3dpw/sequenceFiles"
IMG3DPW = DATA / "datasets/3dpw/imageFiles"
AMASS_RAW = DATA / "amass/raw/amass_hf/raw"
SMPLH = DATA / "body_models/smplh"
W = Path("/ssd/nd/animcv-w161")

# ----------------------------------------------------------------------------------------------- strata ----------
TEST_U = ("downtown_arguing_00", "downtown_car_00", "downtown_downstairs_00", "downtown_enterShop_00", "downtown_runForBus_00",
          "downtown_stairs_00", "downtown_upstairs_00", "downtown_walkUphill_00", "downtown_warmWelcome_00",
          "downtown_weeklyMarket_00", "downtown_windowShopping_00", "flat_guitar_01", "outdoors_fencing_01")
TEST_I = ("downtown_bus_00", "downtown_walkBridge_01", "downtown_bar_00", "flat_packBags_00", "downtown_crossStreets_00",
          "downtown_walking_00", "downtown_rampAndStairs_00", "downtown_runForBus_01", "office_phoneCall_00", "downtown_cafe_00",
          "downtown_sitOnStairs_00")
VAL_SELECT = ("courtyard_dancing_00", "courtyard_rangeOfMotions_01", "outdoors_golf_00")
VAL_FIT = ("courtyard_basketball_01", "courtyard_drinking_00", "courtyard_hug_00", "courtyard_jumpBench_01", "downtown_walkDownhill_00",
           "outdoors_crosscountry_00", "outdoors_freestyle_01", "outdoors_parcours_00", "outdoors_parcours_01")
# Amendment 1: the shipped 3DPW file has constant translation and camera (GT root 0.36 m behind the camera on every frame),
# so projection, camera-frame root and subject prompt are undefined.  VAL_FIT keeps its declared content; stages skip it.
GT_CORRUPT = ("outdoors_crosscountry_00",)
AMASS_VALIDATION, AMASS_HOLDOUT = {"HumanEva", "SFU"}, {"SSM_synced", "Transitions_mocap"}
AMASS_TRAIN = {"ACCAD", "BMLhandball", "BMLmovi", "CMU", "EKUT", "Eyes_Japan_Dataset", "KIT", "MPI_HDM05", "MPI_mosh",
               "TCD_handMocap", "TotalCapture"}

# ------------------------------------------------------------------------------------------- SMPL-24 tree --------
PARENTS = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21])
JOINTS = ("pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle", "right_ankle", "spine3",
          "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder", "left_elbow",
          "right_elbow", "left_wrist", "right_wrist", "left_hand", "right_hand")
J = {n: i for i, n in enumerate(JOINTS)}
ARM_CHAIN = {"L": (13, 16, 18, 20, 22), "R": (14, 17, 19, 21, 23)}
NOSE_VERTEX = 332

# ------------------------------------------------------------------------------------ relation vocabulary --------
HANDS = ("L", "R")
REFS = ("face", "head", "neck", "own_shoulder", "other_shoulder", "chest", "other_hand")
CLASSES = tuple(f"{h}:{r}" for h in HANDS for r in REFS)          # 14 (hand, reference) classes
DESCRIPTIVE_REFS = ("pelvis_front",)
CONTACT_M, DWELL_M, DWELL_S, DWELL_SPEED, CONTACT_FRAMES = 0.030, 0.10, 0.30, 0.30, 3
HARDNEG_M, PHASE_S = 0.15, 0.5
VARIANTS = {"primary": 1.0, "strict": 0.75, "loose": 1.5}

# ------------------------------------------------------------------------- whole-body keypoint subset (K=35) -----
# COCO-WholeBody 133 indices: body 0-16, feet 17-22, face 23-90 (68 points, face index i -> 23 + i), left hand 91-111,
# right hand 112-132 (hand index i -> base + i).
BODY17 = tuple(range(17))
FEET6 = tuple(range(17, 23))
FACE6 = tuple(23 + i for i in (8, 30, 48, 54, 51, 57))           # chin, nose tip, mouth corners, upper / lower lip
HAND_WRIST, HAND_MCP, HAND_TIPS = 0, 9, (4, 8, 12, 16, 20)
KP_NAMES = (("nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
             "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle")
            + ("l_bigtoe", "l_smalltoe", "l_heel", "r_bigtoe", "r_smalltoe", "r_heel")
            + ("chin", "nose_tip", "mouth_l", "mouth_r", "lip_up", "lip_low")
            + ("lh_wrist", "lh_mcp", "lh_tips", "rh_wrist", "rh_mcp", "rh_tips"))
K = len(KP_NAMES)                                                   # 35


def wholebody_to_k35(kp133, sc133):
    """(T,133,2), (T,133) -> (T,35,2), (T,35); hand tips = score-weighted centroid of the 5 fingertips."""
    idx = list(BODY17) + list(FEET6) + list(FACE6)
    xy, sc = [kp133[:, idx]], [sc133[:, idx]]
    for base in (91, 112):
        for k in (HAND_WRIST, HAND_MCP):
            xy.append(kp133[:, [base + k]])
            sc.append(sc133[:, [base + k]])
        tips = [base + t for t in HAND_TIPS]
        w = np.clip(sc133[:, tips], 1e-6, None)
        xy.append((kp133[:, tips] * w[..., None]).sum(1, keepdims=True) / w.sum(1)[:, None, None])
        sc.append(sc133[:, tips].mean(1, keepdims=True))
    return np.concatenate(xy, 1), np.concatenate(sc, 1)


# --------------------------------------------------------------------------------------------- rotations ---------
def rodrigues(r):
    r = np.asarray(r, float)
    th = np.linalg.norm(r, axis=-1, keepdims=True)
    k = r / np.maximum(th, 1e-12)
    Kx = np.zeros(r.shape[:-1] + (3, 3))
    Kx[..., 0, 1], Kx[..., 0, 2], Kx[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    Kx = Kx - np.swapaxes(Kx, -1, -2)
    s, c = np.sin(th)[..., None], np.cos(th)[..., None]
    return np.eye(3) + s * Kx + (1 - c) * Kx @ Kx


ZUP_TO_CV = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])     # world z-up -> OpenCV-like y-down (x, -z, y)


# -------------------------------------------------------------------------------------------- body model --------
class Body:
    """SMPL-24 on the SMPL-H template (flat hands).  forward() poses a chosen vertex subset."""

    def __init__(self, gender="neutral", root=SMPLH):
        z = np.load(Path(root) / gender / "model.npz", allow_pickle=True)
        self.gender = gender
        self.vt = z["v_template"].astype(np.float64)
        self.sd = z["shapedirs"].astype(np.float64)                 # (6890,3,16)
        self.Jr = z["J_regressor_prior"].astype(np.float64)         # (24,6890)
        self.W = z["weights_prior"].astype(np.float64)              # (6890,24)
        self.pd = z["posedirs"][:, :, :21 * 9].astype(np.float64)   # body joints 1..21
        self.faces = z["f"]
        self.dom = self.W.argmax(1)

    def rest(self, betas):
        b = np.zeros(self.sd.shape[-1])
        b[:min(len(betas), len(b))] = np.asarray(betas, float)[:len(b)]
        v = self.vt + self.sd @ b
        return v, self.Jr @ v

    def rest_offsets(self, betas):
        _, Jrest = self.rest(betas)
        off = Jrest.copy()
        off[1:] = Jrest[1:] - Jrest[PARENTS[1:]]
        off[0] = 0.0
        return off, Jrest

    def forward(self, R, betas, trans=None, verts=None):
        """R (T,24,3,3) local rotations (index 0 = global orientation); returns joints (T,24,3) and posed vertices of
        `verts` (T,n,3) in the frame of the global orientation + trans (pelvis at Jrest[0] + trans)."""
        T = len(R)
        v0, Jrest = self.rest(betas)
        G = np.zeros((T, 24, 3, 3))
        P = np.zeros((T, 24, 3))
        G[:, 0] = R[:, 0]
        P[:, 0] = Jrest[0]
        for j in range(1, 24):
            p = PARENTS[j]
            G[:, j] = G[:, p] @ R[:, j]
            P[:, j] = P[:, p] + np.einsum("tij,j->ti", G[:, p], Jrest[j] - Jrest[p])
        tr = np.zeros((T, 3)) if trans is None else np.asarray(trans, float)
        out = {"joints": P + tr[:, None], "global_rot": G}
        if verts is not None:
            idx = np.asarray(verts)
            pf = (R[:, 1:22] - np.eye(3)).reshape(T, -1)            # (T, 21*9)
            vr = v0[idx][None] + np.einsum("vki,ti->tvk", self.pd[idx], pf)
            A = np.einsum("tjab,jb->tja", G, -Jrest) + P            # (T,24,3): translation of each joint transform
            w = self.W[idx]
            Rv = np.einsum("vj,tjab->tvab", w, G)
            tv = np.einsum("vj,tja->tva", w, A)
            out["verts"] = np.einsum("tvab,tvb->tva", Rv, vr) + tv + tr[:, None]
        return out


def regions(body: Body):
    """Vertex index sets for relation labels (fixed by rest geometry of the neutral template; deterministic)."""
    v, Jrest = body.rest(np.zeros(10))
    d = body.dom
    head = np.where(d == 15)[0]
    hc = v[head].mean(0)
    nose = v[NOSE_VERTEX]
    # SMPL rest frame: x = body left, y = up, z = front
    face = head[(v[head, 2] > hc[2] + 0.02) & (v[head, 1] < nose[1] + 0.04)]
    out = {"hand_L": np.where(np.isin(d, (20, 22)))[0], "hand_R": np.where(np.isin(d, (21, 23)))[0],
           "face": face, "head": head, "neck": np.where(d == 12)[0],
           # "above the armpit": shoulder cap, not the upper-arm top surface (lateral limit 6 cm past the joint)
           "shoulder_L": np.where(np.isin(d, (13, 16)) & (v[:, 1] > Jrest[16, 1] - 0.03) & (v[:, 0] < Jrest[16, 0] + 0.06))[0],
           "shoulder_R": np.where(np.isin(d, (14, 17)) & (v[:, 1] > Jrest[17, 1] - 0.03) & (v[:, 0] > Jrest[17, 0] - 0.06))[0],
           "chest": np.where((d == 9) & (v[:, 2] > Jrest[9, 2]))[0],
           "pelvis_front": np.where(np.isin(d, (0, 1, 2)) & (v[:, 2] > Jrest[0, 2] + 0.03) & (v[:, 1] > Jrest[1, 1] - 0.08))[0]}
    return out


def fps_subset(points, n, seed=0):
    """Farthest-point subset indices (deterministic)."""
    pts = np.asarray(points)
    if len(pts) <= n:
        return np.arange(len(pts))
    sel = [int(np.random.default_rng(seed).integers(len(pts)))]
    dist = np.linalg.norm(pts - pts[sel[0]], axis=1)
    for _ in range(n - 1):
        i = int(dist.argmax())
        sel.append(i)
        dist = np.minimum(dist, np.linalg.norm(pts - pts[i], axis=1))
    return np.asarray(sel)


def ref_region(ref, hand, R):
    """Region name of reference `ref` for hand `hand` ('L'/'R')."""
    other = "R" if hand == "L" else "L"
    return {"own_shoulder": f"shoulder_{hand}", "other_shoulder": f"shoulder_{other}", "other_hand": f"hand_{other}"}.get(ref, ref)


# ---------------------------------------------------------------------------------------------- 3DPW GT ---------
def load_3dpw(split, seq):
    s = pickle.load(open(SEQ3DPW / split / f"{seq}.pkl", "rb"), encoding="latin1")
    return s


def actor_gt(s, k, body=None):
    """GT of actor k.  `R` = local rotations (T,24,3,3) with the camera-frame root, `trans_c` = translation such that
    Body.forward(R, betas, trans_c) gives camera-frame joints / vertices (requires `body` for the rest pelvis);
    `R_w` = the same with the world root (for frame-invariant quantities: distances, relative speeds) and `trans_w`."""
    poses = np.asarray(s["poses"][k], float)                         # (T,72) world
    trans = np.asarray(s["trans"][k], float)                         # (T,3) world
    cam = np.asarray(s["cam_poses"], float)                          # (T,4,4) world -> camera
    Rw = rodrigues(poses.reshape(-1, 24, 3))
    Rw[:, 22:] = np.eye(3)                                           # flat hands (SMPL hand joints not used)
    Rc = cam[:, :3, :3]
    R = Rw.copy()
    R[:, 0] = Rc @ Rw[:, 0]
    betas = np.asarray(s["betas"][k], float)[:10]
    gender = {"m": "male", "f": "female"}.get(str(s["genders"][k])[:1], "neutral")
    out = {"R": R, "R_w": Rw, "betas": betas, "trans_w": trans, "cam_R": Rc, "cam_t": cam[:, :3, 3],
           "valid": np.asarray(s["campose_valid"][k]).astype(bool), "K": np.asarray(s["cam_intrinsics"], float),
           "gender": gender, "frames": np.arange(len(poses))}
    if body is not None:
        j0 = body.rest(betas)[1][0]
        # world: X = Rw0 (x - j0) + j0 + trans_w ; camera: Rc X + tc = R0 (x - j0) + [Rc (j0 + trans_w) + tc]
        out["trans_c"] = np.einsum("tij,tj->ti", Rc, j0 + trans) + cam[:, :3, 3] - j0
    return out


def to_camera(gt, X_world_posed):
    """World-posed points (T,n,3) -> camera frame."""
    return np.einsum("tij,tnj->tni", gt["cam_R"], X_world_posed) + gt["cam_t"][:, None]


def project(K, X):
    """Camera points (...,3) -> pixels (...,2)."""
    z = np.maximum(X[..., 2:3], 1e-6)
    return np.concatenate([K[0, 0] * X[..., :1] / z + K[0, 2], K[1, 1] * X[..., 1:2] / z + K[1, 2]], -1)
