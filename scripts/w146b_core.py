"""W146B experimental instrument: shared math for the native-rate 3DPW WHAM benchmark.

Pure NumPy plus the W93 ``torso_frames`` contract, so the analytic conventions can be tested anywhere.
Nothing in this module is imported by candidate inference (``w146b_wham_infer.py``); the 3DPW reference
reader here is used only for population metadata (before inference) and for scoring (after the WHAM
predictions are frozen).

Conventions (W94/W98, unchanged):
  CV_TO_CANON  OpenCV camera axes (x right, y down, z forward) -> AnimCV camera axes (x right, y depth, z up)
  SMPL_BODY    SMPL template axes (x subject-left, y up, z forward) -> AnimCV body axes (x right, y forward, z up)
  pelvis       R_p = CV_TO_CANON . G . SMPL_BODY, G = template -> OpenCV camera root rotation
  thorax       W93 ``torso_frames`` thorax frame of the 17 canonical joints (same definition for every source)
  relative     R_p^T R_t
3DPW reference: G = R_wc . R_go (``cam_poses`` world -> OpenCV camera, ``poses[:3]`` SMPL root in the 3DPW world,
world +Y up).  The reference is a fitted SMPL state, not a direct physical measurement of every rotation.
"""

from __future__ import annotations

import itertools
import math
import pickle
from pathlib import Path

import numpy as np

from motion.torso_frame import geodesic_degrees, torso_frames

CV_TO_CANON = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
SMPL_BODY = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
SMPL24_TO_17 = (0, 1, 4, 7, 2, 5, 8, 3, 9, 12, 15, 16, 18, 20, 17, 19, 21)  # W93 NAMES order
FPS = 30.0
STEP_FRAMES = 5  # temporal step metrics use the W98 5-native-frame time base
# COCO-17 keypoint (WHAM ViTPose track) -> SMPL-24 joint, for evaluation-only person association
COCO_TO_SMPL = {5: 16, 6: 17, 7: 18, 8: 19, 9: 20, 10: 21, 11: 1, 12: 2, 13: 4, 14: 5, 15: 7, 16: 8}
LIMBS17 = {"left_upper_arm": (11, 12), "left_forearm": (12, 13), "right_upper_arm": (14, 15), "right_forearm": (15, 16),
           "left_thigh": (1, 2), "left_shin": (2, 3), "right_thigh": (4, 5), "right_shin": (5, 6)}

# ------------------------------------------------------------------ population rule (frozen before inference)
COHORTS = ("rapid_turn", "gradual_turn", "side_facing", "partial_occlusion", "waist_bend", "seated_crouched_other",
           "independent_pelvis_torso", "moving_camera", "stable_orientation_limb_articulation")
COHORT_RULES = {
    "world_yaw": "facing yaw of the reference SMPL root forward axis (template +z) about 3DPW world +Y; unwrapped per actor",
    "yaw_rate": "(yaw[t+5] - yaw[t-5]) / (10 / 30 s), clamped at sequence ends",
    "rapid_turn": "max |yaw_rate| >= 90 deg/s within +-15 native frames",
    "gradual_turn": "not rapid_turn and |yaw[t+30] - yaw[t-30]| >= 45 deg",
    "side_facing": "angle between the horizontal reference forward axis and the horizontal direction towards the camera in [60, 120] deg",
    "partial_occlusion": ">= 4 of the 14 body joints (OpenPose order 0-13; eyes/ears 14-17 are always zero in 3DPW) of the "
                         "shipped 3DPW poses2d with confidence < 0.2, or any projected reference joint outside the image",
    "waist_bend": "W94 gravity stratum waist_bend (reference trunk >= 30 deg from up, thighs < 30 deg from down)",
    "seated_crouched_other": "W94 gravity stratum other (seated, crouched, kneeling)",
    "independent_pelvis_torso": "reference pelvis-relative thorax rotation >= 20 deg from the actor's own chordal-mean relative rotation",
    "moving_camera": "reference camera rotation speed >= 15 deg/s or camera-centre speed >= 0.5 m/s (+-5 frames)",
    "stable_orientation_limb_articulation": "max |yaw_rate| < 15 deg/s within +-15 frames and max root-relative wrist/ankle speed >= 0.75 m/s",
}
SELECTION_RULE = {
    "split": "3DPW TEST rows of the frozen W97 population only (VALIDATION is a WHAM/S0 model-selection split)",
    "clip_length_native_frames": 450,
    "candidate_start_stride": 150,
    "context_lead_in_native_frames": 30,
    "one_clip_per_sequence": True,
    "cohort_pass": "for each cohort in COHORTS order choose the unused-sequence window with the most reference-valid rows "
                   "of that cohort (ties: more rows, sequence name, earlier start); skip a cohort that already has >= 60 "
                   "selected rows; a cohort with no selected row and no window is NOT AVAILABLE",
    "fill_pass": "while scored rows < 1200 and clips < 12: add the unused-sequence window covering the most cohorts that "
                 "still have < 60 selected rows (ties: more rows, name, start) if the total stays <= 2000",
    "inputs": "W97 population rows (bank position, sequence, actor, native frame), 3DPW reference pickles, image counts; "
              "no S0, HMR 2.0b or WHAM prediction is read",
}


def rotvec_to_matrix(rotvec):
    """Rodrigues; (..., 3) -> (..., 3, 3)."""
    r = np.asarray(rotvec, float)
    theta = np.linalg.norm(r, axis=-1, keepdims=True)
    k = np.divide(r, theta, out=np.zeros_like(r), where=theta > 1e-12)
    K = np.zeros(r.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K[..., 1, 0], K[..., 2, 0], K[..., 2, 1] = k[..., 2], -k[..., 1], k[..., 0]
    t = theta[..., None]
    return np.eye(3) + np.sin(t) * K + (1.0 - np.cos(t)) * (K @ K)


def pelvis_from_root(G):
    return CV_TO_CANON @ np.asarray(G, float) @ SMPL_BODY


def smpl24_to_canonical17(j24):
    j = np.asarray(j24, float)[..., SMPL24_TO_17, :] @ CV_TO_CANON.T
    return j - j[..., :1, :]


def angle_deg(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = np.sum(a * b, axis=-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def chordal_mean(Rs):
    U, _, Vt = np.linalg.svd(np.sum(Rs, axis=0))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def stratum(trunk_g, thigh_g):
    """W94 gravity stratum (identical thresholds)."""
    if trunk_g is None or thigh_g is None:
        return None
    if trunk_g >= 60 and thigh_g >= 60:
        return "lying"
    if trunk_g >= 30 and thigh_g < 30:
        return "waist_bend"
    if trunk_g < 30 and thigh_g < 30:
        return "upright"
    return "other"


def _centered(x, k):
    n = len(x)
    i = np.arange(n)
    hi, lo = np.minimum(i + k, n - 1), np.maximum(i - k, 0)
    return hi, lo, np.maximum(hi - lo, 1)


def _window_max(x, k):
    n = len(x)
    return np.array([np.max(x[max(0, i - k):min(n, i + k + 1)]) for i in range(n)])


# ------------------------------------------------------------------ 3DPW reference (POPULATION METADATA / SCORING ONLY)

class Reference3DPW:
    """One official 3DPW sequence pickle. EVALUATION AND POPULATION METADATA ONLY; never a candidate input."""

    def __init__(self, path):
        with Path(path).open("rb") as handle:
            raw = pickle.load(handle, encoding="latin1")
        self.name = raw["sequence"]
        self.cam = np.asarray(raw["cam_poses"], float)
        self.K = np.asarray(raw["cam_intrinsics"], float)
        self.size = (int(round(self.K[0, 2] * 2)), int(round(self.K[1, 2] * 2)))
        self.actors = []
        for poses, joints, valid, p2d in zip(raw["poses"], raw["jointPositions"], raw["campose_valid"], raw["poses2d"]):
            poses = np.asarray(poses, float)
            joints = np.asarray(joints, float).reshape(len(joints), 24, 3)
            valid, p2d = np.asarray(valid, bool), np.asarray(p2d, float)
            n = min(len(poses), len(joints), len(valid), len(p2d), len(self.cam))
            self.actors.append(self._arrays(poses[:n], joints[:n], valid[:n], p2d[:n]))

    def _arrays(self, poses, joints, valid, p2d):
        n = len(poses)
        Rwc, tc = self.cam[:n, :3, :3], self.cam[:n, :3, 3]
        Rgo = rotvec_to_matrix(poses[:, :3])
        jcv = np.einsum("nij,nkj->nki", Rwc, joints) + tc[:, None, :]
        up = np.einsum("ij,njk->ni", CV_TO_CANON, Rwc @ np.array([0.0, 1.0, 0.0])[None, :, None])
        return {"valid": valid, "Rwc": Rwc, "tc": tc, "Rgo": Rgo, "pelvis": CV_TO_CANON @ Rwc @ Rgo @ SMPL_BODY,
                "jcv": jcv, "g17": smpl24_to_canonical17(jcv), "up": up, "p2d": p2d}

    def frames(self, actor):
        return len(self.actors[actor]["valid"])

    def world_from_camera_pelvis(self, actor, frame, R_canon):
        """Evaluation-only: re-express a camera-relative canonical pelvis in the 3DPW world (SMPL root rotation)."""
        Rwc = self.actors[actor]["Rwc"][frame]
        return Rwc.T @ CV_TO_CANON.T @ np.asarray(R_canon, float) @ SMPL_BODY.T

    def project(self, actor, frame):
        j = self.actors[actor]["jcv"][frame]
        z = j[:, 2:3]
        uv = (j @ self.K.T)[:, :2] / np.where(np.abs(z) > 1e-9, z, np.nan)
        return uv, z[:, 0]


def world_yaw(R_world):
    """Facing yaw (deg) of the SMPL root forward axis (+z) about world +Y."""
    f = np.asarray(R_world, float)[..., :, 2]
    return np.degrees(np.arctan2(f[..., 0], f[..., 2]))


def cohort_labels(ref, actor):
    """Per-native-frame reference labels for one actor (POPULATION METADATA ONLY)."""
    A = ref.actors[actor]
    n = len(A["valid"])
    yaw = np.degrees(np.unwrap(np.radians(world_yaw(A["Rgo"]))))
    hi, lo, span = _centered(yaw, 5)
    rate = (yaw[hi] - yaw[lo]) / (span / FPS)
    ab = np.abs(rate)
    rapid = _window_max(ab, 15) >= 90.0
    hi30, lo30, _ = _centered(yaw, 30)
    gradual = (~rapid) & (np.abs(yaw[hi30] - yaw[lo30]) >= 45.0)
    # camera-relative facing: horizontal forward vs horizontal direction to the camera, in OpenCV camera axes
    up_cv = A["Rwc"] @ np.array([0.0, 1.0, 0.0])
    fwd_cv = np.einsum("nij,nj->ni", A["Rwc"], A["Rgo"][:, :, 2])
    to_cam = -A["jcv"][:, 0]
    hz = lambda v: v - np.sum(v * up_cv, axis=1, keepdims=True) * up_cv  # noqa: E731
    facing = angle_deg(hz(fwd_cv), hz(to_cam))
    side = (facing >= 60.0) & (facing <= 120.0)
    conf = A["p2d"][:, 2, :14]  # 3DPW poses2d joints 14-17 (eyes, ears) carry zero confidence in every frame
    low = np.sum(~np.isfinite(conf) | (conf < 0.2), axis=1) >= 4
    W, H = ref.size
    trunc = np.zeros(n, bool)
    for t in range(n):
        uv, z = ref.project(actor, t)
        trunc[t] = bool(np.any(z <= 0) or np.any(~np.isfinite(uv)) or np.any((uv[:, 0] < 0) | (uv[:, 0] >= W) | (uv[:, 1] < 0) | (uv[:, 1] >= H)))
    occl = low | trunc
    strat, rel = [], np.full((n, 3, 3), np.nan)
    for t in range(n):
        g = A["g17"][t]
        Rt, _ = torso_frames(g)
        if Rt is None:
            strat.append(None)
            continue
        up = A["up"][t]
        trunk_g = float(angle_deg(Rt[:, 2], up))
        thigh_g = float(np.mean([angle_deg(g[k] - g[h], -up) for h, k in ((1, 2), (4, 5))]))
        strat.append(stratum(trunk_g, thigh_g))
        rel[t] = A["pelvis"][t].T @ Rt
    ok = np.isfinite(rel).all(axis=(1, 2)) & A["valid"]
    indep = np.zeros(n, bool)
    if ok.any():
        Rm = chordal_mean(rel[ok])
        indep[ok] = np.array([geodesic_degrees(r, Rm) for r in rel[ok]]) >= 20.0
    cang = np.array([geodesic_degrees(A["Rwc"][lo[t]], A["Rwc"][hi[t]]) for t in range(n)]) / (span / FPS)
    centre = -np.einsum("nji,nj->ni", A["Rwc"], A["tc"])
    cspeed = np.linalg.norm(centre[hi] - centre[lo], axis=1) / (span / FPS)
    moving = (cang >= 15.0) | (cspeed >= 0.5)
    limb = A["g17"][:, [3, 6, 13, 16]]
    lspeed = np.max(np.linalg.norm(limb[hi] - limb[lo], axis=2), axis=1) / (span / FPS)
    stable = (_window_max(ab, 15) < 15.0) & (lspeed >= 0.75)
    labels = {"rapid_turn": rapid, "gradual_turn": gradual, "side_facing": side, "partial_occlusion": occl,
              "waist_bend": np.array([s == "waist_bend" for s in strat]),
              "seated_crouched_other": np.array([s == "other" for s in strat]),
              "independent_pelvis_torso": indep, "moving_camera": moving,
              "stable_orientation_limb_articulation": stable}
    return {k: v & A["valid"] for k, v in labels.items()}, {"yaw": yaw, "yaw_rate": rate, "stratum": strat}


# ------------------------------------------------------------------ evaluation-only person association

def association_cost(ref_uv, ref_valid, kp):
    """Mean COCO-to-SMPL keypoint distance normalised by the reference box diagonal (confident keypoints only)."""
    pts = [(c, s) for c, s in COCO_TO_SMPL.items() if kp[c, 2] >= 0.3 and ref_valid[s]]
    if len(pts) < 4:
        return math.inf
    box = ref_uv[[s for _, s in COCO_TO_SMPL.items()]]
    diag = float(np.linalg.norm(np.nanmax(box, axis=0) - np.nanmin(box, axis=0)))
    if not np.isfinite(diag) or diag < 1.0:
        return math.inf
    return float(np.mean([np.linalg.norm(kp[c, :2] - ref_uv[s]) for c, s in pts]) / diag)


def assign(cost, threshold=0.2):
    """Minimum-total-cost one-to-one assignment of actors (rows) to tracks (columns); pairs above ``threshold`` stay unmatched."""
    cost = np.asarray(cost, float)
    n_a, n_t = cost.shape
    best, best_total = {}, math.inf
    for perm in itertools.permutations(range(n_t), min(n_a, n_t)) if n_t >= n_a else ():
        pairs = {a: t for a, t in enumerate(perm) if cost[a, t] <= threshold}
        total = sum(cost[a, t] for a, t in pairs.items()) + threshold * (n_a - len(pairs))
        if total < best_total - 1e-12:
            best, best_total = pairs, total
    if n_t < n_a:  # more actors than tracks: assign tracks to actors instead
        for perm in itertools.permutations(range(n_a), n_t):
            pairs = {a: t for t, a in enumerate(perm) if cost[a, t] <= threshold}
            total = sum(cost[a, t] for a, t in pairs.items()) + threshold * (n_a - len(pairs))
            if total < best_total - 1e-12:
                best, best_total = pairs, total
    return best


def identity_accounting(rows):
    """rows: ordered [(native_frame, track_id or None)] for one actor -> unmatched rows and identity switches."""
    switches, last = 0, None
    for _, track in rows:
        if track is None:
            continue
        if last is not None and track != last:
            switches += 1
        last = track
    return {"rows": len(rows), "unmatched": sum(t is None for _, t in rows), "identity_switches": switches}


# ------------------------------------------------------------------ metrics

def pa_mpjpe_mm(pred, gt):
    P, G = np.asarray(pred, float), np.asarray(gt, float)
    Pc, Gc = P - P.mean(0), G - G.mean(0)
    U, S, Vt = np.linalg.svd(Pc.T @ Gc)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / max(float(np.sum(Pc ** 2)), 1e-12)
    return float(np.mean(np.linalg.norm(s * Pc @ R - Gc, axis=1)) * 1000.0)


def row_metrics(R_p, R_t, j17, ref_pelvis, ref_thorax, ref_j17, pelvis_definition):
    """Orientation and joint errors for one candidate row; None entries are unavailable, never replaced."""
    out = {"pelvis_definition": pelvis_definition}
    if R_p is not None and ref_pelvis is not None:
        out["pelvis_geo"] = geodesic_degrees(R_p, ref_pelvis)
        out["pelvis_up"] = float(angle_deg(R_p[:, 2], ref_pelvis[:, 2]))
        out["pelvis_fwd"] = float(angle_deg(R_p[:, 1], ref_pelvis[:, 1]))
    if R_t is not None and ref_thorax is not None:
        out["thorax_geo"] = geodesic_degrees(R_t, ref_thorax)
        if R_p is not None and ref_pelvis is not None:
            out["relative_thorax_geo"] = geodesic_degrees(R_p.T @ R_t, ref_pelvis.T @ ref_thorax)
    if j17 is not None and ref_j17 is not None:
        jp, jg = np.asarray(j17, float), np.asarray(ref_j17, float)
        _, Rp_joint = torso_frames(jp)
        _, Rg_joint = torso_frames(jg)
        if Rp_joint is not None and Rg_joint is not None:
            out["joint_pelvis_frame_geo"] = geodesic_degrees(Rp_joint, Rg_joint)
        out["mpjpe_mm"] = float(np.mean(np.linalg.norm(jp - jg, axis=1)) * 1000.0)
        out["pa_mpjpe_mm"] = pa_mpjpe_mm(jp, jg)
        for name, (a, b) in LIMBS17.items():
            out[f"limb_{name}"] = float(angle_deg(jp[b] - jp[a], jg[b] - jg[a]))
    return out


def facing_error_world(Rc_world, Rr_world):
    """Horizontal facing error (deg, 0..180) between two SMPL-root world rotations (about world +Y)."""
    d = (world_yaw(Rc_world) - world_yaw(Rr_world) + 180.0) % 360.0 - 180.0
    return float(abs(d))


def lag_pairs(frames, lag=STEP_FRAMES):
    """Row index pairs exactly ``lag`` native frames apart (a fixed 1/6 s time base, independent of row density)."""
    pos = {int(f): k for k, f in enumerate(frames)}
    return [(k, pos[int(f) + lag]) for k, f in enumerate(frames) if int(f) + lag in pos]


def persistent_branches(errors, frames, threshold=60.0, min_span=25, max_gap=10):
    """Wrong-facing runs: facing error > ``threshold`` on consecutive rows (native gap <= ``max_gap``) spanning
    >= ``min_span`` native frames (six 5-frame rows, as in W98)."""
    events, rows, run = [], 0, []
    for e, f in zip(list(errors) + [None], list(frames) + [None]):
        cont = e is not None and np.isfinite(e) and e > threshold and (not run or f - run[-1][1] <= max_gap)
        if cont:
            run.append((e, f))
            continue
        if run and run[-1][1] - run[0][1] >= min_span:
            events.append({"start_frame": int(run[0][1]), "end_frame": int(run[-1][1]), "rows": len(run),
                           "max_error_deg": float(max(x[0] for x in run))})
            rows += len(run)
        run = [(e, f)] if (e is not None and np.isfinite(e) and e > threshold) else []
    return {"events": events, "rows": rows}


def false_large_rotations(cand, ref, frames, step_threshold=45.0, ref_threshold=15.0, lag=STEP_FRAMES):
    """5-native-frame steps where the candidate rotates > 45 deg while the reference rotates < 15 deg."""
    events = []
    for i, k in lag_pairs(frames, lag):
        if any(x is None for x in (cand[i], cand[k], ref[i], ref[k])):
            continue
        cs, rs = geodesic_degrees(cand[i], cand[k]), geodesic_degrees(ref[i], ref[k])
        if cs > step_threshold and rs < ref_threshold:
            events.append({"from_frame": int(frames[i]), "to_frame": int(frames[k]), "candidate_step_deg": cs, "reference_step_deg": rs})
    return events


def increment_errors(cand, ref, frames, lag=STEP_FRAMES):
    """Geodesic error of the 5-native-frame relative rotation."""
    out = []
    for i, k in lag_pairs(frames, lag):
        if any(x is None for x in (cand[i], cand[k], ref[i], ref[k])):
            continue
        out.append(geodesic_degrees(cand[i].T @ cand[k], ref[i].T @ ref[k]))
    return out


def turn_events(ref_yaw, frames, min_change=60.0, max_span=60):
    """Reference turns: greedy non-overlapping row spans whose unwrapped reference yaw changes >= 60 deg within <= 2 s."""
    events, i, n = [], 0, len(frames)
    while i < n - 1:
        hit = None
        for j in range(i + 1, n):
            if frames[j] - frames[i] > max_span:
                break
            if abs(ref_yaw[j] - ref_yaw[i]) >= min_change:
                hit = j
                break
        if hit is None:
            i += 1
            continue
        events.append((i, hit))
        i = hit
    return events


def turn_recovery(cand_yaw, ref_yaw, frames, event, max_lag_frames=30):
    """Recovered fraction and end facing error over the reference turn span, plus turn timing.

    Timing is the half-turn crossing lag: the first native frame at which the candidate's yaw change from the event
    start reaches half of the reference change (searched up to ``max_lag_frames`` after the event end) minus the first
    frame at which the reference reaches it.  Positive = the candidate turns later; None = it never reaches half.
    """
    i, j = event
    if any(not np.isfinite(cand_yaw[k]) for k in (i, j)):
        return None
    frames = np.asarray(frames)
    dref = ref_yaw[j] - ref_yaw[i]
    dc = cand_yaw[j] - cand_yaw[i]
    end_err = abs((cand_yaw[j] - ref_yaw[j] + 180.0) % 360.0 - 180.0)
    sgn, half = math.copysign(1.0, dref), 0.5 * abs(dref)
    t_ref = next(int(frames[k]) for k in range(i, j + 1) if sgn * (ref_yaw[k] - ref_yaw[i]) >= half)
    t_cand = None
    for k in range(i, len(frames)):
        if frames[k] - frames[j] > max_lag_frames:
            break
        if np.isfinite(cand_yaw[k]) and sgn * (cand_yaw[k] - cand_yaw[i]) >= half:
            t_cand = int(frames[k])
            break
    return {"reference_change_deg": float(dref), "candidate_change_deg": float(dc), "recovered_fraction": float(dc / dref),
            "end_facing_error_deg": float(end_err),
            "lag_native_frames": None if t_cand is None else float(t_cand - t_ref),
            "preserved": bool(0.75 <= dc / dref <= 1.25 and end_err < 30.0)}


def cluster_bootstrap(clusters, values, n_boot=2000, seed=146):
    """Mean and sequence-actor cluster bootstrap 95% interval (frame weighted)."""
    clusters, values = np.asarray(clusters), np.asarray(values, float)
    ok = np.isfinite(values)
    clusters, values = clusters[ok], values[ok]
    if not len(values):
        return {"n": 0}
    keys = sorted(set(clusters.tolist()))
    groups = [values[clusters == k] for k in keys]
    rng = np.random.default_rng(seed)
    sums, counts = np.array([g.sum() for g in groups]), np.array([len(g) for g in groups])
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(groups), len(groups))
        boot.append(sums[idx].sum() / counts[idx].sum())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"n": int(len(values)), "clusters": len(keys), "mean": float(values.mean()), "ci95": [float(lo), float(hi)],
            "excludes_zero": bool(lo > 0 or hi < 0)}


def describe(values):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)),
            "p95": float(np.percentile(v, 95)), "max": float(v.max())}
