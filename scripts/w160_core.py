"""W160 core: relation-aware rig realization (rig-aware motion reconstruction).

Three layers (declared in examples/experimental_body_frame/w160_declaration.json):

A. Source-native motion   — the unchanged W159 Human Motion State (SMPL-24 native rotations, rest offsets, joints,
                             time identity) + source surface/region landmarks (w160_remote.py, SMPL vertices).
B. Transferable relations — for each end effector (both wrists, both ankles) the source offsets to a declared set of
                             semantically corresponding body landmarks, in the pelvis-relative armature frame,
                             normalised by the source limb length, each with a proximity weight.  `Relation` objects are
                             the interface: any producer (source motion, a user edit, a future semantic model) can
                             hand them to the realizer.
C. Target realization     — `realize()`: start from the W159 realization (A0, unchanged W151 full_chain transfer) and
                             move ONLY the two-bone limb chains (upperarm/lowerarm/hand, thigh/calf/foot) so that each
                             effector reaches the relation-weighted target, with the target's own fixed bone lengths,
                             fixed rest / bind, the A0 elbow/knee swivel as the pole, the A0 hand/foot WORLD orientation
                             kept, an elbow/knee flexion limit, and explicit per-frame status
                             (SOLVED / UNREACHABLE / FLEX_LIMIT / POLE_FALLBACK) and per-relation residuals.

Everything is deterministic and per frame (no temporal filter, no smoothing); temporal coherence comes from continuous
weights and the A0 pole.  Units: target armature space (rig rest JSON units, cm for BaseRig); source landmarks are
converted to the same armature axes and to cm.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from hmr_native.rotation import unit
from hmr_native.skeleton import SMPL24
from hmr_native.transfer import BODY_AXES, armature_fk

J = {n: i for i, n in enumerate(SMPL24.joint_names)}

# --------------------------------------------------------------------------------------------- declarations --------
TAU = 0.2                    # proximity temperature in units of the source limb length
FLEX_LIMIT_DEG = 150.0       # elbow / knee flexion limit (existing W116 ELBOW_FLEX_LIMIT_DEG upper bound)
REACH_EPS = 1e-4             # fraction of full reach treated as fully extended
POLE_MIN = 1e-6              # minimum pole offset (target units) before the rest-plane fallback

# Effectors: chain (root bone, mid bone, end bone; the effector is the END bone HEAD), source joints (root, mid, end),
# scale = limb length (root->mid + mid->end), references (own chain root first).
EFFECTORS = {
    "wrist_l": {"chain": ("upperarm_l", "lowerarm_l", "hand_l"), "src": ("left_shoulder", "left_elbow", "left_wrist"),
                "refs": ("shoulder_l", "shoulder_r", "neck", "thorax", "pelvis_mid", "head_c", "face", "wrist_r")},
    "wrist_r": {"chain": ("upperarm_r", "lowerarm_r", "hand_r"), "src": ("right_shoulder", "right_elbow", "right_wrist"),
                "refs": ("shoulder_r", "shoulder_l", "neck", "thorax", "pelvis_mid", "head_c", "face", "wrist_l")},
    "ankle_l": {"chain": ("thigh_l", "calf_l", "foot_l"), "src": ("left_hip", "left_knee", "left_ankle"),
                "refs": ("hip_l", "hip_r", "pelvis_mid", "ankle_r")},
    "ankle_r": {"chain": ("thigh_r", "calf_r", "foot_r"), "src": ("right_hip", "right_knee", "right_ankle"),
                "refs": ("hip_r", "hip_l", "pelvis_mid", "ankle_l")},
}
OTHER = {"wrist_l": "wrist_r", "wrist_r": "wrist_l", "ankle_l": "ankle_r", "ankle_r": "ankle_l"}

# Landmark correspondence. Joint landmarks: source SMPL joint(s) <-> target bone head(s) (mean when several).
JOINT_LANDMARKS = {
    "pelvis_mid": (("left_hip", "right_hip"), ("thigh_l", "thigh_r")),
    "hip_l": (("left_hip",), ("thigh_l",)), "hip_r": (("right_hip",), ("thigh_r",)),
    "knee_l": (("left_knee",), ("calf_l",)), "knee_r": (("right_knee",), ("calf_r",)),
    "ankle_l": (("left_ankle",), ("foot_l",)), "ankle_r": (("right_ankle",), ("foot_r",)),
    "neck": (("neck",), ("neck_01",)),
    "shoulder_l": (("left_shoulder",), ("upperarm_l",)), "shoulder_r": (("right_shoulder",), ("upperarm_r",)),
    "elbow_l": (("left_elbow",), ("lowerarm_l",)), "elbow_r": (("right_elbow",), ("lowerarm_r",)),
    "wrist_l": (("left_wrist",), ("hand_l",)), "wrist_r": (("right_wrist",), ("hand_r",)),
}
# thorax: source spine3 at its normalised rest arc position along pelvis->spine1->spine2->spine3->neck; target: the
# point at the same normalised arc position along the target spine polyline (W151 arc-length correspondence).
SRC_SPINE = ("pelvis", "spine1", "spine2", "spine3", "neck")
# Surface / region landmarks (source from SMPL vertices, target from the BaseRig skin): name -> target anchor bone.
SURFACE_LANDMARKS = {"face": "neck_02", "head_c": "neck_02", "hand_c_l": "hand_l", "hand_c_r": "hand_r"}

# Evaluation relation pairs (effector-side landmark, reference landmark, scale limb)
EVAL_PAIRS = (("wrist_l", "head_c", "wrist_l"), ("wrist_r", "head_c", "wrist_r"), ("wrist_l", "face", "wrist_l"),
              ("wrist_r", "face", "wrist_r"), ("wrist_l", "shoulder_l", "wrist_l"), ("wrist_r", "shoulder_r", "wrist_r"),
              ("wrist_l", "shoulder_r", "wrist_l"), ("wrist_r", "shoulder_l", "wrist_r"), ("wrist_l", "thorax", "wrist_l"),
              ("wrist_r", "thorax", "wrist_r"), ("wrist_l", "pelvis_mid", "wrist_l"), ("wrist_r", "pelvis_mid", "wrist_r"),
              ("wrist_l", "wrist_r", "wrist_l"), ("ankle_l", "ankle_r", "ankle_l"), ("ankle_l", "pelvis_mid", "ankle_l"),
              ("ankle_r", "pelvis_mid", "ankle_r"))
SURFACE_PAIRS = (("hand_c_l", "face", "wrist_l"), ("hand_c_r", "face", "wrist_r"), ("hand_c_l", "head_c", "wrist_l"),
                 ("hand_c_r", "head_c", "wrist_r"), ("hand_c_l", "shoulder_l", "wrist_l"), ("hand_c_r", "shoulder_r", "wrist_r"),
                 ("hand_c_l", "shoulder_r", "wrist_l"), ("hand_c_r", "shoulder_l", "wrist_r"))
ACTIVE_NORM = 0.35           # a relation is "active" (near contact) when the source normalised distance < this


# ------------------------------------------------------------------------------------------------ geometry --------
def polyline_point(P, frac):
    """P (T,K,3) polyline, frac (T,) in [0,1] -> point at that normalised arc length."""
    seg = np.linalg.norm(np.diff(P, axis=1), axis=-1)
    cum = np.concatenate([np.zeros((len(P), 1)), np.cumsum(seg, 1)], 1)
    s = frac * cum[:, -1]
    out = np.empty((len(P), 3))
    for t in range(len(P)):
        k = int(np.clip(np.searchsorted(cum[t], s[t], side="right") - 1, 0, P.shape[1] - 2))
        u = (s[t] - cum[t, k]) / max(seg[t, k], 1e-12)
        out[t] = P[t, k] + u * (P[t, k + 1] - P[t, k])
    return out


def src_spine_fraction(rest_joints):
    """Normalised rest arc position of spine3 along the SMPL pelvis->neck chain, per frame."""
    P = rest_joints[:, [J[n] for n in SRC_SPINE]]
    seg = np.linalg.norm(np.diff(P, axis=1), axis=-1)
    return seg[:, :3].sum(1) / seg.sum(1)


def rest_joints_from_offsets(off):
    Jr = np.zeros_like(off)
    for j in range(1, off.shape[1]):
        Jr[:, j] = Jr[:, SMPL24.parents[j]] + off[:, j]
    return Jr


# ------------------------------------------------------------------------------------------------- source ---------
@dataclass
class Source:
    """Source landmarks in the target ARMATURE axes, pelvis-relative, in target units (cm for BaseRig)."""
    frames: np.ndarray
    points: dict                 # name -> (T,3)
    scale: dict                  # effector -> (T,) limb length
    frac: np.ndarray = None      # (T,) thorax normalised arc position (source rest)
    provenance: dict = field(default_factory=dict)


def source_from_state(st, A, surface=None, unit_scale=100.0):
    """state joints (camera, m) [+ surface landmarks dict name->(T,3) camera m] -> Source in armature axes, cm.
    Same pelvis-relative mapping as hmr_native.transfer.native_pelvis_relative: p = A Bx^T G0^T (x - x0)."""
    Bx = BODY_AXES[st.skeleton.skeleton_id]
    G0 = st.arrays["global_rotation"][:, 0]
    X0 = st.arrays["joints"][:, :1]
    M = np.einsum("ij,jk,tlk->til", A, Bx.T, G0)          # A Bx^T G0^T  (T,3,3)

    def to_arm(x):
        return unit_scale * np.einsum("tij,tj->ti", M, x - X0[:, 0])
    Jt = st.arrays["joints"]
    pts = {}
    for name, (src, _) in JOINT_LANDMARKS.items():
        pts[name] = to_arm(np.mean([Jt[:, J[s]] for s in src], 0))
    frac = src_spine_fraction(rest_joints_from_offsets(st.arrays["rest_offsets"]))
    pts["thorax"] = to_arm(polyline_point(Jt[:, [J[n] for n in SRC_SPINE]], frac))
    for name, x in (surface or {}).items():
        pts[name] = to_arm(x)
    off = st.arrays["rest_offsets"]
    scale = {}
    for e, spec in EFFECTORS.items():
        r, m, d = (J[s] for s in spec["src"])
        scale[e] = unit_scale * (np.linalg.norm(off[:, m], axis=-1) + np.linalg.norm(off[:, d], axis=-1))
    return Source(np.asarray(st.arrays["source_frame"]), pts, scale, frac, {"thorax_frac_mean": float(frac.mean())})


# ------------------------------------------------------------------------------------------------- target ---------
@dataclass
class Target:
    """A target rig + its declared landmark anchors.  `surface` holds rigid offsets in each anchor bone's frame."""
    rig: object
    surface: dict                # name -> (anchor bone, offset (3,) in the anchor bone's REST armature frame)
    spine: tuple = ("spine_01", "spine_02", "spine_03", "spine_04", "spine_05")
    neck: str = "neck_01"
    rig_id: str = "BaseRig"

    def limb_len(self, e):
        a, b, c = EFFECTORS[e]["chain"]
        B = self.rig.bones
        return float(np.linalg.norm(B[b]["head"] - B[a]["head"]) + np.linalg.norm(B[c]["head"] - B[b]["head"]))

    def landmarks(self, P, H, frac):
        """Posed armature landmarks from FK output (P rotations, H heads). frac: (T,) thorax arc fraction."""
        pts = {name: np.mean([H[b] for b in tb], 0) for name, (_, tb) in JOINT_LANDMARKS.items()}
        poly = np.stack([H[b] for b in self.spine] + [H[self.neck]], 1)
        pts["thorax"] = polyline_point(poly, frac)
        for name, (bone, off) in self.surface.items():       # off in the bone's local frame; P maps local -> armature
            pts[name] = H[bone] + np.einsum("tij,j->ti", P[bone], off)
        return pts


def baserig_surface(rig, riginfo_json, riginfo_npz):
    """Target surface landmarks from the actual BaseRig skin (rest, armature space):
    head_c = centroid of the vertices whose dominant group is neck_02; face = the most forward (RIG_FRONT = -y) of those
    vertices; hand_c_* = centroid of the vertices whose dominant group is hand_* or a finger bone of that side."""
    info = json.loads(Path(riginfo_json).read_text())
    z = np.load(riginfo_npz)
    V, W = z["vertices_armature"], z["weights"]
    groups = info["vertex_groups"]
    dom = np.array(groups)[W.argmax(1)]
    head = V[dom == "neck_02"]
    fingers = ("index", "middle", "pinky", "ring", "thumb")
    out, prov = {}, {}

    def rel(bone, x):
        b = rig.bones[bone]
        return b["R"].T @ (x - b["head"])
    out["head_c"] = ("neck_02", rel("neck_02", head.mean(0)))
    out["face"] = ("neck_02", rel("neck_02", head[np.argmin(head[:, 1])]))
    prov["head_vertices"] = int(len(head))
    for s in ("l", "r"):
        m = np.array([d == f"hand_{s}" or (d.endswith(f"_{s}") and d.split("_")[0] in fingers) for d in dom])
        out[f"hand_c_{s}"] = (f"hand_{s}", rel(f"hand_{s}", V[m].mean(0)))
        prov[f"hand_vertices_{s}"] = int(m.sum())
    return out, prov


# ------------------------------------------------------------------------------------------------ relations -------
@dataclass
class Relation:
    """Desired: effector position = landmark(ref) on the TARGET + offset, with a per-frame weight.
    offset (T,3) in target armature units; weight (T,) >= 0.  Producer-agnostic (source motion, user edit, model)."""
    effector: str
    ref: str
    offset: np.ndarray
    weight: np.ndarray
    origin: str = "source"


def source_relations(src, tgt, effectors=tuple(EFFECTORS), refs_override=None, tau=TAU):
    """Egocentric relations from the source: offset_r = k (e_s - L_s(r)), k = target / source limb length,
    weight_r = softmax_r(-d_r / tau), d_r = |e_s - L_s(r)| / source limb length.  refs_override: effector -> refs
    (the attribution control uses only the own chain root)."""
    rels = []
    for e in effectors:
        refs = (refs_override or {}).get(e, EFFECTORS[e]["refs"])
        refs = [r for r in refs if r in src.points]
        es = src.points[e]
        k = tgt.limb_len(e) / src.scale[e]
        d = np.stack([np.linalg.norm(es - src.points[r], axis=-1) / src.scale[e] for r in refs], 1)
        w = np.exp(-(d - d.min(1, keepdims=True)) / tau)
        w = w / w.sum(1, keepdims=True)
        for i, r in enumerate(refs):
            rels.append(Relation(e, r, k[:, None] * (es - src.points[r]), w[:, i]))
    return rels


# ------------------------------------------------------------------------------------------------- realize --------
def basis_from_pose(rig, P):
    """Pose-bone local rotations from armature pose rotations (inverse of armature_fk)."""
    out = {}
    for n in rig.order:
        b = rig.bones[n]
        if n not in P:
            continue
        par = b["parent"]
        out[n] = (b["R"].T @ P[n]) if par is None else (b["R"].T @ rig.bones[par]["R"] @ np.swapaxes(P[par], -1, -2) @ P[n])
    return out


def _min_rot(a, b):
    """Minimal rotation taking direction a to b, (T,3) -> (T,3,3); antiparallel handled with any perpendicular axis."""
    a, b = unit(a), unit(b)
    v = np.cross(a, b)
    c = np.einsum("ti,ti->t", a, b)
    s = np.linalg.norm(v, axis=-1)
    out = np.empty(a.shape[:-1] + (3, 3))
    for t in range(len(a)):
        if s[t] < 1e-12:
            if c[t] > 0:
                out[t] = np.eye(3)
            else:
                p = np.cross(a[t], [1.0, 0, 0]) if abs(a[t][0]) < 0.9 else np.cross(a[t], [0, 1.0, 0])
                p = p / np.linalg.norm(p)
                out[t] = 2 * np.outer(p, p) - np.eye(3)
            continue
        k = v[t] / s[t]
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        out[t] = np.eye(3) + s[t] * K + (1 - c[t]) * K @ K
    return out


STATUS = {"SOLVED": 0, "UNREACHABLE": 1, "FLEX_LIMIT": 2, "POLE_FALLBACK": 4, "DEGENERATE_PAIR": 8}


def desired_from(rels, effector, L):
    """Weighted desired effector position from relations of one effector and target landmarks L (name->(T,3))."""
    rs = [r for r in rels if r.effector == effector]
    if not rs:
        return None, None
    W = np.stack([r.weight for r in rs], 1)
    W = W / np.maximum(W.sum(1, keepdims=True), 1e-12)
    X = np.stack([L[r.ref] + r.offset for r in rs], 1)
    return np.einsum("tk,tki->ti", W, X), (rs, W, X)


def joint_desired(rels, effs, L):
    """Desired effector positions with the left/right partner reference solved exactly.
    Every reference except the partner effector is a landmark of the unchanged part of the body (A0).  For a pair
    (e, f): x_e = u_e + a_e x_f, x_f = u_f + a_f x_e with a = normalised partner weight and u = the weighted sum of the
    other terms (+ a * partner offset)  ->  x_e = (u_e + a_e u_f) / (1 - a_e a_f).  A partner without relations stays at
    its A0 position.  Degenerate pairs (a_e a_f > 1 - 1e-9, a purely mutual relation) keep the partner at A0 and are
    flagged."""
    u, a, degenerate = {}, {}, {}
    for e in effs:
        rs = [r for r in rels if r.effector == e]
        W = np.stack([r.weight for r in rs], 1)
        W = W / np.maximum(W.sum(1, keepdims=True), 1e-12)
        ue = np.zeros_like(L[e])
        ae = np.zeros(len(W))
        for k, r in enumerate(rs):
            if r.ref == OTHER[e]:
                ae = ae + W[:, k]
                ue = ue + W[:, k, None] * r.offset
            else:
                ue = ue + W[:, k, None] * (L[r.ref] + r.offset)
        u[e], a[e] = ue, ae
    x = {}
    for e in effs:
        f = OTHER[e]
        if f in effs:
            den = 1.0 - a[e] * a[f]
            bad = den < 1e-9
            xe = (u[e] + a[e][:, None] * u[f]) / np.where(bad, 1.0, den)[:, None]
            xe[bad] = (u[e] + a[e][:, None] * L[f])[bad]
            degenerate[e] = bad
        else:
            xe = u[e] + a[e][:, None] * L[f]
            degenerate[e] = np.zeros(len(xe), bool)
        x[e] = xe
    return x, degenerate


def realize(tgt, base_basis, rels, frac, flex_limit=FLEX_LIMIT_DEG):
    """Realize relations on the target.  base_basis: bone -> (T,3,3) local rotations of the baseline (A0).
    Returns (basis, report).  Only the effector chains present in `rels` change; hand/foot keep the A0 WORLD rotation.
    Single pass: references are A0 landmarks of the unchanged body except the partner effector (solved jointly);
    a reference on another changed chain (e.g. an elbow) would be read from A0 - not used by the source producer."""
    rig = tgt.rig
    T = len(next(iter(base_basis.values())))
    P0, H0, _ = armature_fk(rig, base_basis, T)
    effs = sorted({r.effector for r in rels})
    P = {k: v.copy() for k, v in P0.items()}
    status = {e: np.zeros(T, int) for e in effs}
    L = tgt.landmarks(P0, H0, frac)
    target, degenerate = joint_desired(rels, effs, L)
    for e in effs:
        a, b, c = EFFECTORS[e]["chain"]
        p = target[e]
        s = H0[a]
        l1 = float(np.linalg.norm(rig.bones[b]["head"] - rig.bones[a]["head"]))
        l2 = float(np.linalg.norm(rig.bones[c]["head"] - rig.bones[b]["head"]))
        dmax = (l1 + l2) * (1 - REACH_EPS)
        dmin = np.sqrt(l1 ** 2 + l2 ** 2 - 2 * l1 * l2 * np.cos(np.radians(180.0 - flex_limit)))
        v = p - s
        d = np.linalg.norm(v, axis=-1)
        st = np.zeros(T, int)
        st[d > dmax] |= STATUS["UNREACHABLE"]
        st[d < dmin] |= STATUS["FLEX_LIMIT"]
        dc = np.clip(d, dmin, dmax)
        u = unit(v)
        pole = H0[b] - s                                   # A0 elbow / knee: the swivel is kept from the baseline
        pole = pole - np.einsum("ti,ti->t", pole, u)[:, None] * u
        pn = np.linalg.norm(pole, axis=-1)
        bad = pn < POLE_MIN
        if bad.any():                                      # fallback: rest bend plane of the chain
            Rb = rig.bones[a]["R"], rig.bones[b]["R"]
            n_rest = np.cross(Rb[0][:, 1], Rb[1][:, 1])
            alt = np.cross(np.einsum("tij,j->ti", P0[a] @ rig.bones[a]["R"].T, n_rest), u)
            pole[bad] = alt[bad] - np.einsum("ti,ti->t", alt[bad], u[bad])[:, None] * u[bad]
            st[bad] |= STATUS["POLE_FALLBACK"]
        n = unit(pole)
        x = (l1 ** 2 - l2 ** 2 + dc ** 2) / (2 * dc)
        h = np.sqrt(np.maximum(l1 ** 2 - x ** 2, 0.0))
        elbow = s + x[:, None] * u + h[:, None] * n
        wrist = s + dc[:, None] * u
        Pa = _min_rot(H0[b] - H0[a], elbow - s) @ P0[a]
        Pb = _min_rot(H0[c] - H0[b], wrist - elbow) @ P0[b]
        P[a], P[b], P[c] = Pa, Pb, P0[c]                   # end bone keeps the A0 world (armature) rotation
        st[degenerate[e]] |= STATUS["DEGENERATE_PAIR"]
        status[e] = st
    basis = basis_from_pose(rig, P)
    chain = {b for e in effs for b in EFFECTORS[e]["chain"]}
    out = {k: (basis[k] if k in chain else v) for k, v in base_basis.items()}     # same keyed channels as A0; others bit-identical
    Pf, Hf, _ = armature_fk(rig, out, T)
    Lf = tgt.landmarks(Pf, Hf, frac)
    rep = {"status": status, "desired": target, "realized": {e: Lf[e] for e in effs},
           "effector_residual": {e: np.linalg.norm(Lf[e] - target[e], axis=-1) for e in effs}}
    rr = {}
    for r in rels:
        rr.setdefault(r.effector, []).append((r.ref, np.linalg.norm((Lf[r.effector] - Lf[r.ref]) - r.offset, axis=-1), r.weight))
    rep["relation_residual"] = rr
    rep["changed_bones"] = sorted({b for e in effs for b in EFFECTORS[e]["chain"]})
    return out, rep


# ------------------------------------------------------------------------------------------------- metrics --------
def relation_metrics(src, L, tgt, pairs=EVAL_PAIRS, active=ACTIVE_NORM):
    """Body-normalised relation fidelity of a realization (target landmarks L) against the source.
    For each pair: normalised distance deviation |d_t/s_t - d_s/s_s| and normalised offset deviation
    |(a_t - b_t)/s_t - (a_s - b_s)/s_s| (armature axes), over all frames and over ACTIVE frames (d_s/s_s < active).
    Returned in units of limb length (x100 = %)."""
    out = {}
    for a, b, sc in pairs:
        if a not in src.points or b not in src.points or a not in L or b not in L:
            continue
        ss, st_ = src.scale[sc], tgt.limb_len(sc)
        vs = (src.points[a] - src.points[b]) / ss[:, None]
        vt = (L[a] - L[b]) / st_
        ds, dt = np.linalg.norm(vs, axis=-1), np.linalg.norm(vt, axis=-1)
        dd = np.abs(dt - ds)
        dv = np.linalg.norm(vt - vs, axis=-1)
        act = ds < active
        out[f"{a}|{b}"] = {"dist_dev": dd, "offset_dev": dv, "active": act, "src_norm_dist": ds, "tgt_norm_dist": dt}
    return out


def limb_dirs(P, H, Tl, bones):
    return {b: unit(Tl[b] - H[b]) for b in bones}


def angle_deg(a, b):
    return np.degrees(np.arccos(np.clip(np.einsum("...i,...i->...", unit(a), unit(b)), -1, 1)))


# ---------------------------------------------------------------------------------------------- rig variants ------
def make_variant(rest_json, spec):
    """Controlled synthetic BaseRig variant (NOT a real asset).  spec: {"scale": {bone: factor}, "merge": [[keep, drop]]}.
    Scaling a bone moves its tail (along its own axis) and translates every descendant; merging `drop` into `keep`
    (drop must be keep's only spine child) makes keep span to drop's tail, re-parents drop's children to keep and
    re-aims keep's matrix_local (minimal rotation of its Y axis).  Rest orientations of all other bones unchanged."""
    d = copy.deepcopy(json.loads(Path(rest_json).read_text()))
    bones = d["bones"]
    children = {}
    for n, b in bones.items():
        children.setdefault(b["parent"], []).append(n)

    def desc(n):
        out = []
        for c in children.get(n, []):
            out += [c] + desc(c)
        return out

    def move(n, delta):
        for m in [n] + desc(n):
            b = bones[m]
            b["head"] = list(np.asarray(b["head"]) + delta)
            b["tail"] = list(np.asarray(b["tail"]) + delta)
            M = np.asarray(b["matrix_local"])
            M[:3, 3] += delta
            b["matrix_local"] = M.tolist()
    for n, f in spec.get("scale", {}).items():
        b = bones[n]
        h, t = np.asarray(b["head"]), np.asarray(b["tail"])
        new_t = h + f * (t - h)
        delta = new_t - t
        b["tail"] = list(new_t)
        for c in children.get(n, []):
            ch = np.asarray(bones[c]["head"])
            if np.linalg.norm(ch - t) < 1e-3 * max(1.0, np.linalg.norm(t - h)):   # connected child -> follow the tail
                move(c, delta)
            else:                                                                  # offset child -> scale the offset too
                move(c, (f - 1.0) * (ch - h))
    for keep, drop in spec.get("merge", []):
        bk, bd = bones[keep], bones[drop]
        h, t_old, t_new = np.asarray(bk["head"]), np.asarray(bk["tail"]), np.asarray(bd["tail"])
        M = np.asarray(bk["matrix_local"])
        R = M[:3, :3] / np.linalg.norm(M[:3, :3], axis=0, keepdims=True)
        y0, y1 = unit(t_old - h), unit(t_new - h)
        Rm = _min_rot(y0[None], y1[None])[0]
        sc = np.linalg.norm(M[:3, :3], axis=0)
        M[:3, :3] = (Rm @ R) * sc
        bk["matrix_local"] = M.tolist()
        bk["tail"] = list(t_new)
        for c in children.get(drop, []):
            bones[c]["parent"] = keep
        del bones[drop]
        children = {}
        for n, b in bones.items():
            children.setdefault(b["parent"], []).append(n)
    d["rig_id"] = d["rig_id"] + "__variant__" + spec["id"]
    d["provenance"] = dict(d.get("provenance", {}), w160_controlled_variant=spec)
    return d
