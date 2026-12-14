"""EXPERIMENTAL (W151, opt-in): chain-aware spine transfer for a non-isomorphic source/target spine.

W150 ``smpl24_to_baserig_full_v1`` drives BaseRig spine_01/03/05 one-to-one from SMPL spine1/2/3 segments and leaves
spine_02/04 at identity basis, so the target chain inherits target rest curvature and short source segments steer long
target bones.  This module replaces ONLY the spine_01..spine_04 desired rotations; everything else is the W150 transfer.

Correspondence (declared in W151 before evaluation):

  source chain   pelvis -> spine1 -> spine2 -> spine3 -> neck          (segments owned by pelvis, spine1, spine2, spine3)
  target chain   spine_01.head -> spine_01..spine_05 tails -> neck_01.head
                 (the spine_05.tail -> neck_01.head attachment is rigid in the spine_05 frame)
  anchors        spine_01.head == pelvis joint,  neck_01.head == neck joint (normalised arc length 0 and 1)
  thorax anchor  spine_05 keeps the W150 desired rotation  W = Q_spine3 . D . R_rest  (HARD); hence clavicles, neck,
                 head and arms keep their W150 desired rotations and channel values exactly
  spine_01..04   bone j spans the normalised target arc interval [v_{j-1}, v_j]; its axis follows the POSED source chord
                 between the source-polyline points at the same normalised arc lengths (chord fidelity, HARD by
                 construction); its twist comes from a continuous rotation field along the source chain:
                 knots = source segment arc midpoints carrying the segment owners' pelvis-relative rotations (pelvis = I),
                 geodesic (slerp) interpolation between knots, clamped at the ends;
                 W_j = Swing(y(W0_j) -> chord_j) . W0_j,   W0_j = Field(mid_j) . D_j . R_rest_j,
                 D_j = two-vector rest correspondence (rig rest axis -> source REST chord of the same interval; forward
                 secondary as for W150 spine bones).  At the source rest pose the target spine takes the source rest
                 chord directions (the same rest-equivalence convention as every W150 driven bone).

Chain-consistency of the thorax anchor: spine_05's interval [v_4, v_5] lies inside the last source segment
(spine3 -> neck) iff v_4 >= u_3; then its chord equals the W150 spine_05 direction exactly.  Checked per frame and
reported (``thorax_interval_inside_last_segment``); the anchor stays hard either way.

Nothing here edits source states, rig assets, W150 profiles or the W150 default path; selection is explicit
(``python -m hmr_native animate --scope full_chain``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .profiles import SMPL24_BASERIG_FULL, TransferProfile
from .rotation import matrix_to_rotvec, quat_xyzw, rotvec_to_matrix, two_vector_rotation, unit, xyzw_to_matrix
from .transfer import BODY_AXES, RIG_FRONT, RIG_UP, SOURCE_FRONT_UP, TransferResult, armature_fk, transfer


@dataclass(frozen=True)
class ChainSpec:
    chain_id: str
    source_joints: tuple     # polyline joints, first = anchor (pelvis), last = end anchor (neck)
    target_bones: tuple      # consecutive target bones from the start anchor
    end_bone: str            # its HEAD is the target end anchor (rigidly attached to target_bones[-1])
    anchor_bone: str         # keeps the base-profile desired rotation (thorax anchor)

    def to_dict(self):
        return {"chain_id": self.chain_id, "source_joints": list(self.source_joints), "target_bones": list(self.target_bones),
                "end_bone": self.end_bone, "anchor_bone": self.anchor_bone}


SMPL_BASERIG_SPINE = ChainSpec("smpl_spine4seg_to_baserig_spine5_v1", ("pelvis", "spine1", "spine2", "spine3", "neck"),
                               ("spine_01", "spine_02", "spine_03", "spine_04", "spine_05"), "neck_01", "spine_05")


@dataclass(frozen=True)
class ChainProfile:
    profile_id: str
    base: TransferProfile
    chain: ChainSpec
    unsupported: tuple

    @property
    def source_skeleton(self):
        return self.base.source_skeleton

    @property
    def chain_bones(self):
        return tuple(b for b in self.chain.target_bones if b != self.chain.anchor_bone)

    @property
    def channels(self):
        extra = [b for b in self.chain.target_bones if b not in self.base.channels]
        return self.base.channels + extra

    def to_dict(self):
        return {"profile_id": self.profile_id, "base_profile": self.base.profile_id, "chain": self.chain.to_dict(),
                "chain_driven": list(self.chain_bones), "unsupported": dict(self.unsupported), "status": "EXPERIMENTAL_W151_OPT_IN"}


SMPL24_BASERIG_FULL_CHAIN = ChainProfile(
    "smpl24_to_baserig_full_chain_v1", SMPL24_BASERIG_FULL, SMPL_BASERIG_SPINE,
    tuple(u for u in SMPL24_BASERIG_FULL.unsupported if u[0] != "spine 3 -> 5") + (
        ("spine 4 -> 5 (chain)", "spine_01..04 follow posed source chords at matched normalised arc length (pelvis..neck), twist "
                                 "from a slerp rotation field; spine_05 keeps the W150 thorax rotation; no one-to-one per-bone "
                                 "source segment exists for spine_01..04"),))

CHAIN_SCOPES = {"full_chain": SMPL24_BASERIG_FULL_CHAIN}


# ------------------------------------------------------------------------------------------------- geometry ----------
def min_rotation(a, b):
    """Minimal rotation taking unit direction a onto b (T,3) -> (T,3,3)."""
    a, b = unit(a), unit(b)
    v = np.cross(a, b)
    c = np.clip(np.einsum("ti,ti->t", a, b), -1.0, 1.0)
    if np.any(c < -1 + 1e-9):
        raise ValueError("antiparallel swing is undefined")
    K = np.zeros(a.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    K[..., 1, 0], K[..., 2, 0], K[..., 2, 1] = v[..., 2], -v[..., 1], v[..., 0]
    return np.eye(3) + K + K @ K / (1.0 + c)[..., None, None]


def slerp(R0, R1, t):
    """Geodesic interpolation R0 . exp(t log(R0^T R1)), t (T,)."""
    rel = matrix_to_rotvec(np.swapaxes(R0, -1, -2) @ R1)
    return R0 @ rotvec_to_matrix(rel * np.asarray(t, float)[..., None])


def polyline_point(segments, cum, u):
    """Point at normalised arc length u (T,) on a polyline given per-segment vectors (T,S,3) and normalised cumulative
    breakpoints cum (T,S+1)."""
    T, S, _ = segments.shape
    pts = np.concatenate([np.zeros((T, 1, 3)), np.cumsum(segments, axis=1)], axis=1)
    out = np.zeros((T, 3))
    for t in range(T):
        i = int(np.clip(np.searchsorted(cum[t], u[t], side="right") - 1, 0, S - 1))
        w = (u[t] - cum[t, i]) / max(cum[t, i + 1] - cum[t, i], 1e-12)
        out[t] = pts[t, i] + w * segments[t, i]
    return out


def rotation_field(knots_u, knots_R, u):
    """Piecewise-geodesic rotation field: knots_u (T,K) increasing, knots_R (T,K,3,3); clamped outside."""
    T, K = knots_u.shape
    out = np.zeros((T, 3, 3))
    for t in range(T):
        if u[t] <= knots_u[t, 0]:
            out[t] = knots_R[t, 0]
        elif u[t] >= knots_u[t, -1]:
            out[t] = knots_R[t, -1]
        else:
            i = int(np.searchsorted(knots_u[t], u[t], side="right") - 1)
            w = (u[t] - knots_u[t, i]) / (knots_u[t, i + 1] - knots_u[t, i])
            out[t] = slerp(knots_R[t, i][None], knots_R[t, i + 1][None], np.array([w]))[0]
    return out


def source_chain(state, A, Q, spec):
    """Rest and posed source chain segment vectors in armature axes (pelvis-relative) and normalised breakpoints."""
    sk = state.skeleton
    M = A @ BODY_AXES[sk.skeleton_id].T
    idx = [sk.index(j) for j in spec.source_joints]
    for p, c in zip(idx[:-1], idx[1:]):
        if sk.parents[c] != p:
            raise ValueError(f"source chain {spec.source_joints} is not a parent chain")
    off = state.arrays["rest_offsets"]
    rest = np.stack([np.einsum("ij,tj->ti", M, off[:, c]) for c in idx[1:]], axis=1)                # (T,S,3)
    posed = np.stack([np.einsum("tij,tj->ti", Q[:, p], rest[:, s]) for s, p in enumerate(idx[:-1])], axis=1)
    lens = np.linalg.norm(rest, axis=-1)
    cum = np.concatenate([np.zeros((len(lens), 1)), np.cumsum(lens, axis=1)], axis=1)
    return rest, posed, cum / cum[:, -1:], idx


def target_chain(rig, spec):
    """Target bone lengths + rigid attachment (spine_05.tail -> neck_01.head) and normalised breakpoints."""
    lens = [rig.bones[b]["len"] for b in spec.target_bones]
    last = rig.bones[spec.target_bones[-1]]
    tail = last["head"] + last["R"][:, 1] * last["len"]
    attach = rig.bones[spec.end_bone]["head"] - tail
    for a, b in zip(spec.target_bones[:-1], spec.target_bones[1:]):
        if rig.bones[b]["parent"] != a:
            raise ValueError(f"target chain {spec.target_bones} is not a parent chain")
    if rig.bones[spec.end_bone]["parent"] != spec.target_bones[-1]:
        raise ValueError("end bone must be a child of the last chain bone")
    L = np.array(lens + [float(np.linalg.norm(attach))])
    v = np.concatenate([[0.0], np.cumsum(L)]) / L.sum()
    return v, attach


# ------------------------------------------------------------------------------------------------- transfer ----------
@dataclass
class ChainResult(TransferResult):
    chain: dict = None


def chain_transfer(state, rig, A, cprof: ChainProfile, continuity=True):
    base = transfer(state, rig, A, cprof.base, continuity=continuity)
    spec = cprof.chain
    T = state.frames
    Q = base.Q
    rest, posed, u, idx = source_chain(state, A, Q, spec)
    v, attach = target_chain(rig, spec)
    knots_u = 0.5 * (u[:, :-1] + u[:, 1:])
    knots_R = np.stack([Q[:, p] for p in idx[:-1]], axis=1)
    sk = state.skeleton
    front, up = SOURCE_FRONT_UP[sk.skeleton_id]
    M = A @ BODY_AXES[sk.skeleton_id].T
    W, D = dict(base.W), dict(base.D)
    chords, rest_chords, field = {}, {}, {}
    for j, bone in enumerate(spec.target_bones):
        a_, b_ = np.full(T, v[j]), np.full(T, v[j + 1])
        c = polyline_point(posed, u, b_) - polyline_point(posed, u, a_)
        rc = polyline_point(rest, u, b_) - polyline_point(rest, u, a_)
        chords[bone], rest_chords[bone] = unit(c), unit(rc)
        if bone == spec.anchor_bone:
            continue
        R_rest = rig.bones[bone]["R"]
        use_up = abs(float(unit(R_rest[:, 1]) @ RIG_FRONT)) > 0.7
        h_rig, h_s = (RIG_UP, M @ up) if use_up else (RIG_FRONT, M @ front)
        D[bone] = two_vector_rotation(np.broadcast_to(R_rest[:, 1], (T, 3)), np.broadcast_to(h_rig, (T, 3)), unit(rc),
                                      np.broadcast_to(h_s, (T, 3)))
        F = rotation_field(knots_u, knots_R, np.full(T, 0.5 * (v[j] + v[j + 1])))
        field[bone] = F
        W0 = F @ D[bone] @ R_rest
        W[bone] = min_rotation(W0[:, :, 1], chords[bone]) @ W0
    basis, pose = {}, {}
    for n in rig.order:
        b = rig.bones[n]
        par = b["parent"]
        if n in W:
            basis[n] = (b["R"].T @ W[n]) if par is None else (b["R"].T @ rig.bones[par]["R"] @ np.swapaxes(pose[par], -1, -2) @ W[n])
        else:
            basis[n] = np.broadcast_to(np.eye(3), (T, 3, 3)).copy()
        pose[n] = (b["R"] @ basis[n]) if par is None else (pose[par] @ rig.bones[par]["R"].T @ b["R"] @ basis[n])
    values = {"__object__": base.values["__object__"]}
    for ch in cprof.channels[1:]:
        values[ch] = quat_xyzw(basis[ch], continuity)
    inside = u[:, -2] <= v[len(spec.target_bones) - 1] + 1e-12
    prov = dict(base.provenance)
    prov["profile"] = cprof.to_dict()
    chain = {"source_breakpoints": u, "target_breakpoints": v, "attach_rest": attach, "chords": chords, "rest_chords": rest_chords,
             "field": field, "thorax_interval_inside_last_segment": inside, "source_rest_segments": rest, "source_posed_segments": posed}
    return ChainResult(values, W, D, basis, Q, prov, chain)


def chain_positions(rig, basis, spec, T):
    """Target chain polyline points (armature space, rig units): spine_01.head, chain tails, end_bone.head."""
    P, H, Tl = armature_fk(rig, basis, T=T)
    pts = [H[spec.target_bones[0]]] + [Tl[b] for b in spec.target_bones] + [H[spec.end_bone]]
    return np.stack(pts, axis=1), P, H, Tl


def recover_basis(values, channels):
    return {c: xyzw_to_matrix(np.asarray(values[c])) for c in channels if c != "__object__"}
