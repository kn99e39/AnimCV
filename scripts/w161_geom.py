"""W161 geometry helpers (numpy + torch): 6D rotations, SO(3) log/exp, slerp fill, FK / LBS landmarks, capsule
self-occlusion, evidence features shared by real and synthetic data."""
from __future__ import annotations

import numpy as np

import w161_common as C

PARENTS = C.PARENTS
# landmark vertex sets (indices into the 6,890-vertex mesh); filled by landmark_sets()
N_LM_V = 16


# ------------------------------------------------------------------------------------------------- numpy --------
def rot_to_6d(R):
    return np.concatenate([R[..., :, 0], R[..., :, 1]], -1)


def so3_log(R):
    R = np.asarray(R, float)
    tr = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1.0, 1.0)
    th = np.arccos(tr)
    w = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.sin(th)
    small = s < 1e-6
    k = np.where(small[..., None], 0.5, th[..., None] / (2 * np.where(small, 1.0, s)[..., None]))
    out = w * k
    # near pi: use the symmetric part
    big = th > np.pi - 1e-3
    if np.any(big):
        Rb = R[big]
        B = (Rb + np.eye(3)) / 2
        ax = np.sqrt(np.clip(np.diagonal(B, axis1=-2, axis2=-1), 0, None))
        sgn = np.sign(np.stack([np.ones(len(Rb)), np.sign(B[:, 0, 1] + 1e-12), np.sign(B[:, 0, 2] + 1e-12)], -1))
        out[big] = ax * sgn * th[big][:, None]
    return out


def geodesic(R1, R2):
    M = np.swapaxes(R1, -1, -2) @ R2
    return np.arccos(np.clip((np.trace(M, axis1=-2, axis2=-1) - 1) / 2, -1.0, 1.0))


def quat_from_R(R):
    R = np.asarray(R, float)
    q = np.zeros(R.shape[:-2] + (4,))
    tr = np.trace(R, axis1=-2, axis2=-1)
    q[..., 0] = np.sqrt(np.clip(1 + tr, 0, None)) / 2
    q[..., 1] = np.sqrt(np.clip(1 + R[..., 0, 0] - R[..., 1, 1] - R[..., 2, 2], 0, None)) / 2 * np.sign(R[..., 2, 1] - R[..., 1, 2] + 1e-15)
    q[..., 2] = np.sqrt(np.clip(1 - R[..., 0, 0] + R[..., 1, 1] - R[..., 2, 2], 0, None)) / 2 * np.sign(R[..., 0, 2] - R[..., 2, 0] + 1e-15)
    q[..., 3] = np.sqrt(np.clip(1 - R[..., 0, 0] - R[..., 1, 1] + R[..., 2, 2], 0, None)) / 2 * np.sign(R[..., 1, 0] - R[..., 0, 1] + 1e-15)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def R_from_quat(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def slerp_fill(R, avail, max_gap=None):
    """R (T,J,3,3) with avail (T,) bool -> filled copy: interior gaps slerped per joint, ends held.  All-unavailable ->
    identity.  With ``max_gap`` (W159 rule): a key gap (b - a) > max_gap holds the earlier key instead of slerping."""
    R = np.array(R, float)
    T = len(R)
    idx = np.where(avail)[0]
    if len(idx) == 0:
        R[:] = np.eye(3)
        return R
    R[:idx[0]] = R[idx[0]]
    R[idx[-1] + 1:] = R[idx[-1]]
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a <= 1:
            continue
        if max_gap is not None and b - a > max_gap:
            R[a + 1:b] = R[a]
            continue
        qa, qb = quat_from_R(R[a]), quat_from_R(R[b])
        dot = (qa * qb).sum(-1, keepdims=True)
        qb = np.where(dot < 0, -qb, qb)
        dot = np.abs(dot)
        th = np.arccos(np.clip(dot, -1, 1))
        for t in range(a + 1, b):
            u = (t - a) / (b - a)
            s = np.sin(th)
            wa = np.where(s > 1e-6, np.sin((1 - u) * th) / np.maximum(s, 1e-12), 1 - u)
            wb = np.where(s > 1e-6, np.sin(u * th) / np.maximum(s, 1e-12), u)
            q = wa * qa + wb * qb
            R[t] = R_from_quat(q / np.linalg.norm(q, axis=-1, keepdims=True))
    return R


def fk_local(R, Jrest):
    """Pelvis-frame FK (root rotation ignored, pelvis at origin): R (...,24,3,3), Jrest (24,3) -> P (...,24,3), G."""
    sh = R.shape[:-3]
    G = np.zeros(sh + (24, 3, 3))
    P = np.zeros(sh + (24, 3))
    G[..., 0, :, :] = np.eye(3)
    for j in range(1, 24):
        p = PARENTS[j]
        G[..., j, :, :] = G[..., p, :, :] @ R[..., j, :, :]
        P[..., j, :] = P[..., p, :] + np.einsum("...ij,j->...i", G[..., p, :, :], Jrest[j] - Jrest[p])
    return P, G


def lbs_points(G, P, Jrest, vrest, w):
    """Linear blend skinning without pose blend shapes. G (...,24,3,3), P (...,24,3) global joint frames, Jrest (24,3),
    vrest (n,3), w (n,24) -> (...,n,3)."""
    A = P - np.einsum("...jab,jb->...ja", G, Jrest)
    Rv = np.einsum("nj,...jab->...nab", w, G)
    tv = np.einsum("nj,...ja->...na", w, A)
    return np.einsum("...nab,nb->...na", Rv, vrest) + tv


# --------------------------------------------------------------------------------------- landmarks / regions -----
_LM = None


def landmark_sets():
    """Vertex sets for the 4 landmarks (face nose v332, head centre, left hand centre, right hand centre): (4, N_LM_V)
    indices (nose repeated)."""
    global _LM
    if _LM is None:
        body = C.Body("neutral")
        reg = C.regions(body)
        v, _ = body.rest(np.zeros(10))
        sets = [np.full(N_LM_V, C.NOSE_VERTEX)]
        for name in ("head", "hand_L", "hand_R"):
            idx = reg[name]
            sets.append(idx[C.fps_subset(v[idx], N_LM_V)])
        _LM = np.stack(sets)
    return _LM


def landmark_rest(body, betas):
    """-> Jrest (24,3), vrest (4*N_LM_V,3), weights (4*N_LM_V,24)."""
    v, J = body.rest(betas)
    idx = landmark_sets().reshape(-1)
    return J, v[idx], body.W[idx]


def landmarks_from(G, P, Jrest, vrest, w):
    pts = lbs_points(G, P, Jrest, vrest, w)
    return pts.reshape(pts.shape[:-2] + (4, N_LM_V, 3)).mean(-2)


# ------------------------------------------------------------------------------------------ capsule occlusion -----
CAPSULES = [(0, 3, 0.12), (3, 6, 0.13), (6, 9, 0.14), (9, 12, 0.08), (12, 15, 0.09), (1, 4, 0.08), (4, 7, 0.06), (2, 5, 0.08),
            (5, 8, 0.06), (16, 18, 0.05), (18, 20, 0.04), (17, 19, 0.05), (19, 21, 0.04), (20, 22, 0.04), (21, 23, 0.04),
            (13, 16, 0.06), (14, 17, 0.06)]
# keypoint (K35) -> capsules it lies on (excluded from its own occlusion test)
_KP_JOINT = [15, 15, 15, 15, 15, 16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8, 10, 10, 7, 11, 11, 8, 15, 15, 15, 15, 15, 15,
             20, 22, 22, 21, 23, 23]


def occluded(Xc, Jc):
    """Xc (T,K,3) keypoint points and Jc (T,24,3) joints in the camera frame -> (T,K) bool: the camera ray to the point
    passes through a body capsule not attached to the keypoint's joint, in front of the point."""
    T, K = Xc.shape[:2]
    out = np.zeros((T, K), bool)
    d = Xc / np.maximum(np.linalg.norm(Xc, axis=-1, keepdims=True), 1e-9)          # ray directions
    zk = np.linalg.norm(Xc, axis=-1)
    own_all = np.array(_KP_JOINT)
    us = np.linspace(0, 1, 9)
    for (a, b, r) in CAPSULES:
        Q = Jc[:, a, None] + us[None, :, None] * (Jc[:, b] - Jc[:, a])[:, None]          # (T,9,3) segment samples
        t = np.einsum("tkc,tsc->tks", d, Q)                                             # depth along each ray
        dist = np.linalg.norm(Q[:, None] - t[..., None] * d[:, :, None], axis=-1)      # (T,K,9)
        hit = ((dist < r) & (t > 0) & (t < zk[..., None] - r - 0.02)).any(-1)
        hit[:, (own_all == a) | (own_all == b)] = False
        out |= hit
    return out


# ------------------------------------------------------------------------------------------ evidence features -----
TORSO_KP = (5, 6, 11, 12)
N_EV_FEAT = 9


def evidence_features(xy, sc, box, K, inmask, nearother, depth=None):
    """xy (T,35,2) px, sc (T,35), box (T,4) square xyxy (NaN = none), K (3,3), inmask / nearother (T,35) {0,1},
    depth (T,35) relative inverse depth or None -> (T,35,9) features
    [u, v, ray_x, ray_y, score, in_mask, near_other, depth, present]."""
    T = len(xy)
    F = np.zeros((T, C.K, N_EV_FEAT), np.float32)
    hasbox = np.isfinite(box).all(1)
    c = (box[:, :2] + box[:, 2:]) / 2
    s = (box[:, 2] - box[:, 0])[:, None]
    present = hasbox[:, None] & np.isfinite(xy).all(-1) & (sc > 0)
    uv = np.clip((xy - c[:, None]) / np.where(hasbox, s[:, 0], 1.0)[:, None, None], -1.5, 1.5)
    ray = (c - K[:2, 2]) / np.array([K[0, 0], K[1, 1]])
    F[..., 0:2] = np.where(present[..., None], uv, 0)
    F[..., 2:4] = np.where(hasbox[:, None, None], ray[:, None, :], 0)
    F[..., 4] = np.where(present, sc, 0)
    F[..., 5] = np.where(present, inmask, 0)
    F[..., 6] = np.where(present, nearother, 0)
    if depth is not None:
        dt = np.nanmedian(np.where(present[:, list(TORSO_KP)] & np.isfinite(depth[:, list(TORSO_KP)]), depth[:, list(TORSO_KP)], np.nan), axis=1)
        ok = present & np.isfinite(depth) & np.isfinite(dt)[:, None] & (np.abs(dt)[:, None] > 1e-6)
        F[..., 7] = np.where(ok, np.clip((depth - dt[:, None]) / np.where(np.isfinite(dt) & (np.abs(dt) > 1e-6), np.abs(dt), 1.0)[:, None], -1, 1), 0)
    F[..., 8] = present
    return np.nan_to_num(F)


# --------------------------------------------------------------------------------------------------- torch --------
def t_rot6d_to_R(x):
    import torch
    a1, a2 = x[..., :3], x[..., 3:]
    b1 = torch.nn.functional.normalize(a1, dim=-1)
    b2 = torch.nn.functional.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], -1)


def t_R_to_6d(R):
    import torch
    return torch.cat([R[..., :, 0], R[..., :, 1]], -1)


def t_geodesic(R1, R2):
    """Geodesic angle via atan2 (finite gradient at zero error)."""
    import torch
    M = R1.transpose(-1, -2) @ R2
    c = (M[..., 0, 0] + M[..., 1, 1] + M[..., 2, 2] - 1) / 2
    w = torch.stack([M[..., 2, 1] - M[..., 1, 2], M[..., 0, 2] - M[..., 2, 0], M[..., 1, 0] - M[..., 0, 1]], -1)
    s = torch.sqrt((w * w).sum(-1) + 1e-12) / 2
    return torch.atan2(s, c)


def t_fk_local(R, Jrest):
    """R (B,T,24,3,3), Jrest (B,24,3) -> P (B,T,24,3), G (B,T,24,3,3); root rotation ignored, pelvis at origin."""
    import torch
    B, T = R.shape[:2]
    eye = torch.eye(3, device=R.device, dtype=R.dtype).expand(B, T, 3, 3)
    Gs, Ps = [eye], [torch.zeros(B, T, 3, device=R.device, dtype=R.dtype)]
    for j in range(1, 24):
        p = int(PARENTS[j])
        Gs.append(Gs[p] @ R[:, :, j])
        off = (Jrest[:, j] - Jrest[:, p])[:, None, :, None]
        Ps.append(Ps[p] + (Gs[p] @ off)[..., 0])
    return torch.stack(Ps, 2), torch.stack(Gs, 2)


def t_landmarks(G, P, Jrest, vrest, w):
    """G (B,T,24,3,3), P (B,T,24,3), Jrest (B,24,3), vrest (B,n,3), w (B,n,24) -> (B,T,4,3)."""
    import torch
    A = P - torch.einsum("BTjxy,Bjy->BTjx", G, Jrest)
    Rv = torch.einsum("bnj,btjac->btnac", w, G)
    tv = torch.einsum("bnj,btja->btna", w, A)
    pts = torch.einsum("btnac,bnc->btna", Rv, vrest) + tv
    B, T = pts.shape[:2]
    return pts.reshape(B, T, 4, N_LM_V, 3).mean(3)
