"""Rotation utilities (numpy only).  Matrices act on column vectors; quaternions are explicit about order."""

from __future__ import annotations

import numpy as np


def rotvec_to_matrix(rv):
    rv = np.asarray(rv, float)
    th = np.linalg.norm(rv, axis=-1, keepdims=True)
    k = np.divide(rv, th, out=np.zeros_like(rv), where=th > 0)
    K = np.zeros(rv.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -k[..., 2], k[..., 1], k[..., 2]
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 0], -k[..., 1], k[..., 0]
    s, c = np.sin(th)[..., None], np.cos(th)[..., None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def matrix_to_quat_wxyz(R):
    """Shepperd conversion, w >= 0, unit norm.  Non-finite input propagates as NaN (never silently identity)."""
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


def matrix_to_rotvec(R):
    q = matrix_to_quat_wxyz(R)
    w = np.clip(q[..., 0], -1, 1)
    v = q[..., 1:]
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    ang = 2 * np.arctan2(n[..., 0], w)[..., None]
    return np.divide(v * ang, n, out=np.zeros_like(v), where=n > 1e-15)


def xyzw_to_matrix(q):
    q = np.asarray(q, float)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def quat_xyzw(R, continuity=True):
    """(T,3,3) -> (T,4) xyzw with optional hemisphere continuity along the first axis."""
    q = matrix_to_quat_wxyz(R)
    if continuity:
        for t in range(1, len(q)):
            if np.dot(q[t], q[t - 1]) < 0:
                q[t] = -q[t]
    return q[..., [1, 2, 3, 0]]


def geodesic_deg(R1, R2):
    R = np.swapaxes(np.asarray(R1, float), -1, -2) @ np.asarray(R2, float)
    c = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(c))


def orthonormal_error(R):
    R = np.asarray(R, float)
    return float(np.abs(np.swapaxes(R, -1, -2) @ R - np.eye(3)).max()), float(np.abs(np.linalg.det(R) - 1).max())


def polar_so3(M):
    """Nearest rotation (Frobenius) to M: the SO(3) factor of the polar decomposition."""
    u, _, vt = np.linalg.svd(np.asarray(M, float))
    d = np.sign(np.linalg.det(u @ vt))
    u = u.copy()
    u[..., :, -1] *= np.asarray(d)[..., None]
    return u @ vt


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def two_vector_rotation(y_from, h_from, y_to, h_to):
    """Rotation D with D y_from = y_to and D maps h_from (made perpendicular to y_from) onto h_to (made perpendicular)."""
    def frame(y, h):
        y = unit(y)
        h = unit(h - np.einsum("...i,...i->...", h, y)[..., None] * y)
        return np.stack([y, h, np.cross(y, h)], axis=-1)
    return frame(y_to, h_to) @ np.swapaxes(frame(y_from, h_from), -1, -2)


def swing_twist(R_ref, R, axis_col=1):
    """E = R_ref^T R -> (direction change of the axis column in degrees, signed twist about it, full geodesic).
    The direction angle is computed robustly (atan2 of cross / dot on normalised axes)."""
    E = np.swapaxes(R_ref, -1, -2) @ R
    q = matrix_to_quat_wxyz(E)
    tw = 2 * np.degrees(np.arctan2(q[..., 1 + axis_col], q[..., 0]))
    tw = (tw + 180) % 360 - 180
    a = unit(np.asarray(R_ref)[..., :, axis_col])
    b = unit(np.asarray(R)[..., :, axis_col])
    direction = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.einsum("...i,...i->...", a, b)))
    return direction, tw, geodesic_deg(R_ref, R)


def vector_angle_deg(a, b):
    a, b = unit(a), unit(b)
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.einsum("...i,...i->...", a, b)))
