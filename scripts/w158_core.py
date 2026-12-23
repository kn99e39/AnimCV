"""W158 Conditional Motion Completion -- shared contract (numpy + torch; scratch experiment, not Production).

Representation / output contract
  * 17-joint FrameBank skeleton (``w157_semantics.J17``), OpenCV camera frame (x right, y down, z forward), metres,
    root-relative (pelvis = 0).  This is a joint-position state; it is NOT the HMR-native rotation state.
  * One "track" = one actor of one sequence, rows at their REAL timestamps (seconds).  Rows of an estimator population
    are whatever frames the frozen estimator produced (HMR 2.0b: 3DPW VAL every 3rd 30 fps frame = 10 fps, TEST every
    5th = 6 fps).  No resampling: every temporal quantity uses the real time gaps.
  * The completer maps an estimator window (L rows: pose, inference-available detector confidence, time offsets
    [, frozen visual features]) to a corrected pose for every row: y = x + delta (zero-initialised delta, so the
    untrained model is exactly identity), pelvis re-rooted to 0.  Inference reads only the centre row of a window
    centred on each row (context limited to |dt| <= CONTEXT_MAX_S).  GT, GT visibility and GT error masks are never
    model inputs.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import w157_semantics as S  # noqa: E402

J = 17
PARENT = (-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 9, 8, 11, 12, 8, 14, 15)
LIMB_BONES = ((12, 13), (15, 16), (2, 3), (5, 6))          # child joints of (upper, lower) bones: L arm, R arm, L leg, R leg
LIMB_JOINTS4 = ((11, 12, 13), (14, 15, 16), (1, 2, 3), (4, 5, 6))
HINGE = ((11, 12, 13), (14, 15, 16), (1, 2, 3), (4, 5, 6))   # elbow / knee interior angle at the middle joint
REGIONS = {"arms": (12, 13, 15, 16), "legs": (2, 3, 5, 6), "torso_head": (1, 4, 7, 8, 9, 10, 11, 14)}
END_EFFECTORS = (13, 16, 3, 6)
KNOWN_CONF_JOINTS = tuple(sorted(S.OP18_TO_17))            # joints with a shipped-detector (OpenPose) confidence
L_WIN = 16
CENTRE = 7
CONTEXT_MAX_S = 2.0
TIME_FREQS_HZ = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


# ===================================================================================================== numpy ===
def bones_of(P):
    P = np.asarray(P, float)
    return np.stack([P[..., j, :] - P[..., PARENT[j], :] for j in range(1, J)], -2)


def bone_lengths(P):
    return np.linalg.norm(bones_of(P), axis=-1)


def mpjpe(Y, G):
    return np.linalg.norm(np.asarray(Y) - np.asarray(G), axis=-1).mean(-1)


def region_err(Y, G):
    d = np.linalg.norm(np.asarray(Y) - np.asarray(G), axis=-1)
    return {k: d[..., list(v)].mean(-1) for k, v in REGIONS.items()}


def procrustes(Y, G):
    """Similarity-aligned Y onto G per row (n, J, 3)."""
    Y, G = np.asarray(Y, float), np.asarray(G, float)
    mu_y, mu_g = Y.mean(-2, keepdims=True), G.mean(-2, keepdims=True)
    y, g = Y - mu_y, G - mu_g
    M = np.einsum("nji,njk->nik", y, g)
    U, s, Vt = np.linalg.svd(M)
    d = np.sign(np.linalg.det(np.einsum("nij,njk->nik", U, Vt)))
    D = np.ones_like(s)
    D[:, -1] = d
    R = np.einsum("nij,nj,njk->nik", U, D, Vt)
    sc = (s * D).sum(-1) / np.maximum((y ** 2).sum((-1, -2)), 1e-12)
    return sc[:, None, None] * np.einsum("nji,nik->njk", y, R) + mu_g


def pa_mpjpe(Y, G):
    return mpjpe(procrustes(Y, G), G)


def hinge_angle(P):
    P = np.asarray(P, float)
    out = []
    for a, b, c in HINGE:
        out.append(S.angle(P[..., a, :] - P[..., b, :], P[..., c, :] - P[..., b, :]))
    return np.stack(out, -1)


def articulation_err(Y, G):
    return np.abs(hinge_angle(Y) - hinge_angle(G))


def limb_err(Y, G):
    return S.limb_error(np.asarray(Y, float), np.asarray(G, float))


def consecutive(t, nominal_dt):
    """Pairs (k, k+1) whose real gap is within 1.5x the nominal row period (no frame drop)."""
    t = np.asarray(t, float)
    return np.diff(t) <= 1.5 * nominal_dt + 1e-9


def velocity_err(Y, G, t, nominal_dt):
    """mm/s, per valid consecutive pair."""
    ok = consecutive(t, nominal_dt)
    dt = np.diff(t)[:, None, None]
    vy, vg = np.diff(Y, axis=0) / dt, np.diff(G, axis=0) / dt
    return 1000 * np.linalg.norm(vy - vg, axis=-1).mean(-1)[ok], ok


def accel_err(Y, G, t, nominal_dt):
    """mm/s^2 on uniform triplets (both gaps valid and equal within 10 %)."""
    t = np.asarray(t, float)
    if len(t) < 3:
        return np.zeros(0), np.zeros(0, bool)
    d = np.diff(t)
    ok = consecutive(t, nominal_dt)
    tri = ok[:-1] & ok[1:] & (np.abs(d[:-1] - d[1:]) <= 0.1 * d[1:])
    h = d[1:][:, None, None]
    ay = (Y[2:] - 2 * Y[1:-1] + Y[:-2]) / h ** 2
    ag = (G[2:] - 2 * G[1:-1] + G[:-2]) / h ** 2
    return 1000 * np.linalg.norm(ay - ag, axis=-1).mean(-1)[tri], tri


def gt_speed(G, t):
    """End-effector GT speed (m/s) per row (central difference where possible; nan at gaps)."""
    G, t = np.asarray(G, float), np.asarray(t, float)
    n = len(t)
    v = np.full(n, np.nan)
    if n < 2:
        return v
    E = G[:, list(END_EFFECTORS)]
    fwd = np.linalg.norm(np.diff(E, axis=0), axis=-1).mean(-1) / np.diff(t)
    v[:-1] = fwd
    v[1:] = np.where(np.isnan(v[1:]), fwd, (v[1:] + fwd) / 2)
    return v


def path_ratio(Y, G, t, nominal_dt):
    """End-effector path length ratio (pred / GT) over valid consecutive pairs: 1 = amplitude preserved,
    <1 = motion lost (over-smoothing), >1 = added jitter."""
    ok = consecutive(t, nominal_dt)
    E = list(END_EFFECTORS)
    py = np.linalg.norm(np.diff(Y[:, E], axis=0), axis=-1)[ok].sum()
    pg = np.linalg.norm(np.diff(G[:, E], axis=0), axis=-1)[ok].sum()
    return float(py), float(pg)


def gauss_smooth(X, t, sigma_s, w=None):
    """A1: Gaussian smoothing over real time (|dt| <= 3 sigma), optional per-joint weights w (n, J); re-rooted."""
    X, t = np.asarray(X, float), np.asarray(t, float)
    if sigma_s <= 0:
        return X.copy()
    K = np.exp(-0.5 * ((t[:, None] - t[None]) / sigma_s) ** 2)
    K[np.abs(t[:, None] - t[None]) > 3 * sigma_s] = 0.0
    if w is None:
        Y = np.einsum("ik,kjd->ijd", K, X) / K.sum(1)[:, None, None]
    else:
        Kw = K[:, :, None] * w[None]
        Y = np.einsum("ikj,kjd->ijd", Kw, X) / Kw.sum(1)[..., None]
    return S.root_rel(Y)


def conf_weight(conf, known):
    """A1c joint weights: detector confidence for joints that have one, 1 otherwise."""
    return np.where(known > 0, 0.1 + np.asarray(conf, float), 1.0)


def windows(t, centre=CENTRE, L=L_WIN, cmax=CONTEXT_MAX_S):
    """Row indices (n, L) of the window centred on every row, presence mask and time offsets (s)."""
    t = np.asarray(t, float)
    n = len(t)
    idx = np.arange(n)[:, None] + np.arange(-centre, L - centre)[None]
    ok = (idx >= 0) & (idx < n)
    idc = np.clip(idx, 0, n - 1)
    tau = t[idc] - t[:, None]
    ok &= np.abs(tau) <= cmax
    return idc, ok, np.where(ok, tau, 0.0)


def choose_step(scores):
    """Declared checkpoint rule: minimum VAL_SELECT MPJPE; ties -> the earlier step."""
    return min(scores, key=lambda k: (scores[k], k))


# ===================================================================================================== torch ===
def torch_parts():
    import torch
    import torch.nn as nn

    def time_features(tau):
        f = torch.tensor(TIME_FREQS_HZ, dtype=tau.dtype, device=tau.device) * 2 * math.pi
        a = tau[..., None] * f
        return torch.cat([tau[..., None], torch.sin(a), torch.cos(a)], -1)

    class FeatureProj(nn.Module):
        """Frozen per-row visual tokens (N, F) -> one d-vector; identical capacity for every feature source."""

        def __init__(self, F, d):
            super().__init__()
            self.norm = nn.LayerNorm(F)
            self.lin = nn.Linear(F, d)
            self.q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.att = nn.MultiheadAttention(d, 4, batch_first=True)
            self.out = nn.Linear(d, d)
            self.null = nn.Parameter(torch.zeros(d))

        def embed(self, f):
            """f (M, N, F) frozen tokens of M rows -> (M, d)."""
            z = self.lin(self.norm(f.float()))
            o, _ = self.att(self.q.expand(len(z), -1, -1), z, z)
            return self.out(o[:, 0])

    class Completer(nn.Module):
        def __init__(self, d=256, layers=4, heads=4, ff=512, drop=0.1, feat_dim=None):
            super().__init__()
            self.inp = nn.Linear(J * 3 + J * 2, d)
            self.time = nn.Sequential(nn.Linear(1 + 2 * len(TIME_FREQS_HZ), d), nn.GELU(), nn.Linear(d, d))
            self.feat = FeatureProj(feat_dim, d) if feat_dim else None
            layer = nn.TransformerEncoderLayer(d, heads, ff, drop, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers)
            self.norm = nn.LayerNorm(d)
            self.head = nn.Linear(d, J * 3)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

        def forward(self, x, conf, known, tau, present, feat_emb=None, feat_present=None):
            """feat_emb (B, L, d): per-row embeddings from ``self.feat.embed`` (rows without a feature -> learned null)."""
            B, L = x.shape[:2]
            h = self.inp(torch.cat([2.0 * x.reshape(B, L, -1), (conf * known), known], -1))
            h = h + self.time(time_features(tau))
            if self.feat is not None:
                null = self.feat.null.expand_as(h)
                if feat_emb is None:
                    h = h + null
                else:
                    h = h + torch.where((feat_present & present)[..., None], feat_emb, null)
            h = self.enc(h, src_key_padding_mask=~present)
            y = x + 0.5 * self.head(self.norm(h)).reshape(B, L, J, 3)
            return y - y[:, :, :1]

    def rodrigues(axis, ang):
        axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        K = torch.zeros(axis.shape[:-1] + (3, 3), device=axis.device, dtype=axis.dtype)
        K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -axis[..., 2], axis[..., 1], -axis[..., 0]
        K = K - K.transpose(-1, -2)
        s, c = torch.sin(ang)[..., None, None], torch.cos(ang)[..., None, None]
        I = torch.eye(3, device=axis.device, dtype=axis.dtype).expand_as(K)
        return I + s * K + (1 - c) * K @ K

    def to_bones(P):
        return torch.stack([P[..., j, :] - P[..., PARENT[j], :] for j in range(1, J)], -2)

    def from_bones(b):
        out = [torch.zeros_like(b[..., 0, :])]
        for j in range(1, J):
            out.append(out[PARENT[j]] + b[..., j - 1, :])
        return torch.stack(out, -2)

    def random_view(P, g, yaw_any=True, pitch_deg=15.0):
        """Same random camera re-orientation for a whole window (yaw about camera-y, pitch about camera-x)."""
        B = P.shape[0]
        dev = P.device
        yaw = (torch.rand(B, generator=g, device=dev) * 2 - 1) * (math.pi if yaw_any else 0.0)
        pit = (torch.rand(B, generator=g, device=dev) * 2 - 1) * math.radians(pitch_deg)
        Ry = rodrigues(torch.tensor([0.0, 1.0, 0.0], device=dev).expand(B, 3), yaw)
        Rx = rodrigues(torch.tensor([1.0, 0.0, 0.0], device=dev).expand(B, 3), pit)
        R = Rx @ Ry
        return torch.einsum("bij,blkj->blki", R, P), R

    def corrupt(G, present, conf, known, g, p_clean=0.15):
        """Controlled corruption of clean GT windows G (B, L, J, 3) -> X.  Declared mixture (w158 declaration):
        per-window bone scale, low-frequency global tilt + per-row wobble, per-joint jitter, and 0-2 limb events
        (depth flip / whole-limb rotation / lower-bone rotation / left-right limb swap) on contiguous row segments
        with per-row flicker; limb choice is weighted toward low-detector-confidence limbs when a confidence exists.
        Returns X and the per-joint event mask (training diagnostics only; never a model input)."""
        B, L = G.shape[:2]
        dev, dt = G.device, G.dtype

        def U(*shape, lo=0.0, hi=1.0):
            return lo + (hi - lo) * torch.rand(*shape, generator=g, device=dev, dtype=dt)

        clean = U(B) < p_clean
        b = to_bones(G)
        sc = torch.where(clean, torch.ones(B, device=dev), U(B, lo=0.93, hi=1.07))
        bs = 1 + 0.03 * torch.randn(B, J - 1, generator=g, device=dev, dtype=dt) * (~clean)[:, None]
        b = b * (sc[:, None] * bs)[:, None, :, None]
        ev_mask = torch.zeros(B, L, J, dtype=torch.bool, device=dev)
        weak = (known * (1 - conf))                                       # (B, L, J); 0 when no confidence exists
        lw = torch.stack([weak[..., list(LIMB_JOINTS4[k])].mean(-1).sum(-1) for k in range(4)], -1) / L
        lw = 1.0 + 6.0 * lw
        rows = torch.arange(L, device=dev)[None]
        n_ev = torch.multinomial(torch.tensor([0.35, 0.45, 0.20], device=dev).expand(B, 3), 1, generator=g)[:, 0]
        n_ev = torch.where(clean, torch.zeros_like(n_ev), n_ev)
        for e in range(2):
            act = n_ev > e
            limb = torch.multinomial(lw, 1, generator=g)[:, 0]
            typ = torch.multinomial(torch.tensor([0.32, 0.30, 0.28, 0.10], device=dev).expand(B, 4), 1, generator=g)[:, 0]
            ln = torch.randint(1, 11, (B,), generator=g, device=dev)
            st = torch.randint(0, L, (B,), generator=g, device=dev)
            lc = torch.stack([weak[..., list(LIMB_JOINTS4[k])].mean(-1) for k in range(4)], -1)   # (B, L, 4)
            worst = lc.gather(2, limb[:, None, None].expand(B, L, 1))[..., 0].argmax(1)
            use_w = (U(B) < 0.5) & (lc.gather(2, limb[:, None, None].expand(B, L, 1))[..., 0].max(1).values > 0.3)
            st = torch.where(use_w, (worst - ln // 2).clamp(0, L - 1), st)
            on = (rows >= st[:, None]) & (rows < (st + ln)[:, None]) & act[:, None]
            on &= U(B, L) > 0.25 * (U(B) < 0.5)[:, None].float()           # flicker on half of the events
            ang = torch.where(typ == 1, U(B, lo=20, hi=70), U(B, lo=20, hi=60)) * math.pi / 180
            axis = torch.randn(B, 3, generator=g, device=dev, dtype=dt)
            R = rodrigues(axis, ang)
            ub = torch.tensor([LIMB_BONES[k][0] - 1 for k in range(4)], device=dev)[limb]
            lb = torch.tensor([LIMB_BONES[k][1] - 1 for k in range(4)], device=dev)[limb]
            mate = torch.tensor([1, 0, 3, 2], device=dev)[limb]
            mub = torch.tensor([LIMB_BONES[k][0] - 1 for k in range(4)], device=dev)[mate]
            mlb = torch.tensor([LIMB_BONES[k][1] - 1 for k in range(4)], device=dev)[mate]
            bi = torch.arange(B, device=dev)
            new = b.clone()
            for src_u, src_l in ((ub, lb),):
                bu, bl = b[bi, :, src_u], b[bi, :, src_l]                 # (B, L, 3)
                fu, fl = bu.clone(), bl.clone()
                fu[..., 2], fl[..., 2] = -fu[..., 2], -fl[..., 2]           # 0: depth flip
                ru, rl = torch.einsum("bij,blj->bli", R, bu), torch.einsum("bij,blj->bli", R, bl)   # 1: whole limb
                sl = b[bi, :, mub], b[bi, :, mlb]                          # 3: swap with the mirror limb
                cu = torch.where((typ == 0)[:, None, None], fu, torch.where((typ == 1)[:, None, None], ru,
                                 torch.where((typ == 3)[:, None, None], sl[0], bu)))
                cl = torch.where((typ == 0)[:, None, None], fl, torch.where((typ == 1)[:, None, None] | (typ == 2)[:, None, None], rl,
                                 torch.where((typ == 3)[:, None, None], sl[1], bl)))
                new[bi, :, src_u] = torch.where(on[..., None], cu, bu)
                new[bi, :, src_l] = torch.where(on[..., None], cl, bl)
            b = new
            jj = torch.tensor([list(LIMB_JOINTS4[k][1:]) for k in range(4)], device=dev)[limb]   # (B, 2) moved joints
            for c in range(2):
                ev_mask[bi[:, None], rows.expand(B, L), jj[:, c:c + 1].expand(B, L)] |= on
        X = from_bones(b)
        tilt = rodrigues(torch.randn(B, 3, generator=g, device=dev, dtype=dt), torch.randn(B, generator=g, device=dev, dtype=dt) * math.radians(5.0) * (~clean))
        wob = rodrigues(torch.randn(B, L, 3, generator=g, device=dev, dtype=dt), torch.randn(B, L, generator=g, device=dev, dtype=dt) * math.radians(1.5) * (~clean)[:, None])
        X = torch.einsum("bij,blkj->blki", tilt, X)
        X = torch.einsum("blij,blkj->blki", wob, X)
        sig = torch.where(clean, U(B, hi=0.004), U(B, lo=0.003, hi=0.02))
        X = X + torch.randn(X.shape, generator=g, device=dev, dtype=dt) * sig[:, None, None, None]
        X = X - X[:, :, :1]
        X = torch.where(present[..., None, None], X, torch.zeros_like(X))
        return X, ev_mask

    def loss_fn(y, gt, present, w_vel=0.5):
        d = (y - gt).norm(dim=-1).mean(-1)                                # (B, L)
        pos = (d * present).sum() / present.sum().clamp_min(1)
        pair = present[:, 1:] & present[:, :-1]
        dv = ((y[:, 1:] - y[:, :-1]) - (gt[:, 1:] - gt[:, :-1])).norm(dim=-1).mean(-1)
        vel = (dv * pair).sum() / pair.sum().clamp_min(1)
        return pos + w_vel * vel, pos, vel

    return {"Completer": Completer, "FeatureProj": FeatureProj, "corrupt": corrupt, "loss_fn": loss_fn,
            "random_view": random_view, "rodrigues": rodrigues, "to_bones": to_bones, "from_bones": from_bones,
            "time_features": time_features}


def predict_track(model, X, conf, known, t, feat=None, feat_ok=None, mode="normal", device="cpu", batch=512, rng=None):
    """Centre-row prediction for every row of one track.  mode: normal | centre_only | duplicate | shuffle.
    feat (n, N, F) frozen per-row tokens (embedded once per row), feat_ok (n,) rows whose feature is supplied."""
    import torch
    idx, ok, tau = windows(t)
    n = len(t)
    if mode == "centre_only":
        ok = np.zeros_like(ok)
        ok[:, CENTRE] = True
    if mode == "duplicate":
        idx = np.repeat(np.arange(n)[:, None], L_WIN, 1)
    if mode == "shuffle":
        rng = rng or np.random.default_rng(158)
        idx = idx.copy()
        for i in range(n):
            ctx = [k for k in range(L_WIN) if k != CENTRE and ok[i, k]]
            if len(ctx) > 1:
                idx[i, ctx] = idx[i, rng.permutation(ctx)]
    out = np.zeros((n, J, 3), np.float32)
    model.eval()
    with torch.no_grad():
        emb = None
        if feat is not None:
            emb = torch.cat([model.feat.embed(torch.as_tensor(np.asarray(feat[s:s + 128]), device=device)) for s in range(0, n, 128)])
            fok = torch.as_tensor(np.asarray(feat_ok, bool), device=device)
        for s in range(0, n, batch):
            sl = slice(s, s + batch)
            ii = idx[sl]
            args = [torch.as_tensor(np.asarray(a)[ii], dtype=torch.float32, device=device) for a in (X, conf, known)]
            e = fp = None
            if emb is not None:
                it = torch.as_tensor(ii, device=device)
                e, fp = emb[it], fok[it]
            y = model(*args, torch.as_tensor(tau[sl], dtype=torch.float32, device=device),
                      torch.as_tensor(ok[sl], device=device), e, fp)
            out[sl] = y[:, CENTRE].cpu().numpy()
    return out
