"""W161 synthetic evidence / init engine and window datasets (declaration model.synthetic_evidence, synthetic_init,
dropout; training_protocol.fine_tuning_mix).

Every sample is a dict of fixed-shape numpy arrays:
  init6d (T,24,6), initpos (T,24,3) pelvis-frame FK of the init, avail (T,), ev (T,35,9), time (T,)
  gt6d (T,24,6), gtpos (T,24,3), gtlm (T,4,3), valid (T,), active (T,14), phase (T,14), hardneg (T,14), vis (T,35)
  jrest_init (24,3), lmv_init (64,3), lmw_init (64,24), jrest_gt (24,3)
  src (int: 0 AMASS synthetic, 1 3DPW TRAIN, 2 VAL_FIT)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w161_common as C  # noqa: E402
import w161_geom as G  # noqa: E402
from w161_data import S, T_WIN, score_bin, rot6d_np  # noqa: E402

FOCAL = 1962.0
NCLS = len(C.CLASSES)


class Bodies:
    def __init__(self):
        self.b = {}

    def __call__(self, g):
        if g not in self.b:
            self.b[g] = C.Body(g)
        return self.b[g]


def look_at(cam, target, roll=0.0):
    f = target - cam
    f = f / np.linalg.norm(f)
    r = np.cross(f, np.array([0, 0, 1.0]))
    r = r / np.linalg.norm(r)
    d = np.cross(f, r)
    Rc = np.stack([r, d, f])
    if roll:
        c, s = np.cos(roll), np.sin(roll)
        Rc = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ Rc
    return Rc


def square_box_from(uv, factor=1.2):
    lo, hi = np.nanmin(uv, 1), np.nanmax(uv, 1)
    c, h = (lo + hi) / 2, (hi - lo).max(-1, keepdims=True) * factor / 2
    return np.concatenate([c - h, c + h], -1)


def jitter_box(box, rng):
    T = len(box)
    knots = np.arange(0, T + 30, 30)
    J = rng.uniform(-1, 1, (len(knots), 3)) * [0.05, 0.05, 0.10]
    jt = np.stack([np.interp(np.arange(T), knots, J[:, i]) for i in range(3)], 1)
    c, side = (box[:, :2] + box[:, 2:]) / 2, box[:, 2:3] - box[:, 0:1]
    c = c + jt[:, :2] * side
    side = side * np.exp(jt[:, 2:3])
    return np.concatenate([c - side / 2, c + side / 2], 1)


def latent_noise(par, T, rng):
    """par (K,3) = (slow share a, rho_slow, rho_fast) -> uniform noise (T,K): Phi of a stationary two-component Gaussian AR
    process.  Every frame is marginally uniform, so a quantile lookup keeps the fitted pool distribution."""
    a, rs, rf = par.T
    out = np.zeros((T, len(par)))
    for w, r in ((np.sqrt(a), rs), (np.sqrt(1 - a), rf)):
        e = rng.standard_normal((T, len(par)))
        for t in range(1, T):
            e[t] = r * e[t - 1] + np.sqrt(1 - r ** 2) * e[t]
        out += w * e
    return np.clip(ndtr(out), 1e-9, 1 - 1e-9)


class Engine:
    """Shared statistics + synthetic init / evidence corruption."""

    def __init__(self, use_depth=True, contamination=True, occlusion=True):
        st = np.load(S / "synth_stats.npz")
        self.kv = st["kp_vertex"]
        self.pool, self.off = st["res_pool"], st["res_off"]
        self.inrate = st["inmask_rate"]
        self.score_windows = st["score_windows"].astype(np.float32)
        self.dslope, self.dres = float(st["depth_slope"]), st["depth_res"]
        self.ncorr = np.load(S / "noise_corr.npz")["params"]                # (K, 4, 3): du, dv, depth, in-mask
        self.spool = self.pool.copy()                                       # each (keypoint, bin) pool sorted per axis
        for lo, hi in self.off.reshape(-1, 2):
            self.spool[lo:hi] = np.sort(self.pool[lo:hi], 0)
        self.dres = np.sort(self.dres)
        bk = np.load(S / "error_bank.npz")
        self.bank_rv, self.bank_av, lens = bk["rv"], bk["avail"], bk["lens"]
        self.bank_starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
        self.bank_lens = lens
        self.jq = bk["joint_err_q"]
        self.beta_diff = bk["beta_diff"]
        self.use_depth, self.contamination, self.occlusion = use_depth, contamination, occlusion
        self.bodies = Bodies()
        self._lmcache = {}

    # ---------------------------------------------------------------- init
    def synth_init(self, Rgt, rng):
        """Rgt (T,24,3,3) camera-root local -> init (T,24,3,3) unfilled, avail (T,)."""
        T = len(Rgt)
        if rng.random() < 0.6:
            i = rng.integers(len(self.bank_lens))
            L = self.bank_lens[i]
            s0 = self.bank_starts[i] + (rng.integers(0, L - T + 1) if L > T else 0)
            rv = self.bank_rv[s0:s0 + T]
            av = self.bank_av[s0:s0 + T].copy()
            if len(rv) < T:
                rv = np.concatenate([rv, np.zeros((T - len(rv), 24, 3), np.float32)])
                av = np.concatenate([av, np.zeros(T - len(av), bool)])
            Rin = C.rodrigues(rv) @ Rgt
        else:
            u = rng.random(24)
            qs = np.array([0.25, 0.5, 0.75, 0.9, 0.95])
            mag = np.array([np.interp(u[j], qs, self.jq[:, j]) for j in range(24)])
            t = np.arange(T) / 30.0
            rv = np.zeros((T, 24, 3))
            for _ in range(3):
                fr = rng.uniform(0.05, 1.0, (24, 3))
                ph = rng.uniform(0, 2 * np.pi, (24, 3))
                rv += np.sin(2 * np.pi * fr[None] * t[:, None, None] + ph[None]) * rng.normal(0, 1, (24, 3))[None]
            rv = rv / np.maximum(np.linalg.norm(rv, axis=-1, keepdims=True).mean(0, keepdims=True), 1e-6) * mag[None, :, None]
            rv[:, 22:] = 0
            Rin = C.rodrigues(rv) @ Rgt
            av = np.ones(T, bool)
        return Rin, av

    # ---------------------------------------------------------------- evidence
    def noisy_keypoints(self, uv, sc, side, rng):
        T = len(uv)
        b = score_bin(sc)
        lo, hi = self.off[np.arange(C.K)[None], b, 0], self.off[np.arange(C.K)[None], b, 1]
        r = np.stack([self.spool[lo + (latent_noise(self.ncorr[:, c], T, rng) * (hi - lo)).astype(int), c] for c in (0, 1)], -1)
        return uv + r * side[:, None, None]

    def depth_feature(self, Xc, present, rng):
        inv = 1.0 / np.maximum(Xc[..., 2], 0.1)
        tk = list(G.TORSO_KP)
        dt = np.median(inv[:, tk], 1)
        f = np.clip((inv - dt[:, None]) / dt[:, None], -1, 1)
        return np.clip(self.dslope * f + self.dres[(latent_noise(self.ncorr[:, 2], len(f), rng) * len(self.dres)).astype(int)], -1, 1) * present

    def landmark_rest(self, g, betas):
        key = (g, tuple(np.round(np.asarray(betas, float)[:10], 4)))
        if key not in self._lmcache:
            if len(self._lmcache) > 4096:
                self._lmcache.clear()
            self._lmcache[key] = G.landmark_rest(self.bodies(g), betas)
        return self._lmcache[key]

    def targets(self, Rgt, g, betas):
        J, vr, w = self.landmark_rest(g, betas)
        P, Gm = G.fk_local(Rgt, J)
        lm = G.landmarks_from(Gm, P, J, vr, w)
        return P.astype(np.float32), lm.astype(np.float32), J.astype(np.float32)

    def init_tokens(self, Rin, av, betas_init):
        Rf = G.slerp_fill(Rin, av)
        J, vr, w = self.landmark_rest("neutral", betas_init)
        P, _ = G.fk_local(Rf, J)
        return G.rot_to_6d(Rf).astype(np.float32), P.astype(np.float32), J.astype(np.float32), vr.astype(np.float32), w.astype(np.float32)


def dropout(s, rng, T):
    """Declared dropout on the evidence / init of one sample (in place)."""
    ev, av = s["ev"], s["avail"]
    if rng.random() < 0.1:
        ev[:] = 0
    else:
        drop = rng.random(C.K) < 0.15
        ev[:, drop] = 0
    if rng.random() < 0.3:
        L = int(rng.integers(5, 91))
        a = int(rng.integers(0, max(T - L, 1)))
        av[a:a + L] = False
        if rng.random() < 0.5:
            ev[a:a + L] = 0
    if rng.random() < 0.1:
        av[:] = False


class AmassSynth:
    """AMASS windows (packed by w161_data.py amasspack) with synthetic evidence and init."""

    def __init__(self, split="train", engine=None, stride=T_WIN // 2, seed=0):
        z = np.load(S / f"amass_{split}.npz")
        self.poses, self.trans, self.offs = z["poses"], z["trans"], z["offs"]
        self.active, self.phase, self.hard = z["active"], z["phase"], z["hard_neg"]
        self.meta = json.loads((S / f"amass_{split}.json").read_text())
        self.windows = [(i, s) for i in range(len(self.meta)) for s in range(self.offs[i], self.offs[i + 1] - T_WIN + 1, stride)]
        self.E = engine
        self.seed = seed

    def __len__(self):
        return len(self.windows)

    def posed(self, i, s0):
        p = self.poses[s0:s0 + T_WIN].astype(np.float64)
        R = np.tile(np.eye(3), (T_WIN, 24, 1, 1))
        R[:, :22] = C.rodrigues(p.reshape(-1, 22, 3))
        return R, self.trans[s0:s0 + T_WIN].astype(np.float64)

    def item(self, idx, rng, betas_override=None, prefix=None):
        """One synthetic sample.  Probes (spec 6.1, AMASS HOLDOUT): ``betas_override`` replaces the subject betas;
        ``prefix`` = n keeps the init available only on the first n frames and disables the declared dropout."""
        E = self.E
        i, s0 = self.windows[idx]
        m = self.meta[i]
        g, betas = m["gender"], np.asarray(m["betas"], float)
        if betas_override is not None:
            betas = np.asarray(betas_override, float)
        body = E.bodies(g)
        Rw, tr = self.posed(i, s0)
        # camera
        _, J0 = body.rest(betas)
        pel = J0[0] + tr                                                   # world pelvis per frame
        ctr = pel.mean(0)
        ground = float(np.min(body.forward(Rw[::8], betas, tr[::8])["joints"][..., 2]))
        for _ in range(6):
            az = rng.uniform(0, 2 * np.pi)
            D = rng.uniform(2.5, 9.0)
            cam = ctr + D * np.array([np.cos(az), np.sin(az), 0.0])
            cam[2] = ground + rng.uniform(0.8, 2.0)
            Rc = look_at(cam, ctr + rng.uniform(-0.3, 0.3, 3), roll=np.radians(rng.uniform(-3, 3)))
            portrait = rng.random() < 44 / 61
            Wd, Hd = (1080, 1920) if portrait else (1920, 1080)
            K = np.array([[FOCAL, 0, Wd / 2], [0, FOCAL, Hd / 2], [0, 0, 1.0]])
            Rcam = Rw.copy()
            Rcam[:, 0] = Rc @ Rw[:, 0]
            tc = (Rc @ (J0[0] + tr - cam).T).T - J0[0]                      # Rc (j0 + tr - cam) = j0 + tc
            fk = body.forward(Rcam, betas, tc, verts=E.kv)
            Xc, Jc = fk["verts"], fk["joints"]
            uvJ = C.project(K, Jc)
            inimg = ((uvJ[..., 0] > 0) & (uvJ[..., 0] < Wd) & (uvJ[..., 1] > 0) & (uvJ[..., 1] < Hd)).mean()
            if inimg > 0.8 and (Jc[..., 2] > 0.5).all():
                break
        uv = C.project(K, Xc)
        box = jitter_box(square_box_from(uvJ, 1.2), rng)
        side = box[:, 2] - box[:, 0]
        sc = E.score_windows[rng.integers(len(E.score_windows))].copy()
        occ = G.occluded(Xc, Jc) if E.occlusion else np.zeros(sc.shape, bool)
        sc = np.where(occ, sc * rng.uniform(0.2, 0.6, (1, sc.shape[1])), sc)
        xy = E.noisy_keypoints(uv, sc, side, rng)
        near = np.zeros(sc.shape, np.float32)
        repl = np.zeros(sc.shape, bool)
        if E.contamination and rng.random() < 0.25:
            j = rng.integers(len(self.windows))
            i2, s2 = self.windows[j]
            m2 = self.meta[i2]
            b2 = E.bodies(m2["gender"])
            R2, tr2 = self.posed(i2, s2)
            _, J20 = b2.rest(np.asarray(m2["betas"], float))
            # place the other person beside the subject: world pelvis = subject mean pelvis + horizontal offset
            # (0.3-1.0 m across the view, +-1 m along it) + the other motion's own pelvis displacement
            rh = np.array([Rc[0, 0], Rc[0, 1], 0.0])
            fh = np.array([Rc[2, 0], Rc[2, 1], 0.0])
            rh, fh = rh / max(np.linalg.norm(rh), 1e-9), fh / max(np.linalg.norm(fh), 1e-9)
            off = rng.uniform(0.3, 1.0) * rng.choice([-1, 1]) * rh + rng.uniform(-1.0, 1.0) * fh
            P2 = J20[0] + tr2
            pel2 = ctr + off + (P2 - P2.mean(0))
            pel2[:, 2] = P2[:, 2] - P2[:, 2].min() + pel[:, 2].min()
            Rcam2 = R2.copy()
            Rcam2[:, 0] = Rc @ R2[:, 0]
            tc2 = (Rc @ (pel2 - cam).T).T - J20[0]
            X2 = b2.forward(Rcam2, np.asarray(m2["betas"], float), tc2, verts=E.kv)["verts"]
            uv2 = C.project(K, X2)
            d = np.linalg.norm(xy[:, :, None] - uv2[:, None], axis=-1).min(-1)
            near = (d < 0.05 * side[:, None]).astype(np.float32)
            nn = np.linalg.norm(xy[:, :, None] - uv2[:, None], axis=-1).argmin(-1)
            repl = (near > 0) & (rng.random(sc.shape) < 0.5)
            xy = np.where(repl[..., None], np.take_along_axis(uv2, nn[..., None].repeat(2, -1), 1), xy)
        b = score_bin(sc)
        inm = (latent_noise(E.ncorr[:, 3], T_WIN, rng) < E.inrate[np.arange(C.K)[None], b]).astype(np.float32)
        inm = np.where(repl, (rng.random(sc.shape) < 0.5), inm).astype(np.float32)
        depth = None
        ev = G.evidence_features(xy, sc, box, K, inm, near, depth)
        if E.use_depth:
            ev[..., 7] = E.depth_feature(Xc, ev[..., 8], rng)
        vis = (~occ) & (uv[..., 0] > 0) & (uv[..., 0] < Wd) & (uv[..., 1] > 0) & (uv[..., 1] < Hd)
        # init
        Rin, av = E.synth_init(Rcam, rng)
        bi = betas[:10] + E.beta_diff[rng.integers(len(E.beta_diff))]
        s = {"ev": ev, "avail": av}
        if prefix is None:
            dropout(s, rng, T_WIN)
        else:
            s["avail"] = av.copy()
            s["avail"][prefix:] = False
        init6d, initpos, ji, lmv, lmw = E.init_tokens(Rin, s["avail"], bi)
        gtpos, gtlm, jg = E.targets(Rcam, g, betas)
        act = np.unpackbits(self.active[s0:s0 + T_WIN], axis=-1, count=NCLS).astype(np.float32)
        hn = np.unpackbits(self.hard[s0:s0 + T_WIN], axis=-1, count=NCLS).astype(np.float32)
        return {"init6d": init6d, "initpos": initpos, "avail": s["avail"].astype(np.float32), "ev": s["ev"].astype(np.float32),
                "time": (np.arange(T_WIN) / m["fps"]).astype(np.float32), "gt6d": G.rot_to_6d(Rcam).astype(np.float32),
                "gtpos": gtpos, "gtlm": gtlm, "valid": np.ones(T_WIN, np.float32), "active": act,
                "phase": self.phase[s0:s0 + T_WIN].astype(np.int64), "hardneg": hn, "vis": vis.astype(np.float32),
                "jrest_init": ji, "lmv_init": lmv, "lmw_init": lmw, "jrest_gt": jg, "src": 0}


class Real3DPW:
    """3DPW stores (TRAIN: real evidence + synthetic init; VAL_FIT: real evidence + real WHAM-stitched init)."""

    def __init__(self, split, seqs, engine, real_init, stride=T_WIN // 4):
        self.E, self.real_init = engine, real_init
        self.recs = []
        for seq in seqs:
            for f in sorted((S / split).glob(f"{seq}__a*.npz")):
                z = dict(np.load(f))
                self.recs.append(z)
        self.windows = [(r, s) for r, z in enumerate(self.recs) for s in range(0, len(z["valid"]) - T_WIN + 1, stride)
                        if z["valid"][s:s + T_WIN].mean() >= 0.5]
        self.src = 2 if real_init else 1

    def __len__(self):
        return len(self.windows)

    def item(self, idx, rng):
        E = self.E
        r, s0 = self.windows[idx]
        z = self.recs[r]
        sl = slice(s0, s0 + T_WIN)
        Rgt = rot6d_np(z["R_gt"][sl])
        g, betas = str(z["gender"]), z["betas"]
        if self.real_init:
            Rin = rot6d_np(z["init_stitched_6d"][sl])
            av = z["init_stitched_avail"][sl].copy()
            bi = z["init_stitched_betas"]
        else:
            Rin, av = E.synth_init(Rgt, rng)
            bi = betas[:10] + E.beta_diff[rng.integers(len(E.beta_diff))]
        ev = z["ev"][sl].copy()
        if not E.use_depth:
            ev[..., 7] = 0
        s = {"ev": ev, "avail": av}
        dropout(s, rng, T_WIN)
        init6d, initpos, ji, lmv, lmw = E.init_tokens(Rin, s["avail"], bi)
        gtpos, gtlm, jg = E.targets(Rgt, g, betas)
        body = E.bodies(g)
        fk = body.forward(Rgt, betas, z["trans_c"][sl], verts=E.kv)
        occ = G.occluded(fk["verts"], fk["joints"])
        uv = C.project(z["K"], fk["verts"])
        Wd, Hd = 2 * z["K"][0, 2], 2 * z["K"][1, 2]
        vis = (~occ) & (uv[..., 0] > 0) & (uv[..., 0] < Wd) & (uv[..., 1] > 0) & (uv[..., 1] < Hd)
        return {"init6d": init6d, "initpos": initpos, "avail": s["avail"].astype(np.float32), "ev": s["ev"].astype(np.float32),
                "time": z["time_s"][sl].astype(np.float32) - np.float32(z["time_s"][s0]), "gt6d": z["R_gt"][sl].astype(np.float32),
                "gtpos": gtpos, "gtlm": gtlm, "valid": z["valid"][sl].astype(np.float32), "active": z["active_primary"][sl].astype(np.float32),
                "phase": z["phase_primary"][sl].astype(np.int64), "hardneg": z["hard_neg"][sl].astype(np.float32), "vis": vis.astype(np.float32),
                "jrest_init": ji, "lmv_init": lmv, "lmw_init": lmw, "jrest_gt": jg, "src": self.src}


class TorchSet:
    """torch Dataset wrapper: random window per call (infinite sampling), per-worker RNG."""

    def __init__(self, ds, seed):
        self.ds, self.seed = ds, seed
        self.n = 0

    def __len__(self):
        return 10 ** 9

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed * 1_000_003 + i) % (2 ** 63))
        return self.ds.item(int(rng.integers(len(self.ds))), rng)
