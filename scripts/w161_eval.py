"""W161 evaluation (declaration endpoints / decision_rules).

    python w161_eval.py infer   --split test --cond main --arms M0 NOR FULL --seeds 0 1 2 [--seqs ...]
    python w161_eval.py metrics --split test                       -> W/results/test_metrics.json

Conditions (inputs changed by each; everything else identical to `main`):
  main            WHAM-stitched init (slerp/hold filled, availability flags), real evidence, FULL with predicted R
  gap15|45|90     init and evidence removed in artificial gaps starting every 300 frames from frame 150
  ev_removed      evidence zeroed
  ev_other_actor  evidence of the other actor of the same sequence (two-actor sequences only)
  ev_other_clip   evidence of another sequence of the same stratum (frame index modulo its length)
  ev_shift        evidence shifted by 75 frames (2.5 s, circular)
  ev_shuffle      evidence frames permuted within each 96-frame window
  r_gt | r_zero | r_swap   FULL only: R input = GT labels / zeros / R predicted for another window of the same actor
  oracle_assoc    init from the GT-associated WHAM track (evidence unchanged)
  gt2d            evidence = GT-projected keypoint mesh points, score 1, in-mask 1 (observation ceiling)
  gt_init         init = GT rotations (all frames available)
  preserve        GT init + clean synthetic evidence (GT projection) - preservation control
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w161_common as C  # noqa: E402
import w161_geom as G  # noqa: E402
import w161_labels as LB  # noqa: E402
from w161_data import S, T_WIN, rot6d_np  # noqa: E402

PRED = C.W / "preds"
RES = C.W / "results"
MAX_GAP = 15          # declared interp comparator: W159 slerp for key gaps <= 15 frames, else hold
CONDS = ("main", "gap15", "gap45", "gap90", "ev_removed", "ev_other_actor", "ev_other_clip", "ev_shift", "ev_shuffle",
         "r_gt", "r_zero", "r_swap", "oracle_assoc", "gt2d", "gt_init", "preserve")
STRIDE = T_WIN // 2


def stratum_seqs(split, strata):
    if split == "validation":
        return list(C.VAL_SELECT)
    out = []
    for s in strata:
        out += list({"TEST_U": C.TEST_U, "TEST_I": C.TEST_I}[s])
    return sorted(out)


@functools.lru_cache(maxsize=None)
def load_rec(split, seq, k):
    """Stored actor record; cached and shared, so callers must not write into its arrays."""
    return dict(np.load(S / split / f"{seq}__a{k}.npz", allow_pickle=False))


def actors(split, seq):
    return sorted(int(f.stem.split("__a")[1]) for f in (S / split).glob(f"{seq}__a*.npz"))


def gaps_mask(T, L):
    m = np.zeros(T, bool)
    for s in range(150, T, 300):
        m[s:s + L] = True
    return m


_BODY = {}


def body(g="neutral"):
    if g not in _BODY:
        _BODY[g] = C.Body(g)
    return _BODY[g]


def gt_projection_evidence(z, kv):
    """Evidence from the GT-projected keypoint mesh points (score 1, in-mask 1, near-other 0, GT inverse depth)."""
    Rg = rot6d_np(z["R_gt"])
    b = body(str(z["gender"]))
    fk = b.forward(Rg, z["betas"], z["trans_c"], verts=kv)
    uv = C.project(z["K"], fk["verts"])
    from w161_synth import square_box_from
    box = square_box_from(C.project(z["K"], fk["joints"]), 1.2)
    one = np.ones(uv.shape[:2])
    ev = G.evidence_features(uv, one, box, z["K"], one, np.zeros_like(one), 1.0 / np.maximum(fk["verts"][..., 2], 0.1))
    return ev


def build_inputs(z, cond, use_depth, rng, others=None, kv=None):
    """-> dict of sequence arrays for the model + the filled init R."""
    T = len(z["valid"])
    init = "oracle" if cond == "oracle_assoc" else "stitched"
    Rin = rot6d_np(z[f"init_{init}_6d"])
    av = z[f"init_{init}_avail"].copy()
    betas = z["init_stitched_betas"]
    ev = z["ev"].copy()
    if cond.startswith("gap"):
        gm = gaps_mask(T, int(cond[3:]))
        av[gm] = False
        ev[gm] = 0
    elif cond == "ev_removed":
        ev[:] = 0
    elif cond == "ev_other_actor":
        ev = others["other_actor"]["ev"][:T].copy()
        if len(ev) < T:
            ev = np.concatenate([ev, np.zeros((T - len(ev),) + ev.shape[1:], ev.dtype)])
    elif cond == "ev_other_clip":
        eo = others["other_clip"]["ev"]
        ev = eo[np.arange(T) % len(eo)].copy()
    elif cond == "ev_shift":
        ev = np.roll(ev, 75, axis=0)
    elif cond == "ev_shuffle":
        for s0 in range(0, T, T_WIN):
            idx = np.arange(s0, min(s0 + T_WIN, T))
            ev[idx] = ev[rng.permutation(idx)]
    elif cond in ("gt2d", "preserve"):
        ev = gt_projection_evidence(z, kv)
    if cond in ("gt_init", "preserve"):
        Rin = rot6d_np(z["R_gt"])
        av = np.ones(T, bool)
    if not use_depth:
        ev[..., 7] = 0
    Rf = G.slerp_fill(Rin, av)
    J, vr, w = G.landmark_rest(body(), betas)
    P, _ = G.fk_local(Rf, J)
    return {"init6d": G.rot_to_6d(Rf).astype(np.float32), "initpos": P.astype(np.float32), "avail": av.astype(np.float32),
            "ev": ev.astype(np.float32), "time": (np.arange(T) / 30.0).astype(np.float32), "jrest_init": J.astype(np.float32),
            "lmv_init": vr.astype(np.float32), "lmw_init": w.astype(np.float32)}, Rf


def window_starts(T):
    st = list(range(0, max(T - T_WIN, 0) + 1, STRIDE))
    if st[-1] != T - T_WIN:
        st.append(T - T_WIN)
    return st


def run_model(model, X, z, cond, dev, rng):
    import torch
    T = len(X["avail"])
    starts = window_starts(T)
    seqkeys = ("init6d", "initpos", "avail", "ev", "time")
    outs = []
    r_swap_src = None
    for i in range(0, len(starts), 16):
        ss = starts[i:i + 16]
        b = {k: torch.from_numpy(np.stack([X[k][s:s + T_WIN] for s in ss])).to(dev) for k in seqkeys}
        b["time"] = b["time"] - b["time"][:, :1]
        for k in ("jrest_init", "lmv_init", "lmw_init"):
            b[k] = torch.from_numpy(np.repeat(X[k][None], len(ss), 0)).to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            if model.arm != "FULL":
                o = model(b)
            elif cond == "r_gt":
                b["active"] = torch.from_numpy(np.stack([z["active_primary"][s:s + T_WIN] for s in ss]).astype(np.float32)).to(dev)
                b["phase"] = torch.from_numpy(np.stack([z["phase_primary"][s:s + T_WIN] for s in ss]).astype(np.int64)).to(dev)
                o = model(b, r_mode="gt")
            elif cond == "r_zero":
                o = model(b, r_mode="zero")
            elif cond == "r_swap":
                if r_swap_src is None:                                     # R predicted for other windows (same actor)
                    r_swap_src = []
                u = model(b, r_mode="pred")
                cp, pp = u["r_in"]
                perm = torch.roll(torch.arange(len(ss)), 1) if len(ss) > 1 else torch.arange(len(ss))
                if len(ss) == 1:
                    cp, pp = torch.roll(cp, T_WIN // 2, 1), torch.roll(pp, T_WIN // 2, 1)
                o = model(b, r_mode="given", r_override=(cp[perm], pp[perm]))
            else:
                o = model(b, r_mode="pred")
        rec = {"R": o["R"].float().cpu().numpy(), "rel": torch.sigmoid(o["rel_logit"]).float().cpu().numpy(),
               "phase": torch.softmax(o["phase_logit"], -1).float().cpu().numpy()}
        if model.arm == "FULL":
            rec["rel_u"] = torch.sigmoid(o["pass_u"]["rel_logit"]).float().cpu().numpy()
            rec["R_u"] = o["pass_u"]["R"].float().cpu().numpy()
        outs.append(rec)
    cat = {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}
    # each frame from the window whose centre is nearest (no rotation averaging)
    centre = np.array(starts) + T_WIN / 2
    wi = np.abs(np.arange(T)[:, None] - centre[None]).argmin(1)
    off = np.arange(T) - np.array(starts)[wi]
    return {k: v[wi, off] for k, v in cat.items()}


def cmd_infer(a):
    import torch
    from w161_model import RGM
    dev = torch.device("cuda")
    seqs = a.seqs or stratum_seqs(a.split, a.strata)
    st = np.load(S / "synth_stats.npz")
    kv = st["kp_vertex"]
    rng = np.random.default_rng(161)
    for arm in a.arms:
        if a.cond in ("r_gt", "r_zero", "r_swap") and arm != "FULL":
            continue
        for seed in a.seeds:
            ck = torch.load(C.W / "ckpt" / f"finetune_{arm}_s{seed}.pt", map_location=dev)
            model = RGM(arm).to(dev).eval()
            model.load_state_dict(ck["model"])
            use_depth = bool(ck["use_depth"])
            out = PRED / a.split / a.cond / f"{arm}_s{seed}"
            out.mkdir(parents=True, exist_ok=True)
            for seq in seqs:
                ks = actors(a.split, seq)
                for k in ks:
                    fn = out / f"{seq}__a{k}.npz"
                    if fn.exists():
                        continue
                    if a.cond == "ev_other_actor" and len(ks) < 2:
                        continue
                    z = load_rec(a.split, seq, k)
                    others = {}
                    if a.cond == "ev_other_actor":
                        others["other_actor"] = load_rec(a.split, seq, [x for x in ks if x != k][0])
                    if a.cond == "ev_other_clip":
                        pool = [s for s in seqs if s != seq]
                        s2 = pool[(seqs.index(seq) + 1) % len(pool)]
                        others["other_clip"] = load_rec(a.split, s2, actors(a.split, s2)[0])
                    X, _ = build_inputs(z, a.cond, use_depth, rng, others, kv)
                    o = run_model(model, X, z, a.cond, dev, rng)
                    np.savez_compressed(fn, R6=G.rot_to_6d(o["R"]).astype(np.float32), rel=o["rel"].astype(np.float16),
                                        phase=o["phase"].astype(np.float16),
                                        **({"rel_u": o["rel_u"].astype(np.float16), "R6_u": G.rot_to_6d(o["R_u"]).astype(np.float32)} if "rel_u" in o else {}))
                    print(a.cond, arm, seed, seq, k, flush=True)


# ------------------------------------------------------------------------------------------------- metrics -------
def thorax_frame_points(R, J, vr, w):
    P, Gm = G.fk_local(R, J)
    LM = G.landmarks_from(Gm, P, J, vr, w)
    G9, P9 = Gm[:, 9], P[:, 9]

    def tf(x):
        return np.einsum("tji,tkj->tki", G9, x - P9[:, None])
    return {"hand": tf(LM[:, 2:4]), "wrist": tf(P[:, [20, 21]]), "elbow": tf(P[:, [18, 19]]), "P": P, "G": Gm, "LM": LM}


def gt_points(z):
    b = body(str(z["gender"]))
    J, vr, w = G.landmark_rest(b, z["betas"])
    return thorax_frame_points(rot6d_np(z["R_gt"]), J, vr, w)


@functools.lru_cache(maxsize=None)
def gt_pts(split, seq, k):
    return gt_points(load_rec(split, seq, k))


def pred_points(R, z):
    J, vr, w = G.landmark_rest(body(), z["init_stitched_betas"])
    return thorax_frame_points(R, J, vr, w)


def hand_masks(z):
    """per hand (T,2): any active class of that hand, hard-negative-only frames."""
    A = z["active_primary"]
    H = z["hard_neg"]
    act = np.stack([A[:, :7].any(1), A[:, 7:].any(1)], 1)
    hn = np.stack([H[:, :7].any(1), H[:, 7:].any(1)], 1) & ~act
    return act, hn


def errors(pp, gp):
    return {k: np.linalg.norm(pp[k] - gp[k], axis=-1) * 100 for k in ("hand", "wrist", "elbow")}       # cm (T,2)


def average_precision(score, y):
    o = np.argsort(-score, kind="stable")
    y = y[o]
    if y.sum() == 0:
        return np.nan
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def ap_resampled(score, y, grp, W):
    """AP of a sequence-cluster bootstrap: frame weight = number of times its sequence was drawn, W (n_boot, n_seq).
    Copies of a frame are ties, evaluated at the end of the tie; W = 1 reproduces average_precision."""
    o = np.argsort(-score, kind="stable")
    y, grp = np.asarray(y, bool)[o], np.asarray(grp)[o]
    pos = np.flatnonzero(y)
    if not len(pos):
        return np.full(len(W), np.nan)
    one = np.zeros((W.shape[1], len(y)), np.float32)
    one[grp, np.arange(len(y))] = 1
    cn = np.cumsum(one, 1, dtype=np.float32)[:, pos]
    ct = np.cumsum(one * y, 1, dtype=np.float32)[:, pos]
    out = np.empty(len(W))
    for i in range(0, len(W), 500):
        w = W[i:i + 500].astype(np.float32)
        wp = w[:, grp[pos]]
        den = wp.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            prec = np.where(wp > 0, (w @ ct) / (w @ cn), 0.0)
            out[i:i + 500] = np.where(den > 0, (wp * prec).sum(1) / den, np.nan)
    return out


def residual_gain(x, m, mo):
    """(intervened - M0) / (matched - M0) of per-sequence errors, on the sequences where the intervention exists."""
    ok = np.isfinite(x) & np.isfinite(m) & np.isfinite(mo)
    if not ok.any():
        return {"residual_gain": None, "intervened_minus_M0": None, "matched_minus_M0": None, "n_seq": 0}
    num, den = float((x - mo)[ok].mean()), float((m - mo)[ok].mean())
    return {"residual_gain": num / den if abs(den) > 1e-9 else None, "intervened_minus_M0": num, "matched_minus_M0": den, "n_seq": int(ok.sum())}


def ref_points_np(P, LM, h, r):
    """Reference point of class (h, r) on numpy FK output (T,24,3), (T,L,3)."""
    from w161_train import ref_point
    return ref_point(P[None], LM[None], h, r)[0]


def label_function(R, betas):
    """Declared label rules on predicted geometry (neutral body, init betas) -> d (T,14), active (T,14)."""
    samples, _ = LB.load_regions()
    d, speed, _, _, _ = LB.relation_distances(body(), R, betas, samples)
    lab = LB.label_block(d, speed)
    return d, lab["active_primary"]


def boot_ci(per_seq, n=10000, seed=161):
    v = np.asarray([x for x in per_seq if np.isfinite(x)])
    if len(v) == 0:
        return {"mean": None, "ci": [None, None], "n_seq": 0}
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return {"mean": float(v.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n_seq": int(len(v))}


def hand_terms(split, seq, k, R):
    """Per frame and hand (T,2), cm: hand / wrist / elbow error and the signed bias of the hand centre toward the nearest
    active GT reference point (positive = toward it; nan where no relation is active)."""
    z = load_rec(split, seq, k)
    gp, pp = gt_pts(split, seq, k), pred_points(R, z)
    out = errors(pp, gp)
    bias = np.full(out["hand"].shape, np.nan)
    G9, P9 = gp["G"][:, 9], gp["P"][:, 9]
    d = np.where(z["active_primary"], z["dist"], np.inf)
    for h in (0, 1):
        dh = d[:, 7 * h:7 * h + 7]
        near = dh.argmin(1)
        for c in range(7):
            fr = np.flatnonzero((near == c) & np.isfinite(dh.min(1)))
            if not len(fr):
                continue
            ref = ref_points_np(gp["P"], gp["LM"], *C.CLASSES[7 * h + c].split(":"))
            ref = np.einsum("tji,tj->ti", G9, ref - P9)
            u = (ref - gp["hand"][:, h])[fr]
            u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-9)
            bias[fr, h] = ((pp["hand"] - gp["hand"])[fr, h] * u).sum(-1) * 100
    out["bias"] = bias
    return out


def seq_metric(split, seq, terms, subset, key="hand"):
    """Mean of `key` (cm) over all actors' frames x hands of `seq` in `subset`; terms: actor -> (hand_terms, avail)."""
    vals, nfr = [], 0
    for k in actors(split, seq):
        if k not in terms:
            continue
        z = load_rec(split, seq, k)
        e, avail = terms[k]
        act, hn = hand_masks(z)
        v = z["valid"] & avail
        m = {"all": np.stack([v, v], 1), "active": act & v[:, None], "hardneg": hn & v[:, None]}[subset]
        vals.append(e[key][m])
        nfr += int(m.any(1).sum())
    if nfr == 0:
        return np.nan, 0
    return float(np.concatenate(vals).mean()), nfr


def cmd_metrics(a):
    """Endpoint tables from stored predictions.  Writes W/results/<split>_metrics.json."""
    split = a.split
    seqs = a.seqs or stratum_seqs(split, a.strata)
    RES.mkdir(parents=True, exist_ok=True)

    def load_pred(cond, arm, seed, seq, k):
        f = PRED / split / cond / f"{arm}_s{seed}" / f"{seq}__a{k}.npz"
        return dict(np.load(f)) if f.exists() else None

    out = {"split": split, "sequences": seqs, "seeds": a.seeds}
    # per-sequence hand error for methods in the main condition
    methods = {}
    for seq in seqs:
        for k in actors(split, seq):
            z = load_rec(split, seq, k)
            T = len(z["valid"])
            st_av = z["init_stitched_avail"]
            ht = functools.partial(hand_terms, split, seq, k)
            methods.setdefault(("WHAM_stitched", None), {}).setdefault(seq, {})[k] = (ht(rot6d_np(z["init_stitched_6d"])), st_av)
            methods.setdefault(("WHAM_oracle", None), {}).setdefault(seq, {})[k] = (ht(rot6d_np(z["init_oracle_6d"])), z["init_oracle_avail"])
            methods.setdefault(("WHAM_longest", None), {}).setdefault(seq, {})[k] = (ht(rot6d_np(z["init_longest_6d"])), z["init_longest_avail"])
            methods.setdefault(("interp", None), {}).setdefault(seq, {})[k] = (ht(G.slerp_fill(rot6d_np(z["init_stitched_6d"]), st_av, max_gap=MAX_GAP)), np.ones(T, bool))
            for arm in ("M0", "NOR", "FULL"):
                for seed in a.seeds:
                    p = load_pred("main", arm, seed, seq, k)
                    if p is not None:
                        methods.setdefault((arm, seed), {}).setdefault(seq, {})[k] = (ht(rot6d_np(p["R6"])), np.ones(T, bool))

    def per_seq(name, seed, subset, common_with=None, key="hand"):
        res = []
        for seq in seqs:
            md = dict(methods.get((name, seed), {}).get(seq, {}))
            if common_with is not None:
                cw = methods[(common_with, None)].get(seq, {})
                md = {k: (R, av & cw[k][1]) for k, (R, av) in md.items() if k in cw}
            res.append(seq_metric(split, seq, md, subset, key)[0])
        return np.array(res)

    def seed_avg(arm, subset, common_with=None, key="hand"):
        return np.nanmean(np.stack([per_seq(arm, s, subset, common_with, key) for s in a.seeds]), 0)

    tab = {}
    for subset in ("all", "active", "hardneg"):
        for arm in ("M0", "NOR", "FULL"):
            tab[f"{arm}|{subset}"] = seed_avg(arm, subset).tolist()
            tab[f"{arm}|{subset}|common_stitched"] = seed_avg(arm, subset, "WHAM_stitched").tolist()
        for base in ("WHAM_stitched", "WHAM_oracle", "WHAM_longest", "interp"):
            tab[f"{base}|{subset}"] = per_seq(base, None, subset).tolist()
    out["per_sequence_hand_error_cm"] = tab
    sup = {}
    for subset in ("all", "active", "hardneg"):
        for nm in ("interp", "WHAM_stitched"):
            n = [seq_metric(split, seq, methods[(nm, None)].get(seq, {}), subset)[1] for seq in seqs]
            sup[f"{subset}|{'all_valid' if nm == 'interp' else 'common_stitched'}"] = {"n_seq": int(np.sum(np.array(n) > 0)), "n_frames": int(np.sum(n)), "per_sequence": n}
    out["support"] = sup
    out["secondary_cm_common_stitched"] = {}
    for key, subset in (("wrist", "all"), ("elbow", "all"), ("wrist", "active"), ("elbow", "active"), ("bias", "active")):
        w = per_seq("WHAM_stitched", None, subset, "WHAM_stitched", key)
        row = {"WHAM_stitched": boot_ci(w)}
        for arm in ("M0", "NOR", "FULL"):
            x = seed_avg(arm, subset, "WHAM_stitched", key)
            row[arm] = boot_ci(x)
            row[f"{arm}_minus_WHAM_stitched"] = boot_ci(x - w)
        out["secondary_cm_common_stitched"][f"{key}|{subset}"] = row

    def contrast(x, y, subset, common_with=None):
        d = seed_avg(x, subset, common_with) - (seed_avg(y, subset, common_with) if y in ("M0", "NOR", "FULL") else per_seq(y, None, subset, common_with))
        per_seed = []
        for s in a.seeds:
            dx = per_seq(x, s, subset, common_with)
            dy = per_seq(y, s, subset, common_with) if y in ("M0", "NOR", "FULL") else per_seq(y, None, subset, common_with)
            per_seed.append(float(np.nanmean(dx - dy)))
        return {**boot_ci(d), "per_seed": per_seed, "per_sequence": d.tolist()}

    out["E1_NOR_minus_M0"] = {s: contrast("NOR", "M0", s) for s in ("all", "active")}
    out["E2_FULL_minus_NOR"] = {s: contrast("FULL", "NOR", s) for s in ("active", "hardneg", "all")}
    out["E3_FULL_minus_WHAM_stitched"] = {s: contrast("FULL", "WHAM_stitched", s, "WHAM_stitched") for s in ("active", "all")}
    out["FULL_minus_interp"] = {s: contrast("FULL", "interp", s) for s in ("active", "all")}
    (RES / f"{split}_metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k.startswith(("E1", "E2", "E3"))}, indent=1)[:3000])


# --------------------------------------------------------------------------------------------- endpoints --------
def events(mask):
    return LB.runs(mask)


def event_f1(pred, gt):
    pe, ge = events(pred), events(gt)
    if not pe and not ge:
        return np.nan, np.nan, np.nan, []
    def ov(a, b):
        return a[0] < b[1] and b[0] < a[1]
    mp = sum(any(ov(p_, g_) for g_ in ge) for p_ in pe)
    mg = sum(any(ov(g_, p_) for p_ in pe) for g_ in ge)
    P = mp / len(pe) if pe else np.nan
    R_ = mg / len(ge) if ge else np.nan
    F = 2 * P * R_ / (P + R_) if pe and ge and (P + R_) > 0 else 0.0
    timing = []
    for g_ in ge:
        m = [p_ for p_ in pe if ov(g_, p_)]
        if m:
            timing.append((m[0][0] - g_[0], m[-1][1] - g_[1]))
    return P, R_, F, timing


def box_iou(a, b):
    x0, y0 = np.maximum(a[..., 0], b[..., 0]), np.maximum(a[..., 1], b[..., 1])
    x1, y1 = np.minimum(a[..., 2], b[..., 2]), np.minimum(a[..., 3], b[..., 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    ar = lambda q: (q[..., 2] - q[..., 0]) * (q[..., 3] - q[..., 1])  # noqa: E731
    return inter / np.maximum(ar(a) + ar(b) - inter, 1e-9)


def cmd_endpoints(a):
    """B1 relation, A1 subject, C1 gaps, D1 R interventions, E interventions, 6.3 attribution, preservation."""
    split = a.split
    seqs_u = stratum_seqs(split, ["TEST_U"]) if split == "test" else list(C.VAL_SELECT)
    two = sorted({f.stem.split("__a")[0] for f in (S / split).glob("*__a1.npz")})
    qual = json.loads((C.W / "labels/stats.json").read_text())["G0.6_TEST_U_qualifying_classes"] if split == "test" else list(C.CLASSES)
    qi = [C.CLASSES.index(c) for c in qual]
    seeds = a.seeds
    out = {"split": split, "qualifying_classes": qual}

    def pred(cond, arm, seed, seq, k):
        f = PRED / split / cond / f"{arm}_s{seed}" / f"{seq}__a{k}.npz"
        return dict(np.load(f)) if f.exists() else None

    # ---------------- B1: relation detection (pooled frames, common frames = valid & WHAM-stitched available)
    pooled = {m: {c: ([], []) for c in qi} for m in ("FULL", "NOR", "M0", "LF_WHAM", "LF_FULL")}
    seq_rows = []
    for seq in seqs_u:
        for k in actors(split, seq):
            z = load_rec(split, seq, k)
            m = z["valid"] & z["init_stitched_avail"]
            y = z["active_primary"][m]
            sc = {}
            for arm in ("FULL", "NOR", "M0"):
                ps = [pred("main", arm, s, seq, k) for s in seeds]
                ps = [p_ for p_ in ps if p_ is not None]
                if ps:
                    key = "rel_u" if arm == "FULL" else "rel"
                    sc[arm] = np.mean([p_[key].astype(np.float32) for p_ in ps], 0)[m]
            dW, actW = label_function(G.slerp_fill(rot6d_np(z["init_stitched_6d"]), z["init_stitched_avail"]), z["init_stitched_betas"])
            sc["LF_WHAM"] = -dW[m]
            pf = pred("main", "FULL", seeds[0], seq, k)
            if pf is not None:
                dF, actF = label_function(rot6d_np(pf["R6"]), z["init_stitched_betas"])
                sc["LF_FULL"] = -dF[m]
            for name, v in sc.items():
                for c in qi:
                    pooled[name][c][0].append(v[:, c])
                    pooled[name][c][1].append(y[:, c])
            seq_rows.append(seq)
    ap = {}
    for name, d in pooled.items():
        per = {}
        for c in qi:
            if d[c][0]:
                per[C.CLASSES[c]] = average_precision(np.concatenate(d[c][0]), np.concatenate(d[c][1]).astype(bool))
        ap[name] = {"per_class": per, "macro_AP": float(np.nanmean(list(per.values()))) if per else None}
    out["B1_macro_AP"] = ap
    # sequence-cluster bootstrap (declared: 10,000 resamples) of macro-AP differences FULL - comparator
    useqs = sorted(set(seq_rows))
    rng = np.random.default_rng(161)
    draw = rng.integers(0, len(useqs), (10000, len(useqs)))
    W_ = np.stack([(draw == i).sum(1) for i in range(len(useqs))], 1)
    macro = {}
    for name in ("FULL", "M0", "NOR", "LF_WHAM", "LF_FULL"):
        if not pooled[name][qi[0]][0]:
            continue
        per_c = []
        for c in qi:
            sc_, y_ = pooled[name][c]
            grp = np.concatenate([np.full(len(v), useqs.index(q)) for v, q in zip(sc_, seq_rows)])
            per_c.append(ap_resampled(np.concatenate(sc_), np.concatenate(y_), grp, W_))
        per_c = np.stack(per_c)
        ok = np.isfinite(per_c)
        macro[name] = np.where(ok, per_c, 0).sum(0) / np.maximum(ok.sum(0), 1)
    bd = {comp: {"diff": ap["FULL"]["macro_AP"] - ap[comp]["macro_AP"],
                 "ci": [float(x) for x in np.percentile(macro["FULL"] - macro[comp], [2.5, 97.5])], "resamples": 10000, "n_seq": len(useqs)}
          for comp in ("M0", "NOR", "LF_WHAM", "LF_FULL") if comp in macro}
    out["B1_support"] = {C.CLASSES[c]: {"positive_frames": int(sum(v.sum() for v in pooled["LF_WHAM"][c][1])),
                                        "positive_sequences": len({q for v, q in zip(pooled["LF_WHAM"][c][1], seq_rows) if v.any()})} for c in qi}
    # per-seed macro AP for the seed-sign rule
    out["B1_macro_AP_per_seed"] = {}
    for arm in ("FULL", "NOR", "M0"):
        for s in seeds:
            sc_, y_ = [], []
            for seq in seqs_u:
                for k in actors(split, seq):
                    p_, z = pred("main", arm, s, seq, k), load_rec(split, seq, k)
                    m = z["valid"] & z["init_stitched_avail"]
                    sc_.append(p_["rel_u" if arm == "FULL" else "rel"].astype(np.float32)[m])
                    y_.append(z["active_primary"][m])
            sc_, y_ = np.concatenate(sc_), np.concatenate(y_)
            out["B1_macro_AP_per_seed"][f"{arm}_s{s}"] = float(np.nanmean([average_precision(sc_[:, c], y_[:, c].astype(bool)) for c in qi]))
    out["B1_FULL_minus"] = bd

    # ---------------- E interventions and 6.3 attribution (hand error on TEST_U)
    @functools.lru_cache(maxsize=None)
    def herr(cond, arm, s, seq, k):
        p_ = pred(cond, arm, s, seq, k)
        if p_ is None:
            return None
        z = load_rec(split, seq, k)
        e = errors(pred_points(rot6d_np(p_["R6"]), z), gt_pts(split, seq, k))["hand"]
        act, _ = hand_masks(z)
        v = z["valid"]
        return {q: (float(e[mm].sum()), int(mm.sum())) for q, mm in (("all", np.stack([v, v], 1)), ("active", act & v[:, None]))}

    conds = ("main", "ev_removed", "ev_other_actor", "ev_other_clip", "ev_shift", "ev_shuffle", "r_gt", "r_zero", "r_swap",
             "oracle_assoc", "gt2d", "gt_init")
    per_seq = {}
    for cond in conds:
        for arm in ("M0", "NOR", "FULL"):
            for subset in ("active", "all"):
                vals = []
                for seq in seqs_u:
                    acc = []
                    for s in seeds:
                        num, den = 0.0, 0
                        for k in actors(split, seq):
                            r_ = herr(cond, arm, s, seq, k)
                            if r_ is None:
                                continue
                            num += r_[subset][0]
                            den += r_[subset][1]
                        if den:
                            acc.append(num / den)
                    vals.append(float(np.mean(acc)) if acc else np.nan)
                per_seq[f"{cond}|{arm}|{subset}"] = vals
    out["per_sequence_hand_error_cm_by_condition"] = per_seq

    def rg(cond, arm, subset):
        x, m, mo = (np.array(per_seq[f"{c}|{ar}|{subset}"]) for c, ar in ((cond, arm), ("main", arm), ("main", "M0")))
        return residual_gain(x, m, mo)
    out["E_interventions"] = {f"{arm}|{cond}|{subset}": rg(cond, arm, subset) for arm in ("NOR", "FULL")
                              for cond in ("ev_removed", "ev_other_actor", "ev_other_clip", "ev_shift", "ev_shuffle") for subset in ("active", "all")}
    out["attribution_6_3"] = {f"{cond}|{arm}|{subset}": boot_ci(np.array(per_seq[f"{cond}|{arm}|{subset}"]) - np.array(per_seq[f"main|{arm}|{subset}"]))
                              for cond in ("oracle_assoc", "gt2d", "r_gt", "gt_init") for arm in ("FULL",) for subset in ("active", "all")}
    (RES / f"{split}_endpoints.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ("B1_macro_AP", "B1_FULL_minus")}, indent=1, default=float)[:3000])


def cmd_endpoints2(a):
    """A1 subject, C1 gaps, D1 R interventions, preservation, census strata (6.3)."""
    split = a.split
    seeds = a.seeds
    seqs_u = stratum_seqs(split, ["TEST_U"]) if split == "test" else list(C.VAL_SELECT)
    two = sorted({f.stem.split("__a")[0] for f in (S / split).glob("*__a1.npz")})
    out = {"split": split}
    PG = C.W / "perception/gt" / split

    def pred(cond, arm, seed, seq, k):
        f = PRED / split / cond / f"{arm}_s{seed}" / f"{seq}__a{k}.npz"
        return dict(np.load(f)) if f.exists() else None

    def seed_R(cond, arm, seq, k):
        ps = [pred(cond, arm, s_, seq, k) for s_ in seeds]
        return [rot6d_np(p_["R6"]) for p_ in ps if p_ is not None]

    def cam_rel_joints(R, J):
        P, Gm = G.fk_local(R, J)
        return np.einsum("tij,tkj->tki", R[:, 0], P)            # root-relative, camera orientation

    # ---------------------------------------------------------------- A1 subject grounding (all two-actor sequences)
    a1 = {"sequences": two, "per_sequence": {}}
    for seq in two:
        ks = actors(split, seq)
        zs = {k: load_rec(split, seq, k) for k in ks}
        gb = {k: np.load(PG / f"{seq}__a{k}.npz")["box_mesh"] for k in ks}
        row = {}
        for k in ks:
            z = zs[k]
            v = z["valid"]
            other = [x for x in ks if x != k][0]
            sb = np.where(np.isfinite(z["box"]).all(1)[:, None], z["box"], np.nan)
            iou_own, iou_oth = box_iou(sb, gb[k]), box_iou(sb, gb[other])
            src = z["box_src"]
            orc = z["oracle_track"]
            ok_track = (src == 2) & (((orc >= 0) & (z["assigned"] == orc)) | ((orc < 0) & (iou_own > iou_oth) & (iou_own > 0.1)))
            ok_mask = (src == 3) & (iou_own > iou_oth) & (iou_own > 0.1)
            cov_full = float(((ok_track | ok_mask) & v).sum() / max(v.sum(), 1))
            lt = z["init_longest_track"]
            cov_long = float((v & (lt >= 0) & (lt == orc)).sum() / max(v.sum(), 1))
            cov_st = float((v & (z["assigned"] >= 0) & (z["assigned"] == orc)).sum() / max(v.sum(), 1))
            ovl = v & (box_iou(gb[k], gb[other]) >= 0.1)
            # overlap-frame hand error FULL (seed mean) vs WHAM_oracle on common frames
            Rs = seed_R("main", "FULL", seq, k)
            gp = gt_pts(split, seq, k)
            m = ovl & z["init_oracle_avail"]
            eF = np.mean([errors(pred_points(R, z), gp)["hand"][m].mean() for R in Rs]) if Rs and m.any() else np.nan
            eO = errors(pred_points(rot6d_np(z["init_oracle_6d"]), z), gp)["hand"][m].mean() if m.any() else np.nan
            # subject swap: output prompted on k closer to GT k than to GT other (camera-orientation root-relative joints)
            both = v & zs[other]["valid"]
            Jk = G.landmark_rest(body(str(z["gender"])), z["betas"])[0]
            Jo = G.landmark_rest(body(str(zs[other]["gender"])), zs[other]["betas"])[0]
            Jn = G.landmark_rest(body(), z["init_stitched_betas"])[0]
            gk = cam_rel_joints(rot6d_np(z["R_gt"]), Jk)
            go = cam_rel_joints(rot6d_np(zs[other]["R_gt"]), Jo)
            fr = []
            for R in Rs:
                pk = cam_rel_joints(R, Jn)
                dk = np.linalg.norm(pk - gk, axis=-1).mean(1)
                do = np.linalg.norm(pk - go, axis=-1).mean(1)
                fr.append(float((dk[both] < do[both]).mean()) if both.any() else np.nan)
            row[k] = {"coverage_FULL_evidence": cov_full, "coverage_WHAM_longest": cov_long, "coverage_WHAM_stitched": cov_st,
                      "overlap_frames": int(ovl.sum()), "overlap_hand_err_FULL_cm": float(eF), "overlap_hand_err_WHAM_oracle_cm": float(eO),
                      "swap_follow_rate": float(np.nanmean(fr)) if fr else None, "swap_frames": int(both.sum())}
        a1["per_sequence"][seq] = row
    rows = [r for d in a1["per_sequence"].values() for r in d.values()]
    a1["summary"] = {k: float(np.nanmean([r[k] for r in rows if r[k] is not None])) for k in
                     ("coverage_FULL_evidence", "coverage_WHAM_longest", "coverage_WHAM_stitched", "overlap_hand_err_FULL_cm",
                      "overlap_hand_err_WHAM_oracle_cm", "swap_follow_rate")}
    seqd = {k: np.array([np.nanmean([r[k] for r in d.values()]) for d in a1["per_sequence"].values()]) for k in
            ("coverage_FULL_evidence", "coverage_WHAM_longest", "overlap_hand_err_FULL_cm", "overlap_hand_err_WHAM_oracle_cm")}
    a1["coverage_FULL_minus_longest"] = boot_ci(seqd["coverage_FULL_evidence"] - seqd["coverage_WHAM_longest"])
    a1["overlap_err_FULL_minus_oracle"] = boot_ci(seqd["overlap_hand_err_FULL_cm"] - seqd["overlap_hand_err_WHAM_oracle_cm"])
    out["A1"] = a1

    # ---------------------------------------------------------------- C1 artificial gaps (TEST_U)
    c1 = {}
    for L_ in (15, 45, 90):
        cond = f"gap{L_}"
        res = {m: {"inside": [], "still": [], "moving": [], "end": []} for m in ("FULL", "M0", "interp")}
        for seq in seqs_u:
            acc = {m: {kk: [] for kk in ("inside", "still", "moving", "end")} for m in res}
            for k in actors(split, seq):
                z = load_rec(split, seq, k)
                T = len(z["valid"])
                gm = gaps_mask(T, L_) & z["valid"]
                if not gm.any():
                    continue
                gp = gt_pts(split, seq, k)
                Jg = G.landmark_rest(body(str(z["gender"])), z["betas"])[0]
                Pg, _ = G.fk_local(rot6d_np(z["R_gt"]), Jg)
                sp = np.zeros(T)
                sp[1:] = np.linalg.norm(np.diff(Pg, axis=0), axis=-1).mean(1) * 30
                endm = np.zeros(T, bool)
                for s0 in range(150, T, 300):
                    endm[max(s0 + L_ - 5, s0):s0 + L_] = True
                endm &= gm
                av = z["init_stitched_avail"] & ~gaps_mask(T, L_)
                Ri = G.slerp_fill(rot6d_np(z["init_stitched_6d"]), av, max_gap=MAX_GAP)
                methods = {"interp": [Ri], "FULL": seed_R(cond, "FULL", seq, k), "M0": seed_R(cond, "M0", seq, k)}
                for m, Rs in methods.items():
                    if not Rs:
                        continue
                    e = np.mean([errors(pred_points(R, z), gp)["hand"].mean(1) for R in Rs], 0)
                    # gap-level stillness: mean GT joint speed over the gap
                    still = np.zeros(T, bool)
                    for s0 in range(150, T, 300):
                        seg = slice(s0, min(s0 + L_, T))
                        if sp[seg].size:
                            still[seg] = sp[seg].mean() < 0.1
                    acc[m]["inside"].append(e[gm])
                    acc[m]["still"].append(e[gm & still])
                    acc[m]["moving"].append(e[gm & ~still])
                    acc[m]["end"].append(e[endm])
            for m in res:
                for kk in res[m]:
                    v_ = np.concatenate(acc[m][kk]) if acc[m][kk] else np.zeros(0)
                    res[m][kk].append(float(v_.mean()) if len(v_) else np.nan)
        c1[cond] = {"per_sequence": res,
                    "FULL_minus_interp": {kk: boot_ci(np.array(res["FULL"][kk]) - np.array(res["interp"][kk])) for kk in ("inside", "still", "moving", "end")},
                    "FULL_minus_M0": {kk: boot_ci(np.array(res["FULL"][kk]) - np.array(res["M0"][kk])) for kk in ("inside", "still", "moving", "end")}}
    out["C1"] = c1

    # ---------------------------------------------------------------- D1 R interventions + preservation + census
    d1 = {}
    ARM = {13, 14, 16, 17, 18, 19, 20, 21, 22, 23}
    nonarm = [j for j in range(22) if j not in ARM]
    for cond in ("r_gt", "r_zero", "r_swap"):
        dchg, nchg = [], []
        for seq in seqs_u:
            a_, b_ = [], []
            for k in actors(split, seq):
                z = load_rec(split, seq, k)
                act = z["active_primary"] & z["valid"][:, None]
                for s_ in seeds:
                    pm, pc = pred("main", "FULL", s_, seq, k), pred(cond, "FULL", s_, seq, k)
                    if pm is None or pc is None:
                        continue
                    Rm, Rc = rot6d_np(pm["R6"]), rot6d_np(pc["R6"])
                    J, vr, w = G.landmark_rest(body(), z["init_stitched_betas"])
                    Pm, Gm_ = G.fk_local(Rm, J)
                    Pc, Gc = G.fk_local(Rc, J)
                    LMm, LMc = G.landmarks_from(Gm_, Pm, J, vr, w), G.landmarks_from(Gc, Pc, J, vr, w)
                    from w161_train import ref_point as _rp
                    for ci, cname in enumerate(C.CLASSES):
                        if not act[:, ci].any():
                            continue
                        h, r = cname.split(":")
                        hi = 2 if h == "L" else 3
                        rm = _rp(Pm[None], LMm[None], h, r)[0]
                        rc = _rp(Pc[None], LMc[None], h, r)[0]
                        dm = np.linalg.norm(LMm[:, hi] - rm, axis=-1)
                        dc = np.linalg.norm(LMc[:, hi] - rc, axis=-1)
                        a_.append((dc - dm)[act[:, ci]] * 100)
                    b_.append(np.degrees(G.geodesic(Rm[:, nonarm], Rc[:, nonarm])).mean(1)[z["valid"]])
            dchg.append(float(np.concatenate(a_).mean()) if a_ else np.nan)
            nchg.append(float(np.concatenate(b_).mean()) if b_ else np.nan)
        d1[cond] = {"hand_ref_distance_change_cm": boot_ci(np.array(dchg)), "nonarm_joint_change_deg": boot_ci(np.array(nchg))}
    out["D1"] = d1
    pres = []
    for seq in seqs_u:
        v_ = []
        for k in actors(split, seq):
            z = load_rec(split, seq, k)
            Rg = rot6d_np(z["R_gt"])
            for R in seed_R("preserve", "FULL", seq, k):
                hp, hg = pred_points(R, z)["hand"], pred_points(Rg, z)["hand"]
                v_.append(np.linalg.norm(hp - hg, axis=-1)[z["valid"]].ravel() * 100)
        pres.append(float(np.concatenate(v_).mean()) if v_ else np.nan)
    out["preservation_hand_change_cm"] = {**boot_ci(np.array(pres)), "per_sequence": pres, "criterion": "< 2 cm"}
    (RES / f"{split}_endpoints2.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"A1": a1["summary"], "C1": {k: v["FULL_minus_interp"]["inside"] for k, v in c1.items()}, "D1": d1,
                      "preservation": out["preservation_hand_change_cm"]["mean"]}, indent=1, default=float))


# ------------------------------------------------------------------------------------- spec 6.1 probes (GPU) -------
PREFIX = 15                  # declared 0.5 s matched prefix
PROBE_MATCH_CM = 5.0         # prefix pose match: mean pelvis-frame joint distance (joints 1-21) over the prefix
PROBE_DIVERGE_CM = 15.0      # continuation divergence: same distance over frames PREFIX..T_WIN-1
BETA_SCALES = (-2.0, 0.0, 2.0)


def _gt_local_joints(R, J):
    P, _ = G.fk_local(R, J)
    return P[:, 1:22]


def _pairs(prefixes, conts, groups):
    """For each window a: the window b of another group with the nearest prefix among those with prefix distance
    < PROBE_MATCH_CM and continuation distance > PROBE_DIVERGE_CM.  -> list of (a, b, d_prefix, d_cont) in cm."""
    n = len(prefixes)
    out = []
    Pf = np.stack(prefixes)
    Cf = np.stack(conts)
    for a in range(n):
        dp = np.linalg.norm(Pf - Pf[a], axis=-1).mean((1, 2)) * 100
        dc = np.linalg.norm(Cf - Cf[a], axis=-1).mean((1, 2)) * 100
        ok = (dp < PROBE_MATCH_CM) & (dc > PROBE_DIVERGE_CM) & (np.asarray(groups) != groups[a])
        if ok.any():
            b = int(np.where(ok)[0][np.argmin(dp[ok])])
            out.append((a, b, float(dp[b]), float(dc[b])))
    return out


def _fwd(model, X, dev):
    import torch
    b = {k: torch.from_numpy(np.asarray(X[k])[None]).to(dev) for k in ("init6d", "initpos", "avail", "ev", "time", "jrest_init", "lmv_init", "lmw_init")}
    b["time"] = b["time"] - b["time"][:, :1]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        o = model(b) if model.arm != "FULL" else model(b, r_mode="pred")
    return o["R"].float().cpu().numpy()[0]


def cmd_probes(a):
    """Spec 6.1: matched-prefix divergent continuations (TEST_U real, AMASS HOLDOUT synthetic) and AMASS HOLDOUT betas
    rescale.  Raw per-pair / per-window numbers -> W/results/probes_<split>.json."""
    import torch
    from w161_model import RGM
    from w161_synth import Engine, AmassSynth
    dev = torch.device("cuda")
    split = a.split
    seqs = stratum_seqs(split, ["TEST_U"])
    st = np.load(S / "synth_stats.npz")
    kv = st["kp_vertex"]
    # ---- real windows (TEST_U): valid everywhere, stitched init available on the whole prefix
    real = []
    for seq in seqs:
        for k in actors(split, seq):
            z = load_rec(split, seq, k)
            T = len(z["valid"])
            Jg = G.landmark_rest(body(str(z["gender"])), z["betas"])[0]
            Pg = _gt_local_joints(rot6d_np(z["R_gt"]), Jg)
            for s0 in range(0, T - T_WIN + 1, T_WIN // 4):
                if z["valid"][s0:s0 + T_WIN].all() and z["init_stitched_avail"][s0:s0 + PREFIX].all():
                    real.append({"seq": seq, "k": k, "s0": s0, "P": Pg[s0:s0 + T_WIN]})
    rp = _pairs([r["P"][:PREFIX] for r in real], [r["P"][PREFIX:] for r in real], [r["seq"] for r in real])
    # ---- AMASS HOLDOUT windows
    ckp = {}
    out = {"split": split, "prefix": PREFIX, "match_cm": PROBE_MATCH_CM, "diverge_cm": PROBE_DIVERGE_CM, "real_pairs": [], "amass_pairs": [],
           "betas_rescale": []}
    for arm in a.arms:
        for seed in a.seeds:
            ck = torch.load(C.W / "ckpt" / f"finetune_{arm}_s{seed}.pt", map_location=dev)
            model = RGM(arm).to(dev).eval()
            model.load_state_dict(ck["model"])
            ckp[(arm, seed)] = (model, bool(ck["use_depth"]))
    use_depth = next(iter(ckp.values()))[1]
    E = Engine(use_depth=use_depth, contamination=False, occlusion=True)
    hold = AmassSynth("holdout", E, stride=T_WIN // 2)
    am = []
    for wi in range(len(hold)):
        i, s0 = hold.windows[wi]
        R, _ = hold.posed(i, s0)
        m = hold.meta[i]
        J = E.landmark_rest(m["gender"], np.asarray(m["betas"], float))[0]
        am.append({"wi": wi, "file": i, "P": _gt_local_joints(R, J)})
    ap = _pairs([r["P"][:PREFIX] for r in am], [r["P"][PREFIX:] for r in am], [r["file"] for r in am])
    print("pairs real", len(rp), "amass", len(ap), flush=True)

    def follow(Rout, Jn, Pa, Pb):
        Po = _gt_local_joints(Rout, Jn)[PREFIX:]
        da = np.linalg.norm(Po - Pa[PREFIX:], axis=-1).mean(1)
        db = np.linalg.norm(Po - Pb[PREFIX:], axis=-1).mean(1)
        return float((da < db).mean()), float(da.mean() * 100)

    rngz = np.random.default_rng(1611)
    for (ia, ib, dp, dc) in rp:
        A_, B_ = real[ia], real[ib]
        z = load_rec(split, A_["seq"], A_["k"])
        rec = {"a": [A_["seq"], A_["k"], A_["s0"]], "b": [B_["seq"], B_["k"], B_["s0"]], "d_prefix_cm": dp, "d_cont_cm": dc, "arms": {}}
        for (arm, seed), (model, ud) in ckp.items():
            X, _ = build_inputs(z, "main", ud, rngz, None, kv)
            X = {k: (v[A_["s0"]:A_["s0"] + T_WIN] if np.ndim(v) and len(v) == len(z["valid"]) else v) for k, v in X.items()}
            av = X["avail"].copy()
            av[PREFIX:] = 0
            Rin = rot6d_np(z["init_stitched_6d"][A_["s0"]:A_["s0"] + T_WIN])
            Rf = G.slerp_fill(Rin, av > 0)
            P, _ = G.fk_local(Rf, X["jrest_init"].astype(float))
            X.update(init6d=G.rot_to_6d(Rf).astype(np.float32), initpos=P.astype(np.float32), avail=av.astype(np.float32))
            Rout = _fwd(model, X, dev)
            rec["arms"][f"{arm}_s{seed}"] = follow(Rout, X["jrest_init"].astype(float), A_["P"], B_["P"])
            if "hold" not in rec["arms"]:
                rec["arms"]["hold"] = follow(Rf, X["jrest_init"].astype(float), A_["P"], B_["P"])
        out["real_pairs"].append(rec)
    for (ia, ib, dp, dc) in ap:
        A_, B_ = am[ia], am[ib]
        rec = {"a": int(A_["wi"]), "b": int(B_["wi"]), "d_prefix_cm": dp, "d_cont_cm": dc, "arms": {}}
        smp = hold.item(A_["wi"], np.random.default_rng(16100 + ia), prefix=PREFIX)
        for (arm, seed), (model, ud) in ckp.items():
            Rout = _fwd(model, smp, dev)
            rec["arms"][f"{arm}_s{seed}"] = follow(Rout, smp["jrest_init"].astype(float), A_["P"], B_["P"])
        R0 = G.slerp_fill(rot6d_np(smp["init6d"]), smp["avail"] > 0)
        rec["arms"]["hold"] = follow(R0, smp["jrest_init"].astype(float), A_["P"], B_["P"])
        out["amass_pairs"].append(rec)
    # ---- betas rescale (AMASS HOLDOUT, every 4th window): hand-centre error in the thorax frame per beta_0 offset
    for wi in range(0, len(hold), 4):
        i, _ = hold.windows[wi]
        b0 = np.asarray(hold.meta[i]["betas"], float)
        for bs in BETA_SCALES:
            bb = b0.copy()
            bb[0] = bs
            smp = hold.item(wi, np.random.default_rng(26100 + wi), betas_override=bb)
            Jg = smp["jrest_gt"].astype(float)
            g = hold.meta[i]["gender"]
            _, vr, w = E.landmark_rest(g, bb)
            gp = thorax_frame_points(rot6d_np(smp["gt6d"]), Jg, vr, w)
            Jn, vn, wn = smp["jrest_init"].astype(float), smp["lmv_init"].astype(float), smp["lmw_init"].astype(float)
            rec = {"wi": wi, "beta0": bs, "arms": {}}
            Ri = G.slerp_fill(rot6d_np(smp["init6d"]), smp["avail"] > 0)
            rec["arms"]["init"] = float(errors(thorax_frame_points(Ri, Jn, vn, wn), gp)["hand"].mean())
            for (arm, seed), (model, ud) in ckp.items():
                Rout = _fwd(model, smp, dev)
                rec["arms"][f"{arm}_s{seed}"] = float(errors(thorax_frame_points(Rout, Jn, vn, wn), gp)["hand"].mean())
            out["betas_rescale"].append(rec)
    (RES / f"probes_{split}.json").write_text(json.dumps(out, default=float))
    print("probes done", len(out["real_pairs"]), len(out["amass_pairs"]), len(out["betas_rescale"]), flush=True)


# ----------------------------------------------- 6.3 census strata, 6.1 pose-matched pairs, B1 events, C1 phase (CPU) -
CENSUS_THR, CENSUS_MIN, CENSUS_DIP = 35.0, 10, 2          # census rules (W161 failure census): % of GT arm length
ARM = {0: (16, 18, 20), 1: (17, 19, 21)}                  # shoulder, elbow, wrist per hand (0 = L, 1 = R)
WRIST_K35 = (9, 10)


def census_runs(e, thr=CENSUS_THR, min_len=CENSUS_MIN, dip=CENSUS_DIP):
    """Census find_runs on a dense (T,) array (nan = undefined): runs of e >= thr allowing dips <= dip, len >= min_len."""
    idx = np.flatnonzero(np.nan_to_num(e, nan=-1.0) >= thr)
    if not len(idx):
        return []
    out, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev - 1 > dip:
            out.append((start, prev))
            start = i
        prev = i
    out.append((start, prev))
    return [(int(a_), int(b_)) for a_, b_ in out if b_ - a_ + 1 >= min_len]


def held_mask(avail, max_gap=MAX_GAP):
    T = len(avail)
    idx = np.flatnonzero(avail)
    h = np.ones(T, bool)
    if not len(idx):
        return h
    h[idx[0]:idx[-1] + 1] = False
    for a_, b_ in zip(idx[:-1], idx[1:]):
        if b_ - a_ > max_gap:
            h[a_ + 1:b_] = True
    return h


def _cover(a, b):
    """fraction of box a (T,4) covered by box b (T,4)."""
    x0, y0 = np.maximum(a[:, 0], b[:, 0]), np.maximum(a[:, 1], b[:, 1])
    x1, y1 = np.minimum(a[:, 2], b[:, 2]), np.minimum(a[:, 3], b[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    return inter / np.maximum((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]), 1e-9)


def census_actor(split, seq, k, z):
    """Census intervals on the deployable WHAM path (stitched + W159 interp) with data-only labels."""
    T = len(z["valid"])
    Jg = G.landmark_rest(body(str(z["gender"])), z["betas"])[0]
    Rg = rot6d_np(z["R_gt"])
    Pg, _ = G.fk_local(Rg, Jg)
    Ri = G.slerp_fill(rot6d_np(z["init_stitched_6d"]), z["init_stitched_avail"], max_gap=MAX_GAP)
    Jn = G.landmark_rest(body(), z["init_stitched_betas"])[0]
    Pi, _ = G.fk_local(Ri, Jn)
    pct = np.full((T, 2), np.nan)
    camv = np.zeros((T, 2, 3))
    for h in (0, 1):
        sj, ej, wj = ARM[h]
        arm_g = np.linalg.norm(Jg[sj] - Jg[ej]) + np.linalg.norm(Jg[ej] - Jg[wj])
        pct[:, h] = 100 * np.linalg.norm(Pi[:, wj] - Pg[:, wj], axis=-1) / arm_g
        camv[:, h] = np.einsum("tij,tj->ti", Ri[:, 0], Pi[:, wj]) - np.einsum("tij,tj->ti", Rg[:, 0], Pg[:, wj])
    pct[~z["valid"]] = np.nan
    e = np.nanmax(np.where(np.isnan(pct), -1, pct), 1)
    e[~z["valid"]] = np.nan
    held = held_mask(z["init_stitched_avail"])
    _, actW = label_function(Ri, z["init_stitched_betas"])
    ks = actors(split, seq)
    PG = C.W / "perception/gt" / split
    gb = np.load(PG / f"{seq}__a{k}.npz")["box_mesh"]
    cov = np.zeros(T)
    for o in ks:
        if o != k:
            ob = np.load(PG / f"{seq}__a{o}.npz")["box_mesh"]
            cov = np.maximum(cov, np.nan_to_num(_cover(gb, ob), nan=0.0))
    out = []
    for f0, f1 in census_runs(e):
        sl = slice(f0, f1 + 1)
        vv = z["valid"][sl]
        h = 0 if np.nanmean(pct[sl, 0]) >= np.nanmean(pct[sl, 1]) else 1
        cv = camv[sl, h][vv]
        lab = []
        if (cv[:, 2] ** 2).sum() / max((cv ** 2).sum(), 1e-9) >= 0.6:
            lab.append("depth_axis")
        if (z["sc"][sl, WRIST_K35[h]][vv] >= 0.3).mean() < 0.5:
            lab.append("wrist_undetected")
        if cov[sl].max() >= 0.1:
            lab.append("overlap")
        ga = z["active_primary"][sl]
        if (ga & ~actW[sl]).any():
            lab.append("relation_miss")
        if held[sl].mean() >= 0.5:
            lab.append("gap")
        out.append({"f0": f0, "f1": f1, "hand": h, "labels": lab})
    return out


def _logreg(X, y, iters=300, lr=0.5, l2=1e-3):
    X = np.concatenate([X, np.ones((len(X), 1))], 1)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    mu[-1], sd[-1] = 0, 1
    Xn = (X - mu) / sd
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p_ = 1 / (1 + np.exp(-(Xn @ w)))
        g_ = Xn.T @ (p_ - y) / len(y) + l2 * w
        w -= lr * g_
    return lambda Z: 1 / (1 + np.exp(-(((np.concatenate([Z, np.ones((len(Z), 1))], 1) - mu) / sd) @ w)))


def _hand_feats(D, c):
    h = 0 if c < 7 else 1
    return np.clip(D[:, 7 * h:7 * h + 7], 0, 0.5)


def pair_auc(sp, sn):
    if not len(sp):
        return np.nan
    return float(np.mean((sp > sn) + 0.5 * (sp == sn)))


def cmd_endpoints3(a):
    split = a.split
    seeds = a.seeds
    seqs = stratum_seqs(split, ["TEST_U"]) if split == "test" else list(C.VAL_SELECT)
    lab_json = json.loads((C.W / "labels/stats.json").read_text())
    qual = lab_json.get("G0.6_TEST_U_qualifying_classes", list(C.CLASSES))
    qi = [C.CLASSES.index(c) for c in qual]

    def pred(cond, arm, seed, seq, k):
        f = PRED / split / cond / f"{arm}_s{seed}" / f"{seq}__a{k}.npz"
        return dict(np.load(f)) if f.exists() else None

    def seedavg(cond, arm, seq, k, key):
        v = [pred(cond, arm, s_, seq, k) for s_ in seeds]
        v = [x[key].astype(np.float32) for x in v if x is not None and key in x]
        return np.mean(v, 0) if v else None

    out = {"split": split, "qualifying": qual}
    # ------------------------------------------------------------------ census strata (6.3)
    STR = ("depth_axis", "wrist_undetected", "overlap", "relation_miss", "gap")
    methods = [("interp", None), ("M0", "main"), ("NOR", "main"), ("FULL", "main"), ("FULL", "oracle_assoc"), ("FULL", "gt2d"),
               ("FULL", "r_gt"), ("FULL", "gt_init")]
    per = {st_: {f"{m}:{c}": [] for m, c in methods} for st_ in STR}
    ivs = {}
    for seq in seqs:
        acc = {st_: {f"{m}:{c}": [] for m, c in methods} for st_ in STR}
        for k in actors(split, seq):
            z = load_rec(split, seq, k)
            iv = census_actor(split, seq, k, z)
            ivs[f"{seq}__a{k}"] = iv
            gp = gt_pts(split, seq, k)
            E_ = {}
            E_["interp:None"] = errors(pred_points(G.slerp_fill(rot6d_np(z["init_stitched_6d"]), z["init_stitched_avail"], max_gap=MAX_GAP), z), gp)["hand"]
            for m, c in methods[1:]:
                es = [errors(pred_points(rot6d_np(p_["R6"]), z), gp)["hand"] for p_ in (pred(c, m, s_, seq, k) for s_ in seeds) if p_ is not None]
                E_[f"{m}:{c}"] = np.mean(es, 0) if es else None
            for r in iv:
                fr = np.arange(r["f0"], r["f1"] + 1)
                fr = fr[z["valid"][fr]]
                for st_ in r["labels"]:
                    for key, ev_ in E_.items():
                        if ev_ is not None:
                            acc[st_][key].append(ev_[fr, r["hand"]])
        for st_ in STR:
            for key in acc[st_]:
                v_ = np.concatenate(acc[st_][key]) if acc[st_][key] else np.zeros(0)
                per[st_][key].append(float(v_.mean()) if len(v_) else np.nan)
    cen = {"intervals": ivs, "strata": {}}
    for st_ in STR:
        n_iv = sum(st_ in r["labels"] for v in ivs.values() for r in v)
        n_fr = sum(r["f1"] - r["f0"] + 1 for v in ivs.values() for r in v if st_ in r["labels"])
        d = {"n_intervals": n_iv, "n_frames": n_fr, "n_seq": int(np.isfinite(per[st_]["interp:None"]).sum()),
             "mean_cm": {k_: (float(np.nanmean(v_)) if np.isfinite(v_).any() else None) for k_, v_ in per[st_].items()}}
        F = np.array(per[st_]["FULL:main"])
        d["FULL_minus_interp"] = boot_ci(F - np.array(per[st_]["interp:None"]))
        for m, c in methods[4:]:
            d[f"{m}:{c}_minus_FULL"] = boot_ci(np.array(per[st_][f"{m}:{c}"]) - F)
        cen["strata"][st_] = d
    out["census"] = cen
    # ------------------------------------------------------------------ 6.1 pose-matched pairs with different labels
    trX = {c: [] for c in qi}
    trY = {c: [] for c in qi}
    for f in sorted((S / "train").glob("*.npz")):
        z = np.load(f)
        v = z["valid"]
        for c in qi:
            trX[c].append(_hand_feats(z["dist"][v], c))
            trY[c].append(z["active_primary"][v, c].astype(float))
    clf = {c: _logreg(np.concatenate(trX[c]), np.concatenate(trY[c])) for c in qi}
    pm = {}
    rows = []
    for seq in seqs:
        for k in actors(split, seq):
            z = load_rec(split, seq, k)
            m = z["valid"] & z["init_stitched_avail"]
            dW, _ = label_function(G.slerp_fill(rot6d_np(z["init_stitched_6d"]), z["init_stitched_avail"]), z["init_stitched_betas"])
            sc_ = {"FULL": seedavg("main", "FULL", seq, k, "rel_u"), "FULL_final": seedavg("main", "FULL", seq, k, "rel"),
                   "NOR": seedavg("main", "NOR", seq, k, "rel"), "M0": seedavg("main", "M0", seq, k, "rel")}
            rows.append((seq, k, z, m, dW, sc_))
    for c in qi:
        P_, N_ = [], []
        for ri, (seq, k, z, m, dW, sc_) in enumerate(rows):
            F_ = _hand_feats(z["dist"], c)
            pos = np.flatnonzero(m & z["active_primary"][:, c])
            neg = np.flatnonzero(m & ~z["active_primary"][:, c] & (z["dist"][:, c] < C.DWELL_M * 1.5))
            P_.append((ri, pos, F_[pos]))
            N_.append((ri, neg, F_[neg]))
        allN = [(ri, j, f_) for ri, idx, F_ in N_ for j, f_ in zip(idx, F_)]
        if not allN:
            continue
        nF = np.stack([x[2] for x in allN])
        pairs = []
        for ri, idx, F_ in P_:
            for i, f_ in zip(idx, F_):
                dd = np.linalg.norm(nF - f_, axis=1)
                ok = (dd < 0.02) & np.array([(x[0] != ri) or abs(x[1] - i) >= 30 for x in allN])
                if ok.any():
                    j = int(np.flatnonzero(ok)[np.argmin(dd[ok])])
                    pairs.append((ri, i, allN[j][0], allN[j][1], float(dd[j])))
        res = {"n_pairs": len(pairs), "n_pos_seqs": len({rows[p_[0]][0] for p_ in pairs})}
        if pairs:
            for nm in ("FULL", "FULL_final", "NOR", "M0"):
                sp_ = np.array([rows[p_[0]][5][nm][p_[1], c] if rows[p_[0]][5][nm] is not None else np.nan for p_ in pairs])
                sn_ = np.array([rows[p_[2]][5][nm][p_[3], c] if rows[p_[2]][5][nm] is not None else np.nan for p_ in pairs])
                ok = np.isfinite(sp_) & np.isfinite(sn_)
                res[nm] = pair_auc(sp_[ok], sn_[ok])
            gp_ = np.stack([_hand_feats(rows[p_[0]][2]["dist"][[p_[1]]], c)[0] for p_ in pairs])
            gn_ = np.stack([_hand_feats(rows[p_[2]][2]["dist"][[p_[3]]], c)[0] for p_ in pairs])
            res["single_frame_clf_GT_geometry"] = pair_auc(clf[c](gp_), clf[c](gn_))
            wp_ = np.stack([_hand_feats(rows[p_[0]][4][[p_[1]]], c)[0] for p_ in pairs])
            wn_ = np.stack([_hand_feats(rows[p_[2]][4][[p_[3]]], c)[0] for p_ in pairs])
            res["single_frame_clf_WHAM_geometry"] = pair_auc(clf[c](wp_), clf[c](wn_))
        pm[C.CLASSES[c]] = res
    out["pose_matched_pairs"] = pm
    # ------------------------------------------------------------------ B1 events (descriptive)
    ev_ = {}
    for nm, (cond, arm, key) in {"FULL": ("main", "FULL", "rel_u"), "NOR": ("main", "NOR", "rel"), "M0": ("main", "M0", "rel")}.items():
        per_c = {}
        for c in qi:
            Ps, Rs, Fs, on, off = [], [], [], [], []
            for seq in seqs:
                for k in actors(split, seq):
                    z = load_rec(split, seq, k)
                    sco = seedavg(cond, arm, seq, k, key)
                    if sco is None:
                        continue
                    m = z["valid"] & z["init_stitched_avail"]
                    P1, R1, F1, tim = event_f1((sco[:, c] > 0.5) & m, z["active_primary"][:, c] & m)
                    if np.isfinite(P1):
                        Ps.append(P1)
                    if np.isfinite(R1):
                        Rs.append(R1)
                    if np.isfinite(F1):
                        Fs.append(F1)
                    on += [t[0] for t in tim]
                    off += [t[1] for t in tim]
            per_c[C.CLASSES[c]] = {"precision": float(np.mean(Ps)) if Ps else None, "recall": float(np.mean(Rs)) if Rs else None,
                                   "F1": float(np.mean(Fs)) if Fs else None,
                                   "onset_err_frames_median": float(np.median(np.abs(on))) if on else None,
                                   "offset_err_frames_median": float(np.median(np.abs(off))) if off else None}
        ev_[nm] = {"per_class": per_c, "macro_F1": float(np.nanmean([v["F1"] for v in per_c.values() if v["F1"] is not None])) if per_c else None}
    out["B1_events"] = ev_
    # ------------------------------------------------------------------ C1 phase recovery inside gaps (approach/release)
    ph = {}
    for L_ in (15, 45, 90):
        acc_ = {"FULL": [], "NOR": [], "M0": []}
        for seq in seqs:
            for k in actors(split, seq):
                z = load_rec(split, seq, k)
                gm = gaps_mask(len(z["valid"]), L_) & z["valid"]
                gph = z["phase_primary"]
                for nm in acc_:
                    p_ = seedavg(f"gap{L_}", nm, seq, k, "phase")
                    if p_ is None:
                        continue
                    pp = p_.argmax(-1)
                    sel = gm[:, None] & ((gph == 1) | (gph == 3))
                    if sel.any():
                        acc_[nm].append(((pp == gph) & sel).sum() / sel.sum())
        ph[f"gap{L_}"] = {nm: (float(np.mean(v)) if v else None) for nm, v in acc_.items()}
        ph[f"gap{L_}"]["n_actor_with_phase_frames"] = len(acc_["FULL"])
    out["C1_phase_recovery_accuracy"] = ph
    # ------------------------------------------------------------------ preservation: corrections on correct vs incorrect inputs
    pc = {"correct_input_mean_correction_cm": [], "incorrect_input_mean_correction_cm": [], "corr_correction_vs_init_error": []}
    for seq in seqs:
        for k in actors(split, seq):
            z = load_rec(split, seq, k)
            gp = gt_pts(split, seq, k)
            v = z["valid"]
            Ri = G.slerp_fill(rot6d_np(z["init_stitched_6d"]), z["init_stitched_avail"])
            ip = pred_points(Ri, z)["hand"]
            ie = np.linalg.norm(ip - gp["hand"], axis=-1)[v].ravel()
            for s_ in seeds:
                pm_, pp_ = pred("main", "FULL", s_, seq, k), pred("preserve", "FULL", s_, seq, k)
                if pm_ is not None:
                    oh = pred_points(rot6d_np(pm_["R6"]), z)["hand"]
                    cor = np.linalg.norm(oh - ip, axis=-1)[v].ravel()
                    pc["incorrect_input_mean_correction_cm"].append(float(cor.mean() * 100))
                    if cor.std() > 0 and ie.std() > 0:
                        pc["corr_correction_vs_init_error"].append(float(np.corrcoef(cor, ie)[0, 1]))
                if pp_ is not None:
                    oh = pred_points(rot6d_np(pp_["R6"]), z)["hand"]
                    pc["correct_input_mean_correction_cm"].append(float(np.linalg.norm(oh - gp["hand"], axis=-1)[v].mean() * 100))
    out["preservation_corrections"] = {k_: (float(np.mean(v_)) if v_ else None) for k_, v_ in pc.items()}
    # ------------------------------------------------------------------ proportion stratification (GT arm length tertiles)
    al, e3 = [], []
    for seq in seqs:
        for k in actors(split, seq):
            z = load_rec(split, seq, k)
            Jg = G.landmark_rest(body(str(z["gender"])), z["betas"])[0]
            al.append(np.mean([np.linalg.norm(Jg[ARM[h][0]] - Jg[ARM[h][1]]) + np.linalg.norm(Jg[ARM[h][1]] - Jg[ARM[h][2]]) for h in (0, 1)]))
            gp = gt_pts(split, seq, k)
            v = z["valid"] & z["init_stitched_avail"]
            eW = errors(pred_points(rot6d_np(z["init_stitched_6d"]), z), gp)["hand"][v].mean()
            eF = [errors(pred_points(rot6d_np(p_["R6"]), z), gp)["hand"][v].mean() for p_ in (pred("main", "FULL", s_, seq, k) for s_ in seeds) if p_ is not None]
            e3.append(float(np.mean(eF) - eW) if eF else np.nan)
    al, e3 = np.array(al), np.array(e3)
    qs = np.quantile(al, [1 / 3, 2 / 3])
    tb = np.digitize(al, qs)
    out["proportion_strata"] = {"arm_length_cuts_m": qs.tolist(),
                                "E3_all_by_tertile": {str(t): boot_ci(e3[tb == t]) for t in range(3)},
                                "n_actors_by_tertile": {str(t): int((tb == t).sum()) for t in range(3)}}
    # ------------------------------------------------------------------ hand-face / head key: relation-active strata per class
    hf = {}
    for c in qi:
        dF, n_ = [], 0
        for seq in seqs:
            vals = []
            for k in actors(split, seq):
                z = load_rec(split, seq, k)
                h = 0 if c < 7 else 1
                m = z["valid"] & z["init_stitched_avail"] & z["active_primary"][:, c]
                if not m.any():
                    continue
                gp = gt_pts(split, seq, k)
                eW = errors(pred_points(rot6d_np(z["init_stitched_6d"]), z), gp)["hand"][m, h]
                eF = [errors(pred_points(rot6d_np(p_["R6"]), z), gp)["hand"][m, h] for p_ in (pred("main", "FULL", s_, seq, k) for s_ in seeds) if p_ is not None]
                if eF:
                    vals.append(np.mean(eF, 0) - eW)
                    n_ += int(m.sum())
            if vals:
                dF.append(float(np.concatenate(vals).mean()))
        hf[C.CLASSES[c]] = {**boot_ci(np.array(dF)), "frames": n_}
    out["relation_active_by_class_FULL_minus_WHAM"] = hf
    (RES / f"{split}_endpoints3.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"census": {k_: {"n": v_["n_intervals"], "FULL-interp": v_["FULL_minus_interp"]["mean"]} for k_, v_ in cen["strata"].items()},
                      "pose_matched": {k_: {kk: v_.get(kk) for kk in ("n_pairs", "FULL", "single_frame_clf_GT_geometry")} for k_, v_ in pm.items()}},
                     indent=1, default=float))


# ------------------------------------------------------------------------------------------- rig export ---------
RIG_LM = ("face", "head_c", "hand_c_l", "hand_c_r")


def rig_arrays(R, b, betas, frames):
    """Camera-root local rotations -> state arrays (pelvis at the origin) + W160 surface landmarks (nose v332, head-
    dominant centroid, hand-dominant centroids) via LBS on the same body."""
    reg = C.regions(body())
    idx = np.concatenate([[C.NOSE_VERTEX], reg["head"], reg["hand_L"], reg["hand_R"]])
    n1, n2, n3 = 1, 1 + len(reg["head"]), 1 + len(reg["head"]) + len(reg["hand_L"])
    fk = b.forward(R, betas, None, verts=idx)
    V, Jt = fk["verts"], fk["joints"]
    lm = np.stack([V[:, 0], V[:, n1:n2].mean(1), V[:, n2:n3].mean(1), V[:, n3:].mean(1)], 1)
    off, _ = b.rest_offsets(betas)
    return {"root": R[:, 0], "local": R[:, 1:], "joints": Jt, "rest": off, "lm": lm, "frames": frames}


def cmd_rigexport(a):
    """Private arrays for the local rig stage (w161_rig.py): GT, WHAM-stitched, FULL seeds (+ learned R)."""
    out = C.W / "rig_inputs"
    out.mkdir(parents=True, exist_ok=True)
    seqs = a.seqs or stratum_seqs("test", a.strata)
    for seq in seqs:
        for k in actors("test", seq):
            z = load_rec("test", seq, k)
            T = len(z["valid"])
            fr = np.arange(T)
            rec = {"valid": z["valid"], "active": z["active_primary"], "frames": fr}
            g = rig_arrays(rot6d_np(z["R_gt"]), body(str(z["gender"])), z["betas"], fr)
            rec.update({f"gt_{kk}": v for kk, v in g.items() if kk != "frames"})
            nb = z["init_stitched_betas"]
            w = rig_arrays(rot6d_np(z["init_stitched_6d"]), body(), nb, fr)
            rec.update({f"st_{kk}": v for kk, v in w.items() if kk != "frames"})
            rec["st_avail"] = z["init_stitched_avail"]
            for seed in a.seeds:
                f = PRED / "test" / "main" / f"FULL_s{seed}" / f"{seq}__a{k}.npz"
                if not f.exists():
                    continue
                p = np.load(f)
                o = rig_arrays(rot6d_np(p["R6"]), body(), nb, fr)
                rec.update({f"full{seed}_{kk}": v for kk, v in o.items() if kk != "frames"})
                rec[f"full{seed}_rel"] = p["rel_u"].astype(np.float32)
            np.savez_compressed(out / f"{seq}__a{k}.npz", **rec)
            print(seq, k, T, flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("infer")
    p.add_argument("--split", required=True, choices=("validation", "test"))
    p.add_argument("--strata", nargs="*", default=["TEST_U"])
    p.add_argument("--cond", default="main", choices=CONDS)
    p.add_argument("--arms", nargs="*", default=["M0", "NOR", "FULL"])
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--seqs", nargs="*")
    p = sub.add_parser("metrics")
    p.add_argument("--split", required=True, choices=("validation", "test"))
    p.add_argument("--strata", nargs="*", default=["TEST_U"])
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--seqs", nargs="*")
    p = sub.add_parser("endpoints")
    p.add_argument("--split", required=True, choices=("validation", "test"))
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p = sub.add_parser("endpoints2")
    p.add_argument("--split", required=True, choices=("validation", "test"))
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p = sub.add_parser("probes")
    p.add_argument("--split", default="test", choices=("validation", "test"))
    p.add_argument("--arms", nargs="*", default=["M0", "NOR", "FULL"])
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p = sub.add_parser("endpoints3")
    p.add_argument("--split", required=True, choices=("validation", "test"))
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p = sub.add_parser("rigexport")
    p.add_argument("--strata", nargs="*", default=["TEST_U", "TEST_I"])
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--seqs", nargs="*")
    a = ap.parse_args()
    {"infer": cmd_infer, "metrics": cmd_metrics, "endpoints": cmd_endpoints, "endpoints2": cmd_endpoints2, "probes": cmd_probes, "endpoints3": cmd_endpoints3, "rigexport": cmd_rigexport}[a.cmd](a)


if __name__ == "__main__":
    main()
